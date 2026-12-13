"""DSpark Speculator: GPU-autonomous verify, rejection sampling, async KDA commit, and Draft CUDA Graphs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Sequence

import laoyao_ops
import torch
import torch.distributed as dist
import torch.nn as nn

from laoyao_infer.attention.base import AttentionBackend
from laoyao_infer.attention.kda_attn import KdaBackend
from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.spec_decode.base import Speculator, VerifyResult
from laoyao_infer.spec_decode.config import DSparkConfig
from laoyao_infer.spec_decode.dspark_backend import DraftSwaAttnBackend
from laoyao_infer.spec_decode.dspark_model import Qwen3DSparkModel
from laoyao_infer.weights.weight_loader import iter_safetensors_weights
from laoyao_infer.worker.cuda_graph_runner import freeze_gc
from laoyao_infer.worker.forward_context import StepBatch

if TYPE_CHECKING:
    from laoyao_infer.worker.request_slots import RequestSlots


class DSparkSpeculator(Speculator):
    """End-to-end Kimi-K3.1 DSpark speculator (Prefill Context-KV + Decode Verify/Reject + Async KDA + Draft CG)."""

    def __init__(
        self,
        *,
        config: DSparkConfig,
        model_path: str,
        role: str,
        target_model: nn.Module,
        kda_backend: Optional[KdaBackend],
        max_model_len: int,
        dtype: torch.dtype,
        device: torch.device,
        output_rank: int,
        kv_cache_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        ps = get_parallel_state()
        self.cfg = config
        self.role = role
        self.context_kv_only = role == "prefill"
        self.target_model = target_model
        self.kda_backend = kda_backend
        self.max_model_len = max_model_len
        self.dtype = dtype
        self.device = device
        self.output_rank = output_rank
        self._is_output_rank = ps.rank == output_rank

        self._k = config.block_size
        self._q = 1 + self._k
        self._aux_hidden_size = len(config.aux_hidden_state_layer_ids) * config.target_hidden_size

        self.draft_model = Qwen3DSparkModel(
            config,
            max_model_len,
            dtype,
            device,
            context_kv_only=self.context_kv_only,
        )
        self.draft_model.eval()
        self.draft_model.load_weights(
            iter_safetensors_weights(
                model_path,
                key_filter=self.draft_model.should_load_weight,
                rank=ps.rank,
                world_size=ps.world_size,
            )
        )

        self.swa_backend = DraftSwaAttnBackend(
            num_layers=config.num_hidden_layers,
            num_kv_heads=self.draft_model.local_num_kv_heads,
            head_dim=config.head_dim,
            sliding_window=config.sliding_window,
            dtype=kv_cache_dtype,
            device=device,
        )

        self._q_offsets = torch.arange(self._q, dtype=torch.int32, device=device)
        self._k_offsets = torch.arange(self._k, dtype=torch.int32, device=device)
        self._empty_long = torch.empty((0,), dtype=torch.long, device=device)
        self._verify_cu_seqlens: Optional[torch.Tensor] = None
        self._max_swa_block_tokens = max_model_len

        # 非 Greedy 拒绝采样所需的 per-slot draft logits 缓冲（仅 output_rank 持有）。
        self.draft_logits: Optional[torch.Tensor] = None
        self._step_tok_buf: Optional[torch.Tensor] = None

        # KDA RecoverSSM 副流异步提交（与主线 Draft 零同步并行）。
        self._kda_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=device) if (kda_backend is not None and not self.context_kv_only) else None
        )
        self._ev_verify_done: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if self._kda_stream is not None else None
        )
        self._ev_kda_done: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if self._kda_stream is not None else None
        )
        self._kda_pending = False

        # Draft Full CUDA Graph 状态（覆盖 Stage 1 Context-KV + Stage 2 5 层 SWA + Stage 3 lm_head + 7 步 Markov）。
        self._draft_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._cg_stream: Optional[torch.cuda.Stream] = None
        self._cg_aux_hidden: Optional[torch.Tensor] = None
        self._cg_seq_len_before: Optional[torch.Tensor] = None
        self._cg_commit_lens: Optional[torch.Tensor] = None
        self._cg_new_seq_len: Optional[torch.Tensor] = None
        self._cg_bonus_tokens: Optional[torch.Tensor] = None
        self._cg_is_active: Optional[torch.Tensor] = None
        self._cg_temps: Optional[torch.Tensor] = None
        self._cg_seeds: Optional[torch.Tensor] = None
        self._cg_block_table: Optional[torch.Tensor] = None
        self._cg_draft_tokens: Optional[torch.Tensor] = None
        self._cg_base_logits: Optional[torch.Tensor] = None

    @property
    def num_speculative_tokens(self) -> int:
        return self._k

    @property
    def aux_hidden_layer_ids(self) -> tuple[int, ...]:
        return self.cfg.aux_hidden_state_layer_ids

    @property
    def aux_hidden_size(self) -> int:
        return self._aux_hidden_size

    def attention_backends(self) -> list[AttentionBackend]:
        return [self.swa_backend]

    def profile_workspace_bytes(self, max_reqs: int, max_cg_bs: int) -> int:
        if self.context_kv_only:
            ps = get_parallel_state()
            if ps.cp_size > 1:
                # PCP 下 cp_rank=0 单步收集 chunk 全局 aux_hidden 写入 SWA，按对称预算预留 16K token 峰值。
                return min(self.max_model_len, 16384) * self._aux_hidden_size * 2
            return 0
        # 仅在 output_rank 计入 draft_logits 静态池及 DraftGraph base_logits 静态缓冲（~2B/elem BF16）。
        vocab = self.cfg.draft_vocab_size
        peak_bs = max(max_cg_bs, max_reqs)
        ws = peak_bs * self._k * vocab * 2  # lm_head base_logits 峰值
        ws += peak_bs * self._q * self._aux_hidden_size * 2  # Target aux_hidden 静态缓冲
        if self._is_output_rank:
            ws += (max_reqs + 1) * self._k * vocab * 2  # persistent self.draft_logits
            if max_cg_bs > 0:
                ws += max_cg_bs * self._k * vocab * 2  # _cg_base_logits
        return ws

    def init_post_kv(self, max_reqs: int, max_model_len: int, page_size: int) -> None:
        del max_model_len
        self._verify_cu_seqlens = torch.arange(
            0, (max_reqs + 1) * self._q, self._q, dtype=torch.int32, device=self.device
        )
        self._max_swa_block_tokens = self.swa_backend.max_blocks_per_req * page_size
        if not self.context_kv_only:
            self._step_tok_buf = torch.empty((self._k, max_reqs), dtype=torch.int32, device=self.device)
            if self._is_output_rank:
                self.draft_logits = torch.empty(
                    (max_reqs + 1, self._k, self.cfg.draft_vocab_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )

    def _run_markov_chain(
        self,
        bonus_tokens: torch.Tensor,
        base_logits: torch.Tensor,
        new_seq_len: torch.Tensor,
        temps: torch.Tensor,
        seeds: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        write_draft_logits: bool,
    ) -> None:
        assert self.draft_model.markov_w1 is not None and self.draft_model.markov_w2 is not None
        assert self._step_tok_buf is not None
        bs = bonus_tokens.shape[0]
        w1 = self.draft_model.markov_w1
        w2 = self.draft_model.markov_w2
        pos_t = (new_seq_len.unsqueeze(1) + self._k_offsets.unsqueeze(0)).transpose(0, 1).contiguous()  # [K, B]
        prev_cur = bonus_tokens
        for i in range(self._k):
            step_seeds = seeds if i == 0 else torch.bitwise_xor(seeds, i << 32)
            out_tok_i = self._step_tok_buf[i, :bs]
            logits_i = base_logits[:, i, :]
            laoyao_ops.dspark_markov_sample_step(
                prev_cur,
                w1,
                w2,
                logits_i,
                temperatures=temps,
                seeds=step_seeds,
                pos=pos_t[i],
                apply_temperature=True,
                is_drafting=True,
                out_token_ids=out_tok_i,
                out_draft_logits=logits_i if write_draft_logits else None,
            )
            prev_cur = out_tok_i
        out_tokens.copy_(self._step_tok_buf[:, :bs].transpose(0, 1))

    def _write_verify_context_kv(
        self,
        aux_hidden: torch.Tensor,
        row_ids: torch.Tensor,
        block_table: torch.Tensor,
        seq_len_before: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Stage 1: Write accepted verify tokens `[0..commit_lens[b]-1]` into Draft SWA Context-KV."""
        assert self.swa_backend.kv_cache is not None
        ctx_pos_2d = seq_len_before.unsqueeze(1) + self._q_offsets.unsqueeze(0)  # [B, Q]
        ctx_valid = (
            (self._q_offsets.unsqueeze(0) < commit_lens.unsqueeze(1)) & (ctx_pos_2d < self.max_model_len)
        ).reshape(-1)
        ctx_pos = ctx_pos_2d.reshape(-1)
        ctx_slots = self.swa_backend.compute_slot_mapping(
            block_table, row_ids.repeat_interleave(self._q), ctx_pos, ctx_valid
        )
        self.draft_model.prefill_context_kv(aux_hidden, ctx_slots, ctx_pos, self.swa_backend.kv_cache)

    def _draft_from_anchor(
        self,
        bs: int,
        row_ids: torch.Tensor,
        block_table: torch.Tensor,
        new_seq_len: torch.Tensor,
        bonus_tokens: torch.Tensor,
        is_active: Optional[torch.Tensor],
        temps: torch.Tensor,
        seeds: torch.Tensor,
        out_draft_tokens: torch.Tensor,
        out_base_logits: Optional[torch.Tensor],
        *,
        write_draft_logits: bool,
    ) -> torch.Tensor:
        """Stage 2 + 3: 5-layer Qwen3 SWA Draft forward on `[bonus, mask..]` + 7-step Markov sampling."""
        assert self.swa_backend.kv_cache is not None
        qry_ids = torch.full((bs, self._k), self.cfg.mask_token_id, dtype=torch.long, device=self.device)
        qry_ids[:, 0] = bonus_tokens.long()
        qry_pos_2d = new_seq_len.unsqueeze(1) + self._k_offsets.unsqueeze(0)  # [B, K]
        qry_in_bounds = qry_pos_2d < self._max_swa_block_tokens
        qry_valid = (is_active.unsqueeze(1) & qry_in_bounds if is_active is not None else qry_in_bounds).reshape(-1)
        qry_pos = qry_pos_2d.reshape(-1)
        qry_slots = self.swa_backend.compute_slot_mapping(
            block_table, row_ids.repeat_interleave(self._k), qry_pos, qry_valid
        )
        raw_seq_lens = (new_seq_len + self._k).clamp(max=self._max_swa_block_tokens)
        draft_seq_lens = (
            torch.where(is_active, raw_seq_lens, torch.zeros_like(new_seq_len)) if is_active is not None else raw_seq_lens
        ).to(torch.int32)

        base_logits = self.draft_model.forward_draft_logits(
            qry_ids.reshape(-1),
            qry_pos,
            qry_slots,
            self.swa_backend.kv_cache,
            block_table,
            draft_seq_lens,
            bs,
            self._k,
            self.target_model,
        )
        if out_base_logits is not None:
            out_base_logits.copy_(base_logits)
            logits_buf = out_base_logits
        else:
            logits_buf = base_logits
        self._run_markov_chain(
            bonus_tokens,
            logits_buf,
            new_seq_len,
            temps,
            seeds,
            out_draft_tokens,
            write_draft_logits=write_draft_logits,
        )
        return logits_buf

    def _run_cg_draft_body(self, bs: int) -> None:
        """Full 3-stage DSpark Draft body bound to static CUDA Graph buffers for bucket `bs`."""
        row_ids = torch.arange(bs, dtype=torch.long, device=self.device)
        out_logits = self._cg_base_logits[:bs] if self._cg_base_logits is not None else None
        self._write_verify_context_kv(
            self._cg_aux_hidden[: bs * self._q],  # type: ignore[index]
            row_ids,
            self._cg_block_table[:bs],  # type: ignore[index]
            self._cg_seq_len_before[:bs],  # type: ignore[index]
            self._cg_commit_lens[:bs],  # type: ignore[index]
        )
        self._draft_from_anchor(
            bs,
            row_ids,
            self._cg_block_table[:bs],  # type: ignore[index]
            self._cg_new_seq_len[:bs],  # type: ignore[index]
            self._cg_bonus_tokens[:bs],  # type: ignore[index]
            self._cg_is_active[:bs],  # type: ignore[index]
            self._cg_temps[:bs],  # type: ignore[index]
            self._cg_seeds[:bs],  # type: ignore[index]
            self._cg_draft_tokens[:bs],  # type: ignore[index]
            out_logits,
            write_draft_logits=out_logits is not None,
        )

    @torch.inference_mode()
    def capture_cuda_graphs(self, capture_sizes: Sequence[int], graph_pool: Any) -> None:
        if self.context_kv_only or not capture_sizes:
            return
        if self._draft_graphs:
            raise RuntimeError("DSparkSpeculator.capture_cuda_graphs() already called")

        ps = get_parallel_state()
        max_bs = int(capture_sizes[-1])
        dev = self.device
        self._cg_stream = torch.cuda.Stream(device=dev)
        self._cg_aux_hidden = torch.zeros((max_bs * self._q, self._aux_hidden_size), dtype=self.dtype, device=dev)
        self._cg_seq_len_before = torch.zeros((max_bs,), dtype=torch.int32, device=dev)
        self._cg_commit_lens = torch.zeros((max_bs,), dtype=torch.int32, device=dev)
        self._cg_new_seq_len = torch.zeros((max_bs,), dtype=torch.int32, device=dev)
        self._cg_bonus_tokens = torch.zeros((max_bs,), dtype=torch.int32, device=dev)
        self._cg_is_active = torch.zeros((max_bs,), dtype=torch.bool, device=dev)
        self._cg_temps = torch.zeros((max_bs,), dtype=torch.float32, device=dev)
        self._cg_seeds = torch.zeros((max_bs,), dtype=torch.int64, device=dev)
        self._cg_block_table = torch.zeros((max_bs, self.swa_backend.max_blocks_per_req), dtype=torch.int32, device=dev)
        self._cg_draft_tokens = torch.zeros((max_bs, self._k), dtype=torch.int32, device=dev)
        self._cg_base_logits = (
            torch.empty((max_bs, self._k, self.cfg.draft_vocab_size), dtype=torch.bfloat16, device=dev)
            if self._is_output_rank
            else None
        )

        torch.cuda.synchronize(dev)
        with freeze_gc():
            for bs in reversed(capture_sizes):
                self._cg_aux_hidden[: bs * self._q].zero_()
                self._cg_seq_len_before[:bs].zero_()
                self._cg_commit_lens[:bs].zero_()
                self._cg_new_seq_len[:bs].zero_()
                self._cg_bonus_tokens[:bs].zero_()
                self._cg_is_active[:bs].fill_(False)
                self._cg_temps[:bs].zero_()
                self._cg_seeds[:bs].zero_()
                self._cg_block_table[:bs].zero_()

                self._cg_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(self._cg_stream):
                    for _ in range(2):
                        self._run_cg_draft_body(bs)
                self._cg_stream.synchronize()
                if ps.is_distributed:
                    dist.barrier()
                    torch.cuda.synchronize(dev)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=graph_pool, stream=self._cg_stream):
                    self._run_cg_draft_body(bs)
                self._cg_stream.synchronize()
                self._draft_graphs[bs] = graph

    def sync_before_target_step(self) -> None:
        if self._kda_pending:
            assert self._ev_kda_done is not None
            torch.cuda.current_stream(self.device).wait_event(self._ev_kda_done)
            self._kda_pending = False

    def _run_query_and_markov_eager(
        self,
        req_slots_l: torch.Tensor,
        new_seq_len: torch.Tensor,
        bonus_tokens: torch.Tensor,
        slots: RequestSlots,
        *,
        save_draft_logits: bool,
    ) -> None:
        bs = req_slots_l.shape[0]
        bt = self.swa_backend.block_table.index_select(0, req_slots_l)
        row_ids = torch.arange(bs, dtype=torch.long, device=self.device)
        temps, seeds = slots.draft_temps_seeds(req_slots_l)
        draft_out = torch.empty((bs, self._k), dtype=torch.int32, device=self.device)
        write_logits = save_draft_logits and self._is_output_rank and self.draft_logits is not None
        logits_buf = self._draft_from_anchor(
            bs,
            row_ids,
            bt,
            new_seq_len,
            bonus_tokens,
            None,
            temps,
            seeds,
            draft_out,
            None,
            write_draft_logits=write_logits,
        )
        slots.draft_tokens.index_copy_(0, req_slots_l, draft_out)
        slots.num_draft_tokens.index_fill_(0, req_slots_l, self._k)
        if write_logits and self.draft_logits is not None:
            self.draft_logits.index_copy_(0, req_slots_l, logits_buf)

    def select_prefill_context_indices(
        self,
        batch: StepBatch,
        slots: RequestSlots,
    ) -> Optional[torch.Tensor]:
        """Keep only Draft SWA tail-window tokens needed by prompt Decode or this step's KDA prefix checkpoint."""
        # 无 KDA 时前缀命中可落在任意页边界，需保留全量 Draft SWA Context-KV；有 KDA 时命中严格受限于 KDA checkpoint。
        if self.kda_backend is None:
            return None
        window = self.swa_backend.sliding_window
        page_size = self.swa_backend.page_size
        spans: list[tuple[int, int]] = []
        total_q = 0
        kept = 0
        for req_slot, ql, sl in zip(batch.req_slots_cpu, batch.q_lens_cpu, batch.seq_lens_cpu):
            begin = sl - ql
            end = sl
            p_len = slots.prompt_len(req_slot)
            decode_lo = ((p_len - window) // page_size) * page_size if p_len > window else 0
            ckpt_pos = self.kda_backend.step_checkpoint_pos(req_slot, begin, end)
            if ckpt_pos > 0:
                ckpt_lo = ((ckpt_pos - window) // page_size) * page_size if ckpt_pos > window else 0
                lo = max(begin, min(ckpt_lo, decode_lo))
            else:
                lo = max(begin, decode_lo)
            if lo < end:
                s = total_q + (lo - begin)
                e = total_q + ql
                spans.append((s, e))
                kept += e - s
            total_q += ql
        if kept == total_q:
            return None
        if kept == 0:
            return self._empty_long
        if len(spans) == 1:
            return torch.arange(spans[0][0], spans[0][1], dtype=torch.long, device=self.device)
        return torch.cat([torch.arange(s, e, dtype=torch.long, device=self.device) for s, e in spans])

    def on_prefill_step(
        self,
        batch: StepBatch,
        hidden_states: torch.Tensor,
        aux_hidden: Optional[torch.Tensor],
        sampled_req_slots: list[int],
        sampled_tokens: Optional[torch.Tensor],
        slots: RequestSlots,
        *,
        selected_indices: Optional[torch.Tensor] = None,
    ) -> None:
        del hidden_states
        assert self.swa_backend.kv_cache is not None

        # 1. Prefill chunk 的 5 层 Target aux_hidden 写入 Draft SWA Context-KV 池（仅保留尾部窗口内有效 token）。
        if selected_indices is None or selected_indices.numel() > 0:
            assert aux_hidden is not None
            q_lens = batch.cu_seqlens_q[1:] - batch.cu_seqlens_q[:-1]
            row_idx = torch.repeat_interleave(batch.req_slots.long(), q_lens.long())
            pos = batch.positions
            sel_aux = aux_hidden
            if selected_indices is not None:
                row_idx = row_idx.index_select(0, selected_indices)
                pos = pos.index_select(0, selected_indices)
                if sel_aux.shape[0] != selected_indices.shape[0]:
                    sel_aux = sel_aux.index_select(0, selected_indices)
            valid = torch.ones_like(pos, dtype=torch.bool)
            ctx_slots = self.swa_backend.compute_slot_mapping(self.swa_backend.block_table, row_idx, pos, valid)
            self.draft_model.prefill_context_kv(sel_aux, ctx_slots, pos, self.swa_backend.kv_cache)

        # 2. 更新 GPU 权威长度（支持多 chunk Prefill 累积）。
        slots.gpu_seq_len.index_copy_(0, batch.req_slots.long(), batch.seq_lens)

        # 3. 非纯 Prefill 角色下，对已完成 Prompt 采样的请求立刻产出首批 K=7 草稿（Decode 首步即全速投机）。
        if self.context_kv_only or not sampled_req_slots or sampled_tokens is None:
            return
        keep_indices = [i for i, s in enumerate(sampled_req_slots) if slots.has_decode_budget(s)]
        if not keep_indices:
            return
        draft_slots_cpu = [sampled_req_slots[i] for i in keep_indices]
        req_slots_l = torch.tensor(draft_slots_cpu, dtype=torch.long, device=self.device)
        if len(keep_indices) == len(sampled_req_slots):
            bonus_toks = sampled_tokens
        else:
            sel = torch.tensor(keep_indices, dtype=torch.long, device=self.device)
            bonus_toks = sampled_tokens.index_select(0, sel)
        seq_lens = slots.gpu_seq_len.index_select(0, req_slots_l)
        all_greedy = slots.are_all_greedy(draft_slots_cpu)
        self._run_query_and_markov_eager(req_slots_l, seq_lens, bonus_toks, slots, save_draft_logits=not all_greedy)

    def prepare_verify_batch(
        self,
        req_slots_cpu: list[int],
        seq_lens_upper_cpu: list[int],
        slots: RequestSlots,
    ) -> StepBatch:
        assert self._verify_cu_seqlens is not None
        bs = len(req_slots_cpu)
        req_slots = torch.tensor(req_slots_cpu, dtype=torch.int32, device=self.device)
        req_slots_l = req_slots.long()

        base_len = slots.gpu_seq_len.index_select(0, req_slots_l)
        max_sl = slots.max_seq_len.index_select(0, req_slots_l)
        last_tok = slots.last_sampled_token.index_select(0, req_slots_l)
        drafts = slots.draft_tokens.index_select(0, req_slots_l)

        input_ids = torch.cat((last_tok.unsqueeze(1), drafts), dim=1).reshape(-1).long()
        raw_positions = base_len.unsqueeze(1) + self._q_offsets.unsqueeze(0)
        slot_valid_mask = (raw_positions < max_sl.unsqueeze(1)).reshape(-1)
        positions = raw_positions.clamp(min=0, max=self.max_model_len - 1).reshape(-1)
        seq_lens = (base_len + self._q).clamp(max=self.max_model_len).to(torch.int32)

        return StepBatch(
            input_ids=input_ids,
            positions=positions,
            req_slots=req_slots,
            cu_seqlens_q=self._verify_cu_seqlens[: bs + 1],
            seq_lens=seq_lens,
            logits_indices=self._empty_long,
            q_lens_cpu=[self._q] * bs,
            seq_lens_cpu=seq_lens_upper_cpu,
            req_slots_cpu=req_slots_cpu,
            is_decode=True,
            q_per_req=self._q,
            slot_valid_mask=slot_valid_mask,
        )

    def verify_and_draft(
        self,
        batch: StepBatch,
        hidden_states: torch.Tensor,
        aux_hidden: Optional[torch.Tensor],
        slots: RequestSlots,
        *,
        graph_bs: Optional[int],
        output_rank: int,
    ) -> VerifyResult:
        assert not self.context_kv_only and aux_hidden is not None
        ps = get_parallel_state()
        bs = len(batch.req_slots_cpu)
        req_slots = batch.req_slots
        req_slots_l = req_slots.long()

        seq_len_before = slots.gpu_seq_len.index_select(0, req_slots_l)
        max_sl = slots.max_seq_len.index_select(0, req_slots_l)
        rem = (max_sl - seq_len_before).clamp(min=1, max=self._q)

        # 1. Target Logits -> output_rank 执行拒绝采样（Greedy 快路径 / 全档 Logits 精确拒绝采样）-> 1 次紧凑 tp_broadcast。
        target_logits = self.target_model.compute_logits(hidden_states).view(bs, self._q, self.cfg.vocab_size)
        all_greedy = slots.are_all_greedy(batch.req_slots_cpu)

        if ps.rank == output_rank:
            drafts = slots.draft_tokens.index_select(0, req_slots_l)
            num_draft = slots.num_draft_tokens.index_select(0, req_slots_l)
            if all_greedy:
                target_ids = laoyao_ops.argmax_sample(target_logits.reshape(bs * self._q, self.cfg.vocab_size)).view(
                    bs, self._q
                )
                accepted_tokens, accepted_counts = laoyao_ops.dspark_rejection_sample(
                    drafts,
                    num_draft_tokens=num_draft,
                    target_token_ids=target_ids,
                )
            else:
                assert self.draft_logits is not None
                any_top_k, any_top_p, temps, top_k, top_p, seeds = slots.spec_sampling_params(
                    batch.req_slots_cpu, req_slots_l
                )
                draft_logits_b = self.draft_logits.index_select(0, req_slots_l)
                accepted_tokens, accepted_counts = laoyao_ops.dspark_rejection_sample(
                    drafts,
                    num_draft_tokens=num_draft,
                    target_logits=target_logits,
                    draft_logits=draft_logits_b,
                    temperatures=temps,
                    top_k=top_k if any_top_k else None,
                    top_p=top_p if any_top_p else None,
                    seeds=seeds,
                    pos=seq_len_before,
                    apply_temperature=True,
                )
            commit_lens = torch.minimum(accepted_counts + 1, rem).to(torch.int32)
            accepted_tokens = torch.where(
                self._q_offsets.unsqueeze(0) < commit_lens.unsqueeze(1), accepted_tokens, -1
            ).to(torch.int32)
            bonus_tokens = accepted_tokens.gather(1, (commit_lens - 1).long().unsqueeze(1)).squeeze(1).contiguous()
            if ps.tp_size > 1:
                packed = torch.cat(
                    (commit_lens.unsqueeze(1), bonus_tokens.unsqueeze(1), accepted_tokens), dim=1
                ).contiguous()
                ps.tp_broadcast(packed, src_global_rank=output_rank)
        else:
            packed = torch.empty((bs, self._q + 2), dtype=torch.int32, device=self.device)
            ps.tp_broadcast(packed, src_global_rank=output_rank)
            commit_lens = packed[:, 0].contiguous()
            bonus_tokens = packed[:, 1].contiguous()
            accepted_tokens = packed[:, 2:].contiguous()

        # 2. 副流异步启动 KDA RecoverSSM Commit（含 256 边界快照导出），与主线 Draft 完全重叠。
        if self.kda_backend is not None and self._kda_stream is not None:
            assert self._ev_verify_done is not None and self._ev_kda_done is not None
            self._ev_verify_done.record(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._kda_stream):
                self._kda_stream.wait_event(self._ev_verify_done)
                self.kda_backend.commit_verify(req_slots, seq_len_before, commit_lens)
                self._ev_kda_done.record(self._kda_stream)
            self._kda_pending = True

        # 3. 原地推进 GPU 权威序列长度与锚点 token。
        new_seq_len = (seq_len_before + commit_lens).to(torch.int32)
        slots.gpu_seq_len.index_copy_(0, req_slots_l, new_seq_len)
        slots.last_sampled_token.index_copy_(0, req_slots_l, bonus_tokens)

        # 4. 主线执行 Draft 3 阶段（命中静态图直接回放 DraftGraph，否则走 Eager）。
        if graph_bs is not None and graph_bs in self._draft_graphs:
            temps, seeds = slots.draft_temps_seeds(req_slots_l)
            raw_tok = bs * self._q
            self._cg_aux_hidden[:raw_tok].copy_(aux_hidden)  # type: ignore[index]
            self._cg_seq_len_before[:bs].copy_(seq_len_before)  # type: ignore[index]
            self._cg_commit_lens[:bs].copy_(commit_lens)  # type: ignore[index]
            self._cg_new_seq_len[:bs].copy_(new_seq_len)  # type: ignore[index]
            self._cg_bonus_tokens[:bs].copy_(bonus_tokens)  # type: ignore[index]
            self._cg_is_active[:bs].fill_(True)  # type: ignore[index]
            self._cg_temps[:bs].copy_(temps)  # type: ignore[index]
            self._cg_seeds[:bs].copy_(seeds)  # type: ignore[index]
            torch.index_select(self.swa_backend.block_table, 0, req_slots_l, out=self._cg_block_table[:bs])  # type: ignore[index]
            if bs < graph_bs:
                self._cg_commit_lens[bs:graph_bs].zero_()  # type: ignore[index]
                self._cg_is_active[bs:graph_bs].fill_(False)  # type: ignore[index]
                self._cg_bonus_tokens[bs:graph_bs].zero_()  # type: ignore[index]
                self._cg_temps[bs:graph_bs].zero_()  # type: ignore[index]
                self._cg_seeds[bs:graph_bs].zero_()  # type: ignore[index]
                self._cg_block_table[bs:graph_bs].zero_()  # type: ignore[index]

            self._draft_graphs[graph_bs].replay()
            slots.draft_tokens.index_copy_(0, req_slots_l, self._cg_draft_tokens[:bs])  # type: ignore[index]
            slots.num_draft_tokens.index_fill_(0, req_slots_l, self._k)
            if not all_greedy and self._is_output_rank:
                self.draft_logits.index_copy_(0, req_slots_l, self._cg_base_logits[:bs])  # type: ignore[union-attr,index]
        else:
            self._write_verify_context_kv(aux_hidden, req_slots_l, self.swa_backend.block_table, seq_len_before, commit_lens)
            self._run_query_and_markov_eager(
                req_slots_l, new_seq_len, bonus_tokens, slots, save_draft_logits=not all_greedy
            )

        return VerifyResult(
            accepted_tokens=accepted_tokens,
            commit_lens=commit_lens,
            bonus_tokens=bonus_tokens,
            confirmed_ends=new_seq_len,
        )

    def on_dummy_decode_step(self) -> None:
        if self.kda_backend is not None and self.kda_backend.cross_dp and self._kda_stream is not None:
            assert self._ev_verify_done is not None and self._ev_kda_done is not None
            self._ev_verify_done.record(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._kda_stream):
                self._kda_stream.wait_event(self._ev_verify_done)
                self.kda_backend.commit_verify_dummy()
                self._ev_kda_done.record(self._kda_stream)
            self._kda_pending = True

    def close(self) -> None:
        self.sync_before_target_step()
        if self._draft_graphs:
            torch.cuda.synchronize(self.device)
            self._draft_graphs.clear()
        self.draft_logits = None
        self._cg_base_logits = None
        self._cg_aux_hidden = None
