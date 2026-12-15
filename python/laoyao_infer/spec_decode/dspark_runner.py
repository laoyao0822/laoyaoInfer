"""DSpark Speculator: GPU-autonomous verify, rejection sampling, async KDA commit, and Draft CUDA Graphs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Sequence

import laoyao_ops
import torch
import torch.nn as nn

from laoyao_infer.attention.base import AttentionBackend
from laoyao_infer.attention.kda_attn import KdaBackend
from laoyao_infer.distributed.parallel_state import cuda_stream_priorities, get_parallel_state
from laoyao_infer.kernels.draft_logits_copy import copy_stochastic_draft_logits
from laoyao_infer.spec_decode.base import Speculator, VerifyResult
from laoyao_infer.spec_decode.config import DSparkConfig
from laoyao_infer.spec_decode.dspark_backend import DraftSwaAttnBackend
from laoyao_infer.spec_decode.dspark_model import Qwen3DSparkModel
from laoyao_infer.weights.dummy_loader import initialize_dummy_weights
from laoyao_infer.weights.weight_loader import iter_safetensors_weights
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
        load_format: str = "auto",
        rejection_method: str = "strict",
    ) -> None:
        if rejection_method not in ("strict", "block"):
            raise ValueError(f"unsupported rejection_method: {rejection_method!r} (expected 'strict' or 'block')")
        ps = get_parallel_state()
        self.cfg = config
        self.role = role
        self.rejection_method = rejection_method
        self.context_kv_only = role == "prefill"
        self.target_model = target_model
        self.kda_backend = kda_backend
        self.max_model_len = max_model_len
        self.dtype = dtype
        self.device = device
        self.output_rank = output_rank
        self._is_output_rank = ps.rank == output_rank

        self._k = config.num_speculative_tokens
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
        if load_format == "dummy":
            initialize_dummy_weights(self.draft_model)
        elif load_format == "auto":
            self.draft_model.load_weights(
                iter_safetensors_weights(
                    model_path,
                    key_filter=self.draft_model.should_load_weight,
                    rank=ps.rank,
                    world_size=ps.world_size,
                )
            )
        else:
            raise ValueError(f"unsupported load_format: {load_format!r}")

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

        # KDA RecoverSSM 副流异步提交（低优先级，避免与高优主线 DSpark Draft 争抢 SM）。
        bg_prio, _, _ = cuda_stream_priorities(device)
        self._kda_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=device, priority=bg_prio)
            if (kda_backend is not None and not self.context_kv_only)
            else None
        )
        self._ev_verify_done: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if self._kda_stream is not None else None
        )
        self._ev_kda_done: Optional[torch.cuda.Event] = (
            torch.cuda.Event(blocking=True) if self._kda_stream is not None else None
        )
        self._ev_kda_done_cg: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if self._kda_stream is not None else None
        )
        self._kda_pending = False
        self._row_ids_buf: Optional[torch.Tensor] = None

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
        return ws

    def init_post_kv(self, max_reqs: int, max_model_len: int, page_size: int) -> None:
        del max_model_len
        self._verify_cu_seqlens = torch.arange(
            0, (max_reqs + 1) * self._q, self._q, dtype=torch.int32, device=self.device
        )
        self._max_swa_block_tokens = self.swa_backend.max_blocks_per_req * page_size
        if not self.context_kv_only:
            self._step_tok_buf = torch.empty((self._k, max_reqs), dtype=torch.int32, device=self.device)
            self._row_ids_buf = torch.arange(max_reqs, dtype=torch.long, device=self.device)
            if self._is_output_rank:
                self.draft_logits = torch.empty(
                    (max_reqs + 1, self._k, self.cfg.draft_vocab_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                # 预编译 Triton 掩码搬运核（slot=0/temp=0 零写入空跑），避免 CUDA Graph 捕获期间触发 JIT。
                warm_slot = torch.zeros((1,), dtype=torch.int32, device=self.device)
                warm_temp = torch.zeros((1,), dtype=torch.float32, device=self.device)
                warm_buf = torch.empty((1, self._k, self.cfg.draft_vocab_size), dtype=torch.bfloat16, device=self.device)
                copy_stochastic_draft_logits(self.draft_logits, warm_buf, warm_slot, warm_temp, is_gather=True)
                copy_stochastic_draft_logits(warm_buf, self.draft_logits, warm_slot, warm_temp, is_gather=False)

    def _run_markov_chain(
        self,
        bonus_tokens: torch.Tensor,
        base_logits: torch.Tensor,
        new_seq_len: torch.Tensor,
        temps: Optional[torch.Tensor],
        seeds: Optional[torch.Tensor],
        out_tokens: torch.Tensor,
        *,
        write_draft_logits: bool,
    ) -> None:
        assert self.draft_model.markov_w1 is not None and self.draft_model.markov_w2 is not None
        assert self._step_tok_buf is not None
        bs = bonus_tokens.shape[0]
        w1 = self.draft_model.markov_w1
        w2 = self.draft_model.markov_w2
        pos_t = (
            (new_seq_len.unsqueeze(1) + self._k_offsets.unsqueeze(0)).transpose(0, 1).contiguous()
            if temps is not None
            else None
        )
        prev_cur = bonus_tokens
        for i in range(self._k):
            step_seeds = None if seeds is None else (seeds if i == 0 else torch.bitwise_xor(seeds, i << 32))
            out_tok_i = self._step_tok_buf[i, :bs]
            logits_i = base_logits[:, i, :]
            laoyao_ops.dspark_markov_sample_step(
                prev_cur,
                w1,
                w2,
                logits_i,
                temperatures=temps,
                seeds=step_seeds,
                pos=None if pos_t is None else pos_t[i],
                apply_temperature=temps is not None,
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
        temps: Optional[torch.Tensor],
        seeds: Optional[torch.Tensor],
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

    def supports_unified_cuda_graph(self) -> bool:
        return not self.context_kv_only

    def prepare_graph_verify_batch(
        self,
        bs: int,
        cg_req_slots: torch.Tensor,
        cg_input_ids: torch.Tensor,
        cg_positions: torch.Tensor,
        cg_seq_lens: torch.Tensor,
        cg_slot_valid_mask: torch.Tensor,
        cg_is_padding: torch.Tensor,
        slots: RequestSlots,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage 0 inside Unified Decode CUDA Graph: derive Target Verify inputs purely on GPU."""
        req_slots_l = cg_req_slots.long()
        active = cg_req_slots > 0
        base_len = slots.gpu_seq_len.index_select(0, req_slots_l)
        max_sl = slots.max_seq_len.index_select(0, req_slots_l)
        last_tok = slots.last_sampled_token.index_select(0, req_slots_l)
        drafts = slots.draft_tokens.index_select(0, req_slots_l)

        cg_input_ids.copy_(torch.cat((last_tok.unsqueeze(1), drafts), dim=1).reshape(-1).long())
        raw_positions = base_len.unsqueeze(1) + self._q_offsets.unsqueeze(0)
        cg_slot_valid_mask.copy_((active.unsqueeze(1) & (raw_positions < max_sl.unsqueeze(1))).reshape(-1))
        cg_positions.copy_(
            torch.where(active.unsqueeze(1), raw_positions.clamp(min=0, max=self.max_model_len - 1), 0).reshape(-1)
        )
        cg_seq_lens.copy_(
            torch.where(active, (base_len + self._q).clamp(max=self.max_model_len), 0).to(torch.int32)
        )
        cg_is_padding.copy_((~active).repeat_interleave(self._q))
        return active, base_len, max_sl

    def run_graph_verify_and_draft(
        self,
        bs: int,
        cg_req_slots: torch.Tensor,
        active: torch.Tensor,
        base_len: torch.Tensor,
        max_sl: torch.Tensor,
        hidden_states: torch.Tensor,
        aux_hidden: Optional[torch.Tensor],
        slots: RequestSlots,
        packed_out: torch.Tensor,
        *,
        output_rank: int,
        hisparse_executors: Sequence[Any] = (),
        all_greedy: bool = False,
    ) -> None:
        """Stage 2 + 3 inside Unified Decode CUDA Graph: Verify, Reject, forked KDA/HiSparse, and Draft."""
        assert not self.context_kv_only and aux_hidden is not None and self._row_ids_buf is not None
        ps = get_parallel_state()
        req_slots_l = cg_req_slots.long()
        rem = (max_sl - base_len).clamp(min=1, max=self._q)

        # 1. Target Logits -> AOT 拒绝采样（Greedy 图免全词表 logits 读/写与搬运；随机图走全档精确拒绝采样）。
        target_logits = self.target_model.compute_logits(hidden_states).view(bs, self._q, self.cfg.vocab_size)
        temps: Optional[torch.Tensor] = None
        seeds: Optional[torch.Tensor] = None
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
                temps, top_k, top_p, seeds = slots.all_sampling_params(req_slots_l)
                draft_logits_b = torch.empty(
                    (bs, self._k, self.cfg.draft_vocab_size), dtype=self.draft_logits.dtype, device=self.device
                )
                copy_stochastic_draft_logits(self.draft_logits, draft_logits_b, cg_req_slots, temps, is_gather=True)
                accepted_tokens, accepted_counts = laoyao_ops.dspark_rejection_sample(
                    drafts,
                    num_draft_tokens=num_draft,
                    target_logits=target_logits,
                    draft_logits=draft_logits_b,
                    temperatures=temps,
                    top_k=top_k,
                    top_p=top_p,
                    seeds=seeds,
                    pos=base_len,
                    apply_temperature=True,
                    method=self.rejection_method,
                )
            commit_lens = torch.where(active, torch.minimum(accepted_counts + 1, rem), 0).to(torch.int32)
            accepted_tokens = torch.where(
                self._q_offsets.unsqueeze(0) < commit_lens.unsqueeze(1), accepted_tokens, -1
            ).to(torch.int32)
            bonus_idx = (commit_lens - 1).clamp(min=0).long().unsqueeze(1)
            bonus_tokens = torch.where(active, accepted_tokens.gather(1, bonus_idx).squeeze(1), 0).contiguous()
            if ps.tp_size > 1:
                packed_tp = torch.cat(
                    (commit_lens.unsqueeze(1), bonus_tokens.unsqueeze(1), accepted_tokens), dim=1
                ).contiguous()
                ps.tp_broadcast(packed_tp, src_global_rank=output_rank)
        else:
            if not all_greedy:
                temps, seeds = slots.draft_temps_seeds(req_slots_l)
            packed_tp = torch.empty((bs, self._q + 2), dtype=torch.int32, device=self.device)
            ps.tp_broadcast(packed_tp, src_global_rank=output_rank)
            commit_lens = packed_tp[:, 0].contiguous()
            bonus_tokens = packed_tp[:, 1].contiguous()
            accepted_tokens = packed_tp[:, 2:].contiguous()

        # 2. 原地推进 GPU 权威序列长度与锚点 token，并直接填充静态输出打包缓冲 [bs, 2 + Q]。
        new_seq_len = torch.where(active, base_len + commit_lens, 0).to(torch.int32)
        slots.gpu_seq_len.index_copy_(0, req_slots_l, new_seq_len)
        slots.last_sampled_token.index_copy_(0, req_slots_l, bonus_tokens)
        packed_out[:, 0].copy_(new_seq_len)
        packed_out[:, 1].copy_(commit_lens)
        packed_out[:, 2:].copy_(accepted_tokens)

        # 3. 图内延迟提交 KDA 主槽（下步 verify JIT 折叠），仅在开启 Decode 前缀快照时在副流导出边界快照。
        kda_forked = False
        if self.kda_backend is not None:
            self.kda_backend.record_deferred_commit(cg_req_slots, active, commit_lens)
            if self.kda_backend.decode_checkpoints_enabled and self._ev_kda_done_cg is not None:
                kda_forked = self._fork_kda_commit(
                    self.kda_backend.prepare_commit_verify(
                        cg_req_slots, base_len, commit_lens, in_graph=True, graph_bs=bs, boundary_only=True
                    ),
                    self._ev_kda_done_cg,
                )

        forked_hs: list[Any] = []
        for hs in hisparse_executors:
            if hs.fork_mirror_decode_in_graph(cg_req_slots, base_len, commit_lens, q_per_req=self._q):
                forked_hs.append(hs)

        swa_bt = self.swa_backend.block_table.index_select(0, req_slots_l)
        row_ids = self._row_ids_buf[:bs]
        self._write_verify_context_kv(aux_hidden, row_ids, swa_bt, base_len, commit_lens)
        draft_out = torch.empty((bs, self._k), dtype=torch.int32, device=self.device)
        write_logits = (not all_greedy) and self._is_output_rank and self.draft_logits is not None
        logits_buf = self._draft_from_anchor(
            bs,
            row_ids,
            swa_bt,
            new_seq_len,
            bonus_tokens,
            active,
            temps,
            seeds,
            draft_out,
            None,
            write_draft_logits=write_logits,
        )
        slots.draft_tokens.index_copy_(0, req_slots_l, torch.where(active.unsqueeze(1), draft_out, 0))
        slots.num_draft_tokens.index_copy_(0, req_slots_l, torch.where(active, self._k, 0).to(torch.int32))
        if write_logits and self.draft_logits is not None:
            assert temps is not None
            copy_stochastic_draft_logits(logits_buf, self.draft_logits, cg_req_slots, temps, is_gather=False)

        # 4. 副流在结束捕图前汇回主流（KDA/HiSparse 远短于 Draft，关键路径零新增延迟，且保证图完即全量落盘）。
        if kda_forked:
            assert self._ev_kda_done_cg is not None
            torch.cuda.current_stream(self.device).wait_event(self._ev_kda_done_cg)
        for hs in forked_hs:
            hs.join_mirror_decode_in_graph()

    def _fork_kda_commit(self, prepared_kda: Any, done_event: torch.cuda.Event) -> bool:
        """Fork local RecoverSSM commit onto low-priority `_kda_stream` after main-stream metadata AG."""
        if prepared_kda is None or self.kda_backend is None or self._kda_stream is None:
            return False
        assert self._ev_verify_done is not None
        for t in prepared_kda:
            if t is not None:
                t.record_stream(self._kda_stream)
        self._ev_verify_done.record(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._kda_stream):
            self._kda_stream.wait_event(self._ev_verify_done)
            self.kda_backend.launch_commit_verify(prepared_kda)
            done_event.record(self._kda_stream)
        return True

    def sync_before_target_step(self) -> None:
        if self._kda_pending:
            assert self._ev_kda_done is not None
            torch.cuda.current_stream(self.device).wait_event(self._ev_kda_done)
            self._kda_pending = False

    @property
    def side_stream_done_event(self) -> Optional[torch.cuda.Event]:
        return self._ev_kda_done if self._kda_pending else None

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
            copy_stochastic_draft_logits(
                logits_buf, self.draft_logits, req_slots_l.to(torch.int32), temps, is_gather=False
            )

    def select_prefill_context_indices_cpu(
        self,
        batch: StepBatch,
        slots: RequestSlots,
    ) -> Optional[torch.Tensor]:
        """Compute Draft SWA tail-window indices on CPU (returns None when all tokens kept)."""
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
            return torch.empty((0,), dtype=torch.long)
        if len(spans) == 1:
            return torch.arange(spans[0][0], spans[0][1], dtype=torch.long)
        return torch.cat([torch.arange(s, e, dtype=torch.long) for s, e in spans])

    def select_prefill_context_indices(
        self,
        batch: StepBatch,
        slots: RequestSlots,
    ) -> Optional[torch.Tensor]:
        """Keep only Draft SWA tail-window tokens needed by prompt Decode or this step's KDA prefix checkpoint."""
        cpu_idx = self.select_prefill_context_indices_cpu(batch, slots)
        if cpu_idx is None:
            return None
        if cpu_idx.numel() == 0:
            return self._empty_long
        return cpu_idx.to(self.device, non_blocking=True)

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
                draft_logits_b = torch.empty(
                    (bs, self._k, self.cfg.draft_vocab_size), dtype=self.draft_logits.dtype, device=self.device
                )
                copy_stochastic_draft_logits(self.draft_logits, draft_logits_b, req_slots, temps, is_gather=True)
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
                    method=self.rejection_method,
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

        # 2. 延迟提交 KDA 主槽（下步 verify JIT 折叠）；仅开启 Decode 前缀快照时在副流导出边界快照。
        if self.kda_backend is not None:
            self.kda_backend.record_deferred_commit(req_slots, None, commit_lens)
            if self.kda_backend.decode_checkpoints_enabled and self._ev_kda_done is not None:
                if self._fork_kda_commit(
                    self.kda_backend.prepare_commit_verify(req_slots, seq_len_before, commit_lens, boundary_only=True),
                    self._ev_kda_done,
                ):
                    self._kda_pending = True

        # 3. 原地推进 GPU 权威序列长度与锚点 token。
        new_seq_len = (seq_len_before + commit_lens).to(torch.int32)
        slots.gpu_seq_len.index_copy_(0, req_slots_l, new_seq_len)
        slots.last_sampled_token.index_copy_(0, req_slots_l, bonus_tokens)

        # 4. Eager 路径执行 Draft 3 阶段（Full CUDA Graph 路径已并入统一单图，不走此分支）。
        self._write_verify_context_kv(aux_hidden, req_slots_l, self.swa_backend.block_table, seq_len_before, commit_lens)
        self._run_query_and_markov_eager(
            req_slots_l, new_seq_len, bonus_tokens, slots, save_draft_logits=not all_greedy
        )

        return VerifyResult(
            accepted_tokens=accepted_tokens,
            commit_lens=commit_lens,
            bonus_tokens=bonus_tokens,
            confirmed_ends=new_seq_len,
            seq_len_before=seq_len_before,
        )

    def on_dummy_decode_step(self) -> None:
        if (
            self.kda_backend is not None
            and self.kda_backend.cross_dp
            and self.kda_backend.decode_checkpoints_enabled
            and self._ev_kda_done is not None
        ):
            if self._fork_kda_commit(self.kda_backend.prepare_commit_verify_dummy(boundary_only=True), self._ev_kda_done):
                self._kda_pending = True

    def close(self) -> None:
        self.sync_before_target_step()
        self.draft_logits = None
