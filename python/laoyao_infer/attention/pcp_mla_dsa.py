"""Page-level AllGatherKV Prefill Context Parallelism executor for NoPE MLA + DSA."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Optional

import laoyao_ops
from laoyao_ops import KVCacheFormat
import torch

from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.distributed.pcp_layout import PcpStepLayout, _cat_to_dev
from laoyao_infer.worker.forward_context import StepBatch, get_forward_context

if TYPE_CHECKING:
    from laoyao_infer.attention.mla_dsa_attn import MlaDsaAttention, MlaDsaBackend

_MLA_LATENT_DIM = 576
_DSA_FUSED_PREFILL_HEADS = 32
_DSA_INDEX_HEAD_DIM = 128


@dataclass
class PcpMlaDsaMetadata:
    """Per-step precomputed indices shared across all 24 MLA+DSA layers under PCP."""

    total_ws_pages: int                  # logical workspace pages (slot 0 = sink, slots 1..total_ws_pages active)
    max_seq_len_cpu: int
    seq_lens: torch.Tensor               # int32 [B]
    ws_bt: torch.Tensor                  # int32 [B, max_tot_pages] mapping logical page -> ws slot
    # History page AllGather indices (hist_k_per_rank == 0 when all requests start at pos 0)
    hist_k_per_rank: int
    hist_local_phys: torch.Tensor                  # int64 [n_local_hist] physical slots in MLA pool
    hist_local_idx_phys: Optional[torch.Tensor]    # int64 [n_local_hist] physical slots in INDEXER_K pool
    hist_gather_src: torch.Tensor                  # int64 [H_pages] flat indices into [CP * hist_k_per_rank]
    hist_ws_dst: torch.Tensor                      # int64 [H_pages] workspace page slots
    # New token scatter into logical workspace & owned-page persistence into local pools
    new_ws_pages: torch.Tensor                     # int64 [T_global] workspace page slot per global new token
    new_tok_offsets: torch.Tensor                  # int64 [T_global] intra-page offset per global new token
    persist_src_ws: torch.Tensor                   # int64 [n_owned_new_pages] workspace page slots owned by this CP rank
    persist_dst_phys: torch.Tensor                 # int64 [n_owned_new_pages] local MLA pool slots
    persist_dst_idx_phys: Optional[torch.Tensor]   # int64 [n_owned_new_pages] local INDEXER_K pool slots
    # Local Zigzag query attention indices
    local_positions: torch.Tensor        # int32 [local_valid]
    local_q_token_to_seq: torch.Tensor   # int32 [local_valid]
    cu_kv_lens: torch.Tensor             # int32 [B + 1]
    kv_token_to_seq: torch.Tensor        # int32 [sum(seq_lens)]
    local_cu_seqlen_ks: torch.Tensor     # int32 [local_valid]
    local_cu_seqlen_ke: torch.Tensor     # int32 [local_valid]


class PcpMlaDsaExecutor:
    """Executes page-striped AllGatherKV MLA+DSA Prefill using existing SM103 AOT kernels."""

    def __init__(self, backend: MlaDsaBackend) -> None:
        self.backend = backend
        self._ws_raw: Optional[torch.Tensor] = None
        self._local_slots_cache: dict[int, torch.Tensor] = {}

    def release(self) -> None:
        self._ws_raw = None
        self._local_slots_cache.clear()

    def _get_local_slots(self, n: int) -> torch.Tensor:
        t = self._local_slots_cache.get(n)
        if t is None:
            t = torch.arange(n, dtype=torch.int32, device=self.backend.device)
            self._local_slots_cache[n] = t
        return t

    def _get_workspace(self, total_ws_pages: int, page_bytes: int) -> torch.Tensor:
        need = total_ws_pages + 1
        if self._ws_raw is None or self._ws_raw.shape[0] < need or self._ws_raw.shape[1] != page_bytes:
            self._ws_raw = torch.empty((need, page_bytes), dtype=torch.uint8, device=self.backend.device)
            self._ws_raw[0].zero_()
        return self._ws_raw[:need]

    def prepare_metadata(
        self,
        global_batch: StepBatch,
        pcp_layout: PcpStepLayout,
        block_table: torch.Tensor,
        idx_block_table: Optional[torch.Tensor] = None,
    ) -> PcpMlaDsaMetadata:
        dev = self.backend.device
        page_size = self.backend.page_size
        cp_size = pcp_layout.cp_size
        cp_rank = pcp_layout.cp_rank
        bs = len(global_batch.q_lens_cpu)
        max_seq_len = max(global_batch.seq_lens_cpu) if global_batch.seq_lens_cpu else 0
        max_tot_pages = max(1, math.ceil(max_seq_len / page_size))

        ws_bt_cpu = torch.zeros((bs, max_tot_pages), dtype=torch.int32)
        ws_cursor = 1  # slot 0 永久留作 padding sink

        ws_bases_cpu: list[int] = []
        hist_ws_by_rank: list[list[torch.Tensor]] = [[] for _ in range(cp_size)]
        my_hist_slots_parts: list[torch.Tensor] = []
        my_hist_m_parts: list[torch.Tensor] = []
        persist_src_ws_parts: list[torch.Tensor] = []
        persist_req_slots_parts: list[torch.Tensor] = []
        persist_local_m_parts: list[torch.Tensor] = []

        cu_kv_cpu: list[int] = [0]

        for req_i, (slot, ql, sl) in enumerate(
            zip(global_batch.req_slots_cpu, global_batch.q_lens_cpu, global_batch.seq_lens_cpu)
        ):
            begin = sl - ql
            tot_pages = math.ceil(sl / page_size)
            hist_pages = math.ceil(begin / page_size)
            first_new_page = begin // page_size
            ws_base = ws_cursor
            ws_cursor += tot_pages
            ws_bases_cpu.append(ws_base)

            if tot_pages > 0:
                ws_bt_cpu[req_i, :tot_pages] = torch.arange(ws_base, ws_base + tot_pages, dtype=torch.int32)
            if hist_pages > 0:
                for r in range(cp_size):
                    if r >= hist_pages:
                        break
                    g_r = torch.arange(r, hist_pages, cp_size, dtype=torch.int64)
                    hist_ws_by_rank[r].append(ws_base + g_r)
                    if r == cp_rank:
                        my_hist_slots_parts.append(torch.full((g_r.shape[0],), slot, dtype=torch.int64))
                        my_hist_m_parts.append(torch.div(g_r, cp_size, rounding_mode="floor"))

            first_owned = first_new_page + ((cp_rank - first_new_page) % cp_size)
            if first_owned < tot_pages:
                g_owned = torch.arange(first_owned, tot_pages, cp_size, dtype=torch.int64)
                persist_src_ws_parts.append(ws_base + g_owned)
                persist_req_slots_parts.append(torch.full((g_owned.shape[0],), slot, dtype=torch.int64))
                persist_local_m_parts.append(torch.div(g_owned, cp_size, rounding_mode="floor"))

            cu_kv_cpu.append(cu_kv_cpu[-1] + sl)

        empty_l = torch.empty((0,), dtype=torch.long, device=dev)
        hist_rank_ws = [
            (parts[0] if len(parts) == 1 else torch.cat(parts)) if parts else None
            for parts in hist_ws_by_rank
        ]
        hist_k = max((int(t.shape[0]) for t in hist_rank_ws if t is not None), default=0)
        hist_local_idx_phys: Optional[torch.Tensor] = empty_l if idx_block_table is not None else None
        if hist_k > 0:
            if my_hist_slots_parts:
                h_slots = _cat_to_dev(my_hist_slots_parts, dev)
                h_m = _cat_to_dev(my_hist_m_parts, dev)
                hist_local_phys = block_table[h_slots, h_m].long()
                if idx_block_table is not None:
                    hist_local_idx_phys = idx_block_table[h_slots, h_m].long()
            else:
                hist_local_phys = empty_l
            src_parts: list[torch.Tensor] = []
            dst_parts: list[torch.Tensor] = []
            for r, ws_t in enumerate(hist_rank_ws):
                if ws_t is not None:
                    src_parts.append(torch.arange(r * hist_k, r * hist_k + ws_t.shape[0], dtype=torch.int64))
                    dst_parts.append(ws_t)
            hist_gather_src = _cat_to_dev(src_parts, dev)
            hist_ws_dst = _cat_to_dev(dst_parts, dev)
        else:
            hist_local_phys = empty_l
            hist_gather_src = empty_l
            hist_ws_dst = empty_l

        persist_dst_idx_phys: Optional[torch.Tensor] = empty_l if idx_block_table is not None else None
        if persist_src_ws_parts:
            p_slots = _cat_to_dev(persist_req_slots_parts, dev)
            p_m = _cat_to_dev(persist_local_m_parts, dev)
            persist_dst_phys = block_table[p_slots, p_m].long()
            if idx_block_table is not None:
                persist_dst_idx_phys = idx_block_table[p_slots, p_m].long()
            persist_src_ws = _cat_to_dev(persist_src_ws_parts, dev)
        else:
            persist_dst_phys = empty_l
            persist_src_ws = empty_l

        if global_batch.positions.numel() > 0:
            ws_bases_t = torch.tensor(ws_bases_cpu, dtype=torch.int64, device=dev)
            q_lens_t = torch.tensor(global_batch.q_lens_cpu, dtype=torch.int64, device=dev)
            pos_i64 = global_batch.positions.to(torch.int64)
            new_ws_pages = torch.repeat_interleave(ws_bases_t, q_lens_t) + torch.div(
                pos_i64, page_size, rounding_mode="floor"
            )
            new_tok_offsets = torch.remainder(pos_i64, page_size)
        else:
            new_ws_pages = empty_l
            new_tok_offsets = empty_l

        cu_kv_t = torch.tensor(cu_kv_cpu, dtype=torch.int32, device=dev)
        if pcp_layout.local_valid_tokens > 0:
            local_ks = cu_kv_t.index_select(0, pcp_layout.local_q_token_to_seq.long())
            local_ke = local_ks + pcp_layout.local_positions + 1
        else:
            empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
            local_ks = empty_i32
            local_ke = empty_i32

        kv_tok_to_seq = torch.repeat_interleave(
            torch.arange(bs, dtype=torch.int32, device=dev), global_batch.seq_lens
        )
        return PcpMlaDsaMetadata(
            total_ws_pages=ws_cursor - 1,
            max_seq_len_cpu=max_seq_len,
            seq_lens=global_batch.seq_lens,
            ws_bt=ws_bt_cpu.to(dev, non_blocking=True),
            hist_k_per_rank=hist_k,
            hist_local_phys=hist_local_phys,
            hist_local_idx_phys=hist_local_idx_phys,
            hist_gather_src=hist_gather_src,
            hist_ws_dst=hist_ws_dst,
            new_ws_pages=new_ws_pages,
            new_tok_offsets=new_tok_offsets,
            persist_src_ws=persist_src_ws,
            persist_dst_phys=persist_dst_phys,
            persist_dst_idx_phys=persist_dst_idx_phys,
            local_positions=pcp_layout.local_positions,
            local_q_token_to_seq=pcp_layout.local_q_token_to_seq,
            cu_kv_lens=cu_kv_t,
            kv_token_to_seq=kv_tok_to_seq,
            local_cu_seqlen_ks=local_ks,
            local_cu_seqlen_ke=local_ke,
        )

    def forward_layer(
        self,
        layer: MlaDsaAttention,
        q_a_raw: torch.Tensor,
        c_kv_raw: torch.Tensor,
        k_pe: torch.Tensor,
        idx_k_raw: Optional[torch.Tensor],
        idx_weights: Optional[torch.Tensor],
        meta: PcpMlaDsaMetadata,
        pcp_layout: PcpStepLayout,
    ) -> torch.Tensor:
        ps = get_parallel_state()
        backend = self.backend
        dev = backend.device
        page_size = backend.page_size
        num_tokens = q_a_raw.shape[0]
        mla_raw_pool = backend.mla_raw_pools[layer.local_layer_idx]
        idx_raw_pool = backend.idx_raw_pools[layer.local_layer_idx] if backend.idx_raw_pools else None
        mla_page_bytes, idx_page_bytes = backend._page_layout(page_size)
        page_stride = mla_page_bytes + idx_page_bytes
        mla_row_b = backend._mla_row_bytes
        idx_row_b = backend._idx_row_bytes
        # 16B 对齐确保 dsa_fused_prologue 命中 4-CTA 快速路径（mla_ok_fast & idx_ok_fast）。
        packed_row_b = (mla_row_b + idx_row_b + 15) & ~15

        # 1. 本地 Zigzag prologue：1-token block 紧凑写入 [P, mla_row | idx_row]。
        local_packed = torch.empty((num_tokens, packed_row_b), dtype=torch.uint8, device=dev)
        local_slots = self._get_local_slots(num_tokens)
        idx_q: Optional[torch.Tensor] = None
        if layer.has_dsa:
            assert idx_k_raw is not None and idx_weights is not None
            mla_scratch = torch.as_strided(local_packed, (num_tokens, 1, mla_row_b), (packed_row_b, mla_row_b, 1))
            idx_scratch = torch.as_strided(
                local_packed,
                (num_tokens, 1, idx_row_b),
                (packed_row_b, idx_row_b, 1),
                storage_offset=mla_row_b,
            )
            q_latent, _ = laoyao_ops.dsa_fused_prologue(
                q_a_raw,
                c_kv_raw,
                k_pe,
                idx_k_raw,
                layer.q_a_layernorm.weight,
                layer.kv_a_layernorm.weight,
                layer.indexer_k_norm.weight,  # type: ignore[union-attr]
                layer.indexer_k_norm.bias,  # type: ignore[union-attr]
                layer.rms_norm_eps,
                None,
                mla_scratch,
                local_slots,
                idx_scratch,
                local_slots,
                mla_kv_format=backend.mla_kv_format,
                index_kv_format=backend.index_kv_format,
                mla_k_scale=backend.mla_k_scale,
            )
            q_out = layer.q_proj(q_latent)
            q_full = q_out[:, : layer._local_q_dim].unflatten(1, (layer.local_num_heads, layer.qk_head_dim))
            idx_q = q_out[:, layer._local_q_dim : layer._local_q_dim + layer._index_q_dim].unflatten(
                1, (layer.index_num_heads, layer.index_head_dim)
            )
        else:
            q_latent, c_kv = laoyao_ops.fused_q_kv_rmsnorm(
                q_a_raw, c_kv_raw, layer.q_a_layernorm.weight, layer.kv_a_layernorm.weight, eps=layer.rms_norm_eps
            )
            if backend.mla_kv_format == KVCacheFormat.BF16:
                mla_scratch = torch.as_strided(
                    local_packed.view(torch.bfloat16),
                    (num_tokens, 1, _MLA_LATENT_DIM),
                    (packed_row_b // 2, _MLA_LATENT_DIM, 1),
                )
            else:
                mla_scratch = torch.as_strided(local_packed, (num_tokens, 1, mla_row_b), (packed_row_b, mla_row_b, 1))
            laoyao_ops.mla_kv_cache_insert(
                c_kv,
                k_pe,
                mla_scratch,
                local_slots,
                kv_format=backend.mla_kv_format,
                k_scale=backend.mla_k_scale,
            )
            q_full = layer.q_proj(q_latent).view(num_tokens, layer.local_num_heads, layer.qk_head_dim)

        # 2. 构造共享逻辑页工作区：History 页 AllGather（若有前缀命中/前序 chunk）+ New token AllGather 写入。
        ws_raw = self._get_workspace(meta.total_ws_pages, page_stride)
        w_slots = ws_raw.shape[0]
        if meta.hist_k_per_rank > 0:
            n_my = meta.hist_local_phys.numel()
            local_hist = torch.zeros((meta.hist_k_per_rank, page_stride), dtype=torch.uint8, device=dev)
            if n_my > 0:
                local_hist[:n_my, :mla_page_bytes].copy_(mla_raw_pool.index_select(0, meta.hist_local_phys))
                if idx_raw_pool is not None and meta.hist_local_idx_phys is not None:
                    local_hist[:n_my, mla_page_bytes:].copy_(idx_raw_pool.index_select(0, meta.hist_local_idx_phys))
            gathered_hist = ps.cp_all_gather(local_hist)
            ws_raw.index_copy_(0, meta.hist_ws_dst, gathered_hist.index_select(0, meta.hist_gather_src))

        global_packed = pcp_layout.gather_to_global(local_packed)
        # 所有 CP 集合通信已结束，进入无通信的持久化 + DSA Indexer + Sparse MLA 窗口，启动 24-CTA SE 权重预取。
        get_forward_context().start_aux_prefetch()
        ws_mla_u8 = torch.as_strided(ws_raw, (w_slots, page_size, mla_row_b), (page_stride, mla_row_b, 1))
        ws_mla_u8[meta.new_ws_pages, meta.new_tok_offsets] = global_packed[:, :mla_row_b]
        if idx_row_b > 0:
            idx_data_b = _DSA_INDEX_HEAD_DIM // 2 if backend.index_kv_format == KVCacheFormat.MXFP4 else _DSA_INDEX_HEAD_DIM
            idx_scale_b = idx_row_b - idx_data_b
            ws_idx_data = torch.as_strided(
                ws_raw,
                (w_slots, page_size, idx_data_b),
                (page_stride, idx_data_b, 1),
                storage_offset=mla_page_bytes,
            )
            ws_idx_scale = torch.as_strided(
                ws_raw,
                (w_slots, page_size, idx_scale_b),
                (page_stride, idx_scale_b, 1),
                storage_offset=mla_page_bytes + page_size * idx_data_b,
            )
            ws_idx_data[meta.new_ws_pages, meta.new_tok_offsets] = global_packed[:, mla_row_b : mla_row_b + idx_data_b]
            ws_idx_scale[meta.new_ws_pages, meta.new_tok_offsets] = global_packed[
                :, mla_row_b + idx_data_b : mla_row_b + idx_row_b
            ]

        # 3. 仅将归属本 CP rank 的新页（g % CP == cp_rank）持久化回本卡独立 MLA_KV 与 INDEXER_K 物理池。
        if meta.persist_dst_phys.numel() > 0:
            owned_ws = ws_raw.index_select(0, meta.persist_src_ws)
            mla_raw_pool.index_copy_(0, meta.persist_dst_phys, owned_ws[:, :mla_page_bytes])
            if idx_raw_pool is not None and meta.persist_dst_idx_phys is not None:
                idx_raw_pool.index_copy_(0, meta.persist_dst_idx_phys, owned_ws[:, mla_page_bytes:])

        # 4. 本地有效 Zigzag Query 执行 TopK + Sparse MLA（原生支持非连续 Zigzag 因果区间）。
        local_valid = pcp_layout.local_valid_tokens
        if local_valid == 0:
            return torch.zeros((num_tokens, layer.local_num_heads, layer.kv_lora_rank), dtype=torch.bfloat16, device=dev)

        q_nope, q_pe = q_full[:local_valid].split((layer.qk_nope_head_dim, layer.qk_rope_head_dim), dim=-1)
        q_nope_abs = torch.bmm(q_nope.transpose(0, 1), layer.w_uk).transpose(0, 1)
        q_mla = laoyao_ops.mla_q_concat_quant(q_nope_abs, q_pe, q_scale=backend.mla_q_scale)

        if backend.mla_kv_format == KVCacheFormat.BF16:
            ws_raw_bf16 = ws_raw.view(torch.bfloat16)
            ws_mla = torch.as_strided(ws_raw_bf16, (w_slots, page_size, _MLA_LATENT_DIM), (page_stride // 2, _MLA_LATENT_DIM, 1))
        else:
            ws_mla = ws_mla_u8

        use_dsa_sparse = layer.has_dsa and meta.max_seq_len_cpu > layer.index_topk
        if not use_dsa_sparse:
            cols = torch.arange(meta.max_seq_len_cpu, dtype=torch.int32, device=dev).unsqueeze(0)
            topk = torch.where(cols <= meta.local_positions.unsqueeze(1), cols, -1)
        else:
            assert idx_q is not None and idx_weights is not None
            ws_idx = torch.as_strided(
                ws_raw,
                (w_slots, page_size, idx_row_b),
                (page_stride, idx_row_b, 1),
                storage_offset=mla_page_bytes,
            )
            q_idx, q_sc, w_fold = backend._quant_indexer_q(
                idx_q[:local_valid], idx_weights[:local_valid], layer.index_weight_scale
            )
            k_gath, k_sc = laoyao_ops.dsa_indexer_k_gather(
                ws_idx, meta.ws_bt, meta.cu_kv_lens, meta.kv_token_to_seq, meta.seq_lens, kv_format=backend.index_kv_format  # type: ignore[arg-type]
            )
            if layer.index_num_heads == _DSA_FUSED_PREFILL_HEADS:
                topk = laoyao_ops.dsa_fused_mqa_topk_prefill(
                    q_idx,
                    k_gath,
                    k_sc,
                    w_fold,
                    meta.local_cu_seqlen_ks,
                    meta.local_cu_seqlen_ke,
                    q_scales=q_sc,
                    kv_format=backend.index_kv_format,  # type: ignore[arg-type]
                    top_k=layer.index_topk,
                )
            else:
                logits = laoyao_ops.dsa_indexer_mqa_logits_prefill(
                    q_idx,
                    k_gath,
                    k_sc,
                    w_fold,
                    meta.local_cu_seqlen_ks,
                    meta.local_cu_seqlen_ke,
                    q_scales=q_sc,
                    kv_format=backend.index_kv_format,  # type: ignore[arg-type]
                    max_seqlen_k=meta.max_seq_len_cpu,
                )
                row_starts = torch.zeros_like(meta.local_cu_seqlen_ks)
                row_ends = meta.local_cu_seqlen_ke - meta.local_cu_seqlen_ks
                topk = laoyao_ops.dsa_topk_select(logits, row_starts, row_ends, top_k=layer.index_topk)

        valid_out = backend._run_sparse_mla(q_mla, ws_mla, meta.local_q_token_to_seq, meta.ws_bt, topk, layer.scale)
        if local_valid == num_tokens:
            return valid_out
        full_out = torch.zeros((num_tokens, layer.local_num_heads, layer.kv_lora_rank), dtype=valid_out.dtype, device=dev)
        full_out[:local_valid].copy_(valid_out)
        return full_out
