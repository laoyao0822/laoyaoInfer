"""HiSparse hierarchical sparse MLA executor (3-page circular Active Tail + Token LRU Hot Cache).

Owns one contiguous HBM GPU Slab (`1 + max_reqs * (3 + hot_blocks_per_req)` blocks) paired with
a NUMA-local `cudaHostRegisterMapped` HostDRAM `MLA_KV` primary pool and an HBM `INDEXER_K` pool.
Runs 100% inside Full Decode CUDA Graph with zero host sync and zero `merge_attn_states`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

import laoyao_ops
import numpy as np
import torch

from laoyao_infer.distributed.parallel_state import cuda_stream_priorities, get_parallel_state
from laoyao_infer.ipc.wire_codec import FullSlotDelta, GroupSlotDelta, PoolTier
from laoyao_infer.kernels.hisparse_mirror import mirror_decode_rows_uva
from laoyao_infer.kernels.kv_copy import copy_kv_pages, copy_kv_row_spans
from laoyao_infer.kv_pool.pool_store import PhysicalKVPool
from laoyao_infer.worker.forward_context import ForwardContext, StepBatch

if TYPE_CHECKING:
    from laoyao_infer.attention.mla_dsa_attn import MlaDsaAttention, MlaDsaBackend, MlaDsaMetadata

_MAX_HOT_TOKENS = 32768


def _iter_page_spans(begin: int, end: int, page_size: int):
    """Yield contiguous intra-page `(page_idx, offset, count)` spans covering `[begin, end)`."""
    pos = begin
    while pos < end:
        p_idx, off = divmod(pos, page_size)
        cnt = min(page_size - off, end - pos)
        yield p_idx, off, cnt
        pos += cnt


@dataclass
class HiSparseDecodeMeta:
    """Per-step decode metadata shared across all MLA+DSA layers (static views under Full CG)."""

    tok_req_slots: torch.Tensor                  # int32 [T] (-1 = padding/inactive)
    valid_tokens: Optional[torch.Tensor] = None  # int32 [1] optional GPU-side active token count
    out_phys_topk: Optional[torch.Tensor] = None
    out_valid_counts: Optional[torch.Tensor] = None
    out_miss_host: Optional[torch.Tensor] = None
    out_miss_gpu: Optional[torch.Tensor] = None
    out_miss_counts: Optional[torch.Tensor] = None


@dataclass
class HiSparsePrefillMeta:
    """Per-step eager prefill / mixed batch workspace metadata for `role == 'hybrid'`."""

    total_ws_pages: int
    ws_bt: torch.Tensor                                       # int32 [B, max_tot_pages]
    hist_host_rows: Optional[torch.Tensor]                    # int32 [1, N_hist] UVA gather plan
    hist_dst_rows: Optional[torch.Tensor]                     # int32 [1, N_hist] UVA gather plan
    hist_mask: Optional[torch.Tensor]                         # uint8 [1, N_hist] all-1s mask
    new_d2h_spans: list[tuple[int, int, int, int, int]]       # (ws_slot, off, host_slot, off, cnt)
    tail_src_ws: torch.Tensor                                 # int64 [n_tail]
    tail_dst_gpu: torch.Tensor                                # int64 [n_tail]


class HiSparseMlaExecutor:
    """Executes HiSparse MLA+DSA Decode (Eager + Full CUDA Graph) and Hybrid Eager Prefill."""

    def __init__(
        self,
        backend: MlaDsaBackend,
        *,
        max_reqs: int,
        decode_tokens_per_req: int,
        hot_tokens_per_req: int = 0,
    ) -> None:
        if backend.index_kv_format is None or backend.index_topk <= 0:
            raise ValueError("HiSparseMlaExecutor requires DSA sparse MLA (index_topk > 0)")
        if max_reqs <= 0 or decode_tokens_per_req <= 0:
            raise ValueError(
                f"invalid HiSparse dims: max_reqs={max_reqs}, decode_tokens_per_req={decode_tokens_per_req}"
            )
        self.backend = backend
        self.max_reqs = max_reqs
        self.decode_tokens_per_req = decode_tokens_per_req
        self._requested_hot_tokens = hot_tokens_per_req

        self.page_size = 0
        self.hot_blocks_per_req = 0
        self.hot_size = 0
        self.total_gpu_blocks = 0

        self._host_mla_pool: Optional[PhysicalKVPool] = None
        self._gpu_slab_pool: Optional[PhysicalKVPool] = None
        self.gpu_slab_layers: list[torch.Tensor] = []
        self._gpu_slab_u8_views: list[torch.Tensor] = []
        self._host_layer_views: list[torch.Tensor] = []
        self._host_total_rows = 0

        self.tail_gpu_blocks: Optional[torch.Tensor] = None       # int32 [max_reqs + 1, 3]
        self._tail_gpu_blocks_cpu: list[tuple[int, int, int]] = []
        self.hot_block_table: Optional[torch.Tensor] = None       # int32 [max_reqs + 1, hot_blocks_per_req]
        self.tail_min_page: Optional[torch.Tensor] = None         # int32 [max_reqs + 1]
        self.dgi: Optional[torch.Tensor] = None                   # int32 [L, max_reqs + 1, hot_size]
        self.lru_slots: Optional[torch.Tensor] = None             # int16 [L, max_reqs + 1, hot_size]
        self._lru_init_row: Optional[torch.Tensor] = None         # int16 [hot_size]

        self._req_host_pages: list[list[int]] = []
        self._tail_restored: list[bool] = []

        self._h2d_stream: Optional[torch.cuda.Stream] = None
        self._d2h_stream: Optional[torch.cuda.Stream] = None
        self._ev_h2d: Optional[torch.cuda.Event] = None
        self._ev_tail_h2d_layers: list[torch.cuda.Event] = []
        self._ev_before_d2h: Optional[torch.cuda.Event] = None
        self._ev_d2h: Optional[torch.cuda.Event] = None
        self._ev_prefill_d2h: Optional[tuple[torch.cuda.Event, torch.cuda.Event]] = None
        self._ev_before_d2h_cg: Optional[torch.cuda.Event] = None
        self._ev_d2h_cg: Optional[torch.cuda.Event] = None
        self._d2h_pending = False
        self._ones_commit: Optional[torch.Tensor] = None

        self._prefill_ws_raws: list[Optional[torch.Tensor]] = [None, None]

        # Static Full CUDA Graph state (populated in init_cuda_graph_state).
        self._cg_q_per_req = 1
        self._cg_tok_req_slots: Optional[torch.Tensor] = None
        self._cg_phys_topk: Optional[torch.Tensor] = None
        self._cg_valid_counts: Optional[torch.Tensor] = None
        self._cg_miss_host: Optional[torch.Tensor] = None
        self._cg_miss_gpu: Optional[torch.Tensor] = None
        self._cg_miss_counts: Optional[torch.Tensor] = None

    def _resolve_hot_geometry(self, page_size: int) -> tuple[int, int]:
        if page_size < self.decode_tokens_per_req:
            raise ValueError(
                f"HiSparse requires page_size ({page_size}) >= decode_tokens_per_req ({self.decode_tokens_per_req})"
            )
        min_hot = self.decode_tokens_per_req * self.backend.index_topk
        raw_hot = (
            min(_MAX_HOT_TOKENS, (self.decode_tokens_per_req + 1) * self.backend.index_topk)
            if self._requested_hot_tokens == 0
            else self._requested_hot_tokens
        )
        hot_blocks = max(1, math.ceil(raw_hot / page_size))
        hot_size = hot_blocks * page_size
        if hot_size < min_hot or hot_size > _MAX_HOT_TOKENS:
            raise ValueError(
                f"HiSparse hot_size ({hot_size}, rounded from {raw_hot} to page_size={page_size}) "
                f"must be in [{min_hot}, {_MAX_HOT_TOKENS}]"
            )
        return hot_blocks, hot_size

    def profile_workspace_bytes(self, max_model_len: int, page_size: int) -> int:
        del max_model_len
        hot_blocks, hot_size = self._resolve_hot_geometry(page_size)
        total_gpu_blocks = 1 + self.max_reqs * (3 + hot_blocks)
        mla_page_bytes, _ = self.backend._page_layout(page_size)
        num_layers = self.backend.num_layers
        slab_bytes = num_layers * total_gpu_blocks * mla_page_bytes
        lru_bytes = num_layers * (self.max_reqs + 1) * hot_size * 6  # int32 dgi + int16 lru_slots
        cg_out_bytes = self.max_reqs * self.decode_tokens_per_req * self.backend.index_topk * 12
        return slab_bytes + lru_bytes + cg_out_bytes

    def init_pools(
        self, host_mla_pool: PhysicalKVPool, page_size: int, max_reqs: int, max_model_len: int
    ) -> None:
        del max_model_len
        if host_mla_pool.tier != PoolTier.HOST_DRAM:
            raise ValueError(f"HiSparse MLA_KV primary pool must be HOST_DRAM, got {host_mla_pool.tier}")
        if host_mla_pool.page_offset != 1:
            raise ValueError(f"HiSparse HostDRAM primary pool requires page_offset=1, got {host_mla_pool.page_offset}")
        if not host_mla_pool.is_mapped:
            raise ValueError("HiSparse HostDRAM primary pool must be UVA-mapped (mapped=True)")
        self.max_reqs = max_reqs

        dev = self.backend.device
        self.page_size = page_size
        self.hot_blocks_per_req, self.hot_size = self._resolve_hot_geometry(page_size)
        self.total_gpu_blocks = 1 + max_reqs * (3 + self.hot_blocks_per_req)

        mla_page_bytes = host_mla_pool.page_bytes_per_layer
        row_bytes = self.backend._mla_row_bytes
        if mla_page_bytes != page_size * row_bytes:
            raise ValueError(
                f"HiSparse requires contiguous page layout (page_bytes={mla_page_bytes} != {page_size} * {row_bytes})"
            )
        num_layers = self.backend.num_layers
        slab_data = torch.empty((num_layers, self.total_gpu_blocks, mla_page_bytes), dtype=torch.uint8, device=dev)
        slab_data[:, 0, :].zero_()
        self._gpu_slab_pool = PhysicalKVPool(
            local_pool_id=-1,
            tier=PoolTier.DEVICE_HBM,
            num_layers=num_layers,
            num_blocks=self.total_gpu_blocks - 1,
            page_bytes_per_layer=mla_page_bytes,
            data=slab_data,
            page_offset=1,
        )
        self.gpu_slab_layers = [self._gpu_slab_pool.layer_tensor(l_idx) for l_idx in range(num_layers)]
        self._gpu_slab_u8_views = [
            layer_t.view(self.total_gpu_blocks, page_size, row_bytes) for layer_t in self.gpu_slab_layers
        ]
        self._host_mla_pool = host_mla_pool
        self._host_total_rows = host_mla_pool.total_slots * page_size
        self._host_layer_views = [
            host_mla_pool.layer_tensor(l_idx).view(self._host_total_rows, row_bytes) for l_idx in range(num_layers)
        ]

        # 静态绑定每个请求槽位 s ∈ [1..max_reqs] 的 3 页环形 Active Tail 与 hot_blocks_per_req 块 Hot Cache。
        tail_cpu: list[tuple[int, int, int]] = [(0, 0, 0)]
        hot_rows_cpu: list[list[int]] = [[0] * self.hot_blocks_per_req]
        stride = 3 + self.hot_blocks_per_req
        for s in range(1, max_reqs + 1):
            base = 1 + (s - 1) * stride
            tail_cpu.append((base, base + 1, base + 2))
            hot_rows_cpu.append(list(range(base + 3, base + stride)))
        self._tail_gpu_blocks_cpu = tail_cpu
        self.tail_gpu_blocks = torch.tensor(tail_cpu, dtype=torch.int32, device=dev)
        self.hot_block_table = torch.tensor(hot_rows_cpu, dtype=torch.int32, device=dev)
        self.tail_min_page = torch.zeros((max_reqs + 1,), dtype=torch.int32, device=dev)

        self.dgi = torch.full((num_layers, max_reqs + 1, self.hot_size), -1, dtype=torch.int32, device=dev)
        self._lru_init_row = torch.arange(self.hot_size, dtype=torch.int16, device=dev)
        self.lru_slots = self._lru_init_row.view(1, 1, self.hot_size).expand(num_layers, max_reqs + 1, self.hot_size).clone()

        self._req_host_pages = [[] for _ in range(max_reqs + 1)]
        self._tail_restored = [False] * (max_reqs + 1)

        bg_prio, compute_prio, _ = cuda_stream_priorities(dev)
        self._h2d_stream = torch.cuda.Stream(device=dev, priority=compute_prio)
        self._d2h_stream = torch.cuda.Stream(device=dev, priority=bg_prio)
        self._ev_h2d = torch.cuda.Event()
        self._ev_tail_h2d_layers = [torch.cuda.Event() for _ in range(num_layers)]
        self._ev_before_d2h = torch.cuda.Event()
        self._ev_d2h = torch.cuda.Event(blocking=True)
        self._ev_prefill_d2h = (torch.cuda.Event(), torch.cuda.Event())
        self._ev_before_d2h_cg = torch.cuda.Event()
        self._ev_d2h_cg = torch.cuda.Event()
        self._d2h_pending = False
        self._ones_commit = torch.ones((max_reqs,), dtype=torch.int32, device=dev)

        # 预编译 Triton UVA 镜像内核（槽 0 零写入空跑），避免首步或 CUDA Graph 捕获期间触发 JIT 编译。
        if get_parallel_state().tp_rank == 0:
            zero_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
            for q_warm in {1, self.decode_tokens_per_req}:
                mirror_decode_rows_uva(
                    self._gpu_slab_pool.data,
                    int(self._host_mla_pool.data.data_ptr()),
                    num_layers=num_layers,
                    gpu_layer_stride_bytes=self._gpu_slab_pool.layer_stride_bytes,
                    gpu_page_stride_bytes=self._gpu_slab_pool.page_bytes_per_layer,
                    host_layer_stride_bytes=self._host_mla_pool.layer_stride_bytes,
                    host_page_stride_bytes=self._host_mla_pool.page_bytes_per_layer,
                    req_slots=zero_i32,
                    seq_len_before=zero_i32,
                    commit_lens=zero_i32,
                    tail_gpu_blocks=self.tail_gpu_blocks,
                    host_block_table=self.backend.block_table,
                    q_per_req=q_warm,
                    page_size=page_size,
                    row_bytes=row_bytes,
                    stream=self._d2h_stream,
                )
            self._d2h_stream.synchronize()

    def release(self) -> None:
        if self._h2d_stream is not None:
            self._h2d_stream.synchronize()
            self._h2d_stream = None
        if self._d2h_stream is not None:
            self._d2h_stream.synchronize()
            self._d2h_stream = None
        self._ev_h2d = None
        self._ev_tail_h2d_layers = []
        self._ev_before_d2h = None
        self._ev_d2h = None
        self._ev_prefill_d2h = None
        self._ev_before_d2h_cg = None
        self._ev_d2h_cg = None
        self._d2h_pending = False
        self._ones_commit = None
        self._host_mla_pool = None
        if self._gpu_slab_pool is not None:
            self._gpu_slab_pool.close()
            self._gpu_slab_pool = None
        self.gpu_slab_layers = []
        self._gpu_slab_u8_views = []
        self._host_layer_views = []
        self.tail_gpu_blocks = None
        self.hot_block_table = None
        self.tail_min_page = None
        self.dgi = None
        self.lru_slots = None
        self._lru_init_row = None
        self._prefill_ws_raws = [None, None]
        self._cg_tok_req_slots = None
        self._cg_phys_topk = None
        self._cg_valid_counts = None
        self._cg_miss_host = None
        self._cg_miss_gpu = None
        self._cg_miss_counts = None

    def on_mla_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        """Mirror CPU-side HostDRAM page IDs per req_slot for zero-sync tail restore & D2H mirroring."""
        for req_slot, is_new, delta in deltas:
            if not isinstance(delta.payload, FullSlotDelta):
                raise TypeError(f"HiSparse MLA_KV expected FullSlotDelta, got {type(delta.payload).__name__}")
            if is_new:
                self._req_host_pages[req_slot] = list(delta.payload.appended_pages)
                self._tail_restored[req_slot] = False
            else:
                self._req_host_pages[req_slot].extend(delta.payload.appended_pages)

    def free_slots(self, freed_slots: list[int]) -> None:
        if not freed_slots or self.dgi is None or self.lru_slots is None or self.tail_min_page is None:
            return
        assert self._lru_init_row is not None
        for s in freed_slots:
            self._req_host_pages[s] = []
            self._tail_restored[s] = False
        idx = torch.tensor(freed_slots, dtype=torch.long, device=self.backend.device)
        self.dgi.index_fill_(1, idx, -1)
        self.lru_slots[:, idx, :] = self._lru_init_row.view(1, 1, self.hot_size)
        self.tail_min_page.index_fill_(0, idx, 0)

    def prepare_step_tail_restore(
        self,
        items: Sequence[tuple[Any, int]],
        *,
        is_decode: bool,
        per_layer: bool = False,
        backend_idx: int = 0,
        layer_ready_events: Optional[dict[tuple[int, int], torch.cuda.Event]] = None,
    ) -> Optional[dict[tuple[int, int], torch.cuda.Event]]:
        """H2D-restore only the trailing <= 2 pages into Active Tail for newly imported/prefix-hit Decode reqs."""
        if not is_decode or self._host_mla_pool is None or self._gpu_slab_pool is None:
            return layer_ready_events
        pairs: list[tuple[int, int]] = []
        for req, slot in items:
            if req.begin <= 0 or self._tail_restored[slot]:
                continue
            last_page = (req.begin - 1) // self.page_size
            tail_lo = max(0, last_page - 1)
            host_pages = self._req_host_pages[slot]
            tail_gpu = self._tail_gpu_blocks_cpu[slot]
            for p in range(tail_lo, last_page + 1):
                # PhysicalKVPool.page_offset == 1, so copy_kv_pages takes 0-based page_id (slot - 1).
                pairs.append((host_pages[p], tail_gpu[p % 3] - 1))
            self._tail_restored[slot] = True

        if not pairs:
            return layer_ready_events
        assert self._h2d_stream is not None and self._ev_h2d is not None
        if not per_layer:
            copy_kv_pages([(self._host_mla_pool, self._gpu_slab_pool, pairs)], stream=self._h2d_stream)
            self._ev_h2d.record(self._h2d_stream)
            torch.cuda.current_stream(self.backend.device).wait_event(self._ev_h2d)
            return layer_ready_events

        out_events = dict(layer_ready_events) if layer_ready_events is not None else {}
        for l_idx in range(self.backend.num_layers):
            prev_ev = out_events.get((backend_idx, l_idx))
            if prev_ev is not None:
                self._h2d_stream.wait_event(prev_ev)
            copy_kv_pages(
                [(self._host_mla_pool, self._gpu_slab_pool, pairs)],
                stream=self._h2d_stream,
                layer_idx=l_idx,
            )
            ev = self._ev_tail_h2d_layers[l_idx]
            ev.record(self._h2d_stream)
            out_events[(backend_idx, l_idx)] = ev
        return out_events

    def compute_tail_slot_mapping(
        self,
        tok_slots: torch.Tensor,
        logical_block: torch.Tensor,
        block_offset: torch.Tensor,
        slot_valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert self.tail_gpu_blocks is not None
        tail_blk = self.tail_gpu_blocks[tok_slots, torch.remainder(logical_block, 3)]
        slot_map = (tail_blk * self.page_size + block_offset).to(torch.int32)
        valid_mask = tok_slots > 0
        if slot_valid_mask is not None:
            valid_mask = valid_mask & slot_valid_mask
        return torch.where(valid_mask, slot_map, -1).contiguous()

    def _update_tail_min_page(self, req_slots_l: torch.Tensor, start_positions: torch.Tensor) -> None:
        assert self.tail_min_page is not None
        cur_page = torch.div((start_positions - 1).clamp(min=0), self.page_size, rounding_mode="floor")
        t_min = (cur_page - 1).clamp(min=0).to(torch.int32)
        self.tail_min_page.index_copy_(0, req_slots_l, t_min)

    def prepare_eager_metadata(
        self, batch: StepBatch
    ) -> tuple[torch.Tensor, HiSparseDecodeMeta | HiSparsePrefillMeta]:
        dev = self.backend.device
        if batch.is_decode:
            q = batch.q_per_req
            req_slots_l = batch.req_slots.long()
            self._update_tail_min_page(req_slots_l, batch.positions[::q])
            tok_slots = req_slots_l if q == 1 else req_slots_l.repeat_interleave(q)
            logical_block = torch.div(batch.positions, self.page_size, rounding_mode="floor").long()
            block_offset = torch.remainder(batch.positions, self.page_size).long()
            slot_map = self.compute_tail_slot_mapping(tok_slots, logical_block, block_offset, batch.slot_valid_mask)
            # laoyaoOps 将 req_slot < 0 视作 padding/dummy 跳过，确保槽 0 永不参与 LRU 更新。
            tok_req_slots = torch.where(tok_slots > 0, tok_slots, -1).to(torch.int32).contiguous()
            valid_toks = torch.tensor([int(batch.positions.shape[0])], dtype=torch.int32, device=dev)
            meta = HiSparseDecodeMeta(tok_req_slots=tok_req_slots, valid_tokens=valid_toks)
            return slot_map, meta

        # Hybrid Eager Prefill / Chunked Prefill / Mixed batch: construct 1-layer transient workspace maps.
        bs = len(batch.q_lens_cpu)
        max_seq_len = max(batch.seq_lens_cpu) if batch.seq_lens_cpu else 0
        max_tot_pages = max(1, math.ceil(max_seq_len / self.page_size))
        ws_bt_cpu = torch.zeros((bs, max_tot_pages), dtype=torch.int32)
        ws_cursor = 1
        hist_host_parts: list[np.ndarray] = []
        hist_dst_parts: list[np.ndarray] = []
        new_d2h_spans: list[tuple[int, int, int, int, int]] = []
        new_slot_map_cpu: list[int] = []
        tail_src_ws_list: list[int] = []
        tail_dst_gpu_list: list[int] = []

        for req_i, (slot, ql, sl) in enumerate(zip(batch.req_slots_cpu, batch.q_lens_cpu, batch.seq_lens_cpu)):
            begin = sl - ql
            tot_pages = math.ceil(sl / self.page_size)
            ws_base = ws_cursor
            ws_cursor += tot_pages
            host_pages = self._req_host_pages[slot]

            if tot_pages > 0:
                ws_bt_cpu[req_i, :tot_pages] = torch.arange(ws_base, ws_base + tot_pages, dtype=torch.int32)

            # History rows [0, begin) already in HostDRAM -> single-kernel UVA hisparse_gather_plan into ws_mla_raw.
            for p_idx, off, cnt in _iter_page_spans(0, begin, self.page_size):
                h_row = (host_pages[p_idx] + 1) * self.page_size + off
                d_row = (ws_base + p_idx) * self.page_size + off
                hist_host_parts.append(np.arange(h_row, h_row + cnt, dtype=np.int32))
                hist_dst_parts.append(np.arange(d_row, d_row + cnt, dtype=np.int32))

            # New chunk rows [begin, sl) written by prologue into ws_mla_raw -> D2H persist to HostDRAM.
            for pos in range(begin, sl):
                p_idx, off = divmod(pos, self.page_size)
                new_slot_map_cpu.append((ws_base + p_idx) * self.page_size + off)
            for p_idx, off, cnt in _iter_page_spans(begin, sl, self.page_size):
                new_d2h_spans.append((ws_base + p_idx, off, host_pages[p_idx] + 1, off, cnt))

            # Populate Active Tail [max(0, last_page - 1), last_page] on GPU so subsequent Decode starts warm.
            if tot_pages > 0:
                last_page = tot_pages - 1
                tail_lo = max(0, last_page - 1)
                tail_gpu = self._tail_gpu_blocks_cpu[slot]
                for p_idx in range(tail_lo, last_page + 1):
                    tail_src_ws_list.append(ws_base + p_idx)
                    tail_dst_gpu_list.append(tail_gpu[p_idx % 3])
                self._tail_restored[slot] = True

        slot_map = torch.tensor(new_slot_map_cpu, dtype=torch.int32, device=dev)
        if batch.slot_valid_mask is not None:
            slot_map = torch.where(batch.slot_valid_mask, slot_map, -1).contiguous()
        hist_host_rows: Optional[torch.Tensor] = None
        hist_dst_rows: Optional[torch.Tensor] = None
        hist_mask: Optional[torch.Tensor] = None
        if hist_host_parts:
            h_np = hist_host_parts[0] if len(hist_host_parts) == 1 else np.concatenate(hist_host_parts)
            d_np = hist_dst_parts[0] if len(hist_dst_parts) == 1 else np.concatenate(hist_dst_parts)
            hist_host_rows = torch.from_numpy(h_np).unsqueeze(0).to(dev, non_blocking=True)
            hist_dst_rows = torch.from_numpy(d_np).unsqueeze(0).to(dev, non_blocking=True)
            hist_mask = torch.ones((1, int(h_np.shape[0])), dtype=torch.uint8, device=dev)
        meta_pf = HiSparsePrefillMeta(
            total_ws_pages=ws_cursor - 1,
            ws_bt=ws_bt_cpu.to(dev, non_blocking=True),
            hist_host_rows=hist_host_rows,
            hist_dst_rows=hist_dst_rows,
            hist_mask=hist_mask,
            new_d2h_spans=new_d2h_spans,
            tail_src_ws=torch.tensor(tail_src_ws_list, dtype=torch.long, device=dev),
            tail_dst_gpu=torch.tensor(tail_dst_gpu_list, dtype=torch.long, device=dev),
        )
        return slot_map, meta_pf

    def init_cuda_graph_state(self, max_bs: int, q_per_req: int = 1) -> None:
        dev = self.backend.device
        self._cg_q_per_req = q_per_req
        max_tok = max_bs * q_per_req
        top_k = self.backend.index_topk
        self._cg_tok_req_slots = torch.full((max_tok,), -1, dtype=torch.int32, device=dev)
        self._cg_phys_topk = torch.full((max_tok, top_k), -1, dtype=torch.int32, device=dev)
        self._cg_valid_counts = torch.zeros((max_tok,), dtype=torch.int32, device=dev)
        self._cg_miss_host = torch.zeros((max_tok, top_k), dtype=torch.int32, device=dev)
        self._cg_miss_gpu = torch.zeros((max_tok, top_k), dtype=torch.int32, device=dev)
        self._cg_miss_counts = torch.zeros((max_tok,), dtype=torch.int32, device=dev)

    def prepare_metadata_for_capture(self, bs: int) -> HiSparseDecodeMeta:
        assert (
            self._cg_tok_req_slots is not None
            and self._cg_phys_topk is not None
            and self._cg_valid_counts is not None
            and self._cg_miss_host is not None
            and self._cg_miss_gpu is not None
            and self._cg_miss_counts is not None
        )
        n_tok = bs * self._cg_q_per_req
        self._cg_tok_req_slots[:n_tok].fill_(-1)
        # tok_req_slots == -1 核内直接跳过 padding 行，valid_tokens=None 自动取静态张量行数 bs * q_per_req。
        return HiSparseDecodeMeta(
            tok_req_slots=self._cg_tok_req_slots[:n_tok],
            valid_tokens=None,
            out_phys_topk=self._cg_phys_topk[:n_tok],
            out_valid_counts=self._cg_valid_counts[:n_tok],
            out_miss_host=self._cg_miss_host[:n_tok],
            out_miss_gpu=self._cg_miss_gpu[:n_tok],
            out_miss_counts=self._cg_miss_counts[:n_tok],
        )

    def derive_graph_metadata(
        self, bs: int, req_slots_l: torch.Tensor, positions: torch.Tensor
    ) -> None:
        """Derive per-step Active Tail bounds and token slot map purely on GPU inside CUDA Graph."""
        assert self._cg_tok_req_slots is not None
        q = self._cg_q_per_req
        n_tok = bs * q
        self._update_tail_min_page(req_slots_l, positions[::q])
        tok_slots = req_slots_l if q == 1 else req_slots_l.repeat_interleave(q)
        self._cg_tok_req_slots[:n_tok].copy_(torch.where(tok_slots > 0, tok_slots, -1).to(torch.int32))

    def _resolve_and_gather_decode(
        self,
        idx_q: torch.Tensor,
        idx_weights: torch.Tensor,
        layer: MlaDsaAttention,
        meta: MlaDsaMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(meta.hisparse_meta, HiSparseDecodeMeta)
        assert (
            self.hot_block_table is not None
            and self.tail_min_page is not None
            and self.tail_gpu_blocks is not None
            and self.dgi is not None
            and self.lru_slots is not None
            and self._host_mla_pool is not None
            and self._gpu_slab_pool is not None
            and meta.idx_block_table_active is not None
        )
        backend = self.backend
        l_idx = layer.local_layer_idx
        hs_meta = meta.hisparse_meta
        # 1. HBM Indexer 打分 + Top-K（复用 MlaDsaBackend 统一打分路径，短序列零开销跳过）。
        logical_topk, _ = backend._score_decode_topk(idx_q, idx_weights, layer, meta, meta.idx_block_table_active)

        # 2. SM103 AOT 驻留解析：Active Tail 快路径 + 片上 SMEM 哈希与 LRU Hot Cache 探测/淘汰（带 PDL）。
        phys_topk, valid_counts, miss_host, miss_gpu, miss_counts = laoyao_ops.hisparse_resolve_residency(
            logical_topk,
            hs_meta.tok_req_slots,
            backend.block_table,
            self.hot_block_table,
            self.dgi[l_idx],
            self.lru_slots[l_idx],
            block_size=self.page_size,
            host_num_rows=self._host_total_rows,
            tail_min_page=self.tail_min_page,
            tail_gpu_blocks=self.tail_gpu_blocks,
            valid_tokens=hs_meta.valid_tokens,
            max_union_rows=min(meta.q_per_req * layer.index_topk, self.hot_size),
            out_physical_topk=hs_meta.out_phys_topk,
            out_valid_counts=hs_meta.out_valid_counts,
            out_miss_host_rows=hs_meta.out_miss_host,
            out_miss_gpu_rows=hs_meta.out_miss_gpu,
            out_miss_counts=hs_meta.out_miss_counts,
        )

        # 3. SM103 AOT 零拷贝 UVA 拉取未命中行到同一块 GPU Slab（4 路流水线 128-bit .cg + PDL）。
        laoyao_ops.hisparse_gather_compact(
            self._host_layer_views[l_idx],
            self._gpu_slab_u8_views[l_idx],
            miss_host,
            miss_gpu,
            miss_counts,
            block_size=self.page_size,
            gpu_block_stride_bytes=self._gpu_slab_pool.page_bytes_per_layer,
        )
        return phys_topk, valid_counts

    def forward_mla(
        self,
        q_full: torch.Tensor,
        idx_q: Optional[torch.Tensor],
        idx_weights: Optional[torch.Tensor],
        layer: MlaDsaAttention,
        meta: MlaDsaMetadata,
        ctx: ForwardContext,
        *,
        g_proj_fn: Optional[Callable[[], torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Unified Decode HiSparse path (100% Full CUDA Graph safe, Phase 1 Indexer||W_UK, Phase 2 MLA+W_UV||g_proj)."""
        assert idx_q is not None and idx_weights is not None
        backend = self.backend
        l_idx = layer.local_layer_idx
        aux_stream = ctx.aux_stream
        main_stream = torch.cuda.current_stream(backend.device)
        if aux_stream is not None:
            q_full.record_stream(aux_stream)
        (phys_topk, valid_counts), q_mla = ctx.fork_join(
            lambda: self._resolve_and_gather_decode(idx_q, idx_weights, layer, meta),
            lambda: layer._prepare_q_mla(q_full, backend),
        )
        if aux_stream is not None:
            q_mla.record_stream(main_stream)

        def _sparse_mla() -> torch.Tensor:
            # 4. 单次 sparse_mla_fwd 通读 Active Tail + Hot Cache（零 merge_attn_states）。
            return laoyao_ops.sparse_mla_fwd(
                q_mla,
                backend.mla_caches[l_idx],
                phys_topk,
                kv_format=backend.mla_kv_format,
                valid_counts=valid_counts,
                q_scale=backend.mla_q_scale,
                k_scale=backend.mla_k_scale,
                sm_scale=layer.scale,
                block_size=self.page_size,
            )

        if g_proj_fn is None:
            return _sparse_mla(), None
        return ctx.fork_join(
            lambda: laoyao_ops.mla_value_gate(_sparse_mla(), layer.w_uv_t, None, w_uv_transposed=True),
            g_proj_fn,
        )

    def _get_prefill_ws(self, slot: int, total_ws_pages: int, page_bytes: int) -> torch.Tensor:
        need = total_ws_pages + 1
        buf = self._prefill_ws_raws[slot]
        if buf is None or buf.shape[0] < need or buf.shape[1] != page_bytes:
            buf = torch.empty((need, page_bytes), dtype=torch.uint8, device=self.backend.device)
            buf[0].zero_()
            self._prefill_ws_raws[slot] = buf
        return buf[:need]

    def forward_prefill_layer(
        self,
        layer: MlaDsaAttention,
        q_a_raw: torch.Tensor,
        c_kv_raw: torch.Tensor,
        k_pe: torch.Tensor,
        idx_k_raw: torch.Tensor,
        idx_weights: torch.Tensor,
        meta: MlaDsaMetadata,
    ) -> torch.Tensor:
        """Hybrid Eager Prefill / Chunked Prefill / Mixed batch layer execution."""
        assert isinstance(meta.hisparse_meta, HiSparsePrefillMeta)
        assert self._host_mla_pool is not None and meta.idx_slot_mapping is not None and meta.idx_block_table_active is not None
        backend = self.backend
        dev = backend.device
        dev_id = 0 if dev.index is None else int(dev.index)
        l_idx = layer.local_layer_idx
        ws_slot = l_idx & 1
        pf_meta = meta.hisparse_meta
        page_bytes = self._host_mla_pool.page_bytes_per_layer

        ws_raw = self._get_prefill_ws(ws_slot, pf_meta.total_ws_pages, page_bytes)
        ws_mla = backend._build_mla_views([ws_raw], self.page_size)[0]
        host_layer_ptr = int(self._host_mla_pool.layer_tensor(l_idx).data_ptr())
        ws_ptr = int(ws_raw.data_ptr())
        compute_stream = torch.cuda.current_stream(dev)
        assert (
            self._d2h_stream is not None
            and self._ev_before_d2h is not None
            and self._ev_d2h is not None
            and self._ev_prefill_d2h is not None
        )

        # 双槽 ping-pong 工作区：仅需等前两层同槽异步 D2H 完成即可覆写，全量重叠跨层 D2H 与 MLA+MoE。
        if l_idx >= 2 and pf_meta.new_d2h_spans and get_parallel_state().tp_rank == 0:
            compute_stream.wait_event(self._ev_prefill_d2h[ws_slot])

        # 1. SM103 AOT 零拷贝 UVA 单核拉取历史前缀行到单层临时 GPU 工作区（PDL 直连 prologue）。
        if pf_meta.hist_host_rows is not None:
            assert pf_meta.hist_dst_rows is not None and pf_meta.hist_mask is not None
            ws_u8 = ws_raw.view(-1, self.page_size, backend._mla_row_bytes)
            laoyao_ops.hisparse_gather_plan(
                self._host_layer_views[l_idx],
                ws_u8,
                pf_meta.hist_mask,
                pf_meta.hist_host_rows,
                pf_meta.hist_dst_rows,
                block_size=self.page_size,
                gpu_block_stride_bytes=page_bytes,
            )

        # 2. Fused prologue：新 MLA 写入临时工作区 ws_mla，新 Indexer K 直接写入 HBM idx_cache。
        idx_cache = backend.idx_caches[l_idx]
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
            ws_mla,
            meta.slot_mapping,
            idx_cache,
            meta.idx_slot_mapping,
            mla_kv_format=backend.mla_kv_format,
            index_kv_format=backend.index_kv_format,
            mla_k_scale=backend.mla_k_scale,
        )
        q_out = layer.q_proj(q_latent)
        q_full = q_out[:, : layer._local_q_dim].unflatten(1, (layer.local_num_heads, layer.qk_head_dim))
        idx_q = q_out[:, layer._local_q_dim : layer._local_q_dim + layer._index_q_dim].unflatten(
            1, (layer.index_num_heads, layer.index_head_dim)
        )
        q_mla = layer._prepare_q_mla(q_full, backend)

        # 3. 副流异步持久化本步新行到 HostDRAM（仅 tp_rank == 0 写共享 memfd，与本层 MLA+MoE 重叠）并填充 GPU Active Tail 末 2 页。
        if pf_meta.new_d2h_spans and get_parallel_state().tp_rank == 0:
            self._ev_before_d2h.record(compute_stream)
            self._d2h_stream.wait_event(self._ev_before_d2h)
            copy_kv_row_spans(
                src_base=ws_ptr,
                src_layer_stride=0,
                src_page_bytes=page_bytes,
                src_is_host=False,
                src_device_id=dev_id,
                dst_base=host_layer_ptr,
                dst_layer_stride=0,
                dst_page_bytes=page_bytes,
                dst_is_host=True,
                dst_device_id=0,
                row_spans=pf_meta.new_d2h_spans,
                row_bytes=backend._mla_row_bytes,
                num_layers=1,
                stream=self._d2h_stream,
            )
            self._ev_prefill_d2h[ws_slot].record(self._d2h_stream)
            self._ev_d2h.record(self._d2h_stream)
        if pf_meta.tail_dst_gpu.numel() > 0:
            self.gpu_slab_layers[l_idx].index_copy_(0, pf_meta.tail_dst_gpu, ws_raw.index_select(0, pf_meta.tail_src_ws))

        # 4. 在 HBM idx_cache 上选 Top-K 并于 ws_mla 上执行 Sparse MLA。
        use_dsa_sparse = meta.max_seq_len_cpu > layer.index_topk
        if not use_dsa_sparse:
            cols = torch.arange(meta.max_seq_len_cpu, dtype=torch.int32, device=dev).unsqueeze(0)
            topk = torch.where(cols <= meta.positions.unsqueeze(1), cols, -1)
        else:
            topk = backend._score_prefill_topk(idx_q, idx_weights, layer, meta, meta.idx_block_table_active)

        return backend._run_sparse_mla(q_mla, ws_mla, meta.q_token_to_seq, pf_meta.ws_bt, topk, layer.scale)  # type: ignore[arg-type]

    @property
    def d2h_done_event(self) -> Optional[torch.cuda.Event]:
        return self._ev_d2h if self._d2h_pending else None

    def sync_before_decode_step(self) -> None:
        """GPU-side wait ensuring any prior step's async UVA mirror finished reading Active Tail."""
        if self._d2h_pending:
            assert self._ev_d2h is not None
            torch.cuda.current_stream(self.backend.device).wait_event(self._ev_d2h)
            self._d2h_pending = False

    def launch_mirror_decode_uva(
        self,
        req_slots: torch.Tensor,
        seq_len_before: torch.Tensor,
        commit_lens: Optional[torch.Tensor],
        *,
        q_per_req: int,
        stream: torch.cuda.Stream,
    ) -> None:
        """Launch single-kernel GPU->HostDRAM UVA mirror on `stream` (100% CUDA Graph capturable)."""
        if self._host_mla_pool is None or self._gpu_slab_pool is None or get_parallel_state().tp_rank != 0:
            return
        bs = int(req_slots.shape[0])
        if bs <= 0:
            return
        assert self.tail_gpu_blocks is not None and self._ones_commit is not None
        eff_commit = commit_lens if commit_lens is not None else self._ones_commit[:bs]
        mirror_decode_rows_uva(
            self._gpu_slab_pool.data,
            int(self._host_mla_pool.data.data_ptr()),
            num_layers=self.backend.num_layers,
            gpu_layer_stride_bytes=self._gpu_slab_pool.layer_stride_bytes,
            gpu_page_stride_bytes=self._gpu_slab_pool.page_bytes_per_layer,
            host_layer_stride_bytes=self._host_mla_pool.layer_stride_bytes,
            host_page_stride_bytes=self._host_mla_pool.page_bytes_per_layer,
            req_slots=req_slots,
            seq_len_before=seq_len_before,
            commit_lens=eff_commit,
            tail_gpu_blocks=self.tail_gpu_blocks,
            host_block_table=self.backend.block_table,
            q_per_req=q_per_req,
            page_size=self.page_size,
            row_bytes=self.backend._mla_row_bytes,
            stream=stream,
        )

    def mirror_decode_rows_gpu(
        self,
        req_slots: torch.Tensor,
        seq_len_before: torch.Tensor,
        commit_lens: Optional[torch.Tensor] = None,
        *,
        q_per_req: int = 1,
        sync: bool = False,
    ) -> None:
        """Async GPU-driven UVA mirror of accepted Active Tail rows onto `_d2h_stream` (zero CPU sync)."""
        if self._host_mla_pool is None or self._gpu_slab_pool is None or get_parallel_state().tp_rank != 0:
            return
        if int(req_slots.shape[0]) <= 0:
            return
        assert self._d2h_stream is not None and self._ev_before_d2h is not None and self._ev_d2h is not None
        compute_stream = torch.cuda.current_stream(self.backend.device)
        self._ev_before_d2h.record(compute_stream)
        self._d2h_stream.wait_event(self._ev_before_d2h)
        self.launch_mirror_decode_uva(
            req_slots,
            seq_len_before,
            commit_lens,
            q_per_req=q_per_req,
            stream=self._d2h_stream,
        )
        self._ev_d2h.record(self._d2h_stream)
        self._d2h_pending = True
        if sync:
            self._ev_d2h.synchronize()
            self._d2h_pending = False

    def fork_mirror_decode_in_graph(
        self,
        req_slots: torch.Tensor,
        seq_len_before: torch.Tensor,
        commit_lens: Optional[torch.Tensor],
        *,
        q_per_req: int,
    ) -> bool:
        """Fork `_d2h_stream` inside CUDA Graph capture to mirror accepted Active Tail rows via UVA."""
        if self._host_mla_pool is None or self._gpu_slab_pool is None or get_parallel_state().tp_rank != 0:
            return False
        assert self._d2h_stream is not None and self._ev_before_d2h_cg is not None and self._ev_d2h_cg is not None
        capture_stream = torch.cuda.current_stream(self.backend.device)
        self._ev_before_d2h_cg.record(capture_stream)
        self._d2h_stream.wait_event(self._ev_before_d2h_cg)
        self.launch_mirror_decode_uva(
            req_slots,
            seq_len_before,
            commit_lens,
            q_per_req=q_per_req,
            stream=self._d2h_stream,
        )
        self._ev_d2h_cg.record(self._d2h_stream)
        return True

    def join_mirror_decode_in_graph(self) -> None:
        """Join forked `_d2h_stream` back onto the capture stream before ending CUDA Graph capture."""
        assert self._ev_d2h_cg is not None
        torch.cuda.current_stream(self.backend.device).wait_event(self._ev_d2h_cg)

    def sync_host_visible(self) -> None:
        """Ensure async Prefill/Decode D2H copies on `_d2h_stream` have landed in HostDRAM."""
        if get_parallel_state().tp_rank == 0 and self._ev_d2h is not None:
            self._ev_d2h.synchronize()
            self._d2h_pending = False
