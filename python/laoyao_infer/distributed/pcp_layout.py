"""Zigzag Prefill Context Parallelism (PCP) step layout and collective reorder primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.distributed as dist

from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.ipc.wire_codec import CpStepMeta
from laoyao_infer.layers.mxfp8_proj import Mxfp8Activation, swizzle_mxfp8_scales
from laoyao_infer.worker.forward_context import StepBatch


def _cat_to_dev(parts: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    t = parts[0] if len(parts) == 1 else torch.cat(parts)
    return t.to(device, non_blocking=True)


@dataclass(frozen=True)
class CpSegment:
    """Single-request Zigzag DualChunkSwap interval pair owned by one CP rank."""

    seg0_begin: int
    seg0_end: int
    seg1_begin: int
    seg1_end: int

    @property
    def token_count(self) -> int:
        return (self.seg0_end - self.seg0_begin) + (self.seg1_end - self.seg1_begin)


def zigzag_segment(begin: int, end: int, cp_rank: int, cp_size: int) -> CpSegment:
    """Deterministic DualChunkSwap partition matching C++ `CpPlanner::zigzag_segment`."""
    if end <= begin:
        return CpSegment(begin, begin, begin, begin)
    length = end - begin
    num_chunks = 2 * cp_size
    q, rem = divmod(length, num_chunks)

    def _chunk_start(c: int) -> int:
        return begin + c * q + min(c, rem)

    c0 = cp_rank
    c1 = num_chunks - 1 - cp_rank
    return CpSegment(_chunk_start(c0), _chunk_start(c0 + 1), _chunk_start(c1), _chunk_start(c1 + 1))


@dataclass
class PcpStepLayout:
    """Per-step Zigzag partition indices and collective primitives built from `plan.cp_meta`."""

    cp_rank: int
    cp_size: int
    padded_local_tokens: int
    local_valid_tokens: int
    total_global_tokens: int
    local_is_padding: torch.Tensor       # bool [P]
    local_positions: torch.Tensor        # int32 [local_valid]
    local_q_token_to_seq: torch.Tensor   # int32 [local_valid]
    restore_idx: torch.Tensor            # int64 [T_global], maps global token -> flat [CP * P]
    scatter_dst_idx: torch.Tensor        # int32 [CP * P], bijection flat [CP * P] -> global [0..T_global) + pad tail
    restore_idx_cpu: Optional[torch.Tensor] = None  # int64 CPU [T_global], avoids D2H syncs on selected gathers

    def gather_to_global(self, local_x: torch.Tensor) -> torch.Tensor:
        """AllGather `[P, ...]` across CP ranks and reorder to canonical global `[T_global, ...]`."""
        ps = get_parallel_state()
        if ps.can_cp_direct_scatter(local_x):
            gathered = ps.cp_all_gather(local_x, dst_row_indices=self.scatter_dst_idx)
            return gathered if self.total_global_tokens == gathered.shape[0] else gathered[: self.total_global_tokens]
        gathered = ps.cp_all_gather(local_x)
        return gathered.index_select(0, self.restore_idx)

    def gather_mxfp8_to_global(self, local_q: torch.Tensor, local_sf: torch.Tensor) -> Mxfp8Activation:
        """Joint MXFP8 AllGather + Zigzag direct scatter + SWIZZLE_32_4_4 into canonical `[T_global, K]`."""
        ps = get_parallel_state()
        out_q, out_sf = ps.cp_all_gather_mxfp8(local_q, local_sf, swizzled=True, dst_row_indices=self.scatter_dst_idx)
        t_g = self.total_global_tokens
        if t_g < out_q.shape[0]:
            out_q = out_q[:t_g]
            pad_t = ((t_g + 127) // 128) * 128
            out_sf = out_sf[:pad_t]
        return Mxfp8Activation(out_q, out_sf, swizzled=True)

    def gather_to_global_on_root(
        self, local_x: torch.Tensor, *, root_global_rank: int
    ) -> Optional[torch.Tensor]:
        """Gather `[P, ...]` onto `root_global_rank` and reorder to `[T_global, ...]`; returns None on peers."""
        ps = get_parallel_state()
        src = local_x.contiguous()
        if self.cp_size == 1:
            return src.index_select(0, self.restore_idx) if ps.rank == root_global_rank else None
        if ps.rank == root_global_rank:
            packed = torch.empty(
                (self.cp_size * src.shape[0], *src.shape[1:]), dtype=src.dtype, device=src.device
            )
            gather_list = list(packed.chunk(self.cp_size, dim=0))
            dist.gather(src, gather_list=gather_list, dst=root_global_rank, group=ps.cp_group)
            return packed.index_select(0, self.restore_idx)
        dist.gather(src, gather_list=None, dst=root_global_rank, group=ps.cp_group)
        return None

    def select_local_rows(
        self, global_indices_cpu: Sequence[int], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(my_local_rows, my_dst_pos)` purely on CPU (0 GPU syncs) for trimmed final-norm + gather."""
        if not global_indices_cpu:
            empty = torch.empty((0,), dtype=torch.long, device=device)
            return empty, empty
        restore_cpu = self.restore_idx_cpu if self.restore_idx_cpu is not None else self.restore_idx.cpu()
        p = self.padded_local_tokens
        my_rank = self.cp_rank
        local_rows: list[int] = []
        dst_pos: list[int] = []
        for out_i, g_idx in enumerate(global_indices_cpu):
            flat = int(restore_cpu[g_idx])
            owner, lrow = divmod(flat, p)
            if owner == my_rank:
                local_rows.append(lrow)
                dst_pos.append(out_i)
        if not local_rows:
            empty = torch.empty((0,), dtype=torch.long, device=device)
            return empty, empty
        return (
            torch.tensor(local_rows, dtype=torch.long, device=device),
            torch.tensor(dst_pos, dtype=torch.long, device=device),
        )

    def gather_trimmed_selected(
        self, local_trimmed: torch.Tensor, dst_pos: torch.Tensor, total_selected: int
    ) -> torch.Tensor:
        """AllReduce already-trimmed local rows into canonical `[total_selected, ...]` (zero D2H sync)."""
        ps = get_parallel_state()
        if total_selected == 0:
            return local_trimmed[:0]
        if self.cp_size == 1:
            return local_trimmed
        buf = torch.zeros((total_selected, *local_trimmed.shape[1:]), dtype=local_trimmed.dtype, device=local_trimmed.device)
        if dst_pos.numel() > 0:
            buf.index_copy_(0, dst_pos, local_trimmed)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=ps.cp_group)
        return buf

    def gather_selected_global_on_root(
        self,
        local_x: torch.Tensor,
        global_indices: torch.Tensor,
        *,
        root_global_rank: int,
        global_indices_cpu: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Gather only `global_indices` rows across CP ranks onto `root_global_rank` without GPU nonzero/item syncs."""
        ps = get_parallel_state()
        k = int(global_indices_cpu.shape[0]) if global_indices_cpu is not None else int(global_indices.shape[0])
        if k == 0:
            return local_x[:0] if ps.rank == root_global_rank else None
        dev = local_x.device
        idx_cpu = global_indices_cpu if global_indices_cpu is not None else global_indices.cpu()
        restore_cpu = self.restore_idx_cpu if self.restore_idx_cpu is not None else self.restore_idx.cpu()
        flat_cpu = restore_cpu.index_select(0, idx_cpu)
        owners_cpu = flat_cpu // self.padded_local_tokens
        local_rows_cpu = flat_cpu % self.padded_local_tokens
        if self.cp_size == 1:
            if ps.rank != root_global_rank:
                return None
            return local_x.index_select(0, local_rows_cpu.to(dev, non_blocking=True))

        counts_cpu = torch.bincount(owners_cpu, minlength=self.cp_size)
        max_k = int(counts_cpu.max().item())
        mine_cpu = torch.nonzero(owners_cpu == self.cp_rank, as_tuple=False).squeeze(-1)
        send = torch.empty((max_k, *local_x.shape[1:]), dtype=local_x.dtype, device=dev)
        if mine_cpu.numel() > 0:
            my_rows_gpu = local_rows_cpu.index_select(0, mine_cpu).to(dev, non_blocking=True)
            send[: mine_cpu.numel()].copy_(local_x.index_select(0, my_rows_gpu))
        if ps.rank == root_global_rank:
            packed = torch.empty((self.cp_size * max_k, *local_x.shape[1:]), dtype=local_x.dtype, device=dev)
            dist.gather(send, gather_list=list(packed.chunk(self.cp_size, dim=0)), dst=root_global_rank, group=ps.cp_group)
            src_parts: list[torch.Tensor] = []
            dst_parts: list[torch.Tensor] = []
            for r in range(self.cp_size):
                dst_r = torch.nonzero(owners_cpu == r, as_tuple=False).squeeze(-1)
                cnt_r = int(dst_r.numel())
                if cnt_r > 0:
                    src_parts.append(torch.arange(r * max_k, r * max_k + cnt_r, dtype=torch.long))
                    dst_parts.append(dst_r)
            out = torch.empty((k, *local_x.shape[1:]), dtype=local_x.dtype, device=dev)
            if src_parts:
                src_gpu = _cat_to_dev(src_parts, dev)
                dst_gpu = _cat_to_dev(dst_parts, dev)
                out.index_copy_(0, dst_gpu, packed.index_select(0, src_gpu))
            return out
        dist.gather(send, gather_list=None, dst=root_global_rank, group=ps.cp_group)
        return None

    def pack_to_cp(self, global_x: torch.Tensor) -> torch.Tensor:
        """Reorder canonical global `[T_global, ...]` into padded CP slots `[CP * P, ...]`."""
        if self.total_global_tokens == self.cp_size * self.padded_local_tokens:
            return global_x.index_select(0, self.scatter_dst_idx)
        packed = torch.zeros(
            (self.cp_size * self.padded_local_tokens, *global_x.shape[1:]),
            dtype=global_x.dtype,
            device=global_x.device,
        )
        packed.index_copy_(0, self.restore_idx, global_x)
        return packed

    def pack_mxfp8_to_cp(self, global_q: torch.Tensor, global_sf_lin: torch.Tensor) -> Mxfp8Activation:
        """Reorder canonical linear MXFP8 `[T_global, K]` into padded CP slots `[CP * P, K]` with swizzled scales."""
        packed_q = self.pack_to_cp(global_q.view(torch.uint8)).view(torch.float8_e4m3fn)
        packed_sf = swizzle_mxfp8_scales(self.pack_to_cp(global_sf_lin))
        return Mxfp8Activation(packed_q, packed_sf, swizzled=True)

    def gather_selected_global(self, local_x: torch.Tensor, global_indices: torch.Tensor) -> torch.Tensor:
        """Collect small set of global token rows `[K, ...]` across CP ranks without any D2H sync."""
        ps = get_parallel_state()
        k = int(global_indices.shape[0])
        if k == 0:
            return local_x[:0]
        flat = self.restore_idx.index_select(0, global_indices)
        owners = flat // self.padded_local_tokens
        local_rows = flat % self.padded_local_tokens
        is_local = owners == self.cp_rank
        if local_x.shape[0] > 0:
            safe_rows = torch.where(is_local, local_rows, 0)
            gathered = local_x.index_select(0, safe_rows)
            buf = torch.where(is_local.view((k,) + (1,) * (local_x.ndim - 1)), gathered, 0)
        else:
            buf = torch.zeros((k, *local_x.shape[1:]), dtype=local_x.dtype, device=local_x.device)
        if self.cp_size > 1:
            dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=ps.cp_group)
        return buf


def partition_step_batch(global_batch: StepBatch, cp_meta: CpStepMeta) -> tuple[StepBatch, PcpStepLayout]:
    """Slice canonical `global_batch` into this CP rank's padded Zigzag `StepBatch` and `PcpStepLayout`."""
    ps = get_parallel_state()
    cp_size = cp_meta.active_cp_size
    cp_rank = ps.cp_rank
    if cp_size != ps.cp_size:
        raise ValueError(f"CpStepMeta active_cp_size ({cp_size}) != ParallelState cp_size ({ps.cp_size})")
    padded_local = cp_meta.padded_local_tokens
    if padded_local <= 0:
        raise ValueError(f"CpStepMeta padded_local_tokens must be positive, got {padded_local}")

    t_global = int(global_batch.input_ids.shape[0])
    dev = global_batch.input_ids.device

    cu_q = 0
    req_ranges: list[tuple[int, int, int]] = []
    for ql, sl in zip(global_batch.q_lens_cpu, global_batch.seq_lens_cpu):
        req_ranges.append((cu_q, sl - ql, sl))
        cu_q += ql

    restore_idx_cpu = torch.empty((t_global,), dtype=torch.int64)
    scatter_dst_cpu = torch.full((cp_size * padded_local,), -1, dtype=torch.int32)
    local_g_parts: list[torch.Tensor] = []
    local_pos_parts: list[torch.Tensor] = []
    local_seq_parts: list[torch.Tensor] = []

    for r in range(cp_size):
        local_cursor = 0
        rank_base = r * padded_local
        for req_i, (g_base, begin, end) in enumerate(req_ranges):
            seg = zigzag_segment(begin, end, r, cp_size)
            for s_begin, s_end in ((seg.seg0_begin, seg.seg0_end), (seg.seg1_begin, seg.seg1_end)):
                seg_len = s_end - s_begin
                if seg_len <= 0:
                    continue
                if local_cursor + seg_len > padded_local:
                    raise ValueError(
                        f"CP rank {r} local tokens ({local_cursor + seg_len}) exceed CpStepMeta padded_local_tokens ({padded_local})"
                    )
                g_lo = g_base + (s_begin - begin)
                g_hi = g_lo + seg_len
                f_lo = rank_base + local_cursor
                f_hi = f_lo + seg_len
                restore_idx_cpu[g_lo:g_hi] = torch.arange(f_lo, f_hi, dtype=torch.int64)
                scatter_dst_cpu[f_lo:f_hi] = torch.arange(g_lo, g_hi, dtype=torch.int32)
                if r == cp_rank:
                    local_g_parts.append(torch.arange(g_lo, g_hi, dtype=torch.int64))
                    local_pos_parts.append(torch.arange(s_begin, s_end, dtype=torch.int32))
                    local_seq_parts.append(torch.full((seg_len,), req_i, dtype=torch.int32))
                local_cursor += seg_len

    # 为 padding 槽位分配互不冲突的尾部下标 [t_global, CP*P)，使 scatter_dst_idx 始终构成完整双射。
    pad_count = cp_size * padded_local - t_global
    if pad_count > 0:
        scatter_dst_cpu[scatter_dst_cpu < 0] = torch.arange(t_global, cp_size * padded_local, dtype=torch.int32)

    local_input_ids = torch.zeros((padded_local,), dtype=global_batch.input_ids.dtype, device=dev)
    local_positions_padded = torch.zeros((padded_local,), dtype=torch.int32, device=dev)
    local_is_padding = torch.ones((padded_local,), dtype=torch.bool, device=dev)
    if local_g_parts:
        sel = _cat_to_dev(local_g_parts, dev)
        local_valid = int(sel.shape[0])
        local_input_ids[:local_valid].copy_(global_batch.input_ids.index_select(0, sel))
        local_positions_t = _cat_to_dev(local_pos_parts, dev)
        local_q_seq_t = _cat_to_dev(local_seq_parts, dev)
        local_positions_padded[:local_valid].copy_(local_positions_t)
        local_is_padding[:local_valid].fill_(False)
    else:
        local_valid = 0
        local_positions_t = torch.empty((0,), dtype=torch.int32, device=dev)
        local_q_seq_t = torch.empty((0,), dtype=torch.int32, device=dev)

    local_batch = StepBatch(
        input_ids=local_input_ids,
        positions=local_positions_padded,
        req_slots=global_batch.req_slots,
        cu_seqlens_q=global_batch.cu_seqlens_q,
        seq_lens=global_batch.seq_lens,
        logits_indices=global_batch.logits_indices,
        q_lens_cpu=global_batch.q_lens_cpu,
        seq_lens_cpu=global_batch.seq_lens_cpu,
        req_slots_cpu=global_batch.req_slots_cpu,
        is_decode=False,
    )
    layout = PcpStepLayout(
        cp_rank=cp_rank,
        cp_size=cp_size,
        padded_local_tokens=padded_local,
        local_valid_tokens=local_valid,
        total_global_tokens=t_global,
        local_is_padding=local_is_padding,
        local_positions=local_positions_t,
        local_q_token_to_seq=local_q_seq_t,
        restore_idx=restore_idx_cpu.to(dev, non_blocking=True),
        scatter_dst_idx=scatter_dst_cpu.to(dev, non_blocking=True),
        restore_idx_cpu=restore_idx_cpu,
    )
    return local_batch, layout
