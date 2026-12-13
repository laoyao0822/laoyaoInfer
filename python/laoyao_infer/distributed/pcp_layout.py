"""Zigzag Prefill Context Parallelism (PCP) step layout and collective reorder primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist

from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.ipc.wire_codec import CpStepMeta
from laoyao_infer.worker.forward_context import StepBatch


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
    inverse_restore_idx: Optional[torch.Tensor]  # int64 [CP * P] when T_global == CP * P, else None

    def gather_to_global(self, local_x: torch.Tensor) -> torch.Tensor:
        """AllGather `[P, ...]` across CP ranks and reorder to canonical global `[T_global, ...]`."""
        ps = get_parallel_state()
        gathered = ps.cp_all_gather(local_x)
        return gathered.index_select(0, self.restore_idx)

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

    def scatter_reduce_to_local(self, global_x: torch.Tensor) -> torch.Tensor:
        """Reorder canonical global `[T_global, ...]` into padded CP slots and ReduceScatter to `[P, ...]`."""
        ps = get_parallel_state()
        if self.inverse_restore_idx is not None:
            packed = global_x.index_select(0, self.inverse_restore_idx)
        else:
            packed = torch.zeros(
                (self.cp_size * self.padded_local_tokens, *global_x.shape[1:]),
                dtype=global_x.dtype,
                device=global_x.device,
            )
            packed.index_copy_(0, self.restore_idx, global_x)
        return ps.cp_reduce_scatter(packed)

    def gather_selected_global(self, local_x: torch.Tensor, global_indices: torch.Tensor) -> torch.Tensor:
        """Collect small set of global token rows `[K, ...]` across CP ranks without full-sequence AllGather."""
        ps = get_parallel_state()
        k = global_indices.shape[0]
        if k == 0:
            return local_x[:0]
        flat = self.restore_idx.index_select(0, global_indices)
        owners = flat // self.padded_local_tokens
        local_rows = flat % self.padded_local_tokens
        buf = torch.zeros((k, *local_x.shape[1:]), dtype=local_x.dtype, device=local_x.device)
        mine = torch.nonzero(owners == self.cp_rank, as_tuple=False).squeeze(-1)
        if mine.numel() > 0:
            buf.index_copy_(0, mine, local_x.index_select(0, local_rows.index_select(0, mine)))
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

    restore_idx_cpu = [0] * t_global
    local_global_indices: list[int] = []
    local_positions_cpu: list[int] = []
    local_q_seq_cpu: list[int] = []
    inverse_cpu: Optional[list[int]] = [0] * (cp_size * padded_local) if t_global == cp_size * padded_local else None

    for r in range(cp_size):
        local_cursor = 0
        for req_i, (g_base, begin, end) in enumerate(req_ranges):
            seg = zigzag_segment(begin, end, r, cp_size)
            for s_begin, s_end in ((seg.seg0_begin, seg.seg0_end), (seg.seg1_begin, seg.seg1_end)):
                for pos in range(s_begin, s_end):
                    g_idx = g_base + (pos - begin)
                    flat_slot = r * padded_local + local_cursor
                    restore_idx_cpu[g_idx] = flat_slot
                    if inverse_cpu is not None:
                        inverse_cpu[flat_slot] = g_idx
                    if r == cp_rank:
                        local_global_indices.append(g_idx)
                        local_positions_cpu.append(pos)
                        local_q_seq_cpu.append(req_i)
                    local_cursor += 1
        if local_cursor > padded_local:
            raise ValueError(
                f"CP rank {r} local tokens ({local_cursor}) exceed CpStepMeta padded_local_tokens ({padded_local})"
            )

    local_valid = len(local_global_indices)
    local_input_ids = torch.zeros((padded_local,), dtype=global_batch.input_ids.dtype, device=dev)
    local_positions_padded = torch.zeros((padded_local,), dtype=torch.int32, device=dev)
    local_is_padding = torch.ones((padded_local,), dtype=torch.bool, device=dev)
    if local_valid > 0:
        sel = torch.tensor(local_global_indices, dtype=torch.long, device=dev)
        local_input_ids[:local_valid].copy_(global_batch.input_ids.index_select(0, sel))
        local_positions_t = torch.tensor(local_positions_cpu, dtype=torch.int32, device=dev)
        local_positions_padded[:local_valid].copy_(local_positions_t)
        local_is_padding[:local_valid].fill_(False)
    else:
        local_positions_t = torch.empty((0,), dtype=torch.int32, device=dev)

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
        local_q_token_to_seq=torch.tensor(local_q_seq_cpu, dtype=torch.int32, device=dev),
        restore_idx=torch.tensor(restore_idx_cpu, dtype=torch.long, device=dev),
        inverse_restore_idx=(
            torch.tensor(inverse_cpu, dtype=torch.long, device=dev) if inverse_cpu is not None else None
        ),
    )
    return local_batch, layout
