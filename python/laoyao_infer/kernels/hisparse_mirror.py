"""GPU-driven UVA scatter kernel mirroring accepted HiSparse Active Tail rows into HostDRAM.

Runs in a single CUDA-Graph-capturable launch across all MLA layers with zero CPU `.tolist()`,
zero host DMA descriptor loops, and zero writes for rejected draft tokens or padding slots.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _hisparse_mirror_decode_uva_kernel(
    gpu_slab_ptr,
    host_uva_ptr: tl.int64,
    req_slots_ptr,
    seq_len_before_ptr,
    commit_lens_ptr,
    tail_gpu_blocks_ptr,
    host_block_table_ptr,
    gpu_layer_stride_i32: tl.int64,
    gpu_page_stride_i32: tl.int64,
    host_layer_stride_bytes: tl.int64,
    host_page_stride_bytes: tl.int64,
    max_blocks_per_req: tl.int32,
    q_per_req: tl.constexpr,
    page_size: tl.constexpr,
    row_i32: tl.constexpr,
    BLOCK_I32: tl.constexpr,
):
    bq = tl.program_id(0)
    l_idx = tl.program_id(1).to(tl.int64)
    b = bq // q_per_req
    q_i = bq - b * q_per_req

    req_slot = tl.load(req_slots_ptr + b)
    clen = tl.load(commit_lens_ptr + b)
    if (req_slot > 0) & (q_i < clen):
        pos = tl.load(seq_len_before_ptr + b) + q_i
        p_idx = pos // page_size
        if (pos >= 0) & (p_idx < max_blocks_per_req):
            off = (pos - p_idx * page_size).to(tl.int64)
            tail_col = p_idx - (p_idx // 3) * 3
            src_blk = tl.load(tail_gpu_blocks_ptr + req_slot * 3 + tail_col).to(tl.int64)
            dst_blk = tl.load(host_block_table_ptr + req_slot * max_blocks_per_req + p_idx).to(tl.int64)
            if (src_blk > 0) & (dst_blk > 0):
                offs = tl.arange(0, BLOCK_I32)
                mask = offs < row_i32
                src_off = l_idx * gpu_layer_stride_i32 + src_blk * gpu_page_stride_i32 + off * row_i32
                row_bytes: tl.constexpr = row_i32 * 4
                dst_byte_addr = (
                    host_uva_ptr
                    + l_idx * host_layer_stride_bytes
                    + dst_blk * host_page_stride_bytes
                    + off * row_bytes
                )
                dst_ptr = dst_byte_addr.to(tl.pointer_type(tl.int32))
                vals = tl.load(gpu_slab_ptr + src_off + offs, mask=mask, eviction_policy="evict_first")
                tl.store(dst_ptr + offs, vals, mask=mask)


def mirror_decode_rows_uva(
    gpu_slab_u8: torch.Tensor,
    host_uva_ptr: int,
    *,
    num_layers: int,
    gpu_layer_stride_bytes: int,
    gpu_page_stride_bytes: int,
    host_layer_stride_bytes: int,
    host_page_stride_bytes: int,
    req_slots: torch.Tensor,
    seq_len_before: torch.Tensor,
    commit_lens: torch.Tensor,
    tail_gpu_blocks: torch.Tensor,
    host_block_table: torch.Tensor,
    q_per_req: int,
    page_size: int,
    row_bytes: int,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Launch one GPU kernel writing accepted Active Tail rows directly into UVA-mapped HostDRAM."""
    bs = int(req_slots.shape[0])
    if bs <= 0 or num_layers <= 0 or q_per_req <= 0:
        return
    if row_bytes <= 0 or (row_bytes & 3) != 0:
        raise ValueError(f"mirror_decode_rows_uva requires 4-byte aligned row_bytes, got {row_bytes}")
    if (host_uva_ptr & 3) != 0 or (gpu_layer_stride_bytes & 3) != 0 or (gpu_page_stride_bytes & 3) != 0:
        raise ValueError("mirror_decode_rows_uva requires 4-byte aligned pointers and strides")

    row_i32 = row_bytes // 4
    block_i32 = triton.next_power_of_2(row_i32)
    gpu_slab_i32 = gpu_slab_u8.view(-1).view(torch.int32)
    grid = (bs * q_per_req, num_layers)

    with (torch.cuda.stream(stream) if stream is not None else nullcontext()):
        _hisparse_mirror_decode_uva_kernel[grid](
            gpu_slab_i32,
            int(host_uva_ptr),
            req_slots,
            seq_len_before,
            commit_lens,
            tail_gpu_blocks,
            host_block_table,
            gpu_layer_stride_bytes // 4,
            gpu_page_stride_bytes // 4,
            int(host_layer_stride_bytes),
            int(host_page_stride_bytes),
            int(host_block_table.shape[1]),
            q_per_req=q_per_req,
            page_size=page_size,
            row_i32=row_i32,
            BLOCK_I32=block_i32,
            num_warps=4,
        )
