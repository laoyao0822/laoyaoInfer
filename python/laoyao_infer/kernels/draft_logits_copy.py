"""Masked Triton gather/scatter for DSpark draft_logits skipping greedy and padding rows."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_V = 4096


@triton.jit
def _copy_stochastic_draft_logits_kernel(
    src_ptr,
    dst_ptr,
    req_slots_ptr,
    temps_ptr,
    vocab_size,
    k_steps: tl.constexpr,
    is_gather: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0)
    k = tl.program_id(1)
    v_blk = tl.program_id(2)

    slot = tl.load(req_slots_ptr + b)
    temp = tl.load(temps_ptr + b)
    # 严格对齐 dspark_sampling.cu (`!(temp > 0.0f)`)：Greedy / NaN / Padding 槽位直接退出，零 HBM 读写。
    if slot <= 0 or not (temp > 0.0):
        return

    v_offs = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = v_offs < vocab_size
    stride_row = tl.cast(k_steps, tl.int64) * vocab_size
    k_off = tl.cast(k, tl.int64) * vocab_size
    slot64 = tl.cast(slot, tl.int64)
    b64 = tl.cast(b, tl.int64)

    if is_gather:
        src_off = slot64 * stride_row + k_off + v_offs
        dst_off = b64 * stride_row + k_off + v_offs
    else:
        src_off = b64 * stride_row + k_off + v_offs
        dst_off = slot64 * stride_row + k_off + v_offs

    vals = tl.load(src_ptr + src_off, mask=mask)
    tl.store(dst_ptr + dst_off, vals, mask=mask)


def copy_stochastic_draft_logits(
    src: torch.Tensor,
    dst: torch.Tensor,
    req_slots: torch.Tensor,
    temps: torch.Tensor,
    *,
    is_gather: bool,
) -> None:
    """Gather (`src[slot] -> dst[b]`) or scatter (`src[b] -> dst[slot]`) only for active stochastic rows."""
    bs = int(req_slots.shape[0])
    if bs == 0:
        return
    if src.ndim != 3 or dst.ndim != 3 or not src.is_contiguous() or not dst.is_contiguous():
        raise ValueError("copy_stochastic_draft_logits requires contiguous 3D [N, K, V] tensors")
    k_steps = int(src.shape[1])
    vocab_size = int(src.shape[2])
    if dst.shape[1] != k_steps or dst.shape[2] != vocab_size:
        raise ValueError(f"draft_logits shape mismatch: src={tuple(src.shape)}, dst={tuple(dst.shape)}")
    grid = (bs, k_steps, triton.cdiv(vocab_size, _BLOCK_V))
    _copy_stochastic_draft_logits_kernel[grid](
        src,
        dst,
        req_slots,
        temps,
        vocab_size,
        k_steps=k_steps,
        is_gather=is_gather,
        BLOCK_V=_BLOCK_V,
        num_warps=8,
    )
