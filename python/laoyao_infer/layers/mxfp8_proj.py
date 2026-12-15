"""Blackwell SM100/SM103 online MXFP8 (1x32 E4M3FN + UE8M0) projection quantization and fused GEMM dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import laoyao_ops
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from laoyao_infer.distributed.parallel_state import get_parallel_state


@triton.jit
def _swizzle_sf_linear_kernel(
    sf_lin_u32_ptr,
    sf_swiz_u32_ptr,
    m_rows,
    pad_m,
    SF_COL_BLKS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    r_blk = tl.program_id(0)
    rows = r_blk * BLOCK_R + tl.arange(0, BLOCK_R)
    kbs = tl.arange(0, BLOCK_K)
    r_valid = rows < m_rows
    r_in_pad = rows < pad_m
    k_valid = kbs < SF_COL_BLKS
    r64 = rows[:, None].to(tl.int64)
    k64 = kbs[None, :].to(tl.int64)
    val = tl.load(
        sf_lin_u32_ptr + r64 * SF_COL_BLKS + k64,
        mask=r_valid[:, None] & k_valid[None, :],
        other=0,
    )
    tile_idx = (r64 >> 7) * SF_COL_BLKS + k64
    in_tile = ((r64 & 31) << 4) + (((r64 >> 5) & 3) << 2)
    dst_u32 = ((tile_idx << 9) + in_tile) >> 2
    tl.store(
        sf_swiz_u32_ptr + dst_u32,
        val,
        mask=r_in_pad[:, None] & k_valid[None, :],
    )


def swizzle_mxfp8_scales(sf_lin: torch.Tensor) -> torch.Tensor:
    """Swizzle linear `[M, G]` uint8 UE8M0 scales to Blackwell `SWIZZLE_32_4_4` `(pad_m, pad_g)`."""
    num_rows, num_groups = sf_lin.shape
    pad_g = ((num_groups + 3) // 4) * 4
    pad_m = ((num_rows + 127) // 128) * 128
    out_sf = torch.empty((pad_m, pad_g), dtype=torch.uint8, device=sf_lin.device)
    if pad_m == 0:
        return out_sf
    sf_c = F.pad(sf_lin, (0, pad_g - num_groups)).contiguous() if pad_g != num_groups else sf_lin.contiguous()
    sf_col_blks = pad_g // 4
    _swizzle_sf_linear_kernel[(pad_m // 16,)](
        sf_c.view(torch.uint32),
        out_sf.view(torch.uint32),
        num_rows,
        pad_m,
        SF_COL_BLKS=sf_col_blks,
        BLOCK_R=16,
        BLOCK_K=triton.next_power_of_2(sf_col_blks),
        num_warps=4,
    )
    return out_sf


def warmup_swizzle_mxfp8_scales(device: torch.device, k_dims: tuple[int, ...] = (1536, 7168)) -> None:
    """Pre-compile `_swizzle_sf_linear_kernel` specializations before CUDA Graph capture."""
    for k in k_dims:
        g = k // 32
        _ = swizzle_mxfp8_scales(torch.zeros((16, g), dtype=torch.uint8, device=device))


@dataclass(slots=True)
class Mxfp8Activation:
    """Pre-quantized 2D OCP MXFP8 activation `(float8_e4m3fn [M, K], uint8 scale)`."""

    q: torch.Tensor
    sf: torch.Tensor
    swizzled: bool

    def ensure_swizzled(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.swizzled:
            return self.q, self.sf
        return self.q, swizzle_mxfp8_scales(self.sf)


def pad_mxfp8_rows(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    target_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad trailing dim-0 rows of contiguous linear `(x_q, x_sf)` up to `target_rows`."""
    pad_rows = target_rows - x_q.shape[0]
    if pad_rows <= 0:
        return x_q.contiguous(), x_sf.contiguous()
    # Pad float8 via uint8 view (0x00 == +0.0) so F.pad avoids FP8 scalar fill restrictions.
    q_pad = F.pad(x_q.contiguous().view(torch.uint8), (0, 0, 0, pad_rows)).view(torch.float8_e4m3fn)
    sf_pad = F.pad(x_sf.contiguous(), (0, 0, 0, pad_rows))
    return q_pad, sf_pad


def is_mxfp8_linear(module: Optional[nn.Module]) -> bool:
    return module is not None and hasattr(module, "weight_scale") and module.weight.dtype == torch.float8_e4m3fn


def quantize_linear_to_mxfp8(linear: nn.Module) -> int:
    """Convert an unquantized CUDA BF16 linear layer to MXFP8 (`SWIZZLE_32_4_4`) in-place; returns freed bytes."""
    weight = linear.weight
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError(
            f"quantize_linear_to_mxfp8 requires 2D CUDA bfloat16 weight, got "
            f"{type(weight).__name__} {getattr(weight, 'dtype', None)} {getattr(weight, 'shape', None)}"
        )
    n, k = weight.shape
    if k == 0 or (k % 32) != 0:
        raise ValueError(f"quantize_linear_to_mxfp8 requires K % 32 == 0, got shape ({n}, {k})")
    old_bytes = weight.numel() * weight.element_size()
    w_src = weight.data.contiguous()
    n_pad = ((n + 15) // 16) * 16
    if n_pad != n:
        w_src = F.pad(w_src, (0, 0, 0, n_pad - n)).contiguous()
    w_q, w_scale = laoyao_ops.mxfp8_quant(w_src, swizzled=True)
    linear.weight = nn.Parameter(w_q, requires_grad=False)
    linear.register_buffer("weight_scale", w_scale, persistent=False)
    linear._mxfp8_orig_n = n  # type: ignore[attr-defined]
    return max(0, old_bytes - (w_q.numel() + w_scale.numel()))


def _should_use_laoyao_mxfp8_gemm(m: int, n: int, k: int) -> bool:
    """B300 SM103 geometric dispatch between `laoyao_ops.mxfp8_gemm` and cuBLASLt `torch._scaled_mm`."""
    return (
        m <= 96
        or (m <= 288 and n <= 2304 and k >= 1024)
        or (256 < m <= 288 and k >= 1024)
        or (m >= 1536 and 4096 <= n <= 7168 and k >= 7168)
    )


def mxfp8_linear_prequant(
    linear: nn.Module,
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    *,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute an MXFP8-quantized linear layer on pre-quantized swizzled `(x_q, x_sf)`."""
    w_q: torch.Tensor = linear.weight  # type: ignore[assignment]
    w_sf: torch.Tensor = linear.weight_scale  # type: ignore[assignment]
    orig_n: int = linear._mxfp8_orig_n  # type: ignore[attr-defined]
    bias: Optional[torch.Tensor] = getattr(linear, "bias", None)
    reduce_results: bool = bool(getattr(linear, "reduce_results", False))
    gather_output: bool = bool(getattr(linear, "gather_output", False))
    tp_size: int = int(getattr(linear, "tp_size", 1))

    m, k = x_q.shape
    if m == 0:
        out_empty = w_q.new_empty((0, orig_n), dtype=torch.bfloat16)
        if gather_output and tp_size > 1:
            return get_parallel_state().tp_all_gather(out_empty, dim=-1)
        return out_empty

    q_c = x_q.contiguous()
    if (
        residual is not None
        and bias is None
        and not (reduce_results and tp_size > 1)
        and not (gather_output and tp_size > 1)
        and orig_n == w_q.shape[0]
        and residual.dtype == torch.bfloat16
        and residual.shape == (m, orig_n)
    ):
        return laoyao_ops.mxfp8_gemm(q_c, x_sf, w_q, w_sf, residual=residual, out=residual)

    if orig_n == w_q.shape[0] and _should_use_laoyao_mxfp8_gemm(m, orig_n, k):
        out = laoyao_ops.mxfp8_gemm(q_c, x_sf, w_q, w_sf)
    else:
        out = torch._scaled_mm(
            q_c,
            w_q.t(),
            scale_a=x_sf.view(torch.float8_e8m0fnu),
            scale_b=w_sf.view(torch.float8_e8m0fnu),
            out_dtype=torch.bfloat16,
        )
        if orig_n != out.shape[1]:
            out = out[:, :orig_n]

    if reduce_results and tp_size > 1:
        out = get_parallel_state().tp_all_reduce(out)
    if bias is not None:
        out = out + bias
    if residual is not None:
        out = residual.add_(out)
    if gather_output and tp_size > 1:
        out = get_parallel_state().tp_all_gather(out, dim=-1)
    return out


def mxfp8_linear(
    linear: nn.Module,
    x: Union[torch.Tensor, Mxfp8Activation],
    *,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute an MXFP8-quantized linear layer on either `Mxfp8Activation` or BF16 `Tensor`."""
    if isinstance(x, Mxfp8Activation):
        x_q, x_sf = x.ensure_swizzled()
        return mxfp8_linear_prequant(linear, x_q, x_sf, residual=residual)
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, orig_shape[-1])
    if x_2d.shape[0] == 0:
        orig_n: int = linear._mxfp8_orig_n  # type: ignore[attr-defined]
        return x.new_empty((*orig_shape[:-1], orig_n), dtype=torch.bfloat16)
    x_c = x_2d.contiguous()
    x_q, x_sf = laoyao_ops.mxfp8_quant(x_c, swizzled=True)
    res_2d = None if residual is None else (residual if residual.ndim == 2 else residual.reshape(-1, residual.shape[-1]))
    out = mxfp8_linear_prequant(linear, x_q, x_sf, residual=res_2d)
    if len(orig_shape) != 2:
        return out.reshape(*orig_shape[:-1], out.shape[-1])
    return out
