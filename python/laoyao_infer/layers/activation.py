"""Gated MLP activation layers backed by laoyaoOps SM103 AOT kernels."""

from __future__ import annotations

from typing import Optional

import laoyao_ops
import torch
import torch.nn as nn

from laoyao_infer.layers.mxfp8_proj import Mxfp8Activation


class SiLUAndMul(nn.Module):
    """SwiGLU activation (`silu(gate) * up`) over `[..., 2 * D]` BF16 tensors."""

    def forward(self, gate_up: torch.Tensor) -> torch.Tensor:
        return laoyao_ops.silu_and_mul(gate_up)

    def forward_mxfp8(self, gate_up: torch.Tensor, *, swizzled: bool = True) -> Mxfp8Activation:
        q, sf = laoyao_ops.silu_and_mul_mxfp8_quant(gate_up, swizzled=swizzled, group_size=32)
        return Mxfp8Activation(q, sf, swizzled=swizzled)


class SiTUAndMul(nn.Module):
    """Kimi-K3 SiTU-GLU activation over `[..., 2 * D]` BF16 tensors."""

    def __init__(self, beta: float = 4.0, linear_beta: Optional[float] = 25.0) -> None:
        super().__init__()
        self.beta = float(beta)
        self.linear_beta = None if linear_beta is None else float(linear_beta)

    def forward(self, gate_up: torch.Tensor) -> torch.Tensor:
        return laoyao_ops.situ_and_mul(gate_up, beta=self.beta, linear_beta=self.linear_beta)

    def forward_mxfp8(self, gate_up: torch.Tensor, *, swizzled: bool = True) -> Mxfp8Activation:
        q, sf = laoyao_ops.situ_and_mul_mxfp8_quant(
            gate_up, beta=self.beta, linear_beta=self.linear_beta, swizzled=swizzled, group_size=32
        )
        return Mxfp8Activation(q, sf, swizzled=swizzled)
