"""Normalization and Block Attention Residual layers backed by laoyaoOps SM103 AOT kernels."""

from __future__ import annotations

from typing import Optional

import laoyao_ops
import torch
import torch.nn as nn

from laoyao_infer.layers.mxfp8_proj import Mxfp8Activation


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones((hidden_size,), dtype=dtype, device=device), requires_grad=False)

    def load_weight(self, loaded: torch.Tensor) -> None:
        if loaded.shape != self.weight.shape:
            raise ValueError(f"RMSNorm weight shape mismatch: expected {tuple(self.weight.shape)}, got {tuple(loaded.shape)}")
        self.weight.data.copy_(loaded.to(dtype=self.weight.dtype, device=self.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return laoyao_ops.rmsnorm(x, self.weight, eps=self.eps)

    def forward_mxfp8(self, x: torch.Tensor, *, swizzled: bool = True) -> Mxfp8Activation:
        x_c = x if (x.is_contiguous() and (x.data_ptr() & 15) == 0) else x.contiguous()
        q, sf = laoyao_ops.rmsnorm_mxfp8_quant(x_c, self.weight, eps=self.eps, swizzled=swizzled)
        return Mxfp8Activation(q, sf, swizzled=swizzled)


class LayerNormFP32(nn.Module):
    """FP32-computed LayerNorm (e.g. Kimi-K3.1 DSA indexer `k_norm`), keeping BF16 I/O."""

    def __init__(
        self,
        dim: int,
        eps: float,
        device: torch.device,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones((dim,), dtype=torch.float32, device=device), requires_grad=False)
        self.bias = (
            nn.Parameter(torch.zeros((dim,), dtype=torch.float32, device=device), requires_grad=False)
            if bias
            else None
        )

    def load_weight(self, loaded: torch.Tensor) -> None:
        if loaded.shape != self.weight.shape:
            raise ValueError(
                f"LayerNormFP32 weight shape mismatch: expected {tuple(self.weight.shape)}, got {tuple(loaded.shape)}"
            )
        self.weight.data.copy_(loaded.to(dtype=torch.float32, device=self.weight.device))

    def load_bias(self, loaded: torch.Tensor) -> None:
        if self.bias is None:
            raise ValueError("LayerNormFP32 does not have bias")
        if loaded.shape != self.bias.shape:
            raise ValueError(
                f"LayerNormFP32 bias shape mismatch: expected {tuple(self.bias.shape)}, got {tuple(loaded.shape)}"
            )
        self.bias.data.copy_(loaded.to(dtype=torch.float32, device=self.bias.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return laoyao_ops.layernorm_fp32(x, self.weight, self.bias, eps=self.eps)


class FusedRMSNormGated(nn.Module):
    """Gated RMSNorm (`norm_before_gate=True`) used on KDA prefill outputs."""

    def __init__(
        self,
        dim: int,
        eps: float,
        device: torch.device,
        weight_dtype: torch.dtype = torch.float32,
        activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.activation = activation
        self.weight = nn.Parameter(torch.ones((dim,), dtype=weight_dtype, device=device), requires_grad=False)

    def load_weight(self, loaded: torch.Tensor) -> None:
        if loaded.shape != self.weight.shape:
            raise ValueError(
                f"FusedRMSNormGated weight shape mismatch: expected {tuple(self.weight.shape)}, got {tuple(loaded.shape)}"
            )
        self.weight.data.copy_(loaded.to(dtype=self.weight.dtype, device=self.weight.device))

    def forward(self, x: torch.Tensor, gate: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
        return laoyao_ops.fused_rmsnorm_gated(
            x, gate, self.weight, eps=self.eps, activation=self.activation, out=x if inplace else None
        )

    def forward_mxfp8(
        self, x: torch.Tensor, gate: torch.Tensor, *, swizzled: bool = True
    ) -> Mxfp8Activation:
        q, sf = laoyao_ops.fused_rmsnorm_gated_mxfp8_quant(
            x, gate, self.weight, eps=self.eps, activation=self.activation, swizzled=swizzled
        )
        return Mxfp8Activation(q, sf, swizzled=swizzled)


class AttnResidual(nn.Module):
    """Kimi-K3 Block Attention Residual with offline `cw = bf16(res_norm * res_proj)` folding."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = float(eps)
        self.register_buffer("_res_norm_w", torch.ones((hidden_size,), dtype=dtype, device=device), persistent=False)
        self.register_buffer("_res_proj_w", torch.zeros((hidden_size,), dtype=dtype, device=device), persistent=False)
        self.register_buffer("cw", torch.zeros((hidden_size,), dtype=dtype, device=device), persistent=False)

    def _refold_cw(self) -> None:
        self.cw.copy_((self._res_norm_w.float() * self._res_proj_w.float()).to(self.cw.dtype))

    def load_res_norm_weight(self, loaded: torch.Tensor) -> None:
        if loaded.shape != (self.hidden_size,):
            raise ValueError(
                f"AttnResidual res_norm shape mismatch: expected ({self.hidden_size},), got {tuple(loaded.shape)}"
            )
        self._res_norm_w.copy_(loaded.to(dtype=self.cw.dtype, device=self.cw.device))
        self._refold_cw()

    def load_res_proj_weight(self, loaded: torch.Tensor) -> None:
        w = loaded.squeeze(0) if loaded.ndim == 2 and loaded.shape[0] == 1 else loaded
        if w.shape != (self.hidden_size,):
            raise ValueError(
                f"AttnResidual res_proj shape mismatch: expected ({self.hidden_size},) or (1, {self.hidden_size}), "
                f"got {tuple(loaded.shape)}"
            )
        self._res_proj_w.copy_(w.to(dtype=self.cw.dtype, device=self.cw.device))
        self._refold_cw()

    def forward(
        self,
        prefix: torch.Tensor,
        bank: torch.Tensor,
        out_norm_w: torch.Tensor,
        nvb: int,
        write_prefix: bool = False,
        *,
        delta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return laoyao_ops.attn_residual(
            prefix,
            bank,
            self.cw,
            out_norm_w,
            nvb=nvb,
            eps=self.eps,
            write_prefix=write_prefix,
            delta=delta,
        )

    def forward_mxfp8(
        self,
        prefix: torch.Tensor,
        bank: torch.Tensor,
        out_norm_w: torch.Tensor,
        nvb: int,
        write_prefix: bool = False,
        *,
        swizzled: bool = True,
        return_bf16: bool = False,
        delta: Optional[torch.Tensor] = None,
    ) -> tuple[Mxfp8Activation, Optional[torch.Tensor]]:
        res = laoyao_ops.attn_residual_mxfp8_quant(
            prefix,
            bank,
            self.cw,
            out_norm_w,
            nvb=nvb,
            eps=self.eps,
            write_prefix=write_prefix,
            swizzled=swizzled,
            return_bf16=return_bf16,
            delta=delta,
        )
        return Mxfp8Activation(res[0], res[1], swizzled=swizzled), (res[2] if return_bf16 else None)
