"""Deterministic GPU-resident dummy weight initializer for `--load-format dummy`."""

from __future__ import annotations

import torch
import torch.nn as nn

from laoyao_infer.attention.kda_attn import KdaAttention
from laoyao_infer.layers.latent_moe import LatentMoE
from laoyao_infer.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from laoyao_infer.layers.norm import AttnResidual, FusedRMSNormGated, LayerNormFP32, RMSNorm

# UE8M0 scale = 120 -> 2^(120 - 127) = 2^-7 ≈ 0.0078125（远离 0xFF NaN 与大指数溢出）。
_MXFP4_DUMMY_UE8M0 = 120
_MXFP4_DUMMY_UE8M0_I32 = (
    _MXFP4_DUMMY_UE8M0
    | (_MXFP4_DUMMY_UE8M0 << 8)
    | (_MXFP4_DUMMY_UE8M0 << 16)
    | (_MXFP4_DUMMY_UE8M0 << 24)
)


@torch.no_grad()
def initialize_dummy_weights(model: nn.Module, *, seed: int = 42) -> None:
    """Populate all model parameters and quantized weight buffers on-device without disk IO.

    Uses a deterministic seed so replicated weights stay bit-identical across TP ranks, keeps
    all normalization/decay/MXFP4 scale tensors well-conditioned (zero NaN/Inf), refreshes
    derived weight caches (e.g. `SharedExperts._w_down_t`), and preserves computed buffers
    such as RoPE/Vision sinusoidal tables.
    """
    generators: dict[torch.device, torch.Generator] = {}

    def _gen(device: torch.device) -> torch.Generator:
        gen = generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            generators[device] = gen
        return gen

    # 1. 初始化所有浮点参数（按 data_ptr 去重，避免 tie_word_embeddings 重复写）。
    seen_ptrs: set[int] = set()
    for param in model.parameters():
        ptr = param.data.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        if param.is_floating_point():
            param.data.uniform_(-1e-3, 1e-3, generator=_gen(param.device))
        else:
            param.data.zero_()

    # 2. 修正 Norm、Linear bias、AttnRes、KDA 衰减、MXFP4 MoE 量化缓冲及派生缓存。
    for module in model.modules():
        if isinstance(module, (RMSNorm, LayerNormFP32, FusedRMSNormGated, nn.RMSNorm, nn.LayerNorm)):
            if getattr(module, "weight", None) is not None:
                module.weight.data.fill_(1.0)
            if getattr(module, "bias", None) is not None:
                module.bias.data.zero_()
        elif isinstance(module, (ColumnParallelLinear, RowParallelLinear, ReplicatedLinear, QKVParallelLinear)):
            if getattr(module, "bias", None) is not None:
                module.bias.data.zero_()
        elif isinstance(module, AttnResidual):
            module._res_norm_w.fill_(1.0)
            module._res_proj_w.zero_()
            module.cw.zero_()
        elif isinstance(module, KdaAttention):
            module.a_log.data.fill_(-1.0)
            module.dt_bias.data.zero_()
        elif isinstance(module, LatentMoE):
            gen = _gen(module.w13_q.device)
            module.w13_q.random_(0, 256, generator=gen)
            module.w2_q.random_(0, 256, generator=gen)
            sf_val = _MXFP4_DUMMY_UE8M0_I32 if module.w13_sf.dtype == torch.int32 else _MXFP4_DUMMY_UE8M0
            module.w13_sf.fill_(sf_val)
            module.w2_sf.fill_(sf_val)
            if module.e_score_correction_bias is not None:
                module.e_score_correction_bias.data.zero_()
            if module.shared_experts is not None:
                module.shared_experts.prepare_weight_ag()
        elif hasattr(module, "stacked_k_norm") and isinstance(getattr(module, "stacked_k_norm"), nn.Parameter):
            module.stacked_k_norm.data.fill_(1.0)
