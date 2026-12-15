"""Model registry mapping HF config.json architectures to model classes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from laoyao_infer.attention.base import CacheDtypeConfig
from laoyao_infer.models.kimi_k3 import KimiLinearForCausalLM
from laoyao_infer.models.llama import LlamaForCausalLM

ModelFactory = Callable[[dict[str, Any], torch.dtype, torch.device, Optional[CacheDtypeConfig]], nn.Module]

_REGISTRY: dict[str, ModelFactory] = {
    "KimiK31ForConditionalGeneration": KimiLinearForCausalLM,
    "KimiLinearForCausalLM": KimiLinearForCausalLM,
    "LlamaForCausalLM": LlamaForCausalLM,
    "Qwen2ForCausalLM": LlamaForCausalLM,
}

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_dtype(config: dict[str, Any], override: str | None = None) -> torch.dtype:
    raw = override or config.get("dtype") or config.get("torch_dtype") or "bfloat16"
    key = str(raw).lower().removeprefix("torch.")
    if key not in _DTYPE_MAP:
        raise ValueError(f"unsupported model dtype: {raw}")
    return _DTYPE_MAP[key]


def load_model_config(model_path: str | Path) -> dict[str, Any]:
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found in {model_path}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    # 多模态包装（如 KimiK31ForConditionalGeneration）提取 text_config 并保留顶层视觉元数据。
    if isinstance(raw.get("text_config"), dict):
        text_cfg = dict(raw["text_config"])
        if not text_cfg.get("architectures") and raw.get("architectures"):
            text_cfg["architectures"] = raw["architectures"]
        for key in ("vision_config", "media_placeholder_token_id", "image_placeholder"):
            if key in raw:
                text_cfg[key] = raw[key]
        return text_cfg
    return raw


def build_model(
    config: dict[str, Any],
    device: torch.device,
    dtype_override: str | None = None,
    cache_dtypes: Optional[CacheDtypeConfig] = None,
    *,
    load_vision: bool = True,
    proj_fp8: str = "none",
) -> nn.Module:
    archs = config.get("architectures") or []
    for arch in archs:
        if arch in _REGISTRY:
            dtype = resolve_dtype(config, dtype_override)
            cls = _REGISTRY[arch]
            if cls is KimiLinearForCausalLM:
                return cls(config, dtype, device, cache_dtypes, load_vision=load_vision, proj_fp8=proj_fp8)
            if proj_fp8 != "none":
                raise ValueError(f"proj_fp8={proj_fp8!r} is not supported for architecture {arch!r}")
            return cls(config, dtype, device, cache_dtypes)
    raise ValueError(f"unsupported model architectures: {archs}")
