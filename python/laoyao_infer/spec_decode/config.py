"""Draft model config loading and Speculator factory."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.nn as nn

from laoyao_infer.attention.kda_attn import KdaBackend
from laoyao_infer.spec_decode.base import Speculator

if TYPE_CHECKING:
    from laoyao_infer.attention.base import AttentionBackend

_DSPARK_ARCHITECTURES = {"DSparkDraftModel", "Qwen3DSparkForCausalLM"}
_DRAFT_KV_DTYPES: dict[str, torch.dtype] = {
    "auto": torch.bfloat16,
    "bf16": torch.bfloat16,
    "fp8_e4m3": torch.float8_e4m3fn,
}


@dataclass(frozen=True)
class DSparkConfig:
    """Validated DSpark draft model configuration (matches Kimi-K3.1-Pro-DSpark config.json)."""

    num_hidden_layers: int
    hidden_size: int
    target_hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    draft_vocab_size: int
    sliding_window: int
    causal: bool
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    block_size: int
    num_speculative_tokens: int
    mask_token_id: int
    markov_rank: int
    sample_from_anchor: bool
    aux_hidden_state_layer_ids: tuple[int, ...]


def load_dspark_config(
    speculative_model_path: str,
    target_config: dict[str, Any],
    num_speculative_tokens: int,
) -> DSparkConfig:
    cfg_path = Path(speculative_model_path) / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"speculative model config.json not found: {cfg_path}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    archs = set(raw.get("architectures") or ())
    if not (archs & _DSPARK_ARCHITECTURES):
        raise ValueError(
            f"unsupported speculative model architectures {sorted(archs)}; expected one of {sorted(_DSPARK_ARCHITECTURES)}"
        )

    tlc = raw.get("transformer_layer_config") or raw
    target_hidden = int(raw.get("target_hidden_size") or target_config["hidden_size"])
    target_vocab = int(target_config["vocab_size"])
    target_layers = int(target_config["num_hidden_layers"])

    aux_ids = tuple(int(x) for x in (raw.get("aux_hidden_state_layer_ids") or ()))
    if not aux_ids:
        raise ValueError("DSpark config missing non-empty aux_hidden_state_layer_ids")
    for lid in aux_ids:
        if lid < 1 or lid > target_layers:
            raise ValueError(
                f"DSpark aux_hidden_state_layer_ids entry {lid} out of 1-indexed target layer range [1, {target_layers}]"
            )

    block_size = int(raw.get("block_size", num_speculative_tokens))
    causal = not bool(raw.get("sliding_window_non_causal", False))
    if num_speculative_tokens <= 0 or num_speculative_tokens > block_size:
        raise ValueError(
            f"DSpark requires 1 <= num_speculative_tokens ({num_speculative_tokens}) <= block_size ({block_size})"
        )
    if not causal and num_speculative_tokens != block_size:
        raise ValueError(
            f"non-causal DSpark requires num_speculative_tokens ({num_speculative_tokens}) == block_size ({block_size})"
        )

    sample_from_anchor = bool(raw.get("sample_from_anchor", True))
    if not sample_from_anchor:
        raise ValueError("DSpark currently requires sample_from_anchor=True")

    hidden_act = str(tlc.get("hidden_act", "silu"))
    if hidden_act != "silu":
        raise ValueError(f"DSpark requires hidden_act='silu', got {hidden_act!r}")

    head_dim = int(tlc["head_dim"])
    if head_dim not in (64, 128):
        raise ValueError(f"DSpark SM103 paged_gqa_fwd requires head_dim in (64, 128), got {head_dim}")

    vocab_size = int(tlc.get("vocab_size", target_vocab))
    draft_vocab_size = int(raw.get("draft_vocab_size") or vocab_size)
    if vocab_size != target_vocab or draft_vocab_size != target_vocab:
        raise ValueError(
            f"DSpark requires vocab_size ({vocab_size}) and draft_vocab_size ({draft_vocab_size}) "
            f"to match target vocab_size ({target_vocab})"
        )

    sliding_window = int(tlc.get("sliding_window") or 0)
    if sliding_window <= 0:
        raise ValueError(f"DSpark requires positive sliding_window, got {sliding_window}")

    rope_params = tlc.get("rope_parameters") or {}
    rope_theta = float(rope_params.get("rope_theta", tlc.get("rope_theta", 10000.0)))
    markov_rank = int(raw["markov_rank"])
    if markov_rank <= 0 or (markov_rank % 8) != 0:
        raise ValueError(f"DSpark markov_rank must be positive and divisible by 8, got {markov_rank}")

    return DSparkConfig(
        num_hidden_layers=int(tlc["num_hidden_layers"]),
        hidden_size=int(tlc["hidden_size"]),
        target_hidden_size=target_hidden,
        intermediate_size=int(tlc["intermediate_size"]),
        num_attention_heads=int(tlc["num_attention_heads"]),
        num_key_value_heads=int(tlc["num_key_value_heads"]),
        head_dim=head_dim,
        vocab_size=vocab_size,
        draft_vocab_size=draft_vocab_size,
        sliding_window=sliding_window,
        causal=causal,
        rms_norm_eps=float(tlc.get("rms_norm_eps", 1e-5)),
        rope_theta=rope_theta,
        max_position_embeddings=int(tlc.get("max_position_embeddings", 131072)),
        block_size=block_size,
        num_speculative_tokens=num_speculative_tokens,
        mask_token_id=int(raw["mask_token_id"]),
        markov_rank=markov_rank,
        sample_from_anchor=sample_from_anchor,
        aux_hidden_state_layer_ids=aux_ids,
    )


def create_speculator(
    *,
    speculative_model_path: str,
    num_speculative_tokens: int,
    role: str,
    target_model: nn.Module,
    target_config: dict[str, Any],
    target_attn_backends: list[AttentionBackend],
    max_model_len: int,
    dtype: torch.dtype,
    device: torch.device,
    output_rank: int,
    draft_kv_cache_dtype: str = "auto",
    load_format: str = "auto",
    rejection_method: str = "strict",
) -> Speculator:
    from laoyao_infer.spec_decode.dspark_runner import DSparkSpeculator

    kv_dtype = _DRAFT_KV_DTYPES.get(draft_kv_cache_dtype)
    if kv_dtype is None:
        raise ValueError(f"DSpark unsupported draft_kv_cache_dtype: {draft_kv_cache_dtype!r}")
    dspark_cfg = load_dspark_config(speculative_model_path, target_config, num_speculative_tokens)
    kda_backend: Optional[KdaBackend] = next(
        (b for b in target_attn_backends if isinstance(b, KdaBackend)), None
    )
    return DSparkSpeculator(
        config=dspark_cfg,
        model_path=speculative_model_path,
        role=role,
        target_model=target_model,
        kda_backend=kda_backend,
        max_model_len=max_model_len,
        dtype=dtype,
        device=device,
        output_rank=output_rank,
        kv_cache_dtype=kv_dtype,
        load_format=load_format,
        rejection_method=rejection_method,
    )
