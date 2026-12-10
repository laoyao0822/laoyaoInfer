"""Qwen3 DSpark 5-layer Causal SWA-2048 draft model backed by laoyaoOps SM103 AOT kernels."""

from __future__ import annotations

import math
from typing import Iterable, Optional

import laoyao_ops
import torch
import torch.nn as nn

from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from laoyao_infer.layers.norm import RMSNorm
from laoyao_infer.spec_decode.config import DSparkConfig
from laoyao_infer.weights.weight_loader import copy_sharded_weight


def _build_cos_sin_cache(max_pos: int, head_dim: int, rope_theta: float, device: torch.device) -> torch.Tensor:
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()


def _resolve_kv_sharding(total_num_kv_heads: int, tp_rank: int, tp_size: int) -> tuple[int, int, int]:
    """Return `(local_num_kv_heads, kv_rank, kv_shards)` matching `QKVParallelLinear`."""
    if total_num_kv_heads >= tp_size:
        if total_num_kv_heads % tp_size != 0:
            raise ValueError(f"num_kv_heads ({total_num_kv_heads}) must be divisible by tp_size ({tp_size})")
        return total_num_kv_heads // tp_size, tp_rank, tp_size
    if tp_size % total_num_kv_heads != 0:
        raise ValueError(f"tp_size ({tp_size}) must be divisible by num_kv_heads ({total_num_kv_heads})")
    replicas = tp_size // total_num_kv_heads
    return 1, tp_rank // replicas, total_num_kv_heads


class DSparkDecoderLayer(nn.Module):
    """One Qwen3 SWA-2048 decoder layer with fused Q/K RMSNorm, RoPE, paged KV insert, and paged GQA."""

    def __init__(self, cfg: DSparkConfig, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.rms_norm_eps = cfg.rms_norm_eps
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(cfg.head_dim)
        self.sliding_window = cfg.sliding_window
        self.causal = cfg.causal

        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.qkv_proj = QKVParallelLinear(
            cfg.hidden_size,
            cfg.head_dim,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            dtype,
            device,
            bias=False,
        )
        self.local_num_heads = self.qkv_proj.num_heads
        self.local_num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps, dtype, device)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps, dtype, device)
        self.o_proj = RowParallelLinear(
            cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, dtype, device, bias=False
        )

        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.gate_up_proj = MergedColumnParallelLinear(
            cfg.hidden_size, (cfg.intermediate_size, cfg.intermediate_size), dtype, device
        )
        self.down_proj = RowParallelLinear(cfg.intermediate_size, cfg.hidden_size, dtype, device, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache_layer: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        batch_size: int,
        query_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            normed = self.input_layernorm(hidden_states)
        else:
            normed, residual = laoyao_ops.fused_add_rmsnorm(
                hidden_states, residual, self.input_layernorm.weight, eps=self.rms_norm_eps
            )

        q_flat, k_flat, v_flat = self.qkv_proj(normed)
        q = q_flat.unflatten(1, (self.local_num_heads, self.head_dim))
        k = k_flat.unflatten(1, (self.local_num_kv_heads, self.head_dim))
        v = v_flat.unflatten(1, (self.local_num_kv_heads, self.head_dim))

        q = laoyao_ops.rmsnorm(q, self.q_norm.weight, eps=self.rms_norm_eps)
        laoyao_ops.rotary_embedding(positions, q, None, cos_sin_cache, is_neox_style=True)
        laoyao_ops.paged_kv_cache_insert(
            k,
            v,
            kv_cache_layer,
            slot_mapping,
            k_norm_weight=self.k_norm.weight,
            rms_norm_eps=self.rms_norm_eps,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            is_neox=True,
        )

        attn_out = laoyao_ops.paged_gqa_fwd(
            q.view(batch_size, query_len, self.local_num_heads, self.head_dim),
            kv_cache_layer,
            block_table=block_table,
            seq_lens=seq_lens,
            sm_scale=self.scale,
            sliding_window=self.sliding_window,
            causal=self.causal,
        )
        attn_proj = self.o_proj(attn_out.reshape(batch_size * query_len, self.local_num_heads * self.head_dim))

        mlp_in, residual = laoyao_ops.fused_add_rmsnorm(
            attn_proj, residual, self.post_attention_layernorm.weight, eps=self.rms_norm_eps
        )
        mlp_out = self.down_proj(laoyao_ops.silu_and_mul(self.gate_up_proj(mlp_in)))
        return mlp_out, residual


class Qwen3DSparkModel(nn.Module):
    """DSpark draft model supporting full Decode drafting and lightweight Prefill `context_kv_only` mode."""

    def __init__(
        self,
        cfg: DSparkConfig,
        max_model_len: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        context_kv_only: bool = False,
    ) -> None:
        super().__init__()
        if dtype != torch.bfloat16:
            raise ValueError(f"Qwen3DSparkModel requires torch.bfloat16, got {dtype}")
        ps = get_parallel_state()
        self.cfg = cfg
        self.dtype = dtype
        self.device = device
        self.context_kv_only = context_kv_only
        self.num_layers = cfg.num_hidden_layers
        self.local_num_kv_heads, self._kv_rank, self._kv_shards = _resolve_kv_sharding(
            cfg.num_key_value_heads, ps.tp_rank, ps.tp_size
        )
        self.local_kv_size = self.local_num_kv_heads * cfg.head_dim

        # Context-KV 公共路径（Prefill 与 Decode 共用）：fc + hidden_norm + 跨层融合 KV 投影 + 堆叠 k_norm。
        aux_in_dim = len(cfg.aux_hidden_state_layer_ids) * cfg.target_hidden_size
        self.fc = ReplicatedLinear(aux_in_dim, cfg.hidden_size, dtype, device, bias=False)
        self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.ctx_kv_weight = nn.Parameter(
            torch.empty((self.num_layers * 2 * self.local_kv_size, cfg.hidden_size), dtype=dtype, device=device),
            requires_grad=False,
        )
        self.stacked_k_norm = nn.Parameter(
            torch.empty((self.num_layers, cfg.head_dim), dtype=dtype, device=device),
            requires_grad=False,
        )
        self.register_buffer(
            "cos_sin_cache",
            _build_cos_sin_cache(max_model_len + 16, cfg.head_dim, cfg.rope_theta, device),
            persistent=False,
        )

        if not context_kv_only:
            self.layers = nn.ModuleList([DSparkDecoderLayer(cfg, dtype, device) for _ in range(self.num_layers)])
            self.norm: Optional[RMSNorm] = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
            # Markov 头跨 TP 全卡副本，使每张卡本地零通信产出位精确一致的 draft token。
            self.markov_w1: Optional[nn.Parameter] = nn.Parameter(
                torch.empty((cfg.vocab_size, cfg.markov_rank), dtype=dtype, device=device),
                requires_grad=False,
            )
            self.markov_w2: Optional[nn.Parameter] = nn.Parameter(
                torch.empty((cfg.draft_vocab_size, cfg.markov_rank), dtype=dtype, device=device),
                requires_grad=False,
            )
        else:
            self.layers = nn.ModuleList()
            self.norm = None
            self.markov_w1 = None
            self.markov_w2 = None

    def should_load_weight(self, raw_name: str) -> bool:
        name = raw_name.removeprefix("model.")
        if name.startswith("confidence_head."):
            return False
        if not self.context_kv_only:
            return True
        if name in ("fc.weight", "hidden_norm.weight"):
            return True
        if name.startswith("layers."):
            parts = name.split(".")
            if (
                len(parts) == 5
                and parts[2] == "self_attn"
                and parts[3] in ("k_proj", "v_proj", "k_norm")
                and parts[4] == "weight"
            ):
                return True
        return False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        loaded: set[str] = set()
        for raw_name, tensor in weights:
            name = raw_name.removeprefix("model.")
            if name.startswith("confidence_head."):
                continue
            if name == "fc.weight":
                self.fc.load_weight(tensor)
                loaded.add(name)
            elif name == "hidden_norm.weight":
                self.hidden_norm.load_weight(tensor)
                loaded.add(name)
            elif name == "norm.weight":
                if self.norm is not None:
                    self.norm.load_weight(tensor)
                loaded.add(name)
            elif name == "markov_head.markov_w1.weight":
                if self.markov_w1 is not None:
                    copy_sharded_weight(self.markov_w1, tensor, shard_dim=None, tp_rank=0, tp_size=1)
                loaded.add(name)
            elif name == "markov_head.markov_w2.weight":
                if self.markov_w2 is not None:
                    copy_sharded_weight(self.markov_w2, tensor, shard_dim=None, tp_rank=0, tp_size=1)
                loaded.add(name)
            elif name.startswith("layers."):
                parts = name.split(".")
                if len(parts) < 4:
                    raise ValueError(f"unexpected DSpark layer weight key: {raw_name}")
                layer_idx = int(parts[1])
                suffix = ".".join(parts[2:])
                if layer_idx < 0 or layer_idx >= self.num_layers:
                    raise ValueError(f"DSpark layer index {layer_idx} out of range [0, {self.num_layers})")

                layer: Optional[DSparkDecoderLayer] = None if self.context_kv_only else self.layers[layer_idx]  # type: ignore[assignment]
                if suffix == "self_attn.k_proj.weight":
                    dst = self.ctx_kv_weight.narrow(0, (2 * layer_idx) * self.local_kv_size, self.local_kv_size)
                    copy_sharded_weight(dst, tensor, shard_dim=0, tp_rank=self._kv_rank, tp_size=self._kv_shards)
                    if layer is not None:
                        layer.qkv_proj.load_qkv_weight("k", tensor)
                    loaded.add(f"L{layer_idx}.k")
                elif suffix == "self_attn.v_proj.weight":
                    dst = self.ctx_kv_weight.narrow(0, (2 * layer_idx + 1) * self.local_kv_size, self.local_kv_size)
                    copy_sharded_weight(dst, tensor, shard_dim=0, tp_rank=self._kv_rank, tp_size=self._kv_shards)
                    if layer is not None:
                        layer.qkv_proj.load_qkv_weight("v", tensor)
                    loaded.add(f"L{layer_idx}.v")
                elif suffix == "self_attn.k_norm.weight":
                    self.stacked_k_norm.data[layer_idx].copy_(
                        tensor.to(dtype=self.stacked_k_norm.dtype, device=self.stacked_k_norm.device)
                    )
                    if layer is not None:
                        layer.k_norm.load_weight(tensor)
                    loaded.add(f"L{layer_idx}.k_norm")
                elif layer is None:
                    continue
                elif suffix == "input_layernorm.weight":
                    layer.input_layernorm.load_weight(tensor)
                elif suffix == "post_attention_layernorm.weight":
                    layer.post_attention_layernorm.load_weight(tensor)
                elif suffix == "self_attn.q_proj.weight":
                    layer.qkv_proj.load_qkv_weight("q", tensor)
                elif suffix == "self_attn.o_proj.weight":
                    layer.o_proj.load_weight(tensor)
                elif suffix == "self_attn.q_norm.weight":
                    layer.q_norm.load_weight(tensor)
                elif suffix == "mlp.gate_proj.weight":
                    layer.gate_up_proj.load_sub_weight(0, tensor)
                elif suffix == "mlp.up_proj.weight":
                    layer.gate_up_proj.load_sub_weight(1, tensor)
                elif suffix == "mlp.down_proj.weight":
                    layer.down_proj.load_weight(tensor)
                else:
                    raise ValueError(f"unexpected DSpark layer weight key: {raw_name}")
            else:
                raise ValueError(f"unexpected DSpark weight key: {raw_name}")

        required = {"fc.weight", "hidden_norm.weight"}
        for l_idx in range(self.num_layers):
            required.update((f"L{l_idx}.k", f"L{l_idx}.v", f"L{l_idx}.k_norm"))
        if not self.context_kv_only:
            required.update(("norm.weight", "markov_head.markov_w1.weight", "markov_head.markov_w2.weight"))
        missing = sorted(required - loaded)
        if missing:
            raise ValueError(f"DSpark checkpoint missing required weights: {missing}")

    def prefill_context_kv(
        self,
        aux_hidden: torch.Tensor,
        slot_mapping: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: torch.Tensor,
    ) -> None:
        """Project Target aux hidden states -> 1 fused GEMM -> 1 multi-layer paged KV insert (K-Norm + RoPE)."""
        num_tokens = aux_hidden.shape[0]
        if num_tokens == 0:
            return
        ctx_states = self.hidden_norm(self.fc(aux_hidden))
        all_kv = laoyao_ops.skinny_bf16_gemm(ctx_states, self.ctx_kv_weight).view(
            num_tokens, self.num_layers, 2, self.local_num_kv_heads, self.cfg.head_dim
        )
        safe_pos = positions.clamp(min=0, max=self.cos_sin_cache.shape[0] - 1)
        laoyao_ops.paged_kv_cache_insert(
            kv=all_kv,
            kv_cache=kv_cache,
            slot_mapping=slot_mapping,
            k_norm_weight=self.stacked_k_norm,
            rms_norm_eps=self.cfg.rms_norm_eps,
            positions=safe_pos,
            cos_sin_cache=self.cos_sin_cache,
            is_neox=True,
        )

    def forward_draft_logits(
        self,
        query_input_ids: torch.Tensor,
        query_positions: torch.Tensor,
        query_slot_mapping: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        draft_seq_lens: torch.Tensor,
        batch_size: int,
        query_len: int,
        target_model: nn.Module,
    ) -> torch.Tensor:
        """Run 5-layer Qwen3 SWA draft forward + shared Target embed_tokens & lm_head -> `[B, K, V]`."""
        assert not self.context_kv_only and self.norm is not None
        hidden = target_model.embed_tokens(query_input_ids)
        safe_pos = query_positions.clamp(min=0, max=self.cos_sin_cache.shape[0] - 1)
        residual: Optional[torch.Tensor] = None
        for l_idx, layer in enumerate(self.layers):
            assert isinstance(layer, DSparkDecoderLayer)
            hidden, residual = layer(
                hidden,
                residual,
                safe_pos,
                self.cos_sin_cache,
                kv_cache[l_idx],
                query_slot_mapping,
                block_table,
                draft_seq_lens,
                batch_size,
                query_len,
            )
        assert residual is not None
        hidden, _ = laoyao_ops.fused_add_rmsnorm(hidden, residual, self.norm.weight, eps=self.cfg.rms_norm_eps)
        return target_model.compute_logits(hidden).view(batch_size, query_len, self.cfg.draft_vocab_size)
