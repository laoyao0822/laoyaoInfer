"""Standard Llama-architecture causal LM (pure forward: zero IPC, block-table, or CUDA Graph coupling)."""

from __future__ import annotations

from typing import Any, Iterable, Optional

import torch
import torch.nn as nn

from laoyao_infer.attention.base import CacheDtypeConfig
from laoyao_infer.attention.full_attn import FullAttention
from laoyao_infer.layers.activation import SiLUAndMul
from laoyao_infer.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from laoyao_infer.layers.norm import RMSNorm
from laoyao_infer.layers.rotary import RotaryEmbedding
from laoyao_infer.worker.forward_context import get_forward_context


class LlamaAttention(nn.Module):
    def __init__(self, layer_id: int, config: dict[str, Any], dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        hidden_size = int(config["hidden_size"])
        total_heads = int(config["num_attention_heads"])
        total_kv_heads = int(config.get("num_key_value_heads", total_heads))
        head_dim = int(config.get("head_dim", hidden_size // total_heads))
        attn_bias = bool(config.get("attention_bias", False))
        rope_theta = float(config.get("rope_theta", 10000.0))
        max_pos = int(config.get("max_position_embeddings", 4096))

        self.head_dim = head_dim
        self.qkv_proj = QKVParallelLinear(
            hidden_size, head_dim, total_heads, total_kv_heads, dtype, device, bias=attn_bias
        )
        self.rotary_emb = RotaryEmbedding(head_dim, max_pos, rope_theta, dtype, device)
        self.attn = FullAttention(layer_id, self.qkv_proj.num_heads, self.qkv_proj.num_kv_heads, head_dim)
        self.o_proj = RowParallelLinear(total_heads * head_dim, hidden_size, dtype, device, bias=False)

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv_proj(hidden_states)
        q = q.view(-1, self.qkv_proj.num_heads, self.head_dim)
        k = k.view(-1, self.qkv_proj.num_kv_heads, self.head_dim)
        v = v.view(-1, self.qkv_proj.num_kv_heads, self.head_dim)
        q, k = self.rotary_emb(positions, q, k)
        attn_out = self.attn(q, k, v).reshape(-1, self.qkv_proj.q_size)
        return self.o_proj(attn_out)


class LlamaMLP(nn.Module):
    def __init__(self, config: dict[str, Any], dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        hidden_size = int(config["hidden_size"])
        intermediate_size = int(config["intermediate_size"])
        self.gate_up_proj = MergedColumnParallelLinear(hidden_size, (intermediate_size, intermediate_size), dtype, device)
        self.act = SiLUAndMul()
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, dtype, device, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_up_proj(x)))


class LlamaDecoderLayer(nn.Module):
    def __init__(self, layer_id: int, config: dict[str, Any], dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        hidden_size = int(config["hidden_size"])
        rms_eps = float(config.get("rms_norm_eps", 1e-5))
        self.input_layernorm = RMSNorm(hidden_size, rms_eps, dtype, device)
        self.self_attn = LlamaAttention(layer_id, config, dtype, device)
        self.post_attention_layernorm = RMSNorm(hidden_size, rms_eps, dtype, device)
        self.mlp = LlamaMLP(config, dtype, device)

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states), positions)
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class LlamaForCausalLM(nn.Module):
    def __init__(
        self,
        config: dict[str, Any],
        dtype: torch.dtype,
        device: torch.device,
        cache_dtypes: Optional[CacheDtypeConfig] = None,
    ) -> None:
        super().__init__()
        if cache_dtypes is not None:
            if cache_dtypes.kv_cache_dtype not in ("auto", "bf16"):
                raise ValueError(f"LlamaForCausalLM does not support kv_cache_dtype={cache_dtypes.kv_cache_dtype!r}")
            if cache_dtypes.indexer_kv_dtype != "auto":
                raise ValueError(f"LlamaForCausalLM has no DSA indexer (indexer_kv_dtype={cache_dtypes.indexer_kv_dtype!r})")
            if cache_dtypes.linear_state_dtype != "auto":
                raise ValueError(f"LlamaForCausalLM has no linear state (linear_state_dtype={cache_dtypes.linear_state_dtype!r})")
        self.config = config
        self.dtype = dtype
        self.device = device
        vocab_size = int(config["vocab_size"])
        hidden_size = int(config["hidden_size"])
        num_layers = int(config["num_hidden_layers"])
        rms_eps = float(config.get("rms_norm_eps", 1e-5))
        self.tie_word_embeddings = bool(config.get("tie_word_embeddings", False))

        self.embed_tokens = VocabParallelEmbedding(vocab_size, hidden_size, dtype, device)
        self.layers = nn.ModuleList([LlamaDecoderLayer(i, config, dtype, device) for i in range(num_layers)])
        self.norm = RMSNorm(hidden_size, rms_eps, dtype, device)
        self.lm_head = ColumnParallelLinear(hidden_size, vocab_size, dtype, device, bias=False, gather_output=True)
        if self.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = layer(hidden, positions)
        out_rows = get_forward_context().output_row_indices
        if out_rows is not None:
            if out_rows.numel() == 0:
                return hidden[:0]
            if out_rows.numel() < hidden.shape[0]:
                hidden = hidden.index_select(0, out_rows)
        return self.norm(hidden)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        loaded_names: set[str] = set()
        for name, tensor in weights:
            if name == "model.embed_tokens.weight":
                self.embed_tokens.load_weight(tensor)
                loaded_names.add(name)
            elif name == "model.norm.weight":
                self.norm.weight.data.copy_(tensor.to(dtype=self.dtype, device=self.device))
                loaded_names.add(name)
            elif name == "lm_head.weight":
                if not self.tie_word_embeddings:
                    self.lm_head.load_weight(tensor)
                loaded_names.add(name)
            elif name.startswith("model.layers."):
                parts = name.split(".")
                layer_idx = int(parts[2])
                suffix = ".".join(parts[3:])
                layer = self.layers[layer_idx]
                assert isinstance(layer, LlamaDecoderLayer)
                if suffix == "input_layernorm.weight":
                    layer.input_layernorm.weight.data.copy_(tensor.to(dtype=self.dtype, device=self.device))
                elif suffix == "post_attention_layernorm.weight":
                    layer.post_attention_layernorm.weight.data.copy_(tensor.to(dtype=self.dtype, device=self.device))
                elif suffix == "self_attn.q_proj.weight":
                    layer.self_attn.qkv_proj.load_qkv_weight("q", tensor)
                elif suffix == "self_attn.k_proj.weight":
                    layer.self_attn.qkv_proj.load_qkv_weight("k", tensor)
                elif suffix == "self_attn.v_proj.weight":
                    layer.self_attn.qkv_proj.load_qkv_weight("v", tensor)
                elif suffix == "self_attn.q_proj.bias":
                    layer.self_attn.qkv_proj.load_qkv_bias("q", tensor)
                elif suffix == "self_attn.k_proj.bias":
                    layer.self_attn.qkv_proj.load_qkv_bias("k", tensor)
                elif suffix == "self_attn.v_proj.bias":
                    layer.self_attn.qkv_proj.load_qkv_bias("v", tensor)
                elif suffix == "self_attn.o_proj.weight":
                    layer.self_attn.o_proj.load_weight(tensor)
                elif suffix == "mlp.gate_proj.weight":
                    layer.mlp.gate_up_proj.load_sub_weight(0, tensor)
                elif suffix == "mlp.up_proj.weight":
                    layer.mlp.gate_up_proj.load_sub_weight(1, tensor)
                elif suffix == "mlp.down_proj.weight":
                    layer.mlp.down_proj.load_weight(tensor)
                else:
                    raise ValueError(f"unexpected Llama weight key: {name}")
                loaded_names.add(name)
            else:
                raise ValueError(f"unexpected Llama weight key: {name}")

        if "model.embed_tokens.weight" not in loaded_names or "model.norm.weight" not in loaded_names:
            raise ValueError("checkpoint missing required embed_tokens or final norm weight")
        if not self.tie_word_embeddings and "lm_head.weight" not in loaded_names:
            raise ValueError("checkpoint missing lm_head.weight")
