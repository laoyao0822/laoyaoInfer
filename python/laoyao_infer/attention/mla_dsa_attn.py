"""Kimi-K3.1 NoPE MLA + DeepSeek Sparse Attention (DSA) layer and paged KV pool backend."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import laoyao_ops
import torch
import torch.nn.functional as F

from laoyao_infer.attention.base import AttentionBackend, AttentionLayerBase, PagedBlockTableMixin
from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.ipc.wire_codec import CacheGroupKind, CacheGroupSpec, GroupSlotDelta
from laoyao_infer.kv_pool.pool_store import PhysicalKVPool
from laoyao_infer.layers.linear import ColumnParallelLinear, ReplicatedLinear, RowParallelLinear
from laoyao_infer.layers.norm import LayerNormFP32, RMSNorm
from laoyao_infer.worker.forward_context import StepBatch, get_forward_context


@dataclass
class MlaDsaMetadata:
    phys_blocks: torch.Tensor    # int64 [T] physical page index into [num_blocks + 1]
    block_offsets: torch.Tensor  # int64 [T] intra-page offset [0, page_size)
    q_lens_cpu: list[int]
    seq_lens_cpu: list[int]
    req_slots_cpu: list[int]


class MlaDsaAttention(AttentionLayerBase):
    """Kimi-K3.1 NoPE Multi-head Latent Attention with optional DSA indexer and output gate."""

    def __init__(
        self,
        layer_id: int,
        hidden_size: int,
        num_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        mla_use_nope: bool = True,
        mla_use_output_gate: bool = True,
        rms_norm_eps: float = 1e-5,
        dsa_config: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(layer_id)
        if not mla_use_nope:
            raise ValueError("MlaDsaAttention currently supports mla_use_nope=True (Kimi K3.1 Pro)")

        ps = get_parallel_state()
        if num_heads % ps.tp_size != 0:
            raise ValueError(f"MLA num_heads ({num_heads}) must be divisible by tp_size ({ps.tp_size})")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.local_num_heads = num_heads // ps.tp_size
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.kv_latent_dim = kv_lora_rank + qk_rope_head_dim
        self.scale = 1.0 / math.sqrt(self.qk_head_dim)
        self.use_output_gate = mla_use_output_gate

        self.q_a_proj = ReplicatedLinear(hidden_size, q_lora_rank, dtype, device, bias=False)
        self.q_a_layernorm = RMSNorm(q_lora_rank, rms_norm_eps, dtype, device)
        self.q_b_proj = ColumnParallelLinear(q_lora_rank, num_heads * self.qk_head_dim, dtype, device, bias=False)

        self.kv_a_proj_with_mqa = ReplicatedLinear(hidden_size, self.kv_latent_dim, dtype, device, bias=False)
        self.kv_a_layernorm = RMSNorm(kv_lora_rank, rms_norm_eps, dtype, device)
        self.kv_b_proj = ColumnParallelLinear(
            kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim), dtype, device, bias=False
        )
        self.g_proj = (
            ColumnParallelLinear(hidden_size, num_heads * v_head_dim, dtype, device, bias=False)
            if mla_use_output_gate
            else None
        )
        self.o_proj = RowParallelLinear(num_heads * v_head_dim, hidden_size, dtype, device, bias=False)

        self.has_dsa = dsa_config is not None
        self.index_num_heads = 0
        self.index_head_dim = 0
        self.index_topk = 0
        self.index_weight_scale = 0.0
        self.indexer_wq_b: Optional[ReplicatedLinear] = None
        self.indexer_wk: Optional[ReplicatedLinear] = None
        self.indexer_weights_proj: Optional[ReplicatedLinear] = None
        self.indexer_k_norm: Optional[LayerNormFP32 | RMSNorm] = None

        if dsa_config is not None:
            index_rope_dim = int(dsa_config.get("index_rope_dim", 0))
            if index_rope_dim != 0:
                raise ValueError(f"MlaDsaAttention with mla_use_nope=True requires index_rope_dim=0, got {index_rope_dim}")
            self.index_num_heads = int(dsa_config["index_num_heads"])
            self.index_head_dim = int(dsa_config["index_head_dim"])
            self.index_topk = int(dsa_config["index_topk"])
            self.index_weight_scale = (self.index_head_dim ** -0.5) * (self.index_num_heads ** -0.5)
            k_norm_type = str(dsa_config.get("index_k_norm_type", "layernorm"))

            self.indexer_wq_b = ReplicatedLinear(
                q_lora_rank, self.index_num_heads * self.index_head_dim, dtype, device, bias=False
            )
            self.indexer_wk = ReplicatedLinear(hidden_size, self.index_head_dim, dtype, device, bias=False)
            self.indexer_weights_proj = ReplicatedLinear(hidden_size, self.index_num_heads, dtype, device, bias=False)
            if k_norm_type == "layernorm":
                self.indexer_k_norm = LayerNormFP32(self.index_head_dim, rms_norm_eps, device, bias=True)
            elif k_norm_type == "rmsnorm":
                self.indexer_k_norm = RMSNorm(self.index_head_dim, rms_norm_eps, dtype, device)
            else:
                raise ValueError(f"unsupported DSA index_k_norm_type: {k_norm_type!r}")

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.FULL)

    def backend_key(self) -> tuple[Any, ...]:
        return (MlaDsaBackend, self.kv_latent_dim, self.index_head_dim)

    def create_backend(
        self, layers: Sequence[AttentionLayerBase], dtype: torch.dtype, device: torch.device
    ) -> MlaDsaBackend:
        return MlaDsaBackend(
            num_layers=len(layers),
            kv_latent_dim=self.kv_latent_dim,
            index_head_dim=self.index_head_dim,
            dtype=dtype,
            device=device,
        )

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        del positions
        num_tokens = hidden_states.shape[0]
        q_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        q = self.q_b_proj(q_latent).view(num_tokens, self.local_num_heads, self.qk_head_dim)

        kv_a = self.kv_a_proj_with_mqa(hidden_states)
        c_kv_raw, k_pe = kv_a.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
        c_kv = self.kv_a_layernorm(c_kv_raw.contiguous())
        kv_latent = torch.cat((c_kv, k_pe), dim=-1)

        index_q: Optional[torch.Tensor] = None
        index_k: Optional[torch.Tensor] = None
        index_weights: Optional[torch.Tensor] = None
        if self.has_dsa:
            assert self.indexer_wq_b is not None
            assert self.indexer_wk is not None
            assert self.indexer_k_norm is not None
            assert self.indexer_weights_proj is not None
            index_q = self.indexer_wq_b(q_latent).view(num_tokens, self.index_num_heads, self.index_head_dim)
            index_k = self.indexer_k_norm(self.indexer_wk(hidden_states))
            index_weights = self.indexer_weights_proj(hidden_states).float() * self.index_weight_scale

        gate = self.g_proj(hidden_states) if self.g_proj is not None else None

        ctx = get_forward_context()
        if ctx.is_profile:
            out = torch.empty((num_tokens, self.local_num_heads * self.v_head_dim), dtype=q.dtype, device=q.device)
            if gate is not None:
                out = laoyao_ops.mla_output_gate(out, gate)
            return self.o_proj(out)

        backend = ctx.attn_backends[self.local_group_id]
        meta = ctx.attn_metadata[self.local_group_id]
        attn_out = backend.forward(q, kv_latent, index_q, index_k, index_weights, self, meta)
        attn_flat = attn_out.reshape(num_tokens, self.local_num_heads * self.v_head_dim).contiguous()
        if gate is not None:
            attn_flat = laoyao_ops.mla_output_gate(attn_flat, gate)
        return self.o_proj(attn_flat)


class MlaDsaBackend(AttentionBackend, PagedBlockTableMixin):
    """Packs `[kv_latent (576) | index_k (128)]` per token in TP-shared Layer-First PhysicalKVPool."""

    def __init__(
        self,
        num_layers: int,
        kv_latent_dim: int,
        index_head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self._num_layers = num_layers
        self.kv_latent_dim = kv_latent_dim
        self.index_head_dim = index_head_dim
        self.token_dim = kv_latent_dim + index_head_dim
        self.dtype = dtype
        self.device = device
        self.kv_cache: Optional[torch.Tensor] = None

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.FULL)

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def tp_shared_kv(self) -> bool:
        return True

    def page_bytes_per_layer(self, page_size: int) -> int:
        elem_bytes = torch.empty((), dtype=self.dtype).element_size()
        return page_size * self.token_dim * elem_bytes

    def init_pool(self, hbm_pool: PhysicalKVPool, page_size: int, max_reqs: int, max_model_len: int) -> None:
        self._init_block_table(max_reqs, max_model_len, page_size, self.device)
        # 零拷贝绑定统一 Layer-First HBM 物理池：[L, num_blocks+1, page_size, kv_latent_dim + index_head_dim]。
        self.kv_cache = hbm_pool.view_as(self.dtype, (page_size, self.token_dim))

    def release_pool(self) -> None:
        self.kv_cache = None

    def free_slots(self, freed_slots: list[int]) -> None:
        self._free_block_table_slots(freed_slots)

    def apply_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        self._apply_full_deltas(deltas)

    def prepare_metadata(self, batch: StepBatch) -> MlaDsaMetadata:
        phys_blocks, block_offsets = self._compute_block_offsets(batch)
        return MlaDsaMetadata(
            phys_blocks=phys_blocks,
            block_offsets=block_offsets,
            q_lens_cpu=batch.q_lens_cpu,
            seq_lens_cpu=batch.seq_lens_cpu,
            req_slots_cpu=batch.req_slots_cpu,
        )

    def forward(  # type: ignore[override]
        self,
        q: torch.Tensor,
        kv_latent: torch.Tensor,
        index_q: Optional[torch.Tensor],
        index_k: Optional[torch.Tensor],
        index_weights: Optional[torch.Tensor],
        layer: MlaDsaAttention,
        meta: MlaDsaMetadata,
    ) -> torch.Tensor:
        assert self.kv_cache is not None
        layer_cache = self.kv_cache[layer.local_layer_idx]  # [B+1, P, token_dim]

        # 1. 向量化写入本步新算的 [kv_latent | index_k] 至统一物理页视图。
        if self.index_head_dim > 0:
            assert index_k is not None
            packed = torch.cat((kv_latent, index_k), dim=-1)
        else:
            packed = kv_latent
        layer_cache[meta.phys_blocks, meta.block_offsets] = packed

        # 2. 按请求从 paged 池聚合压缩 KV 并执行 NoPE Sparse-MLA + DSA（Stage 3a 精确数学实现）。
        out = torch.empty((q.shape[0], layer.local_num_heads, layer.v_head_dim), dtype=q.dtype, device=q.device)
        offset = 0
        for req_slot, q_len, kv_len in zip(meta.req_slots_cpu, meta.q_lens_cpu, meta.seq_lens_cpu):
            num_pages = (kv_len + self.page_size - 1) // self.page_size
            page_ids = self.block_table[req_slot, :num_pages].long()
            seq_packed = layer_cache.index_select(0, page_ids).reshape(-1, self.token_dim)[:kv_len]

            kv_seq = seq_packed[:, : self.kv_latent_dim]
            c_kv_seq = kv_seq[:, : layer.kv_lora_rank]
            k_pe_seq = kv_seq[:, layer.kv_lora_rank :]  # [kv_len, qk_rope_head_dim]

            kv_b = layer.kv_b_proj(c_kv_seq).view(
                kv_len, layer.local_num_heads, layer.qk_nope_head_dim + layer.v_head_dim
            )
            k_nope, v_seq = kv_b.split((layer.qk_nope_head_dim, layer.v_head_dim), dim=-1)
            k_pe_exp = k_pe_seq.unsqueeze(1).expand(kv_len, layer.local_num_heads, layer.qk_rope_head_dim)
            k_seq = torch.cat((k_nope, k_pe_exp), dim=-1)  # [kv_len, H_local, qk_head_dim]

            q_i = q[offset : offset + q_len].transpose(0, 1).unsqueeze(0)  # [1, H_local, q_len, qk_head_dim]
            k_i = k_seq.transpose(0, 1).unsqueeze(0)
            v_i = v_seq.transpose(0, 1).unsqueeze(0)

            q_pos = torch.arange(kv_len - q_len, kv_len, device=q.device)
            k_pos = torch.arange(kv_len, device=q.device)
            causal_mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [q_len, kv_len]

            if layer.has_dsa and kv_len > layer.index_topk:
                assert index_q is not None and index_weights is not None
                idx_k_seq = seq_packed[:, self.kv_latent_dim :]  # [kv_len, index_head_dim]
                idx_q_i = index_q[offset : offset + q_len].float()
                idx_w_i = index_weights[offset : offset + q_len]  # [q_len, index_num_heads]
                raw_dot = torch.einsum("qhd,kd->qhk", idx_q_i, idx_k_seq.float())
                scores = (F.relu(raw_dot) * idx_w_i.unsqueeze(-1)).sum(dim=1)  # [q_len, kv_len]
                scores = scores.masked_fill(~causal_mask, float("-inf"))

                topk_idx = scores.topk(layer.index_topk, dim=-1, sorted=False).indices
                sparse_mask = torch.zeros_like(causal_mask)
                sparse_mask.scatter_(1, topk_idx, True)
                # 对历史长度 <= index_topk 的 query 行保留全部因果键。
                short_rows = (q_pos + 1) <= layer.index_topk
                attn_mask = torch.where(short_rows.unsqueeze(1), causal_mask, sparse_mask & causal_mask)
                attn_out = F.scaled_dot_product_attention(
                    q_i, k_i, v_i, attn_mask=attn_mask.unsqueeze(0).unsqueeze(0), scale=layer.scale, is_causal=False
                )
            elif q_len == 1:
                attn_out = F.scaled_dot_product_attention(q_i, k_i, v_i, scale=layer.scale, is_causal=False)
            elif q_len == kv_len:
                attn_out = F.scaled_dot_product_attention(q_i, k_i, v_i, scale=layer.scale, is_causal=True)
            else:
                attn_out = F.scaled_dot_product_attention(
                    q_i, k_i, v_i, attn_mask=causal_mask.unsqueeze(0).unsqueeze(0), scale=layer.scale, is_causal=False
                )

            out[offset : offset + q_len] = attn_out.squeeze(0).transpose(0, 1)
            offset += q_len
        return out
