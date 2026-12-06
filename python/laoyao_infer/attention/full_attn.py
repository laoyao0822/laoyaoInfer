"""Standard MHA / GQA Full Attention layer and GPU KV pool backend."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from laoyao_infer.attention.base import AttentionBackend, AttentionLayerBase, PagedBlockTableMixin
from laoyao_infer.ipc.wire_codec import CacheGroupKind, CacheGroupSpec, GroupSlotDelta
from laoyao_infer.worker.forward_context import StepBatch, get_forward_context


@dataclass
class FullAttnMetadata:
    slot_mapping: torch.Tensor   # int64 [T] flat write index into [num_blocks+1, page_size]
    q_lens_cpu: list[int]
    seq_lens_cpu: list[int]
    req_slots_cpu: list[int]


class FullAttention(AttentionLayerBase):
    """Stateless MHA / GQA attention layer delegating KV storage & compute to FullAttnBackend."""

    def __init__(self, layer_id: int, num_heads: int, num_kv_heads: int, head_dim: int, scale: float | None = None) -> None:
        super().__init__(layer_id)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = scale if scale is not None else 1.0 / math.sqrt(head_dim)

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.FULL)

    def backend_key(self) -> tuple[Any, ...]:
        return (FullAttnBackend, self.num_kv_heads, self.head_dim)

    def create_backend(
        self, layers: Sequence[AttentionLayerBase], dtype: torch.dtype, device: torch.device
    ) -> FullAttnBackend:
        return FullAttnBackend(
            num_layers=len(layers),
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype=dtype,
            device=device,
        )

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        ctx = get_forward_context()
        if ctx.is_profile:
            return torch.empty_like(q)
        backend = ctx.attn_backends[self.local_group_id]
        meta = ctx.attn_metadata[self.local_group_id]
        return backend.forward(q, k, v, self, meta)


class FullAttnBackend(AttentionBackend, PagedBlockTableMixin):
    """Owns GPU K/V page pool (block 0 reserved as padding sink) and 2D GPU block table for Full MHA/GQA."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.FULL)

    def bytes_per_block(self, page_size: int) -> int:
        elem_bytes = torch.empty((), dtype=self.dtype).element_size()
        return 2 * self.num_layers * page_size * self.num_kv_heads * self.head_dim * elem_bytes

    def init_pool(self, num_blocks: int, page_size: int, max_reqs: int, max_model_len: int) -> None:
        self._init_block_table(max_reqs, max_model_len, page_size, self.device)
        # 分配 num_blocks + 1 块，0 号物理块永久保留作 padding sink（与 C++ PageId + 1 对齐）。
        shape = (self.num_layers, num_blocks + 1, page_size, self.num_kv_heads, self.head_dim)
        self.k_cache = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.v_cache = torch.zeros(shape, dtype=self.dtype, device=self.device)

    def free_slots(self, freed_slots: list[int]) -> None:
        self._free_block_table_slots(freed_slots)

    def apply_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        self._apply_full_deltas(deltas)

    def prepare_metadata(self, batch: StepBatch) -> FullAttnMetadata:
        return FullAttnMetadata(
            slot_mapping=self._compute_slot_mapping(batch),
            q_lens_cpu=batch.q_lens_cpu,
            seq_lens_cpu=batch.seq_lens_cpu,
            req_slots_cpu=batch.req_slots_cpu,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: AttentionLayerBase,
        meta: FullAttnMetadata,
    ) -> torch.Tensor:
        assert isinstance(layer, FullAttention)
        assert self.k_cache is not None and self.v_cache is not None

        # 1. 向量化写入本步新算的 K/V 至物理页池。
        layer_k = self.k_cache[layer.local_layer_idx]
        layer_v = self.v_cache[layer.local_layer_idx]
        layer_k.view(-1, self.num_kv_heads, self.head_dim)[meta.slot_mapping] = k
        layer_v.view(-1, self.num_kv_heads, self.head_dim)[meta.slot_mapping] = v

        # 2. 按请求从 paged KV 池聚合并执行精确因果 Attention（支持 Prefill / Chunked Prefill / 共享前缀 / Decode）。
        out = torch.empty_like(q)
        enable_gqa = layer.num_heads != layer.num_kv_heads
        offset = 0
        for req_slot, q_len, kv_len in zip(meta.req_slots_cpu, meta.q_lens_cpu, meta.seq_lens_cpu):
            num_pages = (kv_len + self.page_size - 1) // self.page_size
            page_ids = self.block_table[req_slot, :num_pages].long()
            k_seq = layer_k.index_select(0, page_ids).reshape(-1, self.num_kv_heads, self.head_dim)[:kv_len]
            v_seq = layer_v.index_select(0, page_ids).reshape(-1, self.num_kv_heads, self.head_dim)[:kv_len]

            q_i = q[offset : offset + q_len].transpose(0, 1).unsqueeze(0)  # [1, Hq, q_len, D]
            k_i = k_seq.transpose(0, 1).unsqueeze(0)                      # [1, Hkv, kv_len, D]
            v_i = v_seq.transpose(0, 1).unsqueeze(0)                      # [1, Hkv, kv_len, D]

            if q_len == 1:
                attn_out = F.scaled_dot_product_attention(q_i, k_i, v_i, scale=layer.scale, is_causal=False, enable_gqa=enable_gqa)
            elif q_len == kv_len:
                attn_out = F.scaled_dot_product_attention(q_i, k_i, v_i, scale=layer.scale, is_causal=True, enable_gqa=enable_gqa)
            else:
                q_pos = torch.arange(kv_len - q_len, kv_len, device=q.device).unsqueeze(1)
                k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
                mask = k_pos <= q_pos
                attn_out = F.scaled_dot_product_attention(
                    q_i, k_i, v_i, attn_mask=mask, scale=layer.scale, is_causal=False, enable_gqa=enable_gqa
                )

            out[offset : offset + q_len] = attn_out.squeeze(0).transpose(0, 1)
            offset += q_len
        return out
