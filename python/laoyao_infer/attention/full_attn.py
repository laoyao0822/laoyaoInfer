"""Standard MHA / GQA Full Attention layer and GPU KV pool backend."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from laoyao_infer.attention.base import AttentionBackend, AttentionLayerBase, PagedBlockTableMixin
from laoyao_infer.ipc.wire_codec import CacheGroupKind, CacheGroupSpec, GroupSlotDelta
from laoyao_infer.kv_pool.pool_store import PhysicalKVPool
from laoyao_infer.worker.forward_context import StepBatch, get_forward_context


@dataclass
class FullAttnMetadata:
    phys_blocks: torch.Tensor    # int64 [T] physical block index into [num_blocks + 1]
    block_offsets: torch.Tensor  # int64 [T] intra-block token offset [0, page_size)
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
        ctx.wait_layer_ready(self.local_group_id, self.local_layer_idx)
        backend = ctx.attn_backends[self.local_group_id]
        meta = ctx.attn_metadata[self.local_group_id]
        return backend.forward(q, k, v, self, meta)


class FullAttnBackend(AttentionBackend, PagedBlockTableMixin):
    """Consumes Layer-First HBM PhysicalKVPool view [L, B+1, 2, P, H_kv, D] and owns 2D GPU block table."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self._num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        self.kv_cache: torch.Tensor | None = None

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.FULL)

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def page_bytes_per_layer(self, page_size: int) -> int:
        elem_bytes = torch.empty((), dtype=self.dtype).element_size()
        return 2 * page_size * self.num_kv_heads * self.head_dim * elem_bytes

    def init_pool(self, hbm_pool: PhysicalKVPool, page_size: int, max_reqs: int, max_model_len: int) -> None:
        self._init_block_table(max_reqs, max_model_len, page_size, self.device)
        # 零拷贝绑定统一 Layer-First HBM 物理池，单层形状 [num_blocks+1, 2, page_size, H_kv, D]（0 号块为 padding sink）。
        self.kv_cache = hbm_pool.view_as(self.dtype, (2, page_size, self.num_kv_heads, self.head_dim))

    def release_pool(self) -> None:
        self.kv_cache = None

    def free_slots(self, freed_slots: list[int]) -> None:
        self._free_block_table_slots(freed_slots)

    def apply_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        self._apply_full_deltas(deltas)

    def prepare_metadata(self, batch: StepBatch) -> FullAttnMetadata:
        phys_blocks, block_offsets = self._compute_block_offsets(batch)
        return FullAttnMetadata(
            phys_blocks=phys_blocks,
            block_offsets=block_offsets,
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
        assert self.kv_cache is not None

        # 1. 向量化写入本步新算的 K/V 至单层连续物理页视图 [B+1, 2, P, H_kv, D]。
        layer_kv = self.kv_cache[layer.local_layer_idx]
        layer_kv[meta.phys_blocks, 0, meta.block_offsets] = k
        layer_kv[meta.phys_blocks, 1, meta.block_offsets] = v

        # 2. 按请求从 paged KV 池聚合并执行精确因果 Attention（支持 Prefill / Chunked Prefill / 共享前缀 / Decode）。
        out = torch.empty_like(q)
        enable_gqa = layer.num_heads != layer.num_kv_heads
        offset = 0
        for req_slot, q_len, kv_len in zip(meta.req_slots_cpu, meta.q_lens_cpu, meta.seq_lens_cpu):
            num_pages = (kv_len + self.page_size - 1) // self.page_size
            page_ids = self.block_table[req_slot, :num_pages].long()
            pages = layer_kv.index_select(0, page_ids)
            k_seq = pages[:, 0].reshape(-1, self.num_kv_heads, self.head_dim)[:kv_len]
            v_seq = pages[:, 1].reshape(-1, self.num_kv_heads, self.head_dim)[:kv_len]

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
