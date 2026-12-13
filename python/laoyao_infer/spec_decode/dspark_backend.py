"""Draft SWA KV cache backend backed by laoyaoOps SM103 paged_kv_cache_insert and paged_gqa_fwd."""

from __future__ import annotations

from typing import Any

import torch

from laoyao_infer.attention.base import AttentionBackend, AttentionLayerBase, PagedBlockTableMixin
from laoyao_infer.ipc.wire_codec import CacheGroupKind, CacheGroupSpec, GroupSlotDelta
from laoyao_infer.kv_pool.pool_store import PhysicalKVPool
from laoyao_infer.worker.forward_context import StepBatch


class DraftSwaAttnBackend(AttentionBackend, PagedBlockTableMixin):
    """Owns the 5-layer Draft SWA KV pool (`[L, num_blocks+1, 2, page_size, H_kv, D]`) and SWA block table."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        sliding_window: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(f"DraftSwaAttnBackend requires bfloat16 or float8_e4m3fn, got {dtype}")
        if head_dim not in (64, 128):
            raise ValueError(f"DraftSwaAttnBackend requires head_dim in (64, 128), got {head_dim}")
        self._num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.sliding_window = sliding_window
        self.dtype = dtype
        self.device = device
        self.kv_cache: torch.Tensor | None = None

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.SWA, window_tokens=self.sliding_window, checkpoint_interval=0)

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def page_bytes_per_layer(self, page_size: int) -> int:
        return 2 * page_size * self.num_kv_heads * self.head_dim * self.dtype.itemsize

    def init_pool(self, hbm_pool: PhysicalKVPool, page_size: int, max_reqs: int, max_model_len: int) -> None:
        # 额外留 16 个 token 的块表列余量，确保满长序列末步 Draft scratch 查询不越界。
        self._init_block_table(max_reqs, max_model_len, page_size, self.device, max_extra_tokens=16)
        self.kv_cache = hbm_pool.view_as(self.dtype, (2, page_size, self.num_kv_heads, self.head_dim))

    def release_pool(self) -> None:
        self.kv_cache = None

    def free_slots(self, freed_slots: list[int]) -> None:
        self._free_block_table_slots(freed_slots)

    def apply_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        self._apply_swa_deltas(deltas)

    def compute_slot_mapping(
        self,
        block_table: torch.Tensor,
        row_indices: torch.Tensor,
        positions: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Map `(row, pos)` to physical KV slot index, writing `-1` (skip) where `not valid_mask`."""
        max_pos = block_table.shape[1] * self.page_size - 1
        safe_pos = positions.clamp(min=0, max=max_pos)
        logical_block = (safe_pos // self.page_size).long()
        block_offset = safe_pos % self.page_size
        phys_block = block_table[row_indices, logical_block]
        slots = (phys_block * self.page_size + block_offset).to(torch.int32)
        return torch.where(valid_mask & (phys_block > 0), slots, -1).contiguous()

    def prepare_metadata(self, batch: StepBatch) -> Any:
        raise RuntimeError("DraftSwaAttnBackend is driven directly by DSparkSpeculator")

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: AttentionLayerBase,
        meta: Any,
    ) -> torch.Tensor:
        raise RuntimeError("DraftSwaAttnBackend is driven directly by DSparkSpeculator")
