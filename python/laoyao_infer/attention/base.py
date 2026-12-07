"""AttentionBackend abstraction, AttentionLayerBase, and reusable paged block-table mixin."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Any, Sequence

import torch
import torch.nn as nn

from laoyao_infer.ipc.wire_codec import CacheGroupSpec, FullSlotDelta, GroupSlotDelta
from laoyao_infer.kv_pool.pool_store import PhysicalKVPool
from laoyao_infer.worker.forward_context import StepBatch


class AttentionLayerBase(nn.Module, ABC):
    """Base class for attention/linear-attention layers declaring their CacheGroupSpec."""

    def __init__(self, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.local_group_id: int = 0
        self.local_layer_idx: int = 0

    @abstractmethod
    def cache_group_spec(self) -> CacheGroupSpec:
        """Return the C++ CacheGroupSpec describing this layer's cache lifecycle."""

    @abstractmethod
    def create_backend(self, layers: Sequence[AttentionLayerBase], dtype: torch.dtype, device: torch.device) -> AttentionBackend:
        """Construct the architecture-specific AttentionBackend owning the shared group pool."""

    def backend_key(self) -> tuple[Any, ...]:
        """Layers with identical backend_key share one AttentionBackend and local_group_id."""
        spec = self.cache_group_spec()
        return (type(self), spec.kind, spec.window_tokens, spec.checkpoint_interval)


class AttentionBackend(ABC):
    """Architecture-specific backend consuming a Layer-First PhysicalKVPool view and owning block/state tables."""

    @abstractmethod
    def cache_group_spec(self) -> CacheGroupSpec:
        ...

    @property
    @abstractmethod
    def num_layers(self) -> int:
        ...

    @abstractmethod
    def page_bytes_per_layer(self, page_size: int) -> int:
        """Bytes consumed on this rank per logical block in one layer of this group."""

    def bytes_per_block(self, page_size: int) -> int:
        """Total bytes consumed on this rank per logical block across all layers in this group."""
        return self.num_layers * self.page_bytes_per_layer(page_size)

    def tp_shared_kv(self) -> bool:
        """True when all TP ranks hold identical KV bytes (e.g., MLA), False when KV is TP-sharded (e.g., GQA)."""
        return False

    @abstractmethod
    def init_pool(self, hbm_pool: PhysicalKVPool, page_size: int, max_reqs: int, max_model_len: int) -> None:
        """Bind zero-copy views onto the allocated HBM PhysicalKVPool and initialize block/state tables."""

    @abstractmethod
    def free_slots(self, freed_slots: list[int]) -> None:
        ...

    @abstractmethod
    def apply_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        """Apply per-step (req_slot, is_new, GroupSlotDelta) updates to this backend's GPU table."""

    @abstractmethod
    def prepare_metadata(self, batch: StepBatch) -> Any:
        ...

    @abstractmethod
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer: AttentionLayerBase, meta: Any) -> torch.Tensor:
        ...

    # CUDA Graph 3 个轻量钩子（Stage 3b 启用 Graph 时按后端覆写，Eager 模式下不调用）。
    def init_cuda_graph_state(self, max_bs: int) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not implement CUDA Graph state yet")

    def prepare_metadata_for_capture(self, bs: int, static_batch: StepBatch) -> Any:
        raise NotImplementedError(f"{type(self).__name__} does not implement CUDA Graph capture yet")

    def prepare_metadata_for_replay(self, bs: int, raw_bs: int, step_batch: StepBatch) -> Any:
        raise NotImplementedError(f"{type(self).__name__} does not implement CUDA Graph replay yet")


class PagedBlockTableMixin:
    """Reusable 2D GPU block table for paged attention backends (Full / MLA / MLA+DSA).

    Maps C++ PageId `p` -> physical GPU block `p + 1`, keeping GPU block `0` permanently
    reserved as a safe padding sink for Dummy steps and CUDA Graph padding.
    """

    def _init_block_table(self, max_reqs: int, max_model_len: int, page_size: int, device: torch.device) -> None:
        self.page_size = page_size
        self.max_blocks_per_req = max(1, math.ceil(max_model_len / page_size))
        self.block_table = torch.zeros((max_reqs + 1, self.max_blocks_per_req), dtype=torch.int32, device=device)
        self._req_num_blocks = [0] * (max_reqs + 1)

    def _free_block_table_slots(self, freed_slots: list[int]) -> None:
        if not freed_slots:
            return
        for s in freed_slots:
            self._req_num_blocks[s] = 0
        idx = torch.tensor(freed_slots, dtype=torch.long, device=self.block_table.device)
        self.block_table.index_fill_(0, idx, 0)

    def _apply_full_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        if not deltas:
            return
        rows: list[int] = []
        cols: list[int] = []
        vals: list[int] = []
        for req_slot, is_new, delta in deltas:
            if not isinstance(delta.payload, FullSlotDelta):
                raise TypeError(f"expected FullSlotDelta, got {type(delta.payload).__name__}")
            if is_new:
                self._req_num_blocks[req_slot] = 0
            start = self._req_num_blocks[req_slot]
            pages = delta.payload.appended_pages
            if start + len(pages) > self.max_blocks_per_req:
                raise ValueError(f"request slot {req_slot} exceeded max_blocks_per_req ({self.max_blocks_per_req})")
            for offset, page_id in enumerate(pages):
                rows.append(req_slot)
                cols.append(start + offset)
                vals.append(page_id + 1)  # 0 号物理块保留作 padding sink
            self._req_num_blocks[req_slot] = start + len(pages)

        if vals:
            dev = self.block_table.device
            r_t = torch.tensor(rows, dtype=torch.long, device=dev)
            c_t = torch.tensor(cols, dtype=torch.long, device=dev)
            v_t = torch.tensor(vals, dtype=torch.int32, device=dev)
            self.block_table[r_t, c_t] = v_t

    def _compute_block_offsets(self, batch: StepBatch) -> tuple[torch.Tensor, torch.Tensor]:
        q_lens = batch.cu_seqlens_q[1:] - batch.cu_seqlens_q[:-1]
        token_slots = torch.repeat_interleave(batch.req_slots.long(), q_lens.long())
        logical_block = (batch.positions // self.page_size).long()
        block_offset = (batch.positions % self.page_size).long()
        phys_block = self.block_table[token_slots, logical_block].long()
        return phys_block, block_offset
