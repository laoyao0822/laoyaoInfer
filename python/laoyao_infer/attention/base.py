"""AttentionBackend abstraction, AttentionLayerBase, and reusable paged block-table mixin."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Optional, Sequence

import torch
import torch.nn as nn

from laoyao_infer.ipc.wire_codec import CacheGroupSpec, FullSlotDelta, GroupSlotDelta, LinearStateDelta, SwaSlotDelta
from laoyao_infer.kv_pool.pool_store import GroupPoolSpec, PhysicalKVPool

if TYPE_CHECKING:
    from laoyao_infer.worker.forward_context import StepBatch


@dataclass(frozen=True)
class CacheDtypeConfig:
    """Orthogonal target KV/state cache dtype overrides forwarded from C++ EngineArgs (`auto` keeps model defaults)."""

    kv_cache_dtype: str = "auto"      # auto | bf16 | fp8_e4m3 | fp8_ds_mla
    indexer_kv_dtype: str = "auto"    # auto | fp8_e4m3 | mxfp4
    linear_state_dtype: str = "auto"  # auto | bf16 | fp32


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

    def kv_shard_size(self) -> int:
        """Number of ranks cooperatively sharding one logical block (0 = default tp_size)."""
        return 0

    def group_pool_specs(self, page_size: int) -> list[GroupPoolSpec]:
        """Return 1 or more GroupPoolSpecs owned by this backend (override for multi-pool backends like MLA+DSA)."""
        return [
            GroupPoolSpec(
                cache_group=self.cache_group_spec(),
                num_layers=self.num_layers,
                page_bytes_per_layer=self.page_bytes_per_layer(page_size),
                tp_shared_dram=self.tp_shared_kv(),
                shard_size=self.kv_shard_size(),
            )
        ]

    @abstractmethod
    def init_pool(self, hbm_pool: PhysicalKVPool, page_size: int, max_reqs: int, max_model_len: int) -> None:
        """Bind zero-copy views onto the allocated HBM PhysicalKVPool and initialize block/state tables."""

    def init_pools(
        self, pools: Sequence[PhysicalKVPool], page_size: int, max_reqs: int, max_model_len: int
    ) -> None:
        """Bind zero-copy views onto all primary pools owned by this backend (single-pool default)."""
        if len(pools) != 1:
            raise ValueError(f"{type(self).__name__} expected 1 pool, got {len(pools)}")
        self.init_pool(pools[0], page_size, max_reqs, max_model_len)

    def release_pool(self) -> None:
        """Release all zero-copy views referencing PhysicalKVPool tensors before pool shutdown."""

    @abstractmethod
    def free_slots(self, freed_slots: list[int]) -> None:
        ...

    @abstractmethod
    def apply_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        """Apply per-step (req_slot, is_new, GroupSlotDelta) updates to this backend's GPU table."""

    def apply_deltas_for_sub_group(
        self, sub_idx: int, deltas: list[tuple[int, bool, GroupSlotDelta]]
    ) -> None:
        """Apply deltas for sub-group `sub_idx` (override for multi-pool backends)."""
        if sub_idx != 0:
            raise IndexError(f"{type(self).__name__} has only 1 cache group, got sub_idx={sub_idx}")
        self.apply_deltas(deltas)

    @abstractmethod
    def prepare_metadata(self, batch: StepBatch) -> Any:
        ...

    @abstractmethod
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer: AttentionLayerBase, meta: Any) -> torch.Tensor:
        ...

    def profile_workspace_bytes(self, max_decode_bs: int, max_model_len: int, page_size: int) -> int:
        """Extra transient workspace bytes to account for during HBM activation profiling."""
        del max_decode_bs, max_model_len, page_size
        return 0

    # CUDA Graph 钩子（启用 Full Decode Graph 时按后端覆写，Eager 模式下不调用）。
    def init_cuda_graph_state(self, max_bs: int, q_per_req: int = 1) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not implement CUDA Graph state yet")

    def prepare_metadata_for_capture(self, bs: int, static_batch: StepBatch) -> Any:
        raise NotImplementedError(f"{type(self).__name__} does not implement CUDA Graph capture yet")

    def derive_graph_metadata(self, bs: int, static_batch: StepBatch) -> None:
        """Derive per-step backend metadata purely on GPU inside CUDA Graph capture from `static_batch`."""
        del bs, static_batch

    def post_graph_target(self, static_batch: StepBatch) -> None:
        """Optional in-graph cleanup immediately after Target forward (e.g. clearing one-shot COW restore flags)."""
        del static_batch

    def prepare_replay_host_state(self, bs: int, req_slots_cpu: Sequence[int]) -> None:
        """Optional host-side pre-replay hook for rare one-shot transitions (no-op on steady-state steps)."""
        del bs, req_slots_cpu


class PagedBlockTable:
    """Reusable 2D GPU block table mapping C++ PageId `p` -> physical block `p + 1` (block 0 = padding sink)."""

    def __init__(
        self,
        max_reqs: int,
        max_model_len: int,
        page_size: int,
        device: torch.device,
        *,
        max_extra_tokens: int = 16,
        max_blocks_override: Optional[int] = None,
    ) -> None:
        self.page_size = page_size
        self.max_blocks_per_req = (
            max_blocks_override
            if max_blocks_override is not None
            else max(1, math.ceil((max_model_len + max_extra_tokens) / page_size))
        )
        self.table = torch.zeros((max_reqs + 1, self.max_blocks_per_req), dtype=torch.int32, device=device)
        self._req_base = [0] * (max_reqs + 1)
        self._req_num_blocks = [0] * (max_reqs + 1)

    def free_slots(self, freed_slots: list[int]) -> None:
        if not freed_slots:
            return
        for s in freed_slots:
            self._req_base[s] = 0
            self._req_num_blocks[s] = 0
        idx = torch.tensor(freed_slots, dtype=torch.long, device=self.table.device)
        self.table.index_fill_(0, idx, 0)

    def apply_full_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        if not deltas:
            return
        rows: list[int] = []
        cols: list[int] = []
        vals: list[int] = []
        for req_slot, is_new, delta in deltas:
            if not isinstance(delta.payload, FullSlotDelta):
                raise TypeError(f"expected FullSlotDelta, got {type(delta.payload).__name__}")
            if is_new:
                self._req_base[req_slot] = 0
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
            dev = self.table.device
            r_t = torch.tensor(rows, dtype=torch.long, device=dev)
            c_t = torch.tensor(cols, dtype=torch.long, device=dev)
            v_t = torch.tensor(vals, dtype=torch.int32, device=dev)
            self.table[r_t, c_t] = v_t

    def apply_swa_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        if not deltas:
            return
        rows: list[int] = []
        cols: list[int] = []
        vals: list[int] = []
        for req_slot, is_new, delta in deltas:
            if not isinstance(delta.payload, SwaSlotDelta):
                raise TypeError(f"expected SwaSlotDelta, got {type(delta.payload).__name__}")
            new_base = delta.payload.slot_base
            pages = delta.payload.appended_pages
            if is_new:
                start = new_base
            else:
                old_base = self._req_base[req_slot]
                if new_base > old_base:
                    for col in range(old_base, min(new_base, self.max_blocks_per_req)):
                        rows.append(req_slot)
                        cols.append(col)
                        vals.append(0)
                start = max(new_base, self._req_num_blocks[req_slot])
            if start + len(pages) > self.max_blocks_per_req:
                raise ValueError(f"request slot {req_slot} exceeded max_blocks_per_req ({self.max_blocks_per_req})")
            for offset, page_id in enumerate(pages):
                rows.append(req_slot)
                cols.append(start + offset)
                vals.append(page_id + 1)
            self._req_base[req_slot] = new_base
            self._req_num_blocks[req_slot] = start + len(pages)

        if vals:
            dev = self.table.device
            r_t = torch.tensor(rows, dtype=torch.long, device=dev)
            c_t = torch.tensor(cols, dtype=torch.long, device=dev)
            v_t = torch.tensor(vals, dtype=torch.int32, device=dev)
            self.table[r_t, c_t] = v_t

    def compute_block_offsets(self, batch: StepBatch) -> tuple[torch.Tensor, torch.Tensor]:
        q_lens = batch.cu_seqlens_q[1:] - batch.cu_seqlens_q[:-1]
        token_slots = torch.repeat_interleave(batch.req_slots.long(), q_lens.long())
        logical_block = (batch.positions // self.page_size).long()
        block_offset = (batch.positions % self.page_size).long()
        phys_block = self.table[token_slots, logical_block].long()
        return phys_block, block_offset


class PagedBlockTableMixin:
    """Mixin delegating single-table paged attention backends to a PagedBlockTable instance."""

    def _init_block_table(
        self,
        max_reqs: int,
        max_model_len: int,
        page_size: int,
        device: torch.device,
        *,
        max_extra_tokens: int = 16,
        max_blocks_override: Optional[int] = None,
    ) -> None:
        self._paged_table = PagedBlockTable(
            max_reqs,
            max_model_len,
            page_size,
            device,
            max_extra_tokens=max_extra_tokens,
            max_blocks_override=max_blocks_override,
        )
        self.page_size = self._paged_table.page_size
        self.max_blocks_per_req = self._paged_table.max_blocks_per_req
        self.block_table = self._paged_table.table

    def _free_block_table_slots(self, freed_slots: list[int]) -> None:
        self._paged_table.free_slots(freed_slots)

    def _apply_full_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        self._paged_table.apply_full_deltas(deltas)

    def _apply_swa_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        self._paged_table.apply_swa_deltas(deltas)

    def _compute_block_offsets(self, batch: StepBatch) -> tuple[torch.Tensor, torch.Tensor]:
        return self._paged_table.compute_block_offsets(batch)


class LinearStateTableMixin:
    """Reusable 1D GPU state-slot table for Linear Attention backends (KDA / GDN / Mamba).

    Maps C++ PageId `p` -> physical slot `p + 1`, keeping slot `0` permanently reserved
    as a padding sink / no-snapshot sentinel (`in_state_indices` / `out_state_indices <= 0`).
    """

    def _init_state_table(self, max_reqs: int, device: torch.device) -> None:
        self.working_slot = torch.zeros((max_reqs + 1,), dtype=torch.int32, device=device)
        self.restore_from = torch.zeros((max_reqs + 1,), dtype=torch.int32, device=device)
        self.checkpoint_pos = torch.zeros((max_reqs + 1,), dtype=torch.int32, device=device)
        self.checkpoint_slot = torch.zeros((max_reqs + 1,), dtype=torch.int32, device=device)
        self._checkpoint_pos_cpu: list[int] = [0] * (max_reqs + 1)
        self._pending_restore_slots: set[int] = set()
        self._active_ckpt_slots: set[int] = set()

    def step_checkpoint_pos(self, req_slot: int, begin: int, end: int) -> int:
        """Return this step's in-chunk KDA checkpoint position `(begin, end]`, or 0 if none."""
        pos = self._checkpoint_pos_cpu[req_slot]
        return pos if (begin < pos <= end) else 0

    def _free_state_slots(self, freed_slots: list[int]) -> None:
        if not freed_slots:
            return
        for s in freed_slots:
            self._checkpoint_pos_cpu[s] = 0
            self._pending_restore_slots.discard(s)
            self._active_ckpt_slots.discard(s)
        idx = torch.tensor(freed_slots, dtype=torch.long, device=self.working_slot.device)
        self.working_slot.index_fill_(0, idx, 0)
        self.restore_from.index_fill_(0, idx, 0)
        self.checkpoint_pos.index_fill_(0, idx, 0)
        self.checkpoint_slot.index_fill_(0, idx, 0)

    def _apply_linear_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        if not deltas:
            return
        work_rows: list[int] = []
        work_vals: list[int] = []
        rest_rows: list[int] = []
        rest_vals: list[int] = []
        ckpt_rows: list[int] = []
        ckpt_pos_vals: list[int] = []
        ckpt_slots: list[int] = []

        for req_slot, is_new, delta in deltas:
            if not isinstance(delta.payload, LinearStateDelta):
                raise TypeError(f"expected LinearStateDelta, got {type(delta.payload).__name__}")
            p = delta.payload
            has_ckpt = p.checkpoint_pos > 0 and p.checkpoint_slot is not None
            if has_ckpt:
                assert p.checkpoint_slot is not None
                ckpt_rows.append(req_slot)
                ckpt_pos_vals.append(p.checkpoint_pos)
                ckpt_slots.append(p.checkpoint_slot + 1)
                self._checkpoint_pos_cpu[req_slot] = p.checkpoint_pos
                self._active_ckpt_slots.add(req_slot)
            elif is_new:
                ckpt_rows.append(req_slot)
                ckpt_pos_vals.append(0)
                ckpt_slots.append(0)
                self._checkpoint_pos_cpu[req_slot] = 0
                self._active_ckpt_slots.discard(req_slot)

            if is_new:
                work_rows.append(req_slot)
                work_vals.append(0 if p.working_slot is None else p.working_slot + 1)
                rest_rows.append(req_slot)
                rest_vals.append(0 if p.restore_from is None else p.restore_from + 1)
                if p.restore_from is not None:
                    self._pending_restore_slots.add(req_slot)
                else:
                    self._pending_restore_slots.discard(req_slot)
                continue

            if p.working_slot is not None:
                work_rows.append(req_slot)
                work_vals.append(p.working_slot + 1)
            if p.restore_from is not None:
                rest_rows.append(req_slot)
                rest_vals.append(p.restore_from + 1)
                self._pending_restore_slots.add(req_slot)
            elif p.clear_restore_from:
                rest_rows.append(req_slot)
                rest_vals.append(0)
                self._pending_restore_slots.discard(req_slot)

        dev = self.working_slot.device
        if work_rows:
            self.working_slot[torch.tensor(work_rows, dtype=torch.long, device=dev)] = torch.tensor(
                work_vals, dtype=torch.int32, device=dev
            )
        if rest_rows:
            self.restore_from[torch.tensor(rest_rows, dtype=torch.long, device=dev)] = torch.tensor(
                rest_vals, dtype=torch.int32, device=dev
            )
        if ckpt_rows:
            r_t = torch.tensor(ckpt_rows, dtype=torch.long, device=dev)
            self.checkpoint_pos[r_t] = torch.tensor(ckpt_pos_vals, dtype=torch.int32, device=dev)
            self.checkpoint_slot[r_t] = torch.tensor(ckpt_slots, dtype=torch.int32, device=dev)

    def _prefill_step_checkpoints(
        self,
        req_slots: torch.Tensor,
        seq_start_pos: torch.Tensor,
        q_lens: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self._active_ckpt_slots:
            return None, None
        c_pos = self.checkpoint_pos.index_select(0, req_slots)
        c_slot = self.checkpoint_slot.index_select(0, req_slots)
        in_chunk = (c_pos > seq_start_pos) & (c_pos <= seq_start_pos + q_lens) & (c_slot > 0)
        offsets = torch.where(in_chunk, c_pos - seq_start_pos, 0).to(torch.int32).contiguous()
        slots = torch.where(in_chunk, c_slot, 0).to(torch.int32).contiguous()
        return offsets, slots

    def _gather_state_indices(self, batch: StepBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        req_slots = batch.req_slots.long()
        out_idx = self.working_slot.index_select(0, req_slots).contiguous()
        restore = self.restore_from.index_select(0, req_slots)
        in_idx = torch.where(restore > 0, restore, out_idx).contiguous()
        seq_start_pos = batch.positions.index_select(0, batch.cu_seqlens_q[:-1].long())
        has_init = (((restore > 0) | (seq_start_pos > 0)) & (in_idx > 0)).contiguous()
        return in_idx, out_idx, has_init
