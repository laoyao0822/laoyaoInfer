"""Unified Layer-First physical KV/State pool store for GPU HBM and shared Host DRAM."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Optional, Sequence

import torch

from laoyao_infer.ipc.wire_codec import CacheGroupKind, CacheGroupSpec, KVInitPlan, LocalPoolSpec, PoolTier, WorkerSpec
from laoyao_infer.kv_pool.host_memory import SharedPinnedBuffer


@dataclass(frozen=True)
class GroupPoolSpec:
    """Per-cache-group geometry and sharing metadata used to size and allocate local HBM/DRAM pools."""

    cache_group: CacheGroupSpec
    num_layers: int
    page_bytes_per_layer: int
    tp_shared_dram: bool = False
    shard_size: int = 0

    @property
    def bytes_per_block(self) -> int:
        return self.num_layers * self.page_bytes_per_layer

    @property
    def layer_stride_bytes(self) -> int:
        return self.total_slots * self.page_bytes_per_layer


@dataclass(frozen=True)
class PoolLayoutSpec:
    """Layer-First byte geometry reported by one local pool on a worker."""

    local_pool_id: int
    num_layers: int
    page_bytes_per_layer: int
    tp_shared: bool = False

    @property
    def bytes_per_block(self) -> int:
        return self.num_layers * self.page_bytes_per_layer

    @property
    def layer_stride_bytes(self) -> int:
        return self.total_slots * self.page_bytes_per_layer


class PhysicalKVPool:
    """One local physical KV/State pool in Layer-First uint8 layout: [L, num_blocks + offset, page_bytes]."""

    def __init__(
        self,
        local_pool_id: int,
        tier: PoolTier,
        num_layers: int,
        num_blocks: int,
        page_bytes_per_layer: int,
        data: torch.Tensor,
        *,
        page_offset: int,
        tp_shared: bool = False,
        shared_buf: Optional[SharedPinnedBuffer] = None,
    ) -> None:
        self.local_pool_id = local_pool_id
        self.tier = tier
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.page_bytes_per_layer = page_bytes_per_layer
        self.page_offset = page_offset
        self.tp_shared = tp_shared
        self._data: Optional[torch.Tensor] = data
        self._shared_buf = shared_buf

    @property
    def data(self) -> torch.Tensor:
        if self._data is None:
            raise RuntimeError(f"PhysicalKVPool {self.local_pool_id} has been closed")
        return self._data

    @property
    def total_slots(self) -> int:
        return self.num_blocks + self.page_offset

    @property
    def bytes_per_block(self) -> int:
        return self.num_layers * self.page_bytes_per_layer

    @property
    def layer_stride_bytes(self) -> int:
        return self.total_slots * self.page_bytes_per_layer

    @property
    def is_cuda_registered(self) -> bool:
        return self._shared_buf is not None and self._shared_buf.is_cuda_registered

    def layer_tensor(self, layer_idx: int) -> torch.Tensor:
        return self.data[layer_idx]

    def view_as(self, dtype: torch.dtype, per_layer_page_shape: tuple[int, ...]) -> torch.Tensor:
        """Zero-copy typed view of shape [num_layers, num_blocks + page_offset, *per_layer_page_shape]."""
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        expected = math.prod(per_layer_page_shape) * elem_bytes
        if expected != self.page_bytes_per_layer:
            raise ValueError(
                f"pool {self.local_pool_id} view byte mismatch: {expected} != {self.page_bytes_per_layer}"
            )
        return self.data.view(dtype).view(self.num_layers, self.total_slots, *per_layer_page_shape)

    def close(self) -> None:
        self._data = None
        if self._shared_buf is not None:
            self._shared_buf.close()
            self._shared_buf = None


class KVPoolStore:
    """Owns sizing, allocation, lookup, and cleanup of all local HBM and shared DRAM pools for one worker."""

    def __init__(self, pools: dict[int, PhysicalKVPool]) -> None:
        self._pools = pools

    @staticmethod
    def _layout_specs_from_groups(group_specs: Sequence[GroupPoolSpec]) -> dict[int, PoolLayoutSpec]:
        num_groups = len(group_specs)
        specs: dict[int, PoolLayoutSpec] = {}
        for gid, g in enumerate(group_specs):
            specs[gid] = PoolLayoutSpec(gid, g.num_layers, g.page_bytes_per_layer, tp_shared=False)
            specs[num_groups + gid] = PoolLayoutSpec(
                num_groups + gid, g.num_layers, g.page_bytes_per_layer, tp_shared=g.tp_shared_dram
            )
        return specs

    @classmethod
    def build_worker_spec(
        cls,
        *,
        rank: int,
        page_size: int,
        group_specs: Sequence[GroupPoolSpec],
        device: torch.device,
        gpu_memory_utilization: float,
        activation_peak_bytes: int,
        max_reqs: int,
        max_model_len: int,
        max_blocks: Optional[int] = None,
        linear_state_slots: int = 0,
        linear_state_memory_fraction: float = 0.25,
        dram_kv_gb: float = 0.0,
        dram_kv_blocks: int = 0,
        tp_size: int = 1,
        pp_size: int = 1,
        cp_size: int = 1,
    ) -> WorkerSpec:
        """Compute available HBM and optional HostDRAM block budgets and build the handshake WorkerSpec."""
        if not group_specs:
            raise ValueError("group_specs must not be empty")
        total_bytes_per_block = sum(g.bytes_per_block for g in group_specs)
        if total_bytes_per_block <= 0:
            raise RuntimeError("total bytes_per_block must be positive")

        free_mem, total_mem = torch.cuda.mem_get_info(device)
        current_used = total_mem - free_mem
        target_used = int(total_mem * gpu_memory_utilization)
        max_blocks_per_req = max(1, math.ceil(max_model_len / page_size))
        block_table_bytes = len(group_specs) * (max_reqs + 1) * max_blocks_per_req * 4
        avail_for_kv = target_used - current_used - activation_peak_bytes - block_table_bytes

        linear_gids = [gid for gid, g in enumerate(group_specs) if g.cache_group.kind == CacheGroupKind.LINEAR_STATE]
        paged_gids = [gid for gid, g in enumerate(group_specs) if g.cache_group.kind != CacheGroupKind.LINEAR_STATE]

        def _size_paged_groups(rem_bytes: int) -> dict[int, int]:
            full_gids = [gid for gid in paged_gids if group_specs[gid].cache_group.kind == CacheGroupKind.FULL]
            swa_gids = [gid for gid in paged_gids if group_specs[gid].cache_group.kind == CacheGroupKind.SWA]
            paged_bpb = sum(group_specs[gid].bytes_per_block for gid in paged_gids)
            equal_blocks = rem_bytes // paged_bpb - 1
            if cp_size > 1 and full_gids and swa_gids:
                full_bpb = sum(group_specs[gid].bytes_per_block for gid in full_gids)
                swa_bpb = sum(group_specs[gid].bytes_per_block for gid in swa_gids)
                max_win_pages = max(
                    math.ceil((group_specs[gid].cache_group.window_tokens + 2 * page_size) / page_size)
                    for gid in swa_gids
                )
                target_swa = max(max_reqs * max_win_pages, max_blocks_per_req)
                if equal_blocks > target_swa:
                    swa_blocks = target_swa
                    full_blocks = (rem_bytes - (swa_blocks + 1) * swa_bpb) // full_bpb - 1
                else:
                    swa_blocks = equal_blocks
                    full_blocks = equal_blocks
                if max_blocks is not None:
                    swa_blocks = min(swa_blocks, max_blocks)
                    full_blocks = min(full_blocks, max_blocks)
                if swa_blocks < 1 or full_blocks < 1:
                    raise RuntimeError(
                        f"insufficient GPU memory for paged KV cache on rank {rank}: "
                        f"rem_for_paged={rem_bytes}, full_bpb={full_bpb}, swa_bpb={swa_bpb}"
                    )
                return {
                    gid: int(swa_blocks if group_specs[gid].cache_group.kind == CacheGroupKind.SWA else full_blocks)
                    for gid in paged_gids
                }

            paged_blocks = min(equal_blocks, max_blocks) if max_blocks is not None else equal_blocks
            if paged_blocks < 1:
                raise RuntimeError(
                    f"insufficient GPU memory for paged KV cache on rank {rank}: "
                    f"rem_for_paged={rem_bytes}, paged_bpb={paged_bpb}"
                )
            return {gid: int(paged_blocks) for gid in paged_gids}

        if linear_gids and paged_gids:
            # 混合模型（如 KDA + MLA）：按显式槽数或可用显存比例切分 LinearState 与页式 KV 池。
            if linear_state_slots < 0:
                raise ValueError(f"linear_state_slots must be non-negative, got {linear_state_slots}")
            if not math.isfinite(linear_state_memory_fraction) or not (0.0 <= linear_state_memory_fraction < 1.0):
                raise ValueError(
                    f"linear_state_memory_fraction must be in [0, 1), got {linear_state_memory_fraction}"
                )
            linear_bpb = sum(group_specs[gid].bytes_per_block for gid in linear_gids)
            paged_bpb = sum(group_specs[gid].bytes_per_block for gid in paged_gids)
            # 页式 KV 池至少保留 1 有效页 + 1 个 0 号 padding sink（共 2 * paged_bpb），线性池自身另占 1 个 0 号 sink。
            max_linear_by_mem = (avail_for_kv - 2 * paged_bpb) // linear_bpb - 1
            if linear_state_slots > 0:
                if linear_state_slots > max_linear_by_mem:
                    raise RuntimeError(
                        f"explicit linear_state_slots={linear_state_slots} exceeds available GPU memory on rank {rank} "
                        f"(max={max(0, max_linear_by_mem)}, avail_for_kv={avail_for_kv}, linear_bpb={linear_bpb})"
                    )
                linear_blocks = linear_state_slots
            else:
                dp_span = max(
                    (max(1, (group_specs[gid].shard_size or tp_size) // (cp_size * tp_size)) for gid in linear_gids),
                    default=1,
                )
                min_linear_reqs = max_reqs * dp_span
                if linear_state_memory_fraction == 0.0:
                    desired_linear = min_linear_reqs
                else:
                    frac_slots = int(avail_for_kv * linear_state_memory_fraction) // linear_bpb - 1
                    desired_linear = max(min_linear_reqs + 1, frac_slots)
                if max_blocks is not None:
                    desired_linear = min(desired_linear, max_blocks)
                linear_blocks = min(desired_linear, max_linear_by_mem)
            if linear_blocks < 1:
                raise RuntimeError(
                    f"insufficient GPU memory for LinearState cache on rank {rank}: "
                    f"avail_for_kv={avail_for_kv}, linear_bpb={linear_bpb}, paged_bpb={paged_bpb}"
                )
            rem_for_paged = avail_for_kv - (linear_blocks + 1) * linear_bpb
            paged_by_gid = _size_paged_groups(rem_for_paged)
            hbm_blocks_by_gid = [
                int(linear_blocks) if g.cache_group.kind == CacheGroupKind.LINEAR_STATE else paged_by_gid[gid]
                for gid, g in enumerate(group_specs)
            ]
        elif paged_gids:
            paged_by_gid = _size_paged_groups(avail_for_kv)
            hbm_blocks_by_gid = [paged_by_gid[gid] for gid in range(len(group_specs))]
        else:
            # 仅含 LinearState 组：每组预留 1 块作 0 号 padding sink，因此净可上报块数减 1。
            avail_blocks = avail_for_kv // total_bytes_per_block - 1
            if max_blocks is not None:
                avail_blocks = min(avail_blocks, max_blocks)
            if avail_blocks < 1:
                raise RuntimeError(
                    f"insufficient GPU memory for KV cache on rank {rank}: "
                    f"avail_for_kv={avail_for_kv}, bytes_per_block={total_bytes_per_block}"
                )
            hbm_blocks_by_gid = [int(avail_blocks) for _ in group_specs]

        num_groups = len(group_specs)
        groups = [g.cache_group for g in group_specs]
        pools = [
            LocalPoolSpec(
                local_pool_id=gid,
                available_blocks=hbm_blocks_by_gid[gid],
                group_indices=[gid],
                tier=PoolTier.DEVICE_HBM,
                tp_shared=False,
                bytes_per_block=g.bytes_per_block,
                shard_size=g.shard_size,
            )
            for gid, g in enumerate(group_specs)
        ]

        if dram_kv_gb > 0.0 or dram_kv_blocks > 0:
            if dram_kv_gb > 0.0:
                # dram_kv_gb 表示整机共享 DRAM 总预算：按 (tp_shared ? 1 : shard_size) * pp 折算（与 KVPoolBuilder SharedRegionKey 对齐）。
                host_bytes_per_block = sum(
                    g.bytes_per_block
                    * (1 if g.tp_shared_dram else (g.shard_size if g.shard_size > 0 else tp_size))
                    * pp_size
                    for g in group_specs
                )
                dram_blocks = int(dram_kv_gb * (1024**3)) // host_bytes_per_block
                if dram_kv_blocks > 0:
                    dram_blocks = min(dram_blocks, dram_kv_blocks)
            else:
                dram_blocks = dram_kv_blocks
            if dram_blocks < 1:
                raise RuntimeError(
                    f"insufficient HostDRAM budget for KV cache on rank {rank}: "
                    f"dram_kv_gb={dram_kv_gb}, dram_kv_blocks={dram_kv_blocks}, "
                    f"bytes_per_block={total_bytes_per_block}"
                )
            for gid, g in enumerate(group_specs):
                pools.append(
                    LocalPoolSpec(
                        local_pool_id=num_groups + gid,
                        available_blocks=int(dram_blocks),
                        group_indices=[gid],
                        tier=PoolTier.HOST_DRAM,
                        tp_shared=g.tp_shared_dram,
                        bytes_per_block=g.bytes_per_block,
                        shard_size=g.shard_size,
                    )
                )

        return WorkerSpec(rank=rank, page_size=page_size, groups=groups, pools=pools)

    @classmethod
    def allocate_for_groups(
        cls,
        init_plan: KVInitPlan,
        group_specs: Sequence[GroupPoolSpec],
        device: torch.device,
        shm_fds: Sequence[int] = (),
        *,
        register_cuda: bool = True,
    ) -> KVPoolStore:
        """Allocate all HBM/DRAM pools for group_specs and verify every group received a DeviceHBM pool."""
        store = cls.allocate(
            init_plan,
            cls._layout_specs_from_groups(group_specs),
            device,
            shm_fds,
            register_cuda=register_cuda,
        )
        try:
            hbm_pools = store.pools_by_tier(PoolTier.DEVICE_HBM)
            if len(hbm_pools) != len(group_specs) or any(gid not in hbm_pools for gid in range(len(group_specs))):
                raise ValueError(
                    f"KVInitPlan DeviceHBM pools ({sorted(hbm_pools)}) do not match {len(group_specs)} cache groups"
                )
        except Exception:
            store.close()
            raise
        return store

    @classmethod
    def allocate(
        cls,
        init_plan: KVInitPlan,
        layout_specs: dict[int, PoolLayoutSpec],
        device: torch.device,
        shm_fds: Sequence[int] = (),
        *,
        register_cuda: bool = True,
    ) -> KVPoolStore:
        """Allocate all GPU HBM pools and map/pin all shared Host DRAM pools specified in KVInitPlan."""
        fds_list = list(shm_fds)
        fd_owned = [True] * len(fds_list)
        pools: dict[int, PhysicalKVPool] = {}

        try:
            for alloc in init_plan.pools:
                pid = alloc.local_pool_id
                if pid in pools:
                    raise ValueError(f"duplicate local_pool_id in KVInitPlan: {pid}")
                spec = layout_specs.get(pid)
                if spec is None:
                    raise ValueError(f"missing PoolLayoutSpec for local_pool_id={pid}")
                if alloc.num_blocks <= 0:
                    raise ValueError(f"invalid num_blocks ({alloc.num_blocks}) for local_pool_id={pid}")
                if spec.num_layers <= 0 or spec.page_bytes_per_layer <= 0:
                    raise ValueError(f"invalid PoolLayoutSpec for local_pool_id={pid}: {spec}")
                if alloc.bytes_per_block != 0 and alloc.bytes_per_block != spec.bytes_per_block:
                    raise ValueError(
                        f"pool {pid} bytes_per_block mismatch: plan={alloc.bytes_per_block}, spec={spec.bytes_per_block}"
                    )

                if alloc.tier == PoolTier.DEVICE_HBM:
                    # 0 号物理块永久保留作 padding sink（与 C++ PageId + 1 对齐），仅清零槽 0 避免大显存初始化开销。
                    data = torch.empty(
                        (spec.num_layers, alloc.num_blocks + 1, spec.page_bytes_per_layer),
                        dtype=torch.uint8,
                        device=device,
                    )
                    data[:, 0, :].zero_()
                    pools[pid] = PhysicalKVPool(
                        local_pool_id=pid,
                        tier=PoolTier.DEVICE_HBM,
                        num_layers=spec.num_layers,
                        num_blocks=alloc.num_blocks,
                        page_bytes_per_layer=spec.page_bytes_per_layer,
                        data=data,
                        page_offset=1,
                    )
                elif alloc.tier == PoolTier.HOST_DRAM:
                    idx = alloc.shm_fd_index
                    if idx < 0 or idx >= len(fds_list):
                        raise ValueError(
                            f"HostDRAM pool {pid} requires valid shm_fd_index (got {idx}, num_fds={len(fds_list)})"
                        )
                    if not fd_owned[idx]:
                        raise ValueError(f"duplicate shm_fd_index={idx} referenced in KVInitPlan")
                    fd = fds_list[idx]
                    fd_owned[idx] = False

                    total_bytes = alloc.num_blocks * spec.bytes_per_block
                    shared_buf = SharedPinnedBuffer(
                        fd,
                        total_bytes,
                        align_granularity=spec.page_bytes_per_layer,
                        register_cuda=register_cuda,
                    )
                    data = shared_buf.tensor.view(spec.num_layers, alloc.num_blocks, spec.page_bytes_per_layer)
                    pools[pid] = PhysicalKVPool(
                        local_pool_id=pid,
                        tier=PoolTier.HOST_DRAM,
                        num_layers=spec.num_layers,
                        num_blocks=alloc.num_blocks,
                        page_bytes_per_layer=spec.page_bytes_per_layer,
                        data=data,
                        page_offset=0,
                        tp_shared=spec.tp_shared,
                        shared_buf=shared_buf,
                    )
                else:
                    raise ValueError(f"unsupported PoolTier: {alloc.tier}")

            if any(fd_owned):
                raise ValueError("unused shared memory fds received during KVPoolStore.allocate")
            return cls(pools)
        except Exception:
            for pool in pools.values():
                pool.close()
            for i, still_owned in enumerate(fd_owned):
                if still_owned and fds_list[i] >= 0:
                    try:
                        os.close(fds_list[i])
                    except OSError:
                        pass
            raise

    def get(self, local_pool_id: int) -> PhysicalKVPool:
        return self._pools[local_pool_id]

    def __contains__(self, local_pool_id: int) -> bool:
        return local_pool_id in self._pools

    def __len__(self) -> int:
        return len(self._pools)

    def pools_by_tier(self, tier: PoolTier) -> dict[int, PhysicalKVPool]:
        return {pid: p for pid, p in self._pools.items() if p.tier == tier}

    def all_pools(self) -> list[PhysicalKVPool]:
        return [self._pools[pid] for pid in sorted(self._pools)]

    def close(self) -> None:
        for pool in self._pools.values():
            pool.close()
        self._pools.clear()
