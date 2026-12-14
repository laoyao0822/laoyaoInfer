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
    primary_tier: PoolTier = PoolTier.DEVICE_HBM

    @property
    def bytes_per_block(self) -> int:
        return self.num_layers * self.page_bytes_per_layer


@dataclass(frozen=True)
class PoolLayoutSpec:
    """Layer-First byte geometry reported by one local pool on a worker."""

    local_pool_id: int
    num_layers: int
    page_bytes_per_layer: int
    tp_shared: bool = False
    page_offset: int = 0
    mapped: bool = False

    @property
    def bytes_per_block(self) -> int:
        return self.num_layers * self.page_bytes_per_layer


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

    @property
    def is_mapped(self) -> bool:
        return self._shared_buf is not None and self._shared_buf.is_mapped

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
            if g.primary_tier == PoolTier.HOST_DRAM:
                specs[gid] = PoolLayoutSpec(
                    gid,
                    g.num_layers,
                    g.page_bytes_per_layer,
                    tp_shared=g.tp_shared_dram,
                    page_offset=1,
                    mapped=True,
                )
            else:
                specs[gid] = PoolLayoutSpec(
                    gid, g.num_layers, g.page_bytes_per_layer, tp_shared=g.tp_shared_dram, page_offset=1
                )
                specs[num_groups + gid] = PoolLayoutSpec(
                    num_groups + gid, g.num_layers, g.page_bytes_per_layer, tp_shared=g.tp_shared_dram, page_offset=0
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
        hisparse_host_pool_gb: float = 0.0,
        numa_node: int = -1,
        tp_size: int = 1,
        pp_size: int = 1,
        cp_size: int = 1,
    ) -> WorkerSpec:
        """Compute available HBM and optional HostDRAM block budgets and build the handshake WorkerSpec."""
        if not group_specs:
            raise ValueError("group_specs must not be empty")
        if any(g.bytes_per_block <= 0 for g in group_specs):
            raise RuntimeError("all group bytes_per_block must be positive")

        host_primary_gids = [gid for gid, g in enumerate(group_specs) if g.primary_tier == PoolTier.HOST_DRAM]
        hbm_gids = [gid for gid, g in enumerate(group_specs) if g.primary_tier == PoolTier.DEVICE_HBM]

        host_primary_blocks = 0
        if host_primary_gids:
            if not math.isfinite(hisparse_host_pool_gb) or hisparse_host_pool_gb <= 0.0:
                raise ValueError(
                    f"hisparse_host_pool_gb must be positive when HOST_DRAM-primary groups exist, got {hisparse_host_pool_gb}"
                )
            host_primary_bpb = sum(
                group_specs[gid].bytes_per_block * (1 if group_specs[gid].tp_shared_dram else tp_size)
                for gid in host_primary_gids
            )
            # 预留 1 个 0 号 padding sink 页（page_offset = 1），使 HostDRAM 主池与 HBM 页表编址完全一致。
            host_primary_blocks = int(hisparse_host_pool_gb * (1024**3)) // host_primary_bpb - 1
            if max_blocks is not None:
                host_primary_blocks = min(host_primary_blocks, max_blocks)
            if host_primary_blocks < 1:
                raise RuntimeError(
                    f"insufficient hisparse_host_pool_gb={hisparse_host_pool_gb} on rank {rank}: "
                    f"host_primary_bpb={host_primary_bpb}"
                )

        free_mem, total_mem = torch.cuda.mem_get_info(device)
        current_used = total_mem - free_mem
        target_used = int(total_mem * gpu_memory_utilization)
        max_blocks_per_req = max(1, math.ceil(max_model_len / page_size))
        block_table_bytes = len(group_specs) * (max_reqs + 1) * max_blocks_per_req * 4
        avail_for_kv = target_used - current_used - activation_peak_bytes - block_table_bytes

        linear_gids = [gid for gid in hbm_gids if group_specs[gid].cache_group.kind == CacheGroupKind.LINEAR_STATE]
        paged_gids = [gid for gid in hbm_gids if group_specs[gid].cache_group.kind != CacheGroupKind.LINEAR_STATE]

        def _validate_linear_args() -> None:
            if linear_state_slots < 0:
                raise ValueError(f"linear_state_slots must be non-negative, got {linear_state_slots}")
            if not math.isfinite(linear_state_memory_fraction) or not (0.0 <= linear_state_memory_fraction < 1.0):
                raise ValueError(
                    f"linear_state_memory_fraction must be in [0, 1), got {linear_state_memory_fraction}"
                )

        def _clamp(v: int) -> int:
            return min(v, max_blocks) if max_blocks is not None else v

        def _host_bpb(gid: int) -> int:
            g = group_specs[gid]
            return g.bytes_per_block * (1 if g.tp_shared_dram else (g.shard_size or tp_size)) * pp_size

        def _size_hisparse_hbm() -> dict[int, int]:
            # HiSparse 下 MLA_KV 驻留 HostDRAM：先满足 Indexer K（上限对齐 host_primary_blocks），再把全部剩余 HBM 回流给 KDA + SWA。
            full_gids = [gid for gid in paged_gids if group_specs[gid].cache_group.kind == CacheGroupKind.FULL]
            swa_gids = [gid for gid in paged_gids if group_specs[gid].cache_group.kind == CacheGroupKind.SWA]
            if linear_gids:
                _validate_linear_args()
            full_bpb = sum(group_specs[gid].bytes_per_block for gid in full_gids)
            linear_bpb = sum(group_specs[gid].bytes_per_block for gid in linear_gids)
            swa_bpb = sum(group_specs[gid].bytes_per_block for gid in swa_gids)
            if avail_for_kv < 2 * (full_bpb + linear_bpb + swa_bpb):
                raise RuntimeError(
                    f"insufficient GPU memory for HiSparse HBM pools on rank {rank}: "
                    f"avail_for_kv={avail_for_kv}, full_bpb={full_bpb}, linear_bpb={linear_bpb}, swa_bpb={swa_bpb}"
                )

            dp_span = max(
                (max(1, (group_specs[gid].shard_size or tp_size) // (cp_size * tp_size)) for gid in linear_gids),
                default=1,
            )
            if linear_gids:
                max_linear_abs = (avail_for_kv - 2 * (full_bpb + swa_bpb)) // linear_bpb - 1
                if linear_state_slots > max_linear_abs:
                    raise RuntimeError(
                        f"explicit linear_state_slots={linear_state_slots} exceeds available GPU memory on rank {rank} "
                        f"(max={max(0, max_linear_abs)}, avail_for_kv={avail_for_kv}, linear_bpb={linear_bpb})"
                    )
                min_linear = linear_state_slots if linear_state_slots > 0 else _clamp(max(1, max_reqs * dp_span))
                min_linear = min(min_linear, max_linear_abs)
            else:
                min_linear = 0

            if swa_gids:
                max_win_pages = max(
                    math.ceil((group_specs[gid].cache_group.window_tokens + 2 * page_size) / page_size)
                    for gid in swa_gids
                )
                swa_win_pages = max(
                    1,
                    max(math.ceil(group_specs[gid].cache_group.window_tokens / page_size) for gid in swa_gids),
                )
                max_swa_after_lin = (
                    avail_for_kv - 2 * full_bpb - ((min_linear + 1) * linear_bpb if linear_gids else 0)
                ) // swa_bpb - 1
                min_swa = max(1, min(_clamp(max(max_reqs * max_win_pages, max_blocks_per_req)), max_swa_after_lin))
            else:
                swa_win_pages = 0
                min_swa = 0

            if full_gids:
                rem_for_full = (
                    avail_for_kv
                    - ((min_linear + 1) * linear_bpb if linear_gids else 0)
                    - ((min_swa + 1) * swa_bpb if swa_gids else 0)
                )
                full_blocks = _clamp(min(rem_for_full // full_bpb - 1, host_primary_blocks))
                full_used = (full_blocks + 1) * full_bpb
            else:
                full_blocks = 0
                full_used = 0

            rem_hbm = avail_for_kv - full_used
            linear_blocks = 0
            swa_blocks = 0
            if linear_gids and swa_gids:
                if linear_state_slots > 0:
                    linear_blocks = linear_state_slots
                elif linear_state_memory_fraction == 0.0:
                    linear_blocks = min_linear
                else:
                    # 按单卡每全局会话配比切分剩余 HBM（KDA 跨 dp_span 共享 1 槽；SWA 按 2× 多 DP 不均衡冗余预留窗口页）。
                    usable = rem_hbm - linear_bpb - swa_bpb
                    per_session_bytes = linear_bpb + (2.0 * swa_win_pages / dp_span) * swa_bpb
                    max_linear = (rem_hbm - (min_swa + 1) * swa_bpb) // linear_bpb - 1
                    linear_blocks = _clamp(min(max(min_linear, int(usable // per_session_bytes)), max_linear))
                swa_blocks = _clamp(min((rem_hbm - (linear_blocks + 1) * linear_bpb) // swa_bpb - 1, host_primary_blocks))
                # SWA 触及 MLA 主池上限后的多余 HBM 继续回流给 KDA（自动模式）。
                if linear_state_slots == 0 and linear_state_memory_fraction > 0.0:
                    linear_blocks = _clamp((rem_hbm - (swa_blocks + 1) * swa_bpb) // linear_bpb - 1)
            elif linear_gids:
                linear_blocks = linear_state_slots if linear_state_slots > 0 else _clamp(rem_hbm // linear_bpb - 1)
            elif swa_gids:
                swa_blocks = _clamp(min(rem_hbm // swa_bpb - 1, host_primary_blocks))

            return {
                **{gid: int(full_blocks) for gid in full_gids},
                **{gid: int(linear_blocks) for gid in linear_gids},
                **{gid: int(swa_blocks) for gid in swa_gids},
            }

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

        hbm_blocks_by_gid: dict[int, int] = {}
        if host_primary_gids and hbm_gids:
            hbm_blocks_by_gid.update(_size_hisparse_hbm())
        elif linear_gids and paged_gids:
            # 混合模型（如 KDA + MLA）：按显式槽数或可用显存比例切分 LinearState 与页式 KV 池。
            _validate_linear_args()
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
            for gid in linear_gids:
                hbm_blocks_by_gid[gid] = int(linear_blocks)
            hbm_blocks_by_gid.update(paged_by_gid)
        elif paged_gids:
            hbm_blocks_by_gid.update(_size_paged_groups(avail_for_kv))
        elif linear_gids:
            linear_bpb = sum(group_specs[gid].bytes_per_block for gid in linear_gids)
            avail_blocks = avail_for_kv // linear_bpb - 1
            if max_blocks is not None:
                avail_blocks = min(avail_blocks, max_blocks)
            if avail_blocks < 1:
                raise RuntimeError(
                    f"insufficient GPU memory for KV cache on rank {rank}: "
                    f"avail_for_kv={avail_for_kv}, bytes_per_block={linear_bpb}"
                )
            for gid in linear_gids:
                hbm_blocks_by_gid[gid] = int(avail_blocks)

        num_groups = len(group_specs)
        groups = [g.cache_group for g in group_specs]
        pools: list[LocalPoolSpec] = []
        for gid, g in enumerate(group_specs):
            if g.primary_tier == PoolTier.HOST_DRAM:
                pools.append(
                    LocalPoolSpec(
                        local_pool_id=gid,
                        available_blocks=int(host_primary_blocks),
                        group_indices=[gid],
                        tier=PoolTier.HOST_DRAM,
                        tp_shared=g.tp_shared_dram,
                        bytes_per_block=g.bytes_per_block,
                        shard_size=g.shard_size,
                    )
                )
            else:
                pools.append(
                    LocalPoolSpec(
                        local_pool_id=gid,
                        available_blocks=hbm_blocks_by_gid[gid],
                        group_indices=[gid],
                        tier=PoolTier.DEVICE_HBM,
                        tp_shared=g.tp_shared_dram,
                        bytes_per_block=g.bytes_per_block,
                        shard_size=g.shard_size,
                    )
                )

        if (dram_kv_gb > 0.0 or dram_kv_blocks > 0) and hbm_gids:
            # HiSparse 下 Full 组（Indexer K）须常驻 HBM 供 TopK 直读，绝不建 L2 降级池，dram_kv_gb 专供 KDA/SWA 降级。
            l2_gids = [
                gid
                for gid in hbm_gids
                if not (host_primary_gids and group_specs[gid].cache_group.kind == CacheGroupKind.FULL)
            ]
            if l2_gids:
                has_l2_full = any(group_specs[gid].cache_group.kind == CacheGroupKind.FULL for gid in l2_gids)
                if dram_kv_gb > 0.0 and not has_l2_full:
                    # 仅含 KDA / SWA 时按每冷会话权重（KDA=1 槽，SWA=window_pages 页）切分整机共享 DRAM。
                    weights = {
                        gid: (
                            max(1, math.ceil(group_specs[gid].cache_group.window_tokens / page_size))
                            if group_specs[gid].cache_group.kind == CacheGroupKind.SWA
                            else 1
                        )
                        for gid in l2_gids
                    }
                    session_host_bytes = sum(weights[gid] * _host_bpb(gid) for gid in l2_gids)
                    l2_sessions = int(dram_kv_gb * (1024**3)) // session_host_bytes
                    if l2_sessions < 1:
                        raise RuntimeError(
                            f"insufficient HostDRAM budget for KDA/SWA L2 cache on rank {rank}: "
                            f"dram_kv_gb={dram_kv_gb}, session_host_bytes={session_host_bytes}"
                        )
                    l2_blocks_by_gid = {
                        gid: (
                            min(l2_sessions * weights[gid], dram_kv_blocks)
                            if dram_kv_blocks > 0
                            else l2_sessions * weights[gid]
                        )
                        for gid in l2_gids
                    }
                else:
                    if dram_kv_gb > 0.0:
                        host_bytes_per_block = sum(_host_bpb(gid) for gid in l2_gids)
                        dram_blocks = int(dram_kv_gb * (1024**3)) // host_bytes_per_block
                        if dram_kv_blocks > 0:
                            dram_blocks = min(dram_blocks, dram_kv_blocks)
                    else:
                        dram_blocks = dram_kv_blocks
                    if dram_blocks < 1:
                        raise RuntimeError(
                            f"insufficient HostDRAM budget for KV cache on rank {rank}: "
                            f"dram_kv_gb={dram_kv_gb}, dram_kv_blocks={dram_kv_blocks}"
                        )
                    l2_blocks_by_gid = {gid: int(dram_blocks) for gid in l2_gids}

                for gid in l2_gids:
                    g = group_specs[gid]
                    pools.append(
                        LocalPoolSpec(
                            local_pool_id=num_groups + gid,
                            available_blocks=int(l2_blocks_by_gid[gid]),
                            group_indices=[gid],
                            tier=PoolTier.HOST_DRAM,
                            tp_shared=g.tp_shared_dram,
                            bytes_per_block=g.bytes_per_block,
                            shard_size=g.shard_size,
                        )
                    )

        return WorkerSpec(rank=rank, page_size=page_size, groups=groups, pools=pools, numa_node=numa_node)

    @classmethod
    def allocate_for_groups(
        cls,
        init_plan: KVInitPlan,
        group_specs: Sequence[GroupPoolSpec],
        device: torch.device,
        shm_fds: Sequence[int] = (),
        *,
        register_cuda: bool = True,
        zero_init_hbm: bool = False,
    ) -> KVPoolStore:
        """Allocate all HBM/DRAM pools for group_specs and verify every group received its primary-tier pool."""
        store = cls.allocate(
            init_plan,
            cls._layout_specs_from_groups(group_specs),
            device,
            shm_fds,
            register_cuda=register_cuda,
            zero_init_hbm=zero_init_hbm,
        )
        try:
            for gid, g in enumerate(group_specs):
                if gid not in store or store.get(gid).tier != g.primary_tier:
                    raise ValueError(
                        f"KVInitPlan missing primary pool for group {gid} (expected tier={g.primary_tier.name})"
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
        zero_init_hbm: bool = False,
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
                    # 0 号物理块永久保留作 padding sink（与 C++ PageId + 1 对齐）；常规模式仅清零槽 0，
                    # Fake Prefill 压测模式（zero_init_hbm=True）一次性清零全池防未初始化 NaN。
                    data = torch.empty(
                        (spec.num_layers, alloc.num_blocks + 1, spec.page_bytes_per_layer),
                        dtype=torch.uint8,
                        device=device,
                    )
                    if zero_init_hbm:
                        data.zero_()
                    else:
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

                    page_offset = spec.page_offset
                    total_slots = alloc.num_blocks + page_offset
                    total_bytes = total_slots * spec.bytes_per_block
                    shared_buf = SharedPinnedBuffer(
                        fd,
                        total_bytes,
                        align_granularity=spec.page_bytes_per_layer,
                        register_cuda=register_cuda,
                        mapped=spec.mapped,
                    )
                    data = shared_buf.tensor.view(spec.num_layers, total_slots, spec.page_bytes_per_layer)
                    if page_offset > 0:
                        data[:, :page_offset, :].zero_()
                    pools[pid] = PhysicalKVPool(
                        local_pool_id=pid,
                        tier=PoolTier.HOST_DRAM,
                        num_layers=spec.num_layers,
                        num_blocks=alloc.num_blocks,
                        page_bytes_per_layer=spec.page_bytes_per_layer,
                        data=data,
                        page_offset=page_offset,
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
