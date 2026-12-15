"""NVIDIA NIXL (UCX) implementation of WorkerTransferBackend."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Sequence

from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

from laoyao_infer.ipc.wire_codec import PoolTier, RegisteredPoolInfo
from laoyao_infer.kv_pool.pool_store import PhysicalKVPool
from laoyao_infer.kv_transfer.base import TransferOp, WorkerTransferBackend

_DEFAULT_NIXL_NUM_THREADS = 4
_MAX_DRAM_MR_CHUNK_BYTES = 64 << 30  # 64 GiB per NIXL DRAM MR chunk (matches cudaHostRegister chunking)


def _tier_to_nixl_mem(tier: PoolTier) -> str:
    if tier == PoolTier.DEVICE_HBM:
        return "VRAM"
    if tier == PoolTier.HOST_DRAM:
        return "DRAM"
    raise ValueError(f"unsupported PoolTier for NIXL: {tier}")


def _resolve_num_threads() -> int:
    raw = os.environ.get("LAOYAO_NIXL_NUM_THREADS")
    if raw is None:
        return _DEFAULT_NIXL_NUM_THREADS
    num_threads = int(raw)
    if num_threads < 0:
        raise ValueError(f"LAOYAO_NIXL_NUM_THREADS must be >= 0, got {num_threads}")
    return num_threads


@dataclass
class _NixlBatchToken:
    op_str: str
    remote_agent: str
    all_handles: list[Any]
    pending: list[Any]


class NixlTransferBackend(WorkerTransferBackend):
    """Per-rank NIXL UCX transfer backend with concurrent multi-peer posting and RW thread sync."""

    def __init__(self, agent_name: str) -> None:
        if not agent_name:
            raise ValueError("NixlTransferBackend requires non-empty agent_name")
        self._agent_name = agent_name
        # 默认限制 UCX num_threads=4 避免与 NVSHMEM/DeepEP 争抢 mlx5 NIC UAR 门铃页，并启用 RW 并发锁。
        cfg = nixl_agent_config(
            enable_prog_thread=True,
            num_threads=_resolve_num_threads(),
            backends=["UCX"],
            sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_RW,
        )
        self._agent: Any = nixl_agent(agent_name, cfg)
        self._reg_handles: list[Any] = []
        self._loaded_peers: dict[str, bytes] = {}

    @property
    def agent_name(self) -> str:
        return self._agent_name

    def register_pool(self, pool: PhysicalKVPool) -> RegisteredPoolInfo:
        if self._agent is None:
            raise RuntimeError("NixlTransferBackend has been closed")
        data = pool.data
        if not data.is_contiguous():
            raise ValueError(f"PhysicalKVPool {pool.local_pool_id} backing tensor must be contiguous")

        base_addr = int(data.data_ptr())
        total_bytes = int(data.numel())
        mem_type = _tier_to_nixl_mem(pool.tier)
        dev_id = int(data.device.index) if pool.tier == PoolTier.DEVICE_HBM else 0

        if pool.tier == PoolTier.HOST_DRAM and total_bytes > _MAX_DRAM_MR_CHUNK_BYTES:
            p_bytes = pool.page_bytes_per_layer
            chunk_bytes = max(p_bytes, (_MAX_DRAM_MR_CHUNK_BYTES // p_bytes) * p_bytes)
            offset = 0
            while offset < total_bytes:
                size = min(chunk_bytes, total_bytes - offset)
                reg_descs = self._agent.register_memory([(base_addr + offset, size, dev_id, "")], mem_type=mem_type)
                if not reg_descs:
                    raise RuntimeError(
                        f"NIXL register_memory chunk failed for pool {pool.local_pool_id} "
                        f"(offset={offset}, size={size}, mem_type={mem_type})"
                    )
                self._reg_handles.append(reg_descs)
                offset += size
        else:
            reg_descs = self._agent.register_memory([(base_addr, total_bytes, dev_id, "")], mem_type=mem_type)
            if not reg_descs:
                raise RuntimeError(
                    f"NIXL register_memory failed for pool {pool.local_pool_id} "
                    f"(mem_type={mem_type}, dev_id={dev_id}, bytes={total_bytes})"
                )
            self._reg_handles.append(reg_descs)

        return RegisteredPoolInfo(
            local_pool_id=pool.local_pool_id,
            tier=pool.tier,
            base_addr=base_addr,
            num_layers=pool.num_layers,
            page_bytes_per_layer=pool.page_bytes_per_layer,
            page_offset=pool.page_offset,
            layer_stride_bytes=pool.layer_stride_bytes,
            device_id=dev_id,
            rkey=0,
        )

    def get_agent_metadata(self) -> bytes:
        if self._agent is None:
            raise RuntimeError("NixlTransferBackend has been closed")
        return bytes(self._agent.get_agent_metadata())

    def _invalidate_peer(self, agent_name: str) -> None:
        if self._agent is None or agent_name not in self._loaded_peers:
            return
        self._loaded_peers.pop(agent_name, None)
        self._agent.remove_remote_agent(agent_name)

    def load_remote_agent(self, agent_name: str, metadata: bytes) -> None:
        if self._agent is None:
            raise RuntimeError("NixlTransferBackend has been closed")
        prev = self._loaded_peers.get(agent_name)
        if prev == metadata:
            return
        if prev is not None:
            self._invalidate_peer(agent_name)
        loaded = self._agent.add_remote_agent(metadata)
        loaded_name = loaded.decode("utf-8") if isinstance(loaded, bytes) else str(loaded)
        if loaded_name != agent_name:
            raise RuntimeError(
                f"NIXL add_remote_agent name mismatch: expected {agent_name!r}, got {loaded_name!r}"
            )
        self._loaded_peers[agent_name] = metadata

    def submit_batch(self, is_write: bool, remote_agent: str, ops: Sequence[TransferOp]) -> _NixlBatchToken:
        if self._agent is None:
            raise RuntimeError("NixlTransferBackend has been closed")
        op_str = "WRITE" if is_write else "READ"
        if not ops:
            return _NixlBatchToken(op_str=op_str, remote_agent=remote_agent, all_handles=[], pending=[])

        # NIXL get_xfer_descs 按单个 mem_type 组织描述符，因此按 (local_tier, remote_tier) 分组并发提交。
        grouped: dict[tuple[PoolTier, PoolTier], list[TransferOp]] = {}
        for op in ops:
            grouped.setdefault((op.local_tier, op.remote_tier), []).append(op)

        handles: list[Any] = []
        pending: list[Any] = []
        try:
            for (local_tier, remote_tier), group_ops in grouped.items():
                local_descs = self._agent.get_xfer_descs(
                    [(op.local_addr, op.num_bytes, op.local_dev) for op in group_ops],
                    mem_type=_tier_to_nixl_mem(local_tier),
                )
                remote_descs = self._agent.get_xfer_descs(
                    [(op.remote_addr, op.num_bytes, op.remote_dev) for op in group_ops],
                    mem_type=_tier_to_nixl_mem(remote_tier),
                )
                handle = self._agent.initialize_xfer(op_str, local_descs, remote_descs, remote_agent)
                if not handle:
                    raise RuntimeError(f"NIXL initialize_xfer failed (op={op_str}, peer={remote_agent})")
                handles.append(handle)
                state = self._agent.transfer(handle)
                if state == "ERR":
                    raise RuntimeError(f"NIXL transfer returned ERR immediately (op={op_str}, peer={remote_agent})")
                if state != "DONE":
                    pending.append(handle)
        except Exception:
            for handle in handles:
                self._agent.release_xfer_handle(handle)
            self._invalidate_peer(remote_agent)
            raise
        return _NixlBatchToken(op_str=op_str, remote_agent=remote_agent, all_handles=handles, pending=pending)

    def poll_batch(self, token: _NixlBatchToken) -> bool:
        if not token.pending:
            return True
        if self._agent is None:
            raise RuntimeError("NixlTransferBackend has been closed")
        next_pending: list[Any] = []
        for handle in token.pending:
            try:
                state = self._agent.check_xfer_state(handle)
            except Exception:
                self._invalidate_peer(token.remote_agent)
                raise
            if state == "DONE":
                continue
            if state == "ERR":
                self._invalidate_peer(token.remote_agent)
                raise RuntimeError(f"NIXL transfer failed (op={token.op_str}, peer={token.remote_agent})")
            next_pending.append(handle)
        token.pending = next_pending
        return not next_pending

    def release_batch(self, token: _NixlBatchToken) -> None:
        if self._agent is None or not token.all_handles:
            return
        for handle in token.all_handles:
            self._agent.release_xfer_handle(handle)
        token.all_handles.clear()
        token.pending.clear()

    def close(self) -> None:
        if self._agent is None:
            return
        for reg_descs in reversed(self._reg_handles):
            self._agent.deregister_memory(reg_descs)
        self._reg_handles.clear()
        self._loaded_peers.clear()
        self._agent = None
