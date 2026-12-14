"""NVIDIA NIXL (UCX) implementation of WorkerTransferBackend."""

from __future__ import annotations

import time
from typing import Any, Sequence

from nixl._api import nixl_agent, nixl_agent_config

from laoyao_infer.ipc.wire_codec import PoolTier, RegisteredPoolInfo
from laoyao_infer.kv_pool.pool_store import PhysicalKVPool
from laoyao_infer.kv_transfer.base import TransferOp, WorkerTransferBackend

_POLL_SLEEP_SECONDS = 0.00005
_MAX_DRAM_MR_CHUNK_BYTES = 64 << 30  # 64 GiB per NIXL DRAM MR chunk (matches cudaHostRegister chunking)


def _tier_to_nixl_mem(tier: PoolTier) -> str:
    if tier == PoolTier.DEVICE_HBM:
        return "VRAM"
    if tier == PoolTier.HOST_DRAM:
        return "DRAM"
    raise ValueError(f"unsupported PoolTier for NIXL: {tier}")


class NixlTransferBackend(WorkerTransferBackend):
    """Per-rank NIXL UCX transfer backend with progress thread enabled."""

    def __init__(self, agent_name: str) -> None:
        if not agent_name:
            raise ValueError("NixlTransferBackend requires non-empty agent_name")
        self._agent_name = agent_name
        cfg = nixl_agent_config(enable_prog_thread=True, backends=["UCX"])
        self._agent: Any = nixl_agent(agent_name, cfg)
        self._reg_handles: list[Any] = []
        self._loaded_peers: set[str] = set()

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

    def load_remote_agent(self, agent_name: str, metadata: bytes) -> None:
        if self._agent is None:
            raise RuntimeError("NixlTransferBackend has been closed")
        if agent_name in self._loaded_peers:
            return
        loaded = self._agent.add_remote_agent(metadata)
        loaded_name = loaded.decode("utf-8") if isinstance(loaded, bytes) else str(loaded)
        if loaded_name != agent_name:
            raise RuntimeError(
                f"NIXL add_remote_agent name mismatch: expected {agent_name!r}, got {loaded_name!r}"
            )
        self._loaded_peers.add(agent_name)

    def execute_batch(self, is_write: bool, remote_agent: str, ops: Sequence[TransferOp]) -> None:
        if self._agent is None:
            raise RuntimeError("NixlTransferBackend has been closed")
        if not ops:
            return

        # NIXL get_xfer_descs 按单个 mem_type 组织描述符，因此按 (local_tier, remote_tier) 分组并发提交。
        grouped: dict[tuple[PoolTier, PoolTier], list[TransferOp]] = {}
        for op in ops:
            grouped.setdefault((op.local_tier, op.remote_tier), []).append(op)

        op_str = "WRITE" if is_write else "READ"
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

            while pending:
                # 轮询间隙短睡释放 GIL，避免阻塞主推理线程的 forward / IPC。
                time.sleep(_POLL_SLEEP_SECONDS)
                next_pending: list[Any] = []
                for handle in pending:
                    state = self._agent.check_xfer_state(handle)
                    if state == "DONE":
                        continue
                    if state == "ERR":
                        raise RuntimeError(f"NIXL transfer failed (op={op_str}, peer={remote_agent})")
                    next_pending.append(handle)
                pending = next_pending
        finally:
            for handle in handles:
                self._agent.release_xfer_handle(handle)

    def close(self) -> None:
        if self._agent is None:
            return
        for reg_descs in reversed(self._reg_handles):
            self._agent.deregister_memory(reg_descs)
        self._reg_handles.clear()
        self._loaded_peers.clear()
        self._agent = None
