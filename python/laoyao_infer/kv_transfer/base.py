"""Abstract worker-side RDMA/NIXL transfer backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from laoyao_infer.ipc.wire_codec import RegisteredPoolInfo, TransferSliceOp as TransferOp
from laoyao_infer.kv_pool.pool_store import PhysicalKVPool


class WorkerTransferBackend(ABC):
    """Data-plane transport registered over one worker rank's physical HBM/DRAM KV pools."""

    @property
    @abstractmethod
    def agent_name(self) -> str:
        """Globally unique transport endpoint name reported in InitAck."""

    @abstractmethod
    def register_pool(self, pool: PhysicalKVPool) -> RegisteredPoolInfo:
        """Register one contiguous physical KV pool and return its Layer-First geometry."""

    @abstractmethod
    def get_agent_metadata(self) -> bytes:
        """Serialize opaque local endpoint + registered memory metadata for remote peers."""

    @abstractmethod
    def load_remote_agent(self, agent_name: str, metadata: bytes) -> None:
        """Idempotently register one remote peer's opaque agent metadata."""

    @abstractmethod
    def execute_batch(self, is_write: bool, remote_agent: str, ops: Sequence[TransferOp]) -> None:
        """Synchronously execute one RDMA READ/WRITE batch against remote_agent, raising on error."""

    @abstractmethod
    def close(self) -> None:
        """Deregister all pools and release transport resources before KVPoolStore teardown."""
