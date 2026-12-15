"""Abstract worker-side RDMA/NIXL transfer backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
import time
from typing import Any, Sequence

from laoyao_infer.ipc.wire_codec import RegisteredPoolInfo, TransferSliceOp as TransferOp
from laoyao_infer.kv_pool.pool_store import PhysicalKVPool

_SYNC_POLL_SLEEP_SECONDS = 0.00005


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
    def submit_batch(self, is_write: bool, remote_agent: str, ops: Sequence[TransferOp]) -> Any:
        """Non-blockingly post one RDMA READ/WRITE batch against remote_agent and return a poll token."""

    @abstractmethod
    def poll_batch(self, token: Any) -> bool:
        """Check completion of an in-flight batch token; returns True when done, raises on error."""

    @abstractmethod
    def release_batch(self, token: Any) -> None:
        """Release underlying transport handles associated with a submitted batch token."""

    def execute_batch(self, is_write: bool, remote_agent: str, ops: Sequence[TransferOp]) -> None:
        """Synchronously execute one RDMA READ/WRITE batch against remote_agent, raising on error."""
        token = self.submit_batch(is_write, remote_agent, ops)
        try:
            while not self.poll_batch(token):
                time.sleep(_SYNC_POLL_SLEEP_SECONDS)
        finally:
            self.release_batch(token)

    @abstractmethod
    def close(self) -> None:
        """Deregister all pools and release transport resources before KVPoolStore teardown."""
