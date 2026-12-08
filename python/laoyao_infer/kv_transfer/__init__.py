"""Worker-side KV transfer backend abstraction and async IPC transfer loop."""

from __future__ import annotations

from laoyao_infer.kv_transfer.base import TransferOp, WorkerTransferBackend
from laoyao_infer.kv_transfer.transfer_loop import TransferWorkerLoop


def create_transfer_backend(backend: str, agent_name: str) -> WorkerTransferBackend:
    """Lazy-construct the configured worker transfer backend (zero third-party import when disabled)."""
    if backend == "nixl":
        from laoyao_infer.kv_transfer.nixl_backend import NixlTransferBackend

        return NixlTransferBackend(agent_name)
    raise ValueError(f"unsupported kv_transfer backend: {backend!r} (supported: 'nixl')")


__all__ = [
    "TransferOp",
    "TransferWorkerLoop",
    "WorkerTransferBackend",
    "create_transfer_backend",
]
