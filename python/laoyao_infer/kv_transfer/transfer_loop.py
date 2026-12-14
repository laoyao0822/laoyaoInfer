"""Dedicated background thread executing C++ IpcTransportBackend transfer commands."""

from __future__ import annotations

from collections.abc import Callable
import threading
from typing import Optional

import torch

from laoyao_infer.ipc.wire_codec import (
    IpcSocket,
    MsgType,
    decode_load_peer_agent,
    decode_transfer_batch,
    encode_transfer_batch_ack,
)
from laoyao_infer.kv_transfer.base import WorkerTransferBackend


class TransferWorkerLoop:
    """Async transfer thread decoupled from model.forward(), reusing wire_codec framing over LAOYAO_TRANSFER_FD."""

    def __init__(
        self,
        transfer_fd: int,
        backend: WorkerTransferBackend,
        device_id: int,
        *,
        on_before_transfer: Optional[Callable[[], None]] = None,
    ) -> None:
        self._sock = IpcSocket(transfer_fd)
        self._backend = backend
        self._device_id = device_id
        self._on_before_transfer = on_before_transfer
        self._agent_errors: dict[str, str] = {}
        self._thread = threading.Thread(target=self._run, name="laoyao-kv-transfer", daemon=False)
        self._started = False
        self._closed = False

    def start(self) -> None:
        if self._started:
            raise RuntimeError("TransferWorkerLoop already started")
        self._started = True
        self._thread.start()

    def _run(self) -> None:
        torch.cuda.set_device(self._device_id)
        try:
            while True:
                frame = self._sock.recv_frame()
                if frame is None:
                    return
                msg_type, payload = frame
                if msg_type == MsgType.SHUTDOWN:
                    return
                if msg_type == MsgType.LOAD_PEER_AGENT:
                    name, meta = decode_load_peer_agent(payload)
                    try:
                        self._backend.load_remote_agent(name, meta)
                        self._agent_errors.pop(name, None)
                    except Exception as exc:
                        self._agent_errors[name] = str(exc)
                    continue
                if msg_type == MsgType.SUBMIT_TRANSFER_BATCH:
                    sub_id, is_write, remote_agent, ops = decode_transfer_batch(payload)
                    if remote_agent in self._agent_errors:
                        self._sock.send_frame(encode_transfer_batch_ack(sub_id, False, self._agent_errors[remote_agent]))
                        continue
                    try:
                        if self._on_before_transfer is not None:
                            self._on_before_transfer()
                        self._backend.execute_batch(is_write, remote_agent, ops)
                        self._sock.send_frame(encode_transfer_batch_ack(sub_id, True, ""))
                    except Exception as exc:
                        self._sock.send_frame(encode_transfer_batch_ack(sub_id, False, str(exc)))
                    continue
                raise RuntimeError(f"unexpected transfer IPC message type: {msg_type}")
        except (OSError, EOFError):
            return

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._sock.shutdown()
        if self._started and self._thread.is_alive():
            self._thread.join()
        self._sock.close()
