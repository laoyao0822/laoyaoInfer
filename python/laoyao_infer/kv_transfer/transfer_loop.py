"""Dedicated background thread executing C++ IpcTransportBackend transfer commands concurrently."""

from __future__ import annotations

from collections.abc import Callable
import select
import threading
from typing import Any, Optional

import torch

from laoyao_infer.ipc.wire_codec import (
    IpcSocket,
    MsgType,
    decode_load_peer_agent,
    decode_transfer_batch,
    encode_transfer_batch_ack,
)
from laoyao_infer.kv_transfer.base import WorkerTransferBackend

_POLL_WAIT_SECONDS = 0.00005


class TransferWorkerLoop:
    """Async multi-peer transfer thread decoupled from model.forward(), overlapping RDMA across all peers."""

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

    def _handle_frame(self, msg_type: MsgType, payload: bytes, in_flight: list[tuple[int, Any]]) -> bool:
        """Process one incoming IPC frame; returns False when the loop should exit."""
        if msg_type == MsgType.SHUTDOWN:
            return False
        if msg_type == MsgType.LOAD_PEER_AGENT:
            name, meta = decode_load_peer_agent(payload)
            try:
                self._backend.load_remote_agent(name, meta)
                self._agent_errors.pop(name, None)
            except Exception as exc:
                self._agent_errors[name] = str(exc)
            return True
        if msg_type == MsgType.SUBMIT_TRANSFER_BATCH:
            sub_id, is_write, remote_agent, ops = decode_transfer_batch(payload)
            if remote_agent in self._agent_errors:
                self._sock.send_frame(encode_transfer_batch_ack(sub_id, False, self._agent_errors[remote_agent]))
                return True
            try:
                if self._on_before_transfer is not None:
                    self._on_before_transfer()
                token = self._backend.submit_batch(is_write, remote_agent, ops)
            except Exception as exc:
                self._sock.send_frame(encode_transfer_batch_ack(sub_id, False, str(exc)))
                return True
            try:
                done = self._backend.poll_batch(token)
            except Exception as exc:
                self._backend.release_batch(token)
                self._sock.send_frame(encode_transfer_batch_ack(sub_id, False, str(exc)))
                return True
            if done:
                self._backend.release_batch(token)
                self._sock.send_frame(encode_transfer_batch_ack(sub_id, True, ""))
            else:
                in_flight.append((sub_id, token))
            return True
        raise RuntimeError(f"unexpected transfer IPC message type: {msg_type}")

    def _run(self) -> None:
        torch.cuda.set_device(self._device_id)
        fd = self._sock.fileno()
        in_flight: list[tuple[int, Any]] = []
        try:
            while True:
                if not in_flight:
                    frame = self._sock.recv_frame()
                    if frame is None or not self._handle_frame(frame[0], frame[1], in_flight):
                        return

                # 非阻塞排空所有已到达的对端提交帧，将 PCP 多卡 / 多对端 RDMA 批量并发压入 NIXL/UCX。
                while select.select((fd,), (), (), 0.0)[0]:
                    frame = self._sock.recv_frame()
                    if frame is None or not self._handle_frame(frame[0], frame[1], in_flight):
                        return

                if not in_flight:
                    continue

                completed_any = False
                still_in_flight: list[tuple[int, Any]] = []
                for sub_id, token in in_flight:
                    try:
                        done = self._backend.poll_batch(token)
                    except Exception as exc:
                        self._backend.release_batch(token)
                        self._sock.send_frame(encode_transfer_batch_ack(sub_id, False, str(exc)))
                        completed_any = True
                        continue
                    if done:
                        self._backend.release_batch(token)
                        self._sock.send_frame(encode_transfer_batch_ack(sub_id, True, ""))
                        completed_any = True
                    else:
                        still_in_flight.append((sub_id, token))
                in_flight = still_in_flight

                if in_flight and not completed_any:
                    # 短暂等待新提交帧到达或 50 µs 轮询间隔（释放 GIL 且零延迟唤醒新帧）。
                    select.select((fd,), (), (), _POLL_WAIT_SECONDS)
        except (OSError, EOFError):
            return
        finally:
            for _sub_id, token in in_flight:
                self._backend.release_batch(token)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._sock.shutdown()
        if self._started and self._thread.is_alive():
            self._thread.join()
        self._sock.close()
