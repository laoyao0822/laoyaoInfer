"""Asynchronous GPU-to-Host output copy and IPC frame sender for zero-sync Decode steps."""

from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
from typing import Optional, Sequence

import torch

from laoyao_infer.ipc.wire_codec import (
    IpcSocket,
    TransferResult,
    WorkerItemOutput,
    WorkerOutput,
    encode_worker_output,
)


@dataclass
class _RingSlot:
    pinned_buf: torch.Tensor
    ready_event: torch.cuda.Event
    copy_event: torch.cuda.Event


@dataclass
class _PendingMtpOutput:
    slot_idx: int
    step_id: int
    rank: int
    request_ids: list[str]
    rows: int
    cols: int
    done_xfers: list[TransferResult]
    gpu_ref: torch.Tensor


@dataclass
class _PendingRegularOutput:
    slot_idx: int
    step_id: int
    rank: int
    items_meta: list[tuple[str, int, bool]]  # (request_id, confirmed_end, sample)
    num_sampled: int
    done_xfers: list[TransferResult]
    gpu_ref: Optional[torch.Tensor]


@dataclass
class _ImmediateOutput:
    output: WorkerOutput


_QueueItem = _PendingMtpOutput | _PendingRegularOutput | _ImmediateOutput | None


class AsyncOutputSender:
    """Overlaps D2H token copy, WorkerOutput serialization, and IPC send with GPU execution.

    Owns a dedicated `output_copy_stream`, a fixed-size pinned-memory ring buffer, and one
    background thread executing all `sock.send_frame()` calls in strict FIFO order. Uses
    sleep-mode CUDA events (`blocking=True`) so the sender thread never spin-waits or contends
    for CUDA driver locks with the main launch thread.
    """

    def __init__(
        self,
        sock: IpcSocket,
        device: torch.device,
        *,
        ring_size: int = 4,
        initial_capacity: int = 4096,
    ) -> None:
        if ring_size <= 0:
            raise ValueError(f"ring_size must be positive, got {ring_size}")
        self._sock = sock
        self._device = device
        self._device_index = 0 if device.index is None else int(device.index)
        self._copy_stream = torch.cuda.Stream(device=device)
        self._slots: list[_RingSlot] = [
            _RingSlot(
                pinned_buf=torch.empty((initial_capacity,), dtype=torch.int32, pin_memory=True),
                ready_event=torch.cuda.Event(blocking=False),
                copy_event=torch.cuda.Event(blocking=True),
            )
            for _ in range(ring_size)
        ]
        self._free_slots: queue.Queue[int] = queue.Queue(maxsize=ring_size)
        for i in range(ring_size):
            self._free_slots.put(i)
        self._work: queue.Queue[_QueueItem] = queue.Queue(maxsize=ring_size * 2)
        self._error: Optional[BaseException] = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="laoyao-async-output", daemon=False)
        self._thread.start()

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError("AsyncOutputSender background thread failed") from self._error

    def _acquire_slot(self, min_numel: int) -> tuple[int, _RingSlot]:
        self._raise_if_failed()
        slot_idx = self._free_slots.get()
        self._raise_if_failed()
        slot = self._slots[slot_idx]
        if slot.pinned_buf.numel() < min_numel:
            new_cap = max(min_numel, slot.pinned_buf.numel() * 2)
            slot.pinned_buf = torch.empty((new_cap,), dtype=torch.int32, pin_memory=True)
        return slot_idx, slot

    def _copy_and_record(
        self,
        slot: _RingSlot,
        src_gpu: Optional[torch.Tensor],
        dst_view: Optional[torch.Tensor],
        compute_stream: torch.cuda.Stream,
        extra_wait_events: Sequence[torch.cuda.Event],
    ) -> None:
        if extra_wait_events:
            slot.ready_event.record(compute_stream)
            with torch.cuda.stream(self._copy_stream):
                self._copy_stream.wait_event(slot.ready_event)
                for ev in extra_wait_events:
                    self._copy_stream.wait_event(ev)
                if src_gpu is not None and dst_view is not None:
                    dst_view.copy_(src_gpu, non_blocking=True)
                slot.copy_event.record(self._copy_stream)
        else:
            # 统一单图路径下所有副流已在图内汇合：直接在 compute_stream 排入非阻塞小包 D2H，
            # 零跨流事件开销且严格保证静态输出缓冲在下步覆写前完成拷贝。
            if src_gpu is not None and dst_view is not None:
                dst_view.copy_(src_gpu, non_blocking=True)
            slot.copy_event.record(compute_stream)

    def enqueue_mtp_decode(
        self,
        step_id: int,
        rank: int,
        request_ids: list[str],
        packed_gpu: torch.Tensor,
        done_xfers: list[TransferResult],
        *,
        compute_stream: torch.cuda.Stream,
        extra_wait_events: Sequence[torch.cuda.Event] = (),
    ) -> None:
        """Queue non-blocking D2H copy of `[B, 2 + Q]` int32 MTP results and asynchronous IPC send."""
        rows, cols = int(packed_gpu.shape[0]), int(packed_gpu.shape[1])
        numel = rows * cols
        slot_idx, slot = self._acquire_slot(max(1, numel))
        dst_view = slot.pinned_buf[:numel].view(rows, cols) if numel > 0 else None
        self._copy_and_record(slot, packed_gpu if numel > 0 else None, dst_view, compute_stream, extra_wait_events)

        self._work.put(
            _PendingMtpOutput(
                slot_idx=slot_idx,
                step_id=step_id,
                rank=rank,
                request_ids=request_ids,
                rows=rows,
                cols=cols,
                done_xfers=done_xfers,
                gpu_ref=packed_gpu,
            )
        )

    def enqueue_regular_step(
        self,
        step_id: int,
        rank: int,
        items_meta: list[tuple[str, int, bool]],
        sampled_tokens_gpu: Optional[torch.Tensor],
        done_xfers: list[TransferResult],
        *,
        compute_stream: torch.cuda.Stream,
        extra_wait_events: Sequence[torch.cuda.Event] = (),
    ) -> None:
        """Queue non-blocking D2H copy of sampled 1D tokens (if any) and asynchronous IPC send."""
        num_sampled = int(sampled_tokens_gpu.numel()) if sampled_tokens_gpu is not None else 0
        slot_idx, slot = self._acquire_slot(max(1, num_sampled))
        if sampled_tokens_gpu is not None and num_sampled > 0:
            tok_i32: Optional[torch.Tensor] = (
                sampled_tokens_gpu
                if sampled_tokens_gpu.dtype == torch.int32
                else sampled_tokens_gpu.to(torch.int32)
            )
            dst_view: Optional[torch.Tensor] = slot.pinned_buf[:num_sampled]
        else:
            tok_i32 = None
            dst_view = None
        self._copy_and_record(slot, tok_i32, dst_view, compute_stream, extra_wait_events)

        self._work.put(
            _PendingRegularOutput(
                slot_idx=slot_idx,
                step_id=step_id,
                rank=rank,
                items_meta=items_meta,
                num_sampled=num_sampled,
                done_xfers=done_xfers,
                gpu_ref=tok_i32,
            )
        )

    def enqueue_immediate(self, output: WorkerOutput) -> None:
        """Send an already-materialized WorkerOutput in strict FIFO order on the sender thread."""
        self._raise_if_failed()
        self._work.put(_ImmediateOutput(output=output))

    def flush(self) -> None:
        """Block until all previously enqueued outputs have been written to the IPC socket."""
        self._work.join()
        self._raise_if_failed()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._work.put(None)
        self._thread.join()
        self._raise_if_failed()

    def _run(self) -> None:
        torch.cuda.set_device(self._device_index)
        while True:
            item = self._work.get()
            if item is None:
                self._work.task_done()
                return
            slot_to_release: Optional[int] = None
            try:
                if isinstance(item, _ImmediateOutput):
                    self._sock.send_frame(encode_worker_output(item.output))
                elif isinstance(item, _PendingMtpOutput):
                    slot_to_release = item.slot_idx
                    slot = self._slots[item.slot_idx]
                    slot.copy_event.synchronize()
                    rows_cpu = slot.pinned_buf[: item.rows * item.cols].view(item.rows, item.cols).tolist()
                    out_items = [
                        WorkerItemOutput(
                            request_id=req_id,
                            confirmed_end=int(row[0]),
                            output_tokens=[int(t) for t in row[2 : 2 + int(row[1])]],
                            failed=False,
                        )
                        for req_id, row in zip(item.request_ids, rows_cpu)
                    ]
                    out = WorkerOutput(
                        step_id=item.step_id,
                        rank=item.rank,
                        items=out_items,
                        completed_transfers=item.done_xfers,
                    )
                    self._sock.send_frame(encode_worker_output(out))
                else:
                    slot_to_release = item.slot_idx
                    slot = self._slots[item.slot_idx]
                    slot.copy_event.synchronize()
                    tokens_cpu = slot.pinned_buf[: item.num_sampled].tolist() if item.num_sampled > 0 else []
                    out_items = []
                    cursor = 0
                    for req_id, confirmed_end, sample in item.items_meta:
                        if sample:
                            out_toks = [int(tokens_cpu[cursor])]
                            cursor += 1
                        else:
                            out_toks = []
                        out_items.append(
                            WorkerItemOutput(
                                request_id=req_id,
                                confirmed_end=confirmed_end,
                                output_tokens=out_toks,
                                failed=False,
                            )
                        )
                    out = WorkerOutput(
                        step_id=item.step_id,
                        rank=item.rank,
                        items=out_items,
                        completed_transfers=item.done_xfers,
                    )
                    self._sock.send_frame(encode_worker_output(out))
            except BaseException as exc:
                self._error = exc
            finally:
                if slot_to_release is not None:
                    self._free_slots.put(slot_to_release)
                self._work.task_done()
