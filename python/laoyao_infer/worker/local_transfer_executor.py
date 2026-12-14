"""Dual-stream async HBM <-> Host DRAM transfer executor with per-layer H2D overlap."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from laoyao_infer.ipc.wire_codec import KVTransferOp, PoolTier, TransferResult
from laoyao_infer.kernels.kv_copy import copy_kv_pages
from laoyao_infer.kv_pool.pool_store import KVPoolStore, PhysicalKVPool


@dataclass
class StepTransferHandles:
    """Per-step GPU event handles produced by LocalTransferExecutor.start()."""

    layer_ready_events: Optional[dict[tuple[int, int], torch.cuda.Event]] = None
    h2d_done_event: Optional[torch.cuda.Event] = None


class LocalTransferExecutor:
    """Executes local HBM <-> shared Host DRAM transfers on dedicated dual CUDA streams.

    - Promote (H2D) runs on `_h2d_stream`: in eager mode, Target layers are launched in exact
      model forward order with per-layer CUDA events so compute overlaps subsequent layers,
      while Speculator groups (e.g. Draft SWA) trail behind Target layers.
    - Demote (D2H) runs concurrently on `_d2h_stream` (full-duplex PCIe) without blocking compute.
    - Completion tracking uses non-blocking FIFO `event.query()` on active steps and stream
      synchronization only during idle `Cleanup` / shutdown drain.
    """

    def __init__(
        self,
        device: torch.device,
        kv_pool_store: KVPoolStore,
        target_layer_order: Sequence[tuple[int, tuple[int, ...], int]],
        num_target_groups: int,
    ) -> None:
        self.device = device
        self.kv_pool_store = kv_pool_store
        self._target_layer_order = tuple(target_layer_order)
        self._num_target_groups = num_target_groups

        self._h2d_stream: Optional[torch.cuda.Stream] = None
        self._d2h_stream: Optional[torch.cuda.Stream] = None
        self._ev_before_xfer: Optional[torch.cuda.Event] = None
        self._layer_events: dict[tuple[int, int], torch.cuda.Event] = {}
        self._event_pool: list[torch.cuda.Event] = []
        self._pending_h2d: deque[tuple[list[int], torch.cuda.Event]] = deque()
        self._pending_d2h: deque[tuple[list[int], torch.cuda.Event]] = deque()

    def _ensure_streams(self) -> None:
        if self._h2d_stream is None:
            self._h2d_stream = torch.cuda.Stream(device=self.device)
            self._d2h_stream = torch.cuda.Stream(device=self.device)
            self._ev_before_xfer = torch.cuda.Event()

    def _acquire_event(self) -> torch.cuda.Event:
        return self._event_pool.pop() if self._event_pool else torch.cuda.Event()

    def _get_layer_event(self, group_id: int, local_layer_idx: int) -> torch.cuda.Event:
        key = (group_id, local_layer_idx)
        ev = self._layer_events.get(key)
        if ev is None:
            ev = torch.cuda.Event()
            self._layer_events[key] = ev
        return ev

    def start(
        self,
        transfers: Sequence[KVTransferOp],
        *,
        per_layer_h2d: bool,
    ) -> Optional[StepTransferHandles]:
        """Launch H2D (Promote) and D2H (Demote) asynchronously on dedicated dual streams."""
        if not transfers:
            return None
        self._ensure_streams()
        assert self._h2d_stream is not None and self._d2h_stream is not None and self._ev_before_xfer is not None

        h2d_by_group: dict[int, tuple[PhysicalKVPool, PhysicalKVPool, list[tuple[int, int]]]] = {}
        d2h_by_pair: dict[tuple[int, int], tuple[PhysicalKVPool, PhysicalKVPool, list[tuple[int, int]]]] = {}
        h2d_ids: dict[int, None] = {}
        d2h_ids: dict[int, None] = {}

        for op in transfers:
            src_pool = self.kv_pool_store.get(op.src_local_pool_id)
            dst_pool = self.kv_pool_store.get(op.dst_local_pool_id)
            if dst_pool.tier == PoolTier.HOST_DRAM:
                d2h_ids[op.transfer_id] = None
                entry = d2h_by_pair.setdefault((op.src_local_pool_id, op.dst_local_pool_id), (src_pool, dst_pool, []))
            else:
                h2d_ids[op.transfer_id] = None
                entry = h2d_by_group.setdefault(dst_pool.local_pool_id, (src_pool, dst_pool, []))
            entry[2].append((op.src_page_id, op.dst_page_id))

        compute_stream = torch.cuda.current_stream(self.device)
        # 在本步前向与任何 wait_event 之前打点：保证 H2D 不覆写前序在途读页、D2H 读到前序已写完热页。
        self._ev_before_xfer.record(compute_stream)

        layer_ready_events: Optional[dict[tuple[int, int], torch.cuda.Event]] = None
        h2d_done_event: Optional[torch.cuda.Event] = None
        if h2d_by_group:
            self._h2d_stream.wait_event(self._ev_before_xfer)
            if per_layer_h2d:
                layer_ready_events = {}
                for backend_idx, gids, l_idx in self._target_layer_order:
                    entries = [h2d_by_group[g] for g in gids if g in h2d_by_group]
                    if not entries:
                        continue
                    copy_kv_pages(entries, stream=self._h2d_stream, layer_idx=l_idx)
                    ev = self._get_layer_event(backend_idx, l_idx)
                    ev.record(self._h2d_stream)
                    layer_ready_events[(backend_idx, l_idx)] = ev
                tail_entries = [
                    entry for gid, entry in sorted(h2d_by_group.items()) if gid >= self._num_target_groups
                ]
                if tail_entries:
                    copy_kv_pages(tail_entries, stream=self._h2d_stream)
            else:
                copy_kv_pages(list(h2d_by_group.values()), stream=self._h2d_stream)

            h2d_done_event = self._acquire_event()
            h2d_done_event.record(self._h2d_stream)
            self._pending_h2d.append((list(h2d_ids), h2d_done_event))

        if d2h_by_pair:
            self._d2h_stream.wait_event(self._ev_before_xfer)
            copy_kv_pages(list(d2h_by_pair.values()), stream=self._d2h_stream)
            d2h_done_event = self._acquire_event()
            d2h_done_event.record(self._d2h_stream)
            self._pending_d2h.append((list(d2h_ids), d2h_done_event))

        if h2d_done_event is None:
            return None
        return StepTransferHandles(layer_ready_events=layer_ready_events, h2d_done_event=h2d_done_event)

    def _collect(self, *, non_blocking: bool) -> list[TransferResult]:
        done: list[TransferResult] = []
        for queue in (self._pending_h2d, self._pending_d2h):
            while queue and (not non_blocking or queue[0][1].query()):
                tids, ev = queue.popleft()
                self._event_pool.append(ev)
                done.extend(TransferResult(transfer_id=tid, success=True) for tid in tids)
        return done

    def poll_completed(self) -> list[TransferResult]:
        """Non-blocking FIFO poll of finished H2D/D2H batches via cudaEventQuery."""
        return self._collect(non_blocking=True)

    def drain_all(self) -> list[TransferResult]:
        """Synchronize pending DMA streams (used on idle Cleanup or shutdown) and flush all acks."""
        if self._pending_h2d and self._h2d_stream is not None:
            self._h2d_stream.synchronize()
        if self._pending_d2h and self._d2h_stream is not None:
            self._d2h_stream.synchronize()
        return self._collect(non_blocking=False)
