"""StepBatch tensor container and ForwardContext keeping model signatures clean."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, Sequence, TypeVar

import torch

from laoyao_infer.ipc.wire_codec import EpStepMeta

_TMain = TypeVar("_TMain")
_TAux = TypeVar("_TAux")
_TAux2 = TypeVar("_TAux2")


@dataclass
class StepBatch:
    """Pure tensor + lightweight CPU geometry container produced from ExecutionPlan."""

    input_ids: torch.Tensor       # int32/int64 [T]
    positions: torch.Tensor       # int32 [T]
    req_slots: torch.Tensor       # int32 [B]
    cu_seqlens_q: torch.Tensor    # int32 [B + 1]
    seq_lens: torch.Tensor        # int32 [B]
    logits_indices: torch.Tensor  # int64 [B_s]
    q_lens_cpu: list[int]
    seq_lens_cpu: list[int]
    req_slots_cpu: list[int]
    is_decode: bool = False
    q_per_req: int = 1
    slot_valid_mask: Optional[torch.Tensor] = None  # bool [T], False skips KV cache write for tail pad slots


@dataclass
class ForwardContext:
    """Per-step context exposed to attention/layer modules without polluting model.forward()."""

    attn_backends: Sequence[Any]
    attn_metadata: Sequence[Any]
    is_profile: bool = False
    is_dummy: bool = False
    is_padding: Optional[torch.Tensor] = None
    ep_meta: Optional[EpStepMeta] = None
    cp_meta: Any = None
    pp_meta: Any = None
    aux_hidden_out: Optional[torch.Tensor] = None  # bf16 [T, num_aux * H], preallocated for MTP/DSpark tapping
    output_row_indices: Optional[torch.Tensor] = None  # int64 [K] optional local row subset for final norm/AttnRes
    layer_ready_events: Optional[dict[tuple[int, int], torch.cuda.Event]] = None
    aux_stream: Optional[torch.cuda.Stream] = None
    aux_events: Optional[tuple[torch.cuda.Event, torch.cuda.Event]] = None
    down_proj_stream: Optional[torch.cuda.Stream] = None
    down_proj_event: Optional[torch.cuda.Event] = None
    _prefetch_fn: Optional[Callable[[], Any]] = None
    _prefetch_result: Any = None
    _prefetch_started: bool = False
    _prefetch_waited: bool = False

    def wait_layer_ready(self, local_group_id: int, local_layer_idx: int) -> None:
        """GPU-side wait for per-layer H2D Promote completion before accessing this layer's KV/State."""
        if self.layer_ready_events is not None:
            ev = self.layer_ready_events.get((local_group_id, local_layer_idx))
            if ev is not None:
                torch.cuda.current_stream().wait_event(ev)

    def arm_aux_prefetch(self, fn: Callable[[], Any]) -> None:
        """Arm a layer-scoped side-stream prefetch reusing aux_stream and aux_events."""
        if self.aux_stream is None or self.aux_events is None:
            return
        self._prefetch_fn = fn
        self._prefetch_result = None
        self._prefetch_started = False
        self._prefetch_waited = False

    def start_aux_prefetch(self) -> None:
        """Launch the armed prefetch on aux_stream upon entering a collective-free compute window."""
        if self._prefetch_fn is None or self._prefetch_started:
            return
        assert self.aux_stream is not None and self.aux_events is not None
        main_stream = torch.cuda.current_stream(self.aux_stream.device)
        ev_fork, ev_join = self.aux_events
        ev_fork.record(main_stream)
        self.aux_stream.wait_event(ev_fork)
        with torch.cuda.stream(self.aux_stream):
            self._prefetch_result = self._prefetch_fn()
        ev_join.record(self.aux_stream)
        self._prefetch_started = True

    def wait_aux_prefetch(self) -> None:
        """Join aux_stream before main_stream starts a collective sharing the same comm buffer."""
        if not self._prefetch_started or self._prefetch_waited:
            return
        assert self.aux_events is not None and self.aux_stream is not None
        torch.cuda.current_stream(self.aux_stream.device).wait_event(self.aux_events[1])
        self._prefetch_waited = True

    def has_aux_prefetch(self) -> bool:
        return self._prefetch_started

    def take_aux_prefetch(self) -> Any:
        """Consume the prefetched result (joining aux_stream if needed) and clear prefetch state."""
        if not self._prefetch_started:
            raise RuntimeError("take_aux_prefetch() called without an active prefetch")
        self.wait_aux_prefetch()
        res = self._prefetch_result
        self._prefetch_fn = None
        self._prefetch_result = None
        self._prefetch_started = False
        self._prefetch_waited = False
        return res

    def fork_join(
        self,
        main_fn: Callable[[], _TMain],
        aux_fn: Callable[[], _TAux],
    ) -> tuple[_TMain, _TAux]:
        """Run aux_fn on aux_stream concurrently with main_fn on current stream using 2 reusable events."""
        if self.aux_stream is None or self.aux_events is None:
            return main_fn(), aux_fn()
        main_stream = torch.cuda.current_stream(self.aux_stream.device)
        ev_fork, ev_join = self.aux_events
        ev_fork.record(main_stream)
        self.aux_stream.wait_event(ev_fork)
        # 主流（协作核 MegaMoE / 8 卡集体通信 / Indexer）优先入队抢占 SM 与齐步栅栏，副流并发填充剩余 SM。
        main_out = main_fn()
        with torch.cuda.stream(self.aux_stream):
            aux_out = aux_fn()
        ev_join.record(self.aux_stream)
        main_stream.wait_event(ev_join)
        return main_out, aux_out

    def fork_join_3way(
        self,
        main_fn: Callable[[], _TMain],
        aux1_fn: Callable[[], _TAux],
        aux2_fn: Callable[[], _TAux2],
    ) -> tuple[_TMain, _TAux, _TAux2]:
        """Run aux1_fn on aux_stream and aux2_fn on down_proj_stream concurrently with main_fn."""
        if (
            self.aux_stream is None
            or self.aux_events is None
            or self.down_proj_stream is None
            or self.down_proj_event is None
        ):
            return main_fn(), aux1_fn(), aux2_fn()
        main_stream = torch.cuda.current_stream(self.aux_stream.device)
        ev_fork, ev_join1 = self.aux_events
        ev_join2 = self.down_proj_event
        ev_fork.record(main_stream)
        self.aux_stream.wait_event(ev_fork)
        self.down_proj_stream.wait_event(ev_fork)
        main_out = main_fn()
        with torch.cuda.stream(self.aux_stream):
            aux1_out = aux1_fn()
        ev_join1.record(self.aux_stream)
        with torch.cuda.stream(self.down_proj_stream):
            aux2_out = aux2_fn()
        ev_join2.record(self.down_proj_stream)
        main_stream.wait_event(ev_join1)
        main_stream.wait_event(ev_join2)
        return main_out, aux1_out, aux2_out


_CURRENT_CONTEXT: Optional[ForwardContext] = None


def get_forward_context() -> ForwardContext:
    if _CURRENT_CONTEXT is None:
        raise RuntimeError("ForwardContext is not set")
    return _CURRENT_CONTEXT


@contextmanager
def set_forward_context(ctx: ForwardContext) -> Iterator[ForwardContext]:
    global _CURRENT_CONTEXT
    prev = _CURRENT_CONTEXT
    _CURRENT_CONTEXT = ctx
    try:
        yield ctx
    finally:
        _CURRENT_CONTEXT = prev
