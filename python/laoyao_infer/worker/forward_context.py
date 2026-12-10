"""StepBatch tensor container and ForwardContext keeping model signatures clean."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional, Sequence

import torch

from laoyao_infer.ipc.wire_codec import EpStepMeta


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
    layer_ready_events: Optional[dict[tuple[int, int], torch.cuda.Event]] = None

    def wait_layer_ready(self, local_group_id: int, local_layer_idx: int) -> None:
        """GPU-side wait for per-layer H2D Promote completion before accessing this layer's KV/State."""
        if self.layer_ready_events is not None:
            ev = self.layer_ready_events.get((local_group_id, local_layer_idx))
            if ev is not None:
                torch.cuda.current_stream().wait_event(ev)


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
