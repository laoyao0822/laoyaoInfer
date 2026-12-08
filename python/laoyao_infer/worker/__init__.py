from typing import Any

from laoyao_infer.worker.forward_context import ForwardContext, StepBatch, get_forward_context, set_forward_context
from laoyao_infer.worker.request_slots import RequestSlots

__all__ = [
    "ForwardContext",
    "ModelRunner",
    "RequestSlots",
    "StepBatch",
    "WorkerConfig",
    "get_forward_context",
    "set_forward_context",
]


def __getattr__(name: str) -> Any:
    if name in ("ModelRunner", "WorkerConfig"):
        from laoyao_infer.worker import model_runner

        return getattr(model_runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
