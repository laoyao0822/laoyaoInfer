"""Full Decode CUDA Graph runner owning shared static I/O buffers and graph pool."""

from __future__ import annotations

from contextlib import contextmanager
import gc
from typing import Iterator, Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

from laoyao_infer.attention.base import AttentionBackend
from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.ipc.wire_codec import EpStepMeta
from laoyao_infer.worker.forward_context import ForwardContext, StepBatch, set_forward_context


def default_decode_capture_sizes(max_bs: int) -> tuple[int, ...]:
    """Match C++ default_decode_capture_sizes: [1, 2, 4, 8, 12], then +8/+16/+32 up to max_bs."""
    if max_bs <= 0:
        raise ValueError(f"max_bs must be positive, got {max_bs}")
    sizes: list[int] = [s for s in (1, 2, 4, 8, 12) if s <= max_bs]
    sizes.extend(range(16, min(max_bs, 256) + 1, 8))
    sizes.extend(range(272, min(max_bs, 512) + 1, 16))
    sizes.extend(range(544, max_bs + 1, 32))
    if sizes[-1] != max_bs:
        sizes.append(max_bs)
    return tuple(sizes)


def _check_increasing_sizes(capture_sizes: Sequence[int]) -> tuple[int, ...]:
    if not capture_sizes:
        raise ValueError("cuda_graph_capture_sizes must not be empty")
    prev = 0
    resolved: list[int] = []
    for raw in capture_sizes:
        bs = int(raw)
        if bs <= prev:
            raise ValueError(
                f"cuda_graph_capture_sizes must be strictly increasing positive ints, got {list(capture_sizes)}"
            )
        prev = bs
        resolved.append(bs)
    return tuple(resolved)


def validate_capture_sizes(capture_sizes: Sequence[int], max_reqs: int) -> tuple[int, ...]:
    resolved = _check_increasing_sizes(capture_sizes)
    if resolved[-1] > max_reqs:
        raise ValueError(
            f"max cuda_graph_capture_sizes ({resolved[-1]}) must not exceed max_reqs ({max_reqs})"
        )
    return resolved


@contextmanager
def freeze_gc() -> Iterator[None]:
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


class CudaGraphRunner:
    """Captures and replays Full Decode CUDA Graphs across strictly increasing bucket sizes.

    Owns common fixed-address I/O buffers (`input_ids`, `positions`, `req_slots`, `seq_lens`,
    `cu_seqlens_q`, `is_padding`, `hidden_states`), while each `AttentionBackend` owns its
    private static metadata via the 3 Graph hooks.
    """

    def __init__(
        self,
        model: nn.Module,
        attn_backends: Sequence[AttentionBackend],
        capture_sizes: Sequence[int],
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        q_per_req: int = 1,
        aux_hidden_size: int = 0,
        aux_stream: Optional[torch.cuda.Stream] = None,
        aux_events: Optional[tuple[torch.cuda.Event, torch.cuda.Event]] = None,
    ) -> None:
        if q_per_req <= 0:
            raise ValueError(f"q_per_req must be positive, got {q_per_req}")
        self.model = model
        self.attn_backends = attn_backends
        self.capture_sizes = _check_increasing_sizes(capture_sizes)
        self.max_bs = self.capture_sizes[-1]
        self.q_per_req = q_per_req
        self.max_tokens = self.max_bs * q_per_req
        self.device = device
        self._aux_stream = aux_stream
        self._aux_events = aux_events

        # 通用静态输入/输出缓冲（按最大 bucket 分配 1 份，小 bucket 复用前缀切片）。
        self.input_ids = torch.zeros((self.max_tokens,), dtype=torch.long, device=device)
        self.positions = torch.zeros((self.max_tokens,), dtype=torch.int32, device=device)
        self.req_slots = torch.zeros((self.max_bs,), dtype=torch.int32, device=device)
        self.seq_lens = torch.zeros((self.max_bs,), dtype=torch.int32, device=device)
        self.cu_seqlens_q = torch.arange(0, (self.max_bs + 1) * q_per_req, q_per_req, dtype=torch.int32, device=device)
        self.is_padding = torch.zeros((self.max_tokens,), dtype=torch.bool, device=device)
        self.hidden_states = torch.empty((self.max_tokens, hidden_size), dtype=dtype, device=device)
        self.aux_hidden_states: Optional[torch.Tensor] = (
            torch.empty((self.max_tokens, aux_hidden_size), dtype=dtype, device=device)
            if aux_hidden_size > 0
            else None
        )
        self._empty_logits_idx = torch.empty((0,), dtype=torch.long, device=device)

        self._graph_pool = torch.cuda.graph_pool_handle()
        self._stream = torch.cuda.Stream(device=device)
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}

    @property
    def graph_pool(self):
        return self._graph_pool

    def last_aux_hidden(self, raw_bs: int) -> Optional[torch.Tensor]:
        if self.aux_hidden_states is None:
            return None
        return self.aux_hidden_states[: raw_bs * self.q_per_req]

    @torch.inference_mode()
    def capture(self) -> None:
        """Initialize backend Graph states and capture all buckets in descending order."""
        if self._graphs:
            raise RuntimeError("CudaGraphRunner.capture() already called")

        ps = get_parallel_state()
        for backend in self.attn_backends:
            backend.init_cuda_graph_state(self.max_bs, q_per_req=self.q_per_req)

        torch.cuda.synchronize(self.device)
        with freeze_gc():
            # 降序捕获 + 共享 graph_pool：大 bucket 先占峰值显存，小 bucket 全部复用。
            for bs in reversed(self.capture_sizes):
                n_tok = bs * self.q_per_req
                self.input_ids[:n_tok].zero_()
                self.positions[:n_tok].zero_()
                self.req_slots[:bs].zero_()
                self.seq_lens[:bs].zero_()
                self.is_padding[:n_tok].fill_(False)

                static_batch = StepBatch(
                    input_ids=self.input_ids[:n_tok],
                    positions=self.positions[:n_tok],
                    req_slots=self.req_slots[:bs],
                    cu_seqlens_q=self.cu_seqlens_q[: bs + 1],
                    seq_lens=self.seq_lens[:bs],
                    logits_indices=self._empty_logits_idx,
                    q_lens_cpu=[],
                    seq_lens_cpu=[],
                    req_slots_cpu=[],
                    is_decode=True,
                    q_per_req=self.q_per_req,
                )
                attn_meta = [b.prepare_metadata_for_capture(bs, static_batch) for b in self.attn_backends]
                ep_meta = (
                    EpStepMeta(padded_tokens=(n_tok + ps.tp_size - 1) // ps.tp_size, is_decode=True)
                    if ps.lockstep_group_size > 1
                    else None
                )
                aux_slice = self.aux_hidden_states[:n_tok] if self.aux_hidden_states is not None else None
                ctx = ForwardContext(
                    attn_backends=self.attn_backends,
                    attn_metadata=attn_meta,
                    is_profile=False,
                    is_dummy=False,
                    is_padding=self.is_padding[:n_tok],
                    ep_meta=ep_meta,
                    aux_hidden_out=aux_slice,
                    aux_stream=self._aux_stream,
                    aux_events=self._aux_events,
                )

                # 在专用 graph_stream 上做 2 次 warmup（初始化 cuBLAS/NCCL/AOT 状态，各 backend 哨兵确保不碰真实槽）。
                self._stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(self._stream):
                    for _ in range(2):
                        with set_forward_context(ctx):
                            out = self.model(static_batch.input_ids, static_batch.positions)
                            self.hidden_states[:n_tok].copy_(out)
                self._stream.synchronize()
                if ps.is_distributed:
                    dist.barrier()
                    torch.cuda.synchronize(self.device)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._graph_pool, stream=self._stream):
                    with set_forward_context(ctx):
                        out = self.model(static_batch.input_ids, static_batch.positions)
                        self.hidden_states[:n_tok].copy_(out)
                self._stream.synchronize()
                self._graphs[bs] = graph

    @torch.inference_mode()
    def replay(
        self,
        bs: int,
        raw_bs: int,
        step_batch: Optional[StepBatch],
        *,
        ep_meta: Optional[EpStepMeta] = None,
    ) -> torch.Tensor:
        """Refresh static buffers in-place (zero host sync) and replay captured bucket `bs`."""
        graph = self._graphs.get(bs)
        if graph is None:
            raise RuntimeError(f"no captured CUDA Graph for bucket bs={bs} (available: {list(self.capture_sizes)})")
        if raw_bs < 0 or raw_bs > bs:
            raise ValueError(f"invalid raw_bs ({raw_bs}) for bucket bs ({bs})")

        n_tok = bs * self.q_per_req
        raw_tok = raw_bs * self.q_per_req
        ps = get_parallel_state()
        if ps.lockstep_group_size > 1:
            expected_ep = (n_tok + ps.tp_size - 1) // ps.tp_size
            if ep_meta is None or ep_meta.padded_tokens != expected_ep or not ep_meta.is_decode:
                raise ValueError(
                    f"CUDA Graph bucket bs={bs} (tokens={n_tok}) requires ep_meta.padded_tokens=={expected_ep} "
                    f"and is_decode=True, got {ep_meta}"
                )

        if raw_bs > 0:
            assert step_batch is not None
            self.input_ids[:raw_tok].copy_(step_batch.input_ids)
            self.positions[:raw_tok].copy_(step_batch.positions)
            self.req_slots[:raw_bs].copy_(step_batch.req_slots)
            self.seq_lens[:raw_bs].copy_(step_batch.seq_lens)
            self.is_padding[:raw_tok].fill_(False)
        if raw_bs < bs:
            self.input_ids[raw_tok:n_tok].zero_()
            self.positions[raw_tok:n_tok].zero_()
            self.req_slots[raw_bs:bs].zero_()
            self.seq_lens[raw_bs:bs].zero_()
            self.is_padding[raw_tok:n_tok].fill_(True)

        for backend in self.attn_backends:
            backend.prepare_metadata_for_replay(bs, raw_bs, step_batch)

        graph.replay()
        return self.hidden_states[:raw_tok]

    def close(self) -> None:
        """Destroy all captured graphs before releasing KV pools, EP buffers, or NCCL groups."""
        if self._graphs:
            torch.cuda.synchronize(self.device)
            self._graphs.clear()
        self._graph_pool = None
