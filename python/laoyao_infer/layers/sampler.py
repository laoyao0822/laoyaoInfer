"""GPU token sampler backed by laoyaoOps SM103 AOT kernels with TP broadcast sync."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import laoyao_ops
import torch
import torch.nn as nn

from laoyao_infer.distributed.parallel_state import get_parallel_state

_MASK32 = 0xFFFFFFFF


@dataclass(frozen=True)
class SamplingMetadata:
    """Per-step GPU sampling inputs for `output_rank` (all fields None on pure-greedy fast path)."""

    all_greedy: bool = True
    any_top_p: bool = False
    any_top_k: bool = False
    temperatures: Optional[torch.Tensor] = None  # [B_s] float32 CUDA
    top_p: Optional[torch.Tensor] = None         # [B_s] float32 CUDA
    top_k: Optional[torch.Tensor] = None         # [B_s] int32 CUDA
    seeds: Optional[torch.Tensor] = None         # [B_s] int64 CUDA
    positions: Optional[torch.Tensor] = None     # [B_s] int32 CUDA


def _uniform_from_seed_pos(seeds: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Stateless GPU Murmur3-32 hash mapping `(seed: int64, pos: int32)` -> uniform float32 in `[0, 1)`.

    Strictly non-negative intermediate lanes (`& 0xFFFFFFFF`) guarantee identical logical shifts
    and exact unsigned 32-bit multiplication wrap-around in signed `int64` arithmetic, with zero
    host sync and complete P->D handoff invariance.
    """
    lo = seeds & _MASK32
    hi = (seeds >> 32) & _MASK32
    pos = positions.to(torch.int64) & _MASK32
    h = (lo ^ ((hi * 0x9E3779B1) & _MASK32) ^ ((pos * 0x85EBCA6B) & _MASK32) ^ 0x243F6A88) & _MASK32
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & _MASK32
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & _MASK32
    h = (h ^ (h >> 16)) & _MASK32
    return (h >> 8).to(torch.float32) * (1.0 / 16777216.0)


class Sampler(nn.Module):
    """Four-regime zero-sync SM103 AOT sampler syncing sampled token IDs across TP peers on GPU.

    Dispatches purely from CPU-side batch regime flags (`SamplingMetadata`) with zero GPU sync:
      1. All rows greedy (`temp == 0` or `top_k == 1`) -> `argmax_sample`
      2. Temperature only (`top_k == 0`, `top_p == 1.0`, mixed greedy allowed) -> `gumbel_noised_argmax`
      3. Top-P without Top-K (mixed greedy/`top_p == 1.0` allowed) -> `top_p_sample`
      4. Any active Top-K (mixed greedy/`top_k == 0`/Top-P allowed) -> `top_k_top_p_sample`
    """

    def _sample_local(self, logits: torch.Tensor, meta: Optional[SamplingMetadata]) -> torch.Tensor:
        if meta is None or meta.all_greedy:
            return laoyao_ops.argmax_sample(logits)
        assert meta.temperatures is not None and meta.seeds is not None and meta.positions is not None
        if not meta.any_top_k and not meta.any_top_p:
            return laoyao_ops.gumbel_noised_argmax(logits, meta.temperatures, meta.seeds, meta.positions)
        assert meta.top_p is not None
        u = _uniform_from_seed_pos(meta.seeds, meta.positions)
        if not meta.any_top_k:
            return laoyao_ops.top_p_sample(logits, meta.temperatures, meta.top_p, u)
        assert meta.top_k is not None
        return laoyao_ops.top_k_top_p_sample(logits, meta.temperatures, meta.top_p, meta.top_k, u)

    def warmup(self, dtype: torch.dtype, device: torch.device) -> None:
        """Pre-load all 4 sampling AOT CUDA modules at startup to prevent lazy cuKernelSetAttribute/NCCL deadlocks."""
        logits = torch.zeros((1, 8), dtype=dtype, device=device)
        temp = torch.ones((1,), dtype=torch.float32, device=device)
        top_p = torch.ones((1,), dtype=torch.float32, device=device)
        top_k = torch.full((1,), 4, dtype=torch.int32, device=device)
        seed = torch.zeros((1,), dtype=torch.int64, device=device)
        pos = torch.zeros((1,), dtype=torch.int32, device=device)
        u = torch.full((1,), 0.5, dtype=torch.float32, device=device)
        laoyao_ops.argmax_sample(logits)
        laoyao_ops.gumbel_noised_argmax(logits, temp, seed, pos)
        laoyao_ops.top_p_sample(logits, temp, top_p, u)
        laoyao_ops.top_k_top_p_sample(logits, temp, top_p, top_k, u)

    def forward(
        self,
        logits: torch.Tensor,
        output_rank: int,
        meta: Optional[SamplingMetadata] = None,
    ) -> torch.Tensor:
        ps = get_parallel_state()
        if ps.tp_size == 1:
            return self._sample_local(logits, meta)
        if ps.rank == output_rank:
            tokens = self._sample_local(logits, meta)
        else:
            tokens = torch.empty((logits.shape[0],), dtype=torch.int32, device=logits.device)
        return ps.tp_broadcast(tokens, src_global_rank=output_rank)
