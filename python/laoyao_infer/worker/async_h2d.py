"""Zero-sync pinned CPU->GPU staging ring for small integer metadata & block-table updates."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


class PagedH2DStagingRing:
    """Reusable pinned CPU staging ring + GPU scratch buffer for non-blocking integer H2D uploads.

    Avoids pageable `torch.tensor(..., device="cuda")` calls on the hot Decode step path, which
    force PyTorch to emit synchronous `cudaMemcpyAsync + cudaStreamSynchronize` stalls.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        ring_size: int = 8,
        initial_cap_bytes: int = 65536,
    ) -> None:
        if ring_size <= 0 or (ring_size & (ring_size - 1)) != 0:
            raise ValueError(f"ring_size must be a positive power of two, got {ring_size}")
        self._device = device
        self._is_cuda = device.type == "cuda"
        self._ring_mask = ring_size - 1
        self._ring_idx = 0
        self._cap_bytes = max(64, (initial_cap_bytes + 7) & ~7)
        self._pinned_ring: list[torch.Tensor] = []
        self._np_ring: list[np.ndarray] = []
        self._gpu_ring: list[torch.Tensor] = []
        self._alloc(self._cap_bytes, sync_before_replace=False)

    def _alloc(self, cap_bytes: int, *, sync_before_replace: bool) -> None:
        if sync_before_replace and self._is_cuda and self._pinned_ring:
            # Ensure any in-flight non-blocking DMA reading old pinned slots completes before freeing them.
            torch.cuda.current_stream(self._device).synchronize()
        self._cap_bytes = (cap_bytes + 7) & ~7
        ring_len = self._ring_mask + 1
        self._pinned_ring = [
            torch.empty((self._cap_bytes,), dtype=torch.uint8, pin_memory=self._is_cuda)
            for _ in range(ring_len)
        ]
        self._np_ring = [buf.numpy() for buf in self._pinned_ring]
        self._gpu_ring = [
            torch.empty((self._cap_bytes,), dtype=torch.uint8, device=self._device)
            for _ in range(ring_len)
        ]

    def _next_slot(self, need_bytes: int) -> tuple[torch.Tensor, np.ndarray, torch.Tensor]:
        if need_bytes > self._cap_bytes:
            self._alloc(max(need_bytes, self._cap_bytes * 2), sync_before_replace=True)
        idx = self._ring_idx
        self._ring_idx = (idx + 1) & self._ring_mask
        return self._pinned_ring[idx], self._np_ring[idx], self._gpu_ring[idx]

    def upload_1d(self, values: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
        """Upload a 1D integer sequence (`torch.long` or `torch.int32`) asynchronously."""
        n = len(values)
        if n == 0:
            return torch.empty((0,), dtype=dtype, device=self._device)
        if dtype == torch.long:
            nb = n * 8
            pinned, arr, gpu_buf = self._next_slot(nb)
            arr[:nb].view(np.int64)[:] = values
        elif dtype == torch.int32:
            nb = n * 4
            pinned, arr, gpu_buf = self._next_slot(nb)
            arr[:nb].view(np.int32)[:] = values
        else:
            raise ValueError(f"unsupported dtype for PagedH2DStagingRing.upload_1d: {dtype}")
        dst = gpu_buf[:nb]
        dst.copy_(pinned[:nb], non_blocking=self._is_cuda)
        return dst.view(dtype)

    def upload_idx_val(
        self, indices: Sequence[int], values: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack `(int64[n], int32[n])` into one contiguous async H2D copy and return GPU views."""
        n = len(indices)
        if n != len(values):
            raise ValueError(f"indices/values length mismatch: {n} vs {len(values)}")
        if n == 0:
            return (
                torch.empty((0,), dtype=torch.long, device=self._device),
                torch.empty((0,), dtype=torch.int32, device=self._device),
            )
        idx_bytes = n * 8
        total_bytes = idx_bytes + n * 4
        pinned, arr, gpu_buf = self._next_slot(total_bytes)
        arr[:idx_bytes].view(np.int64)[:] = indices
        arr[idx_bytes:total_bytes].view(np.int32)[:] = values
        dst = gpu_buf[:total_bytes]
        dst.copy_(pinned[:total_bytes], non_blocking=self._is_cuda)
        return dst[:idx_bytes].view(torch.long), dst[idx_bytes:total_bytes].view(torch.int32)

    def upload_idx_val2(
        self, indices: Sequence[int], values1: Sequence[int], values2: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack `(int64[n], int32[n], int32[n])` into one contiguous async H2D copy and return GPU views."""
        n = len(indices)
        if n != len(values1) or n != len(values2):
            raise ValueError(f"indices/values length mismatch: {n}, {len(values1)}, {len(values2)}")
        if n == 0:
            return (
                torch.empty((0,), dtype=torch.long, device=self._device),
                torch.empty((0,), dtype=torch.int32, device=self._device),
                torch.empty((0,), dtype=torch.int32, device=self._device),
            )
        b0 = n * 8
        b1 = b0 + n * 4
        b2 = b1 + n * 4
        pinned, arr, gpu_buf = self._next_slot(b2)
        arr[:b0].view(np.int64)[:] = indices
        arr[b0:b1].view(np.int32)[:] = values1
        arr[b1:b2].view(np.int32)[:] = values2
        dst = gpu_buf[:b2]
        dst.copy_(pinned[:b2], non_blocking=self._is_cuda)
        return dst[:b0].view(torch.long), dst[b0:b1].view(torch.int32), dst[b1:b2].view(torch.int32)
