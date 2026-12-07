"""Cross-process shared pinned host memory backed by memfd + mmap + cudaHostRegister + mlock."""

from __future__ import annotations

import ctypes
import functools
import math
import mmap
import os
from typing import Optional

import torch

# Linux 5.14+ MADV_POPULATE_WRITE pre-faults shared pages without modifying existing data.
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_DEFAULT_REGISTER_CHUNK_BYTES = 64 << 30  # 64 GiB per cudaHostRegister chunk


@functools.cache
def _libc() -> ctypes.CDLL:
    lib = ctypes.CDLL(None, use_errno=True)
    lib.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.mlock.restype = ctypes.c_int
    lib.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.munlock.restype = ctypes.c_int
    return lib


def _compute_register_ranges(
    base_ptr: int,
    num_bytes: int,
    align_granularity: int,
    max_chunk_bytes: int,
) -> list[tuple[int, int]]:
    if num_bytes <= 0:
        raise ValueError("num_bytes must be positive")
    if max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be positive")

    step_align = math.lcm(mmap.PAGESIZE, max(1, align_granularity))
    chunk = max(step_align, (max_chunk_bytes // step_align) * step_align)
    ranges: list[tuple[int, int]] = []
    offset = 0
    while offset < num_bytes:
        size = min(chunk, num_bytes - offset)
        ranges.append((base_ptr + offset, size))
        offset += size
    return ranges


class SharedPinnedBuffer:
    """Owns a shared mmap region and its CUDA page-locked registration for one worker process.

    Takes ownership of `fd` and closes all resources in reverse order on `close()`:
    `munlock -> cudaHostUnregister -> mmap.close() -> os.close(fd)`.
    """

    def __init__(
        self,
        fd: int,
        num_bytes: int,
        *,
        align_granularity: int = 1,
        register_cuda: bool = True,
        max_chunk_bytes: int = _DEFAULT_REGISTER_CHUNK_BYTES,
    ) -> None:
        if fd < 0:
            raise ValueError(f"invalid shared memory fd: {fd}")
        if num_bytes <= 0:
            os.close(fd)
            raise ValueError(f"num_bytes must be positive, got {num_bytes}")

        self._fd = fd
        self._num_bytes = num_bytes
        self._mm: Optional[mmap.mmap] = None
        self._base_ptr = 0
        self._registered_ranges: list[tuple[int, int]] = []
        self._mlocked = False
        self._tensor: Optional[torch.Tensor] = None

        try:
            st_size = os.fstat(fd).st_size
            if st_size < num_bytes:
                raise RuntimeError(f"shared memory fd size ({st_size}) < requested num_bytes ({num_bytes})")

            self._mm = mmap.mmap(fd, num_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            if hasattr(self._mm, "madvise"):
                self._mm.madvise(_MADV_POPULATE_WRITE, 0, num_bytes)

            probe = ctypes.c_char.from_buffer(self._mm)
            self._base_ptr = ctypes.addressof(probe)
            del probe

            if register_cuda:
                cudart = torch.cuda.cudart()
                for addr, size in _compute_register_ranges(
                    self._base_ptr, num_bytes, align_granularity, max_chunk_bytes
                ):
                    err = int(cudart.cudaHostRegister(addr, size, 0))
                    if err != 0:
                        raise RuntimeError(
                            f"cudaHostRegister failed at 0x{addr:x} ({size} bytes): cudaError={err}"
                        )
                    self._registered_ranges.append((addr, size))

                if _libc().mlock(self._base_ptr, num_bytes) != 0:
                    err_no = ctypes.get_errno()
                    raise OSError(err_no, f"mlock({num_bytes} bytes) failed: {os.strerror(err_no)}")
                self._mlocked = True

            self._tensor = torch.frombuffer(self._mm, dtype=torch.uint8)
        except Exception:
            self.close()
            raise

    @property
    def tensor(self) -> torch.Tensor:
        if self._tensor is None:
            raise RuntimeError("SharedPinnedBuffer has been closed")
        return self._tensor

    @property
    def data_ptr(self) -> int:
        if self._mm is None:
            raise RuntimeError("SharedPinnedBuffer has been closed")
        return self._base_ptr

    @property
    def num_bytes(self) -> int:
        return self._num_bytes

    @property
    def is_cuda_registered(self) -> bool:
        return bool(self._registered_ranges)

    @property
    def is_closed(self) -> bool:
        return self._mm is None and self._fd < 0

    def close(self) -> None:
        # 1. 先解除 PyTorch Tensor 对 mmap 缓冲区的引用，避免 mmap.close() 触发 BufferError。
        self._tensor = None

        # 2. 逆序解钉：munlock -> cudaHostUnregister -> mmap.close -> close(fd)。
        if self._mlocked:
            _libc().munlock(self._base_ptr, self._num_bytes)
            self._mlocked = False

        if self._registered_ranges:
            cudart = torch.cuda.cudart()
            for addr, _ in reversed(self._registered_ranges):
                cudart.cudaHostUnregister(addr)
            self._registered_ranges.clear()

        if self._mm is not None:
            self._mm.close()
            self._mm = None
            self._base_ptr = 0

        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
