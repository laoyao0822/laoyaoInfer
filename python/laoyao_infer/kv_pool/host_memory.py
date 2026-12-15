"""Cross-process shared pinned host memory backed by memfd + mmap + aligned chunked cudaHostRegister."""

from __future__ import annotations

import ctypes
import functools
import math
import mmap
import os
import sys
from typing import Optional

import torch

_DEFAULT_REGISTER_CHUNK_BYTES = 64 << 30  # 64 GiB per cudaHostRegister chunk
_CUDA_HOST_REGISTER_MAPPED = 0x02
_CU_POINTER_ATTRIBUTE_MEMORY_TYPE = 2
_CU_MEMORYTYPE_HOST = 1
_MADV_DONTFORK = 10
_MADV_DONTDUMP = 16


@functools.cache
def _libc() -> ctypes.CDLL:
    lib = ctypes.CDLL(None, use_errno=True)
    lib.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.mlock.restype = ctypes.c_int
    lib.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.munlock.restype = ctypes.c_int
    lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.madvise.restype = ctypes.c_int
    return lib


@functools.cache
def _libcuda() -> ctypes.CDLL:
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.cuDeviceGet.restype = ctypes.c_int
    lib.cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.cuDeviceGetPCIBusId.restype = ctypes.c_int
    lib.cuMemHostGetDevicePointer_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
    lib.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int
    lib.cuPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.cuPointerGetAttribute.restype = ctypes.c_int
    return lib


def detect_gpu_numa_node(device: torch.device) -> int:
    """Return the NUMA node closest to `device` via PCI Bus ID sysfs, or -1 if unavailable."""
    if sys.platform != "linux" or device.type != "cuda":
        return -1
    torch.cuda.init()
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    lib = _libcuda()
    cu_dev = ctypes.c_int(0)
    if lib.cuDeviceGet(ctypes.byref(cu_dev), dev_idx) != 0:
        return -1
    buf = ctypes.create_string_buffer(32)
    if lib.cuDeviceGetPCIBusId(buf, len(buf), cu_dev.value) != 0:
        return -1
    bdf = buf.value.decode("ascii", errors="ignore").strip().lower()
    if not bdf:
        return -1
    numa_path = f"/sys/bus/pci/devices/{bdf}/numa_node"
    try:
        with open(numa_path, "r", encoding="ascii") as f:
            node = int(f.read().strip())
        return node if node >= 0 else -1
    except OSError:
        return -1


def _detect_backing_page_size(fd: int) -> int:
    if sys.platform == "linux":
        bsize = int(os.fstatvfs(fd).f_bsize)
        if bsize > mmap.PAGESIZE:
            return bsize
    return mmap.PAGESIZE


def _compute_register_ranges(
    base_ptr: int,
    mapped_bytes: int,
    align_granularity: int,
    max_chunk_bytes: int,
    page_size: int = mmap.PAGESIZE,
) -> list[tuple[int, int]]:
    if max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be positive")

    step_align = math.lcm(page_size, max(1, align_granularity))
    chunk = max(step_align, (max_chunk_bytes // step_align) * step_align)
    ranges: list[tuple[int, int]] = []
    offset = 0
    while offset < mapped_bytes:
        size = min(chunk, mapped_bytes - offset)
        ranges.append((base_ptr + offset, size))
        offset += size
    return ranges


class SharedPinnedBuffer:
    """Owns a shared mmap region and its CUDA page-locked registration for one worker process.

    Auto-detects backing page size via `os.fstatvfs(fd).f_bsize` (4 KiB / 2 MiB / 1 GiB), aligns
    HugeTLB mappings and `cudaHostRegister` chunks to the backing page boundary, skips redundant
    `mlock` on HugeTLB pages (already non-swappable in Linux), and exposes the exact `[:num_bytes]`
    logical slice. Closes all resources in reverse order on `close()`.
    """

    def __init__(
        self,
        fd: int,
        num_bytes: int,
        *,
        align_granularity: int = 1,
        register_cuda: bool = True,
        mapped: bool = False,
        max_chunk_bytes: int = _DEFAULT_REGISTER_CHUNK_BYTES,
    ) -> None:
        if fd < 0:
            raise ValueError(f"invalid shared memory fd: {fd}")
        if num_bytes <= 0:
            os.close(fd)
            raise ValueError(f"num_bytes must be positive, got {num_bytes}")

        self._fd = fd
        self._num_bytes = num_bytes
        self._backing_page_size = mmap.PAGESIZE
        self._mapped_bytes = num_bytes
        self._mm: Optional[mmap.mmap] = None
        self._base_ptr = 0
        self._mapped = False
        self._registered_ranges: list[tuple[int, int]] = []
        self._mlocked = False
        self._tensor: Optional[torch.Tensor] = None

        try:
            self._backing_page_size = _detect_backing_page_size(fd)
            is_hugetlb = self._backing_page_size > mmap.PAGESIZE
            if is_hugetlb:
                self._mapped_bytes = (
                    (num_bytes + self._backing_page_size - 1) // self._backing_page_size
                ) * self._backing_page_size

            st_size = os.fstat(fd).st_size
            if st_size < self._mapped_bytes:
                raise RuntimeError(
                    f"shared memory fd size ({st_size}) < required mapped_bytes ({self._mapped_bytes})"
                )

            self._mm = mmap.mmap(
                fd,
                self._mapped_bytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )

            probe = ctypes.c_char.from_buffer(self._mm)
            self._base_ptr = ctypes.addressof(probe)
            del probe

            if sys.platform == "linux":
                # 禁止百 GB 级 HostDRAM KV 池进入 core dump 或被子进程 COW 继承（避免 fork 页表爆炸与崩溃卡死）。
                libc = _libc()
                for advice, name in ((_MADV_DONTDUMP, "MADV_DONTDUMP"), (_MADV_DONTFORK, "MADV_DONTFORK")):
                    if libc.madvise(self._base_ptr, self._mapped_bytes, advice) != 0:
                        err_no = ctypes.get_errno()
                        raise OSError(err_no, f"madvise({name}, {self._mapped_bytes} bytes) failed: {os.strerror(err_no)}")

            if register_cuda:
                cudart = torch.cuda.cudart()
                reg_flags = _CUDA_HOST_REGISTER_MAPPED if mapped else 0
                libcuda = _libcuda() if mapped else None
                for addr, size in _compute_register_ranges(
                    self._base_ptr,
                    self._mapped_bytes,
                    align_granularity,
                    max_chunk_bytes,
                    page_size=self._backing_page_size,
                ):
                    err = int(cudart.cudaHostRegister(addr, size, reg_flags))
                    if err != 0:
                        raise RuntimeError(
                            f"cudaHostRegister(flags=0x{reg_flags:x}) failed at 0x{addr:x} ({size} bytes): cudaError={err}"
                        )
                    self._registered_ranges.append((addr, size))
                    if libcuda is not None:
                        dptr = ctypes.c_uint64(0)
                        err_dptr = int(libcuda.cuMemHostGetDevicePointer_v2(ctypes.byref(dptr), ctypes.c_void_p(addr), 0))
                        if err_dptr != 0 or dptr.value != addr:
                            raise RuntimeError(
                                f"UVA host-to-device mapping failed at 0x{addr:x}: err={err_dptr}, dptr=0x{dptr.value:x}"
                            )
                        mtype = ctypes.c_uint(0)
                        err_attr = int(
                            libcuda.cuPointerGetAttribute(
                                ctypes.byref(mtype), _CU_POINTER_ATTRIBUTE_MEMORY_TYPE, ctypes.c_uint64(dptr.value)
                            )
                        )
                        if err_attr != 0 or mtype.value != _CU_MEMORYTYPE_HOST:
                            raise RuntimeError(
                                f"UVA pointer attribute verification failed at 0x{addr:x}: "
                                f"err={err_attr}, memory_type={mtype.value}"
                            )
                if mapped:
                    self._mapped = True

                # HugeTLB 页在 Linux 内核中天然不可换出，仅 4 KiB 常规页需要额外 mlock 防换出。
                if not is_hugetlb:
                    if _libc().mlock(self._base_ptr, self._mapped_bytes) != 0:
                        err_no = ctypes.get_errno()
                        raise OSError(err_no, f"mlock({self._mapped_bytes} bytes) failed: {os.strerror(err_no)}")
                    self._mlocked = True

            self._tensor = torch.frombuffer(self._mm, dtype=torch.uint8)[:num_bytes]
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
    def is_mapped(self) -> bool:
        return self._mapped and self._base_ptr != 0

    @property
    def num_bytes(self) -> int:
        return self._num_bytes

    @property
    def mapped_bytes(self) -> int:
        return self._mapped_bytes

    @property
    def backing_page_size(self) -> int:
        return self._backing_page_size

    @property
    def is_cuda_registered(self) -> bool:
        return bool(self._registered_ranges)

    @property
    def is_mlocked(self) -> bool:
        return self._mlocked

    @property
    def is_closed(self) -> bool:
        return self._mm is None and self._fd < 0

    def close(self) -> None:
        # 1. 先解除 PyTorch Tensor 对 mmap 缓冲区的引用，避免 mmap.close() 触发 BufferError。
        self._tensor = None

        # 2. 逆序解钉：munlock（若曾 mlock）-> cudaHostUnregister -> mmap.close -> close(fd)。
        if self._mlocked:
            _libc().munlock(self._base_ptr, self._mapped_bytes)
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
            self._mapped = False

        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
