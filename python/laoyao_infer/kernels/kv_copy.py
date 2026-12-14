"""Zero-SM batched HBM <-> pinned Host DRAM KV page copy via CUDA 13 cuMemcpyBatchAsync_v2."""

from __future__ import annotations

import ctypes
import functools
from typing import Optional, Sequence

import torch

from laoyao_infer.ipc.wire_codec import PoolTier
from laoyao_infer.kv_pool.pool_store import PhysicalKVPool

_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_LOCATION_TYPE_HOST = 2
_CU_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1
_CU_MEMCPY_SRC_ACCESS_ORDER_ANY = 3
_CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE = 1


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_int),
        ("srcLocHint", _CUmemLocation),
        ("dstLocHint", _CUmemLocation),
        ("flags", ctypes.c_uint),
    ]


@functools.cache
def _load_cu_memcpy_batch_async():
    lib = ctypes.CDLL("libcuda.so.1")
    fn = getattr(lib, "cuMemcpyBatchAsync_v2", None)
    if fn is None:
        raise RuntimeError("libcuda.so.1 does not export cuMemcpyBatchAsync_v2 (requires CUDA 13+ driver)")
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.POINTER(_CUmemcpyAttributes),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    return fn


def _pool_location(pool: PhysicalKVPool) -> tuple[int, int]:
    if pool.tier == PoolTier.DEVICE_HBM:
        dev_idx = pool.data.device.index
        return (_CU_MEM_LOCATION_TYPE_DEVICE, 0 if dev_idx is None else int(dev_idx))
    if pool.tier == PoolTier.HOST_DRAM:
        return (_CU_MEM_LOCATION_TYPE_HOST, 0)
    raise ValueError(f"unsupported PoolTier for kv_copy: {pool.tier}")


def _coalesce_page_runs(page_pairs: Sequence[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """Sort and coalesce adjacent `(src_page, dst_page)` pairs into `(src_start, dst_start, run_len)`."""
    if not page_pairs:
        return []
    ordered = sorted(page_pairs)
    runs: list[tuple[int, int, int]] = []
    cur_s, cur_d = ordered[0]
    run_len = 1
    for s, d in ordered[1:]:
        if s == cur_s + run_len and d == cur_d + run_len:
            run_len += 1
        else:
            runs.append((cur_s, cur_d, run_len))
            cur_s, cur_d = s, d
            run_len = 1
    runs.append((cur_s, cur_d, run_len))
    return runs


def _submit_batch_memcpy(
    srcs: list[int],
    dsts: list[int],
    sizes: list[int],
    attrs: list[_CUmemcpyAttributes],
    attr_idxs: list[int],
    stream: Optional[torch.cuda.Stream],
) -> int:
    count = len(dsts)
    if count == 0:
        return 0
    h_stream = int((stream if stream is not None else torch.cuda.current_stream()).cuda_stream)
    fn = _load_cu_memcpy_batch_async()
    err = int(
        fn(
            (ctypes.c_uint64 * count)(*dsts),
            (ctypes.c_uint64 * count)(*srcs),
            (ctypes.c_size_t * count)(*sizes),
            count,
            (_CUmemcpyAttributes * len(attrs))(*attrs),
            (ctypes.c_size_t * len(attr_idxs))(*attr_idxs),
            len(attrs),
            ctypes.c_void_p(h_stream),
        )
    )
    if err != 0:
        raise RuntimeError(f"cuMemcpyBatchAsync_v2 failed with CUresult={err} (count={count})")
    return count


def copy_kv_row_spans(
    *,
    src_base: int,
    src_layer_stride: int,
    src_page_bytes: int,
    src_is_host: bool,
    src_device_id: int,
    dst_base: int,
    dst_layer_stride: int,
    dst_page_bytes: int,
    dst_is_host: bool,
    dst_device_id: int,
    row_spans: Sequence[tuple[int, int, int, int, int]],
    row_bytes: int,
    num_layers: int,
    stream: Optional[torch.cuda.Stream] = None,
    layer_idx: Optional[int] = None,
) -> int:
    """Batch-copy contiguous intra-page row spans `(src_slot, src_off, dst_slot, dst_off, count)` via 0-SM DMA."""
    if not row_spans:
        return 0
    if layer_idx is not None:
        if layer_idx < 0 or layer_idx >= num_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {num_layers})")
        layer_range = range(layer_idx, layer_idx + 1)
    else:
        layer_range = range(num_layers)

    src_loc = (_CU_MEM_LOCATION_TYPE_HOST, 0) if src_is_host else (_CU_MEM_LOCATION_TYPE_DEVICE, src_device_id)
    dst_loc = (_CU_MEM_LOCATION_TYPE_HOST, 0) if dst_is_host else (_CU_MEM_LOCATION_TYPE_DEVICE, dst_device_id)
    src_access_order = _CU_MEMCPY_SRC_ACCESS_ORDER_ANY if src_is_host else _CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
    attrs = [
        _CUmemcpyAttributes(
            src_access_order,
            _CUmemLocation(src_loc[0], src_loc[1]),
            _CUmemLocation(dst_loc[0], dst_loc[1]),
            _CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE,
        )
    ]

    srcs: list[int] = []
    dsts: list[int] = []
    sizes: list[int] = []
    for l_idx in layer_range:
        s_lp = src_base + l_idx * src_layer_stride
        d_lp = dst_base + l_idx * dst_layer_stride
        for s_slot, s_off, d_slot, d_off, cnt in row_spans:
            srcs.append(s_lp + s_slot * src_page_bytes + s_off * row_bytes)
            dsts.append(d_lp + d_slot * dst_page_bytes + d_off * row_bytes)
            sizes.append(cnt * row_bytes)
    return _submit_batch_memcpy(srcs, dsts, sizes, attrs, [0], stream)


def copy_kv_pages(
    transfers: Sequence[tuple[PhysicalKVPool, PhysicalKVPool, Sequence[tuple[int, int]]]],
    *,
    stream: Optional[torch.cuda.Stream] = None,
    layer_idx: Optional[int] = None,
) -> int:
    """Copy scattered Layer-First KV/State pages between HBM and pinned DRAM in one 0-SM DMA batch.

    Args:
        transfers: Sequence of `(src_pool, dst_pool, [(src_page_id, dst_page_id), ...])`.
        stream: Target CUDA stream (defaults to current stream on active CUDA device).
        layer_idx: Optional single layer index to copy; `None` copies all layers in one batch call.

    Returns:
        Total number of coalesced DMA copy descriptors submitted.
    """
    if not transfers:
        return 0

    dsts: list[int] = []
    srcs: list[int] = []
    sizes: list[int] = []
    attrs: list[_CUmemcpyAttributes] = []
    attr_idxs: list[int] = []
    last_loc_pair: Optional[tuple[tuple[int, int], tuple[int, int]]] = None

    for src_pool, dst_pool, page_pairs in transfers:
        if not page_pairs:
            continue
        if src_pool.num_layers != dst_pool.num_layers:
            raise ValueError(
                f"pool layer mismatch: src={src_pool.num_layers}, dst={dst_pool.num_layers}"
            )
        if src_pool.page_bytes_per_layer != dst_pool.page_bytes_per_layer:
            raise ValueError(
                f"pool page_bytes_per_layer mismatch: src={src_pool.page_bytes_per_layer}, "
                f"dst={dst_pool.page_bytes_per_layer}"
            )

        num_layers = src_pool.num_layers
        if layer_idx is not None:
            if layer_idx < 0 or layer_idx >= num_layers:
                raise IndexError(f"layer_idx {layer_idx} out of range [0, {num_layers})")
            layer_range = range(layer_idx, layer_idx + 1)
        else:
            layer_range = range(num_layers)

        runs = _coalesce_page_runs(page_pairs)
        for s_start, d_start, rlen in runs:
            if s_start < 0 or s_start + rlen > src_pool.num_blocks:
                raise ValueError(
                    f"src page range [{s_start}, {s_start + rlen}) out of bounds [0, {src_pool.num_blocks})"
                )
            if d_start < 0 or d_start + rlen > dst_pool.num_blocks:
                raise ValueError(
                    f"dst page range [{d_start}, {d_start + rlen}) out of bounds [0, {dst_pool.num_blocks})"
                )

        loc_pair = (_pool_location(src_pool), _pool_location(dst_pool))
        if loc_pair != last_loc_pair:
            src_loc, dst_loc = loc_pair
            src_access_order = (
                _CU_MEMCPY_SRC_ACCESS_ORDER_ANY
                if src_pool.tier == PoolTier.HOST_DRAM
                else _CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
            )
            attrs.append(
                _CUmemcpyAttributes(
                    src_access_order,
                    _CUmemLocation(src_loc[0], src_loc[1]),
                    _CUmemLocation(dst_loc[0], dst_loc[1]),
                    _CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE,
                )
            )
            attr_idxs.append(len(dsts))
            last_loc_pair = loc_pair

        p_bytes = src_pool.page_bytes_per_layer
        s_base = int(src_pool.data.data_ptr())
        d_base = int(dst_pool.data.data_ptr())
        s_lstride = src_pool.layer_stride_bytes
        d_lstride = dst_pool.layer_stride_bytes
        s_off = src_pool.page_offset
        d_off = dst_pool.page_offset

        for l_idx in layer_range:
            s_layer_ptr = s_base + l_idx * s_lstride
            d_layer_ptr = d_base + l_idx * d_lstride
            for s_start, d_start, rlen in runs:
                srcs.append(s_layer_ptr + (s_start + s_off) * p_bytes)
                dsts.append(d_layer_ptr + (d_start + d_off) * p_bytes)
                sizes.append(rlen * p_bytes)

    return _submit_batch_memcpy(srcs, dsts, sizes, attrs, attr_idxs, stream)
