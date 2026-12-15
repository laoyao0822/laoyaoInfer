"""NCCL process group management and collective primitives aligned with C++ ParallelTopology."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Union

import laoyao_ops
import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from laoyao_infer.layers.mxfp8_proj import Mxfp8Activation

LAMPORT_DATA_STAGE_BYTES = 64 * 1024 * 1024
LAMPORT_GEMM_RS_STAGE_BYTES = 32 * 1024 * 1024
LAMPORT_META_STAGE_BYTES = 64 * 1024

DP_KDA_GEMM_RS_MIN_M = 256
DP_KDA_MXFP8_GEMM_RS_MIN_M = 192
PCP_KDA_GEMM_RS_MIN_M = 128
DP_SHARED_GEMM_RS_MIN_M = 128
DP_SHARED_GEMM_RS_MAX_CTAS = 112
PCP_WEIGHT_AG_MAX_CTAS = 24


def cuda_stream_priorities(device: torch.device) -> tuple[int, int, int]:
    """Return `(bg_prio, compute_prio, prefetch_prio)` from CUDA stream priority range (lower int = higher priority)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return (0, 0, 0)
    with torch.cuda.device(device):
        lo_prio, hi_prio = torch.cuda.Stream.priority_range()
    compute_prio = max(hi_prio, lo_prio - 1)
    prefetch_prio = max(hi_prio, compute_prio - 1)
    return (lo_prio, compute_prio, prefetch_prio)


class PingPongMcBuffer:
    """2-slot NVSwitch multicast symmetric output buffer for zero-entry-barrier 1-pass `lamport_all_gather`."""

    def __init__(self, group: dist.ProcessGroup, slot_bytes: int, device: torch.device) -> None:
        if slot_bytes <= 0:
            raise ValueError(f"PingPongMcBuffer slot_bytes must be positive, got {slot_bytes}")
        import torch.distributed._symmetric_memory as symm_mem

        aligned_slot = (slot_bytes + 255) & ~255
        total_bytes = 2 * aligned_slot + 256
        raw = symm_mem.empty((total_bytes,), dtype=torch.uint8, device=device)
        hdl = symm_mem.rendezvous(raw, group=group)
        raw_ptrs = list(hdl.buffer_ptrs)
        pad = (256 - (int(raw_ptrs[0]) & 255)) & 255
        for r, p in enumerate(raw_ptrs):
            if ((int(p) + pad) & 255) != 0:
                raise RuntimeError(f"PingPongMcBuffer peer {r} ptr {hex(int(p))} not 256B aligned")
        raw_mc = int(hdl.multicast_ptr)
        if raw_mc == 0 or ((raw_mc + pad) & 255) != 0:
            raise RuntimeError(
                f"PingPongMcBuffer requires 256B-aligned NVSwitch multicast_ptr (got {hex(raw_mc)}, pad={pad})"
            )
        self.device = device
        self.slot_bytes = aligned_slot
        self._raw = raw
        self._hdl = hdl
        self._slots: tuple[torch.Tensor, torch.Tensor] = (
            raw[pad : pad + aligned_slot],
            raw[pad + aligned_slot : pad + 2 * aligned_slot],
        )
        self._mc_ptrs: tuple[int, int] = (raw_mc + pad, raw_mc + pad + aligned_slot)
        self._idx = 0

    def next_slot(self, shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, int]:
        """Advance ping-pong slot and return `(contiguous_view, out_mc_ptr)`."""
        nbytes = math.prod(shape) * dtype.itemsize
        if nbytes > self.slot_bytes:
            raise ValueError(f"PingPongMcBuffer requested {nbytes}B exceeds slot_bytes {self.slot_bytes}B")
        i = self._idx
        self._idx = i ^ 1
        return self._slots[i][:nbytes].view(dtype).view(shape), self._mc_ptrs[i]

    @staticmethod
    def mxfp8_slot_layout(rows: int, k: int, *, swizzled: bool = True) -> tuple[int, int, tuple[int, int], int]:
        """Return `(q_bytes, sf_off, sf_shape, total_bytes)` for a 256B-aligned packed MXFP8 MC slot."""
        q_bytes = rows * k
        sf_off = (q_bytes + 255) & ~255
        if swizzled:
            sf_shape = (((rows + 127) // 128) * 128, (((k // 32) + 3) // 4) * 4)
        else:
            sf_shape = (rows, k // 32)
        return q_bytes, sf_off, sf_shape, sf_off + sf_shape[0] * sf_shape[1]

    def next_mxfp8_slot(
        self, rows: int, k: int, *, swizzled: bool = True
    ) -> tuple[torch.Tensor, int, torch.Tensor, int]:
        """Advance ping-pong slot and pack `(out_q, out_q_mc_ptr, out_sf, out_sf_mc_ptr)` with 256B alignment."""
        q_bytes, sf_off, sf_shape, total_bytes = self.mxfp8_slot_layout(rows, k, swizzled=swizzled)
        if total_bytes > self.slot_bytes:
            raise ValueError(
                f"PingPongMcBuffer MXFP8 slot needs {total_bytes}B > slot_bytes {self.slot_bytes}B"
            )
        i = self._idx
        self._idx = i ^ 1
        raw = self._slots[i]
        mc = self._mc_ptrs[i]
        out_q = raw[:q_bytes].view(torch.float8_e4m3fn).view(rows, k)
        out_sf = raw[sf_off:total_bytes].view(sf_shape)
        return out_q, mc, out_sf, mc + sf_off


@dataclass(frozen=True)
class LamportCommChannel:
    """Isolated MNNVL Lamport symmetric buffer trio for one collective group.

    - `data`: 3-stage activation AG/RS buffer (64 MiB/stage).
    - `gemm_rs`: Dedicated 2-stage MC-only `gemm_reduce_scatter` buffer (32 MiB/stage = 64 MiB),
      avoiding Direct <-> MC mode-switch barriers against `data` AG/RS.
    - `meta`: Dedicated 64 KiB/stage buffer for tiny int32 metadata AG, avoiding 1-CTA dirty-clear
      of multi-MB activation packs in `data`.
    """

    data: Any
    gemm_rs: Optional[Any] = None
    meta: Optional[Any] = None

    @property
    def gemm_rs_buf(self) -> Any:
        return self.gemm_rs if self.gemm_rs is not None else self.data

    def meta_buf(self, total_bytes: int) -> Any:
        return self.meta if (self.meta is not None and total_bytes <= self.meta.stage_bytes) else self.data


def create_lamport_comm_channel(
    group: dist.ProcessGroup,
    *,
    device: torch.device,
    data_stage_bytes: int = LAMPORT_DATA_STAGE_BYTES,
    gemm_rs_stage_bytes: int = LAMPORT_GEMM_RS_STAGE_BYTES,
    meta_stage_bytes: int = LAMPORT_META_STAGE_BYTES,
    need_gemm_rs: bool = True,
    need_meta: bool = False,
) -> LamportCommChannel:
    """Allocate isolated `data` + optional 2-stage MC `gemm_rs` + optional 64 KiB `meta` Lamport buffers."""
    data = laoyao_ops.create_lamport_comm_buffer(group, stage_bytes=data_stage_bytes, device=device)
    gemm_rs = (
        laoyao_ops.create_lamport_comm_buffer(
            group,
            stage_bytes=gemm_rs_stage_bytes,
            device=device,
            use_multicast=True,
            num_stages=2,
        )
        if (need_gemm_rs and data.use_multicast)
        else None
    )
    if gemm_rs is not None:
        # 预热 BF16 / MXFP8 GEMM-RS AOT 句柄与本卡状态，避免首次 CUDA Graph 捕获期间触发延迟初始化。
        dev_idx = device.index if device.index is not None else 0
        from laoyao_ops.api._gemm_rs import _get_aot_fn as _get_bf16_rs_aot, _get_local_state
        from laoyao_ops.api._mxfp8_gemm_rs import _get_aot_fn as _get_mx_rs_aot

        _get_local_state(gemm_rs)
        _get_bf16_rs_aot(dev_idx)
        _get_mx_rs_aot(dev_idx)
    meta = (
        laoyao_ops.create_lamport_comm_buffer(group, stage_bytes=meta_stage_bytes, device=device)
        if need_meta
        else None
    )
    return LamportCommChannel(data=data, gemm_rs=gemm_rs, meta=meta)


def _wrap_comm_channel(comm: Optional[Union[LamportCommChannel, Any]]) -> Optional[LamportCommChannel]:
    if comm is None or isinstance(comm, LamportCommChannel):
        return comm
    return LamportCommChannel(data=comm)


@dataclass
class ParallelState:
    rank: int = 0
    world_size: int = 1
    dp_size: int = 1
    tp_size: int = 1
    pp_size: int = 1
    cp_size: int = 1
    ep_size: int = 1
    kda_tp_size: int = 1
    dp_rank: int = 0
    tp_rank: int = 0
    pp_rank: int = 0
    cp_rank: int = 0
    ep_rank: int = 0
    kda_tp_rank: int = 0
    tp_group: Optional[dist.ProcessGroup] = None
    tp_ranks: tuple[int, ...] = (0,)
    cp_group: Optional[dist.ProcessGroup] = None
    cp_ranks: tuple[int, ...] = (0,)
    cp_comm_channel: Optional[LamportCommChannel] = None
    cp_mc_buf: Optional[PingPongMcBuffer] = None
    ep_group: Optional[dist.ProcessGroup] = None
    ep_ranks: tuple[int, ...] = (0,)
    ep_comm_channel: Optional[LamportCommChannel] = None
    kda_tp_group: Optional[dist.ProcessGroup] = None
    kda_tp_ranks: tuple[int, ...] = (0,)
    kda_comm_channel: Optional[LamportCommChannel] = None

    @property
    def cp_comm_buf(self) -> Optional[Any]:
        return None if self.cp_comm_channel is None else self.cp_comm_channel.data

    @property
    def ep_comm_buf(self) -> Optional[Any]:
        return None if self.ep_comm_channel is None else self.ep_comm_channel.data

    @property
    def kda_comm_buf(self) -> Optional[Any]:
        return None if self.kda_comm_channel is None else self.kda_comm_channel.data

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def kda_cross_dp(self) -> bool:
        return self.kda_tp_size > self.tp_size

    @property
    def kda_dp_windows(self) -> int:
        return max(1, self.kda_tp_size // (self.cp_size * self.tp_size))

    @property
    def lockstep_group_size(self) -> int:
        return max(self.ep_size, self.kda_tp_size if self.kda_cross_dp else 1)

    def tp_all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self.tp_group)
        return tensor

    def tp_all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self.tp_size == 1:
            return tensor
        src = tensor.contiguous()
        if dim == 0:
            out = torch.empty((self.tp_size * src.shape[0], *src.shape[1:]), dtype=src.dtype, device=src.device)
            dist.all_gather_single(out, src, group=self.tp_group)
            return out
        gathered = [torch.empty_like(src) for _ in range(self.tp_size)]
        dist.all_gather(gathered, src, group=self.tp_group)
        return torch.cat(gathered, dim=dim)

    def tp_broadcast(self, tensor: torch.Tensor, src_global_rank: int) -> torch.Tensor:
        if self.tp_size > 1:
            dist.broadcast(tensor, src=src_global_rank, group=self.tp_group)
        return tensor

    def bind_ep_comm_buffer(self, comm_buf: Optional[Union[LamportCommChannel, Any]]) -> None:
        self.ep_comm_channel = _wrap_comm_channel(comm_buf)

    def bind_kda_comm_buffer(self, comm_buf: Optional[Union[LamportCommChannel, Any]]) -> None:
        self.kda_comm_channel = _wrap_comm_channel(comm_buf)

    def bind_cp_comm_buffer(self, comm_buf: Optional[Union[LamportCommChannel, Any]]) -> None:
        self.cp_comm_channel = _wrap_comm_channel(comm_buf)

    def bind_cp_mc_buffer(self, mc_buf: Optional[PingPongMcBuffer]) -> None:
        self.cp_mc_buf = mc_buf

    @staticmethod
    def _lamport_op(
        op_fn: Any,
        tensor: torch.Tensor,
        comm_buf: Optional[Any],
        group_size: int,
        name: str,
        *,
        out: Optional[torch.Tensor] = None,
        dst_row_indices: Optional[torch.Tensor] = None,
        out_mc_ptr: Optional[int] = None,
        max_ctas: Optional[int] = None,
    ) -> torch.Tensor:
        if group_size == 1:
            if out is not None:
                out.copy_(tensor)
                return out
            return tensor
        if comm_buf is None:
            raise RuntimeError(f"{name} requires a bound LamportCommBuffer on ParallelState")
        kwargs: dict[str, Any] = {"out": out}
        if dst_row_indices is not None:
            kwargs["dst_row_indices"] = dst_row_indices
        if out_mc_ptr is not None:
            kwargs["out_mc_ptr"] = out_mc_ptr
        if max_ctas is not None:
            kwargs["max_ctas"] = max_ctas
        return op_fn(tensor.contiguous(), comm_buf, **kwargs)

    @staticmethod
    def _lamport_ag_int32(
        tensor: torch.Tensor,
        channel: Optional[LamportCommChannel],
        group_size: int,
        name: str,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """AllGather non-negative int32 metadata via dedicated 64 KiB Lamport float32 view (zero NCCL, CG safe)."""
        if tensor.dtype != torch.int32:
            raise ValueError(f"{name} expects int32 tensor, got {tensor.dtype}")
        if group_size == 1:
            if out is not None:
                out.copy_(tensor)
                return out
            return tensor
        if channel is None:
            raise RuntimeError(f"{name} requires a bound LamportCommBuffer on ParallelState")
        flat = tensor.contiguous().view(-1)
        out_shape = (group_size * tensor.shape[0], *tensor.shape[1:])
        n = flat.numel()
        if n == 0:
            return out if out is not None else torch.empty(out_shape, dtype=torch.int32, device=tensor.device)
        n_pad = (n + 3) & ~3
        comm_buf = channel.meta_buf(group_size * n_pad * 4)
        if n_pad == n:
            out_f32 = None if out is None else out.view(-1).view(torch.float32)
            gathered_f32 = laoyao_ops.lamport_all_gather(flat.view(torch.float32), comm_buf, out=out_f32)
            return gathered_f32.view(torch.int32).view(out_shape)
        padded = torch.zeros((n_pad,), dtype=torch.int32, device=tensor.device)
        padded[:n].copy_(flat)
        res = (
            laoyao_ops.lamport_all_gather(padded.view(torch.float32), comm_buf)
            .view(torch.int32)
            .view(group_size, n_pad)[:, :n]
            .reshape(out_shape)
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    def ep_all_gather(
        self,
        tensor: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        dst_row_indices: Optional[torch.Tensor] = None,
        out_mc_ptr: Optional[int] = None,
        max_ctas: Optional[int] = None,
    ) -> torch.Tensor:
        return self._lamport_op(
            laoyao_ops.lamport_all_gather,
            tensor,
            self.ep_comm_buf,
            self.ep_size,
            "ep_all_gather",
            out=out,
            dst_row_indices=dst_row_indices,
            out_mc_ptr=out_mc_ptr,
            max_ctas=max_ctas,
        )

    @staticmethod
    def _lamport_ag_mxfp8(
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        comm_buf: Any,
        group_size: int,
        name: str,
        *,
        swizzled: bool = True,
        max_ctas: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if group_size == 1:
            return x_q, x_sf
        if comm_buf is None:
            raise RuntimeError(f"{name} requires a bound LamportCommBuffer on ParallelState")
        return laoyao_ops.lamport_all_gather_mxfp8(
            x_q.contiguous(), x_sf.contiguous(), comm_buf, swizzled=swizzled, max_ctas=max_ctas
        )

    def ep_all_gather_mxfp8(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        *,
        swizzled: bool = True,
        max_ctas: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._lamport_ag_mxfp8(
            x_q, x_sf, self.ep_comm_buf, self.ep_size, "ep_all_gather_mxfp8", swizzled=swizzled, max_ctas=max_ctas
        )

    def ep_reduce_scatter(self, tensor: torch.Tensor, *, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._lamport_op(laoyao_ops.lamport_reduce_scatter, tensor, self.ep_comm_buf, self.ep_size, "ep_reduce_scatter", out=out)

    def kda_all_gather(self, tensor: torch.Tensor, *, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._lamport_op(laoyao_ops.lamport_all_gather, tensor, self.kda_comm_buf, self.kda_tp_size, "kda_all_gather", out=out)

    def kda_all_gather_mxfp8(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        *,
        swizzled: bool = True,
        max_ctas: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._lamport_ag_mxfp8(
            x_q, x_sf, self.kda_comm_buf, self.kda_tp_size, "kda_all_gather_mxfp8", swizzled=swizzled, max_ctas=max_ctas
        )

    def kda_reduce_scatter(self, tensor: torch.Tensor, *, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._lamport_op(laoyao_ops.lamport_reduce_scatter, tensor, self.kda_comm_buf, self.kda_tp_size, "kda_reduce_scatter", out=out)

    def kda_all_gather_int32(self, tensor: torch.Tensor, *, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._lamport_ag_int32(tensor, self.kda_comm_channel, self.kda_tp_size, "kda_all_gather_int32", out=out)

    @staticmethod
    def _can_gemm_rs(
        m_total: int,
        k_dim: int,
        dtype: torch.dtype,
        proj: Any,
        channel: Optional[LamportCommChannel],
        group_size: int,
        min_m: int,
    ) -> bool:
        if channel is None:
            return False
        rs_buf = channel.gemm_rs_buf
        w = proj.weight
        if not (
            group_size > 1
            and getattr(proj, "bias", None) is None
            and not getattr(proj, "reduce_results", False)
            and m_total >= min_m
            and (m_total % group_size) == 0
            and w.shape[0] >= 16
            and (w.shape[0] % 16) == 0
            and 2 * rs_buf.stage_bytes >= group_size * (((w.shape[0] * 2 + 255) // 256) * 256)
        ):
            return False
        if dtype == torch.float8_e4m3fn:
            return (
                w.dtype == torch.float8_e4m3fn
                and hasattr(proj, "weight_scale")
                and getattr(proj, "_mxfp8_orig_n", w.shape[0]) == w.shape[0]
                and k_dim >= 32
                and (k_dim % 32) == 0
            )
        return dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and k_dim >= 16 and (k_dim % 16) == 0

    @classmethod
    def _linear_reduce_scatter(
        cls,
        a: Union[torch.Tensor, Mxfp8Activation],
        proj: Any,
        channel: Optional[LamportCommChannel],
        group_size: int,
        rs_fn: Any,
        *,
        min_m: int,
        max_ctas: Optional[int] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute `proj(a)` + ReduceScatter(SUM); fuses via BF16 or MXFP8 `gemm_reduce_scatter` when `M >= min_m`."""
        if not isinstance(a, torch.Tensor):
            a_q, a_sf = a.ensure_swizzled()
            if cls._can_gemm_rs(a_q.shape[0], a_q.shape[1], a_q.dtype, proj, channel, group_size, min_m):
                assert channel is not None
                return laoyao_ops.mxfp8_gemm_reduce_scatter(
                    a_q.contiguous(), a_sf, proj.weight, proj.weight_scale, channel.gemm_rs_buf, out=out, max_ctas=max_ctas
                )
            return rs_fn(proj(a), out=out)
        if a.ndim == 2 and cls._can_gemm_rs(a.shape[0], a.shape[1], a.dtype, proj, channel, group_size, min_m):
            assert channel is not None
            return laoyao_ops.gemm_reduce_scatter(
                a.contiguous(), proj.weight.contiguous(), channel.gemm_rs_buf, out=out, max_ctas=max_ctas
            )
        return rs_fn(proj(a), out=out)

    def can_ep_linear_reduce_scatter(
        self,
        m_total: int,
        k_dim: int,
        dtype: torch.dtype,
        proj: Any,
        *,
        min_m: int = DP_SHARED_GEMM_RS_MIN_M,
    ) -> bool:
        return self._can_gemm_rs(m_total, k_dim, dtype, proj, self.ep_comm_channel, self.ep_size, min_m)

    def ep_linear_reduce_scatter(
        self,
        a: Union[torch.Tensor, Mxfp8Activation],
        proj: Any,
        *,
        min_m: int = DP_SHARED_GEMM_RS_MIN_M,
        max_ctas: Optional[int] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._linear_reduce_scatter(
            a, proj, self.ep_comm_channel, self.ep_size, self.ep_reduce_scatter, min_m=min_m, max_ctas=max_ctas, out=out
        )

    def kda_linear_reduce_scatter(
        self,
        a: Union[torch.Tensor, Mxfp8Activation],
        proj: Any,
        *,
        min_m: Optional[int] = None,
        max_ctas: Optional[int] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        eff_min_m = (
            min_m
            if min_m is not None
            else (DP_KDA_MXFP8_GEMM_RS_MIN_M if proj.weight.dtype == torch.float8_e4m3fn else DP_KDA_GEMM_RS_MIN_M)
        )
        return self._linear_reduce_scatter(
            a,
            proj,
            self.kda_comm_channel,
            self.kda_tp_size,
            self.kda_reduce_scatter,
            min_m=eff_min_m,
            max_ctas=max_ctas,
            out=out,
        )

    def cp_linear_reduce_scatter(
        self,
        a: Union[torch.Tensor, Mxfp8Activation],
        proj: Any,
        *,
        min_m: int = PCP_KDA_GEMM_RS_MIN_M,
        max_ctas: Optional[int] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._linear_reduce_scatter(
            a, proj, self.cp_comm_channel, self.cp_size, self.cp_reduce_scatter, min_m=min_m, max_ctas=max_ctas, out=out
        )

    @staticmethod
    def _is_cp_16b_aligned(tensor: torch.Tensor, *, row_aligned: bool) -> bool:
        if row_aligned:
            if tensor.ndim < 1:
                return False
            row_nbytes = math.prod(tensor.shape[1:]) * tensor.element_size()
            if row_nbytes == 0 or (row_nbytes % 16) != 0:
                return False
        elif (tensor.nbytes % 16) != 0:
            return False
        return tensor.numel() == 0 or not tensor.is_contiguous() or (tensor.data_ptr() & 15) == 0

    def _can_cp_lamport(
        self,
        tensor: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        row_aligned: bool = False,
    ) -> bool:
        return (
            self.cp_size > 1
            and self.cp_comm_buf is not None
            and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and self._is_cp_16b_aligned(tensor, row_aligned=row_aligned)
            and (out is None or (out.is_contiguous() and (out.numel() == 0 or (out.data_ptr() & 15) == 0)))
        )

    def _can_cp_direct_mc(
        self,
        tensor: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        row_aligned: bool = False,
    ) -> bool:
        """Whether 1-pass zero-entry-barrier NVSwitch MC (`out_mc_ptr`) can handle `tensor` (including binary uint8)."""
        return (
            out is None
            and self.cp_size > 1
            and self.cp_comm_buf is not None
            and self.cp_mc_buf is not None
            and self.cp_comm_buf.use_multicast
            and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.uint8)
            and self.cp_size * tensor.nbytes <= self.cp_mc_buf.slot_bytes
            and self._is_cp_16b_aligned(tensor, row_aligned=row_aligned)
        )

    def can_cp_direct_scatter(self, tensor: torch.Tensor) -> bool:
        """Whether `cp_all_gather(..., dst_row_indices=...)` can fuse Zigzag scatter in Lamport/MC AG."""
        return self._can_cp_direct_mc(tensor, row_aligned=True) or self._can_cp_lamport(tensor, row_aligned=True)

    def cp_all_gather(
        self,
        tensor: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        dst_row_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """AllGather along dim 0 across CP ranks: prefers 1-pass ping-pong NVSwitch MC, then Lamport AG, else NCCL."""
        if self.cp_size == 1:
            if dst_row_indices is not None:
                raise ValueError("cp_all_gather dst_row_indices requires cp_size > 1")
            if out is not None:
                out.copy_(tensor)
                return out
            return tensor
        src = tensor.contiguous()
        out_shape = (self.cp_size * src.shape[0], *src.shape[1:])
        if src.numel() == 0:
            return torch.empty(out_shape, dtype=src.dtype, device=src.device) if out is None else out
        row_aligned = dst_row_indices is not None
        if self._can_cp_direct_mc(src, out=out, row_aligned=row_aligned):
            assert self.cp_mc_buf is not None
            out_buf, mc_ptr = self.cp_mc_buf.next_slot(out_shape, src.dtype)
            if src.dtype == torch.uint8:
                # Path A (`out_mc_ptr != 0`) 为硬件直接多播 + 退出栅栏，无 Lamport sentinel 轮询，对任意二进制 uint8 比特安全。
                if row_aligned:
                    row_f32 = (math.prod(src.shape[1:])) // 4
                    laoyao_ops.lamport_all_gather(
                        src.view(src.shape[0], row_f32 * 4).view(torch.float32),
                        self.cp_comm_buf,
                        out=out_buf.view(out_shape[0], row_f32 * 4).view(torch.float32),
                        dst_row_indices=dst_row_indices,
                        out_mc_ptr=mc_ptr,
                    )
                else:
                    laoyao_ops.lamport_all_gather(
                        src.view(-1).view(torch.float32),
                        self.cp_comm_buf,
                        out=out_buf.view(-1).view(torch.float32),
                        out_mc_ptr=mc_ptr,
                    )
                return out_buf
            return laoyao_ops.lamport_all_gather(
                src, self.cp_comm_buf, out=out_buf, dst_row_indices=dst_row_indices, out_mc_ptr=mc_ptr
            )
        if self._can_cp_lamport(src, out=out, row_aligned=row_aligned):
            return laoyao_ops.lamport_all_gather(src, self.cp_comm_buf, out=out, dst_row_indices=dst_row_indices)
        if dst_row_indices is not None:
            raise ValueError(
                f"cp_all_gather dst_row_indices requires Lamport/MC-compatible tensor (got dtype={src.dtype}, "
                f"nbytes={src.nbytes}, cp_comm_buf={self.cp_comm_buf is not None}, cp_mc_buf={self.cp_mc_buf is not None})"
            )
        out_buf = torch.empty(out_shape, dtype=src.dtype, device=src.device) if out is None else out
        dist.all_gather_single(out_buf, src, group=self.cp_group)
        return out_buf

    def cp_all_gather_mxfp8(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        *,
        swizzled: bool = True,
        dst_row_indices: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Joint MXFP8 AllGather across CP ranks: prefers 1-pass NVSwitch MC ping-pong, else Lamport AG."""
        if self.cp_size == 1:
            if dst_row_indices is not None:
                raise ValueError("cp_all_gather_mxfp8 dst_row_indices requires cp_size > 1")
            return x_q, x_sf
        if self.cp_comm_buf is None:
            raise RuntimeError("cp_all_gather_mxfp8 requires a bound LamportCommBuffer on ParallelState")
        q_c = x_q.contiguous()
        sf_c = x_sf.contiguous()
        rows = self.cp_size * q_c.shape[0]
        k = q_c.shape[1]
        if self.cp_mc_buf is not None and self.cp_comm_buf.use_multicast:
            _, _, _, total_bytes = PingPongMcBuffer.mxfp8_slot_layout(rows, k, swizzled=swizzled)
            if total_bytes <= self.cp_mc_buf.slot_bytes:
                out_q, q_mc, out_sf, sf_mc = self.cp_mc_buf.next_mxfp8_slot(rows, k, swizzled=swizzled)
                return laoyao_ops.lamport_all_gather_mxfp8(
                    q_c,
                    sf_c,
                    self.cp_comm_buf,
                    swizzled=swizzled,
                    out_q=out_q,
                    out_sf=out_sf,
                    dst_row_indices=dst_row_indices,
                    out_q_mc_ptr=q_mc,
                    out_sf_mc_ptr=sf_mc,
                )
        return laoyao_ops.lamport_all_gather_mxfp8(
            q_c, sf_c, self.cp_comm_buf, swizzled=swizzled, dst_row_indices=dst_row_indices
        )

    def cp_reduce_scatter(self, tensor: torch.Tensor, *, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """ReduceScatter(SUM) along dim 0 across CP ranks: Lamport when 16B-aligned float, NCCL otherwise."""
        if self.cp_size == 1:
            if out is not None:
                out.copy_(tensor)
                return out
            return tensor
        src = tensor.contiguous()
        shard_nbytes = src.nbytes // self.cp_size
        use_lamport = (
            self.cp_comm_buf is not None
            and src.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and (src.shape[0] % self.cp_size) == 0
            and (shard_nbytes % 16) == 0
            and (src.numel() == 0 or (src.data_ptr() & 15) == 0)
            and (out is None or (out.is_contiguous() and (out.numel() == 0 or (out.data_ptr() & 15) == 0)))
        )
        if use_lamport:
            return laoyao_ops.lamport_reduce_scatter(src, self.cp_comm_buf, out=out)
        out_shape = (src.shape[0] // self.cp_size, *src.shape[1:])
        out_buf = torch.empty(out_shape, dtype=src.dtype, device=src.device) if out is None else out
        if src.numel() > 0:
            dist.reduce_scatter_tensor(out_buf, src, op=dist.ReduceOp.SUM, group=self.cp_group)
        return out_buf

    def ep_token_slice(
        self,
        t_dp: int,
        t_ep: int,
        is_dummy: bool,
        ctx_is_padding: Optional[torch.Tensor],
        device: torch.device,
    ) -> tuple[int, int, int, int, Optional[torch.Tensor]]:
        """Compute this rank's TP token slice `(chunk_len, lo, hi, valid_len, is_padding)` aligned to `t_ep`."""
        if self.tp_size > 1:
            chunk_len = (t_dp + self.tp_size - 1) // self.tp_size
            lo = min(self.tp_rank * chunk_len, t_dp)
            hi = min(lo + chunk_len, t_dp)
        else:
            chunk_len, lo, hi = t_dp, 0, t_dp

        valid_len = (hi - lo) if ctx_is_padding is not None else (0 if is_dummy else (hi - lo))
        if valid_len == t_ep:
            is_padding: Optional[torch.Tensor] = (
                None if ctx_is_padding is None else ctx_is_padding[lo:hi].contiguous()
            )
        elif ctx_is_padding is not None:
            # CUDA Graph 路径：切片边界完全静态，真实/Dummy/尾部由 ctx_is_padding 统一驱动。
            is_padding = torch.ones((t_ep,), dtype=torch.bool, device=device)
            if valid_len > 0:
                is_padding[:valid_len].copy_(ctx_is_padding[lo:hi])
        elif valid_len > 0:
            is_padding = torch.arange(t_ep, device=device) >= valid_len
        else:
            is_padding = torch.ones((t_ep,), dtype=torch.bool, device=device)
        return chunk_len, lo, hi, valid_len, is_padding

    def destroy(self) -> None:
        bufs = [b for b in (self.ep_comm_buf, self.kda_comm_buf, self.cp_comm_buf, self.cp_mc_buf) if b is not None]
        if bufs:
            torch.cuda.synchronize(bufs[0].device)
        self.cp_mc_buf = None
        self.ep_comm_channel = None
        self.kda_comm_channel = None
        self.cp_comm_channel = None
        if self.is_distributed and dist.is_initialized():
            dist.destroy_process_group()


_STATE = ParallelState()


def get_parallel_state() -> ParallelState:
    return _STATE


def init_parallel_state(
    rank: int,
    world_size: int,
    tp_size: int = 1,
    pp_size: int = 1,
    cp_size: int = 1,
    dp_size: int = 1,
    ep_size: int = 1,
    kda_tp_size: int = 0,
    master_addr: Optional[str] = None,
    master_port: Optional[str] = None,
) -> ParallelState:
    """Initialize CUDA device binding and DP/TP/PP/CP/EP/KDA-TP NCCL groups matching C++ ParallelTopology."""
    global _STATE
    if dp_size * pp_size * cp_size * tp_size != world_size:
        raise ValueError(
            f"dp({dp_size})*pp({pp_size})*cp({cp_size})*tp({tp_size}) != world_size({world_size})"
        )
    if ep_size < 1:
        raise ValueError(f"ep_size must be positive, got {ep_size}")
    if cp_size < 1:
        raise ValueError(f"cp_size must be positive, got {cp_size}")
    if cp_size > 8:
        raise ValueError(f"single-node NVLink CP requires cp_size <= 8, got {cp_size}")
    if kda_tp_size < 0:
        raise ValueError(f"kda_tp_size must be non-negative, got {kda_tp_size}")
    cp_tp = cp_size * tp_size
    stage_size = dp_size * cp_tp
    if ep_size > 1:
        if ep_size > 8:
            raise ValueError(f"single-node NVLink EP requires ep_size <= 8, got {ep_size}")
        if stage_size % ep_size != 0 or ep_size % tp_size != 0:
            raise ValueError(
                f"ep_size ({ep_size}) must divide dp_size*cp_size*tp_size ({stage_size}) "
                f"and be divisible by tp_size ({tp_size})"
            )

    resolved_kda_tp = kda_tp_size if kda_tp_size > 0 else max(tp_size, ep_size, cp_tp)
    if resolved_kda_tp < tp_size or (resolved_kda_tp % tp_size) != 0 or (stage_size % resolved_kda_tp) != 0:
        raise ValueError(
            f"kda_tp_size ({resolved_kda_tp}) must be divisible by tp_size ({tp_size}) "
            f"and divide dp_size*cp_size*tp_size ({stage_size})"
        )
    if resolved_kda_tp > tp_size:
        if resolved_kda_tp > 8 or (resolved_kda_tp % 2) != 0:
            raise ValueError(f"cross-rank kda_tp_size must be in {{2, 4, 6, 8}}, got {resolved_kda_tp}")
        if ep_size > 1 and (ep_size % resolved_kda_tp) != 0 and (resolved_kda_tp % ep_size) != 0:
            raise ValueError(
                f"kda_tp_size ({resolved_kda_tp}) and ep_size ({ep_size}) must be mutually divisible"
            )

    tp_rank = rank % tp_size
    rem_cp = rank // tp_size
    cp_rank = rem_cp % cp_size
    rem_pp = rem_cp // cp_size
    pp_rank = rem_pp % pp_size
    dp_rank = rem_pp // pp_size

    device_idx = rank % torch.cuda.device_count()
    torch.cuda.set_device(device_idx)

    def _rank_of(d: int, p: int, c: int, t: int) -> int:
        return ((d * pp_size + p) * cp_size + c) * tp_size + t

    def _stage_rank(p: int, idx: int) -> int:
        d = idx // cp_tp
        rem = idx % cp_tp
        return _rank_of(d, p, rem // tp_size, rem % tp_size)

    stage_idx = (dp_rank * cp_size + cp_rank) * tp_size + tp_rank
    tp_group = None
    tp_ranks = tuple(_rank_of(dp_rank, pp_rank, cp_rank, t) for t in range(tp_size))

    cp_group = None
    cp_ranks = tuple(_rank_of(dp_rank, pp_rank, c, tp_rank) for c in range(cp_size))

    ep_group = None
    ep_rank = 0
    ep_ranks: tuple[int, ...] = (rank,)
    if ep_size > 1:
        ep_base = (stage_idx // ep_size) * ep_size
        ep_rank = stage_idx % ep_size
        ep_ranks = tuple(_stage_rank(pp_rank, ep_base + i) for i in range(ep_size))

    kda_tp_group = None
    kda_tp_rank = stage_idx % resolved_kda_tp
    kda_base = (stage_idx // resolved_kda_tp) * resolved_kda_tp
    kda_tp_ranks = tuple(_stage_rank(pp_rank, kda_base + i) for i in range(resolved_kda_tp))

    if world_size > 1:
        if master_addr is not None:
            os.environ["MASTER_ADDR"] = master_addr
        else:
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        if master_port is not None:
            os.environ["MASTER_PORT"] = master_port
        else:
            os.environ.setdefault("MASTER_PORT", "29500")
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                rank=rank,
                world_size=world_size,
                device_id=torch.device("cuda", device_idx),
            )

        # 所有 rank 必须按完全一致的顺序创建 TP / CP / EP / KDA-TP 子通信组，避免 NCCL 初始化死锁。
        def _new_stage_subgroups(group_size: int) -> Optional[dist.ProcessGroup]:
            mine: Optional[dist.ProcessGroup] = None
            for p in range(pp_size):
                for base in range(0, stage_size, group_size):
                    group_ranks = [_stage_rank(p, base + i) for i in range(group_size)]
                    grp = dist.new_group(ranks=group_ranks)
                    if p == pp_rank and rank in group_ranks:
                        mine = grp
            return mine

        tp_group = _new_stage_subgroups(tp_size)
        if cp_size > 1:
            for d in range(dp_size):
                for p in range(pp_size):
                    for t in range(tp_size):
                        group_ranks = [_rank_of(d, p, c, t) for c in range(cp_size)]
                        grp = dist.new_group(ranks=group_ranks)
                        if d == dp_rank and p == pp_rank and t == tp_rank:
                            cp_group = grp
        if ep_size > 1:
            if cp_size > 1 and tp_size == 1 and ep_size == cp_size:
                ep_group = cp_group
            else:
                ep_group = _new_stage_subgroups(ep_size)
        if resolved_kda_tp == tp_size:
            kda_tp_group = tp_group
        elif cp_size > 1 and tp_size == 1 and resolved_kda_tp == cp_size:
            kda_tp_group = cp_group
        elif resolved_kda_tp == ep_size:
            kda_tp_group = ep_group
        else:
            kda_tp_group = _new_stage_subgroups(resolved_kda_tp)

    _STATE = ParallelState(
        rank=rank,
        world_size=world_size,
        dp_size=dp_size,
        tp_size=tp_size,
        pp_size=pp_size,
        cp_size=cp_size,
        ep_size=ep_size,
        kda_tp_size=resolved_kda_tp,
        dp_rank=dp_rank,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        cp_rank=cp_rank,
        ep_rank=ep_rank,
        kda_tp_rank=kda_tp_rank,
        tp_group=tp_group,
        tp_ranks=tp_ranks,
        cp_group=cp_group,
        cp_ranks=cp_ranks,
        ep_group=ep_group,
        ep_ranks=ep_ranks,
        kda_tp_group=kda_tp_group,
        kda_tp_ranks=kda_tp_ranks,
    )
    return _STATE
