"""NCCL process group management and collective primitives aligned with C++ ParallelTopology."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

import laoyao_ops
import torch
import torch.distributed as dist


@dataclass
class ParallelState:
    rank: int = 0
    world_size: int = 1
    dp_size: int = 1
    tp_size: int = 1
    pp_size: int = 1
    cp_size: int = 1
    ep_size: int = 1
    dp_rank: int = 0
    tp_rank: int = 0
    pp_rank: int = 0
    cp_rank: int = 0
    ep_rank: int = 0
    tp_group: Optional[dist.ProcessGroup] = None
    tp_ranks: tuple[int, ...] = (0,)
    ep_group: Optional[dist.ProcessGroup] = None
    ep_ranks: tuple[int, ...] = (0,)
    ep_comm_buf: Optional[Any] = None

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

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

    def bind_ep_comm_buffer(self, comm_buf: Optional[Any]) -> None:
        self.ep_comm_buf = comm_buf

    def ep_all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.ep_size == 1:
            return tensor
        if self.ep_comm_buf is None:
            raise RuntimeError("ep_all_gather requires a bound LamportCommBuffer on ParallelState")
        return laoyao_ops.lamport_all_gather(tensor.contiguous(), self.ep_comm_buf)

    def ep_reduce_scatter(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.ep_size == 1:
            return tensor
        if self.ep_comm_buf is None:
            raise RuntimeError("ep_reduce_scatter requires a bound LamportCommBuffer on ParallelState")
        return laoyao_ops.lamport_reduce_scatter(tensor.contiguous(), self.ep_comm_buf)

    def destroy(self) -> None:
        if self.ep_comm_buf is not None:
            torch.cuda.synchronize(self.ep_comm_buf.device)
            self.ep_comm_buf = None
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
    master_addr: Optional[str] = None,
    master_port: Optional[str] = None,
) -> ParallelState:
    """Initialize CUDA device binding and DP/TP/PP/CP/EP NCCL groups matching C++ ParallelTopology."""
    global _STATE
    if dp_size * pp_size * cp_size * tp_size != world_size:
        raise ValueError(
            f"dp({dp_size})*pp({pp_size})*cp({cp_size})*tp({tp_size}) != world_size({world_size})"
        )
    if ep_size < 1:
        raise ValueError(f"ep_size must be positive, got {ep_size}")
    if ep_size > 1:
        if ep_size > 8:
            raise ValueError(f"single-node NVLink EP requires ep_size <= 8, got {ep_size}")
        if (dp_size * tp_size) % ep_size != 0 or ep_size % tp_size != 0:
            raise ValueError(
                f"ep_size ({ep_size}) must divide dp_size*tp_size ({dp_size * tp_size}) "
                f"and be divisible by tp_size ({tp_size})"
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

    tp_group = None
    tp_ranks = tuple(_rank_of(dp_rank, pp_rank, cp_rank, t) for t in range(tp_size))
    ep_group = None
    ep_rank = 0
    ep_ranks: tuple[int, ...] = (rank,)
    if ep_size > 1:
        stage_idx = dp_rank * tp_size + tp_rank
        ep_base = (stage_idx // ep_size) * ep_size
        ep_rank = stage_idx % ep_size
        ep_ranks = tuple(_rank_of((ep_base + i) // tp_size, pp_rank, cp_rank, (ep_base + i) % tp_size) for i in range(ep_size))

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
        # 所有 rank 必须按完全一致的顺序创建 TP 与 EP 子通信组，避免 NCCL 初始化死锁。
        for d in range(dp_size):
            for p in range(pp_size):
                for c in range(cp_size):
                    group_ranks = [_rank_of(d, p, c, t) for t in range(tp_size)]
                    grp = dist.new_group(ranks=group_ranks)
                    if d == dp_rank and p == pp_rank and c == cp_rank:
                        tp_group = grp
        if ep_size > 1:
            stage_size = dp_size * tp_size
            for p in range(pp_size):
                for c in range(cp_size):
                    for base in range(0, stage_size, ep_size):
                        group_ranks = [
                            _rank_of((base + i) // tp_size, p, c, (base + i) % tp_size) for i in range(ep_size)
                        ]
                        grp = dist.new_group(ranks=group_ranks)
                        if p == pp_rank and c == cp_rank and rank in group_ranks:
                            ep_group = grp

    _STATE = ParallelState(
        rank=rank,
        world_size=world_size,
        dp_size=dp_size,
        tp_size=tp_size,
        pp_size=pp_size,
        cp_size=cp_size,
        ep_size=ep_size,
        dp_rank=dp_rank,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        cp_rank=cp_rank,
        ep_rank=ep_rank,
        tp_group=tp_group,
        tp_ranks=tp_ranks,
        ep_group=ep_group,
        ep_ranks=ep_ranks,
    )
    return _STATE
