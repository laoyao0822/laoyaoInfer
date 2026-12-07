"""NCCL process group management and collective primitives aligned with C++ ParallelTopology."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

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
    dp_rank: int = 0
    tp_rank: int = 0
    pp_rank: int = 0
    cp_rank: int = 0
    tp_group: Optional[dist.ProcessGroup] = None
    tp_ranks: tuple[int, ...] = (0,)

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
        gathered = [torch.empty_like(tensor) for _ in range(self.tp_size)]
        dist.all_gather(gathered, tensor.contiguous(), group=self.tp_group)
        return torch.cat(gathered, dim=dim)

    def tp_broadcast(self, tensor: torch.Tensor, src_global_rank: int) -> torch.Tensor:
        if self.tp_size > 1:
            dist.broadcast(tensor, src=src_global_rank, group=self.tp_group)
        return tensor

    def destroy(self) -> None:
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
    master_addr: Optional[str] = None,
    master_port: Optional[str] = None,
) -> ParallelState:
    """Initialize CUDA device binding and DP/TP/PP/CP NCCL groups matching C++ ParallelTopology."""
    global _STATE
    if dp_size * pp_size * cp_size * tp_size != world_size:
        raise ValueError(
            f"dp({dp_size})*pp({pp_size})*cp({cp_size})*tp({tp_size}) != world_size({world_size})"
        )

    tp_rank = rank % tp_size
    rem_cp = rank // tp_size
    cp_rank = rem_cp % cp_size
    rem_pp = rem_cp // cp_size
    pp_rank = rem_pp % pp_size
    dp_rank = rem_pp // pp_size

    device_idx = rank % torch.cuda.device_count()
    torch.cuda.set_device(device_idx)

    tp_group = None
    tp_ranks = tuple(
        ((dp_rank * pp_size + pp_rank) * cp_size + cp_rank) * tp_size + t for t in range(tp_size)
    )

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
            dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        # 所有 rank 必须按完全一致的 (dp, pp, cp) 顺序创建子通信组，避免 NCCL 初始化死锁。
        for d in range(dp_size):
            for p in range(pp_size):
                for c in range(cp_size):
                    group_ranks = [((d * pp_size + p) * cp_size + c) * tp_size + t for t in range(tp_size)]
                    grp = dist.new_group(ranks=group_ranks)
                    if d == dp_rank and p == pp_rank and c == cp_rank:
                        tp_group = grp

    _STATE = ParallelState(
        rank=rank,
        world_size=world_size,
        dp_size=dp_size,
        tp_size=tp_size,
        pp_size=pp_size,
        cp_size=cp_size,
        dp_rank=dp_rank,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        cp_rank=cp_rank,
        tp_group=tp_group,
        tp_ranks=tp_ranks,
    )
    return _STATE
