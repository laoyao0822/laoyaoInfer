"""Tensor-parallel linear and embedding layers."""

from __future__ import annotations

from typing import Optional, Sequence, Union

import laoyao_ops
import torch
import torch.nn as nn
import torch.nn.functional as F

from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.layers.mxfp8_proj import Mxfp8Activation, mxfp8_linear
from laoyao_infer.weights.weight_loader import copy_sharded_weight


def _dense_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out = laoyao_ops.skinny_bf16_gemm(x, weight, residual=residual)
    if bias is not None:
        out = out + bias
    return out


class VocabParallelEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        ps = get_parallel_state()
        if num_embeddings % ps.tp_size != 0:
            raise ValueError(f"vocab_size ({num_embeddings}) must be divisible by tp_size ({ps.tp_size})")
        self.tp_rank = ps.tp_rank
        self.tp_size = ps.tp_size
        self.shard_size = num_embeddings // ps.tp_size
        self.vocab_start = self.tp_rank * self.shard_size
        self.vocab_end = self.vocab_start + self.shard_size
        self.weight = nn.Parameter(torch.empty((self.shard_size, embedding_dim), dtype=dtype, device=device), requires_grad=False)

    def load_weight(self, loaded: torch.Tensor) -> None:
        copy_sharded_weight(self.weight, loaded, shard_dim=0, tp_rank=self.tp_rank, tp_size=self.tp_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return F.embedding(input_ids, self.weight)
        mask = (input_ids >= self.vocab_start) & (input_ids < self.vocab_end)
        local_ids = torch.where(mask, input_ids - self.vocab_start, torch.zeros_like(input_ids))
        out = F.embedding(local_ids, self.weight)
        out = out * mask.unsqueeze(-1).to(out.dtype)
        return get_parallel_state().tp_all_reduce(out)


class ColumnParallelLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        dtype: torch.dtype,
        device: torch.device,
        bias: bool = False,
        gather_output: bool = False,
        *,
        shard_rank: Optional[int] = None,
        shard_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        ps = get_parallel_state()
        self.tp_rank = ps.tp_rank if shard_rank is None else shard_rank
        self.tp_size = ps.tp_size if shard_size is None else shard_size
        if out_features % self.tp_size != 0:
            raise ValueError(f"out_features ({out_features}) must be divisible by shard_size ({self.tp_size})")
        self.out_per_rank = out_features // self.tp_size
        self.gather_output = gather_output
        self.weight = nn.Parameter(torch.empty((self.out_per_rank, in_features), dtype=dtype, device=device), requires_grad=False)
        self.bias = (
            nn.Parameter(torch.empty((self.out_per_rank,), dtype=dtype, device=device), requires_grad=False)
            if bias
            else None
        )

    def load_weight(self, loaded: torch.Tensor) -> None:
        copy_sharded_weight(self.weight, loaded, shard_dim=0, tp_rank=self.tp_rank, tp_size=self.tp_size)

    def load_bias(self, loaded: torch.Tensor) -> None:
        assert self.bias is not None
        copy_sharded_weight(self.bias, loaded, shard_dim=0, tp_rank=self.tp_rank, tp_size=self.tp_size)

    def forward(self, x: Union[torch.Tensor, Mxfp8Activation]) -> torch.Tensor:
        if self.weight.dtype == torch.float8_e4m3fn:
            return mxfp8_linear(self, x)
        assert isinstance(x, torch.Tensor)
        out = _dense_bf16_linear(x, self.weight, self.bias)
        if self.gather_output and self.tp_size > 1:
            out = get_parallel_state().tp_all_gather(out, dim=-1)
        return out


class MergedColumnParallelLinear(nn.Module):
    """Fused column-parallel projections (e.g. gate+up or KDA/DSA in_proj), supporting mixed replicated sub-matrices."""

    def __init__(
        self,
        in_features: int,
        output_sizes: Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
        *,
        shard_rank: Optional[int] = None,
        shard_size: Optional[int] = None,
        replicated_indices: Sequence[int] = (),
        pad_to: int = 1,
    ) -> None:
        super().__init__()
        if pad_to < 1:
            raise ValueError(f"pad_to must be >= 1, got {pad_to}")
        ps = get_parallel_state()
        self.tp_rank = ps.tp_rank if shard_rank is None else shard_rank
        self.tp_size = ps.tp_size if shard_size is None else shard_size
        self._replicated = frozenset(replicated_indices)
        self.shard_sizes: list[int] = []
        self.offsets: list[int] = []
        off = 0
        for idx, sz in enumerate(output_sizes):
            if idx in self._replicated:
                local_sz = sz
            else:
                if sz % self.tp_size != 0:
                    raise ValueError(f"merged output size ({sz}) must be divisible by shard_size ({self.tp_size})")
                local_sz = sz // self.tp_size
            self.offsets.append(off)
            self.shard_sizes.append(local_sz)
            off += local_sz
        padded = ((off + pad_to - 1) // pad_to) * pad_to
        self.weight = nn.Parameter(torch.empty((padded, in_features), dtype=dtype, device=device), requires_grad=False)
        if padded > off:
            self.weight.data[off:].zero_()

    def load_sub_weight(self, sub_idx: int, loaded: torch.Tensor) -> None:
        dst = self.weight.narrow(0, self.offsets[sub_idx], self.shard_sizes[sub_idx])
        if sub_idx in self._replicated:
            copy_sharded_weight(dst, loaded, shard_dim=0, tp_rank=0, tp_size=1)
        else:
            copy_sharded_weight(dst, loaded, shard_dim=0, tp_rank=self.tp_rank, tp_size=self.tp_size)

    def forward(self, x: Union[torch.Tensor, Mxfp8Activation]) -> torch.Tensor:
        if self.weight.dtype == torch.float8_e4m3fn:
            return mxfp8_linear(self, x)
        assert isinstance(x, torch.Tensor)
        return _dense_bf16_linear(x, self.weight)


class QKVParallelLinear(nn.Module):
    """Fused QKV projection supporting MHA and GQA across TP ranks."""

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        total_num_heads: int,
        total_num_kv_heads: int,
        dtype: torch.dtype,
        device: torch.device,
        bias: bool = False,
    ) -> None:
        super().__init__()
        ps = get_parallel_state()
        self.tp_rank = ps.tp_rank
        self.tp_size = ps.tp_size
        self.head_dim = head_dim
        if total_num_heads % ps.tp_size != 0:
            raise ValueError(f"num_heads ({total_num_heads}) must be divisible by tp_size ({ps.tp_size})")
        self.num_heads = total_num_heads // ps.tp_size
        if total_num_kv_heads >= ps.tp_size:
            if total_num_kv_heads % ps.tp_size != 0:
                raise ValueError(f"num_kv_heads ({total_num_kv_heads}) must be divisible by tp_size ({ps.tp_size})")
            self.num_kv_heads = total_num_kv_heads // ps.tp_size
            self.kv_replicas = 1
        else:
            if ps.tp_size % total_num_kv_heads != 0:
                raise ValueError(f"tp_size ({ps.tp_size}) must be divisible by num_kv_heads ({total_num_kv_heads})")
            self.num_kv_heads = 1
            self.kv_replicas = ps.tp_size // total_num_kv_heads

        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim
        total_out = self.q_size + 2 * self.kv_size
        self.weight = nn.Parameter(torch.empty((total_out, hidden_size), dtype=dtype, device=device), requires_grad=False)
        self.bias = (
            nn.Parameter(torch.empty((total_out,), dtype=dtype, device=device), requires_grad=False) if bias else None
        )

    def _slice_for_part(self, target: torch.Tensor, part: str) -> torch.Tensor:
        if part == "q":
            return target.narrow(0, 0, self.q_size)
        if part == "k":
            return target.narrow(0, self.q_size, self.kv_size)
        if part == "v":
            return target.narrow(0, self.q_size + self.kv_size, self.kv_size)
        raise ValueError(f"unknown QKV part: {part}")

    def _load_tensor(self, dst: torch.Tensor, loaded: torch.Tensor, part: str) -> None:
        if part == "q":
            copy_sharded_weight(dst, loaded, shard_dim=0, tp_rank=self.tp_rank, tp_size=self.tp_size)
        else:
            kv_rank = self.tp_rank // self.kv_replicas
            kv_shards = self.tp_size // self.kv_replicas
            copy_sharded_weight(dst, loaded, shard_dim=0, tp_rank=kv_rank, tp_size=kv_shards)

    def load_qkv_weight(self, part: str, loaded: torch.Tensor) -> None:
        self._load_tensor(self._slice_for_part(self.weight, part), loaded, part)

    def load_qkv_bias(self, part: str, loaded: torch.Tensor) -> None:
        assert self.bias is not None
        self._load_tensor(self._slice_for_part(self.bias, part), loaded, part)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv = _dense_bf16_linear(x, self.weight, self.bias)
        return qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)


class ReplicatedLinear(nn.Module):
    """Unsharded linear projection replicated identically across TP ranks."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dtype: torch.dtype,
        device: torch.device,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), dtype=dtype, device=device), requires_grad=False
        )
        self.bias = (
            nn.Parameter(torch.empty((out_features,), dtype=dtype, device=device), requires_grad=False)
            if bias
            else None
        )

    def load_weight(self, loaded: torch.Tensor) -> None:
        copy_sharded_weight(self.weight, loaded, shard_dim=None, tp_rank=0, tp_size=1)

    def load_bias(self, loaded: torch.Tensor) -> None:
        assert self.bias is not None
        copy_sharded_weight(self.bias, loaded, shard_dim=None, tp_rank=0, tp_size=1)

    def forward(
        self, x: Union[torch.Tensor, Mxfp8Activation], residual: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.weight.dtype == torch.float8_e4m3fn:
            return mxfp8_linear(self, x, residual=residual)
        assert isinstance(x, torch.Tensor)
        return _dense_bf16_linear(x, self.weight, self.bias, residual=residual)


class RowParallelLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        dtype: torch.dtype,
        device: torch.device,
        bias: bool = False,
        reduce_results: bool = True,
        *,
        shard_rank: Optional[int] = None,
        shard_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        ps = get_parallel_state()
        self.tp_rank = ps.tp_rank if shard_rank is None else shard_rank
        self.tp_size = ps.tp_size if shard_size is None else shard_size
        if reduce_results and (shard_rank is not None or shard_size is not None) and self.tp_size != ps.tp_size:
            raise ValueError("RowParallelLinear with custom shard_size requires reduce_results=False")
        if in_features % self.tp_size != 0:
            raise ValueError(f"in_features ({in_features}) must be divisible by shard_size ({self.tp_size})")
        self.in_per_rank = in_features // self.tp_size
        self.reduce_results = reduce_results
        self.weight = nn.Parameter(torch.empty((out_features, self.in_per_rank), dtype=dtype, device=device), requires_grad=False)
        self.bias = (
            nn.Parameter(torch.empty((out_features,), dtype=dtype, device=device), requires_grad=False)
            if bias
            else None
        )

    def load_weight(self, loaded: torch.Tensor) -> None:
        copy_sharded_weight(self.weight, loaded, shard_dim=1, tp_rank=self.tp_rank, tp_size=self.tp_size)

    def load_bias(self, loaded: torch.Tensor) -> None:
        assert self.bias is not None
        copy_sharded_weight(self.bias, loaded, shard_dim=None, tp_rank=self.tp_rank, tp_size=self.tp_size)

    def forward(
        self, x: Union[torch.Tensor, Mxfp8Activation], residual: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.weight.dtype == torch.float8_e4m3fn:
            return mxfp8_linear(self, x, residual=residual)
        assert isinstance(x, torch.Tensor)
        out = _dense_bf16_linear(x, self.weight, residual=residual)
        if self.reduce_results:
            out = get_parallel_state().tp_all_reduce(out)
        if self.bias is not None:
            out = out + self.bias
        return out
