"""Kimi Delta Attention (KDA) layer and SM103 AOT backend with unified zero-copy state pool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import laoyao_ops
import torch
import torch.nn as nn

from laoyao_infer.attention.base import AttentionBackend, AttentionLayerBase, LinearStateTableMixin
from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.ipc.wire_codec import CacheGroupKind, CacheGroupSpec, GroupSlotDelta
from laoyao_infer.kv_pool.pool_store import PhysicalKVPool
from laoyao_infer.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from laoyao_infer.layers.norm import FusedRMSNormGated
from laoyao_infer.weights.weight_loader import copy_sharded_weight
from laoyao_infer.worker.forward_context import StepBatch, get_forward_context

_KDA_HEAD_DIM = 128
_KDA_CONV_WIDTH = 4
_KDA_CONV_STATE_LEN = _KDA_CONV_WIDTH - 1


@dataclass
class KdaMetadata:
    in_state_indices: torch.Tensor   # int32 [B], physical slot (0 = sink/no init)
    out_state_indices: torch.Tensor  # int32 [B], physical slot (0 = skip write)
    has_initial_state: torch.Tensor  # bool [B]
    cu_seqlens_q: torch.Tensor       # int32 [B + 1]
    is_decode: bool
    checkpoint_offsets: Optional[torch.Tensor] = None        # int32 [B], 1-based offset from chunk start (0 = skip)
    checkpoint_state_indices: Optional[torch.Tensor] = None  # int32 [B], physical slot (0 = skip)


class KdaAttention(AttentionLayerBase):
    """Kimi-K3.1 KDA linear attention layer delegating state pool & SM103 kernels to KdaBackend."""

    def __init__(
        self,
        layer_id: int,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        conv_kernel_size: int = 4,
        gate_lower_bound: Optional[float] = -5.0,
        use_full_rank_gate: bool = True,
        rms_norm_eps: float = 1e-5,
        checkpoint_interval: int = 16,
    ) -> None:
        super().__init__(layer_id)
        if head_dim != _KDA_HEAD_DIM:
            raise ValueError(f"KdaAttention requires head_dim={_KDA_HEAD_DIM}, got {head_dim}")
        if conv_kernel_size != _KDA_CONV_WIDTH:
            raise ValueError(f"KdaAttention requires conv_kernel_size={_KDA_CONV_WIDTH}, got {conv_kernel_size}")
        if not use_full_rank_gate:
            raise ValueError("KdaAttention only supports use_full_rank_gate=True (Kimi K3.1 Pro)")

        ps = get_parallel_state()
        if num_heads % ps.tp_size != 0:
            raise ValueError(f"KDA num_heads ({num_heads}) must be divisible by tp_size ({ps.tp_size})")

        self.tp_rank = ps.tp_rank
        self.tp_size = ps.tp_size
        self.num_heads = num_heads
        self.local_num_heads = num_heads // ps.tp_size
        self.head_dim = head_dim
        self.d_proj = num_heads * head_dim
        self.local_d_proj = self.local_num_heads * head_dim
        self.gate_lower_bound = gate_lower_bound
        self.rms_norm_eps = float(rms_norm_eps)
        self.checkpoint_interval = checkpoint_interval

        self.qkv_proj = MergedColumnParallelLinear(
            hidden_size, (self.d_proj, self.d_proj, self.d_proj), dtype, device
        )
        self.g_proj = ColumnParallelLinear(hidden_size, self.d_proj, dtype, device, bias=False)
        self.b_proj = ColumnParallelLinear(hidden_size, num_heads, dtype, device, bias=False)
        self.f_a_proj = ReplicatedLinear(hidden_size, head_dim, dtype, device, bias=False)
        self.f_b_proj = ColumnParallelLinear(head_dim, self.d_proj, dtype, device, bias=False)
        self.o_proj = RowParallelLinear(self.d_proj, hidden_size, dtype, device, bias=False)

        self.conv_weight = nn.Parameter(
            torch.empty((3 * self.local_d_proj, _KDA_CONV_WIDTH), dtype=torch.float32, device=device),
            requires_grad=False,
        )
        self.a_log = nn.Parameter(
            torch.empty((self.local_num_heads,), dtype=torch.float32, device=device), requires_grad=False
        )
        self.dt_bias = nn.Parameter(
            torch.empty((self.local_num_heads, head_dim), dtype=torch.float32, device=device), requires_grad=False
        )
        self.o_norm = FusedRMSNormGated(head_dim, rms_norm_eps, device, weight_dtype=torch.float32, activation="sigmoid")

    def load_conv_weight(self, part: str, loaded: torch.Tensor) -> None:
        part_idx = {"q": 0, "k": 1, "v": 2}.get(part)
        if part_idx is None:
            raise ValueError(f"unknown KDA conv part: {part!r}")
        w = loaded.squeeze(1) if loaded.ndim == 3 and loaded.shape[1] == 1 else loaded
        dst = self.conv_weight.narrow(0, part_idx * self.local_d_proj, self.local_d_proj)
        copy_sharded_weight(dst, w, shard_dim=0, tp_rank=self.tp_rank, tp_size=self.tp_size)

    def load_a_log(self, loaded: torch.Tensor) -> None:
        w = loaded.view(loaded.shape[2]) if loaded.ndim == 4 else loaded
        if w.ndim != 1 or w.shape[0] < self.num_heads:
            raise ValueError(f"KDA A_log shape mismatch: expected 1D >= {self.num_heads}, got {tuple(loaded.shape)}")
        if w.shape[0] > self.num_heads:
            # Real Kimi-K3.1-Pro checkpoints zero-pad A_log from [96] to [128].
            if torch.any(w[self.num_heads :] != 0):
                raise ValueError(f"KDA A_log has non-zero entries beyond num_heads={self.num_heads}")
            w = w[: self.num_heads]
        copy_sharded_weight(self.a_log, w, shard_dim=0, tp_rank=self.tp_rank, tp_size=self.tp_size)

    def load_dt_bias(self, loaded: torch.Tensor) -> None:
        w = loaded.view(self.num_heads, self.head_dim) if loaded.ndim == 1 else loaded
        copy_sharded_weight(self.dt_bias, w, shard_dim=0, tp_rank=self.tp_rank, tp_size=self.tp_size)

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.LINEAR_STATE, window_tokens=0, checkpoint_interval=self.checkpoint_interval)

    def backend_key(self) -> tuple[Any, ...]:
        return (KdaBackend, self.local_num_heads, self.head_dim, self.checkpoint_interval)

    def create_backend(
        self, layers: Sequence[AttentionLayerBase], dtype: torch.dtype, device: torch.device
    ) -> KdaBackend:
        return KdaBackend(
            num_layers=len(layers),
            local_num_heads=self.local_num_heads,
            checkpoint_interval=self.checkpoint_interval,
            device=device,
        )

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        del positions
        qkv = self.qkv_proj(hidden_states)
        o_gate = self.g_proj(hidden_states)
        raw_beta = self.b_proj(hidden_states)
        f_a = self.f_a_proj(hidden_states)

        ctx = get_forward_context()
        if ctx.is_profile:
            return self.o_proj(torch.empty_like(o_gate))

        backend = ctx.attn_backends[self.local_group_id]
        meta = ctx.attn_metadata[self.local_group_id]
        attn_out = backend.forward(qkv, raw_beta, f_a, o_gate, self, meta)
        return self.o_proj(attn_out)


class KdaBackend(AttentionBackend, LinearStateTableMixin):
    """Packs `[ssm_state (FP32) | conv_state (BF16 SD)]` per slot as zero-copy views in PhysicalKVPool."""

    def __init__(
        self,
        num_layers: int,
        local_num_heads: int,
        checkpoint_interval: int,
        device: torch.device,
    ) -> None:
        self._num_layers = num_layers
        self.local_num_heads = local_num_heads
        self.local_d_proj = local_num_heads * _KDA_HEAD_DIM
        self.checkpoint_interval = checkpoint_interval
        self.device = device

        self._ssm_bytes = local_num_heads * _KDA_HEAD_DIM * _KDA_HEAD_DIM * 4
        self._conv_bytes = _KDA_CONV_STATE_LEN * 3 * self.local_d_proj * 2
        self._slot_bytes = self._ssm_bytes + self._conv_bytes

        self.ssm_states: list[torch.Tensor] = []
        self.conv_states: list[torch.Tensor] = []

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.LINEAR_STATE, window_tokens=0, checkpoint_interval=self.checkpoint_interval)

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def page_bytes_per_layer(self, page_size: int) -> int:
        del page_size
        return self._slot_bytes

    def init_pool(self, hbm_pool: PhysicalKVPool, page_size: int, max_reqs: int, max_model_len: int) -> None:
        del page_size, max_model_len
        self._init_state_table(max_reqs, self.device)
        ssm_end = self._ssm_bytes
        conv_end = ssm_end + self._conv_bytes
        self.ssm_states = []
        self.conv_states = []
        for l_idx in range(self._num_layers):
            raw = hbm_pool.layer_tensor(l_idx)  # [B+1, _slot_bytes] uint8
            ssm = raw[:, :ssm_end].view(torch.float32).unflatten(1, (self.local_num_heads, _KDA_HEAD_DIM, _KDA_HEAD_DIM))
            conv = raw[:, ssm_end:conv_end].view(torch.bfloat16).unflatten(1, (_KDA_CONV_STATE_LEN, 3 * self.local_d_proj))
            self.ssm_states.append(ssm)
            self.conv_states.append(conv)

    def release_pool(self) -> None:
        self.ssm_states = []
        self.conv_states = []

    def free_slots(self, freed_slots: list[int]) -> None:
        self._free_state_slots(freed_slots)

    def apply_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        self._apply_linear_deltas(deltas)

    def prepare_metadata(self, batch: StepBatch) -> KdaMetadata:
        in_idx, out_idx, has_init = self._gather_state_indices(batch)
        ckpt_offs, ckpt_slots = (
            (None, None) if batch.is_decode else self._take_step_checkpoints(batch.req_slots.long())
        )
        return KdaMetadata(
            in_state_indices=in_idx,
            out_state_indices=out_idx,
            has_initial_state=has_init,
            cu_seqlens_q=batch.cu_seqlens_q,
            is_decode=batch.is_decode,
            checkpoint_offsets=ckpt_offs,
            checkpoint_state_indices=ckpt_slots,
        )

    def init_cuda_graph_state(self, max_bs: int) -> None:
        self._cg_in_state = torch.zeros((max_bs,), dtype=torch.int32, device=self.device)
        self._cg_out_state = torch.zeros((max_bs,), dtype=torch.int32, device=self.device)
        self._cg_has_init = torch.zeros((max_bs,), dtype=torch.bool, device=self.device)

    def prepare_metadata_for_capture(self, bs: int, static_batch: StepBatch) -> KdaMetadata:
        # 槽 0 哨兵：kda_fused_decode 核内见 out_state_indices <= 0 时跳过状态读写并输出 0。
        self._cg_in_state[:bs].zero_()
        self._cg_out_state[:bs].zero_()
        self._cg_has_init[:bs].zero_()
        return KdaMetadata(
            in_state_indices=self._cg_in_state[:bs],
            out_state_indices=self._cg_out_state[:bs],
            has_initial_state=self._cg_has_init[:bs],
            cu_seqlens_q=static_batch.cu_seqlens_q,
            is_decode=True,
        )

    def prepare_metadata_for_replay(self, bs: int, raw_bs: int, step_batch: Optional[StepBatch]) -> None:
        if raw_bs > 0:
            assert step_batch is not None
            req_slots = step_batch.req_slots.long()
            out_dst = self._cg_out_state[:raw_bs]
            torch.index_select(self.working_slot, 0, req_slots, out=out_dst)
            restore = self.restore_from.index_select(0, req_slots)
            in_idx = torch.where(restore > 0, restore, out_dst)
            has_init = ((restore > 0) | (step_batch.positions > 0)) & (in_idx > 0)
            self._cg_in_state[:raw_bs].copy_(in_idx)
            self._cg_has_init[:raw_bs].copy_(has_init)
        if raw_bs < bs:
            self._cg_in_state[raw_bs:bs].zero_()
            self._cg_out_state[raw_bs:bs].zero_()
            self._cg_has_init[raw_bs:bs].zero_()

    def forward(  # type: ignore[override]
        self,
        qkv: torch.Tensor,
        raw_beta: torch.Tensor,
        f_a: torch.Tensor,
        o_gate: torch.Tensor,
        layer: KdaAttention,
        meta: KdaMetadata,
    ) -> torch.Tensor:
        ssm_state = self.ssm_states[layer.local_layer_idx]
        conv_state = self.conv_states[layer.local_layer_idx]
        num_tokens = qkv.shape[0]

        if meta.is_decode:
            out = laoyao_ops.kda_fused_decode(
                qkv,
                raw_beta,
                o_gate,
                layer.conv_weight,
                layer.a_log,
                layer.dt_bias,
                layer.o_norm.weight,
                conv_state,
                ssm_state,
                meta.out_state_indices,
                f_a=f_a,
                f_b_weight=layer.f_b_proj.weight,
                in_state_indices=meta.in_state_indices,
                has_initial_state=meta.has_initial_state,
                lower_bound=layer.gate_lower_bound,
                norm_eps=layer.rms_norm_eps,
                conv_layout="SD",
            )
            return out.reshape(num_tokens, layer.local_d_proj)

        q, k, v = laoyao_ops.kda_causal_conv1d_prefill(
            qkv,
            layer.conv_weight,
            conv_state,
            meta.cu_seqlens_q,
            meta.out_state_indices,
            in_state_indices=meta.in_state_indices,
            has_initial_state=meta.has_initial_state,
            activation="silu",
            conv_layout="SD",
            checkpoint_offsets=meta.checkpoint_offsets,
            checkpoint_state_indices=meta.checkpoint_state_indices,
        )
        raw_g = layer.f_b_proj(f_a).view(num_tokens, layer.local_num_heads, _KDA_HEAD_DIM)
        core_out = laoyao_ops.kda_chunk_prefill(
            q.view(num_tokens, layer.local_num_heads, _KDA_HEAD_DIM),
            k.view(num_tokens, layer.local_num_heads, _KDA_HEAD_DIM),
            v.view(num_tokens, layer.local_num_heads, _KDA_HEAD_DIM),
            raw_g,
            raw_beta,
            layer.a_log,
            layer.dt_bias,
            ssm_state,
            meta.cu_seqlens_q,
            meta.out_state_indices,
            in_state_indices=meta.in_state_indices,
            has_initial_state=meta.has_initial_state,
            lower_bound=layer.gate_lower_bound,
            checkpoint_offsets=meta.checkpoint_offsets,
            checkpoint_state_indices=meta.checkpoint_state_indices,
        )
        gated = layer.o_norm(core_out, o_gate.view(num_tokens, layer.local_num_heads, _KDA_HEAD_DIM))
        return gated.reshape(num_tokens, layer.local_d_proj)
