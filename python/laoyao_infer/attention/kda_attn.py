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
    record_rows: Optional[torch.Tensor] = None               # int32 [B], RecoverSSM record rows (MTP decode only)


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

        # 单次合并投影 [q | k | v | g | f_a(replicated) | b]，16 元素对齐以零拷贝喂给 KDA 与 fused_rmsnorm_gated。
        self.in_proj = MergedColumnParallelLinear(
            hidden_size,
            (self.d_proj, self.d_proj, self.d_proj, self.d_proj, head_dim, num_heads),
            dtype,
            device,
            replicated_indices=(4,),
            pad_to=16,
        )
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
        del dtype
        kda_layers = [layer for layer in layers if isinstance(layer, KdaAttention)]
        if len(kda_layers) != len(layers):
            raise TypeError("KdaAttention.create_backend expects only KdaAttention layers")
        return KdaBackend(
            layers=kda_layers,
            local_num_heads=self.local_num_heads,
            checkpoint_interval=self.checkpoint_interval,
            gate_lower_bound=self.gate_lower_bound,
            device=device,
        )

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        del positions
        in_out = self.in_proj(hidden_states)
        d3 = 3 * self.local_d_proj
        d4 = 4 * self.local_d_proj
        qkv = in_out[:, :d3]
        o_gate = in_out[:, d3:d4]
        f_a = in_out[:, d4 : d4 + self.head_dim]
        raw_beta = in_out[:, d4 + self.head_dim : d4 + self.head_dim + self.local_num_heads]

        ctx = get_forward_context()
        if ctx.is_profile:
            return self.o_proj(
                torch.empty((hidden_states.shape[0], self.local_d_proj), dtype=in_out.dtype, device=in_out.device)
            )
        ctx.wait_layer_ready(self.local_group_id, self.local_layer_idx)

        backend = ctx.attn_backends[self.local_group_id]
        meta = ctx.attn_metadata[self.local_group_id]
        attn_out = backend.forward(qkv, raw_beta, f_a, o_gate, self, meta)
        return self.o_proj(attn_out)


class KdaBackend(AttentionBackend, LinearStateTableMixin):
    """Packs `[ssm_state (FP32) | conv_state (BF16 SD)]` per slot as zero-copy views in PhysicalKVPool."""

    def __init__(
        self,
        layers: Sequence[KdaAttention],
        local_num_heads: int,
        checkpoint_interval: int,
        device: torch.device,
        *,
        gate_lower_bound: Optional[float] = -5.0,
    ) -> None:
        self._layers = list(layers)
        self._num_layers = len(self._layers)
        self.local_num_heads = local_num_heads
        self.local_d_proj = local_num_heads * _KDA_HEAD_DIM
        self.checkpoint_interval = checkpoint_interval
        self.gate_lower_bound = gate_lower_bound
        self.device = device

        self.max_decode_q = 1
        self._conv_state_len = _KDA_CONV_STATE_LEN
        self._ssm_bytes = local_num_heads * _KDA_HEAD_DIM * _KDA_HEAD_DIM * 4
        self._conv_bytes = self._conv_state_len * 3 * self.local_d_proj * 2
        self._slot_bytes = self._ssm_bytes + self._conv_bytes

        self.ssm_states: list[torch.Tensor] = []
        self.conv_states: list[torch.Tensor] = []
        self.correction_caches: list[torch.Tensor] = []
        self.key_gate_caches: list[torch.Tensor] = []
        self._commit_table: Optional[laoyao_ops.KdaRecoverSsmCommitTable] = None
        self._state_copy_table: Optional[laoyao_ops.KdaStateCopyTable] = None
        self._commit_record_rows: Optional[torch.Tensor] = None

    def configure_speculative(self, max_decode_q: int) -> None:
        """Expand conv_state length to `max_Q + 2` for RecoverSSM verify (call before probe_worker_spec)."""
        if max_decode_q < 1 or max_decode_q > 8:
            raise ValueError(f"KdaBackend max_decode_q must be in [1, 8], got {max_decode_q}")
        if self.ssm_states:
            raise RuntimeError("configure_speculative must be called before init_pool")
        self.max_decode_q = max_decode_q
        self._conv_state_len = max_decode_q + 2 if max_decode_q > 1 else _KDA_CONV_STATE_LEN
        self._conv_bytes = self._conv_state_len * 3 * self.local_d_proj * 2
        self._slot_bytes = self._ssm_bytes + self._conv_bytes

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.LINEAR_STATE, window_tokens=0, checkpoint_interval=self.checkpoint_interval)

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def page_bytes_per_layer(self, page_size: int) -> int:
        del page_size
        return self._slot_bytes

    def profile_workspace_bytes(self, max_decode_bs: int, max_model_len: int, page_size: int) -> int:
        del max_model_len, page_size
        if self.max_decode_q <= 1 or max_decode_bs <= 0:
            return 0
        # correction_cache (FP32, 128) + key_gate_cache (BF16, 256) = 1024 B per (layer, req, head, q).
        return self._num_layers * max_decode_bs * self.local_num_heads * self.max_decode_q * 1024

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
            conv = raw[:, ssm_end:conv_end].view(torch.bfloat16).unflatten(
                1, (self._conv_state_len, 3 * self.local_d_proj)
            )
            self.ssm_states.append(ssm)
            self.conv_states.append(conv)

        if self.max_decode_q > 1:
            self.correction_caches = [
                torch.empty(
                    (max_reqs, self.local_num_heads, self.max_decode_q, _KDA_HEAD_DIM),
                    dtype=torch.float32,
                    device=self.device,
                )
                for _ in range(self._num_layers)
            ]
            self.key_gate_caches = [
                torch.empty(
                    (max_reqs, self.local_num_heads, self.max_decode_q, 2 * _KDA_HEAD_DIM),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                for _ in range(self._num_layers)
            ]
            self._commit_table = laoyao_ops.pack_kda_recoverssm_commit_table(
                self.conv_states,
                self.ssm_states,
                self.correction_caches,
                self.key_gate_caches,
                [layer.a_log for layer in self._layers],
                [layer.dt_bias for layer in self._layers],
                conv_layout="SD",
            )
            self._state_copy_table = laoyao_ops.pack_kda_state_copy_table(self.ssm_states + self.conv_states)
            self._commit_record_rows = torch.arange(max_reqs, dtype=torch.int32, device=self.device)

    def release_pool(self) -> None:
        self._commit_table = None
        self._state_copy_table = None
        self._commit_record_rows = None
        self.correction_caches = []
        self.key_gate_caches = []
        self.ssm_states = []
        self.conv_states = []

    def free_slots(self, freed_slots: list[int]) -> None:
        self._free_state_slots(freed_slots)

    def apply_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        self._apply_linear_deltas(deltas)

    def _ensure_decode_restored(self, req_slots_cpu: Sequence[int]) -> None:
        """Pure-Decode prefix-hit COW: copy shared restore_from -> working_slot once before in-place verify."""
        if not self._pending_restore_slots:
            return
        to_copy = [s for s in req_slots_cpu if s in self._pending_restore_slots]
        if not to_copy:
            return
        assert self._state_copy_table is not None
        idx = torch.tensor(to_copy, dtype=torch.long, device=self.device)
        src = self.restore_from.index_select(0, idx).contiguous()
        dst = self.working_slot.index_select(0, idx).contiguous()
        laoyao_ops.kda_state_copy(src, dst, table=self._state_copy_table)
        self.restore_from.index_fill_(0, idx, 0)
        for s in to_copy:
            self._pending_restore_slots.discard(s)

    def prepare_metadata(self, batch: StepBatch) -> KdaMetadata:
        if batch.is_decode and self.max_decode_q > 1:
            assert self._commit_record_rows is not None
            self._ensure_decode_restored(batch.req_slots_cpu)
            req_slots = batch.req_slots.long()
            out_idx = self.working_slot.index_select(0, req_slots).contiguous()
            bs = req_slots.shape[0]
            return KdaMetadata(
                in_state_indices=out_idx,
                out_state_indices=out_idx,
                has_initial_state=out_idx > 0,
                cu_seqlens_q=batch.cu_seqlens_q,
                is_decode=True,
                record_rows=self._commit_record_rows[:bs],
            )

        in_idx, out_idx, has_init = self._gather_state_indices(batch)
        if batch.is_decode:
            ckpt_offs, ckpt_slots = None, None
        else:
            seq_start_pos = batch.positions.index_select(0, batch.cu_seqlens_q[:-1].long())
            q_lens = batch.cu_seqlens_q[1:] - batch.cu_seqlens_q[:-1]
            ckpt_offs, ckpt_slots = self._prefill_step_checkpoints(batch.req_slots.long(), seq_start_pos, q_lens)
        return KdaMetadata(
            in_state_indices=in_idx,
            out_state_indices=out_idx,
            has_initial_state=has_init,
            cu_seqlens_q=batch.cu_seqlens_q,
            is_decode=batch.is_decode,
            checkpoint_offsets=ckpt_offs,
            checkpoint_state_indices=ckpt_slots,
        )

    def init_cuda_graph_state(self, max_bs: int, q_per_req: int = 1) -> None:
        del q_per_req
        self._cg_in_state = torch.zeros((max_bs,), dtype=torch.int32, device=self.device)
        self._cg_out_state = torch.zeros((max_bs,), dtype=torch.int32, device=self.device)
        self._cg_has_init = torch.zeros((max_bs,), dtype=torch.bool, device=self.device)
        self._cg_record_rows = torch.arange(max_bs, dtype=torch.int32, device=self.device)

    def prepare_metadata_for_capture(self, bs: int, static_batch: StepBatch) -> KdaMetadata:
        # 槽 0 哨兵：kda_fused_decode / kda_recoverssm_verify 核内见 state_indices <= 0 时跳过状态读写并输出 0。
        self._cg_in_state[:bs].zero_()
        self._cg_out_state[:bs].zero_()
        self._cg_has_init[:bs].zero_()
        return KdaMetadata(
            in_state_indices=self._cg_in_state[:bs],
            out_state_indices=self._cg_out_state[:bs],
            has_initial_state=self._cg_has_init[:bs],
            cu_seqlens_q=static_batch.cu_seqlens_q,
            is_decode=True,
            record_rows=self._cg_record_rows[:bs] if self.max_decode_q > 1 else None,
        )

    def prepare_metadata_for_replay(self, bs: int, raw_bs: int, step_batch: Optional[StepBatch]) -> None:
        if raw_bs > 0:
            assert step_batch is not None
            req_slots = step_batch.req_slots.long()
            if self.max_decode_q > 1:
                self._ensure_decode_restored(step_batch.req_slots_cpu)
                torch.index_select(self.working_slot, 0, req_slots, out=self._cg_out_state[:raw_bs])
            else:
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

    def commit_verify(
        self,
        req_slots: torch.Tensor,
        seq_len_before: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Single-launch multi-layer RecoverSSM commit with GPU-computed boundary checkpoint export."""
        assert self._commit_table is not None and self._commit_record_rows is not None
        bs = req_slots.shape[0]
        req_slots_l = req_slots.long()
        slots = self.working_slot.index_select(0, req_slots_l).contiguous()
        record_rows = self._commit_record_rows[:bs]

        if self._active_ckpt_slots:
            ckpt_pos = self.checkpoint_pos.index_select(0, req_slots_l)
            ckpt_slot = self.checkpoint_slot.index_select(0, req_slots_l)
            new_len = seq_len_before + commit_lens
            crossed = (seq_len_before < ckpt_pos) & (ckpt_pos <= new_len) & (ckpt_slot > 0)
            bnd_lens: Optional[torch.Tensor] = torch.where(crossed, ckpt_pos - seq_len_before, 0).to(torch.int32).contiguous()
            bnd_slots: Optional[torch.Tensor] = torch.where(crossed, ckpt_slot, 0).to(torch.int32).contiguous()
        else:
            bnd_lens = None
            bnd_slots = None

        laoyao_ops.kda_recoverssm_commit(
            slots,
            slots,
            record_rows,
            commit_lens,
            table=self._commit_table,
            boundary_state_indices=bnd_slots,
            boundary_recovery_lens=bnd_lens,
            lower_bound=self.gate_lower_bound,
            conv_layout="SD",
        )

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
            if self.max_decode_q > 1:
                assert meta.record_rows is not None
                out = laoyao_ops.kda_recoverssm_verify(
                    qkv,
                    raw_beta,
                    layer.conv_weight,
                    layer.a_log,
                    layer.dt_bias,
                    conv_state,
                    ssm_state,
                    meta.out_state_indices,
                    meta.record_rows,
                    self.correction_caches[layer.local_layer_idx],
                    self.key_gate_caches[layer.local_layer_idx],
                    query_start_loc=meta.cu_seqlens_q,
                    f_a=f_a,
                    f_b_weight=layer.f_b_proj.weight,
                    o_gate=o_gate,
                    norm_weight=layer.o_norm.weight,
                    pending_accepted=None,
                    lower_bound=layer.gate_lower_bound,
                    norm_eps=layer.rms_norm_eps,
                    conv_layout="SD",
                )
                return out.reshape(num_tokens, layer.local_d_proj)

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
        core_out = laoyao_ops.kda_chunk_prefill(
            q.view(num_tokens, layer.local_num_heads, _KDA_HEAD_DIM),
            k.view(num_tokens, layer.local_num_heads, _KDA_HEAD_DIM),
            v.view(num_tokens, layer.local_num_heads, _KDA_HEAD_DIM),
            None,
            raw_beta,
            layer.a_log,
            layer.dt_bias,
            ssm_state,
            meta.cu_seqlens_q,
            meta.out_state_indices,
            f_a=f_a,
            f_b_weight=layer.f_b_proj.weight,
            in_state_indices=meta.in_state_indices,
            has_initial_state=meta.has_initial_state,
            lower_bound=layer.gate_lower_bound,
            checkpoint_offsets=meta.checkpoint_offsets,
            checkpoint_state_indices=meta.checkpoint_state_indices,
        )
        gated = layer.o_norm(core_out, o_gate.unflatten(1, (layer.local_num_heads, _KDA_HEAD_DIM)))
        return gated.reshape(num_tokens, layer.local_d_proj)
