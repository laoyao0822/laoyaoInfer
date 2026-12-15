"""Kimi Delta Attention (KDA) layer and SM103 AOT backend with unified zero-copy state pool & KDA-TP support."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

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
from laoyao_infer.layers.mxfp8_proj import (
    Mxfp8Activation,
    is_mxfp8_linear,
    pad_mxfp8_rows,
    swizzle_mxfp8_scales,
)
from laoyao_infer.layers.norm import FusedRMSNormGated
from laoyao_infer.weights.weight_loader import copy_sharded_weight
from laoyao_infer.worker.forward_context import ForwardContext, StepBatch, get_forward_context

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
    # 跨 DP KDA-TP（kda_tp_size > tp_size）在 Layer 0 一次性同步并供全 69 层复用的字段。
    local_q_lens_cpu: Optional[list[int]] = None
    local_restore_from: Optional[torch.Tensor] = None        # int32 [B], MTP verify COW 源槽
    local_pending: Optional[torch.Tensor] = None             # int32 [B], Eager 跨 DP 延迟提交长度
    cg_local_meta: Optional[torch.Tensor] = None             # int32 [t_ep|bs, 4], Full CG 静态本地打包槽
    cg_token_indx: Optional[torch.Tensor] = None             # int32 [T_total], Full CG TP>1 MTP 静态映射
    cg_cu_seqlens_q: Optional[torch.Tensor] = None           # int32 [W*bs+1], Full CG TP>1 MTP 静态边界
    cg_bs: int = 0
    g_is_decode: bool = False
    g_in_state: Optional[torch.Tensor] = None
    g_out_state: Optional[torch.Tensor] = None
    g_has_init: Optional[torch.Tensor] = None
    g_cu_seqlens_q: Optional[torch.Tensor] = None
    g_record_rows: Optional[torch.Tensor] = None
    g_token_indx: Optional[torch.Tensor] = None
    g_ckpt_offsets: Optional[torch.Tensor] = None
    g_ckpt_slots: Optional[torch.Tensor] = None
    prefill_valid_rows: Optional[torch.Tensor] = None        # int64 [T_valid], 非对称/TP>1 Prefill 压紧索引
    is_pcp: bool = False                                     # PCP 模式下直接消费规范全局 meta，免 Layer 0 跨 DP 同步


class KdaAttention(AttentionLayerBase):
    """Kimi-K3.1 KDA linear attention layer supporting local TP and cross-DP KDA-TP sharding."""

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
        ssm_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(layer_id)
        if head_dim != _KDA_HEAD_DIM:
            raise ValueError(f"KdaAttention requires head_dim={_KDA_HEAD_DIM}, got {head_dim}")
        if conv_kernel_size != _KDA_CONV_WIDTH:
            raise ValueError(f"KdaAttention requires conv_kernel_size={_KDA_CONV_WIDTH}, got {conv_kernel_size}")
        if not use_full_rank_gate:
            raise ValueError("KdaAttention only supports use_full_rank_gate=True (Kimi K3.1 Pro)")
        if ssm_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"KdaAttention ssm_dtype must be float32 or bfloat16, got {ssm_dtype}")

        ps = get_parallel_state()
        shard_size = ps.kda_tp_size
        shard_rank = ps.kda_tp_rank
        if num_heads % shard_size != 0:
            raise ValueError(f"KDA num_heads ({num_heads}) must be divisible by kda_tp_size ({shard_size})")

        self.hidden_size = hidden_size
        self.shard_rank = shard_rank
        self.shard_size = shard_size
        self.cross_dp = ps.kda_cross_dp
        self.num_heads = num_heads
        self.local_num_heads = num_heads // shard_size
        self.head_dim = head_dim
        self.d_proj = num_heads * head_dim
        self.local_d_proj = self.local_num_heads * head_dim
        self.gate_lower_bound = gate_lower_bound
        self.rms_norm_eps = float(rms_norm_eps)
        self.checkpoint_interval = checkpoint_interval
        self.ssm_dtype = ssm_dtype

        # 单次合并投影 [q | k | v | g | f_a(replicated) | b]，16 元素对齐以零拷贝喂给 KDA 与 fused_rmsnorm_gated。
        self.in_proj = MergedColumnParallelLinear(
            hidden_size,
            (self.d_proj, self.d_proj, self.d_proj, self.d_proj, head_dim, num_heads),
            dtype,
            device,
            shard_rank=shard_rank,
            shard_size=shard_size,
            replicated_indices=(4,),
            pad_to=16,
        )
        self.f_b_proj = ColumnParallelLinear(
            head_dim, self.d_proj, dtype, device, bias=False, shard_rank=shard_rank, shard_size=shard_size
        )
        self.o_proj = RowParallelLinear(
            self.d_proj,
            hidden_size,
            dtype,
            device,
            bias=False,
            reduce_results=not self.cross_dp,
            shard_rank=shard_rank,
            shard_size=shard_size,
        )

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
        copy_sharded_weight(dst, w, shard_dim=0, tp_rank=self.shard_rank, tp_size=self.shard_size)

    def load_a_log(self, loaded: torch.Tensor) -> None:
        w = loaded.view(loaded.shape[2]) if loaded.ndim == 4 else loaded
        if w.ndim != 1 or w.shape[0] < self.num_heads:
            raise ValueError(f"KDA A_log shape mismatch: expected 1D >= {self.num_heads}, got {tuple(loaded.shape)}")
        if w.shape[0] > self.num_heads:
            # Real Kimi-K3.1-Pro checkpoints zero-pad A_log from [96] to [128].
            if torch.any(w[self.num_heads :] != 0):
                raise ValueError(f"KDA A_log has non-zero entries beyond num_heads={self.num_heads}")
            w = w[: self.num_heads]
        copy_sharded_weight(self.a_log, w, shard_dim=0, tp_rank=self.shard_rank, tp_size=self.shard_size)

    def load_dt_bias(self, loaded: torch.Tensor) -> None:
        w = loaded.view(self.num_heads, self.head_dim) if loaded.ndim == 1 else loaded
        copy_sharded_weight(self.dt_bias, w, shard_dim=0, tp_rank=self.shard_rank, tp_size=self.shard_size)

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.LINEAR_STATE, window_tokens=0, checkpoint_interval=self.checkpoint_interval)

    def backend_key(self) -> tuple[Any, ...]:
        return (KdaBackend, self.local_num_heads, self.head_dim, self.checkpoint_interval, self.shard_size, self.ssm_dtype)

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
            shard_size=self.shard_size,
            ssm_dtype=self.ssm_dtype,
        )

    def _attend_before_out_proj(
        self,
        x_in: Union[torch.Tensor, Mxfp8Activation],
        ctx: ForwardContext,
        backend: KdaBackend,
        meta: KdaMetadata,
        *,
        o_proj_mxfp8_swizzled: Optional[bool] = None,
    ) -> Union[torch.Tensor, Mxfp8Activation]:
        in_out = self.in_proj(x_in)
        d3 = 3 * self.local_d_proj
        d4 = 4 * self.local_d_proj
        qkv = in_out[:, :d3]
        o_gate = in_out[:, d3:d4]
        f_a = in_out[:, d4 : d4 + self.head_dim]
        raw_beta = in_out[:, d4 + self.head_dim : d4 + self.head_dim + self.local_num_heads]
        ctx.wait_layer_ready(self.local_group_id, self.local_layer_idx)
        return backend.forward(
            qkv, raw_beta, f_a, o_gate, self, meta, o_proj_mxfp8_swizzled=o_proj_mxfp8_swizzled
        )

    def _project_and_attend(
        self,
        x_in: Union[torch.Tensor, Mxfp8Activation],
        ctx: ForwardContext,
        backend: KdaBackend,
        meta: KdaMetadata,
    ) -> torch.Tensor:
        o_mx = is_mxfp8_linear(self.o_proj)
        return self.o_proj(
            self._attend_before_out_proj(x_in, ctx, backend, meta, o_proj_mxfp8_swizzled=True if o_mx else None)
        )

    def _prepare_cross_dp_mxfp8_pad(
        self,
        hidden_states: Union[torch.Tensor, Mxfp8Activation],
        lo: int,
        hi: int,
        valid_len: int,
        t_ep: int,
        tp_size: int,
        dev: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if valid_len == 0:
            return (
                torch.zeros((t_ep, self.hidden_size), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn),
                torch.zeros((t_ep, self.hidden_size // 32), dtype=torch.uint8, device=dev),
            )
        if isinstance(hidden_states, Mxfp8Activation):
            assert not hidden_states.swizzled, "cross-DP KDA MXFP8 AllGather requires linear input scales"
            local_q = hidden_states.q[lo:hi] if tp_size > 1 else hidden_states.q
            local_sf = hidden_states.sf[lo:hi] if tp_size > 1 else hidden_states.sf
            return pad_mxfp8_rows(local_q[:valid_len], local_sf[:valid_len], t_ep)
        local_x = (hidden_states[lo:hi] if tp_size > 1 else hidden_states)[:valid_len]
        q_v, sf_v = laoyao_ops.mxfp8_quant(local_x.contiguous(), swizzled=False)
        return pad_mxfp8_rows(q_v, sf_v, t_ep)

    def forward(
        self,
        hidden_states: Union[torch.Tensor, Mxfp8Activation],
        positions: torch.Tensor,
    ) -> torch.Tensor:
        del positions
        ctx = get_forward_context()
        in_mx = is_mxfp8_linear(self.in_proj)
        o_mx = is_mxfp8_linear(self.o_proj)

        if ctx.cp_meta is not None:
            ps = get_parallel_state()
            if ps.kda_tp_size != ps.cp_size:
                raise RuntimeError(
                    f"PCP KdaAttention requires kda_tp_size ({ps.kda_tp_size}) == cp_size ({ps.cp_size})"
                )
            pcp_layout = ctx.cp_meta
            if isinstance(hidden_states, Mxfp8Activation):
                global_x: Union[torch.Tensor, Mxfp8Activation] = pcp_layout.gather_mxfp8_to_global(
                    hidden_states.q, hidden_states.sf
                )
            elif in_mx:
                lq, lsf = laoyao_ops.mxfp8_quant(hidden_states.contiguous(), swizzled=False)
                global_x = pcp_layout.gather_mxfp8_to_global(lq, lsf)
            else:
                global_x = pcp_layout.gather_to_global(hidden_states)
            ctx.start_aux_prefetch()
            backend: KdaBackend = ctx.attn_backends[self.local_group_id]
            meta: KdaMetadata = ctx.attn_metadata[self.local_group_id]
            attn_out = self._attend_before_out_proj(
                global_x, ctx, backend, meta, o_proj_mxfp8_swizzled=False if o_mx else None
            )
            # o_proj 无 bias 且逐行线性：先在 local_d_proj (1536) 维重排到 CP 打包序再投影+归约散播（大载荷自动融合 GEMM-RS）。
            if isinstance(attn_out, Mxfp8Activation):
                packed_in: Union[torch.Tensor, Mxfp8Activation] = pcp_layout.pack_mxfp8_to_cp(attn_out.q, attn_out.sf)
            else:
                packed_bf16 = pcp_layout.pack_to_cp(attn_out)
                if o_mx:
                    pq, psf = laoyao_ops.mxfp8_quant(packed_bf16.contiguous(), swizzled=True)
                    packed_in = Mxfp8Activation(pq, psf, swizzled=True)
                else:
                    packed_in = packed_bf16
            ctx.wait_aux_prefetch()
            return ps.cp_linear_reduce_scatter(packed_in, self.o_proj)

        if not self.cross_dp:
            if ctx.is_profile:
                n_tok = hidden_states.q.shape[0] if isinstance(hidden_states, Mxfp8Activation) else hidden_states.shape[0]
                dev = hidden_states.q.device if isinstance(hidden_states, Mxfp8Activation) else hidden_states.device
                out_dt = torch.bfloat16 if isinstance(hidden_states, Mxfp8Activation) else hidden_states.dtype
                _ = self.in_proj(hidden_states)
                return self.o_proj(torch.empty((n_tok, self.local_d_proj), dtype=out_dt, device=dev))
            ctx.start_aux_prefetch()
            backend = ctx.attn_backends[self.local_group_id]
            meta = ctx.attn_metadata[self.local_group_id]
            return self._project_and_attend(hidden_states, ctx, backend, meta)

        if ctx.ep_meta is None:
            raise RuntimeError("KdaAttention with kda_tp_size > tp_size requires ForwardContext.ep_meta")
        ps = get_parallel_state()
        is_mx_in = isinstance(hidden_states, Mxfp8Activation)
        dev = hidden_states.q.device if is_mx_in else hidden_states.device
        t_dp = hidden_states.q.shape[0] if is_mx_in else hidden_states.shape[0]
        t_ep = ctx.ep_meta.padded_tokens
        chunk_len, lo, hi, valid_len, _ = ps.ep_token_slice(t_dp, t_ep, ctx.is_dummy, ctx.is_padding, dev)

        if is_mx_in or in_mx:
            q_pad, sf_pad = self._prepare_cross_dp_mxfp8_pad(hidden_states, lo, hi, valid_len, t_ep, ps.tp_size, dev)
            ag_swizzled = ctx.ep_meta.is_decode or ctx.is_profile
            g_q, g_sf = ps.kda_all_gather_mxfp8(q_pad, sf_pad, swizzled=ag_swizzled)
            gathered_x: Union[torch.Tensor, Mxfp8Activation] = Mxfp8Activation(g_q, g_sf, swizzled=ag_swizzled)
            gathered_rows = g_q.shape[0]
        else:
            assert isinstance(hidden_states, torch.Tensor)
            local_x = hidden_states[lo:hi] if ps.tp_size > 1 else hidden_states
            if valid_len == t_ep:
                x_pad = local_x.contiguous()
            else:
                x_pad = torch.zeros((t_ep, self.hidden_size), dtype=hidden_states.dtype, device=dev)
                if valid_len > 0:
                    x_pad[:valid_len].copy_(local_x)
            gathered_x = ps.kda_all_gather(x_pad)
            gathered_rows = gathered_x.shape[0]

        if ctx.is_profile:
            _ = self.in_proj(gathered_x)
            if o_mx:
                prof_q = torch.empty((gathered_rows, self.local_d_proj), dtype=torch.uint8, device=dev).view(
                    torch.float8_e4m3fn
                )
                prof_sf = torch.empty(
                    (((gathered_rows + 127) // 128) * 128, (((self.local_d_proj // 32) + 3) // 4) * 4),
                    dtype=torch.uint8,
                    device=dev,
                )
                prof_o: Union[torch.Tensor, Mxfp8Activation] = Mxfp8Activation(prof_q, prof_sf, swizzled=True)
            else:
                prof_o = torch.empty((gathered_rows, self.local_d_proj), dtype=torch.bfloat16, device=dev)
            out_ep = ps.kda_linear_reduce_scatter(prof_o, self.o_proj)
        else:
            backend = ctx.attn_backends[self.local_group_id]
            meta = ctx.attn_metadata[self.local_group_id]
            if self.local_layer_idx == 0:
                backend.sync_cross_dp_metadata(meta, ctx, t_dp)
            ctx.start_aux_prefetch()

            valid_rows = meta.prefill_valid_rows
            if valid_rows is not None and valid_rows.numel() == 0:
                ctx.wait_aux_prefetch()
                out_ep = ps.kda_reduce_scatter(
                    torch.zeros((gathered_rows, self.hidden_size), dtype=torch.bfloat16, device=dev)
                )
            else:
                if valid_rows is not None:
                    if isinstance(gathered_x, Mxfp8Activation):
                        sel_q = gathered_x.q.view(torch.uint8).index_select(0, valid_rows).view(torch.float8_e4m3fn)
                        sel_sf = swizzle_mxfp8_scales(gathered_x.sf.index_select(0, valid_rows))
                        sel_in: Union[torch.Tensor, Mxfp8Activation] = Mxfp8Activation(sel_q, sel_sf, swizzled=True)
                    else:
                        sel_in = gathered_x.index_select(0, valid_rows)
                    attn_valid = self._attend_before_out_proj(
                        sel_in, ctx, backend, meta, o_proj_mxfp8_swizzled=False if o_mx else None
                    )
                    if isinstance(attn_valid, Mxfp8Activation):
                        full_q = torch.zeros((gathered_rows, self.local_d_proj), dtype=torch.uint8, device=dev)
                        full_q.index_copy_(0, valid_rows, attn_valid.q.view(torch.uint8))
                        full_sf = torch.zeros((gathered_rows, self.local_d_proj // 32), dtype=torch.uint8, device=dev)
                        full_sf.index_copy_(0, valid_rows, attn_valid.sf)
                        attn_out: Union[torch.Tensor, Mxfp8Activation] = Mxfp8Activation(
                            full_q.view(torch.float8_e4m3fn), swizzle_mxfp8_scales(full_sf), swizzled=True
                        )
                    else:
                        full_bf16 = torch.zeros((gathered_rows, self.local_d_proj), dtype=attn_valid.dtype, device=dev)
                        full_bf16.index_copy_(0, valid_rows, attn_valid)
                        attn_out = full_bf16
                else:
                    if isinstance(gathered_x, Mxfp8Activation) and not gathered_x.swizzled:
                        gathered_x = Mxfp8Activation(gathered_x.q, swizzle_mxfp8_scales(gathered_x.sf), swizzled=True)
                    attn_out = self._attend_before_out_proj(
                        gathered_x, ctx, backend, meta, o_proj_mxfp8_swizzled=True if o_mx else None
                    )
                if o_mx and isinstance(attn_out, torch.Tensor):
                    oq, osf = laoyao_ops.mxfp8_quant(attn_out.contiguous(), swizzled=True)
                    attn_out = Mxfp8Activation(oq, osf, swizzled=True)
                ctx.wait_aux_prefetch()
                out_ep = ps.kda_linear_reduce_scatter(attn_out, self.o_proj)

        if ps.tp_size > 1:
            return ps.tp_all_gather(out_ep[:chunk_len].contiguous(), dim=0)[:t_dp]
        return out_ep[:t_dp]


class KdaBackend(AttentionBackend, LinearStateTableMixin):
    """Packs `[ssm_state (FP32|BF16) | conv_state (BF16 SD)]` per slot as zero-copy views in PhysicalKVPool."""

    def __init__(
        self,
        layers: Sequence[KdaAttention],
        local_num_heads: int,
        checkpoint_interval: int,
        device: torch.device,
        *,
        gate_lower_bound: Optional[float] = -5.0,
        shard_size: Optional[int] = None,
        ssm_dtype: torch.dtype = torch.float32,
    ) -> None:
        if ssm_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"KdaBackend ssm_dtype must be float32 or bfloat16, got {ssm_dtype}")
        ps = get_parallel_state()
        self._layers = list(layers)
        self._num_layers = len(self._layers)
        self.local_num_heads = local_num_heads
        self.local_d_proj = local_num_heads * _KDA_HEAD_DIM
        self.checkpoint_interval = checkpoint_interval
        self.gate_lower_bound = gate_lower_bound
        self.device = device
        self.shard_size = ps.kda_tp_size if shard_size is None else shard_size
        self.cross_dp = self.shard_size > ps.tp_size
        self.dp_windows = max(1, self.shard_size // (ps.cp_size * ps.tp_size))
        self.ssm_dtype = ssm_dtype

        self.max_decode_q = 1
        self._decode_checkpoints = True
        self._conv_state_len = _KDA_CONV_STATE_LEN
        self._ssm_bytes = local_num_heads * _KDA_HEAD_DIM * _KDA_HEAD_DIM * self.ssm_dtype.itemsize
        self._conv_bytes = self._conv_state_len * 3 * self.local_d_proj * 2
        self._slot_bytes = self._ssm_bytes + self._conv_bytes

        self.ssm_states: list[torch.Tensor] = []
        self.conv_states: list[torch.Tensor] = []
        self.correction_caches: list[torch.Tensor] = []
        self.key_gate_caches: list[torch.Tensor] = []
        self._commit_table: Optional[laoyao_ops.KdaRecoverSsmCommitTable] = None
        self._state_copy_table: Optional[laoyao_ops.KdaStateCopyTable] = None
        self._deferred_pending: Optional[torch.Tensor] = None
        self._dp_global_pending: Optional[torch.Tensor] = None
        self._window_base: int = 0
        self._last_verify_bs_ep: int = 0
        self._max_reqs: int = 0
        self._cg_token_indx_by_bs: dict[int, torch.Tensor] = {}
        self._cg_cu_seqlens_by_bs: dict[int, torch.Tensor] = {}

    def configure_speculative(self, max_decode_q: int, *, decode_checkpoints: bool = True) -> None:
        """Expand conv_state length to `max_Q + 2` for RecoverSSM verify (call before probe_worker_spec)."""
        if max_decode_q < 1 or max_decode_q > 8:
            raise ValueError(f"KdaBackend max_decode_q must be in [1, 8], got {max_decode_q}")
        if self.ssm_states:
            raise RuntimeError("configure_speculative must be called before init_pool")
        self.max_decode_q = max_decode_q
        self._decode_checkpoints = decode_checkpoints
        self._conv_state_len = max_decode_q + 2 if max_decode_q > 1 else _KDA_CONV_STATE_LEN
        self._conv_bytes = self._conv_state_len * 3 * self.local_d_proj * 2
        self._slot_bytes = self._ssm_bytes + self._conv_bytes

    @property
    def decode_checkpoints_enabled(self) -> bool:
        return self._decode_checkpoints

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.LINEAR_STATE, window_tokens=0, checkpoint_interval=self.checkpoint_interval)

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def kv_shard_size(self) -> int:
        return self.shard_size

    def page_bytes_per_layer(self, page_size: int) -> int:
        del page_size
        return self._slot_bytes

    def profile_workspace_bytes(self, max_decode_bs: int, max_model_len: int, page_size: int) -> int:
        del max_model_len, page_size
        if self.max_decode_q <= 1 or max_decode_bs <= 0:
            return 0
        # correction_cache (FP32, 128) + key_gate_cache (BF16, 256) = 1024 B per (layer, req, head, q).
        return self._num_layers * (self.dp_windows * max_decode_bs) * self.local_num_heads * self.max_decode_q * 1024

    def init_pool(self, hbm_pool: PhysicalKVPool, page_size: int, max_reqs: int, max_model_len: int) -> None:
        del page_size, max_model_len
        self._max_reqs = max_reqs
        self._init_state_table(max_reqs, self.device)
        ssm_end = self._ssm_bytes
        conv_end = ssm_end + self._conv_bytes
        self.ssm_states = []
        self.conv_states = []
        self._cg_token_indx_by_bs.clear()
        self._cg_cu_seqlens_by_bs.clear()
        for l_idx in range(self._num_layers):
            raw = hbm_pool.layer_tensor(l_idx)  # [B+1, _slot_bytes] uint8
            ssm = raw[:, :ssm_end].view(self.ssm_dtype).unflatten(1, (self.local_num_heads, _KDA_HEAD_DIM, _KDA_HEAD_DIM))
            conv = raw[:, ssm_end:conv_end].view(torch.bfloat16).unflatten(
                1, (3 * self.local_d_proj, self._conv_state_len)
            )
            self.ssm_states.append(ssm)
            self.conv_states.append(conv)

        if self.max_decode_q > 1:
            ps = get_parallel_state()
            self._window_base = (ps.kda_tp_rank // ps.tp_size) * max_reqs if self.cross_dp else 0
            cache_rows = self.dp_windows * max_reqs
            self.correction_caches = [
                torch.empty(
                    (cache_rows, self.local_num_heads, self.max_decode_q, _KDA_HEAD_DIM),
                    dtype=torch.float32,
                    device=self.device,
                )
                for _ in range(self._num_layers)
            ]
            self.key_gate_caches = [
                torch.empty(
                    (cache_rows, self.local_num_heads, self.max_decode_q, 2 * _KDA_HEAD_DIM),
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
                conv_layout="DS",
            )
            self._state_copy_table = laoyao_ops.pack_kda_state_copy_table(self.ssm_states + self.conv_states)
            # 槽 0 永为 0 哨兵；非跨 DP 下 `_deferred_pending[1:]` 直接按 `rec = req_slot - 1` 零拷贝索引。
            self._deferred_pending = torch.zeros((max_reqs + 1,), dtype=torch.int32, device=self.device)
            self._dp_global_pending = (
                torch.zeros((cache_rows + 1,), dtype=torch.int32, device=self.device) if self.cross_dp else None
            )

    def release_pool(self) -> None:
        self._commit_table = None
        self._state_copy_table = None
        self._deferred_pending = None
        self._dp_global_pending = None
        self.correction_caches = []
        self.key_gate_caches = []
        self.ssm_states = []
        self.conv_states = []
        self._cg_token_indx_by_bs.clear()
        self._cg_cu_seqlens_by_bs.clear()

    def free_slots(self, freed_slots: list[int]) -> None:
        self._free_state_slots(freed_slots)
        if freed_slots and self._deferred_pending is not None:
            self._deferred_pending.index_fill_(0, self._state_h2d.upload_1d(freed_slots, torch.long), 0)

    def apply_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        self._apply_linear_deltas(deltas)
        if deltas and self._deferred_pending is not None:
            new_slots = [req_slot for req_slot, is_new, _ in deltas if is_new]
            if new_slots:
                self._deferred_pending.index_fill_(0, self._state_h2d.upload_1d(new_slots, torch.long), 0)

    def _local_rec_plus_1(self, req_slots: torch.Tensor) -> torch.Tensor:
        """Encode persistent RecoverSSM cache row as non-negative `rec + 1` (0 for padding, Lamport AG safe)."""
        return torch.where(req_slots > 0, req_slots + self._window_base, 0).to(torch.int32)

    def _local_record_rows(self, req_slots: torch.Tensor) -> torch.Tensor:
        return (self._local_rec_plus_1(req_slots) - 1).contiguous()

    def record_deferred_commit(
        self,
        req_slots: torch.Tensor,
        active: Optional[torch.Tensor],
        commit_lens: torch.Tensor,
    ) -> None:
        """Record accepted verify lengths for JIT fold inside next step's `kda_recoverssm_verify`."""
        assert self._deferred_pending is not None
        mask = active if active is not None else (req_slots > 0)
        vals = torch.where(mask, commit_lens, 0).to(torch.int32)
        self._deferred_pending.index_copy_(0, req_slots.long(), vals)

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

    def _pop_restore_slots(self, req_slots: torch.Tensor, req_slots_cpu: Sequence[int]) -> torch.Tensor:
        """Read and clear `restore_from` for cross-DP MTP verify so Layer 0 copies across all KDA-TP ranks."""
        if not self._pending_restore_slots:
            return torch.zeros_like(req_slots, dtype=torch.int32)
        restore = self.restore_from.index_select(0, req_slots).contiguous()
        to_clear = [s for s in req_slots_cpu if s in self._pending_restore_slots]
        if to_clear:
            idx = torch.tensor(to_clear, dtype=torch.long, device=self.device)
            self.restore_from.index_fill_(0, idx, 0)
            for s in to_clear:
                self._pending_restore_slots.discard(s)
        return restore

    def prepare_metadata(self, batch: StepBatch, *, is_pcp: bool = False) -> KdaMetadata:
        if batch.is_decode and self.max_decode_q > 1:
            assert self._deferred_pending is not None
            req_slots = batch.req_slots.long()
            out_idx = self.working_slot.index_select(0, req_slots).contiguous()
            rec_rows = self._local_record_rows(batch.req_slots)
            if self.cross_dp:
                restore = self._pop_restore_slots(req_slots, batch.req_slots_cpu)
                local_pending = self._deferred_pending.index_select(0, req_slots).contiguous()
                return KdaMetadata(
                    in_state_indices=out_idx,
                    out_state_indices=out_idx,
                    has_initial_state=out_idx > 0,
                    cu_seqlens_q=batch.cu_seqlens_q,
                    is_decode=True,
                    record_rows=rec_rows,
                    local_q_lens_cpu=batch.q_lens_cpu,
                    local_restore_from=restore,
                    local_pending=local_pending,
                )
            self._ensure_decode_restored(batch.req_slots_cpu)
            return KdaMetadata(
                in_state_indices=out_idx,
                out_state_indices=out_idx,
                has_initial_state=out_idx > 0,
                cu_seqlens_q=batch.cu_seqlens_q,
                is_decode=True,
                record_rows=rec_rows,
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
            local_q_lens_cpu=batch.q_lens_cpu if (self.cross_dp and not is_pcp) else None,
            is_pcp=is_pcp,
        )

    def init_cuda_graph_state(self, max_bs: int, q_per_req: int = 1) -> None:
        ps = get_parallel_state()
        if not self.cross_dp:
            self._cg_in_state = torch.zeros((max_bs,), dtype=torch.int32, device=self.device)
            self._cg_out_state = torch.zeros((max_bs,), dtype=torch.int32, device=self.device)
            self._cg_has_init = torch.zeros((max_bs,), dtype=torch.bool, device=self.device)
            self._cg_record_rows = torch.full((max_bs,), -1, dtype=torch.int32, device=self.device)
            return
        max_t_ep = (max_bs * q_per_req + ps.tp_size - 1) // ps.tp_size
        local_rows = max_bs if self.max_decode_q > 1 else max_t_ep
        self._cg_local_meta = torch.zeros((local_rows, 4), dtype=torch.int32, device=self.device)
        self._cg_token_indx_by_bs.clear()
        self._cg_cu_seqlens_by_bs.clear()

    def prepare_metadata_for_capture(self, bs: int, static_batch: StepBatch) -> KdaMetadata:
        if not self.cross_dp:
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

        ps = get_parallel_state()
        q = self.max_decode_q
        t_ep = (bs * q + ps.tp_size - 1) // ps.tp_size
        local_rows = bs if q > 1 else t_ep
        self._cg_local_meta[:local_rows].zero_()

        cg_token_indx: Optional[torch.Tensor] = None
        cg_cu_seqlens_q: Optional[torch.Tensor] = None
        if q > 1 and ps.tp_size > 1:
            # Full CG 下各 DP 域均补齐至 bs*q，chunk_len == t_ep 恒定，组内映射完全静态无碰撞。
            w_stride = ps.tp_size * t_ep
            active_rows: list[int] = []
            pad_rows: list[int] = []
            for w in range(self.dp_windows):
                base = w * w_stride
                active_rows.extend(range(base, base + bs * q))
                pad_rows.extend(range(base + bs * q, base + w_stride))
            cg_token_indx = torch.tensor(active_rows + pad_rows, dtype=torch.int32, device=self.device)
            cg_cu_seqlens_q = torch.arange(
                0, (self.dp_windows * bs + 1) * q, q, dtype=torch.int32, device=self.device
            )
            # 锚定到 self 保证生命周期覆盖全部 CUDA Graph replay，防止 capture() 退出后悬空指针。
            self._cg_token_indx_by_bs[bs] = cg_token_indx
            self._cg_cu_seqlens_by_bs[bs] = cg_cu_seqlens_q

        empty_i32 = self._cg_local_meta[:0, 0]
        return KdaMetadata(
            in_state_indices=empty_i32,
            out_state_indices=empty_i32,
            has_initial_state=empty_i32.ne(0),
            cu_seqlens_q=static_batch.cu_seqlens_q,
            is_decode=True,
            record_rows=None,
            cg_local_meta=self._cg_local_meta[:local_rows],
            cg_token_indx=cg_token_indx,
            cg_cu_seqlens_q=cg_cu_seqlens_q,
            cg_bs=bs,
        )

    def prepare_replay_host_state(self, bs: int, req_slots_cpu: Sequence[int]) -> None:
        if self.cross_dp and self.max_decode_q > 1:
            self._last_verify_bs_ep = bs
        if not self._pending_restore_slots or not req_slots_cpu:
            return
        if self.max_decode_q > 1:
            if not self.cross_dp:
                self._ensure_decode_restored(req_slots_cpu)
            else:
                for s in req_slots_cpu:
                    self._pending_restore_slots.discard(s)

    def derive_graph_metadata(self, bs: int, static_batch: StepBatch) -> None:
        """Derive KDA state indices purely on GPU inside CUDA Graph capture."""
        req_slots_l = static_batch.req_slots.long()
        if not self.cross_dp:
            if self.max_decode_q > 1:
                torch.index_select(self.working_slot, 0, req_slots_l, out=self._cg_out_state[:bs])
                self._cg_record_rows[:bs].copy_(self._local_record_rows(static_batch.req_slots))
            else:
                out_dst = self._cg_out_state[:bs]
                torch.index_select(self.working_slot, 0, req_slots_l, out=out_dst)
                restore = self.restore_from.index_select(0, req_slots_l)
                in_idx = torch.where(restore > 0, restore, out_dst)
                has_init = ((restore > 0) | (static_batch.positions > 0)) & (in_idx > 0)
                self._cg_in_state[:bs].copy_(in_idx)
                self._cg_has_init[:bs].copy_(has_init)
            return

        ps = get_parallel_state()
        if self.max_decode_q > 1:
            assert self._deferred_pending is not None
            self._cg_local_meta[:bs, 0].copy_(self.working_slot.index_select(0, req_slots_l))
            self._cg_local_meta[:bs, 1].copy_(self.restore_from.index_select(0, req_slots_l))
            self._cg_local_meta[:bs, 2].copy_(self._local_rec_plus_1(static_batch.req_slots))
            self._cg_local_meta[:bs, 3].copy_(self._deferred_pending.index_select(0, req_slots_l))
            return

        t_ep = (bs + ps.tp_size - 1) // ps.tp_size
        lo = ps.tp_rank * t_ep
        hi = min(lo + t_ep, bs)
        valid = max(0, hi - lo)
        if valid > 0:
            sub_slots = req_slots_l[lo:hi]
            out_idx = self.working_slot.index_select(0, sub_slots)
            restore = self.restore_from.index_select(0, sub_slots)
            in_idx = torch.where(restore > 0, restore, out_idx)
            has_init = (((restore > 0) | (static_batch.positions[lo:hi] > 0)) & (in_idx > 0)).to(torch.int32)
            self._cg_local_meta[:valid, 0].copy_(in_idx)
            self._cg_local_meta[:valid, 1].copy_(out_idx)
            self._cg_local_meta[:valid, 2].copy_(has_init)
            self._cg_local_meta[:valid, 3].zero_()
        if valid < t_ep:
            self._cg_local_meta[valid:t_ep].zero_()

    def post_graph_target(self, static_batch: StepBatch) -> None:
        if self.cross_dp and self.max_decode_q > 1:
            # Layer 0 已完成跨 DP kda_state_copy，核内清零一次性 restore_from 避免下步重复拷贝。
            self.restore_from.index_fill_(0, static_batch.req_slots.long(), 0)

    def sync_cross_dp_metadata(self, meta: KdaMetadata, ctx: ForwardContext, t_dp: int) -> None:
        """Synchronize cross-DP KDA metadata once at Layer 0 for all 69 layers (Eager & Full CUDA Graph)."""
        assert ctx.ep_meta is not None
        ps = get_parallel_state()
        t_ep = ctx.ep_meta.padded_tokens
        meta.prefill_valid_rows = None
        meta.g_is_decode = ctx.ep_meta.is_decode

        if ctx.ep_meta.is_decode:
            if self.max_decode_q > 1:
                self._sync_mtp_verify_metadata(meta, ctx, t_dp, t_ep)
            else:
                self._sync_decode_metadata(meta, ctx, t_dp, t_ep)
            return

        self._sync_prefill_metadata(meta, ctx, t_ep)

    def _sync_decode_metadata(self, meta: KdaMetadata, ctx: ForwardContext, t_dp: int, t_ep: int) -> None:
        ps = get_parallel_state()
        if meta.cg_local_meta is not None:
            local_meta = meta.cg_local_meta
        else:
            local_meta = torch.zeros((t_ep, 4), dtype=torch.int32, device=self.device)
            if not ctx.is_dummy:
                _, lo, hi, valid_len, _ = ps.ep_token_slice(t_dp, t_ep, False, None, self.device)
                if valid_len > 0:
                    local_meta[:valid_len, 0].copy_(meta.in_state_indices[lo:hi])
                    local_meta[:valid_len, 1].copy_(meta.out_state_indices[lo:hi])
                    local_meta[:valid_len, 2].copy_(meta.has_initial_state[lo:hi].to(torch.int32))

        gathered = ps.kda_all_gather_int32(local_meta)
        meta.g_in_state = gathered[:, 0].contiguous()
        meta.g_out_state = gathered[:, 1].contiguous()
        meta.g_has_init = gathered[:, 2].ne(0).contiguous()

    def _sync_mtp_verify_metadata(self, meta: KdaMetadata, ctx: ForwardContext, t_dp: int, t_ep: int) -> None:
        ps = get_parallel_state()
        q = self.max_decode_q
        w_cnt = self.dp_windows
        tp_size = ps.tp_size
        if meta.cg_local_meta is not None:
            bs_ep = meta.cg_bs
            local_meta = meta.cg_local_meta
            cols = 4
        else:
            bs_ep = min((t_ep * tp_size) // q, self._max_reqs)
            self._last_verify_bs_ep = bs_ep
            cols = 5 if tp_size > 1 else 4
            local_meta = torch.zeros((bs_ep, cols), dtype=torch.int32, device=self.device)
            if not ctx.is_dummy and meta.out_state_indices.numel() > 0:
                bs = meta.out_state_indices.shape[0]
                local_meta[:bs, 0].copy_(meta.out_state_indices)
                if meta.local_restore_from is not None:
                    local_meta[:bs, 1].copy_(meta.local_restore_from)
                assert meta.record_rows is not None
                local_meta[:bs, 2].copy_(meta.record_rows + 1)
                if meta.local_pending is not None:
                    local_meta[:bs, 3].copy_(meta.local_pending)
                if cols == 5:
                    local_meta[0, 4] = (t_dp + tp_size - 1) // tp_size
            elif cols == 5:
                local_meta[0, 4] = t_ep

        gathered = ps.kda_all_gather_int32(local_meta)
        per_win = gathered.view(w_cnt, tp_size, bs_ep, cols)[:, 0].reshape(w_cnt * bs_ep, cols)
        g_work = per_win[:, 0].contiguous()
        g_restore = per_win[:, 1].contiguous()
        g_rec_rows = (per_win[:, 2] - 1).contiguous()
        g_pending = per_win[:, 3].contiguous()
        assert self._state_copy_table is not None and self._dp_global_pending is not None
        laoyao_ops.kda_state_copy(g_restore, g_work, table=self._state_copy_table)
        sink_idx = self.dp_windows * self._max_reqs
        scatter_idx = torch.where(g_rec_rows >= 0, g_rec_rows, sink_idx).long()
        self._dp_global_pending.index_copy_(0, scatter_idx, g_pending)

        meta.g_out_state = g_work
        meta.g_record_rows = g_rec_rows
        if tp_size == 1:
            meta.g_token_indx = None
            meta.g_cu_seqlens_q = None
            return
        if meta.cg_token_indx is not None:
            meta.g_token_indx = meta.cg_token_indx
            meta.g_cu_seqlens_q = meta.cg_cu_seqlens_q
            return

        # Eager TP > 1：按各窗口实际 chunk_len_w 拼回跨 TP 切分的有效请求 token，padded 请求置零长避免行碰撞。
        active = g_work > 0
        q_lens = torch.where(active, q, 0).to(torch.int32)
        cu_seqlens = torch.zeros((w_cnt * bs_ep + 1,), dtype=torch.int32, device=self.device)
        cu_seqlens[1:] = torch.cumsum(q_lens, dim=0)
        cl_per_win = per_win.view(w_cnt, bs_ep, cols)[:, 0, 4].clamp(min=1)  # [W]
        w_ids = torch.arange(w_cnt, dtype=torch.int32, device=self.device).unsqueeze(1)  # [W, 1]
        tok_ids = torch.arange(bs_ep * q, dtype=torch.int32, device=self.device).unsqueeze(0)  # [1, bs_ep*q]
        tp_owner = (tok_ids // cl_per_win.unsqueeze(1)).clamp(max=tp_size - 1)
        off = tok_ids - tp_owner * cl_per_win.unsqueeze(1)
        all_rows = ((w_ids * tp_size + tp_owner) * t_ep + off).reshape(-1)
        active_tok_mask = active.repeat_interleave(q)
        meta.g_token_indx = all_rows[active_tok_mask].contiguous()
        meta.g_cu_seqlens_q = cu_seqlens

    def _sync_prefill_metadata(self, meta: KdaMetadata, ctx: ForwardContext, t_ep: int) -> None:
        ps = get_parallel_state()
        w_cnt = self.dp_windows
        tp_size = ps.tp_size
        local_q_lens: list[int] = [] if ctx.is_dummy else list(meta.local_q_lens_cpu or ())
        b_local = len(local_q_lens)
        counts_g = ps.kda_all_gather_int32(torch.tensor([b_local], dtype=torch.int32, device=self.device))
        win_counts = counts_g.view(w_cnt, tp_size)[:, 0].tolist()
        max_b = max(win_counts, default=0)
        if max_b == 0:
            meta.prefill_valid_rows = torch.empty((0,), dtype=torch.long, device=self.device)
            return

        local_pack = torch.zeros((max_b, 8), dtype=torch.int32, device=self.device)
        if b_local > 0:
            local_pack[:b_local, 0].copy_(meta.in_state_indices)
            local_pack[:b_local, 1].copy_(meta.out_state_indices)
            local_pack[:b_local, 2].copy_(meta.has_initial_state.to(torch.int32))
            if meta.checkpoint_offsets is not None and meta.checkpoint_state_indices is not None:
                local_pack[:b_local, 3].copy_(meta.checkpoint_offsets)
                local_pack[:b_local, 4].copy_(meta.checkpoint_state_indices)
            local_pack[:b_local, 5].copy_(torch.tensor(local_q_lens, dtype=torch.int32, device=self.device))

        gathered = ps.kda_all_gather_int32(local_pack)
        per_win = gathered.view(w_cnt, tp_size, max_b, 8)[:, 0]  # [W, max_b, 8]
        q_lens_all = per_win[:, :, 5].tolist()

        cu_seqlens_cpu: list[int] = [0]
        valid_rows_cpu: list[int] = []
        active_req_idx: list[int] = []
        for w, b_w in enumerate(win_counts):
            ql_w = q_lens_all[w][:b_w]
            t_dp_w = sum(ql_w)
            chunk_len_w = (t_dp_w + tp_size - 1) // tp_size if tp_size > 1 else t_dp_w
            for r_i, ql in enumerate(ql_w):
                cu_seqlens_cpu.append(cu_seqlens_cpu[-1] + ql)
                active_req_idx.append(w * max_b + r_i)
            if tp_size == 1:
                valid_rows_cpu.extend(range(w * t_ep, w * t_ep + t_dp_w))
            else:
                for tok in range(t_dp_w):
                    valid_rows_cpu.append((w * tp_size + tok // chunk_len_w) * t_ep + (tok % chunk_len_w))

        if len(valid_rows_cpu) == self.shard_size * t_ep:
            meta.prefill_valid_rows = None
        else:
            meta.prefill_valid_rows = torch.tensor(valid_rows_cpu, dtype=torch.long, device=self.device)

        act = per_win.reshape(w_cnt * max_b, 8).index_select(
            0, torch.tensor(active_req_idx, dtype=torch.long, device=self.device)
        )
        meta.g_in_state = act[:, 0].contiguous()
        meta.g_out_state = act[:, 1].contiguous()
        meta.g_has_init = act[:, 2].ne(0).contiguous()
        meta.g_ckpt_offsets = act[:, 3].contiguous()
        meta.g_ckpt_slots = act[:, 4].contiguous()
        meta.g_cu_seqlens_q = torch.tensor(cu_seqlens_cpu, dtype=torch.int32, device=self.device)

    def _gather_cross_dp_commit(
        self,
        local_commit: torch.Tensor,
        bs_ep: int,
        *,
        boundary_only: bool = False,
    ) -> Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
    ]:
        if bs_ep <= 0:
            return None
        ps = get_parallel_state()
        w_cnt = self.dp_windows
        gathered = ps.kda_all_gather_int32(local_commit)
        per_win = gathered.view(w_cnt, ps.tp_size, bs_ep, 5)[:, 0].reshape(w_cnt * bs_ep, 5)
        g_slots = per_win[:, 0].contiguous()
        g_dst = torch.zeros_like(g_slots) if boundary_only else g_slots
        g_lens = per_win[:, 1].contiguous()
        g_bnd_slots = per_win[:, 2].contiguous()
        g_bnd_lens = per_win[:, 3].contiguous()
        g_rec_rows = (per_win[:, 4] - 1).contiguous()
        return (g_slots, g_dst, g_rec_rows, g_lens, g_bnd_slots, g_bnd_lens)

    def prepare_commit_verify(
        self,
        req_slots: torch.Tensor,
        seq_len_before: torch.Tensor,
        commit_lens: torch.Tensor,
        *,
        in_graph: bool = False,
        graph_bs: Optional[int] = None,
        boundary_only: bool = False,
    ) -> Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
    ]:
        """Prepare RecoverSSM commit inputs and run cross-DP 64 KiB int32 metadata AG on the caller's stream.

        When `boundary_only=True`, `final_state_indices` is zeroed so `kda_recoverssm_commit` skips working-slot
        writeback (deferred to next step's `kda_recoverssm_verify`) and exports only boundary checkpoint slots.
        """
        assert self._commit_table is not None
        req_slots_l = req_slots.long()
        if not boundary_only and self._deferred_pending is not None:
            self._deferred_pending.index_fill_(0, req_slots_l, 0)
        if boundary_only and not self.cross_dp and not in_graph and not self._active_ckpt_slots:
            return None

        bs = req_slots.shape[0]
        slots = self.working_slot.index_select(0, req_slots_l).contiguous()
        rec_plus_1 = self._local_rec_plus_1(req_slots)

        if in_graph or self._active_ckpt_slots:
            ckpt_pos = self.checkpoint_pos.index_select(0, req_slots_l)
            ckpt_slot = self.checkpoint_slot.index_select(0, req_slots_l)
            new_len = seq_len_before + commit_lens
            crossed = (seq_len_before < ckpt_pos) & (ckpt_pos <= new_len) & (ckpt_slot > 0)
            bnd_lens: Optional[torch.Tensor] = torch.where(crossed, ckpt_pos - seq_len_before, 0).to(torch.int32).contiguous()
            bnd_slots: Optional[torch.Tensor] = torch.where(crossed, ckpt_slot, 0).to(torch.int32).contiguous()
        else:
            bnd_lens = None
            bnd_slots = None

        if self.cross_dp:
            bs_ep = graph_bs if graph_bs is not None else self._last_verify_bs_ep
            if in_graph:
                assert bs == bs_ep and bnd_slots is not None and bnd_lens is not None
                local_commit = torch.stack((slots, commit_lens, bnd_slots, bnd_lens, rec_plus_1), dim=1).contiguous()
            else:
                local_commit = torch.zeros((bs_ep, 5), dtype=torch.int32, device=self.device)
                if bs > 0:
                    local_commit[:bs, 0].copy_(slots)
                    local_commit[:bs, 1].copy_(commit_lens)
                    if bnd_slots is not None and bnd_lens is not None:
                        local_commit[:bs, 2].copy_(bnd_slots)
                        local_commit[:bs, 3].copy_(bnd_lens)
                    local_commit[:bs, 4].copy_(rec_plus_1)
            return self._gather_cross_dp_commit(local_commit, bs_ep, boundary_only=boundary_only)

        dst_slots = torch.zeros_like(slots) if boundary_only else slots
        return (slots, dst_slots, (rec_plus_1 - 1).contiguous(), commit_lens, bnd_slots, bnd_lens)

    def prepare_commit_verify_dummy(
        self,
        *,
        boundary_only: bool = False,
    ) -> Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
    ]:
        """Dummy-rank lockstep participation in cross-DP 64 KiB metadata AG before forking `_kda_stream`."""
        if not self.cross_dp or self._last_verify_bs_ep <= 0:
            return None
        local_commit = torch.zeros((self._last_verify_bs_ep, 5), dtype=torch.int32, device=self.device)
        return self._gather_cross_dp_commit(local_commit, self._last_verify_bs_ep, boundary_only=boundary_only)

    def launch_commit_verify(
        self,
        prepared: Optional[
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                Optional[torch.Tensor],
                Optional[torch.Tensor],
            ]
        ],
    ) -> None:
        """Execute purely local multi-layer RecoverSSM commit kernel (safe on low-priority `_kda_stream`)."""
        if prepared is None:
            return
        assert self._commit_table is not None
        src_slots, dst_slots, record_rows, lens, bnd_slots, bnd_lens = prepared
        laoyao_ops.kda_recoverssm_commit(
            src_slots,
            dst_slots,
            record_rows,
            lens,
            table=self._commit_table,
            boundary_state_indices=bnd_slots,
            boundary_recovery_lens=bnd_lens,
            lower_bound=self.gate_lower_bound,
            conv_layout="DS",
        )

    def commit_verify_dummy(self) -> None:
        self.launch_commit_verify(self.prepare_commit_verify_dummy())

    def commit_verify(
        self,
        req_slots: torch.Tensor,
        seq_len_before: torch.Tensor,
        commit_lens: torch.Tensor,
        *,
        in_graph: bool = False,
        graph_bs: Optional[int] = None,
    ) -> None:
        """Single-launch multi-layer RecoverSSM commit with GPU-computed boundary checkpoint export."""
        self.launch_commit_verify(
            self.prepare_commit_verify(req_slots, seq_len_before, commit_lens, in_graph=in_graph, graph_bs=graph_bs)
        )

    def forward(  # type: ignore[override]
        self,
        qkv: torch.Tensor,
        raw_beta: torch.Tensor,
        f_a: torch.Tensor,
        o_gate: torch.Tensor,
        layer: KdaAttention,
        meta: KdaMetadata,
        *,
        o_proj_mxfp8_swizzled: Optional[bool] = None,
    ) -> Union[torch.Tensor, Mxfp8Activation]:
        ssm_state = self.ssm_states[layer.local_layer_idx]
        conv_state = self.conv_states[layer.local_layer_idx]
        num_tokens = qkv.shape[0]
        use_cross_dp = self.cross_dp and not meta.is_pcp
        is_decode = meta.g_is_decode if use_cross_dp else meta.is_decode

        if is_decode:
            if self.max_decode_q > 1:
                out_indices = meta.g_out_state if use_cross_dp else meta.out_state_indices
                record_rows = meta.g_record_rows if use_cross_dp else meta.record_rows
                qsl = meta.g_cu_seqlens_q if use_cross_dp else meta.cu_seqlens_q
                tok_indx = meta.g_token_indx if use_cross_dp else None
                pending_acc = (
                    self._dp_global_pending
                    if use_cross_dp
                    else (self._deferred_pending[1:] if self._deferred_pending is not None else None)
                )
                assert out_indices is not None and record_rows is not None
                out = laoyao_ops.kda_recoverssm_verify(
                    qkv,
                    raw_beta,
                    layer.conv_weight,
                    layer.a_log,
                    layer.dt_bias,
                    conv_state,
                    ssm_state,
                    out_indices,
                    record_rows,
                    self.correction_caches[layer.local_layer_idx],
                    self.key_gate_caches[layer.local_layer_idx],
                    query_start_loc=qsl,
                    f_a=f_a,
                    f_b_weight=layer.f_b_proj.weight,
                    o_gate=o_gate,
                    norm_weight=layer.o_norm.weight,
                    pending_accepted=pending_acc,
                    token_indx=tok_indx,
                    lower_bound=layer.gate_lower_bound,
                    norm_eps=layer.rms_norm_eps,
                    conv_layout="DS",
                )
                return out.reshape(num_tokens, layer.local_d_proj)

            in_indices = meta.g_in_state if use_cross_dp else meta.in_state_indices
            out_indices = meta.g_out_state if use_cross_dp else meta.out_state_indices
            has_init = meta.g_has_init if use_cross_dp else meta.has_initial_state
            assert in_indices is not None and out_indices is not None and has_init is not None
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
                out_indices,
                f_a=f_a,
                f_b_weight=layer.f_b_proj.weight,
                in_state_indices=in_indices,
                has_initial_state=has_init,
                lower_bound=layer.gate_lower_bound,
                norm_eps=layer.rms_norm_eps,
                conv_layout="DS",
            )
            return out.reshape(num_tokens, layer.local_d_proj)

        in_indices = meta.g_in_state if use_cross_dp else meta.in_state_indices
        out_indices = meta.g_out_state if use_cross_dp else meta.out_state_indices
        has_init = meta.g_has_init if use_cross_dp else meta.has_initial_state
        cu_seqlens = meta.g_cu_seqlens_q if use_cross_dp else meta.cu_seqlens_q
        ckpt_offs = meta.g_ckpt_offsets if use_cross_dp else meta.checkpoint_offsets
        ckpt_slots = meta.g_ckpt_slots if use_cross_dp else meta.checkpoint_state_indices
        assert in_indices is not None and out_indices is not None and has_init is not None and cu_seqlens is not None

        q, k, v = laoyao_ops.kda_causal_conv1d_prefill(
            qkv,
            layer.conv_weight,
            conv_state,
            cu_seqlens,
            out_indices,
            in_state_indices=in_indices,
            has_initial_state=has_init,
            activation="silu",
            conv_layout="DS",
            checkpoint_offsets=ckpt_offs,
            checkpoint_state_indices=ckpt_slots,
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
            cu_seqlens,
            out_indices,
            f_a=f_a,
            f_b_weight=layer.f_b_proj.weight,
            in_state_indices=in_indices,
            has_initial_state=has_init,
            lower_bound=layer.gate_lower_bound,
            checkpoint_offsets=ckpt_offs,
            checkpoint_state_indices=ckpt_slots,
        )
        o_gate_3d = o_gate.unflatten(1, (layer.local_num_heads, _KDA_HEAD_DIM))
        if o_proj_mxfp8_swizzled is not None:
            return layer.o_norm.forward_mxfp8(core_out, o_gate_3d, swizzled=o_proj_mxfp8_swizzled)
        gated = layer.o_norm(core_out, o_gate_3d, inplace=True)
        return gated.reshape(num_tokens, layer.local_d_proj)
