"""Kimi-K3.1 NoPE MLA + DeepSeek Sparse Attention (DSA) layer and SM103 AOT backend."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Optional, Sequence

import laoyao_ops
from laoyao_ops import KVCacheFormat
import torch
import torch.nn as nn

from laoyao_infer.attention.base import AttentionBackend, AttentionLayerBase, PagedBlockTable, PagedBlockTableMixin
from laoyao_infer.attention.pcp_mla_dsa import PcpMlaDsaExecutor, PcpMlaDsaMetadata
from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.distributed.pcp_layout import PcpStepLayout
from laoyao_infer.ipc.wire_codec import CacheGroupKind, CacheGroupSpec, GroupSlotDelta, PoolTier
from laoyao_infer.kv_pool.pool_store import GroupPoolSpec, PhysicalKVPool
from laoyao_infer.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from laoyao_infer.layers.mxfp8_proj import Mxfp8Activation, is_mxfp8_linear
from laoyao_infer.layers.norm import LayerNormFP32, RMSNorm
from laoyao_infer.worker.forward_context import ForwardContext, StepBatch, get_forward_context

_MLA_KV_LORA_RANK = 512
_MLA_ROPE_DIM = 64
_MLA_LATENT_DIM = _MLA_KV_LORA_RANK + _MLA_ROPE_DIM  # 576
_DSA_INDEX_HEAD_DIM = 128
_DSA_FUSED_PREFILL_HEADS = 32
_DSA_DECODE_LOGITS_BUDGET_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB per-chunk budget (aligned with vLLM SM100)
_GATE_OVERLAP_MAX_TOKENS = 512  # Decode/小批下将独立 g_proj 与 Sparse MLA + W_UV 双流重叠


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _mla_row_bytes(fmt: KVCacheFormat) -> int:
    if fmt == KVCacheFormat.BF16:
        return _MLA_LATENT_DIM * 2  # 1152B
    if fmt == KVCacheFormat.FP8_E4M3:
        return _MLA_LATENT_DIM  # 576B
    if fmt == KVCacheFormat.FP8_DS_MLA:
        return 656
    raise ValueError(f"unsupported MLA kv_format: {fmt!r}")


def _idx_row_bytes(fmt: KVCacheFormat) -> int:
    if fmt == KVCacheFormat.FP8_E4M3:
        return _DSA_INDEX_HEAD_DIM + 4  # 132B
    if fmt == KVCacheFormat.MXFP4:
        return _DSA_INDEX_HEAD_DIM // 2 + _DSA_INDEX_HEAD_DIM // 32  # 68B
    raise ValueError(f"unsupported DSA index_kv_format: {fmt!r}")


@dataclass
class MlaDsaMetadata:
    slot_mapping: torch.Tensor                  # int32 [T] MLA slot_mapping (-1 = skip)
    seq_lens: torch.Tensor                      # int32 [B]
    positions: torch.Tensor                     # int32 [T]
    block_table_active: torch.Tensor            # int32 [B, max_active_blocks] MLA block table
    is_decode: bool
    uniform_q_len: bool
    max_seq_len_cpu: int
    q_per_req: int = 1
    idx_slot_mapping: Optional[torch.Tensor] = None       # int32 [T] Indexer K slot_mapping (-1 = skip)
    idx_block_table_active: Optional[torch.Tensor] = None # int32 [B, max_active_blocks] Indexer block table
    decode_req_ids: Optional[torch.Tensor] = None         # int32 [B * q_per_req] for static Graph remap
    # Prefill / ragged metadata (populated when not is_decode)
    q_token_to_seq: Optional[torch.Tensor] = None   # int32 [T]
    cu_kv_lens: Optional[torch.Tensor] = None       # int32 [B + 1]
    kv_token_to_seq: Optional[torch.Tensor] = None  # int32 [sum(seq_lens)]
    cu_seqlen_ks: Optional[torch.Tensor] = None     # int32 [T]
    cu_seqlen_ke: Optional[torch.Tensor] = None     # int32 [T]
    # Optional HiSparse per-step metadata attached by HiSparseMlaExecutor
    hisparse_meta: Any = None


class MlaDsaAttention(AttentionLayerBase):
    """Kimi-K3.1 NoPE weight-absorbed MLA with optional DSA Indexer and fused value+output gate."""

    def __init__(
        self,
        layer_id: int,
        hidden_size: int,
        num_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        mla_use_nope: bool = True,
        mla_use_output_gate: bool = True,
        rms_norm_eps: float = 1e-5,
        dsa_config: Optional[dict[str, Any]] = None,
        mla_kv_format: KVCacheFormat = KVCacheFormat.BF16,
        index_kv_format: KVCacheFormat = KVCacheFormat.FP8_E4M3,
        separate_g_proj: bool = False,
    ) -> None:
        super().__init__(layer_id)
        if not mla_use_nope:
            raise ValueError("MlaDsaAttention currently supports mla_use_nope=True (Kimi K3.1 Pro)")
        if dtype != torch.bfloat16:
            raise ValueError(f"MlaDsaAttention requires torch.bfloat16 for SM103 AOT kernels, got {dtype}")
        if kv_lora_rank != _MLA_KV_LORA_RANK or qk_rope_head_dim != _MLA_ROPE_DIM:
            raise ValueError(
                f"MlaDsaAttention SM103 AOT requires kv_lora_rank={_MLA_KV_LORA_RANK} and "
                f"qk_rope_head_dim={_MLA_ROPE_DIM}, got ({kv_lora_rank}, {qk_rope_head_dim})"
            )

        ps = get_parallel_state()
        if num_heads % ps.tp_size != 0:
            raise ValueError(f"MLA num_heads ({num_heads}) must be divisible by tp_size ({ps.tp_size})")

        self.tp_rank = ps.tp_rank
        self.tp_size = ps.tp_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.local_num_heads = num_heads // ps.tp_size
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.kv_latent_dim = kv_lora_rank + qk_rope_head_dim
        self.scale = 1.0 / math.sqrt(self.qk_head_dim)
        self.rms_norm_eps = float(rms_norm_eps)
        self.mla_kv_format = mla_kv_format
        self.index_kv_format = index_kv_format

        self.has_dsa = dsa_config is not None
        self.index_num_heads = 0
        self.index_head_dim = 0
        self.index_topk = 0
        self.index_weight_scale = 0.0
        self.indexer_k_norm: Optional[LayerNormFP32] = None

        if dsa_config is not None:
            index_rope_dim = int(dsa_config.get("index_rope_dim", 0))
            if index_rope_dim != 0:
                raise ValueError(
                    f"MlaDsaAttention with mla_use_nope=True requires index_rope_dim=0, got {index_rope_dim}"
                )
            self.index_num_heads = int(dsa_config["index_num_heads"])
            self.index_head_dim = int(dsa_config["index_head_dim"])
            if self.index_head_dim != _DSA_INDEX_HEAD_DIM:
                raise ValueError(
                    f"MlaDsaAttention SM103 AOT requires index_head_dim={_DSA_INDEX_HEAD_DIM}, got {self.index_head_dim}"
                )
            self.index_topk = int(dsa_config["index_topk"])
            self.index_weight_scale = (self.index_head_dim**-0.5) * (self.index_num_heads**-0.5)
            k_norm_type = str(dsa_config.get("index_k_norm_type", "layernorm"))
            if k_norm_type != "layernorm":
                raise ValueError(f"MlaDsaAttention SM103 AOT requires index_k_norm_type='layernorm', got {k_norm_type!r}")
            self.indexer_k_norm = LayerNormFP32(self.index_head_dim, rms_norm_eps, device, bias=True)

        self._local_q_dim = self.local_num_heads * self.qk_head_dim
        self._index_q_dim = self.index_num_heads * self.index_head_dim

        # 合并全部 hidden_states 输入投影 [q_a(repl) | kv_a(repl) (| g_proj) (| indexer.wk(repl) | indexer.weights_proj(repl))]（16 对齐）。
        # 开启 MXFP8 时拆分 g_proj 为独立 ColumnParallelLinear 以单独量化，保持敏感的 q_a / kv_a / indexer 为 BF16。
        in_sizes: list[int] = [q_lora_rank, self.kv_latent_dim]
        in_repl: list[int] = [0, 1]
        self.g_proj_idx: Optional[int] = None
        self.g_proj: Optional[ColumnParallelLinear] = None
        if mla_use_output_gate:
            if separate_g_proj:
                self.g_proj = ColumnParallelLinear(hidden_size, num_heads * v_head_dim, dtype, device, bias=False)
            else:
                self.g_proj_idx = len(in_sizes)
                in_sizes.append(num_heads * v_head_dim)
        self.idx_wk_idx: Optional[int] = None
        self.idx_wp_idx: Optional[int] = None
        if self.has_dsa:
            self.idx_wk_idx = len(in_sizes)
            in_repl.append(self.idx_wk_idx)
            in_sizes.append(self.index_head_dim)
            self.idx_wp_idx = len(in_sizes)
            in_repl.append(self.idx_wp_idx)
            in_sizes.append(self.index_num_heads)
        self.in_proj = MergedColumnParallelLinear(
            hidden_size, in_sizes, dtype, device, replicated_indices=in_repl, pad_to=16
        )
        self.q_a_layernorm = RMSNorm(q_lora_rank, rms_norm_eps, dtype, device)
        self.kv_a_layernorm = RMSNorm(kv_lora_rank, rms_norm_eps, dtype, device)
        self.q_proj = MergedColumnParallelLinear(
            q_lora_rank,
            (num_heads * self.qk_head_dim, self._index_q_dim) if self.has_dsa else (num_heads * self.qk_head_dim,),
            dtype,
            device,
            replicated_indices=(1,) if self.has_dsa else (),
        )

        # 直接按权重吸收布局存储 kv_b_proj 拆分后的连续 [H_local, d_nope, 512] 与 [H_local, d_v, 512]（零额外显存）。
        self.w_uk = nn.Parameter(
            torch.empty((self.local_num_heads, qk_nope_head_dim, kv_lora_rank), dtype=dtype, device=device),
            requires_grad=False,
        )
        self.w_uv_t = nn.Parameter(
            torch.empty((self.local_num_heads, v_head_dim, kv_lora_rank), dtype=dtype, device=device),
            requires_grad=False,
        )
        self.o_proj = RowParallelLinear(num_heads * v_head_dim, hidden_size, dtype, device, bias=False)

    def load_kv_b_weight(self, loaded: torch.Tensor) -> None:
        expected_shape = (self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), self.kv_lora_rank)
        if tuple(loaded.shape) != expected_shape:
            raise ValueError(f"kv_b_proj weight shape mismatch: expected {expected_shape}, got {tuple(loaded.shape)}")
        lo = self.tp_rank * self.local_num_heads
        hi = lo + self.local_num_heads
        local = loaded.view(self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank)[lo:hi]
        self.w_uk.data.copy_(local[:, : self.qk_nope_head_dim, :].to(dtype=self.w_uk.dtype, device=self.w_uk.device))
        self.w_uv_t.data.copy_(
            local[:, self.qk_nope_head_dim :, :].to(dtype=self.w_uv_t.dtype, device=self.w_uv_t.device)
        )

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.FULL)

    def backend_key(self) -> tuple[Any, ...]:
        return (MlaDsaBackend, self.mla_kv_format, self.index_kv_format if self.has_dsa else None)

    def create_backend(
        self, layers: Sequence[AttentionLayerBase], dtype: torch.dtype, device: torch.device
    ) -> MlaDsaBackend:
        del dtype
        return MlaDsaBackend(
            num_layers=len(layers),
            mla_kv_format=self.mla_kv_format,
            index_kv_format=self.index_kv_format if self.has_dsa else None,
            index_topk=self.index_topk if self.has_dsa else 0,
            device=device,
        )

    def _prepare_q_mla(self, q_full: torch.Tensor, backend: MlaDsaBackend) -> torch.Tensor:
        q_nope, q_pe = q_full.split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)
        # 权重吸收：q_nope_abs[t, h, 512] = q_nope[t, h, 128] @ W_UK[h, 128, 512]；mla_q_concat_quant 原生吃转置步幅零拷贝。
        q_nope_abs = torch.bmm(q_nope.transpose(0, 1), self.w_uk).transpose(0, 1)
        return laoyao_ops.mla_q_concat_quant(q_nope_abs, q_pe, q_scale=backend.mla_q_scale)

    def _gate_and_out_proj(
        self,
        attn_out: torch.Tensor,
        gate: torch.Tensor,
        num_tokens: int,
    ) -> torch.Tensor:
        """Apply sigmoid output gate (fusing swizzled MXFP8 quant when `o_proj` is MXFP8) and `o_proj`."""
        flat = attn_out.reshape(num_tokens, self.local_num_heads * self.v_head_dim)
        if is_mxfp8_linear(self.o_proj):
            g_in = gate if (gate.stride(1) == 1 and (num_tokens <= 1 or (gate.stride(0) % 8) == 0)) else gate.contiguous()
            x_q, x_sf = laoyao_ops.mla_output_gate_mxfp8_quant(flat, g_in, swizzled=True)
            return self.o_proj(Mxfp8Activation(x_q, x_sf, swizzled=True))
        return self.o_proj(flat * torch.sigmoid(gate))

    def _finish_latent_output(
        self,
        latent_out: torch.Tensor,
        gate: Optional[torch.Tensor],
        num_tokens: int,
    ) -> torch.Tensor:
        if gate is not None and is_mxfp8_linear(self.o_proj):
            attn_out = laoyao_ops.mla_value_gate(latent_out, self.w_uv_t, None, w_uv_transposed=True)
            return self._gate_and_out_proj(attn_out, gate, num_tokens)
        attn_out = laoyao_ops.mla_value_gate(latent_out, self.w_uv_t, gate, w_uv_transposed=True)
        return self.o_proj(attn_out.reshape(num_tokens, self.local_num_heads * self.v_head_dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        *,
        prequant_mxfp8: Optional[Mxfp8Activation] = None,
    ) -> torch.Tensor:
        del positions
        num_tokens = hidden_states.shape[0]
        in_out = self.in_proj(hidden_states)
        q_a_raw = in_out[:, : self.q_lora_rank]
        kv_end = self.q_lora_rank + self.kv_latent_dim
        c_kv_raw = in_out[:, self.q_lora_rank : self.q_lora_rank + self.kv_lora_rank]
        k_pe = in_out[:, self.q_lora_rank + self.kv_lora_rank : kv_end]
        g_in = prequant_mxfp8 if prequant_mxfp8 is not None else hidden_states
        gate: Optional[torch.Tensor] = None
        if self.g_proj is None and self.g_proj_idx is not None:
            g_off = self.in_proj.offsets[self.g_proj_idx]
            gate = in_out[:, g_off : g_off + self.in_proj.shard_sizes[self.g_proj_idx]]

        ctx = get_forward_context()
        if ctx.is_profile:
            _ = self.q_a_layernorm(q_a_raw)
            if self.g_proj is not None:
                _ = self.g_proj(g_in)
            out = torch.empty(
                (num_tokens, self.local_num_heads * self.v_head_dim), dtype=in_out.dtype, device=in_out.device
            )
            return self.o_proj(out)
        ctx.wait_layer_ready(self.local_group_id, self.local_layer_idx)

        backend: MlaDsaBackend = ctx.attn_backends[self.local_group_id]  # type: ignore[assignment]
        meta = ctx.attn_metadata[self.local_group_id]

        if ctx.cp_meta is not None:
            assert backend.pcp_executor is not None
            idx_k_raw: Optional[torch.Tensor] = None
            idx_weights_pcp: Optional[torch.Tensor] = None
            if self.has_dsa:
                assert self.idx_wk_idx is not None and self.idx_wp_idx is not None
                wk_off = self.in_proj.offsets[self.idx_wk_idx]
                wp_off = self.in_proj.offsets[self.idx_wp_idx]
                idx_k_raw = in_out[:, wk_off : wk_off + self.index_head_dim]
                idx_weights_pcp = in_out[:, wp_off : wp_off + self.index_num_heads]
            latent_out = backend.pcp_executor.forward_layer(
                self, q_a_raw, c_kv_raw, k_pe, idx_k_raw, idx_weights_pcp, meta, ctx.cp_meta
            )
            if self.g_proj is not None:
                gate = self.g_proj(g_in)
            return self._finish_latent_output(latent_out, gate, num_tokens)

        if backend.hisparse_executor is not None and not meta.is_decode:
            assert self.has_dsa and self.idx_wk_idx is not None and self.idx_wp_idx is not None
            wk_off = self.in_proj.offsets[self.idx_wk_idx]
            wp_off = self.in_proj.offsets[self.idx_wp_idx]
            latent_out = backend.hisparse_executor.forward_prefill_layer(
                self,
                q_a_raw,
                c_kv_raw,
                k_pe,
                in_out[:, wk_off : wk_off + self.index_head_dim],
                in_out[:, wp_off : wp_off + self.index_num_heads],
                meta,
            )
            if self.g_proj is not None:
                gate = self.g_proj(g_in)
            return self._finish_latent_output(latent_out, gate, num_tokens)

        mla_cache = backend.mla_caches[self.local_layer_idx]

        idx_q: Optional[torch.Tensor] = None
        idx_weights: Optional[torch.Tensor] = None
        if self.has_dsa:
            assert self.idx_wk_idx is not None and self.idx_wp_idx is not None
            wk_off = self.in_proj.offsets[self.idx_wk_idx]
            wp_off = self.in_proj.offsets[self.idx_wp_idx]
            idx_k_raw = in_out[:, wk_off : wk_off + self.index_head_dim]
            idx_weights = in_out[:, wp_off : wp_off + self.index_num_heads]
            idx_cache = backend.idx_caches[self.local_layer_idx]
            q_latent, _ = laoyao_ops.dsa_fused_prologue(
                q_a_raw,
                c_kv_raw,
                k_pe,
                idx_k_raw,
                self.q_a_layernorm.weight,
                self.kv_a_layernorm.weight,
                self.indexer_k_norm.weight,  # type: ignore[union-attr]
                self.indexer_k_norm.bias,  # type: ignore[union-attr]
                self.rms_norm_eps,
                None,
                mla_cache,
                meta.slot_mapping,
                idx_cache,
                meta.idx_slot_mapping,
                mla_kv_format=backend.mla_kv_format,
                index_kv_format=backend.index_kv_format,
                mla_k_scale=backend.mla_k_scale,
            )
            q_out = self.q_proj(q_latent)
            q_full = q_out[:, : self._local_q_dim].unflatten(1, (self.local_num_heads, self.qk_head_dim))
            idx_q = q_out[:, self._local_q_dim : self._local_q_dim + self._index_q_dim].unflatten(
                1, (self.index_num_heads, self.index_head_dim)
            )
        else:
            q_latent, c_kv = laoyao_ops.fused_q_kv_rmsnorm(
                q_a_raw, c_kv_raw, self.q_a_layernorm.weight, self.kv_a_layernorm.weight, eps=self.rms_norm_eps
            )
            laoyao_ops.mla_kv_cache_insert(
                c_kv,
                k_pe,
                mla_cache,
                meta.slot_mapping,
                kv_format=backend.mla_kv_format,
                k_scale=backend.mla_k_scale,
            )
            q_full = self.q_proj(q_latent).view(num_tokens, self.local_num_heads, self.qk_head_dim)

        overlap_g = (
            self.g_proj is not None
            and meta.is_decode
            and num_tokens <= _GATE_OVERLAP_MAX_TOKENS
            and ctx.aux_stream is not None
        )
        if overlap_g:
            assert self.g_proj is not None and ctx.aux_stream is not None
            if isinstance(g_in, Mxfp8Activation):
                g_in.q.record_stream(ctx.aux_stream)
                g_in.sf.record_stream(ctx.aux_stream)
            else:
                g_in.record_stream(ctx.aux_stream)
            attn_out, gate = backend.forward_mla(
                q_full, idx_q, idx_weights, self, meta, ctx, g_proj_fn=lambda: self.g_proj(g_in)  # type: ignore[misc]
            )
            assert gate is not None
            gate.record_stream(torch.cuda.current_stream(gate.device))
            return self._gate_and_out_proj(attn_out, gate, num_tokens)

        if self.g_proj is not None:
            gate = self.g_proj(g_in)
        latent_out, _ = backend.forward_mla(q_full, idx_q, idx_weights, self, meta, ctx)
        return self._finish_latent_output(latent_out, gate, num_tokens)


class MlaDsaBackend(AttentionBackend, PagedBlockTableMixin):
    """Owns separate Layer-First MLA_KV and INDEXER_K pools (and optional PCP / HiSparse executors)."""

    def __init__(
        self,
        num_layers: int,
        mla_kv_format: KVCacheFormat,
        index_kv_format: Optional[KVCacheFormat],
        device: torch.device,
        *,
        index_topk: int = 0,
    ) -> None:
        self._num_layers = num_layers
        self.mla_kv_format = mla_kv_format
        self.index_kv_format = index_kv_format
        self.index_topk = index_topk
        self.device = device

        self._mla_row_bytes = _mla_row_bytes(mla_kv_format)
        self._idx_row_bytes = _idx_row_bytes(index_kv_format) if index_kv_format is not None else 0
        self.mla_q_scale: Optional[torch.Tensor] = (
            torch.ones((1,), dtype=torch.float32, device=device)
            if mla_kv_format == KVCacheFormat.FP8_E4M3
            else None
        )
        self.mla_k_scale: Optional[torch.Tensor] = (
            torch.ones((1,), dtype=torch.float32, device=device)
            if mla_kv_format == KVCacheFormat.FP8_E4M3
            else None
        )

        self.mla_caches: list[torch.Tensor] = []
        self.idx_caches: list[torch.Tensor] = []
        self.mla_raw_pools: list[torch.Tensor] = []
        self.idx_raw_pools: list[torch.Tensor] = []
        self._idx_table: Optional[PagedBlockTable] = None
        self.idx_block_table: Optional[torch.Tensor] = None
        self._q_offsets_cache: dict[int, torch.Tensor] = {}
        self.pcp_executor: Optional[PcpMlaDsaExecutor] = (
            PcpMlaDsaExecutor(self) if get_parallel_state().cp_size > 1 else None
        )
        self.hisparse_executor: Any = None

    @property
    def hisparse_enabled(self) -> bool:
        return self.hisparse_executor is not None

    def configure_hisparse(
        self, *, max_reqs: int, decode_tokens_per_req: int, hot_tokens_per_req: int = 0
    ) -> None:
        from laoyao_infer.attention.hisparse_mla import HiSparseMlaExecutor

        self.hisparse_executor = HiSparseMlaExecutor(
            self,
            max_reqs=max_reqs,
            decode_tokens_per_req=decode_tokens_per_req,
            hot_tokens_per_req=hot_tokens_per_req,
        )

    def cache_group_spec(self) -> CacheGroupSpec:
        return CacheGroupSpec(CacheGroupKind.FULL)

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def tp_shared_kv(self) -> bool:
        return True

    def _page_layout(self, page_size: int) -> tuple[int, int]:
        mla_page_bytes = _align16(page_size * self._mla_row_bytes)
        idx_page_bytes = _align16(page_size * self._idx_row_bytes) if self._idx_row_bytes > 0 else 0
        return mla_page_bytes, idx_page_bytes

    def page_bytes_per_layer(self, page_size: int) -> int:
        mla_b, idx_b = self._page_layout(page_size)
        return mla_b + idx_b

    def group_pool_specs(self, page_size: int) -> list[GroupPoolSpec]:
        mla_b, idx_b = self._page_layout(page_size)
        specs = [
            GroupPoolSpec(
                cache_group=CacheGroupSpec(CacheGroupKind.FULL),
                num_layers=self._num_layers,
                page_bytes_per_layer=mla_b,
                tp_shared_dram=True,
                primary_tier=PoolTier.HOST_DRAM if self.hisparse_enabled else PoolTier.DEVICE_HBM,
            )
        ]
        if idx_b > 0:
            specs.append(
                GroupPoolSpec(
                    cache_group=CacheGroupSpec(CacheGroupKind.FULL),
                    num_layers=self._num_layers,
                    page_bytes_per_layer=idx_b,
                    tp_shared_dram=True,
                    primary_tier=PoolTier.DEVICE_HBM,
                )
            )
        return specs

    def profile_workspace_bytes(self, max_decode_bs: int, max_model_len: int, page_size: int) -> int:
        ws = 0
        if self.hisparse_executor is not None:
            ws += self.hisparse_executor.profile_workspace_bytes(max_model_len, page_size)
        if get_parallel_state().cp_size > 1:
            # 24 层共享单块逻辑页 AllGatherKV 工作区。
            ws += (math.ceil(max_model_len / page_size) + 1) * self.page_bytes_per_layer(page_size)
        if self.index_kv_format is None or max_decode_bs <= 0:
            return ws
        max_logits_len = max(1, math.ceil(max_model_len / page_size)) * page_size
        if max_logits_len <= self.index_topk:
            return ws
        return ws + min(max_decode_bs * max_logits_len * 2, _DSA_DECODE_LOGITS_BUDGET_BYTES)

    def init_pool(self, hbm_pool: PhysicalKVPool, page_size: int, max_reqs: int, max_model_len: int) -> None:
        self.init_pools([hbm_pool], page_size, max_reqs, max_model_len)

    def _build_mla_views(self, raw_layers: Sequence[torch.Tensor], page_size: int) -> list[torch.Tensor]:
        views: list[torch.Tensor] = []
        for raw in raw_layers:
            num_slots, stride_bytes = raw.shape
            if self.mla_kv_format == KVCacheFormat.BF16:
                raw_bf16 = raw.view(torch.bfloat16)
                views.append(
                    torch.as_strided(
                        raw_bf16,
                        (num_slots, page_size, _MLA_LATENT_DIM),
                        (stride_bytes // 2, _MLA_LATENT_DIM, 1),
                        storage_offset=raw_bf16.storage_offset(),
                    )
                )
            else:
                views.append(
                    torch.as_strided(
                        raw,
                        (num_slots, page_size, self._mla_row_bytes),
                        (stride_bytes, self._mla_row_bytes, 1),
                        storage_offset=raw.storage_offset(),
                    )
                )
        return views

    def init_pools(
        self, pools: Sequence[PhysicalKVPool], page_size: int, max_reqs: int, max_model_len: int
    ) -> None:
        expected = 2 if self._idx_row_bytes > 0 else 1
        if len(pools) != expected:
            raise ValueError(f"MlaDsaBackend expected {expected} pool(s), got {len(pools)}")

        ps = get_parallel_state()
        max_blocks_override = (
            max(1, math.ceil(math.ceil((max_model_len + 16) / page_size) / ps.cp_size))
            if ps.cp_size > 1
            else None
        )
        self._init_block_table(max_reqs, max_model_len, page_size, self.device, max_blocks_override=max_blocks_override)
        mla_pool = pools[0]
        self.mla_raw_pools = [mla_pool.layer_tensor(l_idx) for l_idx in range(self._num_layers)]

        if self._idx_row_bytes > 0:
            self._idx_table = PagedBlockTable(
                max_reqs, max_model_len, page_size, self.device, max_blocks_override=max_blocks_override
            )
            self.idx_block_table = self._idx_table.table
            idx_pool = pools[1]
            self.idx_raw_pools = [idx_pool.layer_tensor(l_idx) for l_idx in range(self._num_layers)]
            self.idx_caches = []
            idx_stride = idx_pool.page_bytes_per_layer
            idx_slots = idx_pool.total_slots
            for raw_idx in self.idx_raw_pools:
                self.idx_caches.append(
                    torch.as_strided(
                        raw_idx,
                        (idx_slots, page_size, self._idx_row_bytes),
                        (idx_stride, self._idx_row_bytes, 1),
                        storage_offset=raw_idx.storage_offset(),
                    )
                )
        else:
            self._idx_table = None
            self.idx_block_table = None
            self.idx_raw_pools = []
            self.idx_caches = []

        if self.hisparse_executor is not None:
            self.hisparse_executor.init_pools(mla_pool, page_size, max_reqs, max_model_len)
            self.mla_caches = self._build_mla_views(self.hisparse_executor.gpu_slab_layers, page_size)
        else:
            self.mla_caches = self._build_mla_views(self.mla_raw_pools, page_size)

    def release_pool(self) -> None:
        self.mla_caches = []
        self.idx_caches = []
        self.mla_raw_pools = []
        self.idx_raw_pools = []
        self._idx_table = None
        self.idx_block_table = None
        if self.pcp_executor is not None:
            self.pcp_executor.release()
        if self.hisparse_executor is not None:
            self.hisparse_executor.release()

    def prepare_pcp_metadata(self, global_batch: StepBatch, pcp_layout: PcpStepLayout) -> PcpMlaDsaMetadata:
        assert self.pcp_executor is not None
        return self.pcp_executor.prepare_metadata(global_batch, pcp_layout, self.block_table, self.idx_block_table)

    def free_slots(self, freed_slots: list[int]) -> None:
        self._free_block_table_slots(freed_slots)
        if self._idx_table is not None:
            self._idx_table.free_slots(freed_slots)
        if self.hisparse_executor is not None:
            self.hisparse_executor.free_slots(freed_slots)

    def apply_deltas(self, deltas: list[tuple[int, bool, GroupSlotDelta]]) -> None:
        self._apply_full_deltas(deltas)
        if self.hisparse_executor is not None:
            self.hisparse_executor.on_mla_deltas(deltas)

    def apply_deltas_for_sub_group(
        self, sub_idx: int, deltas: list[tuple[int, bool, GroupSlotDelta]]
    ) -> None:
        if sub_idx == 0:
            self.apply_deltas(deltas)
        elif sub_idx == 1:
            if self._idx_table is None:
                raise RuntimeError("received INDEXER_K deltas on MlaDsaBackend without DSA")
            self._idx_table.apply_full_deltas(deltas)
        else:
            raise IndexError(f"MlaDsaBackend invalid sub_idx={sub_idx}")

    def _get_q_offsets(self, q_len: int) -> torch.Tensor:
        t = self._q_offsets_cache.get(q_len)
        if t is None:
            t = torch.arange(q_len, dtype=torch.int32, device=self.device)
            self._q_offsets_cache[q_len] = t
        return t

    def prepare_metadata(self, batch: StepBatch) -> MlaDsaMetadata:
        q_per_req = batch.q_per_req if batch.is_decode else 1
        max_seq_len = max(batch.seq_lens_cpu) if batch.seq_lens_cpu else 0
        max_active_blocks = min(
            self.max_blocks_per_req,
            max(1, (max_seq_len + (q_per_req if batch.is_decode else 0) + self.page_size - 1) // self.page_size),
        )
        req_slots_l = batch.req_slots.long()
        bt_active = (
            self.block_table[:0]
            if self.hisparse_executor is not None
            else self.block_table.index_select(0, req_slots_l)[:, :max_active_blocks].contiguous()
        )

        idx_slot_mapping: Optional[torch.Tensor] = None
        idx_bt_active: Optional[torch.Tensor] = None
        if self._idx_table is not None:
            idx_pb, idx_off = self._idx_table.compute_block_offsets(batch)
            idx_slot_mapping = (idx_pb * self.page_size + idx_off).to(torch.int32).contiguous()
            if batch.slot_valid_mask is not None:
                idx_slot_mapping = torch.where(batch.slot_valid_mask, idx_slot_mapping, -1).contiguous()
            idx_bt_active = self._idx_table.table.index_select(0, req_slots_l)[:, :max_active_blocks].contiguous()

        uniform_q_len = len(set(batch.q_lens_cpu)) <= 1
        hisparse_meta: Any = None
        if self.hisparse_executor is not None:
            slot_mapping, hisparse_meta = self.hisparse_executor.prepare_eager_metadata(batch)
        else:
            phys_blocks, block_offsets = self._compute_block_offsets(batch)
            slot_mapping = (phys_blocks * self.page_size + block_offsets).to(torch.int32).contiguous()
            if batch.slot_valid_mask is not None:
                slot_mapping = torch.where(batch.slot_valid_mask, slot_mapping, -1).contiguous()

        if batch.is_decode:
            return MlaDsaMetadata(
                slot_mapping=slot_mapping,
                seq_lens=batch.seq_lens,
                positions=batch.positions,
                block_table_active=bt_active,
                idx_slot_mapping=idx_slot_mapping,
                idx_block_table_active=idx_bt_active,
                is_decode=True,
                uniform_q_len=True,
                max_seq_len_cpu=max_seq_len,
                q_per_req=q_per_req,
                hisparse_meta=hisparse_meta,
            )

        q_tok_to_seq: list[int] = []
        kv_tok_to_seq: list[int] = []
        cu_kv: list[int] = [0]
        ks_list: list[int] = []
        ke_list: list[int] = []
        for i, (ql, sl) in enumerate(zip(batch.q_lens_cpu, batch.seq_lens_cpu)):
            kv_base = cu_kv[-1]
            cu_kv.append(kv_base + sl)
            kv_tok_to_seq.extend([i] * sl)
            start_pos = sl - ql
            for p in range(start_pos, sl):
                q_tok_to_seq.append(i)
                ks_list.append(kv_base)
                ke_list.append(kv_base + p + 1)

        dev = self.device
        return MlaDsaMetadata(
            slot_mapping=slot_mapping,
            seq_lens=batch.seq_lens,
            positions=batch.positions,
            block_table_active=bt_active,
            idx_slot_mapping=idx_slot_mapping,
            idx_block_table_active=idx_bt_active,
            is_decode=False,
            uniform_q_len=uniform_q_len,
            max_seq_len_cpu=max_seq_len,
            q_token_to_seq=torch.tensor(q_tok_to_seq, dtype=torch.int32, device=dev),
            cu_kv_lens=torch.tensor(cu_kv, dtype=torch.int32, device=dev),
            kv_token_to_seq=torch.tensor(kv_tok_to_seq, dtype=torch.int32, device=dev),
            cu_seqlen_ks=torch.tensor(ks_list, dtype=torch.int32, device=dev),
            cu_seqlen_ke=torch.tensor(ke_list, dtype=torch.int32, device=dev),
            hisparse_meta=hisparse_meta,
        )

    def init_cuda_graph_state(self, max_bs: int, q_per_req: int = 1) -> None:
        self._cg_q_per_req = q_per_req
        max_tok = max_bs * q_per_req
        self._cg_slot_mapping = torch.full((max_tok,), -1, dtype=torch.int32, device=self.device)
        self._cg_block_table = (
            torch.empty((0, 0), dtype=torch.int32, device=self.device)
            if self.hisparse_executor is not None
            else torch.zeros((max_bs, self.max_blocks_per_req), dtype=torch.int32, device=self.device)
        )
        self._cg_idx_slot_mapping: Optional[torch.Tensor] = (
            torch.full((max_tok,), -1, dtype=torch.int32, device=self.device) if self._idx_table is not None else None
        )
        self._cg_idx_block_table: Optional[torch.Tensor] = (
            torch.zeros((max_bs, self.max_blocks_per_req), dtype=torch.int32, device=self.device)
            if self._idx_table is not None
            else None
        )
        self._cg_req_ids = torch.arange(max_bs, dtype=torch.int32, device=self.device).repeat_interleave(q_per_req)
        self._get_q_offsets(q_per_req)
        if self.hisparse_executor is not None:
            self.hisparse_executor.init_cuda_graph_state(max_bs, q_per_req)

    def prepare_metadata_for_capture(self, bs: int, static_batch: StepBatch) -> MlaDsaMetadata:
        # slot_mapping=-1 令 prologue/kv_insert 跳过写入；seq_lens=0 令 indexer/mla 跳过计算并输出 0。
        q = self._cg_q_per_req
        n_tok = bs * q
        self._cg_slot_mapping[:n_tok].fill_(-1)
        if self.hisparse_executor is None:
            self._cg_block_table[:bs].zero_()
        idx_sm = None
        idx_bt = None
        if self._cg_idx_slot_mapping is not None and self._cg_idx_block_table is not None:
            self._cg_idx_slot_mapping[:n_tok].fill_(-1)
            self._cg_idx_block_table[:bs].zero_()
            idx_sm = self._cg_idx_slot_mapping[:n_tok]
            idx_bt = self._cg_idx_block_table[:bs]
        hisparse_meta = (
            self.hisparse_executor.prepare_metadata_for_capture(bs)
            if self.hisparse_executor is not None
            else None
        )
        return MlaDsaMetadata(
            slot_mapping=self._cg_slot_mapping[:n_tok],
            seq_lens=static_batch.seq_lens,
            positions=static_batch.positions,
            block_table_active=self._cg_block_table if self.hisparse_executor is not None else self._cg_block_table[:bs],
            idx_slot_mapping=idx_sm,
            idx_block_table_active=idx_bt,
            is_decode=True,
            uniform_q_len=True,
            max_seq_len_cpu=self.max_blocks_per_req * self.page_size,
            q_per_req=q,
            decode_req_ids=self._cg_req_ids[:n_tok],
            hisparse_meta=hisparse_meta,
        )

    def derive_graph_metadata(self, bs: int, static_batch: StepBatch) -> None:
        """Derive MLA/Indexer slot_mapping & block tables purely on GPU inside CUDA Graph capture."""
        q = self._cg_q_per_req
        n_tok = bs * q
        req_slots_l = static_batch.req_slots.long()
        tok_slots = req_slots_l if q == 1 else req_slots_l.repeat_interleave(q)
        logical_block = torch.div(static_batch.positions, self.page_size, rounding_mode="floor").long()
        block_offset = torch.remainder(static_batch.positions, self.page_size).long()
        valid_mask = tok_slots > 0
        if static_batch.slot_valid_mask is not None:
            valid_mask = valid_mask & static_batch.slot_valid_mask

        if self.hisparse_executor is not None:
            mla_slot_map = self.hisparse_executor.compute_tail_slot_mapping(
                tok_slots, logical_block, block_offset, static_batch.slot_valid_mask
            )
            self.hisparse_executor.derive_graph_metadata(bs, req_slots_l, static_batch.positions)
        else:
            phys_block = self.block_table[tok_slots, logical_block]
            mla_slot_map = torch.where(valid_mask, (phys_block * self.page_size + block_offset).to(torch.int32), -1)
            torch.index_select(self.block_table, 0, req_slots_l, out=self._cg_block_table[:bs])
        self._cg_slot_mapping[:n_tok].copy_(mla_slot_map)

        if (
            self._idx_table is not None
            and self._cg_idx_slot_mapping is not None
            and self._cg_idx_block_table is not None
        ):
            idx_pb = self._idx_table.table[tok_slots, logical_block]
            idx_sm = torch.where(valid_mask, (idx_pb * self.page_size + block_offset).to(torch.int32), -1)
            self._cg_idx_slot_mapping[:n_tok].copy_(idx_sm)
            torch.index_select(self._idx_table.table, 0, req_slots_l, out=self._cg_idx_block_table[:bs])

    def _quant_indexer_q(
        self, idx_q: torch.Tensor, idx_weights: torch.Tensor, weight_scale: float
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        res = laoyao_ops.dsa_indexer_q_quant_fold(
            idx_q, idx_weights, weight_scale, quant_format=self.index_kv_format  # type: ignore[arg-type]
        )
        if self.index_kv_format == KVCacheFormat.MXFP4:
            q_idx, q_sc, w_fold = res  # type: ignore[misc]
            return q_idx, q_sc, w_fold
        q_idx, w_fold = res  # type: ignore[misc]
        return q_idx, None, w_fold

    def _run_sparse_mla(
        self,
        q_mla: torch.Tensor,
        mla_cache: torch.Tensor,
        req_ids: torch.Tensor,
        bt: torch.Tensor,
        topk_logical: torch.Tensor,
        sm_scale: float,
    ) -> torch.Tensor:
        phys_topk, valid_counts = laoyao_ops.sparse_mla_index_remap(
            req_ids, bt, topk_logical, block_size=self.page_size, compact_to_front=True
        )
        return laoyao_ops.sparse_mla_fwd(
            q_mla,
            mla_cache,
            phys_topk,
            kv_format=self.mla_kv_format,
            valid_counts=valid_counts,
            q_scale=self.mla_q_scale,
            k_scale=self.mla_k_scale,
            sm_scale=sm_scale,
            block_size=self.page_size,
        )

    def _decode_per_tok_meta(self, meta: MlaDsaMetadata, bs: int) -> tuple[torch.Tensor, torch.Tensor]:
        q_len = meta.q_per_req
        per_tok_seq_lens = (
            meta.seq_lens
            if q_len == 1
            else (meta.seq_lens.unsqueeze(1) - q_len + 1 + self._get_q_offsets(q_len).unsqueeze(0))
            .clamp(min=0)
            .reshape(-1)
            .contiguous()
        )
        req_ids = (
            meta.decode_req_ids
            if meta.decode_req_ids is not None
            else torch.arange(bs, dtype=torch.int32, device=self.device).repeat_interleave(q_len)
        )
        return per_tok_seq_lens, req_ids

    def _score_decode_topk(
        self,
        idx_q: torch.Tensor,
        idx_weights: torch.Tensor,
        layer: MlaDsaAttention,
        meta: MlaDsaMetadata,
        idx_bt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx_cache = self.idx_caches[layer.local_layer_idx]
        q_idx, q_sc, w_fold = self._quant_indexer_q(idx_q, idx_weights, layer.index_weight_scale)
        bs = idx_bt.shape[0]
        q_len = meta.q_per_req
        row_bytes = idx_bt.shape[1] * self.page_size * 2  # bfloat16 logits
        per_tok_seq_lens, req_ids = self._decode_per_tok_meta(meta, bs)

        def _score_and_topk(s: int, e: int, out_topk: Optional[torch.Tensor] = None) -> torch.Tensor:
            ts, te = s * q_len, e * q_len
            logits_c = laoyao_ops.dsa_indexer_mqa_logits_paged(
                q_idx[ts:te],
                idx_cache,
                w_fold[ts:te],
                meta.seq_lens[s:e],
                idx_bt[s:e],
                q_scales=None if q_sc is None else q_sc[ts:te],
                kv_format=self.index_kv_format,
                next_n=q_len,
                causal_verify=True,
                skip_short_threshold=layer.index_topk,
                out_dtype=torch.bfloat16,
            )
            return laoyao_ops.dsa_topk_select(
                logits_c, seq_lens=per_tok_seq_lens[ts:te], top_k=layer.index_topk, out=out_topk
            )

        req_row_bytes = q_len * row_bytes
        if bs * req_row_bytes <= _DSA_DECODE_LOGITS_BUDGET_BYTES:
            topk = _score_and_topk(0, bs)
        else:
            chunk_reqs = max(1, _DSA_DECODE_LOGITS_BUDGET_BYTES // req_row_bytes)
            topk = torch.empty((bs * q_len, layer.index_topk), dtype=torch.int32, device=self.device)
            for s in range(0, bs, chunk_reqs):
                e = min(s + chunk_reqs, bs)
                _score_and_topk(s, e, out_topk=topk[s * q_len : e * q_len])
        return topk, req_ids

    def _score_prefill_topk(
        self,
        idx_q: torch.Tensor,
        idx_weights: torch.Tensor,
        layer: MlaDsaAttention,
        meta: MlaDsaMetadata,
        idx_bt: torch.Tensor,
    ) -> torch.Tensor:
        idx_cache = self.idx_caches[layer.local_layer_idx]
        q_idx, q_sc, w_fold = self._quant_indexer_q(idx_q, idx_weights, layer.index_weight_scale)
        k_gath, k_sc = laoyao_ops.dsa_indexer_k_gather(
            idx_cache, idx_bt, meta.cu_kv_lens, meta.kv_token_to_seq, meta.seq_lens, kv_format=self.index_kv_format  # type: ignore[arg-type]
        )
        if layer.index_num_heads == _DSA_FUSED_PREFILL_HEADS:
            return laoyao_ops.dsa_fused_mqa_topk_prefill(
                q_idx,
                k_gath,
                k_sc,
                w_fold,
                meta.cu_seqlen_ks,  # type: ignore[arg-type]
                meta.cu_seqlen_ke,  # type: ignore[arg-type]
                q_scales=q_sc,
                kv_format=self.index_kv_format,  # type: ignore[arg-type]
                top_k=layer.index_topk,
            )
        logits = laoyao_ops.dsa_indexer_mqa_logits_prefill(
            q_idx,
            k_gath,
            k_sc,
            w_fold,
            meta.cu_seqlen_ks,  # type: ignore[arg-type]
            meta.cu_seqlen_ke,  # type: ignore[arg-type]
            q_scales=q_sc,
            kv_format=self.index_kv_format,  # type: ignore[arg-type]
            max_seqlen_k=meta.max_seq_len_cpu,
        )
        row_starts = torch.zeros_like(meta.cu_seqlen_ks)  # type: ignore[arg-type]
        row_ends = meta.cu_seqlen_ke - meta.cu_seqlen_ks  # type: ignore[operator]
        return laoyao_ops.dsa_topk_select(logits, row_starts, row_ends, top_k=layer.index_topk)

    @staticmethod
    def _finish_phase2(
        latent_fn: Callable[[], torch.Tensor],
        layer: MlaDsaAttention,
        ctx: ForwardContext,
        g_proj_fn: Optional[Callable[[], torch.Tensor]],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """When `g_proj_fn` is set, overlap Phase 2 (MLA + W_UV on main || g_proj on aux_stream)."""
        if g_proj_fn is None:
            return latent_fn(), None
        return ctx.fork_join(
            lambda: laoyao_ops.mla_value_gate(latent_fn(), layer.w_uv_t, None, w_uv_transposed=True),
            g_proj_fn,
        )

    def forward_mla(
        self,
        q_full: torch.Tensor,
        idx_q: Optional[torch.Tensor],
        idx_weights: Optional[torch.Tensor],
        layer: MlaDsaAttention,
        meta: MlaDsaMetadata,
        ctx: ForwardContext,
        *,
        g_proj_fn: Optional[Callable[[], torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.hisparse_executor is not None:
            return self.hisparse_executor.forward_mla(q_full, idx_q, idx_weights, layer, meta, ctx, g_proj_fn=g_proj_fn)

        mla_cache = self.mla_caches[layer.local_layer_idx]
        bt = meta.block_table_active
        idx_bt = meta.idx_block_table_active if meta.idx_block_table_active is not None else bt
        use_dsa_sparse = layer.has_dsa and meta.max_seq_len_cpu > layer.index_topk

        # 1. 短上下文（<= index_topk 且非 FP8_DS_MLA）统一 batch 或纯 Decode：直走单核 dense_mla_fwd（跳过 Indexer）。
        if not use_dsa_sparse and meta.uniform_q_len and self.mla_kv_format != KVCacheFormat.FP8_DS_MLA:
            q_mla = layer._prepare_q_mla(q_full, self)
            return self._finish_phase2(
                lambda: laoyao_ops.dense_mla_fwd(
                    q_mla,
                    mla_cache,
                    bt,
                    meta.seq_lens,
                    kv_format=self.mla_kv_format,
                    sm_scale=layer.scale,
                    q_scale=self.mla_q_scale,
                    k_scale=self.mla_k_scale,
                    causal=True,
                ),
                layer,
                ctx,
                g_proj_fn,
            )

        # 2. 长上下文纯 Decode（> index_topk 或 FP8_DS_MLA）：
        #    Phase 1: DSA Indexer (main) || W_UK+q_quant (aux)；Phase 2: Sparse MLA+W_UV (main) || g_proj (aux)。
        if meta.is_decode and layer.has_dsa:
            assert idx_q is not None and idx_weights is not None
            aux_stream = ctx.aux_stream
            main_stream = torch.cuda.current_stream(self.device)
            if aux_stream is not None:
                q_full.record_stream(aux_stream)
            (topk, req_ids), q_mla = ctx.fork_join(
                lambda: self._score_decode_topk(idx_q, idx_weights, layer, meta, idx_bt),
                lambda: layer._prepare_q_mla(q_full, self),
            )
            if aux_stream is not None:
                q_mla.record_stream(main_stream)
            return self._finish_phase2(
                lambda: self._run_sparse_mla(q_mla, mla_cache, req_ids, bt, topk, layer.scale),
                layer,
                ctx,
                g_proj_fn,
            )

        q_mla = layer._prepare_q_mla(q_full, self)
        # 3. 变长短上下文（如 Chunked/Mixed 批内各请求 q_len 不等，或无 DSA 的 FP8_DS_MLA）：直接构造因果逻辑索引走 sparse_mla_fwd。
        if not use_dsa_sparse:
            cols = torch.arange(meta.max_seq_len_cpu, dtype=torch.int32, device=self.device).unsqueeze(0)
            if meta.is_decode:
                per_tok_seq_lens, req_ids = self._decode_per_tok_meta(meta, bt.shape[0])
                topk_dense = torch.where(cols < per_tok_seq_lens.unsqueeze(1), cols, -1)
            else:
                topk_dense = torch.where(cols <= meta.positions.unsqueeze(1), cols, -1)
                req_ids = meta.q_token_to_seq  # type: ignore[assignment]
            return self._finish_phase2(
                lambda: self._run_sparse_mla(q_mla, mla_cache, req_ids, bt, topk_dense, layer.scale),
                layer,
                ctx,
                g_proj_fn,
            )

        # 4. 长上下文 Prefill / Chunked Prefill / Mixed（> index_topk）：完整 DSA Prefill 链 -> Sparse MLA。
        assert idx_q is not None and idx_weights is not None
        topk = self._score_prefill_topk(idx_q, idx_weights, layer, meta, idx_bt)
        return self._finish_phase2(
            lambda: self._run_sparse_mla(q_mla, mla_cache, meta.q_token_to_seq, bt, topk, layer.scale),  # type: ignore[arg-type]
            layer,
            ctx,
            g_proj_fn,
        )

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
        raise NotImplementedError("MlaDsaAttention calls MlaDsaBackend.forward_mla directly")
