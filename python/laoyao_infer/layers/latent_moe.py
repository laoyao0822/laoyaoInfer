"""Dense gated MLP and Kimi-K3 Latent MXFP4 MoE layers backed by laoyaoOps SM103 AOT kernels."""

from __future__ import annotations

from typing import Any, Optional, Union

import laoyao_ops
import torch
import torch.nn as nn

from laoyao_infer.distributed.parallel_state import (
    DP_SHARED_GEMM_RS_MAX_CTAS,
    PCP_WEIGHT_AG_MAX_CTAS,
    PingPongMcBuffer,
    get_parallel_state,
)
from laoyao_infer.ipc.wire_codec import EpStepMeta
from laoyao_infer.layers.activation import SiLUAndMul, SiTUAndMul
from laoyao_infer.layers.linear import MergedColumnParallelLinear, ReplicatedLinear, RowParallelLinear
from laoyao_infer.layers.mxfp8_proj import Mxfp8Activation, is_mxfp8_linear, pad_mxfp8_rows
from laoyao_infer.layers.norm import RMSNorm
from laoyao_infer.worker.forward_context import ForwardContext, get_forward_context

_DEFAULT_MOE_DECODE_MAX_TOKENS = 128
_DP_STAGE1_3WAY_MAX_TOKENS = 512
_DP_STAGE1_AG_MAIN_MIN_TOKENS = 64


def build_shared_weight_ag_dst_idx(ep_size: int, i_local: int, device: torch.device) -> torch.Tensor:
    """Build global Direct-Scatter row map packing `[ep, 3*i_local]` -> `[w_gu (ep*2*i_local); w_down_t (ep*i_local)]`."""
    idx = torch.empty((ep_size, 3 * i_local), dtype=torch.int32)
    gu_total = ep_size * 2 * i_local
    for r in range(ep_size):
        idx[r, : 2 * i_local] = torch.arange(r * 2 * i_local, (r + 1) * 2 * i_local, dtype=torch.int32)
        idx[r, 2 * i_local :] = torch.arange(gu_total + r * i_local, gu_total + (r + 1) * i_local, dtype=torch.int32)
    return idx.reshape(-1).to(device=device)


def swizzle_mxfp4_scales(scale_2d: torch.Tensor) -> torch.Tensor:
    """Pack linear `[N, G]` uint8 UE8M0 scales into Blackwell `SWIZZLE_32_4_4` 128x4 layout.

    Requires `N % 128 == 0` and `G % 4 == 0` so gate/up blocks (`[I, G]`) swizzle independently
    with zero cross-block dependency.
    """
    if scale_2d.ndim != 2 or scale_2d.dtype != torch.uint8:
        raise ValueError(f"expected 2D uint8 scale tensor, got shape={tuple(scale_2d.shape)}, dtype={scale_2d.dtype}")
    n, g = scale_2d.shape
    if n == 0 or (n % 128) != 0 or g == 0 or (g % 4) != 0:
        raise ValueError(f"swizzle_mxfp4_scales requires N % 128 == 0 and G % 4 == 0, got {(n, g)}")
    # [N//128, 4, 32, G//4, 4] -> permute to [N//128, G//4, 32, 4, 4] matching SWIZZLE_32_4_4.
    return (
        scale_2d.contiguous()
        .view(n // 128, 4, 32, g // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(n, g)
    )


class DenseMLP(nn.Module):
    """Sharded gated dense MLP supporting `situ` and `silu` activations across TP or EP."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        activation: str = "situ",
        situ_beta: float = 4.0,
        situ_linear_beta: Optional[float] = 25.0,
        reduce_results: bool = True,
        shard_rank: Optional[int] = None,
        shard_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            (intermediate_size, intermediate_size),
            dtype,
            device,
            shard_rank=shard_rank,
            shard_size=shard_size,
        )
        self.local_intermediate_size = self.gate_up_proj.shard_sizes[0]
        if activation == "situ":
            self.act: nn.Module = SiTUAndMul(beta=situ_beta, linear_beta=situ_linear_beta)
        elif activation == "silu":
            self.act = SiLUAndMul()
        else:
            raise ValueError(f"unsupported DenseMLP activation: {activation!r}")
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            dtype,
            device,
            bias=False,
            reduce_results=reduce_results,
            shard_rank=shard_rank,
            shard_size=shard_size,
        )
        self._w_packed: Optional[torch.Tensor] = None

    def prepare_weight_ag(self) -> None:
        """Pack `[gate_up_weight; down_weight.T]` once as `[3 * I_local, H]` with zero extra gate_up copy."""
        gu_rows = self.gate_up_proj.weight.shape[0]
        w_packed = torch.empty(
            (gu_rows + self.local_intermediate_size, self.gate_up_proj.weight.shape[1]),
            dtype=self.gate_up_proj.weight.dtype,
            device=self.gate_up_proj.weight.device,
        )
        w_packed[:gu_rows].copy_(self.gate_up_proj.weight)
        w_packed[gu_rows:].copy_(self.down_proj.weight.t())
        self.gate_up_proj.weight.data = w_packed[:gu_rows]
        self._w_packed = w_packed

    def forward(
        self,
        x: Union[torch.Tensor, Mxfp8Activation],
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        gu = self.gate_up_proj(x)
        if is_mxfp8_linear(self.down_proj):
            return self.down_proj(self.act.forward_mxfp8(gu, swizzled=True), residual=residual)
        return self.down_proj(self.act(gu), residual=residual)


class LatentMoE(nn.Module):
    """Kimi-K3 Latent MXFP4 MoE supporting both TP-domain sharding (ep=1) and NVLink MegaMoE EP (ep>1)."""

    def __init__(
        self,
        hidden_size: int,
        latent_size: int,
        moe_intermediate_size: int,
        num_experts: int,
        top_k: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        rms_norm_eps: float = 1e-5,
        use_latent_norm: bool = True,
        use_e_score_correction_bias: bool = True,
        scoring_func: str = "sigmoid",
        renormalize: bool = True,
        routed_scaling_factor: float = 1.0,
        num_expert_group: int = 1,
        topk_group: int = 1,
        activation: str = "situ",
        situ_beta: float = 4.0,
        situ_linear_beta: Optional[float] = 25.0,
        num_shared_experts: int = 0,
        decode_max_tokens: int = _DEFAULT_MOE_DECODE_MAX_TOKENS,
    ) -> None:
        super().__init__()
        ps = get_parallel_state()
        self.use_ep = ps.ep_size > 1
        expert_par_size = ps.ep_size if self.use_ep else ps.tp_size
        expert_par_rank = ps.ep_rank if self.use_ep else ps.tp_rank
        if num_experts % expert_par_size != 0:
            raise ValueError(f"num_experts ({num_experts}) must be divisible by expert shard size ({expert_par_size})")
        if latent_size % 128 != 0 or moe_intermediate_size % 128 != 0:
            raise ValueError(
                f"LatentMoE requires latent_size ({latent_size}) and moe_intermediate_size ({moe_intermediate_size}) "
                "to be positive multiples of 128"
            )

        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts = num_experts
        self.num_local_experts = num_experts // expert_par_size
        self.expert_offset = expert_par_rank * self.num_local_experts
        self.symm_buf: Optional[Any] = None
        self.top_k = top_k
        self.scoring_func = scoring_func
        self.renormalize = renormalize
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.activation = activation
        self.situ_beta = float(situ_beta)
        self.situ_linear_beta = None if situ_linear_beta is None else float(situ_linear_beta)
        self.decode_max_tokens = decode_max_tokens

        self.gate = ReplicatedLinear(hidden_size, num_experts, dtype, device, bias=False)
        self.e_score_correction_bias = (
            nn.Parameter(torch.zeros((num_experts,), dtype=torch.float32, device=device), requires_grad=False)
            if use_e_score_correction_bias
            else None
        )

        self.routed_expert_down_proj = ReplicatedLinear(hidden_size, latent_size, dtype, device, bias=False)
        self.routed_expert_norm = (
            RMSNorm(latent_size, rms_norm_eps, dtype, device) if use_latent_norm else None
        )
        self.routed_expert_up_proj = ReplicatedLinear(latent_size, hidden_size, dtype, device, bias=False)

        # EP (`mxfp4_mega_moe`) 使用 8 行交错 `[gate:8, up:8]` + UTCCP MN-major int32 SF；非 EP 使用 `[gate; up]` + SWIZZLE_32_4_4 uint8 SF。
        self.register_buffer(
            "w13_q",
            torch.empty((self.num_local_experts, 2 * moe_intermediate_size, latent_size // 2), dtype=torch.uint8, device=device),
            persistent=False,
        )
        self.register_buffer(
            "w2_q",
            torch.empty((self.num_local_experts, latent_size, moe_intermediate_size // 2), dtype=torch.uint8, device=device),
            persistent=False,
        )
        if self.use_ep:
            self.register_buffer(
                "w13_sf",
                torch.empty(
                    (self.num_local_experts, latent_size // 128, 2 * moe_intermediate_size),
                    dtype=torch.int32,
                    device=device,
                ).transpose(1, 2),
                persistent=False,
            )
            self.register_buffer(
                "w2_sf",
                torch.empty(
                    (self.num_local_experts, moe_intermediate_size // 128, latent_size),
                    dtype=torch.int32,
                    device=device,
                ).transpose(1, 2),
                persistent=False,
            )
        else:
            self.register_buffer(
                "w13_sf",
                torch.empty(
                    (self.num_local_experts, 2 * moe_intermediate_size, latent_size // 32),
                    dtype=torch.uint8,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "w2_sf",
                torch.empty(
                    (self.num_local_experts, latent_size, moe_intermediate_size // 32),
                    dtype=torch.uint8,
                    device=device,
                ),
                persistent=False,
            )

        self.shared_experts: Optional[DenseMLP] = None
        self.shard_shared_over_ep = self.use_ep and ps.ep_size > ps.tp_size and num_shared_experts > 0
        self._shared_w_ag_buf: Optional[Union[PingPongMcBuffer, torch.Tensor]] = None
        self._shared_w_dst_idx: Optional[torch.Tensor] = None
        if num_shared_experts > 0:
            self.shared_experts = DenseMLP(
                hidden_size,
                num_shared_experts * moe_intermediate_size,
                dtype,
                device,
                activation=activation,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                reduce_results=False,
                shard_rank=ps.ep_rank if self.shard_shared_over_ep else None,
                shard_size=ps.ep_size if self.shard_shared_over_ep else None,
            )

    def owns_expert(self, global_expert_id: int) -> bool:
        return self.expert_offset <= global_expert_id < self.expert_offset + self.num_local_experts

    def bind_symm_buffer(self, symm_buf: Optional[Any]) -> None:
        self.symm_buf = symm_buf

    def bind_shared_ag_buffer(
        self,
        ag_buf: Optional[Union[PingPongMcBuffer, torch.Tensor]],
        dst_row_indices: Optional[torch.Tensor] = None,
    ) -> None:
        self._shared_w_ag_buf = ag_buf
        self._shared_w_dst_idx = dst_row_indices
        if ag_buf is not None and self.shared_experts is not None:
            self.shared_experts.prepare_weight_ag()

    def should_use_weight_ag(self, ctx: ForwardContext, *, prefetched: bool = False) -> bool:
        """Deterministic EP-wide rule selecting Weight-AG vs Token-AG (single source of truth for prefetch & MoE)."""
        if not self.shard_shared_over_ep or self.shared_experts is None or ctx.ep_meta is None:
            return False
        if is_mxfp8_linear(self.shared_experts.gate_up_proj):
            return False
        t_ep = ctx.ep_meta.padded_tokens
        i_local = self.shared_experts.local_intermediate_size
        # 仅当外部（KDA / PCP DSA 层）提供充裕的副流预取窗口时放宽至 t_ep >= I_local / 4；
        # 其余路径（Decode / 无副流）严格按精确通信量交叉点 2 * t_ep > 3 * I_local 选择。
        if prefetched and not ctx.is_profile and ctx.aux_stream is not None and not ctx.ep_meta.is_decode:
            return 4 * t_ep >= i_local
        return 2 * t_ep > 3 * i_local

    def gather_shared_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.shared_experts is not None
        ps = get_parallel_state()
        shared = self.shared_experts
        i_local = shared.local_intermediate_size
        if shared._w_packed is None:
            shared.prepare_weight_ag()
        assert shared._w_packed is not None
        dst_idx = self._shared_w_dst_idx
        if dst_idx is None:
            dst_idx = build_shared_weight_ag_dst_idx(ps.ep_size, i_local, shared._w_packed.device)
            self._shared_w_dst_idx = dst_idx
        ag_buf = self._shared_w_ag_buf
        if isinstance(ag_buf, PingPongMcBuffer):
            out_buf, mc_ptr = ag_buf.next_slot(
                (ps.ep_size * 3 * i_local, self.hidden_size), shared._w_packed.dtype
            )
            packed = ps.ep_all_gather(
                shared._w_packed,
                out=out_buf,
                dst_row_indices=dst_idx,
                out_mc_ptr=mc_ptr,
                max_ctas=PCP_WEIGHT_AG_MAX_CTAS,
            )
        else:
            packed = ps.ep_all_gather(
                shared._w_packed,
                out=ag_buf,
                dst_row_indices=dst_idx,
                max_ctas=PCP_WEIGHT_AG_MAX_CTAS,
            )
        gu_rows = ps.ep_size * 2 * i_local
        return packed[:gu_rows], packed[gu_rows:]

    def load_correction_bias(self, loaded: torch.Tensor) -> None:
        if self.e_score_correction_bias is None:
            raise ValueError("LatentMoE has no e_score_correction_bias")
        if loaded.shape != self.e_score_correction_bias.shape:
            raise ValueError(
                f"e_score_correction_bias shape mismatch: expected {tuple(self.e_score_correction_bias.shape)}, "
                f"got {tuple(loaded.shape)}"
            )
        self.e_score_correction_bias.data.copy_(
            loaded.to(dtype=torch.float32, device=self.e_score_correction_bias.device)
        )

    def load_expert_packed(self, global_expert_id: int, part: str, loaded: torch.Tensor) -> None:
        if not self.owns_expert(global_expert_id):
            return
        local_id = global_expert_id - self.expert_offset
        inter = self.moe_intermediate_size
        if part == "w2":
            dst = self.w2_q[local_id]
            expected_shape = tuple(dst.shape)
        elif part in ("w1", "w3"):
            expected_shape = (inter, self.latent_size // 2)
        else:
            raise ValueError(f"unknown MXFP4 expert part: {part!r}")
        if tuple(loaded.shape) != expected_shape or loaded.dtype != torch.uint8:
            raise ValueError(
                f"expert {global_expert_id} {part}.weight_packed mismatch: "
                f"expected uint8 {expected_shape}, got {loaded.dtype} {tuple(loaded.shape)}"
            )
        src = loaded.to(device=self.w13_q.device)
        if part == "w2":
            self.w2_q[local_id].copy_(src)
        elif self.use_ep:
            half = 0 if part == "w1" else 1
            self.w13_q[local_id].view(inter // 8, 2, 8, -1)[:, half].copy_(src.view(inter // 8, 8, -1))
        else:
            dst = self.w13_q[local_id, :inter] if part == "w1" else self.w13_q[local_id, inter:]
            dst.copy_(src)

    def load_expert_scale(self, global_expert_id: int, part: str, loaded: torch.Tensor) -> None:
        if not self.owns_expert(global_expert_id):
            return
        local_id = global_expert_id - self.expert_offset
        inter = self.moe_intermediate_size
        if part == "w2":
            expected_shape = (self.latent_size, inter // 32)
        elif part in ("w1", "w3"):
            expected_shape = (inter, self.latent_size // 32)
        else:
            raise ValueError(f"unknown MXFP4 expert part: {part!r}")
        if tuple(loaded.shape) != expected_shape or loaded.dtype != torch.uint8:
            raise ValueError(
                f"expert {global_expert_id} {part}.weight_scale mismatch: "
                f"expected uint8 {expected_shape}, got {loaded.dtype} {tuple(loaded.shape)}"
            )
        src = loaded.to(device=self.w13_sf.device)
        if self.use_ep:
            src_i32 = src.contiguous().view(torch.int32)
            if part == "w2":
                kp = inter // 128
                utccp = src_i32.view(self.latent_size // 128, 4, 32, kp).transpose(1, 2).reshape(self.latent_size, kp)
                self.w2_sf[local_id].copy_(utccp)
            else:
                kp = self.latent_size // 128
                half = 0 if part == "w1" else 1
                dst_t = self.w13_sf[local_id].transpose(0, 1).view(kp, inter // 64, 2, 2, 8, 4)
                dst_t[:, :, :, half].copy_(src_i32.view(inter // 64, 4, 2, 8, kp).permute(4, 0, 2, 3, 1))
        else:
            if part == "w2":
                dst = self.w2_sf[local_id]
            else:
                dst = self.w13_sf[local_id, :inter] if part == "w1" else self.w13_sf[local_id, inter:]
            dst.copy_(swizzle_mxfp4_scales(src))

    def load_unquantized_experts(self, w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor) -> None:
        """Quantize & pack full `[E, ...]` or local `[E_local, ...]` BF16/FP32 expert weights."""
        if w1.shape[0] == self.num_experts and self.num_local_experts < self.num_experts:
            lo = self.expert_offset
            hi = lo + self.num_local_experts
            w1, w3, w2 = w1[lo:hi], w3[lo:hi], w2[lo:hi]
        dev = self.w13_q.device
        w13_q, w13_sf, w2_q, w2_sf = laoyao_ops.pack_mxfp4_moe_weights(
            w1.to(dev),
            w3.to(dev),
            w2.to(dev),
            swizzled=True,
            layout="mega_moe" if self.use_ep else "swizzle_32_4_4",
        )
        self.w13_q.copy_(w13_q)
        self.w13_sf.copy_(w13_sf)
        self.w2_q.copy_(w2_q)
        self.w2_sf.copy_(w2_sf)

    def _run_router(
        self,
        x: torch.Tensor,
        is_padding: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits = laoyao_ops.moe_router_gemm(x, self.gate.weight)
        topk_weights, topk_ids = laoyao_ops.moe_topk_routing(
            router_logits,
            self.top_k,
            e_score_correction_bias=self.e_score_correction_bias,
            scoring_func=self.scoring_func,
            renormalize=self.renormalize,
            routed_scaling_factor=self.routed_scaling_factor,
            num_expert_group=self.num_expert_group,
            topk_group=self.topk_group,
            is_padding=is_padding,
        )
        return topk_ids, topk_weights

    def _route_and_down(
        self,
        x: torch.Tensor,
        is_padding: Optional[torch.Tensor],
        prequant_mxfp8: Optional[Mxfp8Activation] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        topk_ids, topk_weights = self._run_router(x, is_padding)
        down_in: Union[torch.Tensor, Mxfp8Activation] = (
            prequant_mxfp8 if (prequant_mxfp8 is not None and is_mxfp8_linear(self.routed_expert_down_proj)) else x
        )
        return self.routed_expert_down_proj(down_in), topk_ids, topk_weights

    def _routed_up(self, routed_latent: torch.Tensor, residual: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.routed_expert_norm is not None:
            if is_mxfp8_linear(self.routed_expert_up_proj):
                return self.routed_expert_up_proj(
                    self.routed_expert_norm.forward_mxfp8(routed_latent, swizzled=True), residual=residual
                )
            routed_latent = self.routed_expert_norm(routed_latent)
        return self.routed_expert_up_proj(routed_latent, residual=residual)

    def _run_mega_moe(
        self,
        x_in: torch.Tensor,
        ids_in: torch.Tensor,
        w_in: torch.Tensor,
        is_padding: Optional[torch.Tensor],
    ) -> torch.Tensor:
        symm_buf = self.symm_buf
        if symm_buf is None:
            raise RuntimeError("LatentMoE with ep_size > 1 requires a bound MegaMoESymmBuffer")
        t_ep = x_in.shape[0]
        max_t = symm_buf.max_num_tokens
        if t_ep <= max_t:
            return laoyao_ops.mxfp4_mega_moe(
                x_in,
                ids_in,
                w_in,
                self.w13_q,
                self.w13_sf,
                self.w2_q,
                self.w2_sf,
                symm_buf,
                expert_offset=self.expert_offset,
                is_padding=is_padding,
                activation=self.activation,
                beta=self.situ_beta,
                linear_beta=self.situ_linear_beta,
                routed_scaling_factor=1.0,
            )
        routed_ep = torch.empty_like(x_in)
        for s in range(0, t_ep, max_t):
            e = min(s + max_t, t_ep)
            laoyao_ops.mxfp4_mega_moe(
                x_in[s:e],
                ids_in[s:e],
                w_in[s:e],
                self.w13_q,
                self.w13_sf,
                self.w2_q,
                self.w2_sf,
                symm_buf,
                expert_offset=self.expert_offset,
                is_padding=None if is_padding is None else is_padding[s:e],
                activation=self.activation,
                beta=self.situ_beta,
                linear_beta=self.situ_linear_beta,
                routed_scaling_factor=1.0,
                out=routed_ep[s:e],
            )
        return routed_ep

    def _forward_ep_sharded_shared(
        self,
        x: torch.Tensor,
        ep_meta: EpStepMeta,
        ctx: ForwardContext,
        prequant_mxfp8: Optional[Mxfp8Activation] = None,
    ) -> torch.Tensor:
        """EP-sharded Shared Experts (ep_size > tp_size): auto-select Token-AG 3-stage vs Weight-AG 2-stage."""
        assert self.shared_experts is not None
        ps = get_parallel_state()
        dev = x.device
        t_dp = x.shape[0]
        t_ep = ep_meta.padded_tokens
        chunk_len, lo, hi, valid_len, is_padding = ps.ep_token_slice(
            t_dp, t_ep, ctx.is_dummy, ctx.is_padding, dev
        )

        local_x = x[lo:hi] if ps.tp_size > 1 else x
        if valid_len == t_ep:
            x_pad = local_x.contiguous()
        else:
            x_pad = torch.zeros((t_ep, self.hidden_size), dtype=x.dtype, device=dev)
            if valid_len > 0:
                x_pad[:valid_len].copy_(local_x)

        shared = self.shared_experts
        i_local = shared.local_intermediate_size
        aux_stream = ctx.aux_stream
        main_stream = torch.cuda.current_stream(dev)
        if aux_stream is not None:
            x_pad.record_stream(aux_stream)

        # 全 EP 组 ep_meta 一致，has_aux_prefetch / should_use_weight_ag 确定性同分支零死锁。
        if ctx.has_aux_prefetch() or self.should_use_weight_ag(ctx):
            shared_in = x_pad[:chunk_len]
            down_prequant = (
                prequant_mxfp8
                if (prequant_mxfp8 is not None and valid_len == t_ep and ps.tp_size == 1 and not ctx.is_dummy)
                else None
            )

            if ctx.has_aux_prefetch():
                # 权重已在 Attention 期间经副流预取，直接消费即可。
                latent_x, topk_ids, topk_weights = self._route_and_down(x_pad, is_padding, down_prequant)
                w_gu, w_down_t = ctx.take_aux_prefetch()
            else:
                (latent_x, topk_ids, topk_weights), (w_gu, w_down_t) = ctx.fork_join(
                    lambda: self._route_and_down(x_pad, is_padding, down_prequant),
                    self.gather_shared_weights,
                )

            def _shared_from_weights() -> torch.Tensor:
                gu = laoyao_ops.skinny_bf16_gemm(shared_in, w_gu)
                act = shared.act(gu.view(chunk_len * ps.ep_size, 2 * i_local)).view(chunk_len, ps.ep_size * i_local)
                return torch.mm(act, w_down_t)

            routed_ep, shared_out = ctx.fork_join(
                lambda: self._run_mega_moe(latent_x, topk_ids, topk_weights, is_padding),
                _shared_from_weights,
            )
            if aux_stream is not None:
                shared_out.record_stream(main_stream)
            out = self._routed_up(routed_ep[:chunk_len], residual=shared_out)
        else:
            # Stage 1: 小/中批量（<=512）3 路并行 [ep_all_gather || router+topk || routed_down]，
            # T>=64 时 AG 走主流消除副流分叉偏斜，T<64 时 router 走主流；大批量退回 2 路。
            down_stream = ctx.down_proj_stream
            se_mx = is_mxfp8_linear(shared.gate_up_proj)
            down_mx = is_mxfp8_linear(shared.down_proj)
            stage1_ag_max_ctas = 48 if t_ep <= 96 else (64 if t_ep <= 256 else None)

            if se_mx:
                if valid_len == 0:
                    q_pad = torch.zeros((t_ep, self.hidden_size), dtype=torch.uint8, device=dev).view(
                        torch.float8_e4m3fn
                    )
                    sf_pad = torch.zeros((t_ep, self.hidden_size // 32), dtype=torch.uint8, device=dev)
                elif prequant_mxfp8 is not None and not prequant_mxfp8.swizzled:
                    lq = prequant_mxfp8.q[lo:hi] if ps.tp_size > 1 else prequant_mxfp8.q
                    lsf = prequant_mxfp8.sf[lo:hi] if ps.tp_size > 1 else prequant_mxfp8.sf
                    q_pad, sf_pad = pad_mxfp8_rows(lq[:valid_len], lsf[:valid_len], t_ep)
                else:
                    q_pad, sf_pad = laoyao_ops.mxfp8_quant(x_pad, swizzled=False)
                if aux_stream is not None:
                    q_pad.record_stream(aux_stream)
                    sf_pad.record_stream(aux_stream)
                if down_stream is not None:
                    q_pad.record_stream(down_stream)
                    sf_pad.record_stream(down_stream)
                down_act_pad = Mxfp8Activation(q_pad, sf_pad, swizzled=False)

                def _gather_fn() -> Union[torch.Tensor, Mxfp8Activation]:
                    g_q, g_sf = ps.ep_all_gather_mxfp8(q_pad, sf_pad, swizzled=True, max_ctas=stage1_ag_max_ctas)
                    return Mxfp8Activation(g_q, g_sf, swizzled=True)

                def _down_fn() -> torch.Tensor:
                    return self.routed_expert_down_proj(down_act_pad)
            else:
                if down_stream is not None:
                    x_pad.record_stream(down_stream)

                def _gather_fn() -> Union[torch.Tensor, Mxfp8Activation]:
                    return ps.ep_all_gather(x_pad, max_ctas=stage1_ag_max_ctas)

                def _down_fn() -> torch.Tensor:
                    return self.routed_expert_down_proj(x_pad)

            if aux_stream is not None and down_stream is not None and t_ep <= _DP_STAGE1_3WAY_MAX_TOKENS:
                if t_ep >= _DP_STAGE1_AG_MAIN_MIN_TOKENS:
                    if is_padding is not None:
                        is_padding.record_stream(aux_stream)
                    gathered_x, (topk_ids, topk_weights), latent_x = ctx.fork_join_3way(
                        _gather_fn,
                        lambda: self._run_router(x_pad, is_padding),
                        _down_fn,
                    )
                    if isinstance(gathered_x, Mxfp8Activation):
                        gathered_x.q.record_stream(aux_stream)
                        gathered_x.sf.record_stream(aux_stream)
                    else:
                        gathered_x.record_stream(aux_stream)
                    topk_ids.record_stream(main_stream)
                    topk_weights.record_stream(main_stream)
                    latent_x.record_stream(main_stream)
                else:
                    (topk_ids, topk_weights), gathered_x, latent_x = ctx.fork_join_3way(
                        lambda: self._run_router(x_pad, is_padding),
                        _gather_fn,
                        _down_fn,
                    )
                    latent_x.record_stream(main_stream)
            else:
                (latent_x, topk_ids, topk_weights), gathered_x = ctx.fork_join(
                    lambda: self._route_and_down(x_pad, is_padding, down_act_pad if se_mx else None),
                    _gather_fn,
                )

            gathered_rows = gathered_x.q.shape[0] if isinstance(gathered_x, Mxfp8Activation) else gathered_x.shape[0]
            rs_dtype = torch.float8_e4m3fn if down_mx else x.dtype
            if ps.can_ep_linear_reduce_scatter(gathered_rows, i_local, rs_dtype, shared.down_proj):
                # Stage 2: [mxfp4_mega_moe || shared gate_up + act(+MXFP8)]（零 [W*t_ep, H] 中间物化）
                def _shared_stage2() -> Union[torch.Tensor, Mxfp8Activation]:
                    gu = shared.gate_up_proj(gathered_x)
                    return shared.act.forward_mxfp8(gu, swizzled=True) if down_mx else shared.act(gu)

                routed_ep, shared_act = ctx.fork_join(
                    lambda: self._run_mega_moe(latent_x, topk_ids, topk_weights, is_padding),
                    _shared_stage2,
                )
                if aux_stream is not None:
                    if isinstance(shared_act, Mxfp8Activation):
                        shared_act.q.record_stream(main_stream)
                        shared_act.sf.record_stream(main_stream)
                    else:
                        shared_act.record_stream(main_stream)
                    routed_ep.record_stream(aux_stream)
                # Stage 3: [CTA 限流融合 down_proj+RS (main) || routed_norm + routed_up (aux)]
                shared_out, routed_up = ctx.fork_join(
                    lambda: ps.ep_linear_reduce_scatter(
                        shared_act, shared.down_proj, max_ctas=DP_SHARED_GEMM_RS_MAX_CTAS
                    ),
                    lambda: self._routed_up(routed_ep[:chunk_len]),
                )
                if aux_stream is not None:
                    routed_up.record_stream(main_stream)
                out = routed_up.add_(shared_out[:chunk_len])
            else:
                # Stage 2: [mxfp4_mega_moe || shared gate_up + act + down]
                routed_ep, shared_partial = ctx.fork_join(
                    lambda: self._run_mega_moe(latent_x, topk_ids, topk_weights, is_padding),
                    lambda: shared(gathered_x),
                )
                # Stage 3: [routed_norm + routed_up || ep_reduce_scatter(shared_partial)]
                routed_up, shared_out = ctx.fork_join(
                    lambda: self._routed_up(routed_ep[:chunk_len]),
                    lambda: ps.ep_reduce_scatter(shared_partial),
                )
                if aux_stream is not None:
                    shared_out.record_stream(main_stream)
                out = routed_up.add_(shared_out[:chunk_len])

        if ps.tp_size > 1:
            return ps.tp_all_gather(out.contiguous(), dim=0)[:t_dp]
        return out[:t_dp]

    def _forward_ep(
        self,
        latent_x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        ep_meta: EpStepMeta,
        is_dummy: bool,
        ctx_is_padding: Optional[torch.Tensor],
    ) -> torch.Tensor:
        ps = get_parallel_state()
        dev = latent_x.device
        t_dp = latent_x.shape[0]
        t_ep = ep_meta.padded_tokens
        chunk_len, lo, hi, valid_len, is_padding = ps.ep_token_slice(t_dp, t_ep, is_dummy, ctx_is_padding, dev)

        local_x, local_ids, local_w = (
            (latent_x[lo:hi], topk_ids[lo:hi], topk_weights[lo:hi])
            if ps.tp_size > 1
            else (latent_x, topk_ids, topk_weights)
        )
        if valid_len == t_ep:
            x_in, ids_in, w_in = local_x.contiguous(), local_ids.contiguous(), local_w.contiguous()
        else:
            x_in = torch.zeros((t_ep, self.latent_size), dtype=latent_x.dtype, device=dev)
            ids_in = torch.zeros((t_ep, self.top_k), dtype=topk_ids.dtype, device=dev)
            w_in = torch.zeros((t_ep, self.top_k), dtype=topk_weights.dtype, device=dev)
            if valid_len > 0:
                x_in[:valid_len].copy_(local_x)
                ids_in[:valid_len].copy_(local_ids)
                w_in[:valid_len].copy_(local_w)

        routed_ep = self._run_mega_moe(x_in, ids_in, w_in, is_padding)
        if ps.tp_size > 1:
            return ps.tp_all_gather(routed_ep[:chunk_len].contiguous(), dim=0)[:t_dp]
        return routed_ep[:t_dp]

    def forward(
        self,
        x: torch.Tensor,
        *,
        prequant_mxfp8: Optional[Mxfp8Activation] = None,
    ) -> torch.Tensor:
        ctx = get_forward_context()
        if self.shard_shared_over_ep:
            if ctx.ep_meta is None:
                raise RuntimeError("LatentMoE with ep_size > 1 requires ForwardContext.ep_meta")
            return self._forward_ep_sharded_shared(x, ctx.ep_meta, ctx, prequant_mxfp8=prequant_mxfp8)

        latent_x, topk_ids, topk_weights = self._route_and_down(x, ctx.is_padding, prequant_mxfp8)

        ps = get_parallel_state()
        if self.use_ep:
            if ctx.ep_meta is None:
                raise RuntimeError("LatentMoE with ep_size > 1 requires ForwardContext.ep_meta")
            routed_latent = self._forward_ep(
                latent_x, topk_ids, topk_weights, ctx.ep_meta, ctx.is_dummy, ctx.is_padding
            )
        else:
            if x.shape[0] <= self.decode_max_tokens:
                routed_latent = laoyao_ops.mxfp4_moe_decode(
                    latent_x,
                    topk_ids,
                    self.w13_q,
                    self.w13_sf,
                    self.w2_q,
                    self.w2_sf,
                    topk_weights=topk_weights,
                    expert_offset=self.expert_offset,
                    num_global_experts=self.num_experts,
                    activation=self.activation,
                    beta=self.situ_beta,
                    linear_beta=self.situ_linear_beta,
                    combine=True,
                    routed_scaling_factor=1.0,
                )
            else:
                routed_latent = laoyao_ops.mxfp4_moe_prefill(
                    latent_x,
                    topk_ids,
                    topk_weights,
                    self.w13_q,
                    self.w13_sf,
                    self.w2_q,
                    self.w2_sf,
                    expert_offset=self.expert_offset,
                    activation=self.activation,
                    beta=self.situ_beta,
                    linear_beta=self.situ_linear_beta,
                    routed_scaling_factor=1.0,
                )
            if ps.tp_size > 1:
                # TP 分片路由输出必须在 latent 空间先归约再施加 routed_expert_norm（sum(norm(x_i)) != norm(sum(x_i))）。
                routed_latent = ps.tp_all_reduce(routed_latent)

        routed_up = self._routed_up(routed_latent)

        if self.shared_experts is None:
            return routed_up
        shared_in: Union[torch.Tensor, Mxfp8Activation] = (
            prequant_mxfp8 if (prequant_mxfp8 is not None and is_mxfp8_linear(self.shared_experts.gate_up_proj)) else x
        )
        if ps.tp_size == 1:
            return self.shared_experts(shared_in, residual=routed_up)
        # routed_up 已跨专家归约且跨 TP 一致：仅 tp_rank == 0 融合进 shared_experts，随后单次 AllReduce。
        out = self.shared_experts(shared_in, residual=routed_up if ps.tp_rank == 0 else None)
        return ps.tp_all_reduce(out)
