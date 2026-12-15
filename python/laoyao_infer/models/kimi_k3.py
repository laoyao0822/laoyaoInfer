"""Kimi K3.1 Pro (KimiLinearForCausalLM / KimiK31ForConditionalGeneration language backbone).

Pure PyTorch forward delegating all SM103 AOT compute to `layers/` and `attention/` with zero
IPC, block-table, or CUDA Graph coupling.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Sequence

from laoyao_ops import KVCacheFormat
import torch
import torch.nn as nn

from laoyao_infer.attention.base import CacheDtypeConfig
from laoyao_infer.attention.kda_attn import KdaAttention
from laoyao_infer.attention.mla_dsa_attn import MlaDsaAttention
from laoyao_infer.layers.latent_moe import DenseMLP, LatentMoE
from laoyao_infer.layers.linear import ColumnParallelLinear, VocabParallelEmbedding
from laoyao_infer.layers.mxfp8_proj import (
    is_mxfp8_linear,
    quantize_linear_to_mxfp8,
    warmup_swizzle_mxfp8_scales,
)
from laoyao_infer.layers.norm import AttnResidual, RMSNorm
from laoyao_infer.models.kimi_k3_vision import KimiK3VisionTower
from laoyao_infer.worker.forward_context import get_forward_context

_VISION_PREFIXES = ("vision_tower.", "mm_projector.")

_MLA_KV_FORMATS: dict[str, KVCacheFormat] = {
    "auto": KVCacheFormat.BF16,
    "bf16": KVCacheFormat.BF16,
    "fp8_e4m3": KVCacheFormat.FP8_E4M3,
    "fp8_ds_mla": KVCacheFormat.FP8_DS_MLA,
}
_INDEXER_KV_FORMATS: dict[str, KVCacheFormat] = {
    "auto": KVCacheFormat.FP8_E4M3,
    "fp8_e4m3": KVCacheFormat.FP8_E4M3,
    "mxfp4": KVCacheFormat.MXFP4,
}
_KDA_SSM_DTYPES: dict[str, torch.dtype] = {
    "auto": torch.float32,
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
}


def _resolve_kimi_cache_dtypes(
    cache_dtypes: Optional[CacheDtypeConfig],
) -> tuple[KVCacheFormat, KVCacheFormat, torch.dtype]:
    cfg = cache_dtypes or CacheDtypeConfig()
    mla_fmt = _MLA_KV_FORMATS.get(cfg.kv_cache_dtype)
    if mla_fmt is None:
        raise ValueError(f"KimiLinearForCausalLM unsupported kv_cache_dtype: {cfg.kv_cache_dtype!r}")
    idx_fmt = _INDEXER_KV_FORMATS.get(cfg.indexer_kv_dtype)
    if idx_fmt is None:
        raise ValueError(f"KimiLinearForCausalLM unsupported indexer_kv_dtype: {cfg.indexer_kv_dtype!r}")
    ssm_dt = _KDA_SSM_DTYPES.get(cfg.linear_state_dtype)
    if ssm_dt is None:
        raise ValueError(f"KimiLinearForCausalLM unsupported linear_state_dtype: {cfg.linear_state_dtype!r}")
    return mla_fmt, idx_fmt, ssm_dt


class KimiLinearDecoderLayer(nn.Module):
    """One Kimi-K3.1 hybrid decoder layer: (KDA | MLA+DSA) + (Dense SiTU | Latent MXFP4 MoE) + Block AttnRes."""

    def __init__(
        self,
        layer_id: int,
        config: dict[str, Any],
        dtype: torch.dtype,
        device: torch.device,
        *,
        mla_kv_format: KVCacheFormat = KVCacheFormat.BF16,
        index_kv_format: KVCacheFormat = KVCacheFormat.FP8_E4M3,
        kda_ssm_dtype: torch.dtype = torch.float32,
        separate_dsa_g_proj: bool = False,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        hidden_size = int(config["hidden_size"])
        rms_eps = float(config.get("rms_norm_eps", 1e-5))
        layer_num_1based = layer_id + 1

        linear_cfg = config.get("linear_attn_config") or {}
        kda_layers = set(int(x) for x in linear_cfg.get("kda_layers", ()))
        full_attn_layers = set(int(x) for x in linear_cfg.get("full_attn_layers", ()))
        dsa_cfg = config.get("dsa_config")
        dsa_layers = set(int(x) for x in (dsa_cfg.get("dsa_layers", ()) if isinstance(dsa_cfg, dict) else ()))

        if layer_num_1based in kda_layers:
            self.self_attn: KdaAttention | MlaDsaAttention = KdaAttention(
                layer_id=layer_id,
                hidden_size=hidden_size,
                num_heads=int(linear_cfg["num_heads"]),
                head_dim=int(linear_cfg.get("head_dim", 128)),
                dtype=dtype,
                device=device,
                conv_kernel_size=int(linear_cfg.get("short_conv_kernel_size", 4)),
                gate_lower_bound=linear_cfg.get("gate_lower_bound", -5.0),
                use_full_rank_gate=bool(linear_cfg.get("use_full_rank_gate", True)),
                rms_norm_eps=rms_eps,
                checkpoint_interval=int(linear_cfg.get("checkpoint_interval", 16)),
                ssm_dtype=kda_ssm_dtype,
            )
        elif not full_attn_layers or layer_num_1based in full_attn_layers:
            layer_dsa_cfg = dsa_cfg if (isinstance(dsa_cfg, dict) and layer_num_1based in dsa_layers) else None
            self.self_attn = MlaDsaAttention(
                layer_id=layer_id,
                hidden_size=hidden_size,
                num_heads=int(config["num_attention_heads"]),
                q_lora_rank=int(config["q_lora_rank"]),
                kv_lora_rank=int(config["kv_lora_rank"]),
                qk_nope_head_dim=int(config["qk_nope_head_dim"]),
                qk_rope_head_dim=int(config["qk_rope_head_dim"]),
                v_head_dim=int(config["v_head_dim"]),
                dtype=dtype,
                device=device,
                mla_use_nope=bool(config.get("mla_use_nope", True)),
                mla_use_output_gate=bool(config.get("mla_use_output_gate", True)),
                rms_norm_eps=rms_eps,
                dsa_config=layer_dsa_cfg,
                mla_kv_format=mla_kv_format,
                index_kv_format=index_kv_format,
                separate_g_proj=separate_dsa_g_proj,
            )
        else:
            raise ValueError(f"layer {layer_num_1based} is in neither kda_layers nor full_attn_layers")

        first_k_dense = int(config.get("first_k_dense_replace", 1))
        moe_freq = int(config.get("moe_layer_freq", 1))
        num_experts = int(config.get("num_experts", 0))
        hidden_act = str(config.get("hidden_act", "situ"))
        situ_beta = float(config.get("activation_situ_beta", 4.0))
        situ_linear_beta_raw = config.get("activation_situ_linear_beta", 25.0)
        situ_linear_beta = None if situ_linear_beta_raw is None else float(situ_linear_beta_raw)

        self.is_moe = num_experts > 0 and layer_id >= first_k_dense and (layer_id % moe_freq == 0)
        if self.is_moe:
            latent_size = int(config.get("routed_expert_hidden_size", hidden_size))
            self.mlp: DenseMLP | LatentMoE = LatentMoE(
                hidden_size=hidden_size,
                latent_size=latent_size,
                moe_intermediate_size=int(config["moe_intermediate_size"]),
                num_experts=num_experts,
                top_k=int(config["num_experts_per_token"]),
                dtype=dtype,
                device=device,
                rms_norm_eps=rms_eps,
                use_latent_norm=bool(config.get("latent_moe_use_norm", True)),
                use_e_score_correction_bias=(str(config.get("topk_method", "noaux_tc")) == "noaux_tc"),
                scoring_func=str(config.get("moe_router_activation_func", "sigmoid")),
                renormalize=bool(config.get("moe_renormalize", True)),
                routed_scaling_factor=float(config.get("routed_scaling_factor", 1.0)),
                num_expert_group=int(config.get("num_expert_group", 1)),
                topk_group=int(config.get("topk_group", 1)),
                activation=hidden_act,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                num_shared_experts=int(config.get("num_shared_experts", 0)),
            )
        else:
            self.mlp = DenseMLP(
                hidden_size=hidden_size,
                intermediate_size=int(config["intermediate_size"]),
                dtype=dtype,
                device=device,
                activation=hidden_act,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                reduce_results=True,
            )

        self.input_layernorm = RMSNorm(hidden_size, rms_eps, dtype, device)
        self.post_attention_layernorm = RMSNorm(hidden_size, rms_eps, dtype, device)

        attn_res_block_size = config.get("attn_res_block_size")
        self.use_attn_res = attn_res_block_size is not None
        self.is_block_write_layer = False
        self.prev_valid_blocks = 0
        self.self_attention_res: Optional[AttnResidual] = None
        self.mlp_res: Optional[AttnResidual] = None
        if self.use_attn_res:
            bs = int(attn_res_block_size)
            self.is_block_write_layer = (layer_id % bs) == 0
            self.prev_valid_blocks = math.ceil(layer_id / bs)
            self.self_attention_res = AttnResidual(hidden_size, rms_eps, dtype, device)
            self.mlp_res = AttnResidual(hidden_size, rms_eps, dtype, device)

    def _arm_shared_weight_prefetch(self) -> None:
        if not isinstance(self.mlp, LatentMoE):
            return
        ctx = get_forward_context()
        if ctx.is_profile or not self.mlp.should_use_weight_ag(ctx, prefetched=True):
            return
        if isinstance(self.self_attn, KdaAttention) or (
            isinstance(self.self_attn, MlaDsaAttention) and ctx.cp_meta is not None
        ):
            ctx.arm_aux_prefetch(self.mlp.gather_shared_weights)

    def forward_attn_res(
        self,
        positions: torch.Tensor,
        delta: Optional[torch.Tensor],
        prefix_sum: torch.Tensor,
        bank: torch.Tensor,
        *,
        aux_out: Optional[torch.Tensor] = None,
        prev_aux_slot: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.self_attention_res is not None and self.mlp_res is not None
        ctx = get_forward_context()
        # 融合上一层残差 delta 加法、块边界快照（含 Layer 0 写入 bank[:, 0, :]）、input_layernorm 及可选 MXFP8 量化。
        attn = self.self_attn
        if isinstance(attn, KdaAttention) and is_mxfp8_linear(attn.in_proj):
            kda_needs_ag = (ctx.cp_meta is not None) or attn.cross_dp
            attn_mx, _ = self.self_attention_res.forward_mxfp8(
                prefix_sum,
                bank,
                self.input_layernorm.weight,
                nvb=self.prev_valid_blocks,
                write_prefix=self.is_block_write_layer,
                swizzled=not kda_needs_ag,
                return_bf16=False,
                delta=delta,
            )
            if aux_out is not None and prev_aux_slot is not None:
                h_dim = prefix_sum.shape[1]
                aux_out[:, prev_aux_slot * h_dim : (prev_aux_slot + 1) * h_dim].copy_(prefix_sum)
            self._arm_shared_weight_prefetch()
            attn_out = attn(attn_mx, positions)
        elif isinstance(attn, MlaDsaAttention) and is_mxfp8_linear(attn.g_proj):
            attn_mx, attn_bf16 = self.self_attention_res.forward_mxfp8(
                prefix_sum,
                bank,
                self.input_layernorm.weight,
                nvb=self.prev_valid_blocks,
                write_prefix=self.is_block_write_layer,
                swizzled=True,
                return_bf16=True,
                delta=delta,
            )
            assert attn_bf16 is not None
            if aux_out is not None and prev_aux_slot is not None:
                h_dim = prefix_sum.shape[1]
                aux_out[:, prev_aux_slot * h_dim : (prev_aux_slot + 1) * h_dim].copy_(prefix_sum)
            self._arm_shared_weight_prefetch()
            attn_out = attn(attn_bf16, positions, prequant_mxfp8=attn_mx)
        else:
            attn_in = self.self_attention_res(
                prefix_sum,
                bank,
                self.input_layernorm.weight,
                nvb=self.prev_valid_blocks,
                write_prefix=self.is_block_write_layer,
                delta=delta,
            )
            if aux_out is not None and prev_aux_slot is not None:
                h_dim = prefix_sum.shape[1]
                aux_out[:, prev_aux_slot * h_dim : (prev_aux_slot + 1) * h_dim].copy_(prefix_sum)
            self._arm_shared_weight_prefetch()
            attn_out = attn(attn_in, positions)

        if self.is_block_write_layer:
            prefix_sum = attn_out
            mlp_nvb = self.prev_valid_blocks + 1
            mlp_delta: Optional[torch.Tensor] = None
        else:
            mlp_nvb = self.prev_valid_blocks
            mlp_delta = attn_out

        mlp = self.mlp
        if isinstance(mlp, LatentMoE) and is_mxfp8_linear(mlp.routed_expert_down_proj):
            needs_se_ag = (
                mlp.shard_shared_over_ep
                and mlp.shared_experts is not None
                and is_mxfp8_linear(mlp.shared_experts.gate_up_proj)
            )
            mlp_mx, mlp_bf16 = self.mlp_res.forward_mxfp8(
                prefix_sum,
                bank,
                self.post_attention_layernorm.weight,
                nvb=mlp_nvb,
                write_prefix=False,
                swizzled=not needs_se_ag,
                return_bf16=True,
                delta=mlp_delta,
            )
            assert mlp_bf16 is not None
            mlp_out = mlp(mlp_bf16, prequant_mxfp8=mlp_mx)
        elif isinstance(mlp, DenseMLP) and is_mxfp8_linear(mlp.gate_up_proj):
            mlp_mx, _ = self.mlp_res.forward_mxfp8(
                prefix_sum,
                bank,
                self.post_attention_layernorm.weight,
                nvb=mlp_nvb,
                write_prefix=False,
                swizzled=True,
                return_bf16=False,
                delta=mlp_delta,
            )
            mlp_out = mlp(mlp_mx)
        else:
            mlp_in = self.mlp_res(
                prefix_sum,
                bank,
                self.post_attention_layernorm.weight,
                nvb=mlp_nvb,
                write_prefix=False,
                delta=mlp_delta,
            )
            mlp_out = mlp(mlp_in)
        return mlp_out, prefix_sum

    def forward_standard(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        self._arm_shared_weight_prefetch()
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states), positions)
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class KimiLinearForCausalLM(nn.Module):
    """Kimi K3.1 Pro causal language model (handles both raw and `language_model.` prefixed checkpoints)."""

    def __init__(
        self,
        config: dict[str, Any],
        dtype: torch.dtype,
        device: torch.device,
        cache_dtypes: Optional[CacheDtypeConfig] = None,
        *,
        load_vision: bool = True,
        proj_fp8: str = "none",
    ) -> None:
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.device = device
        mla_fmt, idx_fmt, kda_ssm_dt = _resolve_kimi_cache_dtypes(cache_dtypes)
        vocab_size = int(config["vocab_size"])
        self.hidden_size = int(config["hidden_size"])
        num_layers = int(config["num_hidden_layers"])
        rms_eps = float(config.get("rms_norm_eps", 1e-5))
        self.tie_word_embeddings = bool(config.get("tie_word_embeddings", False))

        attn_res_block_size = config.get("attn_res_block_size")
        self.use_attn_res = attn_res_block_size is not None
        self.num_attn_res_blocks = math.ceil(num_layers / int(attn_res_block_size)) if self.use_attn_res else 0

        self.embed_tokens = VocabParallelEmbedding(vocab_size, self.hidden_size, dtype, device)
        self.layers = nn.ModuleList(
            [
                KimiLinearDecoderLayer(
                    i,
                    config,
                    dtype,
                    device,
                    mla_kv_format=mla_fmt,
                    index_kv_format=idx_fmt,
                    kda_ssm_dtype=kda_ssm_dt,
                    separate_dsa_g_proj=(proj_fp8 == "mxfp8"),
                )
                for i in range(num_layers)
            ]
        )
        self.norm = RMSNorm(self.hidden_size, rms_eps, dtype, device)
        self.output_attn_res = (
            AttnResidual(self.hidden_size, rms_eps, dtype, device) if self.use_attn_res else None
        )
        self.lm_head = ColumnParallelLinear(self.hidden_size, vocab_size, dtype, device, bias=False, gather_output=True)
        if self.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        first_moe = next((layer.mlp for layer in self.layers if isinstance(layer.mlp, LatentMoE)), None)
        self._expert_lo = first_moe.expert_offset if first_moe is not None else 0
        self._expert_hi = (first_moe.expert_offset + first_moe.num_local_experts) if first_moe is not None else 0
        # 1-indexed 目标层号 -> aux_hidden_out 拼接槽位（供 DSpark / EAGLE 零拷贝采集）。
        self._aux_layer_slot: dict[int, int] = {}
        self._attn_res_bank: Optional[torch.Tensor] = None

        vision_cfg = config.get("vision_config")
        self.vision_tower: Optional[KimiK3VisionTower] = (
            KimiK3VisionTower(vision_cfg, dtype, device)
            if (load_vision and isinstance(vision_cfg, dict))
            else None
        )
        raw_media_pad = config.get("media_placeholder_token_id")
        self.media_placeholder_token_id: Optional[int] = int(raw_media_pad) if raw_media_pad is not None else None

    def set_aux_hidden_layer_ids(self, layer_ids: Sequence[int]) -> None:
        self._aux_layer_slot = {int(lid): slot for slot, lid in enumerate(layer_ids)}

    def quantize_projections_mxfp8(self, *, quantize_shared_experts: bool = True) -> int:
        """Convert high-ROI Kimi-K3.1 dense projections to SM100/SM103 MXFP8 in-place after weight load."""
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(self.device)[0] < 10:
            raise RuntimeError("proj_fp8='mxfp8' requires Blackwell SM100+ GPU")
        freed_bytes = 0
        k_dims: set[int] = {self.hidden_size}
        for layer in self.layers:
            assert isinstance(layer, KimiLinearDecoderLayer)
            attn = layer.self_attn
            if isinstance(attn, KdaAttention):
                freed_bytes += quantize_linear_to_mxfp8(attn.in_proj)
                freed_bytes += quantize_linear_to_mxfp8(attn.o_proj)
                k_dims.add(attn.local_d_proj)
            elif isinstance(attn, MlaDsaAttention):
                if attn.g_proj is not None:
                    freed_bytes += quantize_linear_to_mxfp8(attn.g_proj)
                freed_bytes += quantize_linear_to_mxfp8(attn.o_proj)

            mlp = layer.mlp
            if isinstance(mlp, LatentMoE):
                freed_bytes += quantize_linear_to_mxfp8(mlp.routed_expert_down_proj)
                freed_bytes += quantize_linear_to_mxfp8(mlp.routed_expert_up_proj)
                if quantize_shared_experts and mlp.shared_experts is not None:
                    freed_bytes += quantize_linear_to_mxfp8(mlp.shared_experts.gate_up_proj)
                    freed_bytes += quantize_linear_to_mxfp8(mlp.shared_experts.down_proj)
            elif isinstance(mlp, DenseMLP):
                freed_bytes += quantize_linear_to_mxfp8(mlp.gate_up_proj)
                freed_bytes += quantize_linear_to_mxfp8(mlp.down_proj)
        warmup_swizzle_mxfp8_scales(self.device, tuple(sorted(k_dims)))
        torch.cuda.empty_cache()
        return freed_bytes

    def should_load_weight(self, name: str) -> bool:
        """Skip vision weights on decode/text-only instances and non-local EP experts before reading shards."""
        if name.startswith(_VISION_PREFIXES):
            return self.vision_tower is not None
        stripped = name.removeprefix("language_model.")
        marker = ".block_sparse_moe.experts."
        pos = stripped.find(marker)
        if pos != -1:
            rest = stripped[pos + len(marker) :]
            expert_id = int(rest.split(".", 1)[0])
            return self._expert_lo <= expert_id < self._expert_hi
        return True

    _MAX_PERSISTENT_BANK_TOKENS = 4096

    def _get_attn_res_bank(self, prefix_sum: torch.Tensor, *, is_profile: bool) -> torch.Tensor:
        num_tokens = prefix_sum.shape[0]
        shape = (num_tokens, self.num_attn_res_blocks, self.hidden_size)
        if is_profile or num_tokens > self._MAX_PERSISTENT_BANK_TOKENS:
            return torch.empty(shape, dtype=prefix_sum.dtype, device=prefix_sum.device)
        bank = self._attn_res_bank
        if bank is not None and bank.shape[0] >= num_tokens and bank.dtype == prefix_sum.dtype and bank.device == prefix_sum.device:
            return bank[:num_tokens]
        if torch.cuda.is_current_stream_capturing():
            return torch.empty(shape, dtype=prefix_sum.dtype, device=prefix_sum.device)
        self._attn_res_bank = torch.empty(shape, dtype=prefix_sum.dtype, device=prefix_sum.device)
        return self._attn_res_bank

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        ctx = get_forward_context()
        aux_out = ctx.aux_hidden_out if self._aux_layer_slot else None
        out_rows = ctx.output_row_indices
        h_dim = self.hidden_size

        if not self.use_attn_res:
            for layer_idx, layer in enumerate(self.layers):
                assert isinstance(layer, KimiLinearDecoderLayer)
                hidden = layer.forward_standard(hidden, positions)
                if aux_out is not None:
                    slot = self._aux_layer_slot.get(layer_idx + 1)
                    if slot is not None:
                        aux_out[:, slot * h_dim : (slot + 1) * h_dim].copy_(hidden)
            if out_rows is not None:
                if out_rows.numel() == 0:
                    return hidden[:0]
                if out_rows.numel() < hidden.shape[0]:
                    hidden = hidden.index_select(0, out_rows)
            return self.norm(hidden)

        assert self.output_attn_res is not None
        prefix_sum = hidden
        bank = self._get_attn_res_bank(prefix_sum, is_profile=ctx.is_profile)
        delta: Optional[torch.Tensor] = None
        for layer_idx, layer in enumerate(self.layers):
            assert isinstance(layer, KimiLinearDecoderLayer)
            prev_aux_slot = self._aux_layer_slot.get(layer_idx) if aux_out is not None else None
            delta, prefix_sum = layer.forward_attn_res(
                positions,
                delta,
                prefix_sum,
                bank,
                aux_out=aux_out,
                prev_aux_slot=prev_aux_slot,
            )

        last_aux_slot = self._aux_layer_slot.get(len(self.layers)) if aux_out is not None else None
        if last_aux_slot is not None and aux_out is not None:
            if delta is not None:
                prefix_sum = prefix_sum + delta
                delta = None
            aux_out[:, last_aux_slot * h_dim : (last_aux_slot + 1) * h_dim].copy_(prefix_sum)

        if out_rows is not None:
            if out_rows.numel() == 0:
                return prefix_sum[:0]
            if out_rows.numel() < prefix_sum.shape[0]:
                prefix_sum = prefix_sum.index_select(0, out_rows)
                bank = bank.index_select(0, out_rows)
                if delta is not None:
                    delta = delta.index_select(0, out_rows)

        return self.output_attn_res(
            prefix_sum,
            bank,
            self.norm.weight,
            nvb=self.num_attn_res_blocks,
            write_prefix=False,
            delta=delta,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def _load_kda_weight(self, attn: KdaAttention, suffix: str, tensor: torch.Tensor, full_name: str) -> None:
        if suffix == "q_proj.weight":
            attn.in_proj.load_sub_weight(0, tensor)
        elif suffix == "k_proj.weight":
            attn.in_proj.load_sub_weight(1, tensor)
        elif suffix == "v_proj.weight":
            attn.in_proj.load_sub_weight(2, tensor)
        elif suffix == "g_proj.weight":
            attn.in_proj.load_sub_weight(3, tensor)
        elif suffix == "f_a_proj.weight":
            attn.in_proj.load_sub_weight(4, tensor)
        elif suffix == "b_proj.weight":
            attn.in_proj.load_sub_weight(5, tensor)
        elif suffix == "f_b_proj.weight":
            attn.f_b_proj.load_weight(tensor)
        elif suffix == "o_proj.weight":
            attn.o_proj.load_weight(tensor)
        elif suffix == "q_conv1d.weight":
            attn.load_conv_weight("q", tensor)
        elif suffix == "k_conv1d.weight":
            attn.load_conv_weight("k", tensor)
        elif suffix == "v_conv1d.weight":
            attn.load_conv_weight("v", tensor)
        elif suffix == "A_log":
            attn.load_a_log(tensor)
        elif suffix == "dt_bias":
            attn.load_dt_bias(tensor)
        elif suffix == "o_norm.weight":
            attn.o_norm.load_weight(tensor)
        else:
            raise ValueError(f"unexpected KDA weight key: {full_name}")

    def _load_mla_dsa_weight(self, attn: MlaDsaAttention, suffix: str, tensor: torch.Tensor, full_name: str) -> None:
        if suffix == "q_a_proj.weight":
            attn.in_proj.load_sub_weight(0, tensor)
        elif suffix == "q_a_layernorm.weight":
            attn.q_a_layernorm.load_weight(tensor)
        elif suffix == "q_b_proj.weight":
            attn.q_proj.load_sub_weight(0, tensor)
        elif suffix == "kv_a_proj_with_mqa.weight":
            attn.in_proj.load_sub_weight(1, tensor)
        elif suffix == "kv_a_layernorm.weight":
            attn.kv_a_layernorm.load_weight(tensor)
        elif suffix == "kv_b_proj.weight":
            attn.load_kv_b_weight(tensor)
        elif suffix == "g_proj.weight":
            if attn.g_proj is not None:
                attn.g_proj.load_weight(tensor)
            else:
                assert attn.g_proj_idx is not None
                attn.in_proj.load_sub_weight(attn.g_proj_idx, tensor)
        elif suffix == "o_proj.weight":
            attn.o_proj.load_weight(tensor)
        elif suffix == "indexer.wq_b.weight":
            assert attn.has_dsa
            attn.q_proj.load_sub_weight(1, tensor)
        elif suffix == "indexer.wk.weight":
            assert attn.idx_wk_idx is not None
            attn.in_proj.load_sub_weight(attn.idx_wk_idx, tensor)
        elif suffix == "indexer.weights_proj.weight":
            assert attn.idx_wp_idx is not None
            attn.in_proj.load_sub_weight(attn.idx_wp_idx, tensor)
        elif suffix == "indexer.k_norm.weight":
            assert attn.indexer_k_norm is not None
            attn.indexer_k_norm.load_weight(tensor)
        elif suffix == "indexer.k_norm.bias":
            assert attn.indexer_k_norm is not None
            attn.indexer_k_norm.load_bias(tensor)
        else:
            raise ValueError(f"unexpected MLA/DSA weight key: {full_name}")

    def _load_moe_weight(self, moe: LatentMoE, suffix: str, tensor: torch.Tensor, full_name: str) -> None:
        if suffix == "gate.weight":
            moe.gate.load_weight(tensor)
        elif suffix == "gate.e_score_correction_bias":
            moe.load_correction_bias(tensor)
        elif suffix == "routed_expert_down_proj.weight":
            moe.routed_expert_down_proj.load_weight(tensor)
        elif suffix == "routed_expert_norm.weight":
            assert moe.routed_expert_norm is not None
            moe.routed_expert_norm.load_weight(tensor)
        elif suffix == "routed_expert_up_proj.weight":
            moe.routed_expert_up_proj.load_weight(tensor)
        elif suffix == "shared_experts.gate_proj.weight":
            assert moe.shared_experts is not None
            moe.shared_experts.gate_up_proj.load_sub_weight(0, tensor)
        elif suffix == "shared_experts.up_proj.weight":
            assert moe.shared_experts is not None
            moe.shared_experts.gate_up_proj.load_sub_weight(1, tensor)
        elif suffix == "shared_experts.down_proj.weight":
            assert moe.shared_experts is not None
            moe.shared_experts.down_proj.load_weight(tensor)
        elif suffix.startswith("experts."):
            parts = suffix.split(".")
            if len(parts) != 4:
                raise ValueError(f"unexpected MoE expert weight key: {full_name}")
            expert_id = int(parts[1])
            part_name = parts[2]
            kind = parts[3]
            if kind == "weight_packed":
                moe.load_expert_packed(expert_id, part_name, tensor)
            elif kind == "weight_scale":
                moe.load_expert_scale(expert_id, part_name, tensor)
            else:
                raise ValueError(f"unexpected MoE expert tensor kind {kind!r} in {full_name}")
        else:
            raise ValueError(f"unexpected LatentMoE weight key: {full_name}")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        loaded_top: set[str] = set()
        for raw_name, tensor in weights:
            if raw_name.startswith(_VISION_PREFIXES):
                if self.vision_tower is not None:
                    self.vision_tower.load_weight(raw_name, tensor)
                continue
            name = raw_name.removeprefix("language_model.")
            if name == "model.embed_tokens.weight":
                self.embed_tokens.load_weight(tensor)
                loaded_top.add(name)
            elif name == "model.norm.weight":
                self.norm.load_weight(tensor)
                loaded_top.add(name)
            elif name == "model.output_attn_res_norm.weight":
                assert self.output_attn_res is not None
                self.output_attn_res.load_res_norm_weight(tensor)
                loaded_top.add(name)
            elif name == "model.output_attn_res_proj.weight":
                assert self.output_attn_res is not None
                self.output_attn_res.load_res_proj_weight(tensor)
                loaded_top.add(name)
            elif name == "lm_head.weight":
                if not self.tie_word_embeddings:
                    self.lm_head.load_weight(tensor)
                loaded_top.add(name)
            elif name.startswith("model.layers."):
                parts = name.split(".")
                layer_idx = int(parts[2])
                suffix = ".".join(parts[3:])
                layer = self.layers[layer_idx]
                assert isinstance(layer, KimiLinearDecoderLayer)

                if suffix == "input_layernorm.weight":
                    layer.input_layernorm.load_weight(tensor)
                elif suffix == "post_attention_layernorm.weight":
                    layer.post_attention_layernorm.load_weight(tensor)
                elif suffix == "self_attention_res_norm.weight":
                    assert layer.self_attention_res is not None
                    layer.self_attention_res.load_res_norm_weight(tensor)
                elif suffix == "self_attention_res_proj.weight":
                    assert layer.self_attention_res is not None
                    layer.self_attention_res.load_res_proj_weight(tensor)
                elif suffix == "mlp_res_norm.weight":
                    assert layer.mlp_res is not None
                    layer.mlp_res.load_res_norm_weight(tensor)
                elif suffix == "mlp_res_proj.weight":
                    assert layer.mlp_res is not None
                    layer.mlp_res.load_res_proj_weight(tensor)
                elif suffix.startswith("self_attn."):
                    attn_suffix = suffix[len("self_attn.") :]
                    if isinstance(layer.self_attn, KdaAttention):
                        self._load_kda_weight(layer.self_attn, attn_suffix, tensor, raw_name)
                    else:
                        self._load_mla_dsa_weight(layer.self_attn, attn_suffix, tensor, raw_name)
                elif suffix.startswith("mlp."):
                    assert isinstance(layer.mlp, DenseMLP)
                    mlp_suffix = suffix[len("mlp.") :]
                    if mlp_suffix == "gate_proj.weight":
                        layer.mlp.gate_up_proj.load_sub_weight(0, tensor)
                    elif mlp_suffix == "up_proj.weight":
                        layer.mlp.gate_up_proj.load_sub_weight(1, tensor)
                    elif mlp_suffix == "down_proj.weight":
                        layer.mlp.down_proj.load_weight(tensor)
                    else:
                        raise ValueError(f"unexpected dense MLP weight key: {raw_name}")
                elif suffix.startswith("block_sparse_moe."):
                    assert isinstance(layer.mlp, LatentMoE)
                    self._load_moe_weight(layer.mlp, suffix[len("block_sparse_moe.") :], tensor, raw_name)
                else:
                    raise ValueError(f"unexpected KimiLinear weight key: {raw_name}")
            else:
                raise ValueError(f"unexpected KimiLinear weight key: {raw_name}")

        if "model.embed_tokens.weight" not in loaded_top or "model.norm.weight" not in loaded_top:
            raise ValueError("checkpoint missing required embed_tokens or final norm weight")
        if not self.tie_word_embeddings and "lm_head.weight" not in loaded_top:
            raise ValueError("checkpoint missing lm_head.weight")
        if self.use_attn_res and (
            "model.output_attn_res_norm.weight" not in loaded_top
            or "model.output_attn_res_proj.weight" not in loaded_top
        ):
            raise ValueError("checkpoint missing output_attn_res weights")
        if self.vision_tower is not None:
            self.vision_tower.verify_loaded()
