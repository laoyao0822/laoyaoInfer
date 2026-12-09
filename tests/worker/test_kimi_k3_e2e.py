"""End-to-end SM103 GPU verification for Kimi K3.1 Pro (Mini-K3.1p 1-GPU, TP=2 NCCL, real 1.45TB weight map)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
from typing import Any

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from laoyao_ops.kernels.ref.basic import (
    fused_rmsnorm_gated_ref,
    layernorm_fp32_ref,
    mla_output_gate_ref,
    rmsnorm_ref,
    situ_and_mul_ref,
)
from laoyao_ops.kernels.ref.kda import kda_causal_conv1d_prefill_ref, kda_chunk_prefill_ref
from laoyao_ops.kernels.ref.kimi_k3 import attn_residual_ref
from laoyao_ops.kernels.ref.moe import (
    latent_moe_routed_ref,
    moe_router_gemm_ref,
    moe_topk_routing_ref,
    quantize_mxfp4_ref,
)

from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CacheGroupKind,
    CachedRequestExec,
    ExecutionKind,
    ExecutionPlan,
    FullSlotDelta,
    GroupSlotDelta,
    KVInitPlan,
    LinearStateDelta,
    LocalPoolAllocation,
    NewRequestExec,
    PoolTier,
)
from laoyao_infer.models.kimi_k3 import KimiLinearForCausalLM
from laoyao_infer.models.registry import load_model_config
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig

PROMPT_A = [3, 17, 42, 99, 7, 13, 55, 88, 12, 21]
PROMPT_B = [3, 17, 42, 99, 61, 77]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    dtype_map = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.uint8: "U8",
    }
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        t = tensors[name].detach().cpu().contiguous().clone()
        raw = bytes(t.untyped_storage())
        header[name] = {
            "dtype": dtype_map[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)


def build_mini_k31p_checkpoint(seed: int = 2026) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Build a synthetic Mini-K3.1-Pro mirroring the real 1.45TB checkpoint schema verbatim.

    4 layers = 3 KDA (layers 1,2,3) + 1 NoPE MLA+DSA (layer 4), Block AttnRes (block_size=2),
    Layer 0 Dense SiTU MLP + Layers 1..3 Latent MXFP4 MoE (8 experts, top_k=2, 2 shared experts),
    wrapped as KimiK31ForConditionalGeneration with `language_model.` prefix & padded `A_log[128]`.
    """
    text_cfg: dict[str, Any] = {
        "architectures": ["KimiLinearForCausalLM"],
        "dtype": "bfloat16",
        "vocab_size": 256,
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 128,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "mla_use_nope": True,
        "mla_use_output_gate": True,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "attn_res_block_size": 2,
        "first_k_dense_replace": 1,
        "hidden_act": "situ",
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
        "moe_layer_freq": 1,
        "num_experts": 8,
        "num_experts_per_token": 2,
        "moe_intermediate_size": 128,
        "routed_expert_hidden_size": 256,
        "latent_moe_use_norm": True,
        "num_shared_experts": 2,
        "moe_router_activation_func": "sigmoid",
        "moe_renormalize": True,
        "routed_scaling_factor": 1.0,
        "topk_method": "noaux_tc",
        "num_expert_group": 1,
        "topk_group": 1,
        "linear_attn_config": {
            "full_attn_layers": [4],
            "kda_layers": [1, 2, 3],
            "num_heads": 4,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "use_full_rank_gate": True,
            "checkpoint_interval": 16,
        },
        "dsa_config": {
            "dsa_layers": [4],
            "index_num_heads": 32,
            "index_head_dim": 128,
            "index_topk": 8,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
        },
    }
    full_cfg = {
        "architectures": ["KimiK31ForConditionalGeneration"],
        "text_config": text_cfg,
    }

    gen = torch.Generator(device="cpu").manual_seed(seed)
    h = text_cfg["hidden_size"]
    v = text_cfg["vocab_size"]
    inter = text_cfg["intermediate_size"]
    latent = text_cfg["routed_expert_hidden_size"]
    moe_inter = text_cfg["moe_intermediate_size"]
    num_experts = text_cfg["num_experts"]
    shared_inter = text_cfg["num_shared_experts"] * moe_inter

    def w(shape: tuple[int, ...], scale: float = 0.08, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype)

    def norm_w(dim: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (0.8 + 0.4 * torch.rand((dim,), generator=gen, dtype=torch.float32)).to(dtype)

    weights: dict[str, torch.Tensor] = {
        "vision_tower.dummy.weight": torch.zeros((4, 4), dtype=torch.bfloat16),
        "language_model.model.embed_tokens.weight": w((v, h), 0.25),
        "language_model.model.norm.weight": norm_w(h),
        "language_model.model.output_attn_res_norm.weight": norm_w(h),
        "language_model.model.output_attn_res_proj.weight": w((1, h), 0.05),
        "language_model.lm_head.weight": w((v, h), 0.25),
    }

    for i in range(text_cfg["num_hidden_layers"]):
        p = f"language_model.model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = norm_w(h)
        weights[f"{p}.post_attention_layernorm.weight"] = norm_w(h)
        weights[f"{p}.self_attention_res_norm.weight"] = norm_w(h)
        weights[f"{p}.self_attention_res_proj.weight"] = w((1, h), 0.05)
        weights[f"{p}.mlp_res_norm.weight"] = norm_w(h)
        weights[f"{p}.mlp_res_proj.weight"] = w((1, h), 0.05)

        if (i + 1) in text_cfg["linear_attn_config"]["kda_layers"]:
            kh = text_cfg["linear_attn_config"]["num_heads"]
            kd = text_cfg["linear_attn_config"]["head_dim"]
            d_proj = kh * kd
            weights[f"{p}.self_attn.q_proj.weight"] = w((d_proj, h), 0.06)
            weights[f"{p}.self_attn.k_proj.weight"] = w((d_proj, h), 0.06)
            weights[f"{p}.self_attn.v_proj.weight"] = w((d_proj, h), 0.06)
            weights[f"{p}.self_attn.g_proj.weight"] = w((d_proj, h), 0.06)
            weights[f"{p}.self_attn.b_proj.weight"] = w((kh, h), 0.12)
            weights[f"{p}.self_attn.f_a_proj.weight"] = w((kd, h), 0.06)
            weights[f"{p}.self_attn.f_b_proj.weight"] = w((d_proj, kd), 0.06)
            weights[f"{p}.self_attn.o_proj.weight"] = w((h, d_proj), 0.06)
            weights[f"{p}.self_attn.q_conv1d.weight"] = w((d_proj, 1, 4), 0.25, torch.float32)
            weights[f"{p}.self_attn.k_conv1d.weight"] = w((d_proj, 1, 4), 0.25, torch.float32)
            weights[f"{p}.self_attn.v_conv1d.weight"] = w((d_proj, 1, 4), 0.25, torch.float32)
            a_log_padded = torch.zeros((128,), dtype=torch.float32)
            a_log_padded[:kh] = torch.randn((kh,), generator=gen, dtype=torch.float32) * 0.4
            weights[f"{p}.self_attn.A_log"] = a_log_padded
            weights[f"{p}.self_attn.dt_bias"] = w((d_proj,), 0.15, torch.float32)
            weights[f"{p}.self_attn.o_norm.weight"] = norm_w(kd, torch.float32)
        else:
            mh = text_cfg["num_attention_heads"]
            ql = text_cfg["q_lora_rank"]
            kvl = text_cfg["kv_lora_rank"]
            qkn = text_cfg["qk_nope_head_dim"]
            qkr = text_cfg["qk_rope_head_dim"]
            vd = text_cfg["v_head_dim"]
            ih = text_cfg["dsa_config"]["index_num_heads"]
            idim = text_cfg["dsa_config"]["index_head_dim"]
            weights[f"{p}.self_attn.q_a_proj.weight"] = w((ql, h), 0.08)
            weights[f"{p}.self_attn.q_a_layernorm.weight"] = norm_w(ql)
            weights[f"{p}.self_attn.q_b_proj.weight"] = w((mh * (qkn + qkr), ql), 0.08)
            weights[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = w((kvl + qkr, h), 0.08)
            weights[f"{p}.self_attn.kv_a_layernorm.weight"] = norm_w(kvl)
            weights[f"{p}.self_attn.kv_b_proj.weight"] = w((mh * (qkn + vd), kvl), 0.08)
            weights[f"{p}.self_attn.g_proj.weight"] = w((mh * vd, h), 0.08)
            weights[f"{p}.self_attn.o_proj.weight"] = w((h, mh * vd), 0.08)
            weights[f"{p}.self_attn.indexer.wq_b.weight"] = w((ih * idim, ql), 0.08)
            weights[f"{p}.self_attn.indexer.wk.weight"] = w((idim, h), 0.08)
            weights[f"{p}.self_attn.indexer.weights_proj.weight"] = w((ih, h), 0.08)
            weights[f"{p}.self_attn.indexer.k_norm.weight"] = norm_w(idim)
            weights[f"{p}.self_attn.indexer.k_norm.bias"] = w((idim,), 0.05)

        if i < text_cfg["first_k_dense_replace"]:
            weights[f"{p}.mlp.gate_proj.weight"] = w((inter, h), 0.05)
            weights[f"{p}.mlp.up_proj.weight"] = w((inter, h), 0.05)
            weights[f"{p}.mlp.down_proj.weight"] = w((h, inter), 0.05)
        else:
            mp_pfx = f"{p}.block_sparse_moe"
            weights[f"{mp_pfx}.gate.weight"] = w((num_experts, h), 0.15)
            weights[f"{mp_pfx}.gate.e_score_correction_bias"] = w((num_experts,), 0.35, torch.float32)
            weights[f"{mp_pfx}.routed_expert_down_proj.weight"] = w((latent, h), 0.05)
            # 贴合真实 Kimi-K3.1-Pro 权重分布（routed_expert_norm.weight 均值 ~0.007），避免随机合成权重放大路由支路。
            weights[f"{mp_pfx}.routed_expert_norm.weight"] = (norm_w(latent).float() * 0.1).to(torch.bfloat16)
            weights[f"{mp_pfx}.routed_expert_up_proj.weight"] = w((h, latent), 0.05)
            weights[f"{mp_pfx}.shared_experts.gate_proj.weight"] = w((shared_inter, h), 0.05)
            weights[f"{mp_pfx}.shared_experts.up_proj.weight"] = w((shared_inter, h), 0.05)
            weights[f"{mp_pfx}.shared_experts.down_proj.weight"] = w((h, shared_inter), 0.05)
            w1_q, w1_s = quantize_mxfp4_ref(w((num_experts, moe_inter, latent), 0.05), swizzled=False)
            w3_q, w3_s = quantize_mxfp4_ref(w((num_experts, moe_inter, latent), 0.05), swizzled=False)
            w2_q, w2_s = quantize_mxfp4_ref(w((num_experts, latent, moe_inter), 0.05), swizzled=False)
            for e in range(num_experts):
                weights[f"{mp_pfx}.experts.{e}.w1.weight_packed"] = w1_q[e]
                weights[f"{mp_pfx}.experts.{e}.w1.weight_scale"] = w1_s[e]
                weights[f"{mp_pfx}.experts.{e}.w3.weight_packed"] = w3_q[e]
                weights[f"{mp_pfx}.experts.{e}.w3.weight_scale"] = w3_s[e]
                weights[f"{mp_pfx}.experts.{e}.w2.weight_packed"] = w2_q[e]
                weights[f"{mp_pfx}.experts.{e}.w2.weight_scale"] = w2_s[e]

    return full_cfg, weights


def save_mini_k31p_checkpoint(dirpath: Path, cfg: dict[str, Any], weights: dict[str, torch.Tensor]) -> None:
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _write_safetensors(dirpath / "model.safetensors", weights)


@torch.inference_mode()
def reference_mini_k31p_logits(
    full_cfg: dict[str, Any],
    weights: dict[str, torch.Tensor],
    token_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Independent unpaged pure-PyTorch mathematical reference for Mini-K3.1-Pro."""
    cfg = full_cfg["text_config"]
    w = {k.removeprefix("language_model."): v.to(device) for k, v in weights.items() if not k.startswith("vision_tower.")}
    t = len(token_ids)
    h = cfg["hidden_size"]
    eps = cfg["rms_norm_eps"]
    bs = cfg["attn_res_block_size"]
    num_layers = cfg["num_hidden_layers"]
    nb = math.ceil(num_layers / bs)

    prefix_sum = F.embedding(torch.tensor(token_ids, dtype=torch.long, device=device), w["model.embed_tokens.weight"])
    bank = torch.empty((t, nb, h), dtype=torch.bfloat16, device=device)
    delta: torch.Tensor | None = None

    for i in range(num_layers):
        p = f"model.layers.{i}"
        is_write = (i % bs) == 0
        prev_vb = math.ceil(i / bs)
        if delta is not None:
            prefix_sum = prefix_sum + delta
        if prev_vb == 0:
            bank[:, 0, :].copy_(prefix_sum)
            attn_in = rmsnorm_ref(prefix_sum, w[f"{p}.input_layernorm.weight"], eps)
        else:
            cw = (w[f"{p}.self_attention_res_norm.weight"].float() * w[f"{p}.self_attention_res_proj.weight"].squeeze(0).float()).to(torch.bfloat16)
            attn_in = attn_residual_ref(prefix_sum, bank, cw, w[f"{p}.input_layernorm.weight"], nvb=prev_vb, eps=eps, write_prefix=is_write)

        if (i + 1) in cfg["linear_attn_config"]["kda_layers"]:
            kh = cfg["linear_attn_config"]["num_heads"]
            kd = cfg["linear_attn_config"]["head_dim"]
            d_proj = kh * kd
            qkv = torch.cat([
                F.linear(attn_in, w[f"{p}.self_attn.q_proj.weight"]),
                F.linear(attn_in, w[f"{p}.self_attn.k_proj.weight"]),
                F.linear(attn_in, w[f"{p}.self_attn.v_proj.weight"]),
            ], dim=-1)
            og = F.linear(attn_in, w[f"{p}.self_attn.g_proj.weight"])
            beta = F.linear(attn_in, w[f"{p}.self_attn.b_proj.weight"])
            raw_g = F.linear(F.linear(attn_in, w[f"{p}.self_attn.f_a_proj.weight"]), w[f"{p}.self_attn.f_b_proj.weight"]).view(t, kh, kd)
            conv_w = torch.cat([
                w[f"{p}.self_attn.q_conv1d.weight"].squeeze(1),
                w[f"{p}.self_attn.k_conv1d.weight"].squeeze(1),
                w[f"{p}.self_attn.v_conv1d.weight"].squeeze(1),
            ], dim=0)
            cs = torch.zeros((2, 3, 3 * d_proj), dtype=torch.bfloat16, device=device)
            ss = torch.zeros((2, kh, kd, kd), dtype=torch.float32, device=device)
            cu = torch.tensor([0, t], dtype=torch.int32, device=device)
            slot = torch.tensor([1], dtype=torch.int32, device=device)
            hi = torch.tensor([False], dtype=torch.bool, device=device)
            q, k, v = kda_causal_conv1d_prefill_ref(qkv, conv_w, cs, cu, slot, has_initial_state=hi, activation="silu", conv_layout="SD")
            core = kda_chunk_prefill_ref(
                q.view(t, kh, kd), k.view(t, kh, kd), v.view(t, kh, kd),
                raw_g, beta, w[f"{p}.self_attn.A_log"][:kh], w[f"{p}.self_attn.dt_bias"].view(kh, kd),
                ss, cu, slot, has_initial_state=hi, lower_bound=-5.0,
            )
            gated = fused_rmsnorm_gated_ref(core, og.view(t, kh, kd), w[f"{p}.self_attn.o_norm.weight"], eps=eps, activation="sigmoid")
            attn_out = F.linear(gated.reshape(t, d_proj), w[f"{p}.self_attn.o_proj.weight"])
        else:
            mh = cfg["num_attention_heads"]
            kvl = cfg["kv_lora_rank"]
            qkn = cfg["qk_nope_head_dim"]
            qkr = cfg["qk_rope_head_dim"]
            vd = cfg["v_head_dim"]
            ih = cfg["dsa_config"]["index_num_heads"]
            idim = cfg["dsa_config"]["index_head_dim"]
            itopk = cfg["dsa_config"]["index_topk"]
            q_lat = rmsnorm_ref(F.linear(attn_in, w[f"{p}.self_attn.q_a_proj.weight"]), w[f"{p}.self_attn.q_a_layernorm.weight"], eps)
            q = F.linear(q_lat, w[f"{p}.self_attn.q_b_proj.weight"]).view(t, mh, qkn + qkr)
            c_kv, k_pe = F.linear(attn_in, w[f"{p}.self_attn.kv_a_proj_with_mqa.weight"]).split((kvl, qkr), dim=-1)
            c_kv = rmsnorm_ref(c_kv, w[f"{p}.self_attn.kv_a_layernorm.weight"], eps)
            k_nope, v = F.linear(c_kv, w[f"{p}.self_attn.kv_b_proj.weight"]).view(t, mh, qkn + vd).split((qkn, vd), dim=-1)
            k = torch.cat((k_nope, k_pe.unsqueeze(1).expand(t, mh, qkr)), dim=-1)
            pos = torch.arange(t, device=device)
            causal = pos.unsqueeze(0) <= pos.unsqueeze(1)
            if t > itopk:
                iq = F.linear(q_lat, w[f"{p}.self_attn.indexer.wq_b.weight"]).view(t, ih, idim).float()
                ik = layernorm_fp32_ref(
                    F.linear(attn_in, w[f"{p}.self_attn.indexer.wk.weight"]),
                    w[f"{p}.self_attn.indexer.k_norm.weight"].float(),
                    w[f"{p}.self_attn.indexer.k_norm.bias"].float(),
                    eps,
                ).float()
                iw = F.linear(attn_in, w[f"{p}.self_attn.indexer.weights_proj.weight"]).float() * ((idim ** -0.5) * (ih ** -0.5))
                sc = (F.relu(torch.einsum("qhd,kd->qhk", iq, ik)) * iw.unsqueeze(-1)).sum(dim=1).masked_fill(~causal, float("-inf"))
                tidx = sc.topk(itopk, dim=-1, sorted=False).indices
                sp = torch.zeros_like(causal)
                sp.scatter_(1, tidx, True)
                mask = torch.where((pos + 1).unsqueeze(1) <= itopk, causal, sp & causal)
            else:
                mask = causal
            ao = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                attn_mask=mask.unsqueeze(0).unsqueeze(0),
                scale=(qkn + qkr) ** -0.5,
                is_causal=False,
            ).squeeze(0).transpose(0, 1).reshape(t, mh * vd)
            attn_out = F.linear(mla_output_gate_ref(ao, F.linear(attn_in, w[f"{p}.self_attn.g_proj.weight"])), w[f"{p}.self_attn.o_proj.weight"])

        if is_write:
            prefix_sum = attn_out
            mlp_nvb = prev_vb + 1
        else:
            prefix_sum = prefix_sum + attn_out
            mlp_nvb = prev_vb
        mlp_cw = (w[f"{p}.mlp_res_norm.weight"].float() * w[f"{p}.mlp_res_proj.weight"].squeeze(0).float()).to(torch.bfloat16)
        mlp_in = attn_residual_ref(prefix_sum, bank, mlp_cw, w[f"{p}.post_attention_layernorm.weight"], nvb=mlp_nvb, eps=eps, write_prefix=False)

        if i < cfg["first_k_dense_replace"]:
            gu = torch.cat([F.linear(mlp_in, w[f"{p}.mlp.gate_proj.weight"]), F.linear(mlp_in, w[f"{p}.mlp.up_proj.weight"])], dim=-1)
            delta = F.linear(situ_and_mul_ref(gu, 4.0, 25.0), w[f"{p}.mlp.down_proj.weight"])
        else:
            mp_pfx = f"{p}.block_sparse_moe"
            rl = moe_router_gemm_ref(mlp_in, w[f"{mp_pfx}.gate.weight"])
            tw, tids = moe_topk_routing_ref(rl, cfg["num_experts_per_token"], e_score_correction_bias=w[f"{mp_pfx}.gate.e_score_correction_bias"])
            lat = F.linear(mlp_in, w[f"{mp_pfx}.routed_expert_down_proj.weight"])
            ne = cfg["num_experts"]
            w13_q = torch.stack([torch.cat([w[f"{mp_pfx}.experts.{e}.w1.weight_packed"], w[f"{mp_pfx}.experts.{e}.w3.weight_packed"]], dim=0) for e in range(ne)], dim=0)
            w13_s = torch.stack([torch.cat([w[f"{mp_pfx}.experts.{e}.w1.weight_scale"], w[f"{mp_pfx}.experts.{e}.w3.weight_scale"]], dim=0) for e in range(ne)], dim=0)
            w2_q = torch.stack([w[f"{mp_pfx}.experts.{e}.w2.weight_packed"] for e in range(ne)], dim=0)
            w2_s = torch.stack([w[f"{mp_pfx}.experts.{e}.w2.weight_scale"] for e in range(ne)], dim=0)
            routed_lat = latent_moe_routed_ref(lat, tids, tw, w13_q, w13_s, w2_q, w2_s, activation="situ", beta=4.0, linear_beta=25.0, swizzled=False)
            routed_lat = rmsnorm_ref(routed_lat, w[f"{mp_pfx}.routed_expert_norm.weight"], eps)
            routed_out = F.linear(routed_lat, w[f"{mp_pfx}.routed_expert_up_proj.weight"])
            sgu = torch.cat([F.linear(mlp_in, w[f"{mp_pfx}.shared_experts.gate_proj.weight"]), F.linear(mlp_in, w[f"{mp_pfx}.shared_experts.up_proj.weight"])], dim=-1)
            shared_out = F.linear(situ_and_mul_ref(sgu, 4.0, 25.0), w[f"{mp_pfx}.shared_experts.down_proj.weight"])
            delta = routed_out + shared_out

    assert delta is not None
    prefix_sum = prefix_sum + delta
    out_cw = (w["model.output_attn_res_norm.weight"].float() * w["model.output_attn_res_proj.weight"].squeeze(0).float()).to(torch.bfloat16)
    final_h = attn_residual_ref(prefix_sum, bank, out_cw, w["model.norm.weight"], nvb=nb, eps=eps, write_prefix=False)
    return F.linear(final_h, w["lm_head.weight"])


@torch.inference_mode()
def reference_greedy_sequence(cfg: dict[str, Any], weights: dict[str, torch.Tensor], prompt: list[int], num_new: int, device: torch.device) -> list[int]:
    seq = list(prompt)
    out: list[int] = []
    for _ in range(num_new):
        logits = reference_mini_k31p_logits(cfg, weights, seq, device)
        nxt = int(torch.argmax(logits[-1]).item())
        out.append(nxt)
        seq.append(nxt)
    return out


def _run_mini_k31p_runner_script(runner: ModelRunner) -> tuple[list[int], list[int], list[torch.Tensor], list[torch.Tensor]]:
    spec = runner.probe_worker_spec()
    assert len(spec.groups) == 2
    assert spec.groups[0].kind == CacheGroupKind.LINEAR_STATE
    assert spec.groups[1].kind == CacheGroupKind.FULL
    assert len(spec.pools) == 2

    init_plan = KVInitPlan(
        rank=runner.rank,
        cache_namespace="mini_k31p",
        page_size=4,
        pools=[
            LocalPoolAllocation(0, num_blocks=16, tier=PoolTier.DEVICE_HBM, bytes_per_block=spec.pools[0].bytes_per_block),
            LocalPoolAllocation(1, num_blocks=32, tier=PoolTier.DEVICE_HBM, bytes_per_block=spec.pools[1].bytes_per_block),
        ],
    )
    runner.init_kv(init_plan)

    got_a: list[int] = []
    got_b: list[int] = []
    logits_a: list[torch.Tensor] = []
    logits_b: list[torch.Tensor] = []

    orig_compute = runner.model.compute_logits
    captured_logits: list[torch.Tensor] = []

    def _capturing_compute_logits(h: torch.Tensor) -> torch.Tensor:
        out = orig_compute(h)
        captured_logits.append(out.detach().cpu())
        return out

    runner.model.compute_logits = _capturing_compute_logits  # type: ignore[method-assign]
    try:
        # Step 1: Chunked Prefill A [0, 4) (KDA slot 0, MLA page 0)
        out1 = runner.execute_plan(
            ExecutionPlan(
                step_id=1,
                rank=runner.rank,
                kind=ExecutionKind.PREFILL,
                new_requests=[
                    NewRequestExec(
                        request_id="A",
                        prompt_token_ids=PROMPT_A,
                        max_new_tokens=5,
                        begin=0,
                        end=4,
                        sample=False,
                        slots=[
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)),
                            GroupSlotDelta(1, 1, FullSlotDelta([0])),
                        ],
                    )
                ],
            )
        )
        if runner.rank == 0:
            assert out1 is not None and out1.items[0].output_tokens == []

        # Snapshot KDA slot 0 (phys 1) into slot 1 (phys 2) via zero-copy state copy to test COW branching!
        kda_backend = runner.attn_backends[0]
        for l_idx in range(kda_backend.num_layers):
            kda_backend.ssm_states[l_idx][2].copy_(kda_backend.ssm_states[l_idx][1])
            kda_backend.conv_states[l_idx][2].copy_(kda_backend.conv_states[l_idx][1])

        # Step 2: Chunked Prefill A [4, 10) (append MLA pages 1, 2) + sample first token of A!
        captured_logits.clear()
        out2 = runner.execute_plan(
            ExecutionPlan(
                step_id=2,
                rank=runner.rank,
                kind=ExecutionKind.PREFILL,
                cached_requests=[
                    CachedRequestExec(
                        request_id="A",
                        begin=4,
                        end=10,
                        sample=True,
                        slot_deltas=[GroupSlotDelta(1, 1, FullSlotDelta([1, 2]))],
                    )
                ],
            )
        )
        if runner.rank == 0:
            assert out2 is not None
            got_a.extend(out2.items[0].output_tokens)
            logits_a.append(captured_logits[-1][0])

        # Step 3: Mixed batch! Decode A [10, 11) + Prefill B [4, 6) sharing MLA page 0 & KDA COW restore_from=1!
        captured_logits.clear()
        out3 = runner.execute_plan(
            ExecutionPlan(
                step_id=3,
                rank=runner.rank,
                kind=ExecutionKind.PREFILL,
                new_requests=[
                    NewRequestExec(
                        request_id="B",
                        prompt_token_ids=PROMPT_B,
                        max_new_tokens=4,
                        begin=4,
                        end=6,
                        sample=True,
                        slots=[
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=2, restore_from=1)),
                            GroupSlotDelta(1, 1, FullSlotDelta([0, 3])),
                        ],
                    )
                ],
                cached_requests=[CachedRequestExec(request_id="A", begin=10, end=11, sample=True)],
            )
        )
        if runner.rank == 0:
            assert out3 is not None
            got_b.extend(out3.items[0].output_tokens)
            got_a.extend(out3.items[1].output_tokens)
            logits_b.append(captured_logits[-1][0])
            logits_a.append(captured_logits[-1][1])

        # Step 4..6: Pure Decode for A & B (clearing B's restore_from on step 4, crossing MLA page boundary!)
        for step_idx, (a_pos, b_pos) in enumerate(((11, 6), (12, 7), (13, 8)), start=4):
            a_deltas = [GroupSlotDelta(1, 1, FullSlotDelta([4]))] if a_pos == 12 else []
            b_deltas = []
            if step_idx == 4:
                b_deltas.append(GroupSlotDelta(0, 0, LinearStateDelta(clear_restore_from=True)))
            if b_pos == 8:
                b_deltas.append(GroupSlotDelta(1, 1, FullSlotDelta([5])))
            captured_logits.clear()
            out_d = runner.execute_plan(
                ExecutionPlan(
                    step_id=step_idx,
                    rank=runner.rank,
                    kind=ExecutionKind.DECODE,
                    cached_requests=[
                        CachedRequestExec(request_id="A", begin=a_pos, end=a_pos + 1, sample=True, slot_deltas=a_deltas),
                        CachedRequestExec(request_id="B", begin=b_pos, end=b_pos + 1, sample=True, slot_deltas=b_deltas),
                    ],
                )
            )
            if runner.rank == 0:
                assert out_d is not None
                got_a.extend(out_d.items[0].output_tokens)
                got_b.extend(out_d.items[1].output_tokens)
                logits_a.append(captured_logits[-1][0])
                logits_b.append(captured_logits[-1][1])

        # Step 7: Dummy + Step 8: Cleanup
        assert runner.execute_plan(ExecutionPlan(step_id=7, rank=runner.rank, kind=ExecutionKind.DUMMY)) is None
        assert runner.execute_plan(
            ExecutionPlan(step_id=8, rank=runner.rank, kind=ExecutionKind.CLEANUP, finished_request_ids=["A", "B"])
        ) is None
        return got_a, got_b, logits_a, logits_b
    finally:
        runner.model.compute_logits = orig_compute  # type: ignore[method-assign]


@torch.inference_mode()
def _runner_greedy_sequence(
    ckpt_dir: Path, prompt: list[int], num_new: int
) -> tuple[list[int], torch.Tensor]:
    """Generate greedy tokens and initial prefill logits from single-GPU unchunked ModelRunner."""
    init_parallel_state(rank=0, world_size=1, tp_size=1)
    runner = ModelRunner(
        WorkerConfig(
            model_path=str(ckpt_dir),
            page_size=4,
            gpu_memory_utilization=0.85,
            max_reqs=16,
            max_model_len=64,
            max_blocks=32,
        )
    )
    try:
        spec = runner.probe_worker_spec()
        runner.init_kv(
            KVInitPlan(
                rank=0,
                cache_namespace="mini_k31p_ref",
                page_size=4,
                pools=[
                    LocalPoolAllocation(0, 16, PoolTier.DEVICE_HBM, spec.pools[0].bytes_per_block),
                    LocalPoolAllocation(1, 32, PoolTier.DEVICE_HBM, spec.pools[1].bytes_per_block),
                ],
            )
        )
        num_pages = (len(prompt) + 3) // 4
        # Capture exact prefill logits via forward + compute_logits for continuous cosine check vs PyTorch ref.
        slot = runner.request_slots.add_request("P", prompt)
        runner.attn_backends[0].apply_deltas([(slot, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)))])
        runner.attn_backends[1].apply_deltas(
            [(slot, True, GroupSlotDelta(1, 1, FullSlotDelta(list(range(num_pages)))))]
        )
        batch, _, _ = runner._build_step_batch(
            [(NewRequestExec("P", prompt, num_new, [], 0, len(prompt), True), slot)]
        )
        prefill_logits = runner.model.compute_logits(runner._run_forward(batch))
        first_tok = int(runner.sampler(prefill_logits[-1:], output_rank=0).item())
        runner.request_slots.update_sampled_tokens([slot], torch.tensor([first_tok], dtype=torch.int32, device=runner.device))

        out = [first_tok]
        next_page = num_pages
        for step_idx in range(1, num_new):
            pos = len(prompt) + step_idx - 1
            deltas = []
            if pos % 4 == 0:
                deltas.append(GroupSlotDelta(1, 1, FullSlotDelta([next_page])))
                next_page += 1
            res = runner.execute_plan(
                ExecutionPlan(
                    step_id=step_idx + 1,
                    rank=0,
                    kind=ExecutionKind.DECODE,
                    cached_requests=[CachedRequestExec("P", pos, pos + 1, True, deltas)],
                )
            )
            assert res is not None
            out.extend(res.items[0].output_tokens)
        return out, prefill_logits
    finally:
        runner.close()


@torch.inference_mode()
def test_mini_k31p_1gpu_and_tp2_e2e(cpp_e2e_bin: str | None = None) -> None:
    cfg, weights = build_mini_k31p_checkpoint(seed=101)
    dev = torch.device("cuda", 0)
    ref_logits_a = reference_mini_k31p_logits(cfg, weights, PROMPT_A, dev)
    ref_logits_b = reference_mini_k31p_logits(cfg, weights, PROMPT_B, dev)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "mini_k31p"
        save_mini_k31p_checkpoint(ckpt_dir, cfg, weights)

        # 0. Verify SM103 AOT ModelRunner prefill logits match independent pure-PyTorch reference!
        base_a, got_logits_a = _runner_greedy_sequence(ckpt_dir, PROMPT_A, num_new=6)
        base_b, got_logits_b = _runner_greedy_sequence(ckpt_dir, PROMPT_B, num_new=5)
        cos_a = float(F.cosine_similarity(got_logits_a.float().reshape(-1), ref_logits_a.float().reshape(-1), dim=0))
        cos_b = float(F.cosine_similarity(got_logits_b.float().reshape(-1), ref_logits_b.float().reshape(-1), dim=0))
        assert cos_a > 0.998 and cos_b > 0.998, f"Logits mismatch vs PyTorch ref: cos_a={cos_a:.6f}, cos_b={cos_b:.6f}"
        assert base_a[0] == int(ref_logits_a[-1].argmax().item())
        assert base_b[0] == int(ref_logits_b[-1].argmax().item())
        print(
            f"[PASS] Mini-K3.1p vs pure-PyTorch ref: cos_a={cos_a:.6f}, cos_b={cos_b:.6f}, "
            f"A={base_a}, B={base_b}"
        )

        # 1. Single-GPU ModelRunner E2E (Chunked Prefill + KDA COW + Shared MLA Prefix + Mixed + Decode + Dummy + Cleanup)
        init_parallel_state(rank=0, world_size=1, tp_size=1)
        runner = ModelRunner(
            WorkerConfig(
                model_path=str(ckpt_dir),
                page_size=4,
                gpu_memory_utilization=0.85,
                max_reqs=16,
                max_model_len=64,
                max_blocks=32,
            )
        )
        try:
            got_a, got_b, logits_a_tp1, logits_b_tp1 = _run_mini_k31p_runner_script(runner)
        finally:
            runner.close()
        assert got_a[0] == base_a[0] and got_b[0] == base_b[0], (
            f"1-GPU chunked/COW prefill mismatch: A0={got_a[0]} vs {base_a[0]}, B0={got_b[0]} vs {base_b[0]}"
        )
        cos_a0 = float(F.cosine_similarity(logits_a_tp1[0].float(), ref_logits_a[-1].float().cpu(), dim=0))
        cos_b0 = float(F.cosine_similarity(logits_b_tp1[0].float(), ref_logits_b[-1].float().cpu(), dim=0))
        assert cos_a0 > 0.995 and cos_b0 > 0.995, f"Chunked/COW logits mismatch: cos_a0={cos_a0:.6f}, cos_b0={cos_b0:.6f}"
        # Also verify multi-step decoded logits match pure-PyTorch teacher-forced reference at every step!
        seq_a_tf = list(PROMPT_A) + got_a[:-1]
        ref_a_tf = reference_mini_k31p_logits(cfg, weights, seq_a_tf, dev)[len(PROMPT_A) - 1 :].cpu()
        step_cos_a = [
            float(F.cosine_similarity(la.float(), ra.float(), dim=0)) for la, ra in zip(logits_a_tp1, ref_a_tf)
        ]
        seq_b_tf = list(PROMPT_B) + got_b[:-1]
        ref_b_tf = reference_mini_k31p_logits(cfg, weights, seq_b_tf, dev)[len(PROMPT_B) - 1 :].cpu()
        step_cos_b = [
            float(F.cosine_similarity(lb.float(), rb.float(), dim=0)) for lb, rb in zip(logits_b_tp1, ref_b_tf)
        ]
        assert min(step_cos_a) > 0.93 and (sum(step_cos_a) / len(step_cos_a)) > 0.975 and min(step_cos_b) > 0.985, (
            f"1-GPU step logits cosine too low: A={step_cos_a}, B={step_cos_b}"
        )
        print(
            f"[PASS] test_mini_k31p_1gpu_e2e: A={got_a} (min_cos={min(step_cos_a):.5f}), "
            f"B={got_b} (min_cos={min(step_cos_b):.5f})"
        )

        # 2. 2-GPU NCCL TP=2 ModelRunner E2E (sharded KDA heads + TP-shared MLA + sharded MXFP4 experts!)
        assert torch.cuda.device_count() >= 2
        port = _find_free_port()
        out_path = Path(tmpdir) / "tp2_out.pt"
        mp.spawn(_tp2_mini_k31p_worker, args=(port, str(ckpt_dir), str(out_path)), nprocs=2, join=True)
        res = torch.load(out_path, weights_only=False)
        assert res["A"][0] == base_a[0] and res["B"][0] == base_b[0]
        tp2_cos_a0 = float(F.cosine_similarity(res["logits_a"][0].float(), logits_a_tp1[0].float(), dim=0))
        tp2_cos_b0 = float(F.cosine_similarity(res["logits_b"][0].float(), logits_b_tp1[0].float(), dim=0))
        # Verify TP=2 multi-step decode logits against teacher-forced PyTorch ref (tolerant of discrete argmax flips).
        ref_a_tp2 = reference_mini_k31p_logits(cfg, weights, list(PROMPT_A) + res["A"][:-1], dev)[len(PROMPT_A) - 1 :].cpu()
        ref_b_tp2 = reference_mini_k31p_logits(cfg, weights, list(PROMPT_B) + res["B"][:-1], dev)[len(PROMPT_B) - 1 :].cpu()
        tp2_min_cos_a = min(
            float(F.cosine_similarity(la.float(), ra.float(), dim=0)) for la, ra in zip(res["logits_a"], ref_a_tp2)
        )
        tp2_min_cos_b = min(
            float(F.cosine_similarity(lb.float(), rb.float(), dim=0)) for lb, rb in zip(res["logits_b"], ref_b_tp2)
        )
        assert tp2_cos_a0 > 0.995 and tp2_cos_b0 > 0.995 and tp2_min_cos_a > 0.93 and tp2_min_cos_b > 0.985, (
            f"TP=2 logits mismatch: cos_a0={tp2_cos_a0:.5f}, cos_b0={tp2_cos_b0:.5f}, "
            f"min_a={tp2_min_cos_a:.5f}, min_b={tp2_min_cos_b:.5f}"
        )
        print(
            f"[PASS] test_mini_k31p_tp2_nccl_e2e: A={res['A']} (min_cos={tp2_min_cos_a:.5f}), "
            f"B={res['B']} (min_cos={tp2_min_cos_b:.5f})"
        )

        # 3. Real C++ Engine + KVManager (Hybrid KDA+MLA) + gRPC InstanceRuntime + Shared DRAM SCM_RIGHTS E2E
        if cpp_e2e_bin:
            a_csv = ",".join(str(x) for x in base_a)
            b_csv = ",".join(str(x) for x in base_b)
            for tp in (1, 2):
                cmd = [
                    cpp_e2e_bin,
                    sys.executable,
                    str(PYTHON_ROOT),
                    str(ckpt_dir),
                    str(tp),
                    str(_find_free_port()),
                    a_csv,
                    b_csv,
                    "--hybrid",
                ]
                subprocess.run(cmd, check=True)
                print(f"[PASS] C++ Engine + KVManager (Hybrid KDA+MLA) + gRPC + Shared DRAM E2E (TP={tp})")


def _tp2_mini_k31p_worker(rank: int, port: int, ckpt_dir: str, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    ps = init_parallel_state(rank=rank, world_size=2, tp_size=2)
    runner = None
    try:
        runner = ModelRunner(
            WorkerConfig(
                model_path=ckpt_dir,
                page_size=4,
                gpu_memory_utilization=0.85,
                max_reqs=16,
                max_model_len=64,
                max_blocks=32,
            ),
            output_rank=0,
        )
        got_a, got_b, logits_a, logits_b = _run_mini_k31p_runner_script(runner)
        if rank == 0:
            torch.save({"A": got_a, "B": got_b, "logits_a": logits_a, "logits_b": logits_b}, out_path)
    finally:
        if runner is not None:
            runner.close()
        ps.destroy()


def test_real_k31p_config_and_weight_map_coverage() -> None:
    real_dir = Path("/mnt/beegfs/models/Kimi-K3.1-Pro")
    if not real_dir.exists():
        print("[SKIP] real Kimi-K3.1-Pro directory not mounted")
        return

    cfg = load_model_config(real_dir)
    assert cfg["num_hidden_layers"] == 93
    assert cfg["hidden_size"] == 7168
    assert cfg["max_position_embeddings"] == 1048576
    assert cfg["num_experts"] == 896
    assert len(cfg["linear_attn_config"]["kda_layers"]) == 69
    assert len(cfg["linear_attn_config"]["full_attn_layers"]) == 24

    index = json.loads((real_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    kda_layers = set(cfg["linear_attn_config"]["kda_layers"])

    # Verify every single key in the 1.45 TB checkpoint matches our KimiLinearForCausalLM loader rules!
    valid_top = {
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.output_attn_res_norm.weight",
        "model.output_attn_res_proj.weight",
        "lm_head.weight",
    }
    valid_common_layer = {
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attention_res_norm.weight",
        "self_attention_res_proj.weight",
        "mlp_res_norm.weight",
        "mlp_res_proj.weight",
    }
    valid_kda = {
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.g_proj.weight",
        "self_attn.b_proj.weight",
        "self_attn.f_a_proj.weight",
        "self_attn.f_b_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_conv1d.weight",
        "self_attn.k_conv1d.weight",
        "self_attn.v_conv1d.weight",
        "self_attn.A_log",
        "self_attn.dt_bias",
        "self_attn.o_norm.weight",
    }
    valid_mla_dsa = {
        "self_attn.q_a_proj.weight",
        "self_attn.q_a_layernorm.weight",
        "self_attn.q_b_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
        "self_attn.kv_a_layernorm.weight",
        "self_attn.kv_b_proj.weight",
        "self_attn.g_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.indexer.wq_b.weight",
        "self_attn.indexer.wk.weight",
        "self_attn.indexer.weights_proj.weight",
        "self_attn.indexer.k_norm.weight",
        "self_attn.indexer.k_norm.bias",
    }
    valid_dense_mlp = {"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"}
    valid_moe_static = {
        "block_sparse_moe.gate.weight",
        "block_sparse_moe.gate.e_score_correction_bias",
        "block_sparse_moe.routed_expert_down_proj.weight",
        "block_sparse_moe.routed_expert_norm.weight",
        "block_sparse_moe.routed_expert_up_proj.weight",
        "block_sparse_moe.shared_experts.gate_proj.weight",
        "block_sparse_moe.shared_experts.up_proj.weight",
        "block_sparse_moe.shared_experts.down_proj.weight",
    }

    lang_keys = 0
    vision_keys = 0
    expert_keys = 0
    unknown: list[str] = []
    for raw in weight_map:
        if raw.startswith(("vision_tower.", "mm_projector.")):
            vision_keys += 1
            continue
        lang_keys += 1
        name = raw.removeprefix("language_model.")
        if name in valid_top:
            continue
        if name.startswith("model.layers."):
            parts = name.split(".")
            l_idx = int(parts[2])
            sfx = ".".join(parts[3:])
            if sfx in valid_common_layer:
                continue
            if (l_idx + 1) in kda_layers and sfx in valid_kda:
                continue
            if (l_idx + 1) not in kda_layers and sfx in valid_mla_dsa:
                continue
            if l_idx == 0 and sfx in valid_dense_mlp:
                continue
            if l_idx >= 1 and sfx in valid_moe_static:
                continue
            if l_idx >= 1 and sfx.startswith("block_sparse_moe.experts."):
                ep = sfx.split(".")
                if len(ep) == 5 and ep[3] in ("w1", "w2", "w3") and ep[4] in ("weight_packed", "weight_scale"):
                    expert_keys += 1
                    continue
        unknown.append(raw)

    assert not unknown, f"unmapped real Kimi-K3.1-Pro weight keys ({len(unknown)}): {unknown[:10]}"
    assert expert_keys == 92 * 896 * 6, f"unexpected expert tensor count: {expert_keys}"
    print(
        f"[PASS] test_real_k31p_config_and_weight_map_coverage: "
        f"total={len(weight_map)}, lang={lang_keys} (experts={expert_keys}), vision_skipped={vision_keys}, unknown=0"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpp-e2e-bin", type=str, default=None)
    args = parser.parse_args()
    test_mini_k31p_1gpu_and_tp2_e2e(cpp_e2e_bin=args.cpp_e2e_bin)
    test_real_k31p_config_and_weight_map_coverage()
    print("ALL PHASE K3 E2E TESTS PASSED")


if __name__ == "__main__":
    main()
