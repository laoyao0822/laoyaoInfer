"""Real SM103 GPU verification for Phase K1 laoyaoOps layers and Latent MXFP4 MoE (TP=1 & TP=2)."""

from __future__ import annotations

import os
from pathlib import Path
import socket
import sys

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from laoyao_ops.kernels.ref.basic import (
    _swizzle_ue8m0_32_4_4_ref,
    fused_rmsnorm_gated_ref,
    layernorm_fp32_ref,
    rmsnorm_ref,
    silu_and_mul_ref,
    situ_and_mul_ref,
)
from laoyao_ops.kernels.ref.kimi_k3 import attn_residual_ref
from laoyao_ops.kernels.ref.moe import (
    latent_moe_routed_ref,
    moe_router_gemm_ref,
    moe_topk_routing_ref,
    quantize_mxfp4_ref,
)

from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.layers.activation import SiLUAndMul, SiTUAndMul
from laoyao_infer.layers.latent_moe import LatentMoE, swizzle_mxfp4_scales
from laoyao_infer.layers.norm import AttnResidual, FusedRMSNormGated, LayerNormFP32, RMSNorm
from laoyao_infer.layers.sampler import GreedySampler


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@torch.inference_mode()
def test_basic_laoyao_ops_layers() -> None:
    dev = torch.device("cuda", 0)
    torch.manual_seed(100)

    # 1. RMSNorm (small dynamic H + Kimi K3.1p H=7168)
    for h in (128, 7168):
        norm = RMSNorm(h, 1e-5, torch.bfloat16, dev)
        w = (0.7 + 0.6 * torch.rand((h,), dtype=torch.float32)).to(torch.bfloat16)
        norm.load_weight(w)
        x = torch.randn((16, h), dtype=torch.bfloat16, device=dev)
        out = norm(x)
        ref = rmsnorm_ref(x, w.to(dev), eps=1e-5)
        max_diff = float((out.float() - ref.float()).abs().max())
        assert max_diff <= 2e-2, f"RMSNorm H={h} max_diff={max_diff}"

    # 2. LayerNormFP32 (Kimi K3.1p DSA indexer k_norm: BF16 checkpoint loaded as FP32 params)
    ln = LayerNormFP32(128, 1e-5, dev, bias=True)
    w_bf16 = torch.randn((128,), dtype=torch.bfloat16)
    b_bf16 = torch.randn((128,), dtype=torch.bfloat16)
    ln.load_weight(w_bf16)
    ln.load_bias(b_bf16)
    x = torch.randn((32, 128), dtype=torch.bfloat16, device=dev)
    out = ln(x)
    ref = layernorm_fp32_ref(x, w_bf16.float().to(dev), b_bf16.float().to(dev), eps=1e-5)
    assert float((out.float() - ref.float()).abs().max()) <= 2e-2

    # 3. FusedRMSNormGated (KDA o_norm)
    gn = FusedRMSNormGated(128, 1e-5, dev, weight_dtype=torch.float32, activation="sigmoid")
    gw = torch.randn((128,), dtype=torch.float32)
    gn.load_weight(gw)
    x3 = torch.randn((8, 12, 128), dtype=torch.bfloat16, device=dev)
    g3 = torch.randn((8, 12, 128), dtype=torch.bfloat16, device=dev)
    out = gn(x3, g3)
    ref = fused_rmsnorm_gated_ref(x3, g3, gw.to(dev), eps=1e-5, activation="sigmoid")
    assert float((out.float() - ref.float()).abs().max()) <= 2e-2

    # 4. SiLUAndMul & SiTUAndMul
    gu = torch.randn((24, 512), dtype=torch.bfloat16, device=dev)
    assert float((SiLUAndMul()(gu).float() - silu_and_mul_ref(gu).float()).abs().max()) <= 2e-2
    assert float((SiTUAndMul(4.0, 25.0)(gu).float() - situ_and_mul_ref(gu, 4.0, 25.0).float()).abs().max()) <= 2e-2

    # 5. AttnResidual (dynamic H=256 and specialized K3.1p H=7168 decode + prefill, with write_prefix)
    for h, t, nvb, write_prefix in ((256, 8, 2, True), (7168, 4, 3, False), (7168, 96, 4, True)):
        ar = AttnResidual(h, 1e-5, torch.bfloat16, dev)
        rn_w = (0.8 + 0.4 * torch.rand((h,))).to(torch.bfloat16)
        rp_w = (0.1 * torch.randn((1, h))).to(torch.bfloat16)
        on_w = (0.8 + 0.4 * torch.rand((h,))).to(torch.bfloat16).to(dev)
        ar.load_res_norm_weight(rn_w)
        ar.load_res_proj_weight(rp_w)
        prefix = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        bank = torch.randn((t, 8, h), dtype=torch.bfloat16, device=dev)
        bank_ref = bank.clone()
        out = ar(prefix, bank, on_w, nvb=nvb, write_prefix=write_prefix)
        cw = (rn_w.float() * rp_w.squeeze(0).float()).to(torch.bfloat16).to(dev)
        ref = attn_residual_ref(prefix, bank_ref, cw, on_w, nvb=nvb, eps=1e-5, write_prefix=write_prefix)
        max_diff = float((out.float() - ref.float()).abs().max())
        assert max_diff <= 3e-2, f"AttnResidual H={h} T={t} max_diff={max_diff}"
        if write_prefix:
            assert torch.equal(bank[:, nvb, :], prefix)
            assert torch.equal(bank, bank_ref)

    # 6. GreedySampler
    logits = torch.randn((8, 1024), dtype=torch.bfloat16, device=dev)
    toks = GreedySampler()(logits, output_rank=0)
    assert toks.dtype == torch.int32
    assert torch.equal(toks, torch.argmax(logits, dim=-1).to(torch.int32))
    print("[PASS] test_basic_laoyao_ops_layers")


@torch.inference_mode()
def test_swizzle_mxfp4_scales_matches_ref() -> None:
    dev = torch.device("cuda", 0)
    torch.manual_seed(101)
    s_w1 = torch.randint(100, 140, (256, 8), dtype=torch.uint8, device=dev)
    s_w3 = torch.randint(100, 140, (256, 8), dtype=torch.uint8, device=dev)
    sw_w1 = swizzle_mxfp4_scales(s_w1)
    sw_w3 = swizzle_mxfp4_scales(s_w3)
    sw_cat = torch.cat([sw_w1, sw_w3], dim=0)
    ref_cat = _swizzle_ue8m0_32_4_4_ref(torch.cat([s_w1, s_w3], dim=0))
    assert torch.equal(sw_cat, ref_cat), "independent w1/w3 swizzle must be bit-identical to concatenated swizzle"
    print("[PASS] test_swizzle_mxfp4_scales_matches_ref")


def _build_synthetic_latent_moe_weights(
    seed: int,
    hidden: int = 256,
    latent: int = 256,
    inter: int = 128,
    num_experts: int = 8,
    num_shared_experts: int = 2,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand_bf16(shape: tuple[int, ...], scale: float = 0.08) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    w1_f = rand_bf16((num_experts, inter, latent), 0.12)
    w3_f = rand_bf16((num_experts, inter, latent), 0.12)
    w2_f = rand_bf16((num_experts, latent, inter), 0.12)
    w1_q, w1_s = quantize_mxfp4_ref(w1_f, swizzled=False)
    w3_q, w3_s = quantize_mxfp4_ref(w3_f, swizzled=False)
    w2_q, w2_s = quantize_mxfp4_ref(w2_f, swizzled=False)

    shared_inter = num_shared_experts * inter
    return {
        "gate.weight": rand_bf16((num_experts, hidden), 0.15),
        "gate.e_score_correction_bias": (torch.randn((num_experts,), generator=gen, dtype=torch.float32) * 0.05),
        "routed_expert_down_proj.weight": rand_bf16((latent, hidden), 0.08),
        "routed_expert_norm.weight": (0.8 + 0.4 * torch.rand((latent,), generator=gen)).to(torch.bfloat16),
        "routed_expert_up_proj.weight": rand_bf16((hidden, latent), 0.08),
        "shared_experts.gate_proj.weight": rand_bf16((shared_inter, hidden), 0.08),
        "shared_experts.up_proj.weight": rand_bf16((shared_inter, hidden), 0.08),
        "shared_experts.down_proj.weight": rand_bf16((hidden, shared_inter), 0.08),
        "w1_q": w1_q,
        "w1_s": w1_s,
        "w3_q": w3_q,
        "w3_s": w3_s,
        "w2_q": w2_q,
        "w2_s": w2_s,
        "w1_f": w1_f,
        "w3_f": w3_f,
        "w2_f": w2_f,
    }


def _load_latent_moe_from_packed(moe: LatentMoE, w: dict[str, torch.Tensor]) -> None:
    moe.gate.load_weight(w["gate.weight"])
    moe.load_correction_bias(w["gate.e_score_correction_bias"])
    moe.routed_expert_down_proj.load_weight(w["routed_expert_down_proj.weight"])
    assert moe.routed_expert_norm is not None
    moe.routed_expert_norm.load_weight(w["routed_expert_norm.weight"])
    moe.routed_expert_up_proj.load_weight(w["routed_expert_up_proj.weight"])
    assert moe.shared_experts is not None
    moe.shared_experts.gate_up_proj.load_sub_weight(0, w["shared_experts.gate_proj.weight"])
    moe.shared_experts.gate_up_proj.load_sub_weight(1, w["shared_experts.up_proj.weight"])
    moe.shared_experts.down_proj.load_weight(w["shared_experts.down_proj.weight"])
    for e in range(moe.num_experts):
        moe.load_expert_packed(e, "w1", w["w1_q"][e])
        moe.load_expert_scale(e, "w1", w["w1_s"][e])
        moe.load_expert_packed(e, "w3", w["w3_q"][e])
        moe.load_expert_scale(e, "w3", w["w3_s"][e])
        moe.load_expert_packed(e, "w2", w["w2_q"][e])
        moe.load_expert_scale(e, "w2", w["w2_s"][e])


@torch.inference_mode()
def _latent_moe_reference(x: torch.Tensor, w: dict[str, torch.Tensor], top_k: int) -> torch.Tensor:
    dev = x.device
    router_logits = moe_router_gemm_ref(x, w["gate.weight"].to(dev))
    topk_w, topk_ids = moe_topk_routing_ref(
        router_logits,
        top_k,
        e_score_correction_bias=w["gate.e_score_correction_bias"].to(dev),
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
    )
    latent = F.linear(x, w["routed_expert_down_proj.weight"].to(dev))
    latent = rmsnorm_ref(latent, w["routed_expert_norm.weight"].to(dev), eps=1e-5)

    w13_q = torch.cat([w["w1_q"], w["w3_q"]], dim=1).to(dev)
    w13_s = torch.cat([w["w1_s"], w["w3_s"]], dim=1).to(dev)
    w2_q = w["w2_q"].to(dev)
    w2_s = w["w2_s"].to(dev)
    routed_latent = latent_moe_routed_ref(
        latent,
        topk_ids,
        topk_w,
        w13_q,
        w13_s,
        w2_q,
        w2_s,
        activation="situ",
        beta=4.0,
        linear_beta=25.0,
        swizzled=False,
    )
    routed_out = F.linear(routed_latent, w["routed_expert_up_proj.weight"].to(dev))
    shared_gu = torch.cat(
        [
            F.linear(x, w["shared_experts.gate_proj.weight"].to(dev)),
            F.linear(x, w["shared_experts.up_proj.weight"].to(dev)),
        ],
        dim=-1,
    )
    shared_out = F.linear(situ_and_mul_ref(shared_gu, 4.0, 25.0), w["shared_experts.down_proj.weight"].to(dev))
    return routed_out + shared_out


@torch.inference_mode()
def test_latent_moe_tp1_prefill_and_decode() -> None:
    init_parallel_state(rank=0, world_size=1, tp_size=1)
    dev = torch.device("cuda", 0)
    w = _build_synthetic_latent_moe_weights(seed=202)
    moe = LatentMoE(
        hidden_size=256,
        latent_size=256,
        moe_intermediate_size=128,
        num_experts=8,
        top_k=2,
        dtype=torch.bfloat16,
        device=dev,
        num_shared_experts=2,
        decode_max_tokens=32,
    )
    _load_latent_moe_from_packed(moe, w)

    # Also verify load_unquantized_experts produces identical buffers.
    moe2 = LatentMoE(
        hidden_size=256,
        latent_size=256,
        moe_intermediate_size=128,
        num_experts=8,
        top_k=2,
        dtype=torch.bfloat16,
        device=dev,
        num_shared_experts=2,
        decode_max_tokens=32,
    )
    moe2.load_unquantized_experts(w["w1_f"], w["w3_f"], w["w2_f"])
    assert torch.equal(moe.w13_q, moe2.w13_q)
    assert torch.equal(moe.w13_sf, moe2.w13_sf)
    assert torch.equal(moe.w2_q, moe2.w2_q)
    assert torch.equal(moe.w2_sf, moe2.w2_sf)

    torch.manual_seed(203)
    for tag, num_tokens in (("decode", 4), ("prefill", 64)):
        x = torch.randn((num_tokens, 256), dtype=torch.bfloat16, device=dev)
        out = moe(x)
        ref = _latent_moe_reference(x, w, top_k=2)
        cos = float(F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0))
        rel_l2 = float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
        max_diff = float((out.float() - ref.float()).abs().max())
        ref_max = float(ref.float().abs().max())
        assert cos > 0.9995 and rel_l2 < 2e-2, (
            f"LatentMoE {tag}: cos={cos:.6f}, rel_l2={rel_l2:.5f}, max_diff={max_diff:.5f}, ref_max={ref_max:.3f}"
        )
        print(f"[PASS] test_latent_moe_tp1_{tag}: cos={cos:.6f}, rel_l2={rel_l2:.5f}, max_diff={max_diff:.5f}, ref_max={ref_max:.3f}")


def _tp2_latent_moe_worker(rank: int, port: int, seed: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    ps = init_parallel_state(rank=rank, world_size=2, tp_size=2)
    try:
        dev = torch.device("cuda", rank)
        w = _build_synthetic_latent_moe_weights(seed=seed)
        moe = LatentMoE(
            hidden_size=256,
            latent_size=256,
            moe_intermediate_size=128,
            num_experts=8,
            top_k=2,
            dtype=torch.bfloat16,
            device=dev,
            num_shared_experts=2,
            decode_max_tokens=32,
        )
        _load_latent_moe_from_packed(moe, w)

        gen = torch.Generator(device="cpu").manual_seed(seed + 77)
        x_dec = torch.randn((4, 256), generator=gen, dtype=torch.bfloat16).to(dev)
        x_pre = torch.randn((64, 256), generator=gen, dtype=torch.bfloat16).to(dev)
        with torch.inference_mode():
            y_dec = moe(x_dec)
            y_pre = moe(x_pre)
        if rank == 0:
            torch.save({"dec": y_dec.cpu(), "pre": y_pre.cpu(), "x_dec": x_dec.cpu(), "x_pre": x_pre.cpu()}, f"{out_dir}/tp2.pt")
    finally:
        ps.destroy()


@torch.inference_mode()
def test_latent_moe_tp2_single_allreduce() -> None:
    assert torch.cuda.device_count() >= 2, "TP=2 test requires >= 2 GPUs"
    import tempfile

    seed = 303
    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        mp.spawn(_tp2_latent_moe_worker, args=(port, seed, tmpdir), nprocs=2, join=True)
        res = torch.load(f"{tmpdir}/tp2.pt", weights_only=True)

    init_parallel_state(rank=0, world_size=1, tp_size=1)
    dev = torch.device("cuda", 0)
    w = _build_synthetic_latent_moe_weights(seed=seed)
    moe_ref = LatentMoE(
        hidden_size=256,
        latent_size=256,
        moe_intermediate_size=128,
        num_experts=8,
        top_k=2,
        dtype=torch.bfloat16,
        device=dev,
        num_shared_experts=2,
        decode_max_tokens=32,
    )
    _load_latent_moe_from_packed(moe_ref, w)

    for tag, x_key, y_key in (("decode", "x_dec", "dec"), ("prefill", "x_pre", "pre")):
        y_tp1 = moe_ref(res[x_key].to(dev))
        y_tp2 = res[y_key].to(dev)
        cos = float(F.cosine_similarity(y_tp1.float().reshape(-1), y_tp2.float().reshape(-1), dim=0))
        rel_l2 = float((y_tp1.float() - y_tp2.float()).norm() / y_tp1.float().norm().clamp_min(1e-6))
        max_diff = float((y_tp1.float() - y_tp2.float()).abs().max())
        assert cos > 0.9999 and rel_l2 < 1e-2, f"TP=2 {tag} mismatch vs TP=1: cos={cos}, rel_l2={rel_l2}, max_diff={max_diff}"
        print(f"[PASS] test_latent_moe_tp2_{tag}: cos={cos:.6f}, rel_l2={rel_l2:.5f}, max_diff={max_diff:.5f}")


def main() -> None:
    test_basic_laoyao_ops_layers()
    test_swizzle_mxfp4_scales_matches_ref()
    test_latent_moe_tp1_prefill_and_decode()
    test_latent_moe_tp2_single_allreduce()
    print("ALL PHASE K1 TESTS PASSED")


if __name__ == "__main__":
    main()
