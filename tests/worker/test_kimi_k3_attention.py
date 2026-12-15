"""Targeted GPU verification for KDA zero-copy dual-slot COW, SM103 AOT MLA+DSA paths/formats, and hybrid pool sizing."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

from laoyao_ops import KVCacheFormat
import torch
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from laoyao_ops.kernels.ref.basic import (
    fused_rmsnorm_gated_ref,
    mla_output_gate_ref,
    rmsnorm_ref,
)
from laoyao_ops.kernels.ref.dsa_indexer import dsa_indexer_mqa_logits_prefill_ref
from laoyao_ops.kernels.ref.dsa_prologue import (
    dsa_indexer_k_gather_ref,
    dsa_indexer_k_quant_insert_ref,
    dsa_indexer_q_quant_fold_ref,
)
from laoyao_ops.kernels.ref.kda import kda_causal_conv1d_prefill_ref, kda_chunk_prefill_ref

from laoyao_infer.attention.kda_attn import KdaAttention
from laoyao_infer.attention.mla_dsa_attn import MlaDsaAttention, MlaDsaBackend
from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CacheGroupKind,
    CacheGroupSpec,
    FullSlotDelta,
    GroupSlotDelta,
    KVInitPlan,
    LinearStateDelta,
    LocalPoolAllocation,
    PoolTier,
)
from laoyao_infer.kv_pool import GroupPoolSpec, KVPoolStore
from laoyao_infer.worker.forward_context import ForwardContext, StepBatch, set_forward_context


def _make_kda_weights(seed: int, hidden: int = 256, num_heads: int = 4, pad_a_log_to: int = 128) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    d_proj = num_heads * 128

    def w(shape: tuple[int, ...], scale: float = 0.08, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype)

    a_log = torch.randn((num_heads,), generator=gen, dtype=torch.float32) * 0.5
    padded = torch.zeros((pad_a_log_to,), dtype=torch.float32)
    padded[:num_heads].copy_(a_log)
    return {
        "q_proj.weight": w((d_proj, hidden)),
        "k_proj.weight": w((d_proj, hidden)),
        "v_proj.weight": w((d_proj, hidden)),
        "g_proj.weight": w((d_proj, hidden)),
        "b_proj.weight": w((num_heads, hidden), 0.15),
        "f_a_proj.weight": w((128, hidden)),
        "f_b_proj.weight": w((d_proj, 128)),
        "o_proj.weight": w((hidden, d_proj)),
        "q_conv1d.weight": w((d_proj, 1, 4), 0.3, torch.float32),
        "k_conv1d.weight": w((d_proj, 1, 4), 0.3, torch.float32),
        "v_conv1d.weight": w((d_proj, 1, 4), 0.3, torch.float32),
        "A_log": padded,
        "A_log_unpadded": a_log,
        "dt_bias": w((d_proj,), 0.2, torch.float32),
        "o_norm.weight": (0.8 + 0.4 * torch.rand((128,), generator=gen, dtype=torch.float32)),
    }


def _load_kda_layer(layer: KdaAttention, w: dict[str, torch.Tensor]) -> None:
    layer.in_proj.load_sub_weight(0, w["q_proj.weight"])
    layer.in_proj.load_sub_weight(1, w["k_proj.weight"])
    layer.in_proj.load_sub_weight(2, w["v_proj.weight"])
    layer.in_proj.load_sub_weight(3, w["g_proj.weight"])
    layer.in_proj.load_sub_weight(4, w["f_a_proj.weight"])
    layer.in_proj.load_sub_weight(5, w["b_proj.weight"])
    layer.f_b_proj.load_weight(w["f_b_proj.weight"])
    layer.o_proj.load_weight(w["o_proj.weight"])
    layer.load_conv_weight("q", w["q_conv1d.weight"])
    layer.load_conv_weight("k", w["k_conv1d.weight"])
    layer.load_conv_weight("v", w["v_conv1d.weight"])
    layer.load_a_log(w["A_log"])
    layer.load_dt_bias(w["dt_bias"])
    layer.o_norm.load_weight(w["o_norm.weight"])


@torch.inference_mode()
def _kda_reference(x: torch.Tensor, w: dict[str, torch.Tensor], num_heads: int) -> torch.Tensor:
    dev = x.device
    t = x.shape[0]
    d_proj = num_heads * 128
    qkv = torch.cat([F.linear(x, w[f"{p}_proj.weight"].to(dev)) for p in ("q", "k", "v")], dim=-1)
    o_gate = F.linear(x, w["g_proj.weight"].to(dev))
    raw_beta = F.linear(x, w["b_proj.weight"].to(dev))
    raw_g = F.linear(F.linear(x, w["f_a_proj.weight"].to(dev)), w["f_b_proj.weight"].to(dev)).view(t, num_heads, 128)
    conv_w = torch.cat([w[f"{p}_conv1d.weight"].squeeze(1) for p in ("q", "k", "v")], dim=0).to(dev)

    conv_state = torch.zeros((2, 3, 3 * d_proj), dtype=torch.bfloat16, device=dev)
    ssm_state = torch.zeros((2, num_heads, 128, 128), dtype=torch.float32, device=dev)
    cu = torch.tensor([0, t], dtype=torch.int32, device=dev)
    slot = torch.tensor([1], dtype=torch.int32, device=dev)
    has_init = torch.tensor([False], dtype=torch.bool, device=dev)

    q, k, v = kda_causal_conv1d_prefill_ref(
        qkv, conv_w, conv_state, cu, slot, has_initial_state=has_init, activation="silu", conv_layout="SD"
    )
    core = kda_chunk_prefill_ref(
        q.view(t, num_heads, 128),
        k.view(t, num_heads, 128),
        v.view(t, num_heads, 128),
        raw_g,
        raw_beta,
        w["A_log_unpadded"].to(dev),
        w["dt_bias"].view(num_heads, 128).to(dev),
        ssm_state,
        cu,
        slot,
        has_initial_state=has_init,
        lower_bound=-5.0,
    )
    gated = fused_rmsnorm_gated_ref(
        core, o_gate.view(t, num_heads, 128), w["o_norm.weight"].to(dev), eps=1e-5, activation="sigmoid"
    )
    return F.linear(gated.reshape(t, d_proj), w["o_proj.weight"].to(dev))


def _make_step_batch(
    positions: list[int], req_slots: list[int], q_lens: list[int], seq_lens: list[int], is_decode: bool, dev: torch.device
) -> StepBatch:
    cu = [0]
    for q in q_lens:
        cu.append(cu[-1] + q)
    return StepBatch(
        input_ids=torch.zeros((len(positions),), dtype=torch.long, device=dev),
        positions=torch.tensor(positions, dtype=torch.int32, device=dev),
        req_slots=torch.tensor(req_slots, dtype=torch.int32, device=dev),
        cu_seqlens_q=torch.tensor(cu, dtype=torch.int32, device=dev),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=dev),
        logits_indices=torch.empty((0,), dtype=torch.long, device=dev),
        q_lens_cpu=q_lens,
        seq_lens_cpu=seq_lens,
        req_slots_cpu=req_slots,
        is_decode=is_decode,
    )


@torch.inference_mode()
def test_kda_prefill_chunked_decode_and_cow() -> None:
    init_parallel_state(rank=0, world_size=1, tp_size=1)
    dev = torch.device("cuda", 0)
    hidden, num_heads = 256, 4
    w0 = _make_kda_weights(seed=401, hidden=hidden, num_heads=num_heads)
    torch.manual_seed(402)
    x_full = torch.randn((15, hidden), dtype=torch.bfloat16, device=dev)
    ref_full = _kda_reference(x_full, w0, num_heads)

    for ssm_dtype in (torch.float32, torch.bfloat16):
        layer = KdaAttention(
            0, hidden, num_heads, 128, torch.bfloat16, dev, checkpoint_interval=16, ssm_dtype=ssm_dtype
        )
        _load_kda_layer(layer, w0)
        layer.local_group_id = 0
        layer.local_layer_idx = 0

        backend = layer.create_backend([layer], torch.bfloat16, dev)
        assert backend._ssm_bytes == num_heads * 128 * 128 * ssm_dtype.itemsize
        g_spec = GroupPoolSpec(backend.cache_group_spec(), backend.num_layers, backend.page_bytes_per_layer(16))
        init_plan = KVInitPlan(
            rank=0,
            cache_namespace="kda_cow",
            page_size=16,
            pools=[LocalPoolAllocation(0, num_blocks=8, tier=PoolTier.DEVICE_HBM, bytes_per_block=g_spec.bytes_per_block)],
        )
        store = KVPoolStore.allocate_for_groups(init_plan, [g_spec], dev)
        backend.init_pool(store.get(0), page_size=16, max_reqs=16, max_model_len=256)

        raw = store.get(0).layer_tensor(0)
        assert backend.ssm_states[0].dtype == ssm_dtype
        assert backend.ssm_states[0].data_ptr() == raw.data_ptr()
        assert backend.conv_states[0].data_ptr() == raw.data_ptr() + backend._ssm_bytes

        def run_step(x: torch.Tensor, batch: StepBatch) -> torch.Tensor:
            meta = backend.prepare_metadata(batch)
            with set_forward_context(ForwardContext([backend], [meta], is_profile=False)):
                return layer(x, batch.positions)

        # 1. Chunked prefill (4+4+4) + 3 decode steps on slot 1.
        backend.apply_deltas([(1, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)))])
        outs = [
            run_step(x_full[s:e], _make_step_batch(list(range(s, e)), [1], [e - s], [e], False, dev))
            for s, e in ((0, 4), (4, 8), (8, 12))
        ]
        outs += [run_step(x_full[p : p + 1], _make_step_batch([p], [1], [1], [p + 1], True, dev)) for p in (12, 13, 14)]
        out_stream = torch.cat(outs, dim=0)
        cos = float(F.cosine_similarity(out_stream.float().reshape(-1), ref_full.float().reshape(-1), dim=0))
        max_diff = float((out_stream.float() - ref_full.float()).abs().max())
        min_cos = 0.9995 if ssm_dtype == torch.float32 else 0.999
        assert cos > min_cos and max_diff < 0.08, f"KDA({ssm_dtype}) mismatch: cos={cos}, max_diff={max_diff}"

        # 2. Dual-slot zero-copy COW: snapshot at pos 8 (phys 2) -> branch child onto phys 3 without mutating phys 2.
        backend.apply_deltas([(2, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=1)))])
        _ = run_step(x_full[:8], _make_step_batch(list(range(8)), [2], [8], [8], False, dev))
        snap_ssm = backend.ssm_states[0][2].clone()
        snap_conv = backend.conv_states[0][2].clone()

        backend.apply_deltas([(3, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=2, restore_from=1)))])
        out_cow_pre = run_step(x_full[8:12], _make_step_batch(list(range(8, 12)), [3], [4], [12], False, dev))
        assert torch.equal(backend.ssm_states[0][2], snap_ssm) and torch.equal(backend.conv_states[0][2], snap_conv)

        backend.apply_deltas([(3, False, GroupSlotDelta(0, 0, LinearStateDelta(clear_restore_from=True)))])
        cow_dec = [run_step(x_full[p : p + 1], _make_step_batch([p], [3], [1], [p + 1], True, dev)) for p in (12, 13, 14)]
        assert torch.allclose(torch.cat([out_cow_pre, *cow_dec], dim=0).float(), out_stream[8:].float(), atol=2e-2, rtol=1e-2)
        assert torch.equal(backend.ssm_states[0][2], snap_ssm)

        # 3. Dummy step on slot 0 leaves slot 0 untouched.
        _ = run_step(x_full[:1], _make_step_batch([0], [0], [1], [1], True, dev))
        assert torch.equal(raw[0], torch.zeros_like(raw[0]))

        backend.release_pool()
        store.close()

        # 4. MTP RecoverSSM verify + partial commit (Q=4, accept 2 -> re-verify) in FP32 and BF16 (tcgen05).
        v_backend = layer.create_backend([layer], torch.bfloat16, dev)
        v_backend.configure_speculative(max_decode_q=4)
        vg_spec = GroupPoolSpec(v_backend.cache_group_spec(), v_backend.num_layers, v_backend.page_bytes_per_layer(16))
        v_plan = KVInitPlan(
            rank=0,
            cache_namespace="kda_verify",
            page_size=16,
            pools=[LocalPoolAllocation(0, num_blocks=4, tier=PoolTier.DEVICE_HBM, bytes_per_block=vg_spec.bytes_per_block)],
        )
        v_store = KVPoolStore.allocate_for_groups(v_plan, [vg_spec], dev)
        v_backend.init_pool(v_store.get(0), page_size=16, max_reqs=8, max_model_len=256)
        v_backend.apply_deltas(
            [(1, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0, checkpoint_slot=1, checkpoint_pos=9)))]
        )

        def run_v(x: torch.Tensor, batch: StepBatch) -> torch.Tensor:
            meta = v_backend.prepare_metadata(batch)
            with set_forward_context(ForwardContext([v_backend], [meta], is_profile=False)):
                return layer(x, batch.positions)

        _ = run_v(x_full[:8], _make_step_batch(list(range(8)), [1], [8], [8], False, dev))
        v_out0 = run_v(x_full[8:12], _make_step_batch([8, 9, 10, 11], [1], [4], [12], True, dev))
        v_backend.commit_verify(
            torch.tensor([1], dtype=torch.int32, device=dev),
            torch.tensor([8], dtype=torch.int32, device=dev),
            torch.tensor([2], dtype=torch.int32, device=dev),
        )
        v_out1 = run_v(x_full[10:14], _make_step_batch([10, 11, 12, 13], [1], [4], [14], True, dev))
        v_cos = float(
            F.cosine_similarity(
                torch.cat([v_out0[:2], v_out1], dim=0).float().reshape(-1),
                ref_full[8:14].float().reshape(-1),
                dim=0,
            )
        )
        assert v_cos > min_cos, f"KDA verify/commit ({ssm_dtype}) mismatch: cos={v_cos}"
        # Verify boundary checkpoint @9 exported inside commit_verify matches direct prefill(0..9).
        v_backend.apply_deltas([(2, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=2)))])
        _ = run_v(x_full[:9], _make_step_batch(list(range(9)), [2], [9], [9], False, dev))
        bnd_cos = float(
            F.cosine_similarity(
                v_backend.ssm_states[0][2].float().reshape(-1),
                v_backend.ssm_states[0][3].float().reshape(-1),
                dim=0,
            )
        )
        assert bnd_cos > 0.9999 and torch.allclose(
            v_backend.conv_states[0][2][:, :3].float(), v_backend.conv_states[0][3][:, :3].float(), atol=1e-2
        ), f"KDA boundary ckpt ({ssm_dtype}) mismatch: ssm_cos={bnd_cos}"
        v_backend.release_pool()
        v_store.close()
        print(
            f"[PASS] test_kda_prefill_chunked_decode_and_cow ({ssm_dtype}): "
            f"cos={cos:.6f}, verify_cos={v_cos:.6f}, bnd_cos={bnd_cos:.6f}, max_diff={max_diff:.5f}"
        )


def _make_mla_dsa_weights(
    seed: int,
    hidden: int = 256,
    num_heads: int = 4,
    q_lora_rank: int = 128,
    index_num_heads: int = 32,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    kvl, qkn, qkr, vd, idim = 512, 128, 64, 128, 128

    def w(shape: tuple[int, ...], scale: float = 0.08) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    def nw(dim: int) -> torch.Tensor:
        return (0.8 + 0.4 * torch.rand((dim,), generator=gen, dtype=torch.float32)).to(torch.bfloat16)

    return {
        "q_a_proj.weight": w((q_lora_rank, hidden)),
        "q_a_layernorm.weight": nw(q_lora_rank),
        "q_b_proj.weight": w((num_heads * (qkn + qkr), q_lora_rank)),
        "kv_a_proj_with_mqa.weight": w((kvl + qkr, hidden)),
        "kv_a_layernorm.weight": nw(kvl),
        "kv_b_proj.weight": w((num_heads * (qkn + vd), kvl)),
        "g_proj.weight": w((num_heads * vd, hidden)),
        "o_proj.weight": w((hidden, num_heads * vd)),
        "indexer.wq_b.weight": w((index_num_heads * idim, q_lora_rank)),
        "indexer.wk.weight": w((idim, hidden)),
        "indexer.weights_proj.weight": w((index_num_heads, hidden)),
        "indexer.k_norm.weight": nw(idim),
        "indexer.k_norm.bias": w((idim,), 0.05),
    }


def _load_mla_dsa_layer(layer: MlaDsaAttention, w: dict[str, torch.Tensor]) -> None:
    layer.in_proj.load_sub_weight(0, w["q_a_proj.weight"])
    layer.q_a_layernorm.load_weight(w["q_a_layernorm.weight"])
    layer.q_proj.load_sub_weight(0, w["q_b_proj.weight"])
    layer.in_proj.load_sub_weight(1, w["kv_a_proj_with_mqa.weight"])
    layer.kv_a_layernorm.load_weight(w["kv_a_layernorm.weight"])
    layer.load_kv_b_weight(w["kv_b_proj.weight"])
    assert layer.g_proj_idx is not None
    layer.in_proj.load_sub_weight(layer.g_proj_idx, w["g_proj.weight"])
    layer.o_proj.load_weight(w["o_proj.weight"])
    assert layer.idx_wk_idx is not None and layer.idx_wp_idx is not None and layer.indexer_k_norm is not None
    layer.q_proj.load_sub_weight(1, w["indexer.wq_b.weight"])
    layer.in_proj.load_sub_weight(layer.idx_wk_idx, w["indexer.wk.weight"])
    layer.in_proj.load_sub_weight(layer.idx_wp_idx, w["indexer.weights_proj.weight"])
    layer.indexer_k_norm.load_weight(w["indexer.k_norm.weight"])
    layer.indexer_k_norm.load_bias(w["indexer.k_norm.bias"])


@torch.inference_mode()
def _mla_dsa_reference(
    x: torch.Tensor,
    w: dict[str, torch.Tensor],
    num_heads: int,
    index_num_heads: int,
    index_topk: int,
    index_kv_format: KVCacheFormat,
) -> torch.Tensor:
    dev = x.device
    t = x.shape[0]
    kvl, qkn, qkr, vd, idim, eps = 512, 128, 64, 128, 128, 1e-5
    wd = {k: v.to(dev) for k, v in w.items()}
    q_lat = rmsnorm_ref(F.linear(x, wd["q_a_proj.weight"]), wd["q_a_layernorm.weight"], eps)
    q = F.linear(q_lat, wd["q_b_proj.weight"]).view(t, num_heads, qkn + qkr)
    c_kv, k_pe = F.linear(x, wd["kv_a_proj_with_mqa.weight"]).split((kvl, qkr), dim=-1)
    c_kv = rmsnorm_ref(c_kv, wd["kv_a_layernorm.weight"], eps)
    k_nope, v = F.linear(c_kv, wd["kv_b_proj.weight"]).view(t, num_heads, qkn + vd).split((qkn, vd), dim=-1)
    k = torch.cat((k_nope, k_pe.unsqueeze(1).expand(t, num_heads, qkr)), dim=-1)
    pos = torch.arange(t, device=dev)
    causal = pos.unsqueeze(0) <= pos.unsqueeze(1)
    if t > index_topk:
        iq_bf16 = F.linear(q_lat, wd["indexer.wq_b.weight"]).view(t, index_num_heads, idim)
        iw_bf16 = F.linear(x, wd["indexer.weights_proj.weight"])
        w_scale = (idim**-0.5) * (index_num_heads**-0.5)
        q_res = dsa_indexer_q_quant_fold_ref(iq_bf16, iw_bf16, w_scale, quant_format=index_kv_format)
        if index_kv_format == KVCacheFormat.MXFP4:
            q_idx, q_sc, w_fold = q_res  # type: ignore[misc]
            entry_bytes = idim // 2 + idim // 32
        else:
            q_idx, w_fold = q_res  # type: ignore[misc]
            q_sc = None
            entry_bytes = idim + 4
        idx_cache = torch.zeros((1, t, entry_bytes), dtype=torch.uint8, device=dev)
        slots = torch.arange(t, dtype=torch.int32, device=dev)
        dsa_indexer_k_quant_insert_ref(
            F.linear(x, wd["indexer.wk.weight"]),
            wd["indexer.k_norm.weight"],
            wd["indexer.k_norm.bias"],
            eps,
            idx_cache,
            slots,
            kv_format=index_kv_format,
        )
        k_gath, k_sc = dsa_indexer_k_gather_ref(
            idx_cache,
            torch.zeros((1, 1), dtype=torch.int32, device=dev),
            torch.tensor([0, t], dtype=torch.int32, device=dev),
            torch.zeros((t,), dtype=torch.int32, device=dev),
            kv_format=index_kv_format,
        )
        ks = torch.zeros((t,), dtype=torch.int32, device=dev)
        ke = torch.arange(1, t + 1, dtype=torch.int32, device=dev)
        sc = dsa_indexer_mqa_logits_prefill_ref(
            q_idx, k_gath, k_sc, w_fold, ks, ke, q_scales=q_sc, kv_format=index_kv_format, max_seqlen_k=t
        )
        tidx = sc.topk(index_topk, dim=-1, sorted=False).indices
        sp = torch.zeros_like(causal)
        sp.scatter_(1, tidx, True)
        mask = torch.where((pos + 1).unsqueeze(1) <= index_topk, causal, sp & causal)
    else:
        mask = causal
    ao = (
        F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=mask.unsqueeze(0).unsqueeze(0),
            scale=(qkn + qkr) ** -0.5,
            is_causal=False,
        )
        .squeeze(0)
        .transpose(0, 1)
        .reshape(t, num_heads * vd)
    )
    return F.linear(mla_output_gate_ref(ao, F.linear(x, wd["g_proj.weight"])), wd["o_proj.weight"])


@torch.inference_mode()
def test_mla_dsa_aot_formats_and_paths() -> None:
    """Verify weight-absorbed SM103 AOT MLA+DSA across all 4 dispatch paths and KV formats."""
    init_parallel_state(rank=0, world_size=1, tp_size=1)
    dev = torch.device("cuda", 0)
    hidden, num_heads, q_lora_rank, index_topk, page_size = 256, 4, 128, 8, 4

    cases = [
        (KVCacheFormat.BF16, KVCacheFormat.FP8_E4M3, 32, 0.999),
        (KVCacheFormat.FP8_E4M3, KVCacheFormat.MXFP4, 32, 0.998),
        (KVCacheFormat.FP8_E4M3, KVCacheFormat.MXFP4, 16, 0.998),  # exercises unfused prefill MQA + topk
        (KVCacheFormat.FP8_DS_MLA, KVCacheFormat.FP8_E4M3, 32, 0.999),  # exercises DS_MLA short/long sparse
        (KVCacheFormat.FP8_DS_MLA, KVCacheFormat.MXFP4, 32, 0.998),
    ]

    for case_idx, (mla_fmt, idx_fmt, idx_heads, min_cos) in enumerate(cases):
        w = _make_mla_dsa_weights(seed=600 + case_idx, hidden=hidden, num_heads=num_heads, q_lora_rank=q_lora_rank, index_num_heads=idx_heads)
        layer = MlaDsaAttention(
            layer_id=0,
            hidden_size=hidden,
            num_heads=num_heads,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            dtype=torch.bfloat16,
            device=dev,
            dsa_config={
                "index_num_heads": idx_heads,
                "index_head_dim": 128,
                "index_topk": index_topk,
                "index_rope_dim": 0,
                "index_k_norm_type": "layernorm",
            },
            mla_kv_format=mla_fmt,
            index_kv_format=idx_fmt,
        )
        _load_mla_dsa_layer(layer, w)
        layer.local_group_id = 0
        layer.local_layer_idx = 0

        backend = layer.create_backend([layer], torch.bfloat16, dev)
        g_specs = backend.group_pool_specs(page_size)
        assert len(g_specs) == 2
        init_plan = KVInitPlan(
            rank=0,
            cache_namespace=f"mla_dsa_{case_idx}",
            page_size=page_size,
            pools=[
                LocalPoolAllocation(0, num_blocks=16, tier=PoolTier.DEVICE_HBM, bytes_per_block=g_specs[0].bytes_per_block),
                LocalPoolAllocation(1, num_blocks=16, tier=PoolTier.DEVICE_HBM, bytes_per_block=g_specs[1].bytes_per_block),
            ],
        )
        store = KVPoolStore.allocate_for_groups(init_plan, g_specs, dev)
        backend.init_pools([store.get(0), store.get(1)], page_size=page_size, max_reqs=8, max_model_len=64)

        # Verify independent MLA_KV and INDEXER_K pools are zero-copy bound and 16-byte aligned.
        assert backend.mla_caches[0].data_ptr() == store.get(0).layer_tensor(0).data_ptr()
        assert backend.idx_caches[0].data_ptr() == store.get(1).layer_tensor(0).data_ptr()
        assert (backend.mla_caches[0].data_ptr() & 15) == 0 and (backend.idx_caches[0].data_ptr() & 15) == 0

        torch.manual_seed(700 + case_idx)
        x_a = torch.randn((14, hidden), dtype=torch.bfloat16, device=dev)
        x_b = torch.randn((7, hidden), dtype=torch.bfloat16, device=dev)
        ref_a = _mla_dsa_reference(x_a, w, num_heads, idx_heads, index_topk, idx_fmt)
        ref_b = _mla_dsa_reference(x_b, w, num_heads, idx_heads, index_topk, idx_fmt)

        def run_step(x: torch.Tensor, batch: StepBatch) -> torch.Tensor:
            meta = backend.prepare_metadata(batch)
            with set_forward_context(ForwardContext([backend], [meta], is_profile=False)):
                return layer(x, batch.positions)

        def apply_dual(items: list[tuple[int, bool, list[int]]]) -> None:
            # Deliberately assign disjoint page IDs (p vs p + 6) to MLA_KV and INDEXER_K to verify independent tables!
            backend.apply_deltas_for_sub_group(
                0, [(s, is_new, GroupSlotDelta(0, 0, FullSlotDelta(pages))) for s, is_new, pages in items]
            )
            backend.apply_deltas_for_sub_group(
                1,
                [(s, is_new, GroupSlotDelta(1, 1, FullSlotDelta([p + 6 for p in pages]))) for s, is_new, pages in items],
            )

        # 1. Uniform short prefill A [0..4) (Case 1 dense_mla_fwd, or Case 3 for FP8_DS_MLA).
        apply_dual([(1, True, [0])])
        o_a0 = run_step(x_a[:4], _make_step_batch([0, 1, 2, 3], [1], [4], [4], False, dev))

        # 2. Ragged short mixed batch: A [4..6) (q=2, s=6) + B [0..5) (q=5, s=5) -> Case 3 vectorized causal sparse_mla_fwd!
        apply_dual([(1, False, [1]), (2, True, [2, 3])])
        o_mix_short = run_step(
            torch.cat([x_a[4:6], x_b[:5]], dim=0),
            _make_step_batch([4, 5, 0, 1, 2, 3, 4], [1, 2], [2, 5], [6, 5], False, dev),
        )
        o_a1, o_b0 = o_mix_short[:2], o_mix_short[2:]

        # 3. Long chunked prefill A [6..12) (s=12 > topk=8) -> Case 4 (fused H=32 or unfused H=16 DSA prefill).
        apply_dual([(1, False, [4])])
        o_a2 = run_step(x_a[6:12], _make_step_batch([6, 7, 8, 9, 10, 11], [1], [6], [12], False, dev))

        # 4. Pure decode mixing long A (s=13,14 > 8) & short B (s=6,7 <= 8) -> Case 2 paged DSA w/ skip_short_threshold!
        apply_dual([(1, False, [5])])
        o_dec0 = run_step(
            torch.cat([x_a[12:13], x_b[5:6]], dim=0),
            _make_step_batch([12, 5], [1, 2], [1, 1], [13, 6], True, dev),
        )
        o_dec1 = run_step(
            torch.cat([x_a[13:14], x_b[6:7]], dim=0),
            _make_step_batch([13, 6], [1, 2], [1, 1], [14, 7], True, dev),
        )

        # 5. Dummy step on slot 0.
        _ = run_step(x_a[:1], _make_step_batch([0], [0], [1], [1], True, dev))

        out_a = torch.cat([o_a0, o_a1, o_a2, o_dec0[:1], o_dec1[:1]], dim=0)
        out_b = torch.cat([o_b0, o_dec0[1:], o_dec1[1:]], dim=0)
        cos_a = float(F.cosine_similarity(out_a.float().reshape(-1), ref_a.float().reshape(-1), dim=0))
        cos_b = float(F.cosine_similarity(out_b.float().reshape(-1), ref_b.float().reshape(-1), dim=0))
        assert cos_a > min_cos and cos_b > min_cos, (
            f"MLA+DSA ({mla_fmt.value}/{idx_fmt.value}, H={idx_heads}) mismatch: cos_a={cos_a:.5f}, cos_b={cos_b:.5f}"
        )

        backend.release_pool()
        store.close()
        print(
            f"[PASS] test_mla_dsa_aot ({mla_fmt.value}/{idx_fmt.value}, H={idx_heads}): "
            f"cos_a={cos_a:.6f}, cos_b={cos_b:.6f}"
        )


@torch.inference_mode()
def test_hybrid_pool_sizing_kda_plus_mla() -> None:
    dev = torch.device("cuda", 0)
    kda_spec = GroupPoolSpec(CacheGroupSpec(CacheGroupKind.LINEAR_STATE, 0, 16), 69, 12 * 67840, tp_shared_dram=False)
    mla_backend = MlaDsaBackend(24, KVCacheFormat.BF16, KVCacheFormat.FP8_E4M3, dev)
    mla_spec = GroupPoolSpec(
        CacheGroupSpec(CacheGroupKind.FULL), 24, mla_backend.page_bytes_per_layer(16), tp_shared_dram=True
    )
    build = lambda **kw: KVPoolStore.build_worker_spec(
        rank=0, page_size=16, group_specs=[kda_spec, mla_spec], device=dev,
        gpu_memory_utilization=0.95, activation_peak_bytes=2 * 1024**3, max_reqs=256, max_model_len=131072,
        tp_size=8, **kw,
    )
    with patch.object(torch.cuda, "mem_get_info", return_value=(84 * 1024**3, 274 * 1024**3)):
        ws, ws_exp, ws_off = build(), build(linear_state_slots=257), build(linear_state_memory_fraction=0.0)
        assert build(linear_state_memory_fraction=0.05).pools[0].available_blocks == 257
    kda_blocks, mla_blocks = ws.pools[0].available_blocks, ws.pools[1].available_blocks
    assert kda_blocks > 257 and mla_blocks > 70_000
    assert ws_exp.pools[0].available_blocks == 257 and ws_off.pools[0].available_blocks == 256
    print(f"[PASS] test_hybrid_pool_sizing_kda_plus_mla: auto KDA={kda_blocks}, explicit=257, off=256, MLA={mla_blocks}")


def main() -> None:
    test_kda_prefill_chunked_decode_and_cow()
    test_mla_dsa_aot_formats_and_paths()
    test_hybrid_pool_sizing_kda_plus_mla()
    print("ALL KDA + MLA/DSA AOT & HYBRID SIZING TESTS PASSED")


if __name__ == "__main__":
    main()
