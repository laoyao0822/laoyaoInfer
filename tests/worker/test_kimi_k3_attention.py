"""Targeted GPU verification for KDA zero-copy dual-slot COW and hybrid KDA+MLA pool sizing."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from laoyao_ops.kernels.ref.basic import fused_rmsnorm_gated_ref
from laoyao_ops.kernels.ref.kda import kda_causal_conv1d_prefill_ref, kda_chunk_prefill_ref

from laoyao_infer.attention.kda_attn import KdaAttention
from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CacheGroupKind,
    CacheGroupSpec,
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
    layer.qkv_proj.load_sub_weight(0, w["q_proj.weight"])
    layer.qkv_proj.load_sub_weight(1, w["k_proj.weight"])
    layer.qkv_proj.load_sub_weight(2, w["v_proj.weight"])
    layer.g_proj.load_weight(w["g_proj.weight"])
    layer.b_proj.load_weight(w["b_proj.weight"])
    layer.f_a_proj.load_weight(w["f_a_proj.weight"])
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
    layer = KdaAttention(0, hidden, num_heads, 128, torch.bfloat16, dev, checkpoint_interval=16)
    _load_kda_layer(layer, w0)
    layer.local_group_id = 0
    layer.local_layer_idx = 0

    backend = layer.create_backend([layer], torch.bfloat16, dev)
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
    assert backend.ssm_states[0].data_ptr() == raw.data_ptr()
    assert backend.conv_states[0].data_ptr() == raw.data_ptr() + backend._ssm_bytes

    torch.manual_seed(402)
    x_full = torch.randn((15, hidden), dtype=torch.bfloat16, device=dev)
    ref_full = _kda_reference(x_full, w0, num_heads)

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
    assert cos > 0.9995 and max_diff < 0.05, f"KDA mismatch: cos={cos}, max_diff={max_diff}"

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
    print(f"[PASS] test_kda_prefill_chunked_decode_and_cow: cos={cos:.6f}, max_diff={max_diff:.5f}")


@torch.inference_mode()
def test_hybrid_pool_sizing_kda_plus_mla() -> None:
    dev = torch.device("cuda", 0)
    kda_spec = GroupPoolSpec(CacheGroupSpec(CacheGroupKind.LINEAR_STATE, 0, 16), 69, 12 * 67840, tp_shared_dram=False)
    mla_spec = GroupPoolSpec(CacheGroupSpec(CacheGroupKind.FULL), 24, 16 * (576 + 128) * 2, tp_shared_dram=True)
    with patch.object(torch.cuda, "mem_get_info", return_value=(84 * 1024**3, 274 * 1024**3)):
        ws = KVPoolStore.build_worker_spec(
            rank=0,
            page_size=16,
            group_specs=[kda_spec, mla_spec],
            device=dev,
            gpu_memory_utilization=0.95,
            activation_peak_bytes=2 * 1024**3,
            max_reqs=256,
            max_model_len=131072,
            tp_size=8,
        )
    kda_blocks, mla_blocks = ws.pools[0].available_blocks, ws.pools[1].available_blocks
    assert kda_blocks == 512 and mla_blocks > 70_000, f"unexpected sizing: KDA={kda_blocks}, MLA={mla_blocks}"
    print(f"[PASS] test_hybrid_pool_sizing_kda_plus_mla: KDA={kda_blocks} slots, MLA={mla_blocks} pages")


def main() -> None:
    test_kda_prefill_chunked_decode_and_cow()
    test_hybrid_pool_sizing_kda_plus_mla()
    print("ALL KDA COW & HYBRID SIZING TESTS PASSED")


if __name__ == "__main__":
    main()
