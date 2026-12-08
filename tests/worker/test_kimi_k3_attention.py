"""Real SM103 GPU verification for Phase K2 KDA & MLA+DSA backends and hybrid KV pool sizing."""

from __future__ import annotations

import os
from pathlib import Path
import socket
import sys
import tempfile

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
)
from laoyao_ops.kernels.ref.kda import kda_causal_conv1d_prefill_ref, kda_chunk_prefill_ref

from laoyao_infer.attention.kda_attn import KdaAttention
from laoyao_infer.attention.mla_dsa_attn import MlaDsaAttention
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


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_kda_weights(seed: int, hidden: int = 256, num_heads: int = 4, pad_a_log_to: int | None = None) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    d_proj = num_heads * 128

    def w(shape: tuple[int, ...], scale: float = 0.08, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype)

    a_log = torch.randn((num_heads,), generator=gen, dtype=torch.float32) * 0.5
    if pad_a_log_to is not None:
        padded = torch.zeros((pad_a_log_to,), dtype=torch.float32)
        padded[:num_heads].copy_(a_log)
        a_log_ckpt = padded
    else:
        a_log_ckpt = a_log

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
        "A_log": a_log_ckpt,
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
    qkv = torch.cat(
        [
            F.linear(x, w["q_proj.weight"].to(dev)),
            F.linear(x, w["k_proj.weight"].to(dev)),
            F.linear(x, w["v_proj.weight"].to(dev)),
        ],
        dim=-1,
    )
    o_gate = F.linear(x, w["g_proj.weight"].to(dev))
    raw_beta = F.linear(x, w["b_proj.weight"].to(dev))
    f_a = F.linear(x, w["f_a_proj.weight"].to(dev))
    raw_g = F.linear(f_a, w["f_b_proj.weight"].to(dev)).view(t, num_heads, 128)

    conv_w = torch.cat(
        [w["q_conv1d.weight"].squeeze(1), w["k_conv1d.weight"].squeeze(1), w["v_conv1d.weight"].squeeze(1)],
        dim=0,
    ).to(dev)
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
    positions: list[int],
    req_slots: list[int],
    q_lens: list[int],
    seq_lens: list[int],
    is_decode: bool,
    device: torch.device,
) -> StepBatch:
    cu = [0]
    for q in q_lens:
        cu.append(cu[-1] + q)
    return StepBatch(
        input_ids=torch.zeros((len(positions),), dtype=torch.long, device=device),
        positions=torch.tensor(positions, dtype=torch.int32, device=device),
        req_slots=torch.tensor(req_slots, dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor(cu, dtype=torch.int32, device=device),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        logits_indices=torch.empty((0,), dtype=torch.long, device=device),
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
    w0 = _make_kda_weights(seed=401, hidden=hidden, num_heads=num_heads, pad_a_log_to=128)
    layer = KdaAttention(0, hidden, num_heads, 128, torch.bfloat16, dev, checkpoint_interval=16)
    _load_kda_layer(layer, w0)
    layer.local_group_id = 0
    layer.local_layer_idx = 0

    backend = layer.create_backend([layer], torch.bfloat16, dev)
    g_spec = GroupPoolSpec(backend.cache_group_spec(), backend.num_layers, backend.page_bytes_per_layer(16))
    init_plan = KVInitPlan(
        rank=0,
        cache_namespace="kda_test",
        page_size=16,
        pools=[LocalPoolAllocation(0, num_blocks=8, tier=PoolTier.DEVICE_HBM, bytes_per_block=g_spec.bytes_per_block)],
    )
    store = KVPoolStore.allocate_for_groups(init_plan, [g_spec], dev)
    backend.init_pool(store.get(0), page_size=16, max_reqs=16, max_model_len=256)

    # Verify strict zero-copy views inside the unified Layer-First PhysicalKVPool.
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

    # 1. Chunked prefill (4 + 4 + 4) + 3 decode steps on req_slot=1 (page_id=0 -> phys slot 1).
    backend.apply_deltas([(1, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)))])
    outs: list[torch.Tensor] = []
    for start, end in ((0, 4), (4, 8), (8, 12)):
        b = _make_step_batch(list(range(start, end)), [1], [end - start], [end], False, dev)
        outs.append(run_step(x_full[start:end], b))
    for pos in (12, 13, 14):
        b = _make_step_batch([pos], [1], [1], [pos + 1], True, dev)
        outs.append(run_step(x_full[pos : pos + 1], b))
    out_stream = torch.cat(outs, dim=0)
    cos_stream = float(F.cosine_similarity(out_stream.float().reshape(-1), ref_full.float().reshape(-1), dim=0))
    max_diff_stream = float((out_stream.float() - ref_full.float()).abs().max())
    assert cos_stream > 0.9995 and max_diff_stream < 0.05, f"KDA stream mismatch: cos={cos_stream}, max_diff={max_diff_stream}"

    # 2. Dual-slot zero-copy COW: snapshot at token 8 (page_id=1 -> phys slot 2), branch child on page_id=2 (-> phys slot 3).
    backend.apply_deltas([(2, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=1)))])
    b_snap = _make_step_batch(list(range(0, 8)), [2], [8], [8], False, dev)
    _ = run_step(x_full[:8], b_snap)
    snap_ssm_before = backend.ssm_states[0][2].clone()
    snap_conv_before = backend.conv_states[0][2].clone()

    # Child starts at pos=8 with restore_from=1 (phys 2) -> writes working_slot=2 (phys 3).
    backend.apply_deltas([(3, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=2, restore_from=1)))])
    b_cow = _make_step_batch(list(range(8, 12)), [3], [4], [12], False, dev)
    out_cow_pre = run_step(x_full[8:12], b_cow)

    # Read-only snapshot slot must remain bit-identical!
    assert torch.equal(backend.ssm_states[0][2], snap_ssm_before)
    assert torch.equal(backend.conv_states[0][2], snap_conv_before)

    # Next step clears restore_from and decodes tokens 12..14 in-place on slot 3.
    backend.apply_deltas([(3, False, GroupSlotDelta(0, 0, LinearStateDelta(clear_restore_from=True)))])
    cow_dec = []
    for pos in (12, 13, 14):
        b = _make_step_batch([pos], [3], [1], [pos + 1], True, dev)
        cow_dec.append(run_step(x_full[pos : pos + 1], b))
    out_cow_tail = torch.cat([out_cow_pre, *cow_dec], dim=0)
    assert torch.allclose(out_cow_tail.float(), out_stream[8:].float(), atol=2e-2, rtol=1e-2)
    assert torch.equal(backend.ssm_states[0][2], snap_ssm_before)

    # 3. Dummy step on slot 0 leaves slot 0 zeroed.
    b_dummy = _make_step_batch([0], [0], [1], [1], True, dev)
    _ = run_step(x_full[:1], b_dummy)
    assert torch.equal(raw[0], torch.zeros_like(raw[0]))

    backend.release_pool()
    store.close()
    print(f"[PASS] test_kda_prefill_chunked_decode_and_cow: cos={cos_stream:.6f}, max_diff={max_diff_stream:.5f}")


def _tp2_kda_worker(rank: int, port: int, seed: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    ps = init_parallel_state(rank=rank, world_size=2, tp_size=2)
    try:
        dev = torch.device("cuda", rank)
        hidden, num_heads = 256, 4
        w0 = _make_kda_weights(seed=seed, hidden=hidden, num_heads=num_heads, pad_a_log_to=128)
        layer = KdaAttention(0, hidden, num_heads, 128, torch.bfloat16, dev)
        _load_kda_layer(layer, w0)
        layer.local_group_id = 0
        layer.local_layer_idx = 0
        backend = layer.create_backend([layer], torch.bfloat16, dev)
        g_spec = GroupPoolSpec(backend.cache_group_spec(), backend.num_layers, backend.page_bytes_per_layer(16))
        init_plan = KVInitPlan(
            rank=rank,
            cache_namespace="kda_tp2",
            page_size=16,
            pools=[LocalPoolAllocation(0, num_blocks=4, tier=PoolTier.DEVICE_HBM, bytes_per_block=g_spec.bytes_per_block)],
        )
        store = KVPoolStore.allocate_for_groups(init_plan, [g_spec], dev)
        backend.init_pool(store.get(0), page_size=16, max_reqs=8, max_model_len=64)
        backend.apply_deltas([(1, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)))])

        gen = torch.Generator(device="cpu").manual_seed(seed + 11)
        x = torch.randn((10, hidden), generator=gen, dtype=torch.bfloat16).to(dev)
        with torch.inference_mode():
            b_pre = _make_step_batch(list(range(8)), [1], [8], [8], False, dev)
            m_pre = backend.prepare_metadata(b_pre)
            with set_forward_context(ForwardContext([backend], [m_pre])):
                y_pre = layer(x[:8], b_pre.positions)
            b_dec = _make_step_batch([8], [1], [1], [9], True, dev)
            m_dec = backend.prepare_metadata(b_dec)
            with set_forward_context(ForwardContext([backend], [m_dec])):
                y_dec = layer(x[8:9], b_dec.positions)
            y = torch.cat([y_pre, y_dec], dim=0)
        if rank == 0:
            torch.save({"x": x[:9].cpu(), "y": y.cpu()}, f"{out_dir}/kda_tp2.pt")
        backend.release_pool()
        store.close()
    finally:
        ps.destroy()


@torch.inference_mode()
def test_kda_tp2_nccl() -> None:
    assert torch.cuda.device_count() >= 2
    seed = 410
    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        mp.spawn(_tp2_kda_worker, args=(port, seed, tmpdir), nprocs=2, join=True)
        res = torch.load(f"{tmpdir}/kda_tp2.pt", weights_only=True)

    init_parallel_state(rank=0, world_size=1, tp_size=1)
    dev = torch.device("cuda", 0)
    w0 = _make_kda_weights(seed=seed, hidden=256, num_heads=4, pad_a_log_to=128)
    ref = _kda_reference(res["x"].to(dev), w0, num_heads=4)
    y = res["y"].to(dev)
    cos = float(F.cosine_similarity(y.float().reshape(-1), ref.float().reshape(-1), dim=0))
    max_diff = float((y.float() - ref.float()).abs().max())
    assert cos > 0.9995 and max_diff < 0.05, f"KDA TP=2 mismatch: cos={cos}, max_diff={max_diff}"
    print(f"[PASS] test_kda_tp2_nccl: cos={cos:.6f}, max_diff={max_diff:.5f}")


def _make_mla_dsa_weights(
    seed: int,
    hidden: int = 128,
    num_heads: int = 4,
    q_lora: int = 64,
    kv_lora: int = 64,
    qk_nope: int = 32,
    qk_rope: int = 16,
    v_dim: int = 32,
    idx_heads: int = 4,
    idx_dim: int = 32,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def w(shape: tuple[int, ...], scale: float = 0.12) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    return {
        "q_a_proj.weight": w((q_lora, hidden)),
        "q_a_layernorm.weight": (0.8 + 0.4 * torch.rand((q_lora,), generator=gen)).to(torch.bfloat16),
        "q_b_proj.weight": w((num_heads * (qk_nope + qk_rope), q_lora)),
        "kv_a_proj_with_mqa.weight": w((kv_lora + qk_rope, hidden)),
        "kv_a_layernorm.weight": (0.8 + 0.4 * torch.rand((kv_lora,), generator=gen)).to(torch.bfloat16),
        "kv_b_proj.weight": w((num_heads * (qk_nope + v_dim), kv_lora)),
        "g_proj.weight": w((num_heads * v_dim, hidden)),
        "o_proj.weight": w((hidden, num_heads * v_dim)),
        "indexer.wq_b.weight": w((idx_heads * idx_dim, q_lora)),
        "indexer.wk.weight": w((idx_dim, hidden)),
        "indexer.weights_proj.weight": w((idx_heads, hidden)),
        "indexer.k_norm.weight": (0.8 + 0.4 * torch.rand((idx_dim,), generator=gen)).to(torch.bfloat16),
        "indexer.k_norm.bias": w((idx_dim,), 0.05),
    }


def _load_mla_dsa_layer(layer: MlaDsaAttention, w: dict[str, torch.Tensor]) -> None:
    layer.q_a_proj.load_weight(w["q_a_proj.weight"])
    layer.q_a_layernorm.load_weight(w["q_a_layernorm.weight"])
    layer.q_b_proj.load_weight(w["q_b_proj.weight"])
    layer.kv_a_proj_with_mqa.load_weight(w["kv_a_proj_with_mqa.weight"])
    layer.kv_a_layernorm.load_weight(w["kv_a_layernorm.weight"])
    layer.kv_b_proj.load_weight(w["kv_b_proj.weight"])
    assert layer.g_proj is not None
    layer.g_proj.load_weight(w["g_proj.weight"])
    layer.o_proj.load_weight(w["o_proj.weight"])
    assert layer.indexer_wq_b is not None
    assert layer.indexer_wk is not None
    assert layer.indexer_weights_proj is not None
    assert layer.indexer_k_norm is not None
    layer.indexer_wq_b.load_weight(w["indexer.wq_b.weight"])
    layer.indexer_wk.load_weight(w["indexer.wk.weight"])
    layer.indexer_weights_proj.load_weight(w["indexer.weights_proj.weight"])
    layer.indexer_k_norm.load_weight(w["indexer.k_norm.weight"])
    layer.indexer_k_norm.load_bias(w["indexer.k_norm.bias"])


@torch.inference_mode()
def _mla_dsa_reference(
    x: torch.Tensor,
    w: dict[str, torch.Tensor],
    *,
    num_heads: int = 4,
    kv_lora: int = 64,
    qk_nope: int = 32,
    qk_rope: int = 16,
    v_dim: int = 32,
    idx_heads: int = 4,
    idx_dim: int = 32,
    index_topk: int = 6,
) -> torch.Tensor:
    dev = x.device
    t = x.shape[0]
    q_lat = rmsnorm_ref(F.linear(x, w["q_a_proj.weight"].to(dev)), w["q_a_layernorm.weight"].to(dev), 1e-5)
    q = F.linear(q_lat, w["q_b_proj.weight"].to(dev)).view(t, num_heads, qk_nope + qk_rope)

    kv_a = F.linear(x, w["kv_a_proj_with_mqa.weight"].to(dev))
    c_kv, k_pe = kv_a.split((kv_lora, qk_rope), dim=-1)
    c_kv = rmsnorm_ref(c_kv, w["kv_a_layernorm.weight"].to(dev), 1e-5)
    kv_b = F.linear(c_kv, w["kv_b_proj.weight"].to(dev)).view(t, num_heads, qk_nope + v_dim)
    k_nope, v = kv_b.split((qk_nope, v_dim), dim=-1)
    k = torch.cat((k_nope, k_pe.unsqueeze(1).expand(t, num_heads, qk_rope)), dim=-1)

    idx_q = F.linear(q_lat, w["indexer.wq_b.weight"].to(dev)).view(t, idx_heads, idx_dim).float()
    idx_k = layernorm_fp32_ref(
        F.linear(x, w["indexer.wk.weight"].to(dev)),
        w["indexer.k_norm.weight"].float().to(dev),
        w["indexer.k_norm.bias"].float().to(dev),
        1e-5,
    ).float()
    idx_w = F.linear(x, w["indexer.weights_proj.weight"].to(dev)).float() * ((idx_dim ** -0.5) * (idx_heads ** -0.5))
    pos = torch.arange(t, device=dev)
    causal = pos.unsqueeze(0) <= pos.unsqueeze(1)

    if t > index_topk:
        scores = (F.relu(torch.einsum("qhd,kd->qhk", idx_q, idx_k)) * idx_w.unsqueeze(-1)).sum(dim=1)
        scores = scores.masked_fill(~causal, float("-inf"))
        topk_idx = scores.topk(index_topk, dim=-1, sorted=False).indices
        sparse = torch.zeros_like(causal)
        sparse.scatter_(1, topk_idx, True)
        mask = torch.where((pos + 1).unsqueeze(1) <= index_topk, causal, sparse & causal)
    else:
        mask = causal

    attn_out = F.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        attn_mask=mask.unsqueeze(0).unsqueeze(0),
        scale=(qk_nope + qk_rope) ** -0.5,
        is_causal=False,
    ).squeeze(0).transpose(0, 1).reshape(t, num_heads * v_dim)
    gate = F.linear(x, w["g_proj.weight"].to(dev))
    return F.linear(mla_output_gate_ref(attn_out, gate), w["o_proj.weight"].to(dev))


@torch.inference_mode()
def test_mla_dsa_prefill_decode_shared_prefix_and_topk() -> None:
    init_parallel_state(rank=0, world_size=1, tp_size=1)
    dev = torch.device("cuda", 0)
    dsa_cfg = {
        "index_num_heads": 4,
        "index_head_dim": 32,
        "index_topk": 6,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
    }
    w0 = _make_mla_dsa_weights(seed=501)
    layer = MlaDsaAttention(0, 128, 4, 64, 64, 32, 16, 32, torch.bfloat16, dev, dsa_config=dsa_cfg)
    _load_mla_dsa_layer(layer, w0)
    layer.local_group_id = 0
    layer.local_layer_idx = 0

    backend = layer.create_backend([layer], torch.bfloat16, dev)
    assert backend.tp_shared_kv() is True
    g_spec = GroupPoolSpec(backend.cache_group_spec(), backend.num_layers, backend.page_bytes_per_layer(4), tp_shared_dram=True)
    init_plan = KVInitPlan(
        rank=0,
        cache_namespace="mla_dsa_test",
        page_size=4,
        pools=[LocalPoolAllocation(0, num_blocks=16, tier=PoolTier.DEVICE_HBM, bytes_per_block=g_spec.bytes_per_block)],
    )
    store = KVPoolStore.allocate_for_groups(init_plan, [g_spec], dev)
    backend.init_pool(store.get(0), page_size=4, max_reqs=8, max_model_len=64)

    torch.manual_seed(502)
    x_a = torch.randn((12, 128), dtype=torch.bfloat16, device=dev)
    x_b = torch.cat([x_a[:4], torch.randn((6, 128), dtype=torch.bfloat16, device=dev)], dim=0)  # shares page 0!
    ref_a = _mla_dsa_reference(x_a, w0, index_topk=6)
    ref_b = _mla_dsa_reference(x_b, w0, index_topk=6)

    def run_step(x: torch.Tensor, batch: StepBatch) -> torch.Tensor:
        meta = backend.prepare_metadata(batch)
        with set_forward_context(ForwardContext([backend], [meta])):
            return layer(x, batch.positions)

    # Req A: chunked prefill 4 + 4 + 2 (pages 0, 1, 2) + 2 decode tokens (pos 10, 11 -> crosses index_topk=6!).
    backend.apply_deltas([(1, True, GroupSlotDelta(0, 0, FullSlotDelta([0, 1, 2])))])
    outs_a = []
    for s, e, is_dec in ((0, 4, False), (4, 8, False), (8, 10, False), (10, 11, True), (11, 12, True)):
        b = _make_step_batch(list(range(s, e)), [1], [e - s], [e], is_dec, dev)
        outs_a.append(run_step(x_a[s:e], b))
    out_a = torch.cat(outs_a, dim=0)
    assert float((out_a.float() - ref_a.float()).abs().max()) < 2e-2

    # Req B: shares page 0 from Req A, appends pages 3, 4 and runs tokens 4..10 (sparse Top-K active!).
    backend.apply_deltas([(2, True, GroupSlotDelta(0, 0, FullSlotDelta([0, 3, 4])))])
    b_b = _make_step_batch(list(range(4, 10)), [2], [6], [10], False, dev)
    out_b_tail = run_step(x_b[4:10], b_b)
    assert float((out_b_tail.float() - ref_b[4:10].float()).abs().max()) < 2e-2

    backend.release_pool()
    store.close()
    print("[PASS] test_mla_dsa_prefill_decode_shared_prefix_and_topk")


@torch.inference_mode()
def test_hybrid_pool_sizing_kda_plus_mla() -> None:
    from unittest.mock import patch

    dev = torch.device("cuda", 0)
    # Simulate a 274 GiB L20D with 190 GiB Kimi K3.1 Pro weights loaded (84 GiB free).
    sim_total = 274 * 1024**3
    sim_free = 84 * 1024**3
    # Realistic Kimi K3.1 Pro TP=8 group specs: 69 KDA layers (~53.6 MiB/slot) + 24 MLA+DSA layers (~0.52 MiB/page).
    kda_spec = GroupPoolSpec(CacheGroupSpec(CacheGroupKind.LINEAR_STATE, 0, 16), 69, 12 * 67840, tp_shared_dram=False)
    mla_spec = GroupPoolSpec(CacheGroupSpec(CacheGroupKind.FULL), 24, 16 * (576 + 128) * 2, tp_shared_dram=True)
    with patch.object(torch.cuda, "mem_get_info", return_value=(sim_free, sim_total)):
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
    kda_blocks = ws.pools[0].available_blocks
    mla_blocks = ws.pools[1].available_blocks
    assert kda_blocks == 512, f"expected 512 KDA slots (2*max_reqs), got {kda_blocks}"
    assert mla_blocks > 70_000, (
        f"expected >70k MLA pages instead of equal-block starvation: KDA={kda_blocks}, MLA={mla_blocks}"
    )
    print(f"[PASS] test_hybrid_pool_sizing_kda_plus_mla: KDA={kda_blocks} slots, MLA={mla_blocks} pages")


def main() -> None:
    test_kda_prefill_chunked_decode_and_cow()
    test_kda_tp2_nccl()
    test_mla_dsa_prefill_decode_shared_prefix_and_topk()
    test_hybrid_pool_sizing_kda_plus_mla()
    print("ALL PHASE K2 TESTS PASSED")


if __name__ == "__main__":
    main()
