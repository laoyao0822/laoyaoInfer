"""SM103 unit & multi-GPU parity tests for B300 optimizations:
1. PagedH2DStagingRing zero-sync Decode H2D staging (CPU + CUDA).
2. DSpark `1 <= num_speculative_tokens <= block_size` validation & config handling.
3. KDA Deferred JIT RecoverSSM (pure deferred + boundary-only checkpoint + slot reuse + DP2 CUDA Graph).
4. End-to-end MXFP8 online projection quantization & fused collectives (1-GPU + DP2/EP2 CG + PCP2).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys
import tempfile

import laoyao_ops
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

TESTS_WORKER_DIR = Path(__file__).resolve().parent
PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from laoyao_infer.attention.kda_attn import KdaAttention, KdaBackend
from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CpStepMeta,
    EpStepMeta,
    ExecutionKind,
    ExecutionPlan,
    FullSlotDelta,
    GraphMode,
    GraphStepMeta,
    GroupSlotDelta,
    KVInitPlan,
    LinearStateDelta,
    LocalPoolAllocation,
    NewRequestExec,
    PoolTier,
)
from laoyao_infer.kv_pool.pool_store import GroupPoolSpec, KVPoolStore
from laoyao_infer.layers.linear import ReplicatedLinear
from laoyao_infer.layers.mxfp8_proj import (
    Mxfp8Activation,
    is_mxfp8_linear,
    mxfp8_linear,
    pad_mxfp8_rows,
    quantize_linear_to_mxfp8,
    swizzle_mxfp8_scales,
)
from laoyao_infer.spec_decode.config import load_dspark_config
from laoyao_infer.worker.async_h2d import PagedH2DStagingRing
from laoyao_infer.worker.forward_context import ForwardContext, StepBatch, set_forward_context
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig
from mini_k31p_fixture import PROMPT_A, PROMPT_B, build_mini_k31p_checkpoint, save_mini_k31p_checkpoint


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_paged_h2d_staging_ring() -> None:
    for dev in (torch.device("cpu"), torch.device("cuda:0")):
        ring = PagedH2DStagingRing(dev, initial_cap_bytes=64)
        # Exceed initial capacity and wrap > 8 ring slots to verify growth & zero aliasing.
        outs: list[torch.Tensor] = []
        for i in range(12):
            vals = list(range(i * 10, i * 10 + 32))
            t = ring.upload_1d(vals, torch.int32)
            assert t.device == dev and t.dtype == torch.int32
            outs.append(t.clone())
        for i, t in enumerate(outs):
            assert t.tolist() == list(range(i * 10, i * 10 + 32))

        idx, val = ring.upload_idx_val([5, 1, 9], [100, 200, 300])
        assert idx.dtype == torch.long and val.dtype == torch.int32
        assert idx.tolist() == [5, 1, 9] and val.tolist() == [100, 200, 300]

        idx2, v1, v2 = ring.upload_idx_val2([2, 4], [11, 22], [33, 44])
        assert idx2.tolist() == [2, 4] and v1.tolist() == [11, 22] and v2.tolist() == [33, 44]
    print("[PASS] test_paged_h2d_staging_ring")


def test_dspark_spec_le_block_size() -> None:
    base_cfg = {
        "architectures": ["Qwen3DSparkForCausalLM"],
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 1024,
        "draft_vocab_size": 1024,
        "block_size": 7,
        "sliding_window": 128,
        "sliding_window_non_causal": False,
        "aux_hidden_state_layer_ids": [1, 2],
        "markov_rank": 32,
        "mask_token_id": 0,
    }
    target_cfg = {"hidden_size": 256, "vocab_size": 1024, "num_hidden_layers": 4}
    with tempfile.TemporaryDirectory(prefix="dspark_cfg_") as td:
        p = Path(td)
        (p / "config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
        cfg5 = load_dspark_config(str(p), target_cfg, num_speculative_tokens=5)
        assert cfg5.block_size == 7 and cfg5.num_speculative_tokens == 5 and cfg5.causal

        cfg7 = load_dspark_config(str(p), target_cfg, num_speculative_tokens=7)
        assert cfg7.num_speculative_tokens == 7

        try:
            load_dspark_config(str(p), target_cfg, num_speculative_tokens=8)
            raise AssertionError("expected ValueError for num_speculative_tokens > block_size")
        except ValueError:
            pass

        non_causal = dict(base_cfg, sliding_window_non_causal=True)
        (p / "config.json").write_text(json.dumps(non_causal), encoding="utf-8")
        try:
            load_dspark_config(str(p), target_cfg, num_speculative_tokens=5)
            raise AssertionError("expected ValueError for non-causal num_speculative_tokens < block_size")
        except ValueError:
            pass
    print("[PASS] test_dspark_spec_le_block_size")


@torch.inference_mode()
def test_mxfp8_primitives_and_linear() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. swizzle_mxfp8_scales bit-exact match vs laoyao_ops.mxfp8_quant(swizzled=True)
    for m, k in ((1, 256), (17, 1536), (128, 7168), (288, 7168), (300, 128)):
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        q_lin, sf_lin = laoyao_ops.mxfp8_quant(x, swizzled=False)
        q_swz, sf_swz = laoyao_ops.mxfp8_quant(x, swizzled=True)
        assert torch.equal(q_lin.view(torch.uint8), q_swz.view(torch.uint8))
        sf_mine = swizzle_mxfp8_scales(sf_lin)
        assert torch.equal(sf_mine, sf_swz), f"swizzle mismatch for {(m, k)}"

    # 2. pad_mxfp8_rows
    q_pad, sf_pad = pad_mxfp8_rows(q_lin[:5], sf_lin[:5], 12)
    assert q_pad.shape == (12, 128) and sf_pad.shape == (12, 4)
    assert torch.all(q_pad[5:].view(torch.uint8) == 0) and torch.all(sf_pad[5:] == 0)

    # 3. quantize_linear_to_mxfp8 + mxfp8_linear across laoyao_ops.mxfp8_gemm, _scaled_mm, and fused residual
    ps = init_parallel_state(rank=0, world_size=1, dp_size=1, tp_size=1, pp_size=1, cp_size=1, ep_size=1)
    try:
        for m, n, k in ((32, 1024, 7168), (288, 7168, 1024), (512, 2048, 1024)):
            lin = ReplicatedLinear(k, n, torch.bfloat16, dev, bias=False)
            lin.weight.data.normal_(0.0, 0.02)
            x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
            res = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
            ref_no_res = lin(x)
            ref_with_res = lin(x, residual=res.clone())

            freed = quantize_linear_to_mxfp8(lin)
            assert is_mxfp8_linear(lin) and freed > 0

            out_no_res = lin(x)
            cos1 = float(F.cosine_similarity(out_no_res.float().reshape(-1), ref_no_res.float().reshape(-1), dim=0))
            assert cos1 > 0.997, f"mxfp8_linear {(m, n, k)} cos={cos1}"

            xq, xsf = laoyao_ops.mxfp8_quant(x, swizzled=True)
            res_in = res.clone()
            out_res = mxfp8_linear(lin, Mxfp8Activation(xq, xsf, swizzled=True), residual=res_in)
            assert out_res.data_ptr() == res_in.data_ptr()
            cos2 = float(F.cosine_similarity(out_res.float().reshape(-1), ref_with_res.float().reshape(-1), dim=0))
            assert cos2 > 0.997, f"mxfp8_linear+residual {(m, n, k)} cos={cos2}"
    finally:
        ps.destroy()
    print("[PASS] test_mxfp8_primitives_and_linear")


@torch.inference_mode()
def test_kda_deferred_recoverssm_single_gpu() -> None:
    dev = torch.device("cuda:0")
    ps = init_parallel_state(rank=0, world_size=1, dp_size=1, tp_size=1, pp_size=1, cp_size=1, ep_size=1)
    try:
        for ssm_dtype in (torch.bfloat16, torch.float32):
            torch.manual_seed(123)
            layer = KdaAttention(
                layer_id=0,
                hidden_size=256,
                num_heads=4,
                head_dim=128,
                dtype=torch.bfloat16,
                device=dev,
                ssm_dtype=ssm_dtype,
            )
            for p in layer.parameters():
                p.data.normal_(0.0, 0.02)
            layer.a_log.data.uniform_(-1.0, 0.0)
            layer.dt_bias.data.zero_()
            layer.o_norm.weight.data.fill_(1.0)
            layer.local_group_id = 0
            layer.local_layer_idx = 0

            x_full = torch.randn((22, 256), dtype=torch.bfloat16, device=dev)

            def _make_batch(pos: list[int], slots: list[int], qlens: list[int], slens: list[int], is_dec: bool) -> StepBatch:
                cu = [0]
                for q in qlens:
                    cu.append(cu[-1] + q)
                return StepBatch(
                    input_ids=torch.zeros((len(pos),), dtype=torch.long, device=dev),
                    positions=torch.tensor(pos, dtype=torch.int32, device=dev),
                    req_slots=torch.tensor(slots, dtype=torch.int32, device=dev),
                    cu_seqlens_q=torch.tensor(cu, dtype=torch.int32, device=dev),
                    seq_lens=torch.tensor(slens, dtype=torch.int32, device=dev),
                    logits_indices=torch.empty((0,), dtype=torch.long, device=dev),
                    q_lens_cpu=qlens,
                    seq_lens_cpu=slens,
                    req_slots_cpu=slots,
                    is_decode=is_dec,
                    q_per_req=qlens[0] if is_dec else 1,
                )

            backend = layer.create_backend([layer], torch.bfloat16, dev)
            backend.configure_speculative(max_decode_q=6, decode_checkpoints=True)
            gspec = GroupPoolSpec(backend.cache_group_spec(), backend.num_layers, backend.page_bytes_per_layer(16))
            plan = KVInitPlan(
                rank=0,
                cache_namespace="kda_def",
                page_size=16,
                pools=[LocalPoolAllocation(0, num_blocks=6, tier=PoolTier.DEVICE_HBM, bytes_per_block=gspec.bytes_per_block)],
            )
            store = KVPoolStore.allocate_for_groups(plan, [gspec], dev)
            backend.init_pool(store.get(0), page_size=16, max_reqs=8, max_model_len=256)

            def run_step(x: torch.Tensor, b: StepBatch) -> torch.Tensor:
                meta = backend.prepare_metadata(b)
                with set_forward_context(ForwardContext([backend], [meta], is_profile=False)):
                    return layer(x, b.positions)

            # Reference: full prefill(0..22) on req_slot=1 (working_slot=0)
            backend.apply_deltas([(1, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)))])
            ref = run_step(x_full, _make_batch(list(range(22)), [1], [22], [22], False))

            # Deferred multi-step decode on req_slot=2 (working_slot=1) with boundary checkpoint @10 -> slot=2:
            # Prefill 0..8, Verify 8..14 (accept 3 -> end=11, crosses ckpt@10), Verify 11..17 (accept 4 -> end=15), Verify 15..21 (all 6).
            backend.apply_deltas(
                [(2, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=1, checkpoint_slot=2, checkpoint_pos=10)))]
            )
            _ = run_step(x_full[:8], _make_batch(list(range(8)), [2], [8], [8], False))
            o0 = run_step(x_full[8:14], _make_batch(list(range(8, 14)), [2], [6], [14], True))
            # Record deferred commit (3) + boundary-only commit for ckpt@10 (must NOT mutate working_slot=1!).
            s_t = torch.tensor([2], dtype=torch.int32, device=dev)
            c_t = torch.tensor([3], dtype=torch.int32, device=dev)
            backend.record_deferred_commit(s_t, None, c_t)
            prep = backend.prepare_commit_verify(s_t, torch.tensor([8], dtype=torch.int32, device=dev), c_t, boundary_only=True)
            backend.launch_commit_verify(prep)

            # Step 2: folds 3 tokens JIT inside verify, NO commit_verify called at all!
            o1 = run_step(x_full[11:17], _make_batch(list(range(11, 17)), [2], [6], [17], True))
            backend.record_deferred_commit(s_t, None, torch.tensor([4], dtype=torch.int32, device=dev))

            # Step 3: folds 4 tokens JIT inside verify!
            o2 = run_step(x_full[15:21], _make_batch(list(range(15, 21)), [2], [6], [21], True))

            combined = torch.cat([o0[:3], o1[:4], o2], dim=0)
            cos = float(F.cosine_similarity(combined.float().reshape(-1), ref[8:21].float().reshape(-1), dim=0))
            min_cos = 0.998 if ssm_dtype == torch.bfloat16 else 0.9999
            assert cos > min_cos, f"Deferred RecoverSSM ({ssm_dtype}) mismatch: cos={cos}"

            # Verify boundary-only checkpoint @10 matches direct prefill(0..10)!
            backend.apply_deltas([(3, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=3)))])
            _ = run_step(x_full[:10], _make_batch(list(range(10)), [3], [10], [10], False))
            bnd_cos = float(
                F.cosine_similarity(
                    backend.ssm_states[0][3].float().reshape(-1),
                    backend.ssm_states[0][4].float().reshape(-1),
                    dim=0,
                )
            )
            assert bnd_cos > 0.9995, f"Boundary-only ckpt ({ssm_dtype}) mismatch: cos={bnd_cos}"

            # Slot reuse: free req_slot=2, reuse for fresh request -> _deferred_pending[2] must be 0!
            backend.free_slots([2])
            assert int(backend._deferred_pending[2].item()) == 0
            backend.apply_deltas([(2, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=4)))])
            _ = run_step(x_full[:8], _make_batch(list(range(8)), [2], [8], [8], False))
            o_reused = run_step(x_full[8:14], _make_batch(list(range(8, 14)), [2], [6], [14], True))
            cos_r = float(F.cosine_similarity(o_reused.float().reshape(-1), ref[8:14].float().reshape(-1), dim=0))
            assert cos_r > min_cos, f"Slot-reused verify ({ssm_dtype}) mismatch: cos={cos_r}"

            backend.release_pool()
            store.close()
    finally:
        ps.destroy()
    print("[PASS] test_kda_deferred_recoverssm_single_gpu")


def _dp2_mxfp8_worker(rank: int, world_size: int, master_port: int, ckpt_dir: str, proj_fp8: str, out_file: str) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    ps = init_parallel_state(
        rank=rank,
        world_size=world_size,
        dp_size=world_size,
        tp_size=1,
        pp_size=1,
        cp_size=1,
        ep_size=world_size,
        kda_tp_size=world_size,
        master_addr="127.0.0.1",
        master_port=str(master_port),
    )
    cfg = WorkerConfig(
        model_path=ckpt_dir,
        page_size=16,
        gpu_memory_utilization=0.5,
        max_reqs=8,
        max_model_len=128,
        max_blocks=64,
        linear_state_slots=16,
        enable_cuda_graph=True,
        cuda_graph_capture_sizes=(2,),
        linear_state_dtype="bf16",
        proj_fp8=proj_fp8,
        kda_decode_checkpoints=False,
    )
    runner = ModelRunner(cfg, output_rank=rank)
    try:
        kda = next(b for b in runner.target_attn_backends if isinstance(b, KdaBackend))
        runner.decode_tokens_per_req = 4
        kda.configure_speculative(max_decode_q=4, decode_checkpoints=False)
        spec = runner.probe_worker_spec()
        init_plan = KVInitPlan(
            rank=rank,
            cache_namespace=f"dp2_mx_{proj_fp8}",
            page_size=16,
            pools=[
                LocalPoolAllocation(pid, num_blocks=32, tier=PoolTier.DEVICE_HBM, bytes_per_block=p.bytes_per_block)
                for pid, p in enumerate(spec.pools)
            ],
        )
        runner.init_kv(init_plan)
        if proj_fp8 == "mxfp8":
            # Confirm dense projections are MXFP8 and shared_experts are MXFP8 (cp_size==1).
            assert is_mxfp8_linear(runner.model.layers[0].mlp.gate_up_proj)
            assert is_mxfp8_linear(runner.model.layers[1].self_attn.in_proj)
            assert is_mxfp8_linear(runner.model.layers[1].self_attn.o_proj)
            assert is_mxfp8_linear(runner.model.layers[1].mlp.shared_experts.gate_up_proj)
            assert is_mxfp8_linear(runner.model.layers[3].self_attn.g_proj)
            assert is_mxfp8_linear(runner.model.layers[3].self_attn.o_proj)

        prompt = [(i * 7 + (1 if rank == 0 else 5)) % 240 + 1 for i in range(16)]
        rid = "A" if rank == 0 else "B"
        # Prefill 16 tokens (group 0 = KDA, group 1 = MLA, group 2 = DSA Indexer)
        p_plan = ExecutionPlan(
            step_id=1,
            rank=rank,
            kind=ExecutionKind.PREFILL,
            new_requests=[
                NewRequestExec(
                    request_id=rid,
                    prompt_token_ids=prompt,
                    max_new_tokens=16,
                    eos_token_ids=[],
                    begin=0,
                    end=16,
                    sample=True,
                    slots=[
                        GroupSlotDelta(0, 0, LinearStateDelta(working_slot=rank * 4 + 0)),
                        GroupSlotDelta(1, 1, FullSlotDelta([rank * 4 + 0, rank * 4 + 1])),
                        GroupSlotDelta(2, 2, FullSlotDelta([rank * 4 + 0, rank * 4 + 1])),
                    ],
                )
            ],
            ep_meta=EpStepMeta(padded_tokens=16, is_decode=False),
        )
        _ = runner.execute_plan(p_plan)

        # 2 consecutive Full CUDA Graph Deferred-JIT RecoverSSM verify steps (Q=4), ZERO kda_recoverssm_commit!
        slot = runner.request_slots.get_slot(rid)
        ep_v = EpStepMeta(padded_tokens=8, is_decode=True)
        q = 4
        ver1 = [11, 12, 13, 14] if rank == 0 else [21, 22, 23, 24]
        ver2 = [13, 15, 16, 17] if rank == 0 else [24, 25, 26, 27]
        logits_out: list[torch.Tensor] = []
        for step_i, (toks, sp, acc) in enumerate(((ver1, 16, 2), (ver2, 18, 3))):
            b = StepBatch(
                input_ids=torch.tensor(toks, dtype=torch.long, device=dev),
                positions=torch.arange(sp, sp + q, dtype=torch.int32, device=dev),
                req_slots=torch.tensor([slot], dtype=torch.int32, device=dev),
                cu_seqlens_q=torch.tensor([0, q], dtype=torch.int32, device=dev),
                seq_lens=torch.tensor([sp + q], dtype=torch.int32, device=dev),
                logits_indices=torch.empty((0,), dtype=torch.long, device=dev),
                q_lens_cpu=[q],
                seq_lens_cpu=[sp + q],
                req_slots_cpu=[slot],
                is_decode=True,
                q_per_req=q,
            )
            assert runner.cuda_graph_runner is not None
            h = runner.cuda_graph_runner.replay(2, 1, b, ep_meta=ep_v)
            lg = runner.model.compute_logits(h).detach().float().cpu()
            logits_out.append(lg)
            # Deferred commit only (NO kda_recoverssm_commit kernel launch!)
            kda.record_deferred_commit(
                torch.tensor([slot], dtype=torch.int32, device=dev),
                None,
                torch.tensor([acc], dtype=torch.int32, device=dev),
            )
        if rank == 0:
            torch.save(logits_out, out_file)
    finally:
        runner.close()
        ps.destroy()


def _pcp2_mxfp8_worker(rank: int, world_size: int, master_port: int, ckpt_dir: str, proj_fp8: str, out_file: str) -> None:
    torch.cuda.set_device(rank)
    ps = init_parallel_state(
        rank=rank,
        world_size=world_size,
        dp_size=1,
        tp_size=1,
        pp_size=1,
        cp_size=world_size,
        ep_size=world_size,
        kda_tp_size=world_size,
        master_addr="127.0.0.1",
        master_port=str(master_port),
    )
    cfg = WorkerConfig(
        model_path=ckpt_dir,
        page_size=16,
        gpu_memory_utilization=0.5,
        max_reqs=4,
        max_model_len=256,
        max_blocks=64,
        linear_state_slots=8,
        enable_cuda_graph=False,
        linear_state_dtype="bf16",
        proj_fp8=proj_fp8,
        role="prefill",
    )
    runner = ModelRunner(cfg, output_rank=0)
    try:
        spec = runner.probe_worker_spec()
        init_plan = KVInitPlan(
            rank=rank,
            cache_namespace=f"pcp2_mx_{proj_fp8}",
            page_size=16,
            pools=[
                LocalPoolAllocation(pid, num_blocks=32, tier=PoolTier.DEVICE_HBM, bytes_per_block=p.bytes_per_block)
                for pid, p in enumerate(spec.pools)
            ],
        )
        runner.init_kv(init_plan)
        if proj_fp8 == "mxfp8":
            # PCP keeps shared_experts BF16 for Weight-AG, while quantizing KDA/DSA/MoE routed/Dense L0!
            assert is_mxfp8_linear(runner.model.layers[1].self_attn.in_proj)
            assert is_mxfp8_linear(runner.model.layers[1].self_attn.o_proj)
            assert not is_mxfp8_linear(runner.model.layers[1].mlp.shared_experts.gate_up_proj)
            assert is_mxfp8_linear(runner.model.layers[1].mlp.routed_expert_down_proj)
            assert is_mxfp8_linear(runner.model.layers[3].self_attn.g_proj)

        l0_out: list[torch.Tensor] = []
        orig_l0 = runner.model.layers[0].forward_attn_res

        def _cap_l0(*a, **kw):
            d, p = orig_l0(*a, **kw)
            l0_out.append(p.detach().float().cpu())
            return d, p

        runner.model.layers[0].forward_attn_res = _cap_l0  # type: ignore[method-assign]
        captured_lg: list[torch.Tensor] = []
        orig_logits = runner.model.compute_logits
        runner.model.compute_logits = lambda h: (lambda o: (captured_lg.append(o.detach().float().cpu()), o)[1])(orig_logits(h))  # type: ignore[method-assign]

        prompt = [(i * 11 + 3) % 240 + 1 for i in range(64)]
        p_plan = ExecutionPlan(
            step_id=1,
            rank=rank,
            kind=ExecutionKind.PREFILL,
            new_requests=[
                NewRequestExec(
                    request_id="P",
                    prompt_token_ids=prompt,
                    max_new_tokens=4,
                    eos_token_ids=[],
                    begin=0,
                    end=64,
                    sample=(rank == 0),
                    slots=[
                        GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)),
                        GroupSlotDelta(1, 1, FullSlotDelta([0, 1])),
                        GroupSlotDelta(2, 2, FullSlotDelta([0, 1])),
                    ],
                )
            ],
            ep_meta=EpStepMeta(padded_tokens=32, is_decode=False),
            cp_meta=CpStepMeta(active_cp_size=world_size, padded_local_tokens=32),
        )
        out = runner.execute_plan(p_plan)
        if rank == 0:
            assert out is not None and len(out.items) == 1 and len(out.items[0].output_tokens) == 1
            torch.save((out.items[0].output_tokens[0], l0_out[0], captured_lg[0]), out_file)
    finally:
        runner.close()
        ps.destroy()


def test_dp2_and_pcp2_mxfp8_and_deferred() -> None:
    if torch.cuda.device_count() < 2:
        print("[SKIP] test_dp2_and_pcp2_mxfp8_and_deferred (requires >= 2 GPUs)")
        return
    cfg, weights = build_mini_k31p_checkpoint(seed=2026)
    cfg["text_config"]["dsa_config"]["index_topk"] = 32
    # Add clear router bias margin on random synthetic weights so BF16 vs MXFP8 tests kernel fidelity
    # rather than random-Gaussian top-k tie flips.
    for k, v in list(weights.items()):
        if k.endswith("e_score_correction_bias"):
            b = torch.zeros_like(v)
            b[:2] = 4.0
            weights[k] = b
    with tempfile.TemporaryDirectory(prefix="mxfp8_parity_") as td:
        tmp = Path(td)
        ckpt_dir = str(tmp / "mini_k31p")
        save_mini_k31p_checkpoint(Path(ckpt_dir), cfg, weights)

        # 1. DP=2, EP=2, KDA-TP=2 Full CUDA Graph + Deferred RecoverSSM: BF16 vs MXFP8 parity
        bf16_f = str(tmp / "dp2_bf16.pt")
        mx_f = str(tmp / "dp2_mx.pt")
        mp.spawn(_dp2_mxfp8_worker, args=(2, _free_port(), ckpt_dir, "none", bf16_f), nprocs=2, join=True)
        mp.spawn(_dp2_mxfp8_worker, args=(2, _free_port(), ckpt_dir, "mxfp8", mx_f), nprocs=2, join=True)
        lg_bf16 = torch.load(bf16_f, weights_only=True)
        lg_mx = torch.load(mx_f, weights_only=True)
        for i, (a, b) in enumerate(zip(lg_bf16, lg_mx)):
            cos = float(F.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0))
            assert cos > 0.94, f"DP2 CG MXFP8 step {i} logit parity low: cos={cos}"
            print(f"  [DP2 CG Deferred+MXFP8] step={i} BF16 vs MXFP8 cos={cos:.6f}")

        # 2. PCP=2, EP=2, KDA-TP=2 Prefill (Path A Direct MC lamport_all_gather_mxfp8 + mxfp8_gemm_rs)
        pcp_bf16 = str(tmp / "pcp2_bf16.pt")
        pcp_mx = str(tmp / "pcp2_mx.pt")
        mp.spawn(_pcp2_mxfp8_worker, args=(2, _free_port(), ckpt_dir, "none", pcp_bf16), nprocs=2, join=True)
        mp.spawn(_pcp2_mxfp8_worker, args=(2, _free_port(), ckpt_dir, "mxfp8", pcp_mx), nprocs=2, join=True)
        tok_bf16, l0_pcp_bf16, lg_pcp_bf16 = torch.load(pcp_bf16, weights_only=True)
        tok_mx, l0_pcp_mx, lg_pcp_mx = torch.load(pcp_mx, weights_only=True)
        l0_cos = float(F.cosine_similarity(l0_pcp_bf16.reshape(-1), l0_pcp_mx.reshape(-1), dim=0))
        pcp_cos = float(F.cosine_similarity(lg_pcp_bf16.reshape(-1), lg_pcp_mx.reshape(-1), dim=0))
        assert l0_cos > 0.995, f"PCP2 L0 KDA MXFP8 parity low: cos={l0_cos}"
        assert pcp_cos > 0.88, f"PCP2 4-layer MXFP8 logit sanity low: cos={pcp_cos}"
        print(f"  [PCP2 Prefill MXFP8] tok_bf16={tok_bf16} tok_mx={tok_mx} l0_kda_cos={l0_cos:.6f} 4L_cos={pcp_cos:.6f}")
    print("[PASS] test_dp2_and_pcp2_mxfp8_and_deferred")


def main() -> None:
    test_paged_h2d_staging_ring()
    test_dspark_spec_le_block_size()
    test_mxfp8_primitives_and_linear()
    test_kda_deferred_recoverssm_single_gpu()
    test_dp2_and_pcp2_mxfp8_and_deferred()


if __name__ == "__main__":
    main()
