"""Real multi-GPU SM103 verification for Kimi K3.1 Pro DP+EP (`mxfp4_mega_moe`).

Covers:
1. DP=2, TP=1, EP=2 (2 GPUs): asymmetric Prefill + Dummy lockstep, concurrent Prefill/Decode across DP
   domains, chunked MegaMoE (`ep_max_tokens < ep_padded_tokens`), and numerical parity vs pure PyTorch ref.
2. DP=2, TP=2, EP=4 (4 GPUs): hybrid Attention DP+TP + MoE EP=4 (TP token scatter/AllGather, non-zero
   per-domain output_rank, single-AllReduce residual fusion, Dummy lockstep).
3. DP=1, TP=2, EP=2 (2 GPUs): single-DP TP attention + NVLink MegaMoE EP with odd token lengths.
4. Real C++ Engine + InstanceRuntime + DpLoadBalancer + StepPlanPipeline (`ep_padded_tokens`) gRPC E2E
   in DP=2 TP=1 EP=2 and DP=2 TP=2 EP=4 (when `--cpp-e2e-bin` is provided).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from typing import Any

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

TESTS_WORKER_DIR = Path(__file__).resolve().parent
PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from laoyao_infer.attention.kda_attn import KdaAttention
from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CachedRequestExec,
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
from laoyao_infer.layers.latent_moe import LatentMoE
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig
from mini_k31p_fixture import (
    PROMPT_A,
    PROMPT_B,
    _runner_greedy_sequence,
    build_mini_k31p_checkpoint,
    reference_mini_k31p_logits,
    save_mini_k31p_checkpoint,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _dp2_ep_worker(
    rank: int,
    port: int,
    dp_size: int,
    tp_size: int,
    ep_size: int,
    ep_max_tokens: int,
    ckpt_dir: str,
    out_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    world_size = dp_size * tp_size
    ps = init_parallel_state(rank=rank, world_size=world_size, dp_size=dp_size, tp_size=tp_size, ep_size=ep_size)
    output_rank = ps.dp_rank * tp_size
    runner: ModelRunner | None = None
    try:
        runner = ModelRunner(
            WorkerConfig(
                model_path=ckpt_dir,
                page_size=4,
                gpu_memory_utilization=0.85,
                max_reqs=16,
                max_model_len=256,
                max_blocks=128,
                ep_max_tokens=ep_max_tokens,
                enable_cuda_graph=True,
                cuda_graph_capture_sizes=(1, 2),
            ),
            output_rank=output_rank,
        )
        # Verify Shared Experts & KDA are statically sharded by ep_size and share the same Lamport comm buffer.
        assert ps.ep_comm_buf is not None and ps.ep_comm_buf.world_size == ep_size
        assert ps.kda_comm_buf is ps.ep_comm_buf
        kda_layers = [m for m in runner.model.modules() if isinstance(m, KdaAttention)]
        assert kda_layers
        for kda in kda_layers:
            assert kda.cross_dp and kda.shard_size == ep_size and kda.local_num_heads == 4 // ep_size
        moe_layers = [m for m in runner.model.modules() if isinstance(m, LatentMoE)]
        assert moe_layers
        for moe in moe_layers:
            assert moe.shard_shared_over_ep and moe.shared_experts is not None
            exp_i_local = (2 * 128) // ep_size
            assert moe.shared_experts.local_intermediate_size == exp_i_local
            assert tuple(moe.shared_experts.gate_up_proj.weight.shape) == (2 * exp_i_local, 256)
            assert tuple(moe.shared_experts.down_proj.weight.shape) == (256, exp_i_local)

        spec = runner.probe_worker_spec()
        runner.init_kv(
            KVInitPlan(
                rank=rank,
                cache_namespace="mini_k31p_dp_ep",
                page_size=4,
                pools=[
                    LocalPoolAllocation(0, num_blocks=16, tier=PoolTier.DEVICE_HBM, bytes_per_block=spec.pools[0].bytes_per_block),
                    LocalPoolAllocation(1, num_blocks=128, tier=PoolTier.DEVICE_HBM, bytes_per_block=spec.pools[1].bytes_per_block),
                    LocalPoolAllocation(2, num_blocks=128, tier=PoolTier.DEVICE_HBM, bytes_per_block=spec.pools[2].bytes_per_block),
                ],
            )
        )

        captured_logits: list[torch.Tensor] = []
        orig_compute = runner.model.compute_logits

        def _capturing_compute_logits(h: torch.Tensor) -> torch.Tensor:
            out = orig_compute(h)
            captured_logits.append(out.detach().cpu())
            return out

        runner.model.compute_logits = _capturing_compute_logits  # type: ignore[method-assign]
        got_tokens: list[int] = []
        step_logits: list[torch.Tensor] = []

        # Step 1: DP0 Prefill A [0, 6) (6 tok) while DP1 runs Dummy lockstep!
        ep_t1 = _ceil_div(6, tp_size)
        if ps.dp_rank == 0:
            p1 = ExecutionPlan(
                step_id=1,
                rank=rank,
                kind=ExecutionKind.PREFILL,
                new_requests=[
                    NewRequestExec(
                        request_id="A",
                        prompt_token_ids=PROMPT_A,
                        max_new_tokens=5,
                        begin=0,
                        end=6,
                        sample=False,
                        slots=[
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)),
                            GroupSlotDelta(1, 1, FullSlotDelta([0, 1])),
                            GroupSlotDelta(2, 2, FullSlotDelta([0, 1])),
                        ],
                    )
                ],
                ep_meta=EpStepMeta(ep_t1, is_decode=False),
            )
        else:
            p1 = ExecutionPlan(step_id=1, rank=rank, kind=ExecutionKind.DUMMY, ep_meta=EpStepMeta(ep_t1, is_decode=False))
        out1 = runner.execute_plan(p1)
        if ps.dp_rank == 0 and rank == output_rank:
            assert out1 is not None and out1.items[0].output_tokens == []
        elif ps.dp_rank == 1:
            assert out1 is None

        # Step 2: Concurrent asymmetric Prefill: DP0 A [6, 10) (4 tok, sample) + DP1 B [0, 6) (6 tok, sample)!
        captured_logits.clear()
        ep_t2 = _ceil_div(6, tp_size)
        if ps.dp_rank == 0:
            p2 = ExecutionPlan(
                step_id=2,
                rank=rank,
                kind=ExecutionKind.PREFILL,
                cached_requests=[
                    CachedRequestExec(
                        request_id="A",
                        begin=6,
                        end=10,
                        sample=True,
                        slot_deltas=[GroupSlotDelta(1, 1, FullSlotDelta([2])), GroupSlotDelta(2, 2, FullSlotDelta([2]))],
                    )
                ],
                ep_meta=EpStepMeta(ep_t2, is_decode=False),
            )
        else:
            p2 = ExecutionPlan(
                step_id=2,
                rank=rank,
                kind=ExecutionKind.PREFILL,
                new_requests=[
                    NewRequestExec(
                        request_id="B",
                        prompt_token_ids=PROMPT_B,
                        max_new_tokens=4,
                        begin=0,
                        end=6,
                        sample=True,
                        slots=[
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=1)),
                            GroupSlotDelta(1, 1, FullSlotDelta([0, 1])),
                            GroupSlotDelta(2, 2, FullSlotDelta([0, 1])),
                        ],
                    )
                ],
                ep_meta=EpStepMeta(ep_t2, is_decode=False),
            )
        out2 = runner.execute_plan(p2)
        if rank == output_rank:
            assert out2 is not None
            got_tokens.extend(out2.items[0].output_tokens)
            step_logits.append(captured_logits[-1][0])

        # Step 3: Asymmetric Decode (DP0 A [10, 11)) + DP1 Dummy!
        captured_logits.clear()
        if ps.dp_rank == 0:
            p3 = ExecutionPlan(
                step_id=3,
                rank=rank,
                kind=ExecutionKind.DECODE,
                cached_requests=[CachedRequestExec("A", 10, 11, True)],
                ep_meta=EpStepMeta(1),
            )
        else:
            p3 = ExecutionPlan(step_id=3, rank=rank, kind=ExecutionKind.DUMMY, ep_meta=EpStepMeta(1))
        out3 = runner.execute_plan(p3)
        if ps.dp_rank == 0 and rank == output_rank:
            assert out3 is not None
            got_tokens.extend(out3.items[0].output_tokens)
            step_logits.append(captured_logits[-1][0])

        # Steps 4..6: Concurrent Decode on BOTH DP0 (A pos 11..13) and DP1 (B pos 6..8), exercising Eager + Full CG!
        for step_idx, (a_pos, b_pos) in enumerate(((11, 6), (12, 7), (13, 8)), start=4):
            captured_logits.clear()
            gmeta = GraphStepMeta(GraphMode.FULL, padded_tokens=1, padded_bs=1) if step_idx == 6 else None
            if ps.dp_rank == 0:
                deltas = [GroupSlotDelta(1, 1, FullSlotDelta([3])), GroupSlotDelta(2, 2, FullSlotDelta([3]))] if a_pos == 12 else []
                p_d = ExecutionPlan(
                    step_id=step_idx,
                    rank=rank,
                    kind=ExecutionKind.DECODE,
                    cached_requests=[CachedRequestExec("A", a_pos, a_pos + 1, True, deltas)],
                    graph_meta=gmeta,
                    ep_meta=EpStepMeta(1),
                )
            else:
                deltas = [GroupSlotDelta(1, 1, FullSlotDelta([2])), GroupSlotDelta(2, 2, FullSlotDelta([2]))] if b_pos == 8 else []
                p_d = ExecutionPlan(
                    step_id=step_idx,
                    rank=rank,
                    kind=ExecutionKind.DECODE,
                    cached_requests=[CachedRequestExec("B", b_pos, b_pos + 1, True, deltas)],
                    graph_meta=gmeta,
                    ep_meta=EpStepMeta(1),
                )
            out_d = runner.execute_plan(p_d)
            if rank == output_rank:
                assert out_d is not None
                got_tokens.extend(out_d.items[0].output_tokens)
                step_logits.append(captured_logits[-1][0])

        # Step 7: All-Dummy lockstep (Full CG) + Step 8: Cleanup.
        assert (
            runner.execute_plan(
                ExecutionPlan(
                    step_id=7,
                    rank=rank,
                    kind=ExecutionKind.DUMMY,
                    graph_meta=GraphStepMeta(GraphMode.FULL, padded_tokens=1, padded_bs=1),
                    ep_meta=EpStepMeta(1),
                )
            )
            is None
        )
        fin_ids = ["A"] if ps.dp_rank == 0 else ["B"]
        assert runner.execute_plan(ExecutionPlan(step_id=8, rank=rank, kind=ExecutionKind.CLEANUP, finished_request_ids=fin_ids)) is None

        # Step 9: Hybrid large-chunk Prefill triggering Weight-AG path (2 * t_ep > 3 * I_local) + Dummy on DP1!
        long_prompt = [(i * 13 + 7) % 250 + 1 for i in range(200)]
        ep_t_long = _ceil_div(len(long_prompt), tp_size)
        assert 2 * ep_t_long > 3 * ((2 * 128) // ep_size)
        captured_logits.clear()
        if ps.dp_rank == 0:
            p9 = ExecutionPlan(
                step_id=9,
                rank=rank,
                kind=ExecutionKind.PREFILL,
                new_requests=[
                    NewRequestExec(
                        request_id="LONG",
                        prompt_token_ids=long_prompt,
                        max_new_tokens=2,
                        begin=0,
                        end=len(long_prompt),
                        sample=True,
                        slots=[
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)),
                            GroupSlotDelta(1, 1, FullSlotDelta(list(range(len(long_prompt) // 4)))),
                            GroupSlotDelta(2, 2, FullSlotDelta(list(range(len(long_prompt) // 4)))),
                        ],
                    )
                ],
                ep_meta=EpStepMeta(ep_t_long, is_decode=False),
            )
        else:
            p9 = ExecutionPlan(step_id=9, rank=rank, kind=ExecutionKind.DUMMY, ep_meta=EpStepMeta(ep_t_long, is_decode=False))
        out9 = runner.execute_plan(p9)
        long_tok: int | None = None
        long_logit: torch.Tensor | None = None
        if ps.dp_rank == 0 and rank == output_rank:
            assert out9 is not None
            long_tok = out9.items[0].output_tokens[0]
            long_logit = captured_logits[-1][0]

        if rank == output_rank:
            torch.save(
                {"tokens": got_tokens, "logits": step_logits, "long_tok": long_tok, "long_logit": long_logit},
                f"{out_path}.dp{ps.dp_rank}.pt",
            )
    finally:
        if runner is not None:
            runner.close()
        ps.destroy()


def _tp2_ep2_worker(rank: int, port: int, ckpt_dir: str, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    ps = init_parallel_state(rank=rank, world_size=2, dp_size=1, tp_size=2, ep_size=2)
    runner: ModelRunner | None = None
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
        assert ps.ep_comm_buf is None
        for moe in runner.model.modules():
            if isinstance(moe, LatentMoE):
                assert not moe.shard_shared_over_ep
        spec = runner.probe_worker_spec()
        runner.init_kv(
            KVInitPlan(
                rank=rank,
                cache_namespace="mini_k31p_tp2_ep2",
                page_size=4,
                pools=[
                    LocalPoolAllocation(0, num_blocks=16, tier=PoolTier.DEVICE_HBM, bytes_per_block=spec.pools[0].bytes_per_block),
                    LocalPoolAllocation(1, num_blocks=32, tier=PoolTier.DEVICE_HBM, bytes_per_block=spec.pools[1].bytes_per_block),
                    LocalPoolAllocation(2, num_blocks=32, tier=PoolTier.DEVICE_HBM, bytes_per_block=spec.pools[2].bytes_per_block),
                ],
            )
        )
        captured_logits: list[torch.Tensor] = []
        orig_compute = runner.model.compute_logits

        def _capturing_compute_logits(h: torch.Tensor) -> torch.Tensor:
            out = orig_compute(h)
            captured_logits.append(out.detach().cpu())
            return out

        runner.model.compute_logits = _capturing_compute_logits  # type: ignore[method-assign]
        got: list[int] = []
        logits: list[torch.Tensor] = []

        # Odd chunk sizes [0, 3), [3, 10) + Decode [10, 11) [11, 12) exercising asymmetric TP scatter!
        runner.execute_plan(
            ExecutionPlan(
                step_id=1,
                rank=rank,
                kind=ExecutionKind.PREFILL,
                new_requests=[
                    NewRequestExec(
                        request_id="A",
                        prompt_token_ids=PROMPT_A,
                        max_new_tokens=3,
                        begin=0,
                        end=3,
                        sample=False,
                        slots=[
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)),
                            GroupSlotDelta(1, 1, FullSlotDelta([0])),
                            GroupSlotDelta(2, 2, FullSlotDelta([0])),
                        ],
                    )
                ],
                ep_meta=EpStepMeta(_ceil_div(3, 2)),
            )
        )
        captured_logits.clear()
        out2 = runner.execute_plan(
            ExecutionPlan(
                step_id=2,
                rank=rank,
                kind=ExecutionKind.PREFILL,
                cached_requests=[
                    CachedRequestExec("A", 3, 10, True, [GroupSlotDelta(1, 1, FullSlotDelta([1, 2])), GroupSlotDelta(2, 2, FullSlotDelta([1, 2]))])
                ],
                ep_meta=EpStepMeta(_ceil_div(7, 2)),
            )
        )
        if rank == 0:
            assert out2 is not None
            got.extend(out2.items[0].output_tokens)
            logits.append(captured_logits[-1][0])

        for step_idx, pos in enumerate((10, 11, 12), start=3):
            captured_logits.clear()
            deltas = [GroupSlotDelta(1, 1, FullSlotDelta([3])), GroupSlotDelta(2, 2, FullSlotDelta([3]))] if pos == 12 else []
            out_d = runner.execute_plan(
                ExecutionPlan(
                    step_id=step_idx,
                    rank=rank,
                    kind=ExecutionKind.DECODE,
                    cached_requests=[CachedRequestExec("A", pos, pos + 1, True, deltas)],
                    ep_meta=EpStepMeta(1),
                )
            )
            if rank == 0:
                assert out_d is not None
                got.extend(out_d.items[0].output_tokens)
                logits.append(captured_logits[-1][0])

        if rank == 0:
            torch.save({"tokens": got, "logits": logits}, out_path)
    finally:
        if runner is not None:
            runner.close()
        ps.destroy()


def _verify_dp2_result(
    label: str,
    cfg: dict[str, Any],
    weights: dict[str, torch.Tensor],
    dev: torch.device,
    out_prefix: Path,
    base_a0: int,
    base_b0: int,
) -> None:
    res_a = torch.load(f"{out_prefix}.dp0.pt", weights_only=False)
    res_b = torch.load(f"{out_prefix}.dp1.pt", weights_only=False)
    tok_a, log_a = res_a["tokens"], res_a["logits"]
    tok_b, log_b = res_b["tokens"], res_b["logits"]
    assert tok_a[0] == base_a0 and tok_b[0] == base_b0, (
        f"{label} first token mismatch: A0={tok_a[0]} vs {base_a0}, B0={tok_b[0]} vs {base_b0}"
    )
    ref_a = reference_mini_k31p_logits(cfg, weights, list(PROMPT_A) + tok_a[:-1], dev)[len(PROMPT_A) - 1 :].cpu()
    ref_b = reference_mini_k31p_logits(cfg, weights, list(PROMPT_B) + tok_b[:-1], dev)[len(PROMPT_B) - 1 :].cpu()
    cos_a = [float(F.cosine_similarity(la.float(), ra.float(), dim=0)) for la, ra in zip(log_a, ref_a)]
    cos_b = [float(F.cosine_similarity(lb.float(), rb.float(), dim=0)) for lb, rb in zip(log_b, ref_b)]
    assert min(cos_a) > 0.93 and (sum(cos_a) / len(cos_a)) > 0.975 and min(cos_b) > 0.985, (
        f"{label} logits cosine too low: A={cos_a}, B={cos_b}"
    )
    long_prompt = [(i * 13 + 7) % 250 + 1 for i in range(200)]
    ref_long = reference_mini_k31p_logits(cfg, weights, long_prompt, dev)[-1].cpu()
    cos_long = float(F.cosine_similarity(res_a["long_logit"].float(), ref_long.float(), dim=0))
    top3_long = ref_long.topk(3).indices.tolist()
    assert res_a["long_tok"] in top3_long and cos_long > 0.95, (
        f"{label} Weight-AG long prefill mismatch: tok={res_a['long_tok']} not in top3={top3_long}, cos={cos_long}"
    )
    print(
        f"[PASS] {label}: A={tok_a} (min_cos={min(cos_a):.5f}), B={tok_b} (min_cos={min(cos_b):.5f}), "
        f"Weight-AG-200={res_a['long_tok']} (cos={cos_long:.5f})"
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpp-e2e-bin", type=str, default=None)
    args = parser.parse_args()

    ngpu = torch.cuda.device_count()
    assert ngpu >= 4, f"test_kimi_k3_dp_ep.py requires >= 4 GPUs (got {ngpu})"

    cfg, weights = build_mini_k31p_checkpoint(seed=101)
    dev = torch.device("cuda", 0)
    with tempfile.TemporaryDirectory(prefix="laoyao_k31p_dp_ep_") as td:
        tmp = Path(td)
        ckpt_dir = tmp / "mini_k31p"
        save_mini_k31p_checkpoint(ckpt_dir, cfg, weights)

        base_a, _ = _runner_greedy_sequence(ckpt_dir, PROMPT_A, num_new=6)
        base_b, _ = _runner_greedy_sequence(ckpt_dir, PROMPT_B, num_new=5)
        torch.cuda.empty_cache()

        # 1. DP=2, TP=1, EP=2 (2 GPUs, ep_max_tokens=4 forcing chunked MegaMoE on 6-token steps!)
        out_dp2 = tmp / "dp2_ep2"
        mp.spawn(_dp2_ep_worker, args=(_find_free_port(), 2, 1, 2, 4, str(ckpt_dir), str(out_dp2)), nprocs=2, join=True)
        _verify_dp2_result("DP=2 TP=1 EP=2 (chunked MegaMoE)", cfg, weights, dev, out_dp2, base_a[0], base_b[0])

        # 2. DP=2, TP=2, EP=4 (4 GPUs, hybrid DP+TP+EP + non-zero output_rank + TP scatter/gather!)
        out_dp2_tp2 = tmp / "dp2_tp2_ep4"
        mp.spawn(
            _dp2_ep_worker,
            args=(_find_free_port(), 2, 2, 4, 16, str(ckpt_dir), str(out_dp2_tp2)),
            nprocs=4,
            join=True,
        )
        _verify_dp2_result("DP=2 TP=2 EP=4 (hybrid DP+TP+EP)", cfg, weights, dev, out_dp2_tp2, base_a[0], base_b[0])

        # 3. DP=1, TP=2, EP=2 (2 GPUs, single-DP TP attention + NVLink MegaMoE EP with odd token splits!)
        out_tp2_ep2 = tmp / "tp2_ep2.pt"
        mp.spawn(_tp2_ep2_worker, args=(_find_free_port(), str(ckpt_dir), str(out_tp2_ep2)), nprocs=2, join=True)
        res_te = torch.load(out_tp2_ep2, weights_only=False)
        assert res_te["tokens"][0] == base_a[0]
        ref_te = reference_mini_k31p_logits(cfg, weights, list(PROMPT_A) + res_te["tokens"][:-1], dev)[len(PROMPT_A) - 1 :].cpu()
        min_cos_te = min(float(F.cosine_similarity(la.float(), ra.float(), dim=0)) for la, ra in zip(res_te["logits"], ref_te))
        assert min_cos_te > 0.93, f"DP=1 TP=2 EP=2 min_cos={min_cos_te}"
        print(f"[PASS] DP=1 TP=2 EP=2 (TP+MegaMoE EP): A={res_te['tokens']} (min_cos={min_cos_te:.5f})")

        # 4. Real C++ InstanceRuntime + DpLoadBalancer + StepPlanPipeline + IpcWorkerChannel gRPC E2E!
        if args.cpp_e2e_bin:
            a_csv = ",".join(str(x) for x in base_a)
            b_csv = ",".join(str(x) for x in base_b)
            for dp_s, tp_s, ep_s in ((2, 1, 2), (2, 2, 4)):
                cmd = [
                    args.cpp_e2e_bin,
                    sys.executable,
                    str(PYTHON_ROOT),
                    str(ckpt_dir),
                    str(tp_s),
                    str(_find_free_port()),
                    a_csv,
                    b_csv,
                    "--hybrid",
                    "--dp",
                    str(dp_s),
                    "--ep",
                    str(ep_s),
                ]
                subprocess.run(cmd, check=True)
                print(f"[PASS] C++ InstanceRuntime + DpLoadBalancer + StepPlanPipeline gRPC E2E (DP={dp_s}, TP={tp_s}, EP={ep_s})")

    print("ALL KIMI K3.1 PRO DP+EP MEGAMOE TESTS PASSED")


if __name__ == "__main__":
    main()
