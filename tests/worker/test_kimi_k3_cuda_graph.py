"""SM103 Full Decode CUDA Graph verification for Kimi K3.1 Pro (1-GPU, TP=2, DP+EP, DP+TP+EP, C++ gRPC).

Covers:
1. Single-GPU unified DSA Decode Graph (`max_model_len > index_topk`): short-context bypass (`seq_len <= index_topk`),
   long-context BF16 Paged Indexer + TopK + Sparse MLA (`seq_len > index_topk`), padding tail isolation (`raw_bs < bs`),
   `Dummy` bucket replay (`raw_bs = 0`), strict `torch.cuda.set_sync_debug_mode("error")` zero-sync verification,
   and Eager vs Full CUDA Graph numerical & token parity.
2. Single-GPU Dense MLA Decode Graph (`max_model_len <= index_topk`) + Fail-Fast checks (uncaptured bucket,
   GraphMode.FULL when disabled, unsupported `FullAttnBackend`).
3. Multi-GPU `TP=2` Full CUDA Graph vs Eager parity under `set_sync_debug_mode("error")`.
4. Multi-GPU `DP=2, TP=1, EP=2` Full CUDA Graph vs Eager parity (active Decode + Dummy on same bucket,
   asymmetric `raw_bs` across DP ranks) under `set_sync_debug_mode("error")`.
5. Multi-GPU `DP=2, TP=2, EP=4` hybrid Full CUDA Graph vs Eager parity (including `bs=1` indivisible by `tp_size=2`,
   `bs=2`/`4`, and Dummy) under `set_sync_debug_mode("error")`.
6. Real C++ `InstanceRuntime(enable_cuda_graph=true)` + `CudaGraphPlanner` + `EpMetaPlanner` + gRPC E2E
   in `1-GPU`, `DP=2 TP=1 EP=2`, and `DP=2 TP=2 EP=4` (when `--cpp-e2e-bin` is provided).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from typing import Any, Iterator

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

TESTS_WORKER_DIR = Path(__file__).resolve().parent
PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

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
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig
from mini_k31p_fixture import (
    PROMPT_A,
    PROMPT_B,
    _runner_greedy_sequence,
    _write_safetensors,
    build_mini_k31p_checkpoint,
    save_mini_k31p_checkpoint,
)


def _find_free_port() -> int:
    for _ in range(64):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s1:
            s1.bind(("127.0.0.1", 0))
            p = int(s1.getsockname()[1])
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
                try:
                    s2.bind(("127.0.0.1", p + 1))
                    return p
                except OSError:
                    continue
    raise RuntimeError("failed to find free consecutive TCP port pair")


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@contextmanager
def _strict_no_sync() -> Iterator[None]:
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


def _init_runner(
    ckpt_dir: Path,
    rank: int,
    output_rank: int,
    *,
    max_model_len: int,
    enable_cuda_graph: bool,
    capture_sizes: tuple[int, ...] | None = None,
) -> ModelRunner:
    runner = ModelRunner(
        WorkerConfig(
            model_path=str(ckpt_dir),
            page_size=4,
            gpu_memory_utilization=0.85,
            max_reqs=16,
            max_model_len=max_model_len,
            max_blocks=32,
            enable_cuda_graph=enable_cuda_graph,
            cuda_graph_capture_sizes=capture_sizes if enable_cuda_graph else None,
        ),
        output_rank=output_rank,
    )
    spec = runner.probe_worker_spec()
    runner.init_kv(
        KVInitPlan(
            rank=rank,
            cache_namespace="mini_k31p_cg",
            page_size=4,
            pools=[
                LocalPoolAllocation(0, num_blocks=16, tier=PoolTier.DEVICE_HBM, bytes_per_block=spec.pools[0].bytes_per_block),
                LocalPoolAllocation(1, num_blocks=32, tier=PoolTier.DEVICE_HBM, bytes_per_block=spec.pools[1].bytes_per_block),
                LocalPoolAllocation(2, num_blocks=32, tier=PoolTier.DEVICE_HBM, bytes_per_block=spec.pools[2].bytes_per_block),
            ],
        )
    )
    return runner


def _run_single_dp_scenario(
    ckpt_dir: Path,
    rank: int,
    *,
    max_model_len: int,
    enable_cuda_graph: bool,
    capture_sizes: tuple[int, ...] = (1, 2, 4),
) -> tuple[list[int], list[int], list[torch.Tensor]]:
    """Run identical Prefill + padded/unpadded/Dummy Decode schedule in Eager or Full CUDA Graph."""
    runner = _init_runner(
        ckpt_dir,
        rank,
        output_rank=0,
        max_model_len=max_model_len,
        enable_cuda_graph=enable_cuda_graph,
        capture_sizes=capture_sizes,
    )
    try:
        captured_logits: list[torch.Tensor] = []
        orig_compute = runner.model.compute_logits
        orig_replay = runner.cuda_graph_runner.replay if runner.cuda_graph_runner is not None else None
        replay_count = 0

        if runner.cuda_graph_runner is not None and orig_replay is not None:
            def _strict_replay(*args: Any, **kwargs: Any) -> torch.Tensor:
                nonlocal replay_count
                replay_count += 1
                with _strict_no_sync():
                    return orig_replay(*args, **kwargs)

            runner.cuda_graph_runner.replay = _strict_replay  # type: ignore[method-assign]

        def _capturing_compute_logits(h: torch.Tensor) -> torch.Tensor:
            out = orig_compute(h)
            captured_logits.append(out.detach().cpu())
            return out

        runner.model.compute_logits = _capturing_compute_logits  # type: ignore[method-assign]

        def _gm(bs: int) -> GraphStepMeta | None:
            return GraphStepMeta(GraphMode.FULL, bs, bs) if enable_cuda_graph else None

        # Step 1: Prefill A [0, 10) (len=10 > index_topk=8 when long DSA enabled) + B [0, 6) (len=6 <= index_topk=8).
        out1 = runner.execute_plan(
            ExecutionPlan(
                step_id=1,
                rank=rank,
                kind=ExecutionKind.PREFILL,
                new_requests=[
                    NewRequestExec(
                        request_id="A",
                        prompt_token_ids=PROMPT_A,
                        max_new_tokens=6,
                        begin=0,
                        end=10,
                        sample=True,
                        slots=[
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)),
                            GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2])),
                            GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2])),
                        ],
                    ),
                    NewRequestExec(
                        request_id="B",
                        prompt_token_ids=PROMPT_B,
                        max_new_tokens=5,
                        begin=0,
                        end=6,
                        sample=True,
                        slots=[
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=1)),
                            GroupSlotDelta(1, 1, FullSlotDelta([3, 4])),
                            GroupSlotDelta(2, 2, FullSlotDelta([3, 4])),
                        ],
                    ),
                ],
            )
        )
        got_a: list[int] = list(out1.items[0].output_tokens) if (rank == 0 and out1 is not None) else []
        got_b: list[int] = list(out1.items[1].output_tokens) if (rank == 0 and out1 is not None) else []
        decode_logits: list[torch.Tensor] = []

        # Step 2: Decode [A(10->11), B(6->7)] padded into bucket=4 (2 real + 2 padding; A long > 8, B short <= 8!).
        captured_logits.clear()
        out2 = runner.execute_plan(
            ExecutionPlan(
                step_id=2,
                rank=rank,
                kind=ExecutionKind.DECODE,
                cached_requests=[
                    CachedRequestExec("A", 10, 11, True),
                    CachedRequestExec("B", 6, 7, True),
                ],
                graph_meta=_gm(4),
            )
        )
        if rank == 0 and out2 is not None:
            got_a.extend(out2.items[0].output_tokens)
            got_b.extend(out2.items[1].output_tokens)
            decode_logits.append(captured_logits[-1].clone())

        # Step 3: Dummy replayed inside bucket=2 (raw_bs=0, all padding) — must NOT corrupt A or B state!
        assert runner.execute_plan(
            ExecutionPlan(step_id=3, rank=rank, kind=ExecutionKind.DUMMY, graph_meta=_gm(2))
        ) is None

        # Step 4: Decode single req A(11->12) padded into bucket=2 (1 real + 1 padding).
        captured_logits.clear()
        out4 = runner.execute_plan(
            ExecutionPlan(
                step_id=4,
                rank=rank,
                kind=ExecutionKind.DECODE,
                cached_requests=[CachedRequestExec("A", 11, 12, True)],
                graph_meta=_gm(2),
            )
        )
        if rank == 0 and out4 is not None:
            got_a.extend(out4.items[0].output_tokens)
            decode_logits.append(captured_logits[-1].clone())

        # Step 5: Decode [A(12->13, new page!), B(7->8)] exact bucket=2 (0 padding).
        captured_logits.clear()
        out5 = runner.execute_plan(
            ExecutionPlan(
                step_id=5,
                rank=rank,
                kind=ExecutionKind.DECODE,
                cached_requests=[
                    CachedRequestExec("A", 12, 13, True, [GroupSlotDelta(1, 1, FullSlotDelta([5])), GroupSlotDelta(2, 2, FullSlotDelta([5]))]),
                    CachedRequestExec("B", 7, 8, True),
                ],
                graph_meta=_gm(2),
            )
        )
        if rank == 0 and out5 is not None:
            got_a.extend(out5.items[0].output_tokens)
            got_b.extend(out5.items[1].output_tokens)
            decode_logits.append(captured_logits[-1].clone())

        # Step 6: Decode [A(13->14), B(8->9, new page! B now > index_topk=8!)] padded into bucket=4.
        captured_logits.clear()
        out6 = runner.execute_plan(
            ExecutionPlan(
                step_id=6,
                rank=rank,
                kind=ExecutionKind.DECODE,
                cached_requests=[
                    CachedRequestExec("A", 13, 14, True),
                    CachedRequestExec("B", 8, 9, True, [GroupSlotDelta(1, 1, FullSlotDelta([6])), GroupSlotDelta(2, 2, FullSlotDelta([6]))]),
                ],
                graph_meta=_gm(4),
            )
        )
        if rank == 0 and out6 is not None:
            got_a.extend(out6.items[0].output_tokens)
            got_b.extend(out6.items[1].output_tokens)
            decode_logits.append(captured_logits[-1].clone())

        # Step 7: Decode single req B(9->10) exact bucket=1.
        captured_logits.clear()
        out7 = runner.execute_plan(
            ExecutionPlan(
                step_id=7,
                rank=rank,
                kind=ExecutionKind.DECODE,
                cached_requests=[CachedRequestExec("B", 9, 10, True)],
                graph_meta=_gm(1),
            )
        )
        if rank == 0 and out7 is not None:
            got_b.extend(out7.items[0].output_tokens)
            decode_logits.append(captured_logits[-1].clone())

        if enable_cuda_graph:
            assert replay_count == 6, f"expected 6 CUDA Graph replays, got {replay_count}"

        assert runner.execute_plan(
            ExecutionPlan(step_id=8, rank=rank, kind=ExecutionKind.CLEANUP, finished_request_ids=["A", "B"])
        ) is None
        return got_a, got_b, decode_logits
    finally:
        runner.close()


def _assert_parity(label: str, eager_res: tuple[list[int], list[int], list[torch.Tensor]], cg_res: tuple[list[int], list[int], list[torch.Tensor]]) -> None:
    ea, eb, el = eager_res
    ca, cb, cl = cg_res
    assert ea == ca, f"{label} A tokens mismatch: eager={ea} vs cg={ca}"
    assert eb == cb, f"{label} B tokens mismatch: eager={eb} vs cg={cb}"
    assert len(el) == len(cl)
    min_cos = 1.0
    max_diff = 0.0
    for idx, (a, b) in enumerate(zip(el, cl)):
        assert a.shape == b.shape, f"{label} step {idx} shape mismatch: {a.shape} vs {b.shape}"
        cos = float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))
        diff = float((a.float() - b.float()).abs().max())
        min_cos = min(min_cos, cos)
        max_diff = max(max_diff, diff)
    assert min_cos > 0.9999, f"{label} logits cosine too low: min_cos={min_cos}, max_diff={max_diff}"
    print(f"[PASS] {label}: A={ca}, B={cb} (min_cos={min_cos:.6f}, max_diff={max_diff:.5f})")


def _test_fail_fast(ckpt_dir: Path) -> None:
    # 1. GraphMode.FULL when enable_cuda_graph=False must fail fast (zero silent fallback).
    runner = _init_runner(ckpt_dir, 0, output_rank=0, max_model_len=64, enable_cuda_graph=False)
    try:
        try:
            runner.execute_plan(
                ExecutionPlan(step_id=1, rank=0, kind=ExecutionKind.DUMMY, graph_meta=GraphStepMeta(GraphMode.FULL, 1, 1))
            )
            raise AssertionError("expected RuntimeError when GraphMode.FULL requested with CUDA Graph disabled")
        except RuntimeError as exc:
            assert "disabled" in str(exc)
    finally:
        runner.close()

    # 2. Uncaptured bucket must fail fast.
    runner_cg = _init_runner(
        ckpt_dir, 0, output_rank=0, max_model_len=64, enable_cuda_graph=True, capture_sizes=(1, 2)
    )
    try:
        try:
            runner_cg.execute_plan(
                ExecutionPlan(step_id=1, rank=0, kind=ExecutionKind.DUMMY, graph_meta=GraphStepMeta(GraphMode.FULL, 4, 4))
            )
            raise AssertionError("expected RuntimeError for uncaptured bucket bs=4")
        except RuntimeError as exc:
            assert "bs=4" in str(exc)
    finally:
        runner_cg.close()

    # 3. FullAttnBackend (Llama) with enable_cuda_graph=True must fail fast with NotImplementedError.
    with tempfile.TemporaryDirectory(prefix="laoyao_llama_cg_ff_") as td:
        llama_dir = Path(td)
        lcfg = {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 256,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "torch_dtype": "bfloat16",
        }
        (llama_dir / "config.json").write_text(json.dumps(lcfg))
        g = torch.Generator().manual_seed(7)
        lw = {
            "model.embed_tokens.weight": torch.randn((256, 128), generator=g, dtype=torch.bfloat16) * 0.02,
            "model.norm.weight": torch.ones((128,), dtype=torch.bfloat16),
            "lm_head.weight": torch.randn((256, 128), generator=g, dtype=torch.bfloat16) * 0.02,
            "model.layers.0.input_layernorm.weight": torch.ones((128,), dtype=torch.bfloat16),
            "model.layers.0.post_attention_layernorm.weight": torch.ones((128,), dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": torch.randn((128, 128), generator=g, dtype=torch.bfloat16) * 0.02,
            "model.layers.0.self_attn.k_proj.weight": torch.randn((64, 128), generator=g, dtype=torch.bfloat16) * 0.02,
            "model.layers.0.self_attn.v_proj.weight": torch.randn((64, 128), generator=g, dtype=torch.bfloat16) * 0.02,
            "model.layers.0.self_attn.o_proj.weight": torch.randn((128, 128), generator=g, dtype=torch.bfloat16) * 0.02,
            "model.layers.0.mlp.gate_proj.weight": torch.randn((256, 128), generator=g, dtype=torch.bfloat16) * 0.02,
            "model.layers.0.mlp.up_proj.weight": torch.randn((256, 128), generator=g, dtype=torch.bfloat16) * 0.02,
            "model.layers.0.mlp.down_proj.weight": torch.randn((128, 256), generator=g, dtype=torch.bfloat16) * 0.02,
        }
        _write_safetensors(llama_dir / "model.safetensors", lw)
        r_llama = ModelRunner(
            WorkerConfig(
                model_path=str(llama_dir),
                page_size=4,
                max_reqs=8,
                max_model_len=64,
                max_blocks=16,
                enable_cuda_graph=True,
                cuda_graph_capture_sizes=(1, 2),
            ),
            output_rank=0,
        )
        try:
            spec = r_llama.probe_worker_spec()
            try:
                r_llama.init_kv(
                    KVInitPlan(
                        rank=0,
                        cache_namespace="llama_ff",
                        page_size=4,
                        pools=[LocalPoolAllocation(0, 16, PoolTier.DEVICE_HBM, spec.pools[0].bytes_per_block)],
                    )
                )
                raise AssertionError("expected NotImplementedError for FullAttnBackend CUDA Graph")
            except NotImplementedError:
                pass
        finally:
            r_llama.close()
    print("[PASS] Fail-Fast checks (disabled Graph, uncaptured bucket, unsupported FullAttnBackend)")


def _tp2_worker(rank: int, port: int, ckpt_dir: str, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    ps = init_parallel_state(rank=rank, world_size=2, dp_size=1, tp_size=2, ep_size=1)
    try:
        eager_res = _run_single_dp_scenario(Path(ckpt_dir), rank, max_model_len=64, enable_cuda_graph=False)
        cg_res = _run_single_dp_scenario(Path(ckpt_dir), rank, max_model_len=64, enable_cuda_graph=True)
        if rank == 0:
            torch.save({"eager": eager_res, "cg": cg_res}, out_path)
    finally:
        ps.destroy()


def _dp_ep_cg_worker(
    rank: int,
    port: int,
    dp_size: int,
    tp_size: int,
    ep_size: int,
    ckpt_dir: str,
    out_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    world_size = dp_size * tp_size
    ps = init_parallel_state(rank=rank, world_size=world_size, dp_size=dp_size, tp_size=tp_size, ep_size=ep_size)
    output_rank = ps.dp_rank * tp_size

    def _run_mode(enable_cg: bool) -> tuple[list[int], list[int], list[torch.Tensor]]:
        runner = _init_runner(
            Path(ckpt_dir),
            rank,
            output_rank=output_rank,
            max_model_len=64,
            enable_cuda_graph=enable_cg,
            capture_sizes=(1, 2, 4),
        )
        try:
            captured_logits: list[torch.Tensor] = []
            orig_compute = runner.model.compute_logits
            orig_replay = runner.cuda_graph_runner.replay if runner.cuda_graph_runner is not None else None
            replay_count = 0

            if runner.cuda_graph_runner is not None and orig_replay is not None:
                def _strict_replay(*args: Any, **kwargs: Any) -> torch.Tensor:
                    nonlocal replay_count
                    replay_count += 1
                    with _strict_no_sync():
                        return orig_replay(*args, **kwargs)

                runner.cuda_graph_runner.replay = _strict_replay  # type: ignore[method-assign]

            def _capturing_compute_logits(h: torch.Tensor) -> torch.Tensor:
                out = orig_compute(h)
                captured_logits.append(out.detach().cpu())
                return out

            runner.model.compute_logits = _capturing_compute_logits  # type: ignore[method-assign]

            def _gm(bs: int) -> GraphStepMeta | None:
                return GraphStepMeta(GraphMode.FULL, bs, bs) if enable_cg else None

            def _ep(bs_cg: int, eager_max_tokens: int) -> EpStepMeta:
                tok = bs_cg if enable_cg else eager_max_tokens
                return EpStepMeta(_ceil_div(tok, tp_size))

            got_toks: list[int] = []
            decode_logits: list[torch.Tensor] = []

            # Step 1: Concurrent Prefill: DP0 gets A (len=10) + A2 (len=6); DP1 gets B (len=6).
            if ps.dp_rank == 0:
                p1 = ExecutionPlan(
                    step_id=1,
                    rank=rank,
                    kind=ExecutionKind.PREFILL,
                    new_requests=[
                        NewRequestExec(
                            "A", PROMPT_A, 5, [], 0, 10, True,
                            [GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)), GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2])), GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2]))],
                        ),
                        NewRequestExec(
                            "A2", PROMPT_B, 5, [], 0, 6, True,
                            [GroupSlotDelta(0, 0, LinearStateDelta(working_slot=1)), GroupSlotDelta(1, 1, FullSlotDelta([3, 4])), GroupSlotDelta(2, 2, FullSlotDelta([3, 4]))],
                        ),
                    ],
                    ep_meta=EpStepMeta(_ceil_div(16, tp_size), is_decode=False),
                )
            else:
                p1 = ExecutionPlan(
                    step_id=1,
                    rank=rank,
                    kind=ExecutionKind.PREFILL,
                    new_requests=[
                        NewRequestExec(
                            "B", PROMPT_B, 5, [], 0, 6, True,
                            [GroupSlotDelta(0, 0, LinearStateDelta(working_slot=2)), GroupSlotDelta(1, 1, FullSlotDelta([0, 1])), GroupSlotDelta(2, 2, FullSlotDelta([0, 1]))],
                        ),
                    ],
                    ep_meta=EpStepMeta(_ceil_div(16, tp_size), is_decode=False),
                )
            out1 = runner.execute_plan(p1)
            if rank == output_rank and out1 is not None:
                for it in out1.items:
                    got_toks.extend(it.output_tokens)

            # Step 2: Asymmetric Decode: DP0 runs A(10->11) (raw_bs=1) while DP1 runs DUMMY (raw_bs=0) on bucket bs=1!
            # (When tp_size=2, bs=1 is NOT divisible by tp_size -> tests static tail padding in _forward_ep!)
            captured_logits.clear()
            if ps.dp_rank == 0:
                p2 = ExecutionPlan(
                    step_id=2, rank=rank, kind=ExecutionKind.DECODE,
                    cached_requests=[CachedRequestExec("A", 10, 11, True)],
                    graph_meta=_gm(1), ep_meta=_ep(1, 1),
                )
            else:
                p2 = ExecutionPlan(
                    step_id=2, rank=rank, kind=ExecutionKind.DUMMY,
                    graph_meta=_gm(1), ep_meta=_ep(1, 1),
                )
            out2 = runner.execute_plan(p2)
            if ps.dp_rank == 0 and rank == output_rank and out2 is not None:
                got_toks.extend(out2.items[0].output_tokens)
                decode_logits.append(captured_logits[-1].clone())

            # Step 3: Asymmetric multi-req Decode: DP0 runs [A(11->12), A2(6->7)] (raw_bs=2), DP1 runs [B(6->7)] (raw_bs=1),
            # BOTH lockstep into bucket bs=4 (DP0 has 2 pad, DP1 has 3 pad)!
            captured_logits.clear()
            if ps.dp_rank == 0:
                p3 = ExecutionPlan(
                    step_id=3, rank=rank, kind=ExecutionKind.DECODE,
                    cached_requests=[CachedRequestExec("A", 11, 12, True), CachedRequestExec("A2", 6, 7, True)],
                    graph_meta=_gm(4), ep_meta=_ep(4, 2),
                )
            else:
                p3 = ExecutionPlan(
                    step_id=3, rank=rank, kind=ExecutionKind.DECODE,
                    cached_requests=[CachedRequestExec("B", 6, 7, True)],
                    graph_meta=_gm(4), ep_meta=_ep(4, 2),
                )
            out3 = runner.execute_plan(p3)
            if rank == output_rank and out3 is not None:
                for it in out3.items:
                    got_toks.extend(it.output_tokens)
                decode_logits.append(captured_logits[-1].clone())

            # Step 4: All-Dummy lockstep inside bucket bs=2!
            assert runner.execute_plan(
                ExecutionPlan(step_id=4, rank=rank, kind=ExecutionKind.DUMMY, graph_meta=_gm(2), ep_meta=_ep(2, 1))
            ) is None

            # Step 5: Concurrent Decode crossing MLA page boundary on DP0 A(12->13) + DP1 B(7->8) in bucket bs=2.
            captured_logits.clear()
            if ps.dp_rank == 0:
                p5 = ExecutionPlan(
                    step_id=5, rank=rank, kind=ExecutionKind.DECODE,
                    cached_requests=[
                        CachedRequestExec("A", 12, 13, True, [GroupSlotDelta(1, 1, FullSlotDelta([5])), GroupSlotDelta(2, 2, FullSlotDelta([5]))]),
                        CachedRequestExec("A2", 7, 8, True),
                    ],
                    graph_meta=_gm(2), ep_meta=_ep(2, 2),
                )
            else:
                p5 = ExecutionPlan(
                    step_id=5, rank=rank, kind=ExecutionKind.DECODE,
                    cached_requests=[CachedRequestExec("B", 7, 8, True)],
                    graph_meta=_gm(2), ep_meta=_ep(2, 2),
                )
            out5 = runner.execute_plan(p5)
            if rank == output_rank and out5 is not None:
                for it in out5.items:
                    got_toks.extend(it.output_tokens)
                decode_logits.append(captured_logits[-1].clone())

            if enable_cg:
                assert replay_count == 4, f"rank {rank} expected 4 Graph replays, got {replay_count}"

            fin_ids = ["A", "A2"] if ps.dp_rank == 0 else ["B"]
            assert runner.execute_plan(
                ExecutionPlan(step_id=6, rank=rank, kind=ExecutionKind.CLEANUP, finished_request_ids=fin_ids)
            ) is None
            return got_toks, [], decode_logits
        finally:
            runner.close()

    try:
        eager_res = _run_mode(False)
        cg_res = _run_mode(True)
        if rank == output_rank:
            torch.save({"eager": eager_res, "cg": cg_res}, f"{out_path}.dp{ps.dp_rank}.pt")
    finally:
        ps.destroy()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpp-e2e-bin", type=str, default=None)
    args = parser.parse_args()

    ngpu = torch.cuda.device_count()
    assert ngpu >= 1, "test_kimi_k3_cuda_graph.py requires >= 1 CUDA GPU"

    # seed=101（与 mini_k31p_fixture 一致）保证 PROMPT_A/B 首步 top-2 logits 间隔清晰，避免 BF16 归约序翻转。
    cfg, weights = build_mini_k31p_checkpoint(seed=101)
    with tempfile.TemporaryDirectory(prefix="laoyao_k31p_cg_") as td:
        tmp = Path(td)
        ckpt_dir = tmp / "mini_k31p"
        save_mini_k31p_checkpoint(ckpt_dir, cfg, weights)

        # 1a. Single-GPU Unified DSA Decode Graph (max_model_len=64 > index_topk=8 -> covers both <=8 and >8!).
        eager_dsa = _run_single_dp_scenario(ckpt_dir, 0, max_model_len=64, enable_cuda_graph=False)
        cg_dsa = _run_single_dp_scenario(ckpt_dir, 0, max_model_len=64, enable_cuda_graph=True)
        _assert_parity("1-GPU Unified DSA Decode Graph (short+long+pad+dummy)", eager_dsa, cg_dsa)

        # 1b. Single-GPU Dense MLA Decode Graph (index_topk=64 >= max_model_len=64 -> captures dense_mla_fwd!).
        cfg_dense = json.loads(json.dumps(cfg))
        cfg_dense["text_config"]["dsa_config"]["index_topk"] = 64
        ckpt_dense = tmp / "mini_k31p_dense"
        save_mini_k31p_checkpoint(ckpt_dense, cfg_dense, weights)
        eager_dense = _run_single_dp_scenario(ckpt_dense, 0, max_model_len=64, enable_cuda_graph=False)
        cg_dense = _run_single_dp_scenario(ckpt_dense, 0, max_model_len=64, enable_cuda_graph=True)
        _assert_parity("1-GPU Dense MLA Decode Graph (max_model_len <= index_topk)", eager_dense, cg_dense)

        # 1c. Fail-fast contract tests.
        _test_fail_fast(ckpt_dir)
        torch.cuda.empty_cache()

        # 2. Multi-GPU TP=2 Full CUDA Graph.
        if ngpu >= 2:
            out_tp2 = tmp / "tp2.pt"
            mp.spawn(_tp2_worker, args=(_find_free_port(), str(ckpt_dir), str(out_tp2)), nprocs=2, join=True)
            res_tp2 = torch.load(out_tp2, weights_only=False)
            _assert_parity("TP=2 Full CUDA Graph", res_tp2["eager"], res_tp2["cg"])

            # 3. Multi-GPU DP=2 TP=1 EP=2 Full CUDA Graph (with Dummy lockstep & asymmetric padding!).
            out_dp2 = tmp / "dp2_ep2"
            mp.spawn(
                _dp_ep_cg_worker,
                args=(_find_free_port(), 2, 1, 2, str(ckpt_dir), str(out_dp2)),
                nprocs=2,
                join=True,
            )
            for dp_r in (0, 1):
                res = torch.load(f"{out_dp2}.dp{dp_r}.pt", weights_only=False)
                _assert_parity(f"DP=2 TP=1 EP=2 Full CUDA Graph (dp{dp_r})", res["eager"], res["cg"])

        # 4. Multi-GPU DP=2 TP=2 EP=4 Hybrid Full CUDA Graph (bs=1 indivisible by tp_size=2 + bs=2/4 + Dummy!).
        if ngpu >= 4:
            out_dp2_tp2 = tmp / "dp2_tp2_ep4"
            mp.spawn(
                _dp_ep_cg_worker,
                args=(_find_free_port(), 2, 2, 4, str(ckpt_dir), str(out_dp2_tp2)),
                nprocs=4,
                join=True,
            )
            for dp_r in (0, 1):
                res = torch.load(f"{out_dp2_tp2}.dp{dp_r}.pt", weights_only=False)
                _assert_parity(f"DP=2 TP=2 EP=4 Hybrid Full CUDA Graph (dp{dp_r})", res["eager"], res["cg"])

        # 5. Real C++ InstanceRuntime(enable_cuda_graph=true) + CudaGraphPlanner + EpMetaPlanner + gRPC E2E!
        if args.cpp_e2e_bin:
            base_a, _ = _runner_greedy_sequence(ckpt_dir, PROMPT_A, num_new=6)
            base_b, _ = _runner_greedy_sequence(ckpt_dir, PROMPT_B, num_new=5)
            torch.cuda.empty_cache()
            a_csv = ",".join(str(x) for x in base_a)
            b_csv = ",".join(str(x) for x in base_b)
            topos = [(1, 1, 1)]
            if ngpu >= 2:
                topos.append((2, 1, 2))
            if ngpu >= 4:
                topos.append((2, 2, 4))
            for dp_s, tp_s, ep_s in topos:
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
                    "--cuda-graph",
                    "--dp",
                    str(dp_s),
                    "--ep",
                    str(ep_s),
                ]
                subprocess.run(cmd, check=True)
                print(
                    f"[PASS] C++ InstanceRuntime(enable_cuda_graph=true) gRPC Decode+Hybrid E2E "
                    f"(DP={dp_s}, TP={tp_s}, EP={ep_s})"
                )

    print("ALL KIMI K3.1 PRO FULL CUDA GRAPH TESTS PASSED")


if __name__ == "__main__":
    main()
