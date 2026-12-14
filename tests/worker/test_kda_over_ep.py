"""Multi-GPU SM103 verification for KDA independent TP (kda_tp_size) & global state pool.

Covers:
1. Explicit kda_tp_size modes & parity vs 1-GPU baseline:
   - DP=4, TP=1, EP=4, kda_tp_size=2 (2x2 KDA-TP sub-groups nested inside EP=4, independent Lamport comm buf).
   - DP=2, TP=1, EP=2, kda_tp_size=1 (explicitly disabled cross-DP KDA).
   - DP=2, TP=1, EP=1, kda_tp_size=2 (cross-DP KDA without MoE EP).
2. Cross-DP global KDA prefix cache sharing & concurrent COW:
   - DP0 exports KDA checkpoint into global slot S; next step DP0 and DP1 concurrently restore from the same
     global slot S into disjoint working slots, matching 1-GPU full-prefill output (cos >= 0.9995).
3. Cross-DP MTP / RecoverSSM (Q=4) Verify + async _kda_stream Commit + Dummy lockstep + Prefix-hit COW
   in Eager & strict zero-sync Full CUDA Graph:
   - DP=2, TP=1, EP=2, kda_tp_size=2 (TP=1 contiguous zero-token_indx path).
   - DP=2, TP=2, EP=4, kda_tp_size=4 (TP>1 native token_indx gather/scatter path).
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import socket
import sys
import tempfile
from typing import Iterator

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
from laoyao_infer.worker.forward_context import StepBatch
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig
from mini_k31p_fixture import (
    PROMPT_A,
    PROMPT_B,
    build_mini_k31p_checkpoint,
    save_mini_k31p_checkpoint,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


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


def _init_mini_runner(
    ckpt_dir: str,
    rank: int,
    output_rank: int,
    *,
    max_reqs: int = 8,
    max_model_len: int = 128,
    enable_cg: bool = False,
    capture_sizes: tuple[int, ...] | None = None,
    spec_q: int = 1,
) -> ModelRunner:
    runner = ModelRunner(
        WorkerConfig(
            model_path=ckpt_dir,
            page_size=4,
            gpu_memory_utilization=0.85,
            max_reqs=max_reqs,
            max_model_len=max_model_len,
            max_blocks=64,
            enable_cuda_graph=enable_cg,
            cuda_graph_capture_sizes=capture_sizes,
        ),
        output_rank=output_rank,
    )
    if spec_q > 1:
        runner.decode_tokens_per_req = spec_q
        for b in runner.target_attn_backends:
            if isinstance(b, KdaBackend):
                b.configure_speculative(spec_q)
    spec = runner.probe_worker_spec()
    runner.init_kv(
        KVInitPlan(
            rank=rank,
            cache_namespace="kda_over_ep_test",
            page_size=4,
            pools=[
                LocalPoolAllocation(0, 32, PoolTier.DEVICE_HBM, spec.pools[0].bytes_per_block),
                LocalPoolAllocation(1, 64, PoolTier.DEVICE_HBM, spec.pools[1].bytes_per_block),
                LocalPoolAllocation(2, 64, PoolTier.DEVICE_HBM, spec.pools[2].bytes_per_block),
            ],
        )
    )
    return runner


# ---------------------------------------------------------------------------
# 1. Explicit kda_tp_size modes (sub-group 2x2, disabled=1, EP=1+kda_tp=2)
# ---------------------------------------------------------------------------


def _mode_worker(
    rank: int,
    port: int,
    dp_size: int,
    tp_size: int,
    ep_size: int,
    kda_tp_size: int,
    ckpt_dir: str,
    out_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    world_size = dp_size * tp_size
    ps = init_parallel_state(
        rank=rank,
        world_size=world_size,
        dp_size=dp_size,
        tp_size=tp_size,
        ep_size=ep_size,
        kda_tp_size=kda_tp_size,
    )
    output_rank = ps.dp_rank * tp_size
    runner: ModelRunner | None = None
    try:
        runner = _init_mini_runner(ckpt_dir, rank, output_rank, enable_cg=True, capture_sizes=(1, 2))
        kda_layers = [m for m in runner.model.modules() if isinstance(m, KdaAttention)]
        assert kda_layers
        for kda in kda_layers:
            assert kda.shard_size == kda_tp_size
            assert kda.cross_dp == (kda_tp_size > tp_size)
            assert kda.local_num_heads == 4 // kda_tp_size
        if kda_tp_size == tp_size:
            assert ps.kda_comm_buf is None
        elif kda_tp_size == ep_size:
            assert ps.kda_comm_buf is ps.ep_comm_buf
        else:
            assert ps.kda_comm_buf is not None and ps.kda_comm_buf is not ps.ep_comm_buf
            assert ps.kda_comm_buf.world_size == kda_tp_size

        kda_backend = next(b for b in runner.target_attn_backends if isinstance(b, KdaBackend))
        assert kda_backend.kv_shard_size() == kda_tp_size

        if runner.cuda_graph_runner is not None:
            orig_replay = runner.cuda_graph_runner.replay

            def _strict_replay(*args: object, **kwargs: object) -> torch.Tensor:
                with _strict_no_sync():
                    return orig_replay(*args, **kwargs)  # type: ignore[arg-type]

            runner.cuda_graph_runner.replay = _strict_replay  # type: ignore[method-assign]

        captured: list[torch.Tensor] = []
        orig = runner.model.compute_logits

        def _cap(h: torch.Tensor) -> torch.Tensor:
            out = orig(h)
            captured.append(out.detach().float().cpu())
            return out

        runner.model.compute_logits = _cap  # type: ignore[method-assign]

        # Step 1: DP0 prefills PROMPT_A (10 tok), DP(dp_size-1) prefills PROMPT_B (6 tok), middle DPs Dummy!
        # Assign distinct global KDA slots across all DP ranks (slot = dp_rank).
        ep_meta_pf = EpStepMeta(_ceil_div(len(PROMPT_A), tp_size), is_decode=False) if ps.lockstep_group_size > 1 else None
        if ps.dp_rank == 0:
            p1 = ExecutionPlan(
                1, rank, ExecutionKind.PREFILL,
                new_requests=[NewRequestExec(
                    "A", PROMPT_A, 4, [], 0, len(PROMPT_A), True,
                    [GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)), GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2])), GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2]))],
                )],
                ep_meta=ep_meta_pf,
            )
        elif ps.dp_rank == dp_size - 1:
            p1 = ExecutionPlan(
                1, rank, ExecutionKind.PREFILL,
                new_requests=[NewRequestExec(
                    "B", PROMPT_B, 4, [], 0, len(PROMPT_B), True,
                    [GroupSlotDelta(0, 0, LinearStateDelta(working_slot=dp_size - 1)), GroupSlotDelta(1, 1, FullSlotDelta([0, 1])), GroupSlotDelta(2, 2, FullSlotDelta([0, 1]))],
                )],
                ep_meta=ep_meta_pf,
            )
        else:
            p1 = ExecutionPlan(1, rank, ExecutionKind.DUMMY, ep_meta=ep_meta_pf)
        out1 = runner.execute_plan(p1)

        # Step 2 (Eager Decode) + Step 3 (Full CG Decode): DP0 + DP(last) active, middle DPs Dummy!
        logits_a: list[torch.Tensor] = []
        logits_b: list[torch.Tensor] = []
        if rank == output_rank and out1 is not None:
            (logits_a if ps.dp_rank == 0 else logits_b).append(captured[-1][0].clone())

        for step_id, use_cg in ((2, False), (3, True)):
            captured.clear()
            pos_a = len(PROMPT_A) + (step_id - 2)
            pos_b = len(PROMPT_B) + (step_id - 2)
            gm = GraphStepMeta(GraphMode.FULL, 1, 1) if use_cg else None
            em = EpStepMeta(1, is_decode=True) if ps.lockstep_group_size > 1 else None
            if ps.dp_rank == 0:
                p = ExecutionPlan(step_id, rank, ExecutionKind.DECODE, cached_requests=[CachedRequestExec("A", pos_a, pos_a + 1, True)], graph_meta=gm, ep_meta=em)
            elif ps.dp_rank == dp_size - 1:
                p = ExecutionPlan(step_id, rank, ExecutionKind.DECODE, cached_requests=[CachedRequestExec("B", pos_b, pos_b + 1, True)], graph_meta=gm, ep_meta=em)
            else:
                p = ExecutionPlan(step_id, rank, ExecutionKind.DUMMY, graph_meta=gm, ep_meta=em)
            out = runner.execute_plan(p)
            if rank == output_rank and out is not None:
                (logits_a if ps.dp_rank == 0 else logits_b).append(captured[-1][0].clone())

        if rank == output_rank and ps.dp_rank in (0, dp_size - 1):
            tag = "dp0" if ps.dp_rank == 0 else "dplast"
            torch.save(logits_a if ps.dp_rank == 0 else logits_b, f"{out_path}.{tag}.pt")
    finally:
        if runner is not None:
            runner.close()
        ps.destroy()


# ---------------------------------------------------------------------------
# 2. Cross-DP global KDA prefix cache sharing & concurrent COW
# ---------------------------------------------------------------------------


def _prefix_cow_worker(rank: int, port: int, ckpt_dir: str, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    ps = init_parallel_state(rank=rank, world_size=2, dp_size=2, tp_size=1, ep_size=2, kda_tp_size=2)
    runner: ModelRunner | None = None
    try:
        runner = _init_mini_runner(ckpt_dir, rank, output_rank=rank)
        captured: list[torch.Tensor] = []
        orig = runner.model.compute_logits
        runner.model.compute_logits = lambda h: (lambda o: (captured.append(o.detach().float().cpu()), o)[1])(orig(h))  # type: ignore[method-assign]

        # Shared 16-token prefix (matches checkpoint_interval=16) + 2 distinct 4-token suffixes!
        prefix = [(i * 7 + 3) % 240 + 1 for i in range(16)]
        suffix_dp0 = [11, 22, 33, 44]
        suffix_dp1 = [55, 66, 77, 88]
        full_dp0 = prefix + suffix_dp0
        full_dp1 = prefix + suffix_dp1

        # Step 1: DP0 prefills prefix (16 tok) and exports KDA checkpoint into global slot 5! DP1 is Dummy.
        if rank == 0:
            p1 = ExecutionPlan(
                1, rank, ExecutionKind.PREFILL,
                new_requests=[NewRequestExec(
                    "BASE", prefix, 2, [], 0, 16, False,
                    [
                        GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0, checkpoint_pos=16, checkpoint_slot=5)),
                        GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2, 3])),
                        GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2, 3])),
                    ],
                )],
                ep_meta=EpStepMeta(16, is_decode=False),
            )
        else:
            p1 = ExecutionPlan(1, rank, ExecutionKind.DUMMY, ep_meta=EpStepMeta(16, is_decode=False))
        runner.execute_plan(p1)

        # Step 2: Copy MLA KV pages [0..3] from DP0 to DP1 so DP1 can also resume at pos=16 cleanly (simulating
        # prefix cache already present in MLA on both DP domains while KDA snapshot slot 5 is shared globally in HBM!).
        mla_backend = runner.target_attn_backends[1]
        for l_idx in range(mla_backend.num_layers):
            buf = mla_backend.mla_caches[l_idx][1:5].contiguous()
            torch.distributed.broadcast(buf, src=0, group=ps.ep_group)
            if rank == 1:
                mla_backend.mla_caches[l_idx][1:5].copy_(buf)
            if mla_backend.idx_caches:
                ibuf = mla_backend.idx_caches[l_idx][1:5].contiguous()
                torch.distributed.broadcast(ibuf, src=0, group=ps.ep_group)
                if rank == 1:
                    mla_backend.idx_caches[l_idx][1:5].copy_(ibuf)

        # Step 3: BOTH DP0 and DP1 concurrently hit the SAME global KDA snapshot restore_from=5 into disjoint
        # working slots (6 vs 7), computing only the 4-token suffix [16, 20)!
        captured.clear()
        if rank == 0:
            p3 = ExecutionPlan(
                2, rank, ExecutionKind.PREFILL,
                new_requests=[NewRequestExec(
                    "COW_DP0", full_dp0, 2, [], 16, 20, True,
                    [
                        GroupSlotDelta(0, 0, LinearStateDelta(working_slot=6, restore_from=5)),
                        GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2, 3, 4])),
                        GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2, 3, 4])),
                    ],
                )],
                ep_meta=EpStepMeta(4, is_decode=False),
            )
        else:
            p3 = ExecutionPlan(
                2, rank, ExecutionKind.PREFILL,
                new_requests=[NewRequestExec(
                    "COW_DP1", full_dp1, 2, [], 16, 20, True,
                    [
                        GroupSlotDelta(0, 0, LinearStateDelta(working_slot=7, restore_from=5)),
                        GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2, 3, 4])),
                        GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2, 3, 4])),
                    ],
                )],
                ep_meta=EpStepMeta(4, is_decode=False),
            )
        runner.execute_plan(p3)
        torch.save(captured[-1][0].clone(), f"{out_path}.dp{rank}.pt")
    finally:
        if runner is not None:
            runner.close()
        ps.destroy()


# ---------------------------------------------------------------------------
# 3. Cross-DP MTP / RecoverSSM (Q=4) Verify + async Commit + Dummy + Full CG + COW
# ---------------------------------------------------------------------------


@torch.inference_mode()
def _mtp_worker(
    rank: int,
    port: int,
    dp_size: int,
    tp_size: int,
    ep_size: int,
    kda_tp_size: int,
    ckpt_dir: str,
    out_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    world_size = dp_size * tp_size
    ps = init_parallel_state(
        rank=rank,
        world_size=world_size,
        dp_size=dp_size,
        tp_size=tp_size,
        ep_size=ep_size,
        kda_tp_size=kda_tp_size,
    )
    output_rank = ps.dp_rank * tp_size
    q = 4
    runner: ModelRunner | None = None
    try:
        runner = _init_mini_runner(
            ckpt_dir, rank, output_rank, max_reqs=4, max_model_len=64, enable_cg=True, capture_sizes=(1, 2), spec_q=q
        )
        dev = runner.device
        kda = next(b for b in runner.target_attn_backends if isinstance(b, KdaBackend))
        kda_stream = torch.cuda.Stream(device=dev)
        ev_verify = torch.cuda.Event()
        ev_commit = torch.cuda.Event()

        # Sequence inputs for DP0 (req A, req A2) and DP1 (req B):
        # 16-token prefix + 2 speculative verify steps of Q=4 (committing 3 then 2 tokens).
        pref_a = [(i * 5 + 1) % 240 + 1 for i in range(16)]
        pref_b = [(i * 9 + 2) % 240 + 1 for i in range(16)]
        ver1_a = [31, 32, 33, 34]   # commit_len = 3
        ver2_a = [41, 42, 43, 44]   # commit_len = 2
        ver2_b = [51, 52, 53, 54]   # commit_len = 3
        ver3_b = [61, 62, 63, 64]   # commit_len = 2

        # Step 1: Prefill A on DP0 (exports snapshot slot 5) & B on DP1 (working slot 1).
        ep_pf = EpStepMeta(_ceil_div(16, tp_size), is_decode=False)
        if ps.dp_rank == 0:
            p1 = ExecutionPlan(
                1, rank, ExecutionKind.PREFILL,
                new_requests=[NewRequestExec(
                    "A", pref_a, 16, [], 0, 16, False,
                    [
                        GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0, checkpoint_pos=16, checkpoint_slot=5)),
                        GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2, 3, 4, 5, 6])),
                        GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2, 3, 4, 5, 6])),
                    ],
                )],
                ep_meta=ep_pf,
            )
        else:
            p1 = ExecutionPlan(
                1, rank, ExecutionKind.PREFILL,
                new_requests=[NewRequestExec(
                    "B", pref_b, 16, [], 0, 16, False,
                    [
                        GroupSlotDelta(0, 0, LinearStateDelta(working_slot=1)),
                        GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2, 3, 4, 5, 6])),
                        GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2, 3, 4, 5, 6])),
                    ],
                )],
                ep_meta=ep_pf,
            )
        runner.execute_plan(p1)

        # Register prefix-hit COW request "A_COW" on DP0 restoring from global snapshot 5 -> working slot 2!
        if ps.dp_rank == 0:
            slot_cow = runner.request_slots.add_request("A_COW", pref_a, max_new_tokens=16)
            kda.apply_deltas([(slot_cow, True, GroupSlotDelta(0, 0, LinearStateDelta(working_slot=2, restore_from=5)))])
            runner.target_attn_backends[1].apply_deltas_for_sub_group(
                0, [(slot_cow, True, GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2, 3, 7, 8, 9])))]
            )
            runner.target_attn_backends[1].apply_deltas_for_sub_group(
                1, [(slot_cow, True, GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2, 3, 7, 8, 9])))]
            )

        def _make_verify_batch(req_ids: list[str], tok_lists: list[list[int]], start_pos: list[int]) -> StepBatch:
            req_slots_cpu = [runner.request_slots.get_slot(rid) for rid in req_ids]
            in_ids: list[int] = []
            pos_list: list[int] = []
            for toks, sp in zip(tok_lists, start_pos):
                in_ids.extend(toks)
                pos_list.extend(range(sp, sp + q))
            bs = len(req_ids)
            return StepBatch(
                input_ids=torch.tensor(in_ids, dtype=torch.long, device=dev),
                positions=torch.tensor(pos_list, dtype=torch.int32, device=dev),
                req_slots=torch.tensor(req_slots_cpu, dtype=torch.int32, device=dev),
                cu_seqlens_q=torch.arange(0, (bs + 1) * q, q, dtype=torch.int32, device=dev),
                seq_lens=torch.tensor([sp + q for sp in start_pos], dtype=torch.int32, device=dev),
                logits_indices=torch.empty((0,), dtype=torch.long, device=dev),
                q_lens_cpu=[q] * bs,
                seq_lens_cpu=[sp + q for sp in start_pos],
                req_slots_cpu=req_slots_cpu,
                is_decode=True,
                q_per_req=q,
            )

        def _async_commit(req_slots: torch.Tensor | None, seq_before: torch.Tensor | None, commit_lens: torch.Tensor | None) -> None:
            ev_verify.record(torch.cuda.current_stream(dev))
            with torch.cuda.stream(kda_stream):
                kda_stream.wait_event(ev_verify)
                if req_slots is None:
                    kda.commit_verify_dummy()
                else:
                    assert seq_before is not None and commit_lens is not None
                    kda.commit_verify(req_slots, seq_before, commit_lens)
                ev_commit.record(kda_stream)
            torch.cuda.current_stream(dev).wait_event(ev_commit)

        results: dict[str, torch.Tensor] = {}

        # Step 2 (Eager MTP Verify + COW + Dummy on DP1): DP0 runs A_COW(restore_from=5->2) [16..20), DP1 is Dummy!
        ep_v1 = EpStepMeta(_ceil_div(q, tp_size), is_decode=True)
        if ps.dp_rank == 0:
            b1 = _make_verify_batch(["A_COW"], [ver1_a], [16])
            h1 = runner._run_forward(b1, ep_meta=ep_v1, is_dummy=False)
            if rank == output_rank:
                results["v1_a_cow"] = runner.model.compute_logits(h1).detach().float().cpu()
            else:
                _ = runner.model.compute_logits(h1)
            _async_commit(b1.req_slots, torch.tensor([16], dtype=torch.int32, device=dev), torch.tensor([3], dtype=torch.int32, device=dev))
        else:
            _ = runner._run_forward(runner._dummy_batch, ep_meta=ep_v1, is_dummy=True)
            _async_commit(None, None, None)

        # Step 3 (Full CUDA Graph MTP Verify, strict zero-sync, bucket bs=2):
        # DP0 runs [A(16..20), A_COW(19..23)] (raw_bs=2), DP1 runs [B(16..20)] (raw_bs=1)!
        assert runner.cuda_graph_runner is not None
        ep_v2 = EpStepMeta(_ceil_div(2 * q, tp_size), is_decode=True)
        if ps.dp_rank == 0:
            b2 = _make_verify_batch(["A", "A_COW"], [ver1_a, ver2_a], [16, 19])
            with _strict_no_sync():
                h2 = runner.cuda_graph_runner.replay(2, 2, b2, ep_meta=ep_v2)
            l2 = runner.model.compute_logits(h2)
            if rank == output_rank:
                results["v2_a"] = l2[:q].detach().float().cpu()
                results["v2_a_cow"] = l2[q:].detach().float().cpu()
            _async_commit(
                b2.req_slots,
                torch.tensor([16, 19], dtype=torch.int32, device=dev),
                torch.tensor([3, 2], dtype=torch.int32, device=dev),
            )
        else:
            b2 = _make_verify_batch(["B"], [ver2_b], [16])
            with _strict_no_sync():
                h2 = runner.cuda_graph_runner.replay(2, 1, b2, ep_meta=ep_v2)
            l2 = runner.model.compute_logits(h2)
            if rank == output_rank:
                results["v2_b"] = l2.detach().float().cpu()
            _async_commit(
                b2.req_slots,
                torch.tensor([16], dtype=torch.int32, device=dev),
                torch.tensor([3], dtype=torch.int32, device=dev),
            )

        # Step 4 (Full CUDA Graph MTP Verify, bucket bs=1, DP0 Dummy + DP1 active B(19..23)):
        ep_v3 = EpStepMeta(_ceil_div(q, tp_size), is_decode=True)
        if ps.dp_rank == 0:
            with _strict_no_sync():
                _ = runner.cuda_graph_runner.replay(1, 0, None, ep_meta=ep_v3)
            _async_commit(None, None, None)
        else:
            b3 = _make_verify_batch(["B"], [ver3_b], [19])
            with _strict_no_sync():
                h3 = runner.cuda_graph_runner.replay(1, 1, b3, ep_meta=ep_v3)
            l3 = runner.model.compute_logits(h3)
            if rank == output_rank:
                results["v3_b"] = l3.detach().float().cpu()
            _async_commit(
                b3.req_slots,
                torch.tensor([19], dtype=torch.int32, device=dev),
                torch.tensor([2], dtype=torch.int32, device=dev),
            )

        if rank == output_rank:
            torch.save(results, f"{out_path}.dp{ps.dp_rank}.pt")
    finally:
        if runner is not None:
            runner.close()
        ps.destroy()


def _single_gpu_prefill_logits(ckpt_dir: str, tokens: list[int]) -> torch.Tensor:
    ps = init_parallel_state(rank=0, world_size=1)
    runner = _init_mini_runner(ckpt_dir, 0, 0)
    try:
        captured: list[torch.Tensor] = []
        orig = runner.model.compute_logits
        runner.model.compute_logits = lambda h: (lambda o: (captured.append(o.detach().float().cpu()), o)[1])(orig(h))  # type: ignore[method-assign]
        n = len(tokens)
        n_pages = _ceil_div(n, 4)
        p = ExecutionPlan(
            1, 0, ExecutionKind.PREFILL,
            new_requests=[NewRequestExec(
                "REF", tokens, 2, [], 0, n, True,
                [GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)), GroupSlotDelta(1, 1, FullSlotDelta(list(range(n_pages)))), GroupSlotDelta(2, 2, FullSlotDelta(list(range(n_pages))))],
            )],
        )
        runner.execute_plan(p)
        return captured[-1][0].clone()
    finally:
        runner.close()
        ps.destroy()


def _single_gpu_seq_logits(ckpt_dir: str, prompt: list[int], n_decode: int = 2) -> list[torch.Tensor]:
    ps = init_parallel_state(rank=0, world_size=1)
    runner = _init_mini_runner(ckpt_dir, 0, 0)
    try:
        captured: list[torch.Tensor] = []
        orig = runner.model.compute_logits
        runner.model.compute_logits = lambda h: (lambda o: (captured.append(o.detach().float().cpu()), o)[1])(orig(h))  # type: ignore[method-assign]
        out_logits: list[torch.Tensor] = []
        p1 = ExecutionPlan(
            1, 0, ExecutionKind.PREFILL,
            new_requests=[NewRequestExec(
                "REF", prompt, n_decode + 1, [], 0, len(prompt), True,
                [GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)), GroupSlotDelta(1, 1, FullSlotDelta(list(range(_ceil_div(len(prompt) + n_decode, 4))))), GroupSlotDelta(2, 2, FullSlotDelta(list(range(_ceil_div(len(prompt) + n_decode, 4)))))],
            )],
        )
        runner.execute_plan(p1)
        out_logits.append(captured[-1][0].clone())
        for s in range(n_decode):
            captured.clear()
            pos = len(prompt) + s
            runner.execute_plan(ExecutionPlan(s + 2, 0, ExecutionKind.DECODE, cached_requests=[CachedRequestExec("REF", pos, pos + 1, True)]))
            out_logits.append(captured[-1][0].clone())
        return out_logits
    finally:
        runner.close()
        ps.destroy()


def _single_gpu_mtp_baseline(ckpt_dir: str) -> dict[str, torch.Tensor]:
    """Run identical MTP verify+commit trajectories on 1 GPU as ground truth for cross-DP MTP parity."""
    ps = init_parallel_state(rank=0, world_size=1)
    q = 4
    runner = _init_mini_runner(ckpt_dir, 0, 0, max_reqs=4, max_model_len=64, spec_q=q)
    try:
        dev = runner.device
        kda = next(b for b in runner.target_attn_backends if isinstance(b, KdaBackend))
        pref_a = [(i * 5 + 1) % 240 + 1 for i in range(16)]
        pref_b = [(i * 9 + 2) % 240 + 1 for i in range(16)]
        ver1_a, ver2_a = [31, 32, 33, 34], [41, 42, 43, 44]
        ver2_b, ver3_b = [51, 52, 53, 54], [61, 62, 63, 64]

        runner.execute_plan(
            ExecutionPlan(
                1, 0, ExecutionKind.PREFILL,
                new_requests=[
                    NewRequestExec("A", pref_a, 16, [], 0, 16, False, [GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)), GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2, 3, 4, 5, 6])), GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2, 3, 4, 5, 6]))]),
                    NewRequestExec("B", pref_b, 16, [], 0, 16, False, [GroupSlotDelta(0, 0, LinearStateDelta(working_slot=1)), GroupSlotDelta(1, 1, FullSlotDelta([7, 8, 9, 10, 11, 12, 13])), GroupSlotDelta(2, 2, FullSlotDelta([7, 8, 9, 10, 11, 12, 13]))]),
                ],
            )
        )

        def _verify_one(rid: str, toks: list[int], sp: int, commit_len: int) -> torch.Tensor:
            sl = runner.request_slots.get_slot(rid)
            b = StepBatch(
                input_ids=torch.tensor(toks, dtype=torch.long, device=dev),
                positions=torch.arange(sp, sp + q, dtype=torch.int32, device=dev),
                req_slots=torch.tensor([sl], dtype=torch.int32, device=dev),
                cu_seqlens_q=torch.tensor([0, q], dtype=torch.int32, device=dev),
                seq_lens=torch.tensor([sp + q], dtype=torch.int32, device=dev),
                logits_indices=torch.empty((0,), dtype=torch.long, device=dev),
                q_lens_cpu=[q],
                seq_lens_cpu=[sp + q],
                req_slots_cpu=[sl],
                is_decode=True,
                q_per_req=q,
            )
            h = runner._run_forward(b)
            lg = runner.model.compute_logits(h).detach().float().cpu()
            kda.commit_verify(b.req_slots, torch.tensor([sp], dtype=torch.int32, device=dev), torch.tensor([commit_len], dtype=torch.int32, device=dev))
            return lg

        return {
            "v1_a": _verify_one("A", ver1_a, 16, 3),
            "v2_a_next": _verify_one("A", ver2_a, 19, 2),
            "v2_b": _verify_one("B", ver2_b, 16, 3),
            "v3_b": _verify_one("B", ver3_b, 19, 2),
        }
    finally:
        runner.close()
        ps.destroy()


@torch.inference_mode()
def main() -> None:
    ngpu = torch.cuda.device_count()
    assert ngpu >= 4, f"test_kda_over_ep.py requires >= 4 GPUs (got {ngpu})"

    cfg, weights = build_mini_k31p_checkpoint(seed=137)
    cfg["text_config"]["dsa_config"]["index_topk"] = 32  # Avoid discrete top-8 random ties on Layer-3 DSA so parity checks stay razor-tight.
    with tempfile.TemporaryDirectory(prefix="laoyao_kda_over_ep_") as td:
        tmp = Path(td)
        ckpt_dir = str(tmp / "mini_k31p")
        save_mini_k31p_checkpoint(Path(ckpt_dir), cfg, weights)

        # 1-GPU ground truth for mode checks.
        ref_a = _single_gpu_seq_logits(ckpt_dir, PROMPT_A, n_decode=2)
        ref_b = _single_gpu_seq_logits(ckpt_dir, PROMPT_B, n_decode=2)
        torch.cuda.empty_cache()

        # 1a. DP=4, TP=1, EP=4, kda_tp_size=2 (2x2 KDA-TP sub-groups nested inside EP=4)
        # 1b. DP=2, TP=1, EP=2, kda_tp_size=1 (explicitly disabled cross-DP KDA)
        # 1c. DP=2, TP=1, EP=1, kda_tp_size=2 (cross-DP KDA without MoE EP)
        for label, dp, tp, ep, kda_tp in (
            ("DP=4 TP=1 EP=4 kda_tp=2 (2x2 sub-group)", 4, 1, 4, 2),
            ("DP=2 TP=1 EP=2 kda_tp=1 (disabled)", 2, 1, 2, 1),
            ("DP=2 TP=1 EP=1 kda_tp=2 (no MoE EP)", 2, 1, 1, 2),
        ):
            outp = tmp / f"mode_{dp}_{tp}_{ep}_{kda_tp}"
            mp.spawn(_mode_worker, args=(_find_free_port(), dp, tp, ep, kda_tp, ckpt_dir, str(outp)), nprocs=dp * tp, join=True)
            got_a = torch.load(f"{outp}.dp0.pt", weights_only=False)
            got_b = torch.load(f"{outp}.dplast.pt", weights_only=False)
            cos_a = [float(F.cosine_similarity(g, r, dim=0)) for g, r in zip(got_a, ref_a)]
            cos_b = [float(F.cosine_similarity(g, r, dim=0)) for g, r in zip(got_b, ref_b)]
            assert min(cos_a) > 0.998 and min(cos_b) > 0.998, f"{label} parity low: A={cos_a}, B={cos_b}"
            print(f"[PASS] {label}: min_cos_A={min(cos_a):.6f}, min_cos_B={min(cos_b):.6f}")

        # 2. Cross-DP global KDA prefix cache sharing & concurrent COW (DP0 & DP1 both hit slot 5).
        prefix = [(i * 7 + 3) % 240 + 1 for i in range(16)]
        ref_cow0 = _single_gpu_prefill_logits(ckpt_dir, prefix + [11, 22, 33, 44])
        ref_cow1 = _single_gpu_prefill_logits(ckpt_dir, prefix + [55, 66, 77, 88])
        out_cow = tmp / "cow"
        mp.spawn(_prefix_cow_worker, args=(_find_free_port(), ckpt_dir, str(out_cow)), nprocs=2, join=True)
        got_cow0 = torch.load(f"{out_cow}.dp0.pt", weights_only=False)
        got_cow1 = torch.load(f"{out_cow}.dp1.pt", weights_only=False)
        cos_cow0 = float(F.cosine_similarity(got_cow0, ref_cow0, dim=0))
        cos_cow1 = float(F.cosine_similarity(got_cow1, ref_cow1, dim=0))
        assert cos_cow0 > 0.995 and cos_cow1 > 0.995, f"Cross-DP COW mismatch: dp0={cos_cow0}, dp1={cos_cow1}"
        print(f"[PASS] Cross-DP global KDA prefix COW: dp0_cos={cos_cow0:.6f}, dp1_cos={cos_cow1:.6f}")

        # 3. Cross-DP MTP / RecoverSSM (Q=4) Verify + async Commit + Dummy + Full CG + COW!
        mtp_ref = _single_gpu_mtp_baseline(ckpt_dir)
        for label, dp, tp, ep, kda_tp in (
            ("MTP Q=4 DP=2 TP=1 EP=2 kda_tp=2 (contiguous + Full CG + COW + Dummy)", 2, 1, 2, 2),
            ("MTP Q=4 DP=2 TP=2 EP=4 kda_tp=4 (token_indx + Full CG + COW + Dummy)", 2, 2, 4, 4),
        ):
            out_mtp = tmp / f"mtp_{dp}_{tp}_{ep}_{kda_tp}"
            mp.spawn(_mtp_worker, args=(_find_free_port(), dp, tp, ep, kda_tp, ckpt_dir, str(out_mtp)), nprocs=dp * tp, join=True)
            r0 = torch.load(f"{out_mtp}.dp0.pt", weights_only=False)
            r1 = torch.load(f"{out_mtp}.dp1.pt", weights_only=False)
            checks = {
                "v1_a_cow": (r0["v1_a_cow"], mtp_ref["v1_a"]),
                "v2_a": (r0["v2_a"], mtp_ref["v1_a"]),
                "v2_a_cow": (r0["v2_a_cow"], mtp_ref["v2_a_next"]),
                "v2_b": (r1["v2_b"], mtp_ref["v2_b"]),
                "v3_b": (r1["v3_b"], mtp_ref["v3_b"]),
            }
            cos_map = {k: float(F.cosine_similarity(g.reshape(-1), r.reshape(-1), dim=0)) for k, (g, r) in checks.items()}
            assert min(cos_map.values()) > 0.995, f"{label} MTP parity low: {cos_map}"
            print(f"[PASS] {label}: min_cos={min(cos_map.values()):.6f} ({cos_map})")

    print("ALL KDA-OVER-EP TESTS PASSED")


if __name__ == "__main__":
    main()
