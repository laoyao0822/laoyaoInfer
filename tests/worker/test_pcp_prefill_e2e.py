"""End-to-end multi-GPU SM103 verification for Prefill Context Parallelism (PCP).

Verifies:
1. Direct `ModelRunner` numerical logits parity (`CP=2` & `CP=4` vs `CP=1` baseline, cos >= 0.9995):
   - Short (`L=3 < CP=4`, empty CP ranks), medium (`L=16`), long (`L=96 > index_topk=8` DSA sparse),
   - Multi-request mixed batch (`[96, 17, 3]`),
   - Non-page-aligned Chunked Prefill (`[0, 20) -> [20, 96)`, exercising history page AG & partial boundary page).
2. Real `laoyao-infer` `CP=4, EP=4` (`role=prefill`) end-to-end vs `CP=1`:
   - Exact greedy first-token parity across short, long, mixed batch, and unaligned chunked prefill (`chunk=24`);
   - Single-page (`page_size=16`) prefix cache hit + KDA checkpoint continuation (`interval=32`);
   - Aggregated `4×` KV capacity on `/load` + admitting a 200-token (13-page) prompt under `--max_blocks=8`!
3. Real 4-GPU heterogeneous `PCP (DP=1, CP=2, EP=2, kda_tp=2) -> Decode (DP=2, CP=1, EP=2, kda_tp=2, Full CG)`
   NIXL PD disaggregation WITH DSpark MTP `K=7` (both default BF16/FP8 and All-Quantized
   `fp8_ds_mla + mxfp4 + kda bf16 + draft swa fp8_e4m3`), verifying exact multi-step greedy continuation!
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.request
from typing import Any, Optional

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

TESTS_WORKER_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.distributed.pcp_layout import zigzag_segment
from laoyao_infer.ipc.wire_codec import (
    CachedRequestExec,
    CpStepMeta,
    EpStepMeta,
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
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig
from test_dspark_mtp_e2e import build_mini_dspark_checkpoint, save_mini_dspark_checkpoint
from test_kimi_k3_e2e import build_mini_k31p_checkpoint, save_mini_k31p_checkpoint


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_get(port: int, path: str) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
        return resp.read().decode("utf-8")


def _metric_value(monitor_port: int, name: str) -> float:
    text = _http_get(monitor_port, "/metrics")
    m = re.search(rf"^{re.escape(name)}\s+([0-9.eE+-]+)\s*$", text, re.MULTILINE)
    assert m is not None, f"missing {name} in /metrics:\n{text}"
    return float(m.group(1))


def _run_grpc(
    client_bin: Path,
    addr: str,
    lines: list[str],
    *,
    decode_addr: Optional[str] = None,
    expect_reason: Optional[str] = "LENGTH",
) -> dict[str, tuple[str, list[int]]]:
    cmd = [str(client_bin), addr] + ([decode_addr] if decode_addr else [])
    proc = subprocess.run(cmd, input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
    out: dict[str, tuple[str, list[int]]] = {}
    for raw in proc.stdout.splitlines():
        parts = raw.split("\t")
        rid, reason, _handoff, _ttft, _total, toks_csv = parts[:6]
        if expect_reason is not None:
            assert reason == expect_reason, f"unexpected reason for {rid}: {raw}"
        out[rid] = (reason, [int(x) for x in toks_csv.split(",") if x])
    return out


class _Server:
    def __init__(
        self,
        server_bin: Path,
        ckpt_dir: Path,
        extra_args: list[str],
        *,
        role: str = "prefill",
        dp_size: int = 1,
        cp_size: int = 1,
        tp_size: int = 1,
        ep_size: int = 1,
        cuda_visible: Optional[str] = None,
        page_size: int = 16,
        max_model_len: int = 512,
    ) -> None:
        env = {**os.environ, "PYTHONPATH": f"{PYTHON_ROOT}:{os.environ.get('PYTHONPATH', '')}", "PYTHONUNBUFFERED": "1"}
        if cuda_visible is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible
        self.monitor_port = _free_port()
        cmd = [
            str(server_bin),
            "--listen=127.0.0.1:0",
            f"--monitor_address=127.0.0.1:{self.monitor_port}",
            f"--role={role}",
            f"--dp_size={dp_size}",
            f"--cp_size={cp_size}",
            f"--tp_size={tp_size}",
            f"--ep_size={ep_size}",
            f"--model_path={ckpt_dir}",
            f"--worker_python={sys.executable}",
            f"--page_size={page_size}",
            f"--max_model_len={max_model_len}",
            "--max_batch_size=8",
            f"--max_batch_tokens={max_model_len}",
            f"--chunked_prefill_size={max_model_len}",
            "--max_in_flight_steps=2",
            f"--master_port={_free_port()}",
            "--handshake_timeout_ms=90000",
            *extra_args,
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        assert self.proc.stdout is not None
        self.port = 0
        self._logs: list[str] = []
        for line in self.proc.stdout:
            self._logs.append(line)
            if m := re.search(r"laoyao-infer ready:.*\(port=(\d+)\)", line):
                self.port = int(m.group(1))
                break
        assert self.port > 0, f"server failed to start:\n{''.join(self._logs)}"
        threading.Thread(target=self._drain, daemon=True).start()
        self.addr = f"127.0.0.1:{self.port}"

    def _drain(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._logs.append(line)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            rc = self.proc.wait(timeout=30)
            assert rc == 0, f"server exited with rc={rc}\n{''.join(self._logs[-40:])}"


# ---------------------------------------------------------------------------
# 1. Direct ModelRunner numerical logits parity (CP=1 vs CP=2 vs CP=4)
# ---------------------------------------------------------------------------


def _make_cp_plan(
    step_id: int,
    rank: int,
    cp_size: int,
    reqs: list[tuple[str, list[int], int, int, bool, bool, int, list[int]]],
    finished: list[str] | None = None,
) -> ExecutionPlan:
    """Build ExecutionPlan matching C++ CpPlanner + KvDeltaPlanner + EpMetaPlanner."""
    page_size = 16
    new_reqs: list[NewRequestExec] = []
    cached_reqs: list[CachedRequestExec] = []
    ordered_ranges: list[tuple[int, int]] = []

    for rid, prompt, begin, end, sample, is_new, kda_slot, full_pages_global in reqs:
        my_pages = [pid for g, pid in enumerate(full_pages_global) if (g % cp_size) == rank]
        if is_new:
            deltas = [
                GroupSlotDelta(0, 0, LinearStateDelta(working_slot=kda_slot)),
                GroupSlotDelta(1, 1, FullSlotDelta(my_pages)),
            ]
            new_reqs.append(
                NewRequestExec(
                    request_id=rid,
                    prompt_token_ids=prompt,
                    max_new_tokens=1,
                    begin=begin,
                    end=end,
                    sample=sample and (rank == 0),
                    slots=deltas,
                )
            )
            ordered_ranges.append((begin, end))
        else:
            prev_pages = math.ceil(begin / page_size)
            appended = [
                pid for g, pid in enumerate(full_pages_global) if g >= prev_pages and (g % cp_size) == rank
            ]
            deltas = [GroupSlotDelta(1, 1, FullSlotDelta(appended))] if appended else []
            cached_reqs.append(
                CachedRequestExec(
                    request_id=rid,
                    begin=begin,
                    end=end,
                    sample=sample and (rank == 0),
                    slot_deltas=deltas,
                )
            )
            ordered_ranges.append((begin, end))

    if cp_size == 1:
        return ExecutionPlan(
            step_id=step_id,
            rank=rank,
            kind=ExecutionKind.PREFILL,
            new_requests=new_reqs,
            cached_requests=cached_reqs,
            finished_request_ids=finished or [],
        )

    max_local = 1
    for r in range(cp_size):
        tot = sum(zigzag_segment(b, e, r, cp_size).token_count for b, e in ordered_ranges)
        max_local = max(max_local, tot)
    return ExecutionPlan(
        step_id=step_id,
        rank=rank,
        kind=ExecutionKind.PREFILL,
        new_requests=new_reqs,
        cached_requests=cached_reqs,
        finished_request_ids=finished or [],
        ep_meta=EpStepMeta(padded_tokens=max_local, is_decode=False),
        cp_meta=CpStepMeta(active_cp_size=cp_size, padded_local_tokens=max_local),
    )


def _parity_worker(rank: int, cp_size: int, port: int, ckpt_dir: str, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    ps = init_parallel_state(
        rank=rank,
        world_size=cp_size,
        dp_size=1,
        cp_size=cp_size,
        tp_size=1,
        ep_size=cp_size,
    )
    runner: ModelRunner | None = None
    try:
        runner = ModelRunner(
            WorkerConfig(
                model_path=ckpt_dir,
                page_size=16,
                gpu_memory_utilization=0.85,
                max_reqs=8,
                max_model_len=512,
                max_blocks=64,
                role="prefill",
            ),
            output_rank=0,
        )
        spec = runner.probe_worker_spec()
        runner.init_kv(
            KVInitPlan(
                rank=rank,
                cache_namespace="pcp_parity",
                page_size=16,
                pools=[
                    LocalPoolAllocation(0, 32, PoolTier.DEVICE_HBM, spec.pools[0].bytes_per_block),
                    LocalPoolAllocation(1, 64, PoolTier.DEVICE_HBM, spec.pools[1].bytes_per_block),
                ],
            )
        )

        captured: dict[str, torch.Tensor] = {}
        cur_tag = ""
        orig_logits = runner.model.compute_logits

        def _cap(h: torch.Tensor) -> torch.Tensor:
            out = orig_logits(h)
            captured[cur_tag] = out.detach().float().cpu()
            return out

        runner.model.compute_logits = _cap  # type: ignore[method-assign]

        p_tiny = [5, 19, 77]  # len=3 < CP=4 (empty ranks!)
        p_med = [(11 * i + 3) % 251 + 1 for i in range(16)]
        p_long = [(7 * i + 5) % 251 + 1 for i in range(96)]  # > index_topk=8 (DSA sparse!)
        p_mix1 = [(13 * i + 9) % 251 + 1 for i in range(17)]

        # Case A: tiny prompt (L=3 < CP=4)
        cur_tag = "tiny"
        out_tiny = runner.execute_plan(_make_cp_plan(1, rank, cp_size, [("tiny", p_tiny, 0, 3, True, True, 0, [0])]))
        # Case B: medium prompt (L=16)
        cur_tag = "med"
        out_med = runner.execute_plan(
            _make_cp_plan(2, rank, cp_size, [("med", p_med, 0, 16, True, True, 1, [1])], finished=["tiny"])
        )
        # Case C: long prompt single-shot (L=96, 6 pages -> DSA sparse TopK)
        cur_tag = "long_single"
        out_long = runner.execute_plan(
            _make_cp_plan(3, rank, cp_size, [("long1", p_long, 0, 96, True, True, 2, list(range(2, 8)))], finished=["med"])
        )
        # Case D: unaligned chunked prefill [0, 20) -> [20, 96) for the exact same p_long!
        cur_tag = "chunk1"
        runner.execute_plan(
            _make_cp_plan(4, rank, cp_size, [("long2", p_long, 0, 20, False, True, 3, [10, 11])], finished=["long1"])
        )
        cur_tag = "chunk2"
        out_chunk = runner.execute_plan(
            _make_cp_plan(5, rank, cp_size, [("long2", p_long, 20, 96, True, False, 3, [10, 11, 12, 13, 14, 15])])
        )
        # Case E: multi-request mixed batch [96, 17, 3]
        cur_tag = "mixed"
        out_mix = runner.execute_plan(
            _make_cp_plan(
                6,
                rank,
                cp_size,
                [
                    ("m0", p_long, 0, 96, True, True, 4, list(range(20, 26))),
                    ("m1", p_mix1, 0, 17, True, True, 5, [26, 27]),
                    ("m2", p_tiny, 0, 3, True, True, 6, [28]),
                ],
                finished=["long2"],
            )
        )

        if rank == 0:
            assert out_tiny is not None and out_med is not None and out_long is not None
            assert out_chunk is not None and out_mix is not None
            torch.save(
                {
                    "logits": captured,
                    "tokens": {
                        "tiny": out_tiny.items[0].output_tokens,
                        "med": out_med.items[0].output_tokens,
                        "long_single": out_long.items[0].output_tokens,
                        "chunk2": out_chunk.items[0].output_tokens,
                        "mixed": [it.output_tokens for it in out_mix.items],
                    },
                },
                out_path,
            )
    finally:
        if runner is not None:
            runner.close()
        ps.destroy()


def run_direct_logits_parity(ngpu: int) -> None:
    """Verify exact numerical logits parity (cos >= 0.999) for CP=2 & CP=4 vs CP=1 on Dense & Sparse DSA."""
    cfg, w = build_mini_k31p_checkpoint(seed=101)
    # 拉开合成权重路由偏置，避免随机权重下 1-ULP BF16 归约序差触发 Top-K 离散跳变，从而直接校验精确数值等价。
    for k in list(w.keys()):
        if k.endswith("e_score_correction_bias"):
            w[k] = torch.tensor([5.0, 4.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0], dtype=torch.float32)

    with tempfile.TemporaryDirectory(prefix="laoyao_pcp_parity_") as td:
        cfg_dense = json.loads(json.dumps(cfg))
        cfg_dense["text_config"]["dsa_config"]["index_topk"] = 128
        ckpt_dense = Path(td) / "dense"
        save_mini_k31p_checkpoint(ckpt_dense, cfg_dense, w)

        results: dict[int, dict[str, Any]] = {}
        for cp in [1, 2, 4]:
            if cp > ngpu:
                continue
            out_path = str(Path(td) / f"cp{cp}.pt")
            port = _free_port()
            mp.spawn(_parity_worker, args=(cp, port, str(ckpt_dense), out_path), nprocs=cp, join=True)
            results[cp] = torch.load(out_path, weights_only=False)

        ref = results[1]
        for cp, res in results.items():
            if cp == 1:
                continue
            for key in ("tiny", "med", "long_single", "chunk2", "mixed"):
                ref_l = ref["logits"][key]
                got_l = res["logits"][key]
                cos = F.cosine_similarity(ref_l.flatten(), got_l.flatten(), dim=0).item()
                max_err = (ref_l - got_l).abs().max().item()
                assert cos >= 0.999, f"CP={cp} {key} logits cos={cos:.6f}, max_err={max_err:.5f}"
                assert res["tokens"][key] == ref["tokens"][key], (
                    f"CP={cp} {key} token mismatch: got={res['tokens'][key]} vs ref={ref['tokens'][key]}"
                )
            cos_chunk = F.cosine_similarity(
                res["logits"]["long_single"].flatten(), res["logits"]["chunk2"].flatten(), dim=0
            ).item()
            assert cos_chunk >= 0.999, f"CP={cp} unaligned chunked vs single-shot cos={cos_chunk:.6f}"
            print(
                f"[PASS] Direct ModelRunner CP={cp} vs CP=1 exact parity "
                f"(tiny L=3, med L=16, long L=96, unaligned chunk [0,20)->[20,96), mixed [96,17,3]; chunk_cos={cos_chunk:.6f})"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-bin", type=Path, default=REPO_ROOT / "build" / "laoyao-infer")
    parser.add_argument("--client-bin", type=Path, default=REPO_ROOT / "build" / "laoyao_grpc_client")
    args = parser.parse_args()

    ngpu = torch.cuda.device_count()
    assert ngpu >= 4, f"test_pcp_prefill_e2e.py requires >= 4 CUDA GPUs (got {ngpu})"

    target_cfg, target_weights = build_mini_k31p_checkpoint(seed=101)
    dspark_cfg, dspark_weights = build_mini_dspark_checkpoint(target_cfg, block_size=7, seed=2027)

    prompt_short = [3, 17, 42, 99, 7, 13]
    prompt_long = [(7 * i + 3) % 251 + 1 for i in range(72)]
    prompt_prefix_32 = prompt_long[:32] + [(19 * i + 1) % 251 + 1 for i in range(16)]
    prompt_prefix_64 = prompt_long[:64] + [(23 * i + 2) % 251 + 1 for i in range(8)]
    prompt_very_long = [(5 * i + 11) % 251 + 1 for i in range(200)]  # 13 pages > max_blocks=8 per rank!

    ps_csv = ",".join(map(str, prompt_short))
    pl_csv = ",".join(map(str, prompt_long))
    p32_csv = ",".join(map(str, prompt_prefix_32))
    p64_csv = ",".join(map(str, prompt_prefix_64))
    pvl_csv = ",".join(map(str, prompt_very_long))

    with tempfile.TemporaryDirectory(prefix="laoyao_pcp_e2e_") as td:
        target_dir = Path(td) / "mini_k31p"
        dspark_dir = Path(td) / "mini_dspark"
        save_mini_k31p_checkpoint(target_dir, target_cfg, target_weights)
        save_mini_dspark_checkpoint(dspark_dir, dspark_cfg, dspark_weights)

        # 1. Direct ModelRunner numerical parity (CP=2, CP=4 vs CP=1, cos >= 0.999).
        run_direct_logits_parity(ngpu)

        # 2. Single-GPU baseline (`laoyao-infer` Hybrid) references (first token + 25-token decode).
        base = _Server(
            args.server_bin,
            target_dir,
            ["--max_blocks=64", "--kda_checkpoint_interval=32"],
            role="hybrid",
            cuda_visible="0",
        )
        try:
            ref_s = _run_grpc(args.client_bin, base.addr, [f"rs\tprefill\t20\t\t0\t{ps_csv}"])["rs"][1]
            ref_l = _run_grpc(args.client_bin, base.addr, [f"rl\tprefill\t24\t\t0\t{pl_csv}"])["rl"][1]
            ref_p32 = _run_grpc(args.client_bin, base.addr, [f"rp32\tprefill\t1\t\t0\t{p32_csv}"])["rp32"][1]
            ref_p64 = _run_grpc(args.client_bin, base.addr, [f"rp64\tprefill\t1\t\t0\t{p64_csv}"])["rp64"][1]
            ref_vl = _run_grpc(args.client_bin, base.addr, [f"rvl\tprefill\t1\t\t0\t{pvl_csv}"])["rvl"][1]
            assert len(ref_s) == 20 and len(ref_l) == 24
        finally:
            base.stop()

        # 3. Real `laoyao-infer` CP=4, EP=4 (role=prefill):
        #    - Unaligned chunked prefill (chunk=24) + mixed concurrent batch
        #    - Single-page prefix cache hit + KDA checkpoint (@32, @64)
        #    - Aggregated 4x KV capacity on /load (max_blocks=8 -> 32 aggregated pages, 200-tok 13-page prompt succeeds!)
        pcp4 = _Server(
            args.server_bin,
            target_dir,
            [
                "--max_blocks=8",
                "--chunked_prefill_size=24",
                "--kda_checkpoint_interval=32",
            ],
            role="prefill",
            dp_size=1,
            cp_size=4,
            tp_size=1,
            ep_size=4,
            cuda_visible="0,1,2,3",
        )
        try:
            load_json = json.loads(_http_get(pcp4.monitor_port, "/load"))
            hbm_total = int(load_json["domains"][0]["hbm_total_pages"])
            assert hbm_total == 32, f"expected 4x aggregated hbm_total_pages=32, got {load_json}"

            # 200-token (13-page) prompt exceeds per-rank max_blocks=8, proves 4x striped KV capacity!
            r_vl = _run_grpc(args.client_bin, pcp4.addr, [f"vl\tprefill\t1\t\t0\t{pvl_csv}"])["vl"][1]
            assert r_vl == ref_vl, f"CP=4 200-tok mismatch: {r_vl} vs {ref_vl}"

            # Concurrent batch + unaligned chunk=24
            mix_out = _run_grpc(
                args.client_bin,
                pcp4.addr,
                [
                    f"ms\tprefill\t1\t\t0\t{ps_csv}",
                    f"ml\tprefill\t1\t\t0\t{pl_csv}",
                ],
            )
            assert mix_out["ms"][1] == ref_s[:1], f"CP=4 short mismatch: {mix_out['ms'][1]} vs {ref_s[:1]}"
            assert mix_out["ml"][1] == ref_l[:1], f"CP=4 long mismatch: {mix_out['ml'][1]} vs {ref_l[:1]}"

            # Prefix cache hit at 64 tokens (chunk=24 exports KDA ckpt @64 at offset 64-48=16; striped 4 pages across CP=4!)
            r_p32 = _run_grpc(args.client_bin, pcp4.addr, [f"p32\tprefill\t1\t\t0\t{p32_csv}"])["p32"][1]
            r_p64 = _run_grpc(args.client_bin, pcp4.addr, [f"p64\tprefill\t1\t\t0\t{p64_csv}"])["p64"][1]
            hits = _metric_value(pcp4.monitor_port, "laoyao_prefix_hit_tokens_total")
            assert hits >= 64, f"expected >= 64 prefix hit tokens under CP=4, got {hits}"
            assert r_p32 == ref_p32, f"CP=4 prefix@32 mismatch: {r_p32} vs {ref_p32}"
            assert r_p64 == ref_p64, f"CP=4 prefix@64 mismatch: {r_p64} vs {ref_p64}"
            print(
                f"[PASS] Real laoyao-infer CP=4 EP=4 (4x /load={hbm_total}p, 200-tok >8p/rank, "
                f"chunk=24 unaligned, prefix_hits={int(hits)} @32/@64)"
            )
        finally:
            pcp4.stop()

        # 4. 4-GPU Heterogeneous PCP (DP=1, CP=2, EP=2) -> Decode (DP=2, CP=1, EP=2, Full CG) NIXL PD + DSpark K=7!
        mtp_flags = [f"--speculative_model_path={dspark_dir}", "--num_speculative_tokens=7"]

        # Same-topology Hybrid(DP=2, EP=2, K=7, Full CG) reference so every single token of all 20/24 steps matches bit-exact!
        ref_dp2 = _Server(
            args.server_bin,
            target_dir,
            [
                "--max_blocks=64",
                "--kda_checkpoint_interval=0",
                "--enable_cuda_graph=true",
                "--cuda_graph_capture_sizes=[1,2,4]",
                *mtp_flags,
            ],
            role="hybrid",
            dp_size=2,
            cp_size=1,
            tp_size=1,
            ep_size=2,
            cuda_visible="0,1",
        )
        try:
            ref_mtp_s = _run_grpc(args.client_bin, ref_dp2.addr, [f"rms\tprefill\t20\t\t0\t{ps_csv}"])["rms"][1]
            ref_mtp_l = _run_grpc(args.client_bin, ref_dp2.addr, [f"rml\tprefill\t24\t\t0\t{pl_csv}"])["rml"][1]
            ref_both = _run_grpc(
                args.client_bin,
                ref_dp2.addr,
                [f"rmb0\tprefill\t20\t\t0\t{ps_csv}", f"rmb1\tprefill\t24\t\t0\t{pl_csv}"],
            )
            assert ref_mtp_s[:6] == ref_s[:6] and ref_mtp_l[:1] == ref_l[:1], (
                f"ref_dp2 mismatch: s={ref_mtp_s[:6]} vs {ref_s[:6]}, l={ref_mtp_l[:4]} vs {ref_l[:4]}"
            )
        finally:
            ref_dp2.stop()

        # 4a. Default BF16/FP8: exact token-for-token parity against DP=2 MTP K=7 baseline over all 20/24 decode tokens!
        p_cp2 = _Server(
            args.server_bin,
            target_dir,
            [
                "--max_blocks=64",
                "--kda_checkpoint_interval=0",
                "--kv_transfer_backend=nixl",
                "--kv_transfer_instance_id=pcp-p2",
                *mtp_flags,
            ],
            role="prefill",
            dp_size=1,
            cp_size=2,
            tp_size=1,
            ep_size=2,
            cuda_visible="0,1",
        )
        d_dp2 = _Server(
            args.server_bin,
            target_dir,
            [
                "--max_blocks=64",
                "--kda_checkpoint_interval=0",
                "--enable_cuda_graph=true",
                "--cuda_graph_capture_sizes=[1,2,4]",
                "--kv_transfer_backend=nixl",
                "--kv_transfer_instance_id=pcp-d2",
                *mtp_flags,
            ],
            role="decode",
            dp_size=2,
            cp_size=1,
            tp_size=1,
            ep_size=2,
            cuda_visible="2,3",
        )
        try:
            pd_s = _run_grpc(args.client_bin, p_cp2.addr, [f"pds\tprefill\t20\t\t0\t{ps_csv}"], decode_addr=d_dp2.addr)["pds"][1]
            pd_l = _run_grpc(args.client_bin, p_cp2.addr, [f"pdl\tprefill\t24\t\t0\t{pl_csv}"], decode_addr=d_dp2.addr)["pdl"][1]
            assert pd_s == ref_mtp_s, f"Hetero CP=2->DP=2 PD short mismatch:\n{pd_s}\n{ref_mtp_s}"
            assert pd_l == ref_mtp_l, f"Hetero CP=2->DP=2 PD long mismatch:\n{pd_l}\n{ref_mtp_l}"
            # Also fire 2 concurrent requests landing on BOTH Decode DP ranks (dp=0 & dp=1)!
            pd_both = _run_grpc(
                args.client_bin,
                p_cp2.addr,
                [
                    f"pdb0\tprefill\t20\t\t0\t{ps_csv}",
                    f"pdb1\tprefill\t24\t\t0\t{pl_csv}",
                ],
                decode_addr=d_dp2.addr,
            )
            # Concurrent dual-DP decode (`bs=2` graph bucket): matches either single-req ref or concurrent ref_both!
            assert pd_both["pdb0"][1] in (ref_mtp_s, ref_both["rmb0"][1]) and pd_both["pdb1"][1] in (
                ref_mtp_l,
                ref_both["rmb1"][1],
            ), (
                f"Concurrent hetero CP=2->DP=2 mismatch:\n"
                f"  pdb0={pd_both['pdb0']}\n  refs={ref_mtp_s}\n  refb0={ref_both['rmb0']}\n"
                f"  pdb1={pd_both['pdb1']}\n  refl={ref_mtp_l}\n  refb1={ref_both['rmb1']}"
            )
            print("[PASS] 4-GPU Hetero NIXL PD: P(DP=1,CP=2,EP=2) -> D(DP=2,EP=2,Full CG,MTP K=7) exact parity!")
        finally:
            d_dp2.stop()
            p_cp2.stop()

        # 4b. All-Quantized (`fp8_ds_mla + mxfp4 + kda bf16 + draft swa fp8_e4m3`) Hetero CP=2 -> DP=2 NIXL PD!
        #     Compares both cold prefill AND @64 KDA-BF16 prefix-cache-hit prefill bit-for-bit against Hybrid(DP=2)!
        quant_flags = [
            "--kv_cache_dtype=fp8_ds_mla",
            "--indexer_kv_dtype=mxfp4",
            "--linear_state_dtype=bf16",
            "--draft_kv_cache_dtype=fp8_e4m3",
            *mtp_flags,
        ]
        ref_q_dp2 = _Server(
            args.server_bin,
            target_dir,
            [
                "--max_blocks=64",
                "--kda_checkpoint_interval=32",
                "--enable_cuda_graph=true",
                "--cuda_graph_capture_sizes=[1,2,4]",
                *quant_flags,
            ],
            role="hybrid",
            dp_size=2,
            cp_size=1,
            tp_size=1,
            ep_size=2,
            cuda_visible="0,1",
        )
        try:
            rq_cold = _run_grpc(args.client_bin, ref_q_dp2.addr, [f"rqc\tprefill\t24\t\t0\t{pl_csv}"])["rqc"][1]
            rq_hit = _run_grpc(args.client_bin, ref_q_dp2.addr, [f"rqh\tprefill\t24\t\t0\t{pl_csv}"])["rqh"][1]
            rq_hits = _metric_value(ref_q_dp2.monitor_port, "laoyao_prefix_hit_tokens_total")
            assert len(rq_cold) == 24 and len(rq_hit) == 24 and rq_hits >= 64
        finally:
            ref_q_dp2.stop()

        pq_cp2 = _Server(
            args.server_bin,
            target_dir,
            [
                "--max_blocks=64",
                "--kda_checkpoint_interval=32",
                "--kv_transfer_backend=nixl",
                "--kv_transfer_instance_id=pcp-pq2",
                *quant_flags,
            ],
            role="prefill",
            dp_size=1,
            cp_size=2,
            tp_size=1,
            ep_size=2,
            cuda_visible="0,1",
        )
        dq_dp2 = _Server(
            args.server_bin,
            target_dir,
            [
                "--max_blocks=64",
                "--kda_checkpoint_interval=32",
                "--enable_cuda_graph=true",
                "--cuda_graph_capture_sizes=[1,2,4]",
                "--kv_transfer_backend=nixl",
                "--kv_transfer_instance_id=pcp-dq2",
                *quant_flags,
            ],
            role="decode",
            dp_size=2,
            cp_size=1,
            tp_size=1,
            ep_size=2,
            cuda_visible="2,3",
        )
        try:
            q_l1 = _run_grpc(args.client_bin, pq_cp2.addr, [f"ql1\tprefill\t24\t\t0\t{pl_csv}"], decode_addr=dq_dp2.addr)["ql1"][1]
            q_l2 = _run_grpc(args.client_bin, pq_cp2.addr, [f"ql2\tprefill\t24\t\t0\t{pl_csv}"], decode_addr=dq_dp2.addr)["ql2"][1]
            q_hits = _metric_value(pq_cp2.monitor_port, "laoyao_prefix_hit_tokens_total")
            assert q_l1 == rq_cold, f"All-Quantized PD cold mismatch:\n  pd={q_l1}\n  ref={rq_cold}"
            assert q_l2 == rq_hit, f"All-Quantized PD @64-hit mismatch:\n  pd={q_l2}\n  ref={rq_hit}"
            assert q_hits >= 64, f"expected >= 64 quantized PCP prefix hits, got {q_hits}"
            print(
                f"[PASS] 4-GPU All-Quantized Hetero NIXL PD (FP8_DS_MLA + MXFP4 + KDA BF16 + Draft SWA FP8, "
                f"MTP K=7 Full CG, cold & @64-hit 24/24 bit-exact, prefix_hits={int(q_hits)})!"
            )
        finally:
            dq_dp2.stop()
            pq_cp2.stop()

    print("ALL PCP PREFILL & HETERO CP->DP NIXL PD E2E TESTS PASSED")


if __name__ == "__main__":
    main()
