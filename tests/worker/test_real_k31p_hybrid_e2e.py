"""Real 8-GPU Kimi-K3.1-Pro (1.45 TB) full-stack E2E via production `laoyao-infer --role hybrid`.

Exercises the entire production C++ control plane + 8x Python GPU Workers + gRPC + Full CUDA Graph + Monitor HTTP:
  laoyao-infer (--role hybrid --dp_size=1 --tp_size=8 --ep_size=8 --enable_cuda_graph=true)
    -> ServerArgs -> InstanceRuntime -> Scheduler(Hybrid) -> KVManager -> Engine(StepPlanPipeline +
       KvDeltaPlanner + CudaGraphPlanner + EpMetaPlanner) -> IpcWorkerChannel -> 8x worker_main
    -> gRPC RequestService::Run bidirectional streaming + Prometheus /metrics + /health + /load + SIGTERM shutdown.

Test cases (single weight load):
  1. Short EN chat (STAGE_PREFILL -> in-place Full CUDA Graph Decode -> FINISH_EOS).
  2. Short ZH chat (STAGE_PREFILL -> in-place Full CUDA Graph Decode -> FINISH_EOS).
  3. Long-context (> 2048 tok, ~2784 tok) Chunked Prefill (2048 + tail) + real DSA Sparse Attention +
     Needle-in-a-Haystack retrieval (739184) -> FINISH_EOS.
  4. Concurrent 4-stream batching (EN + ZH + Math + Code) hitting bs=4 Full CUDA Graph Decode.
  5. Mid-flight gRPC CancelRequest -> FINISH_CANCELLED.
  6. Monitor /health, /load (auto-probed HBM KV pool capacity & clean drain), /metrics, and SIGTERM clean exit.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

TESTS_WORKER_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bench_real_k31p import KimiK3Tokenizer


@dataclass(frozen=True)
class GrpcResult:
    req_id: str
    reason: str
    handoff: bool
    ttft_ms: float
    total_ms: float
    tokens: list[int]

    @property
    def tpot_ms(self) -> float:
        if len(self.tokens) <= 1:
            return 0.0
        return (self.total_ms - self.ttft_ms) / (len(self.tokens) - 1)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_get(port: int, path: str) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as resp:
        assert resp.status == 200, f"GET {path} returned HTTP {resp.status}"
        return resp.read().decode("utf-8")


def _run_grpc_batch(
    client_bin: Path,
    grpc_addr: str,
    requests: list[tuple[str, list[int], int, list[int], int]],
) -> tuple[list[GrpcResult], float]:
    """Run one or more requests concurrently via laoyao_grpc_client.

    Each tuple is (req_id, prompt_ids, max_new, eos_ids, cancel_after).
    """
    lines: list[str] = []
    for req_id, prompt_ids, max_new, eos_ids, cancel_after in requests:
        eos_csv = ",".join(str(x) for x in eos_ids)
        prompt_csv = ",".join(str(x) for x in prompt_ids)
        lines.append(f"{req_id}\tprefill\t{max_new}\t{eos_csv}\t{cancel_after}\t{prompt_csv}")
    payload = "\n".join(lines) + "\n"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(client_bin), grpc_addr],
        input=payload,
        text=True,
        capture_output=True,
        check=False,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"laoyao_grpc_client failed (rc={proc.returncode}):\n{proc.stderr}")

    results: list[GrpcResult] = []
    for raw in proc.stdout.splitlines():
        if not raw.strip():
            continue
        req_id, reason, handoff_s, ttft_s, total_s, toks_csv = raw.split("\t")
        toks = [int(x) for x in toks_csv.split(",") if x]
        results.append(
            GrpcResult(
                req_id=req_id,
                reason=reason,
                handoff=(handoff_s == "1"),
                ttft_ms=float(ttft_s),
                total_ms=float(total_s),
                tokens=toks,
            )
        )
    assert len(results) == len(requests), f"expected {len(requests)} results, got {len(results)}"
    return results, wall_ms


def _start_server(args: argparse.Namespace) -> tuple[subprocess.Popen[str], int, int]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PYTHON_ROOT}:{existing_pp}" if existing_pp else str(PYTHON_ROOT)
    env["PYTHONUNBUFFERED"] = "1"

    master_port = _find_free_port()
    cmd = [
        str(args.server_bin),
        "--listen=127.0.0.1:0",
        "--monitor_address=127.0.0.1:0",
        "--enable_metrics=true",
        "--role=hybrid",
        f"--dp_size={args.dp}",
        f"--tp_size={args.tp}",
        f"--ep_size={args.ep}",
        f"--kda_tp_size={args.kda_tp}",
        f"--model_path={args.model_path}",
        f"--worker_python={sys.executable}",
        f"--page_size={args.page_size}",
        f"--max_model_len={args.max_model_len}",
        f"--gpu_memory_utilization={args.gpu_memory_utilization}",
        f"--max_batch_size={args.max_batch_size}",
        f"--max_batch_tokens={args.max_batch_tokens}",
        f"--chunked_prefill_size={args.chunked_prefill_size}",
        "--max_in_flight_steps=2",
        "--enable_cuda_graph=true",
        f"--cuda_graph_capture_sizes=[{args.capture_sizes}]",
        f"--master_port={master_port}",
        f"--handshake_timeout_ms={args.handshake_timeout_ms}",
    ]
    if args.max_blocks > 0:
        cmd.append(f"--max_blocks={args.max_blocks}")
    if args.kv_cache_dtype != "auto":
        cmd.append(f"--kv_cache_dtype={args.kv_cache_dtype}")
    if args.indexer_kv_dtype != "auto":
        cmd.append(f"--indexer_kv_dtype={args.indexer_kv_dtype}")
    if args.linear_state_dtype != "auto":
        cmd.append(f"--linear_state_dtype={args.linear_state_dtype}")
    if args.draft_kv_cache_dtype != "auto":
        cmd.append(f"--draft_kv_cache_dtype={args.draft_kv_cache_dtype}")
    if args.spec_model_path is not None:
        cmd.append(f"--speculative_model_path={args.spec_model_path}")
        cmd.append(f"--num_speculative_tokens={args.num_spec_tokens}")

    print("[LAUNCH]", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None

    ready_re = re.compile(r"laoyao-infer ready:.*\(port=(\d+)\).*monitor_port=(\d+)")
    grpc_port = 0
    monitor_port = 0
    for line in proc.stdout:
        print(f"[server] {line}", end="", flush=True)
        m = ready_re.search(line)
        if m:
            grpc_port = int(m.group(1))
            monitor_port = int(m.group(2))
            break

    if grpc_port == 0 or monitor_port == 0:
        rc = proc.wait(timeout=30)
        raise RuntimeError(f"laoyao-infer exited before ready (rc={rc})")

    def _drain() -> None:
        assert proc.stdout is not None
        for rem in proc.stdout:
            print(f"[server] {rem}", end="", flush=True)

    threading.Thread(target=_drain, daemon=True).start()

    print(
        f"[READY] laoyao-infer ready in {time.perf_counter() - t0:.1f}s | "
        f"grpc=127.0.0.1:{grpc_port} | monitor=127.0.0.1:{monitor_port}",
        flush=True,
    )
    return proc, grpc_port, monitor_port


def main() -> None:
    parser = argparse.ArgumentParser(description="Real 8-GPU Kimi-K3.1-Pro laoyao-infer Hybrid E2E")
    parser.add_argument("--server-bin", type=Path, default=REPO_ROOT / "build" / "laoyao-infer")
    parser.add_argument("--client-bin", type=Path, default=REPO_ROOT / "build" / "laoyao_grpc_client")
    parser.add_argument("--model-path", type=Path, default=Path("/mnt/beegfs/models/Kimi-K3.1-Pro"))
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--kda-tp", type=int, default=0)
    parser.add_argument("--kv-cache-dtype", type=str, default="auto")
    parser.add_argument("--indexer-kv-dtype", type=str, default="auto")
    parser.add_argument("--linear-state-dtype", type=str, default="auto")
    parser.add_argument("--draft-kv-cache-dtype", type=str, default="auto")
    parser.add_argument("--spec-model-path", type=Path, default=None)
    parser.add_argument("--num-spec-tokens", type=int, default=5)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-blocks", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--max-batch-tokens", type=int, default=8192)
    parser.add_argument("--chunked-prefill-size", type=int, default=2048)
    parser.add_argument("--capture-sizes", type=str, default="1,2,4,8")
    parser.add_argument("--handshake-timeout-ms", type=int, default=1800000)
    args = parser.parse_args()

    tok = KimiK3Tokenizer(args.model_path)
    eos_ids = sorted(tok.eos_ids)
    print(f"[TOKENIZER] loaded {args.model_path} | eos_ids={eos_ids}", flush=True)

    proc, grpc_port, monitor_port = _start_server(args)
    grpc_addr = f"127.0.0.1:{grpc_port}"

    try:
        # 0. Verify /health and initial auto-probed HBM KV pool capacity via /load.
        health = _http_get(monitor_port, "/health")
        load_init = json.loads(_http_get(monitor_port, "/load"))
        print(f"[MONITOR] /health={health.strip()} | /load={json.dumps(load_init)}", flush=True)
        hbm_total = load_init["domains"][0]["hbm_total_pages"]
        hbm_free_init = load_init["domains"][0]["hbm_free_pages"]
        assert hbm_total > 0 and hbm_free_init == hbm_total, f"unexpected initial /load: {load_init}"

        # 1. Short EN chat -> FINISH_EOS
        p_en = tok.encode_chat("Calculate 127 * 43 step by step, then give the final integer answer.", thinking=False)
        res_en, _ = _run_grpc_batch(args.client_bin, grpc_addr, [("e2e-en", p_en, 256, eos_ids, 0)])
        r = res_en[0]
        txt_en = tok.decode(r.tokens)
        print(
            f"\n[CASE 1: Short EN ({len(p_en)} tok)] reason={r.reason} handoff={r.handoff} "
            f"out={len(r.tokens)} tok | TTFT={r.ttft_ms:.1f} ms | TPOT={r.tpot_ms:.2f} ms/tok\n  {txt_en!r}",
            flush=True,
        )
        assert not r.handoff and r.reason == "EOS" and "5461" in txt_en, f"Case 1 failed: {r} {txt_en!r}"

        # 2. Short ZH chat -> FINISH_EOS
        p_zh = tok.encode_chat("用两句话解释什么是 CUDA Graph 以及它为什么能加速大语言模型解码。", thinking=False)
        res_zh, _ = _run_grpc_batch(args.client_bin, grpc_addr, [("e2e-zh", p_zh, 256, eos_ids, 0)])
        r = res_zh[0]
        txt_zh = tok.decode(r.tokens)
        print(
            f"\n[CASE 2: Short ZH ({len(p_zh)} tok)] reason={r.reason} handoff={r.handoff} "
            f"out={len(r.tokens)} tok | TTFT={r.ttft_ms:.1f} ms | TPOT={r.tpot_ms:.2f} ms/tok\n  {txt_zh!r}",
            flush=True,
        )
        assert not r.handoff and r.reason == "EOS" and "CUDA Graph" in txt_zh, f"Case 2 failed: {r} {txt_zh!r}"

        # 3. Long-context (> 2048 tok) Chunked Prefill + Real DSA Sparse Attention + Needle 739184 -> FINISH_EOS
        filler = (
            "The archival log entry records routine telemetry across orbital relay station Alpha-9, "
            "noting nominal thermal balance, steady solar array output, and clear optical links. "
        )
        needle = "IMPORTANT RECORD: The secret launch code for Project Antigravity is 739184. Remember 739184."
        long_body = (filler * 45) + "\n" + needle + "\n" + (filler * 45)
        p_long = tok.encode_chat(
            f"Read the following archival document carefully and answer the question at the end.\n\n"
            f"{long_body}\n\nQuestion: What is the exact 6-digit secret launch code for Project Antigravity? "
            f"Reply with only the code.",
            thinking=False,
        )
        assert len(p_long) > args.chunked_prefill_size, f"expected prompt > chunked_prefill_size, got {len(p_long)}"
        res_long, _ = _run_grpc_batch(args.client_bin, grpc_addr, [("e2e-needle", p_long, 32, eos_ids, 0)])
        r = res_long[0]
        txt_long = tok.decode(r.tokens)
        print(
            f"\n[CASE 3: Long DSA Chunked Prefill + Needle ({len(p_long)} tok, chunks=2)] "
            f"reason={r.reason} handoff={r.handoff} out={len(r.tokens)} tok | "
            f"TTFT={r.ttft_ms:.1f} ms | TPOT={r.tpot_ms:.2f} ms/tok\n  {txt_long!r}",
            flush=True,
        )
        assert not r.handoff and r.reason == "EOS" and "739184" in txt_long, f"Case 3 failed: {r} {txt_long!r}"

        # 4. Concurrent 4-stream batching (bs=4 Full CUDA Graph Decode!)
        batch_prompts = [
            ("conc-1-en", tok.encode_chat("What is the capital of Japan? Answer in one short sentence.", thinking=False)),
            ("conc-2-zh", tok.encode_chat("请用一句话概括 KV Cache 在 Transformer 推理中的作用。", thinking=False)),
            ("conc-3-math", tok.encode_chat("What is 256 + 768? Reply with just the number.", thinking=False)),
            ("conc-4-code", tok.encode_chat("Write a one-line Python lambda that squares a number.", thinking=False)),
        ]
        res_conc, wall_ms = _run_grpc_batch(
            args.client_bin,
            grpc_addr,
            [(rid, pids, 128, eos_ids, 0) for rid, pids in batch_prompts],
        )
        total_out_toks = sum(len(x.tokens) for x in res_conc)
        print(
            f"\n[CASE 4: Concurrent 4-Stream Batch (bs=4 Graph)] wall={wall_ms:.1f} ms | "
            f"total_out={total_out_toks} tok ({total_out_toks * 1000.0 / wall_ms:.1f} tok/s agg)",
            flush=True,
        )
        by_id = {x.req_id: x for x in res_conc}
        for rid, _ in batch_prompts:
            x = by_id[rid]
            txt = tok.decode(x.tokens)
            print(
                f"  {rid}: reason={x.reason} out={len(x.tokens)} tok TTFT={x.ttft_ms:.1f}ms "
                f"TPOT={x.tpot_ms:.2f}ms/tok -> {txt!r}",
                flush=True,
            )
            assert not x.handoff and x.reason == "EOS", f"Case 4 {rid} failed: {x}"
        assert "Tokyo" in tok.decode(by_id["conc-1-en"].tokens)
        assert "1024" in tok.decode(by_id["conc-3-math"].tokens)

        # 5. Mid-flight gRPC CancelRequest -> FINISH_CANCELLED
        p_cancel = tok.encode_chat("List the numbers from 1 to 200 separated by commas.", thinking=False)
        res_cancel, _ = _run_grpc_batch(args.client_bin, grpc_addr, [("e2e-cancel", p_cancel, 256, eos_ids, 5)])
        r = res_cancel[0]
        print(
            f"\n[CASE 5: Mid-flight Cancel] reason={r.reason} out={len(r.tokens)} tok "
            f"TTFT={r.ttft_ms:.1f}ms total={r.total_ms:.1f}ms -> {tok.decode(r.tokens)!r}",
            flush=True,
        )
        assert not r.handoff and r.reason == "CANCELLED" and 5 <= len(r.tokens) < 32, f"Case 5 failed: {r}"

        # 6. Verify Prometheus /metrics and /load after all requests drain.
        time.sleep(0.2)
        metrics_text = _http_get(monitor_port, "/metrics")
        load_end = json.loads(_http_get(monitor_port, "/load"))
        key_metrics = [
            ln
            for ln in metrics_text.splitlines()
            if ln and not ln.startswith("#") and any(
                k in ln
                for k in (
                    "laoyao_requests_admitted_total",
                    "laoyao_requests_finished_total",
                    "laoyao_requests_cancelled_total",
                    "laoyao_requests_failed_total",
                    "laoyao_prompt_tokens_total",
                    "laoyao_generated_tokens_total",
                    "laoyao_engine_executed_steps_total",
                    "laoyao_active_requests",
                    "laoyao_waiting_requests",
                )
            )
        ]
        print("\n[CASE 6: Monitor /metrics & /load]", flush=True)
        for ln in key_metrics:
            print(f"  {ln}", flush=True)
        print(f"  /load(end)={json.dumps(load_end)}", flush=True)
        assert "laoyao_requests_finished_total 7\n" in metrics_text, metrics_text
        assert "laoyao_requests_cancelled_total 1\n" in metrics_text, metrics_text
        assert "laoyao_requests_failed_total 0\n" in metrics_text, metrics_text
        assert all(d["active_requests"] == 0 for d in load_end["domains"]), load_end

        # 7. Graceful SIGTERM shutdown -> exit code 0.
        print("\n[SHUTDOWN] sending SIGTERM to laoyao-infer...", flush=True)
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=60)
        assert rc == 0, f"laoyao-infer exited with non-zero rc={rc}"
        print("[PASS] ALL REAL 8-GPU KIMI-K3.1-PRO HYBRID E2E VERIFICATIONS PASSED", flush=True)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=15)


if __name__ == "__main__":
    main()
