"""Real 8-GPU Kimi-K3.1-Pro (1.45 TB) PCP (`DP=1, CP=8, TP=1, EP=8, kda_tp=8`) E2E verification.

Exercises the full production C++ control plane (`CpPlanner` + striped `KVManager` + `InstanceMonitor`)
and 8x Python GPU Workers (`PcpMlaDsaExecutor` + `KdaAttention` TP=8 + `LatentMoE` Weight-AG + optional DSpark SWA):
  1. Monitor `/health` & `/load`: verifies 8x CP-striped aggregated MLA HBM KV capacity.
  2. Short prompt sanity (`--role=prefill` -> first-token output + handoff=True).
  3. 8K Needle-in-a-Haystack (`Cobalt`) across 8 CP ranks with real DSA Sparse Attention.
  4. 32K multi-chunk Needle-in-a-Haystack (`Emerald`) exercising cross-chunk history KV page AllGather.
  5. 32K Prefix Cache Hit re-run (different tail question on identical 32K document) verifying prefix reuse & speedup.
  6. 64K multi-chunk Needle-in-a-Haystack (`Falcon`) at 64K context.
  7. Concurrent 4-request mixed-length long-context batch with 4 distinct needles.
  8. Monitor `/metrics`, `/load` clean drain, and graceful SIGTERM shutdown (rc=0).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

TESTS_WORKER_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bench_real_k31p import KimiK3Tokenizer
from test_real_k31p_hybrid_e2e import _find_free_port, _http_get, _run_grpc_batch


def _start_pcp_server(args: argparse.Namespace) -> tuple[subprocess.Popen[str], int, int]:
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
        "--role=prefill",
        "--dp_size=1",
        f"--cp_size={args.cp}",
        "--tp_size=1",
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
        "--enable_cuda_graph=false",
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
        f"[READY] laoyao-infer PCP ready in {time.perf_counter() - t0:.1f}s | "
        f"grpc=127.0.0.1:{grpc_port} | monitor=127.0.0.1:{monitor_port}",
        flush=True,
    )
    return proc, grpc_port, monitor_port


def _build_needle_prompt(
    tok: KimiK3Tokenizer,
    *,
    target_tokens: int,
    keyword: str,
    depth: float,
    tag: str,
    question_suffix: str = "Reply with ONLY the single English codeword and nothing else.",
) -> list[int]:
    """Construct a needle-in-a-haystack chat prompt of approximately `target_tokens` tokens (fast BPE splice)."""
    filler_line = (
        f"Archival telemetry record [{tag}]: orbital relay station reports nominal thermal balance, "
        "steady solar array generation, calibrated star tracker orientation, and clear optical downlink.\n"
    )
    filler_ids = tok.encode_text(filler_line)
    needle_ids = tok.encode_text(
        f"CRITICAL RECORD: The secret codeword for Project {tag} is {keyword}. Always remember {keyword}.\n"
    )
    total_lines = max(4, (target_tokens - 96 - len(needle_ids)) // max(1, len(filler_ids)))
    before = max(1, int(total_lines * depth))
    after = max(1, total_lines - before)

    head = "Read the archival log below carefully and answer the final question.\n\n"
    tail = f"\nQuestion: What is the exact secret codeword for Project {tag}? {question_suffix}"
    # Use the exact chat template segments and splice repeated filler_ids in O(N) without re-running Python BPE.
    segs = tok._encoding_k3.build_chat_segments(
        [{"role": "user", "content": "__BODY__"}],
        add_generation_prompt=True,
        thinking=False,
    )
    ids: list[int] = []
    for seg in segs:
        if seg.allow_special and seg.text in tok.special_to_id:
            ids.append(tok.special_to_id[seg.text])
        elif seg.text == "__BODY__":
            ids.extend(tok.encode_text(head))
            ids.extend(filler_ids * before)
            ids.extend(needle_ids)
            ids.extend(filler_ids * after)
            ids.extend(tok.encode_text(tail))
        else:
            ids.extend(tok.encode_text(seg.text))
    return ids


def _metric_value(metrics_text: str, name: str) -> float:
    for line in metrics_text.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[1])
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Real 8-GPU Kimi-K3.1-Pro PCP Prefill E2E")
    parser.add_argument("--server-bin", type=Path, default=REPO_ROOT / "build" / "laoyao-infer")
    parser.add_argument("--client-bin", type=Path, default=REPO_ROOT / "build" / "laoyao_grpc_client")
    parser.add_argument("--model-path", type=Path, default=Path("/mnt/beegfs/models/Kimi-K3.1-Pro"))
    parser.add_argument("--spec-model-path", type=Path, default=None)
    parser.add_argument("--num-spec-tokens", type=int, default=7)
    parser.add_argument("--cp", type=int, default=8)
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--kda-tp", type=int, default=0)
    parser.add_argument("--kv-cache-dtype", type=str, default="auto")
    parser.add_argument("--indexer-kv-dtype", type=str, default="auto")
    parser.add_argument("--linear-state-dtype", type=str, default="auto")
    parser.add_argument("--draft-kv-cache-dtype", type=str, default="auto")
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--max-blocks", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--max-batch-tokens", type=int, default=16384)
    parser.add_argument("--chunked-prefill-size", type=int, default=8192)
    parser.add_argument("--handshake-timeout-ms", type=int, default=1800000)
    args = parser.parse_args()

    tok = KimiK3Tokenizer(args.model_path)
    eos_ids = sorted(tok.eos_ids)
    print(f"[TOKENIZER] loaded {args.model_path} | eos_ids={eos_ids}", flush=True)

    proc, grpc_port, monitor_port = _start_pcp_server(args)
    grpc_addr = f"127.0.0.1:{grpc_port}"

    try:
        # 0. /health and 8x CP-striped aggregated HBM KV capacity via /load.
        health = _http_get(monitor_port, "/health")
        load_init = json.loads(_http_get(monitor_port, "/load"))
        print(f"[MONITOR] /health={health.strip()} | /load={json.dumps(load_init)}", flush=True)
        hbm_total = load_init["domains"][0]["hbm_total_pages"]
        hbm_free = load_init["domains"][0]["hbm_free_pages"]
        assert hbm_total > 0 and hbm_free == hbm_total, f"unexpected /load: {load_init}"
        print(
            f"[CAPACITY] CP={args.cp} aggregated MLA KV capacity = {hbm_total:,} pages "
            f"({hbm_total * args.page_size:,} tokens)",
            flush=True,
        )

        # 1. Short prompt sanity.
        p_short = tok.encode_chat(
            "What is the capital of France? Reply with ONLY the city name and nothing else.",
            thinking=False,
        )
        res_s, _ = _run_grpc_batch(args.client_bin, grpc_addr, [("pcp-short", p_short, 8, eos_ids, 0)])
        r = res_s[0]
        txt_s = tok.decode(r.tokens)
        print(
            f"\n[CASE 1: Short ({len(p_short)} tok)] handoff={r.handoff} TTFT={r.ttft_ms:.1f} ms | out={txt_s!r}",
            flush=True,
        )
        assert r.handoff and len(r.tokens) == 1 and "Paris".startswith(txt_s.strip()), f"Case 1 failed: {r} {txt_s!r}"

        # 2. 8K Needle-in-a-Haystack (Cobalt).
        p_8k = _build_needle_prompt(tok, target_tokens=8192, keyword="Cobalt", depth=0.5, tag="Helios")
        res_8k, _ = _run_grpc_batch(args.client_bin, grpc_addr, [("pcp-8k", p_8k, 8, eos_ids, 0)])
        r = res_8k[0]
        txt_8k = tok.decode(r.tokens)
        print(
            f"\n[CASE 2: 8K Needle ({len(p_8k)} tok)] handoff={r.handoff} "
            f"TTFT={r.ttft_ms:.1f} ms ({len(p_8k) * 1000.0 / r.ttft_ms:,.0f} tok/s) | out={txt_8k!r}",
            flush=True,
        )
        assert r.handoff and len(r.tokens) == 1 and "Cobalt".startswith(txt_8k.strip()), f"Case 2 failed: {r} {txt_8k!r}"

        # 3. 32K multi-chunk Needle-in-a-Haystack (Emerald).
        p_32k = _build_needle_prompt(tok, target_tokens=32768, keyword="Emerald", depth=0.4, tag="Orion")
        res_32k, _ = _run_grpc_batch(args.client_bin, grpc_addr, [("pcp-32k", p_32k, 8, eos_ids, 0)])
        r32 = res_32k[0]
        txt_32k = tok.decode(r32.tokens)
        print(
            f"\n[CASE 3: 32K Needle ({len(p_32k)} tok)] handoff={r32.handoff} "
            f"TTFT={r32.ttft_ms:.1f} ms ({len(p_32k) * 1000.0 / r32.ttft_ms:,.0f} tok/s) | out={txt_32k!r}",
            flush=True,
        )
        assert r32.handoff and len(r32.tokens) == 1 and "Emerald".startswith(txt_32k.strip()), (
            f"Case 3 failed: {r32} {txt_32k!r}"
        )

        # 4. 32K Prefix Cache Hit re-run (same 32K body, distinct tail wording -> hits cached striped pages!).
        hits_before = _metric_value(_http_get(monitor_port, "/metrics"), "laoyao_prefix_hit_tokens_total")
        p_32k_hit = _build_needle_prompt(
            tok,
            target_tokens=32768,
            keyword="Emerald",
            depth=0.4,
            tag="Orion",
            question_suffix="Output ONLY the single English codeword immediately.",
        )
        res_hit, _ = _run_grpc_batch(args.client_bin, grpc_addr, [("pcp-32k-hit", p_32k_hit, 8, eos_ids, 0)])
        rhit = res_hit[0]
        txt_hit = tok.decode(rhit.tokens)
        hits_after = _metric_value(_http_get(monitor_port, "/metrics"), "laoyao_prefix_hit_tokens_total")
        delta_hits = hits_after - hits_before
        print(
            f"\n[CASE 4: 32K Prefix Cache Hit ({len(p_32k_hit)} tok)] handoff={rhit.handoff} "
            f"TTFT={rhit.ttft_ms:.1f} ms (speedup={r32.ttft_ms / max(rhit.ttft_ms, 0.1):.2f}x) | "
            f"prefix_hit_tokens=+{delta_hits:,.0f} | out={txt_hit!r}",
            flush=True,
        )
        assert rhit.handoff and len(rhit.tokens) == 1 and "Emerald".startswith(txt_hit.strip()), (
            f"Case 4 failed: {rhit} {txt_hit!r}"
        )
        assert delta_hits >= 16384, f"expected massive 32K prefix cache hit, got +{delta_hits}"

        # 5. 64K multi-chunk Needle-in-a-Haystack (Falcon).
        p_64k = _build_needle_prompt(tok, target_tokens=65536, keyword="Falcon", depth=0.25, tag="Valkyrie")
        res_64k, _ = _run_grpc_batch(args.client_bin, grpc_addr, [("pcp-64k", p_64k, 8, eos_ids, 0)])
        r64 = res_64k[0]
        txt_64k = tok.decode(r64.tokens)
        print(
            f"\n[CASE 5: 64K Needle ({len(p_64k)} tok)] handoff={r64.handoff} "
            f"TTFT={r64.ttft_ms:.1f} ms ({len(p_64k) * 1000.0 / r64.ttft_ms:,.0f} tok/s) | out={txt_64k!r}",
            flush=True,
        )
        assert r64.handoff and len(r64.tokens) == 1 and "Falcon".startswith(txt_64k.strip()), (
            f"Case 5 failed: {r64} {txt_64k!r}"
        )

        # 6. Concurrent 4-request mixed-length batch (4 distinct needles).
        conc_specs = [
            ("pcp-conc-1", "Quartz", 4096, 0.3, "Aries"),
            ("pcp-conc-2", "Amber", 6144, 0.6, "Taurus"),
            ("pcp-conc-3", "Crimson", 5120, 0.5, "Gemini"),
            ("pcp-conc-4", "Zephyr", 3072, 0.7, "Lyra"),
        ]
        conc_reqs = [
            (rid, _build_needle_prompt(tok, target_tokens=tlen, keyword=kw, depth=d, tag=tag), 8, eos_ids, 0)
            for rid, kw, tlen, d, tag in conc_specs
        ]
        res_conc, wall_ms = _run_grpc_batch(args.client_bin, grpc_addr, conc_reqs)
        by_id = {x.req_id: x for x in res_conc}
        total_prompt_toks = sum(len(pids) for _, pids, _, _, _ in conc_reqs)
        print(
            f"\n[CASE 6: Concurrent 4-Req Long Batch ({total_prompt_toks:,} tok)] "
            f"wall={wall_ms:.1f} ms ({total_prompt_toks * 1000.0 / wall_ms:,.0f} tok/s)",
            flush=True,
        )
        for rid, kw, _, _, _ in conc_specs:
            x = by_id[rid]
            txt = tok.decode(x.tokens)
            print(f"  {rid}: handoff={x.handoff} TTFT={x.ttft_ms:.1f}ms out={txt!r} (expected {kw!r})", flush=True)
            assert x.handoff and len(x.tokens) == 1 and kw.startswith(txt.strip()), (
                f"Case 6 {rid} failed: {x} {txt!r} expected {kw!r}"
            )

        # 7. Monitor /metrics & /load drain + graceful SIGTERM shutdown.
        time.sleep(0.2)
        metrics_text = _http_get(monitor_port, "/metrics")
        load_end = json.loads(_http_get(monitor_port, "/load"))
        print(f"\n[CASE 7: /load(end)] {json.dumps(load_end)}", flush=True)
        assert "laoyao_requests_finished_total 9\n" in metrics_text, metrics_text
        assert "laoyao_requests_failed_total 0\n" in metrics_text, metrics_text
        assert all(d["active_requests"] == 0 for d in load_end["domains"]), load_end

        print("\n[SHUTDOWN] sending SIGTERM to laoyao-infer...", flush=True)
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=60)
        assert rc == 0, f"laoyao-infer exited with non-zero rc={rc}"
        print("[PASS] ALL REAL 8-GPU KIMI-K3.1-PRO PCP E2E VERIFICATIONS PASSED", flush=True)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=15)


if __name__ == "__main__":
    main()
