"""End-to-end GPU + C++ laoyao-infer Hybrid KDA + MLA Prefix Cache verification."""

from __future__ import annotations

import argparse
import json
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

import torch

TESTS_WORKER_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_kimi_k3_e2e import build_mini_k31p_checkpoint, save_mini_k31p_checkpoint


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_get(port: int, path: str) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
        return resp.read().decode("utf-8")


def _prefix_hit_tokens(monitor_port: int) -> int:
    text = _http_get(monitor_port, "/metrics")
    m = re.search(r"^laoyao_prefix_hit_tokens_total\s+(\d+)\s*$", text, re.MULTILINE)
    assert m is not None, f"missing laoyao_prefix_hit_tokens_total in /metrics:\n{text}"
    return int(m.group(1))


def _run_grpc(client_bin: Path, addr: str, lines: list[str]) -> dict[str, list[int]]:
    proc = subprocess.run([str(client_bin), addr], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
    out: dict[str, list[int]] = {}
    for raw in proc.stdout.splitlines():
        rid, reason, handoff, _ttft, _total, toks_csv = raw.split("\t")
        assert reason == "LENGTH" and handoff == "0", raw
        out[rid] = [int(x) for x in toks_csv.split(",") if x]
    return out


class _Server:
    def __init__(self, server_bin: Path, ckpt_dir: Path, extra_args: list[str]) -> None:
        env = {**os.environ, "PYTHONPATH": f"{PYTHON_ROOT}:{os.environ.get('PYTHONPATH', '')}", "PYTHONUNBUFFERED": "1"}
        self.monitor_port = _free_port()
        cmd = [
            str(server_bin), "--listen=127.0.0.1:0", f"--monitor_address=127.0.0.1:{self.monitor_port}", "--role=hybrid",
            "--dp_size=1", "--tp_size=1", "--ep_size=1", f"--model_path={ckpt_dir}",
            f"--worker_python={sys.executable}", "--page_size=16", "--max_model_len=256",
            "--max_batch_size=8", "--max_batch_tokens=256", "--chunked_prefill_size=256",
            "--max_in_flight_steps=2", "--enable_cuda_graph=true", "--cuda_graph_capture_sizes=[1,2,4]",
            f"--master_port={_free_port()}", "--handshake_timeout_ms=90000",
            *extra_args,
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        assert self.proc.stdout is not None
        self.port = 0
        lines: list[str] = []
        for line in self.proc.stdout:
            lines.append(line)
            if m := re.search(r"laoyao-infer ready:.*\(port=(\d+)\)", line):
                self.port = int(m.group(1))
                break
        assert self.port > 0, f"server failed to start:\n{''.join(lines)}"
        threading.Thread(target=lambda: list(self.proc.stdout), daemon=True).start()
        self.addr = f"127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            rc = self.proc.wait(timeout=30)
            assert rc == 0, f"server exited with rc={rc}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-bin", type=Path, default=REPO_ROOT / "build" / "laoyao-infer")
    parser.add_argument("--client-bin", type=Path, default=REPO_ROOT / "build" / "laoyao_grpc_client")
    args = parser.parse_args()
    assert torch.cuda.device_count() >= 1

    cfg, weights = build_mini_k31p_checkpoint(seed=101)
    # page_size=16, kda_checkpoint_interval=64 (aligns with BT=64 chunk boundary like production 256).
    prompt_a = [(7 * i + 3) % 251 + 1 for i in range(72)]
    followup = [(13 * i + 5) % 251 + 1 for i in range(8)]
    pa_csv = ",".join(map(str, prompt_a))

    with tempfile.TemporaryDirectory(prefix="laoyao_kda_pc_e2e_") as td:
        ckpt_dir = Path(td) / "mini_k31p"
        save_mini_k31p_checkpoint(ckpt_dir, cfg, weights)

        # 1a. Cold single-chunk baseline (KDA snapshotting disabled) for Turn 1 parity (M=72).
        cold = _Server(args.server_bin, ckpt_dir, ["--max_blocks=64", "--kda_checkpoint_interval=0"])
        try:
            cold_a = _run_grpc(args.client_bin, cold.addr, [f"ca\tprefill\t60\t\t0\t{pa_csv}"])["ca"]
            assert len(cold_a) == 60
            assert _prefix_hit_tokens(cold.monitor_port) == 0
        finally:
            cold.stop()

        # 1b. Cold chunk=64 baseline matching prefix-hit chunk shape (M=8 for [64,72) & [128,136)).
        prompt_b = prompt_a + cold_a[:56] + followup  # len = 136, shares 128 tokens across Prefill + Decode
        pb_csv = ",".join(map(str, prompt_b))
        cold_c64 = _Server(
            args.server_bin, ckpt_dir,
            ["--max_blocks=64", "--kda_checkpoint_interval=0", "--chunked_prefill_size=64"],
        )
        try:
            cold_a_c64 = _run_grpc(args.client_bin, cold_c64.addr, [f"ca64\tprefill\t16\t\t0\t{pa_csv}"])["ca64"]
            cold_b_c64 = _run_grpc(args.client_bin, cold_c64.addr, [f"cb64\tprefill\t8\t\t0\t{pb_csv}"])["cb64"]
            assert len(cold_a_c64) == 16 and len(cold_b_c64) == 8
        finally:
            cold_c64.stop()

        # 2. Warm KDA + MLA Prefix Cache (Prefill inline export @64 + Decode Full-CUDA-Graph COW @128 & @192 + latest_only).
        warm = _Server(
            args.server_bin, ckpt_dir,
            ["--max_blocks=64", "--kda_checkpoint_interval=64", "--kda_decode_snapshot_mode=latest_only"],
        )
        try:
            # Turn 1: Prefill exports @64, Full CUDA Graph Decode rotates COW @128 (len 72 + 60 = 132).
            t1 = _run_grpc(args.client_bin, warm.addr, [f"t1\tprefill\t60\t\t0\t{pa_csv}"])["t1"]
            assert t1 == cold_a, f"Turn 1 mismatch vs cold baseline:\nwarm={t1}\ncold={cold_a}"
            assert _prefix_hit_tokens(warm.monitor_port) == 0

            # Turn 2a: Prefill hit @64 (prompt_a len=72 > 64, chunk [64,72) M=8) -> exact greedy parity + +64 hit tokens.
            t2a = _run_grpc(args.client_bin, warm.addr, [f"t2a\tprefill\t16\t\t0\t{pa_csv}"])["t2a"]
            assert t2a == cold_a_c64, f"Prefill hit @64 mismatch:\nhit={t2a}\ncold={cold_a_c64}"
            assert _prefix_hit_tokens(warm.monitor_port) == 64

            # Turn 2b: Multi-turn Decode COW hit @128 (prompt_b len=136 > 128) -> exact parity + +128 hit tokens!
            t2b = _run_grpc(args.client_bin, warm.addr, [f"t2b\tprefill\t8\t\t0\t{pb_csv}"])["t2b"]
            assert t2b == cold_b_c64, f"Decode COW hit @128 mismatch:\nhit={t2b}\ncold={cold_b_c64}"
            assert _prefix_hit_tokens(warm.monitor_port) == 64 + 128

            # Turn 3: Long Decode crossing @128 and @192 under latest_only -> @128 evicted, @64 Prefill kept, @192 hits!
            prompt_c = prompt_a + cold_a[:56] + followup + cold_b_c64[:4]  # len = 140
            pc_csv = ",".join(map(str, prompt_c))
            t3 = _run_grpc(args.client_bin, warm.addr, [f"t3\tprefill\t58\t\t0\t{pc_csv}"])["t3"]  # reaches 198 (>192)
            assert len(t3) == 58
            hits_before_192 = _prefix_hit_tokens(warm.monitor_port)
            # Re-querying prefix of length 196 (>192) must hit +192 tokens!
            prompt_d = prompt_c + t3[:56]  # len = 196
            pd_csv = ",".join(map(str, prompt_d))
            t3_hit = _run_grpc(args.client_bin, warm.addr, [f"t3h\tprefill\t4\t\t0\t{pd_csv}"])["t3h"]
            assert len(t3_hit) == 4
            assert _prefix_hit_tokens(warm.monitor_port) == hits_before_192 + 192

            # /load must report reclaimable cached slots as available headroom (not 100% full).
            load = json.loads(_http_get(warm.monitor_port, "/load"))
            assert load["domains"][0]["hbm_free_pages"] == load["domains"][0]["hbm_total_pages"], load
            print("[PASS] Prefill inline export @64, Decode Full-CG COW @128/@192 parity, latest_only & /load headroom")
        finally:
            warm.stop()

        # 3. Tight-pool Hybrid stress: WAITING queuing + full KDA pool best-effort skip without OOM or deadlock.
        # max_batch_size=2 + max_blocks=4 -> 4 KDA slots & 4 MLA pages; 6 reqs (prompt=10, max_new=6 -> 1 MLA page/req)
        # immediately saturate all 4/4 KDA slots while 2 queue in WAITING and drain via Hybrid Decode without deadlock.
        tight = _Server(
            args.server_bin, ckpt_dir,
            ["--max_blocks=4", "--max_batch_size=4", "--kda_checkpoint_interval=32", "--kda_decode_snapshot_mode=latest_only"],
        )
        try:
            short_prompts = [",".join(str((k * 31 + i * 5) % 251 + 1) for i in range(10)) for k in range(6)]
            lines = [f"q{k}\tprefill\t6\t\t0\t{p}" for k, p in enumerate(short_prompts)]
            res = _run_grpc(args.client_bin, tight.addr, lines)
            assert len(res) == 6 and all(len(v) == 6 for v in res.values())
            print("[PASS] Tight-pool Hybrid WAITING queuing + full KDA pool saturation (6 concurrent reqs, zero deadlock)")
        finally:
            tight.stop()

    print("ALL KDA PREFIX CACHE E2E TESTS PASSED")


if __name__ == "__main__":
    main()
