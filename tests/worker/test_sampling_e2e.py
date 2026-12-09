"""GPU unit + C++ laoyao-infer Hybrid gRPC SamplingParams verification."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading

import torch

TESTS_WORKER_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import SamplingParams
from laoyao_infer.layers.sampler import Sampler, _uniform_from_seed_pos
from laoyao_infer.worker.request_slots import RequestSlots
from test_kimi_k3_e2e import PROMPT_A, PROMPT_B, build_mini_k31p_checkpoint, save_mini_k31p_checkpoint


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_sampler_and_slots_gpu_unit() -> None:
    ps = init_parallel_state(rank=0, world_size=1)
    try:
        dev = torch.device("cuda", 0)
        sampler = Sampler()
        slots = RequestSlots(max_reqs=16, device=dev)

        # 1. Fail-fast validation & stateless Murmur3 uniform range.
        for bad in (
            SamplingParams(temperature=-0.1),
            SamplingParams(temperature=float("nan")),
            SamplingParams(top_p=0.0),
            SamplingParams(top_p=1.5),
            SamplingParams(top_k=-1),
        ):
            try:
                slots.add_request("bad", [1], sampling=bad)
                raise AssertionError(f"expected ValueError for {bad}")
            except ValueError:
                pass

        seeds = torch.tensor([0, 0, -987654321012345678, (1 << 63) - 1], dtype=torch.int64, device=dev)
        pos = torch.tensor([0, 1, 10, 10], dtype=torch.int32, device=dev)
        u = _uniform_from_seed_pos(seeds, pos)
        assert u.dtype == torch.float32 and ((u >= 0.0) & (u < 1.0)).all() and 0.0 < u[0].item() != u[1].item()

        # 2. 4 SM103 AOT regimes (mixed greedy+stochastic, zero-sync, nucleus/top-k bounds, batch-order invariance).
        v = 1024
        row = torch.full((v,), -20.0, dtype=torch.bfloat16, device=dev)
        row[10:18] = torch.tensor([6.0, 5.4, 5.1, 4.8, 4.5, 4.2, 3.9, 3.6], dtype=torch.bfloat16, device=dev)

        s_g = slots.add_request("g", [1], sampling=SamplingParams(temperature=0.0))
        s_k1 = slots.add_request("k1", [1], sampling=SamplingParams(temperature=1.2, top_p=0.9, top_k=1, seed=7))
        s_gb = slots.add_request("gb", [1], sampling=SamplingParams(temperature=0.9, top_p=1.0, top_k=0, seed=1234))
        s_tp = slots.add_request("tp", [1], sampling=SamplingParams(temperature=1.0, top_p=0.5, top_k=0, seed=5678))
        s_tk = slots.add_request("tk", [1], sampling=SamplingParams(temperature=1.0, top_p=1.0, top_k=4, seed=9012))

        def draw(req_slots: list[int], positions: list[int]) -> list[int]:
            meta = slots.sampling_metadata(req_slots, positions)
            logits = row.unsqueeze(0).expand(len(req_slots), v).contiguous()
            prev = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                out = sampler(logits, output_rank=0, meta=meta)
            finally:
                torch.cuda.set_sync_debug_mode(prev)
            return out.tolist()

        # Regime 1: Pure Greedy (top_k == 1 normalized to greedy, zero GPU metadata allocation).
        assert slots.sampling_metadata([s_g, s_k1], [10, 10]).all_greedy
        assert draw([s_g, s_k1], [10, 10]) == [10, 10]

        # Regime 2: Temperature-only Gumbel-Max + determinism & batch-size invariance.
        m2 = slots.sampling_metadata([s_g, s_gb], [10, 10])
        assert not m2.all_greedy and not m2.any_top_p and not m2.any_top_k
        gb_draws = [draw([s_g, s_gb], [p, p]) for p in range(10, 42)]
        assert all(x[0] == 10 for x in gb_draws) and len({x[1] for x in gb_draws}) >= 3
        assert [x[1] for x in gb_draws] == [draw([s_gb], [p])[0] for p in range(10, 42)]

        # Regime 3: Top-P (nucleus = {10, 11}) & Regime 4: Top-K=4 ({10..13}) + reverse batch-order invariance.
        m3 = slots.sampling_metadata([s_g, s_tp], [10, 10])
        assert not m3.all_greedy and m3.any_top_p and not m3.any_top_k
        tp_draws = [draw([s_g, s_tp], [p, p]) for p in range(10, 50)]
        assert all(x[0] == 10 and x[1] in (10, 11) for x in tp_draws) and {x[1] for x in tp_draws} == {10, 11}

        assert slots.sampling_metadata([s_g, s_tp, s_tk], [10, 10, 10]).any_top_k
        tk_draws = [draw([s_g, s_tp, s_tk], [p, p, p]) for p in range(10, 60)]
        assert all(x[0] == 10 and x[1] in (10, 11) and x[2] in (10, 11, 12, 13) for x in tk_draws)
        assert len({x[2] for x in tk_draws}) >= 3
        assert draw([s_tk, s_tp, s_g], [25, 25, 25]) == list(reversed(draw([s_g, s_tp, s_tk], [25, 25, 25])))

        # 3. Cleanup resets freed slots back to greedy defaults.
        slots.free_requests(["g", "k1", "gb", "tp", "tk"])
        assert slots.active_count == 0 and slots.sampling_metadata([slots.add_request("r", [1])], [1]).all_greedy
        print("[PASS] Sampler + RequestSlots GPU unit (4 AOT regimes, zero-sync, determinism, bounds, reset)")
    finally:
        ps.destroy()


def _run_grpc(client_bin: Path, addr: str, lines: list[str]) -> dict[str, list[int]]:
    proc = subprocess.run([str(client_bin), addr], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
    out: dict[str, list[int]] = {}
    for raw in proc.stdout.splitlines():
        rid, reason, handoff, _ttft, _total, toks_csv = raw.split("\t")
        assert reason == "LENGTH" and handoff == "0", raw
        out[rid] = [int(x) for x in toks_csv.split(",") if x]
    return out


def _run_grpc_hybrid_sampling_e2e(server_bin: Path, client_bin: Path, ckpt_dir: Path, tp_size: int) -> None:
    env = {**os.environ, "PYTHONPATH": f"{PYTHON_ROOT}:{os.environ.get('PYTHONPATH', '')}", "PYTHONUNBUFFERED": "1"}
    cmd = [
        str(server_bin), "--listen=127.0.0.1:0", "--role=hybrid", "--dp_size=1", f"--tp_size={tp_size}", "--ep_size=1",
        f"--model_path={ckpt_dir}", f"--worker_python={sys.executable}", "--page_size=4", "--max_model_len=256",
        "--max_blocks=64", "--max_batch_size=16", "--max_batch_tokens=256", "--chunked_prefill_size=6",
        "--max_in_flight_steps=2", "--enable_cuda_graph=true", "--cuda_graph_capture_sizes=[1,2,4]",
        f"--master_port={_free_port()}", "--handshake_timeout_ms=90000",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert proc.stdout is not None
    port = 0
    for line in proc.stdout:
        if m := re.search(r"laoyao-infer ready:.*\(port=(\d+)\)", line):
            port = int(m.group(1))
            break
    assert port > 0, f"laoyao-infer exited early (rc={proc.wait(timeout=30)})"
    threading.Thread(target=lambda: list(proc.stdout), daemon=True).start()

    addr = f"127.0.0.1:{port}"
    pa, pb = ",".join(map(str, PROMPT_A)), ",".join(map(str, PROMPT_B))
    try:
        # 1. Greedy vs top_k=1 parity.
        greedy = _run_grpc(client_bin, addr, [f"g1\tprefill\t8\t\t0\t{pa}"])["g1"]
        assert len(greedy) == 8
        assert _run_grpc(client_bin, addr, [f"k1\tprefill\t8\t\t0\t{pa}\t1.2,0.9,1,99"])["k1"] == greedy

        # 2. Seeded determinism for Gumbel / Top-P / Top-K+Top-P + seed sensitivity.
        saved: dict[str, list[int]] = {}
        for name, sp in (("gb", "1.5,1.0,0,2026"), ("tp", "1.5,0.85,0,2026"), ("tk", "1.5,0.9,16,2026")):
            t1 = _run_grpc(client_bin, addr, [f"{name}-1\tprefill\t8\t\t0\t{pa}\t{sp}"])[f"{name}-1"]
            t2 = _run_grpc(client_bin, addr, [f"{name}-2\tprefill\t8\t\t0\t{pa}\t{sp}"])[f"{name}-2"]
            assert len(t1) == 8 and t1 == t2 and all(0 <= x < 256 for x in t1), f"{name}: {t1} vs {t2}"
            saved[name] = t1
        assert _run_grpc(client_bin, addr, [f"d\tprefill\t8\t\t0\t{pa}\t1.5,1.0,0,777777"])["d"] != saved["gb"]

        # 3. Concurrent 4-stream mixed batch (Greedy + Gumbel + Top-P + Top-K+Top-P) hitting Full CUDA Graph.
        mix = _run_grpc(client_bin, addr, [
            f"m-g\tprefill\t8\t\t0\t{pa}",
            f"m-gb\tprefill\t8\t\t0\t{pa}\t1.5,1.0,0,2026",
            f"m-tp\tprefill\t8\t\t0\t{pb}\t1.2,0.85,0,3030",
            f"m-tk\tprefill\t8\t\t0\t{pb}\t1.2,0.9,16,4040",
        ])
        assert all(len(v) == 8 and all(0 <= x < 256 for x in v) for v in mix.values())
        assert mix["m-g"][0] == greedy[0]

        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == 0
        print(f"[PASS] C++ laoyao-infer Hybrid + Full CUDA Graph gRPC Sampling E2E (TP={tp_size})")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=15)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-bin", type=Path, default=REPO_ROOT / "build" / "laoyao-infer")
    parser.add_argument("--client-bin", type=Path, default=REPO_ROOT / "build" / "laoyao_grpc_client")
    args = parser.parse_args()

    ngpu = torch.cuda.device_count()
    assert ngpu >= 1
    test_sampler_and_slots_gpu_unit()
    torch.cuda.empty_cache()

    cfg, weights = build_mini_k31p_checkpoint(seed=101)
    with tempfile.TemporaryDirectory(prefix="laoyao_sampling_e2e_") as td:
        ckpt_dir = Path(td) / "mini_k31p"
        save_mini_k31p_checkpoint(ckpt_dir, cfg, weights)
        _run_grpc_hybrid_sampling_e2e(args.server_bin, args.client_bin, ckpt_dir, tp_size=2 if ngpu >= 2 else 1)

    print("ALL SAMPLING E2E TESTS PASSED")


if __name__ == "__main__":
    main()
