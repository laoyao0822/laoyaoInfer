"""Real multi-GPU NIXL KV transfer E2E verification driving compiled `laoyao-infer` instances.

Verifies:
1. Lazy NIXL import (disabled backend never imports `nixl`) and fail-fast on invalid backend.
2. 2-GPU Llama P(GPU 0) -> D(GPU 1) in both RDMA READ and RDMA WRITE directions with mismatched max_blocks (32 vs 64),
   covering partial tail pages, exact page multiples, and Radix shared prefix reuse.
3. 3-GPU multi-turn D->P prefix return (12 tokens) + P1->P2 PrefixPull (8 tokens) via BlockHash[].
4. 2-GPU Hybrid MLA + KDA (Mini-K3.1p) P(GPU 0) -> D(GPU 1) transferring both paged KV and live KDA LinearState slot.
5. 4-GPU TP=2 P(GPU 0,1) -> TP=2 D(GPU 2,3) multi-rank concurrent NIXL transfers.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
TESTS_WORKER_DIR = Path(__file__).resolve().parent
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from laoyao_infer.kv_transfer import create_transfer_backend
from test_gpu_worker import (
    PROMPT_A,
    PROMPT_B,
    build_synthetic_llama_weights,
    reference_greedy_generate,
    save_checkpoint,
)
from test_kimi_k3_e2e import (
    _runner_greedy_sequence,
    build_mini_k31p_checkpoint,
    save_mini_k31p_checkpoint,
)

PROMPT_EXACT = [3, 17, 42, 99, 7, 13, 55, 88]


def _find_free_port_base() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_lazy_import_and_fail_fast() -> None:
    assert "nixl" not in sys.modules, "nixl must stay lazy-imported until backend='nixl' is requested"
    try:
        create_transfer_backend("invalid-backend", "test-r0")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unsupported kv_transfer backend")
    assert "nixl" not in sys.modules
    print("[PASS] kv_transfer lazy import (zero nixl import when disabled) + fail-fast validation")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--laoyao-bin", type=Path, default=REPO_ROOT / "build" / "laoyao-infer")
    parser.add_argument("--e2e-bin", type=Path, default=REPO_ROOT / "build" / "kv_transfer_gpu_e2e_test")
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        raise RuntimeError(f"test_kv_transfer_gpu_e2e.py requires >= 4 CUDA GPUs (got {torch.cuda.device_count()})")

    test_lazy_import_and_fail_fast()

    device = torch.device("cuda", 0)
    with tempfile.TemporaryDirectory(prefix="laoyao_kv_xfer_gpu_e2e_") as td:
        tmp = Path(td)

        # 1. Synthetic Llama checkpoint & exact greedy references.
        llama_cfg, llama_weights = build_synthetic_llama_weights(seed=2026)
        llama_dir = tmp / "llama_tiny"
        save_checkpoint(llama_dir, llama_cfg, llama_weights, sharded=False)

        llama_ref_a = reference_greedy_generate(llama_weights, llama_cfg, PROMPT_A, max_new_tokens=6, device=device)
        llama_ref_b = reference_greedy_generate(llama_weights, llama_cfg, PROMPT_B, max_new_tokens=5, device=device)
        llama_ref_exact = reference_greedy_generate(
            llama_weights, llama_cfg, PROMPT_EXACT, max_new_tokens=5, device=device
        )
        turn2_prompt = list(PROMPT_A) + llama_ref_a[:2] + [71, 72]
        llama_ref_turn2 = reference_greedy_generate(
            llama_weights, llama_cfg, turn2_prompt, max_new_tokens=1, device=device
        )
        print(
            f"Llama refs: A={llama_ref_a}, B={llama_ref_b}, exact={llama_ref_exact}, turn2={llama_ref_turn2}"
        )

        # 2. Synthetic Mini-K3.1p (Hybrid MLA + KDA) checkpoint & single-GPU ModelRunner baseline.
        kimi_cfg, kimi_weights = build_mini_k31p_checkpoint(seed=2026)
        kimi_dir = tmp / "mini_k31p"
        save_mini_k31p_checkpoint(kimi_dir, kimi_cfg, kimi_weights)
        kimi_ref_a, _ = _runner_greedy_sequence(kimi_dir, PROMPT_A, num_new=6)
        torch.cuda.empty_cache()
        print(f"Mini-K3.1p single-GPU baseline ref: A={kimi_ref_a}")

        # 3. Drive real multi-process multi-GPU `laoyao-infer` instances via C++ gRPC harness.
        base_port = _find_free_port_base()
        if base_port > 60000:
            base_port = 29700
        cmd = [
            str(args.e2e_bin),
            str(args.laoyao_bin),
            sys.executable,
            str(PYTHON_ROOT),
            str(llama_dir),
            str(kimi_dir),
            ",".join(str(x) for x in llama_ref_a),
            ",".join(str(x) for x in llama_ref_b),
            ",".join(str(x) for x in llama_ref_exact),
            ",".join(str(x) for x in llama_ref_turn2),
            ",".join(str(x) for x in kimi_ref_a),
            str(base_port),
        ]
        subprocess.run(cmd, check=True)

    print("ALL REAL MULTI-GPU NIXL KV TRANSFER E2E TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
