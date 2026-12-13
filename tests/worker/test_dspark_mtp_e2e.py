"""End-to-end GPU + C++ laoyao-infer MTP / DSpark verification (Hybrid Eager/CG, KDA ckpt, Sampling, PD NIXL)."""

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
from typing import Any, Optional

import torch

TESTS_WORKER_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_kimi_k3_e2e import _write_safetensors, build_mini_k31p_checkpoint, save_mini_k31p_checkpoint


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


def build_mini_dspark_checkpoint(
    target_cfg: dict[str, Any],
    *,
    block_size: int = 7,
    seed: int = 2027,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Build a synthetic Mini-DSpark checkpoint matching Kimi-K3.1-Pro-DSpark schema verbatim."""
    text_cfg = target_cfg.get("text_config", target_cfg)
    h = int(text_cfg["hidden_size"])
    vocab = int(text_cfg["vocab_size"])
    num_layers = 2
    inter = h
    num_heads = 4
    num_kv_heads = 2
    head_dim = 64
    markov_rank = 32
    aux_ids = [2, 4]  # 1-indexed taps of 4-layer Mini-K3.1p (KDA layer 2 + MLA+DSA layer 4)

    cfg: dict[str, Any] = {
        "architectures": ["DSparkDraftModel"],
        "aux_hidden_state_layer_ids": aux_ids,
        "block_size": block_size,
        "draft_vocab_size": vocab,
        "dtype": "bfloat16",
        "enable_confidence_head": True,
        "full_attention_causal": True,
        "markov_head_type": "vanilla",
        "markov_rank": markov_rank,
        "mask_token_id": vocab - 1,
        "sample_from_anchor": True,
        "sliding_window_non_causal": False,
        "speculators_model_type": "dspark",
        "target_hidden_size": h,
        "tie_word_embeddings": False,
        "transformer_layer_config": {
            "attention_bias": False,
            "head_dim": head_dim,
            "hidden_act": "silu",
            "hidden_size": h,
            "intermediate_size": inter,
            "layer_types": ["sliding_attention"] * num_layers,
            "max_position_embeddings": 512,
            "model_type": "qwen3",
            "num_attention_heads": num_heads,
            "num_hidden_layers": num_layers,
            "num_key_value_heads": num_kv_heads,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "sliding_window": 128,
            "tie_word_embeddings": False,
            "use_sliding_window": True,
            "vocab_size": vocab,
        },
    }

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand_w(shape: tuple[int, ...], scale: float = 0.05) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    def ones_w(dim: int) -> torch.Tensor:
        return (0.9 + 0.2 * torch.rand((dim,), generator=gen, dtype=torch.float32)).to(torch.bfloat16)

    w: dict[str, torch.Tensor] = {
        "fc.weight": rand_w((h, len(aux_ids) * h)),
        "hidden_norm.weight": ones_w(h),
        "norm.weight": ones_w(h),
        "markov_head.markov_w1.weight": rand_w((vocab, markov_rank), 0.04),
        "markov_head.markov_w2.weight": rand_w((vocab, markov_rank), 0.04),
        # Verify confidence_head weights are cleanly ignored during load.
        "confidence_head.proj.weight": rand_w((1, h + markov_rank), 0.02),
        "confidence_head.proj.bias": rand_w((1,), 0.02),
    }
    for l_idx in range(num_layers):
        p = f"layers.{l_idx}"
        w[f"{p}.input_layernorm.weight"] = ones_w(h)
        w[f"{p}.post_attention_layernorm.weight"] = ones_w(h)
        w[f"{p}.self_attn.q_proj.weight"] = rand_w((num_heads * head_dim, h))
        w[f"{p}.self_attn.k_proj.weight"] = rand_w((num_kv_heads * head_dim, h))
        w[f"{p}.self_attn.v_proj.weight"] = rand_w((num_kv_heads * head_dim, h))
        w[f"{p}.self_attn.o_proj.weight"] = rand_w((h, num_heads * head_dim))
        w[f"{p}.self_attn.q_norm.weight"] = ones_w(head_dim)
        w[f"{p}.self_attn.k_norm.weight"] = ones_w(head_dim)
        w[f"{p}.mlp.gate_proj.weight"] = rand_w((inter, h))
        w[f"{p}.mlp.up_proj.weight"] = rand_w((inter, h))
        w[f"{p}.mlp.down_proj.weight"] = rand_w((h, inter))
    return cfg, w


def save_mini_dspark_checkpoint(ckpt_dir: Path, cfg: dict[str, Any], weights: dict[str, torch.Tensor]) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _write_safetensors(ckpt_dir / "model.safetensors", weights)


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
        role: str = "hybrid",
        dp_size: int = 1,
        tp_size: int = 1,
        ep_size: int = 1,
        cuda_visible: Optional[str] = None,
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
            f"--tp_size={tp_size}",
            f"--ep_size={ep_size}",
            f"--model_path={ckpt_dir}",
            f"--worker_python={sys.executable}",
            "--page_size=16",
            "--max_model_len=256",
            "--max_batch_size=8",
            "--max_batch_tokens=256",
            "--chunked_prefill_size=256",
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-bin", type=Path, default=REPO_ROOT / "build" / "laoyao-infer")
    parser.add_argument("--client-bin", type=Path, default=REPO_ROOT / "build" / "laoyao_grpc_client")
    args = parser.parse_args()

    ngpu = torch.cuda.device_count()
    assert ngpu >= 1, "CUDA GPU required"

    target_cfg, target_weights = build_mini_k31p_checkpoint(seed=101)
    dspark_cfg, dspark_weights = build_mini_dspark_checkpoint(target_cfg, block_size=7, seed=2027)

    # Short prompt (len=6 <= index_topk=8) & long prompt (len=72 > 64, crosses KDA checkpoint & DSA sparse path).
    prompt_short = [3, 17, 42, 99, 7, 13]
    prompt_long = [(7 * i + 3) % 251 + 1 for i in range(72)]
    followup = [(13 * i + 5) % 251 + 1 for i in range(8)]
    ps_csv = ",".join(map(str, prompt_short))
    pl_csv = ",".join(map(str, prompt_long))

    with tempfile.TemporaryDirectory(prefix="laoyao_dspark_mtp_e2e_") as td:
        target_dir = Path(td) / "mini_k31p"
        dspark_dir = Path(td) / "mini_dspark"
        save_mini_k31p_checkpoint(target_dir, target_cfg, target_weights)
        save_mini_dspark_checkpoint(dspark_dir, dspark_cfg, dspark_weights)

        # 1. Baseline K=0 (Full CG) reference outputs.
        base = _Server(
            args.server_bin,
            target_dir,
            ["--max_blocks=64", "--kda_checkpoint_interval=0", "--enable_cuda_graph=true", "--cuda_graph_capture_sizes=[1,2,4]"],
        )
        try:
            ref_short = _run_grpc(args.client_bin, base.addr, [f"rs\tprefill\t17\t\t0\t{ps_csv}"])["rs"][1]
            ref_long = _run_grpc(args.client_bin, base.addr, [f"rl\tprefill\t60\t\t0\t{pl_csv}"])["rl"][1]
            assert len(ref_short) == 17 and len(ref_long) == 60
        finally:
            base.stop()

        mtp_flags = [f"--speculative_model_path={dspark_dir}", "--num_speculative_tokens=7"]

        # 2. MTP Eager (K=7, max_in_flight_steps=2): greedy parity, max_new_tokens edge cases, EOS mid-step truncation.
        eager = _Server(args.server_bin, target_dir, ["--max_blocks=64", "--kda_checkpoint_interval=0", *mtp_flags])
        try:
            ref_mtp_short = _run_grpc(args.client_bin, eager.addr, [f"e-s17\tprefill\t17\t\t0\t{ps_csv}"])["e-s17"][1]
            assert len(ref_mtp_short) == 17 and ref_mtp_short[:8] == ref_short[:8]
            assert _run_grpc(args.client_bin, eager.addr, [f"e-s1\tprefill\t1\t\t0\t{ps_csv}"])["e-s1"][1] == ref_mtp_short[:1]
            assert _run_grpc(args.client_bin, eager.addr, [f"e-s5\tprefill\t5\t\t0\t{ps_csv}"])["e-s5"][1] == ref_mtp_short[:5]
            ref_mtp_long = _run_grpc(args.client_bin, eager.addr, [f"e-l60\tprefill\t60\t\t0\t{pl_csv}"])["e-l60"][1]
            assert len(ref_mtp_long) == 60 and ref_mtp_long[:4] == ref_long[:4]

            # EOS mid-step truncation: set EOS to ref_mtp_short[9], must stop cleanly at first occurrence with reason=EOS.
            eos_tok = ref_mtp_short[9]
            eos_idx = ref_mtp_short.index(eos_tok)
            eos_res = _run_grpc(
                args.client_bin,
                eager.addr,
                [f"e-eos\tprefill\t17\t{eos_tok}\t0\t{ps_csv}"],
                expect_reason="EOS",
            )
            assert eos_res["e-eos"][1] == ref_mtp_short[: eos_idx + 1]
            print("[PASS] MTP K=7 Eager greedy parity + max_new_tokens + EOS mid-step truncation")
        finally:
            eager.stop()

        prompt_turn2 = prompt_long + ref_mtp_long[:56] + followup  # len=136
        pt2_csv = ",".join(map(str, prompt_turn2))

        # 3. MTP Full CUDA Graph (Target Q=8 + Draft Full CG) + KDA 64/128 boundary ckpt + Mixed Sampling!
        cg = _Server(
            args.server_bin,
            target_dir,
            [
                "--max_blocks=64",
                "--kda_checkpoint_interval=64",
                "--kda_decode_snapshot_mode=latest_only",
                "--enable_cuda_graph=true",
                "--cuda_graph_capture_sizes=[1,2,4]",
                *mtp_flags,
            ],
        )
        try:
            # 3a. Single-request Full CG bit-exact parity vs Eager MTP (short & long).
            cg_s = _run_grpc(args.client_bin, cg.addr, [f"cg-s17\tprefill\t17\t\t0\t{ps_csv}"])["cg-s17"][1]
            assert cg_s == ref_mtp_short, f"CG short mismatch vs Eager MTP:\n{cg_s}\n{ref_mtp_short}"
            t1 = _run_grpc(args.client_bin, cg.addr, [f"cg-l60\tprefill\t60\t\t0\t{pl_csv}"])["cg-l60"][1]
            assert t1 == ref_mtp_long, f"CG long mismatch vs Eager MTP:\n{t1}\n{ref_mtp_long}"

            # 3b. Exact Decode @128 checkpoint continuation (prompt_long + t1[:57], len=129)
            #     hits the KDA @128 snapshot exported inside side-stream kda_recoverssm_commit!
            pcont_csv = ",".join(map(str, prompt_long + t1[:57]))
            t_cont = _run_grpc(args.client_bin, cg.addr, [f"cg-cont\tprefill\t3\t\t0\t{pcont_csv}"])["cg-cont"][1]
            hits_cont = _metric_value(cg.monitor_port, "laoyao_prefix_hit_tokens_total")
            assert hits_cont >= 128, f"expected >=128 prefix hit tokens from Decode KDA ckpt, got {hits_cont}"
            assert t_cont == t1[57:60], f"CG KDA @128 Decode ckpt continuation mismatch:\n{t_cont}\n{t1[57:60]}"

            # Multi-turn prompt sharing the same @128 Decode checkpoint + new followup suffix.
            t2 = _run_grpc(args.client_bin, cg.addr, [f"cg-t2\tprefill\t12\t\t0\t{pt2_csv}"])["cg-t2"][1]
            assert len(t2) == 12 and all(0 <= tok < 256 for tok in t2)
            hits = _metric_value(cg.monitor_port, "laoyao_prefix_hit_tokens_total")
            assert hits >= 256, f"expected >=256 cumulative prefix hit tokens, got {hits}"

            # 3c. Mixed Greedy + Temperature + Top-K + Top-P concurrent batch (hits CG bucket 4) + seeded determinism.
            det1 = _run_grpc(args.client_bin, cg.addr, [f"d1\tprefill\t17\t\t0\t{ps_csv}\t1.2,0.9,16,3030"])["d1"][1]
            det2 = _run_grpc(args.client_bin, cg.addr, [f"d2\tprefill\t17\t\t0\t{ps_csv}\t1.2,0.9,16,3030"])["d2"][1]
            assert len(det1) == 17 and det1 == det2, f"Stochastic MTP seeded mismatch:\n{det1}\n{det2}"
            mix = _run_grpc(
                args.client_bin,
                cg.addr,
                [
                    f"m-g\tprefill\t17\t\t0\t{ps_csv}",
                    f"m-t\tprefill\t17\t\t0\t{ps_csv}\t1.2,1.0,0,2026",
                    f"m-kp\tprefill\t17\t\t0\t{ps_csv}\t1.2,0.9,16,3030",
                ],
            )
            assert all(len(v[1]) == 17 and all(0 <= tok < 256 for tok in v[1]) for v in mix.values())
            assert mix["m-g"][1][:4] == ref_mtp_short[:4], f"mix m-g mismatch:\n{mix['m-g'][1]}\n{ref_mtp_short}"
            print(f"[PASS] MTP K=7 Full CG + KDA @128 boundary ckpt (hits={int(hits)}) + Mixed Stochastic Sampling")
        finally:
            cg.stop()

        # 3d. Full-quantized stack (MLA FP8_DS_MLA + DSA MXFP4 + KDA BF16 + Draft SWA FP8_E4M3) with Full CG!
        q_cg = _Server(
            args.server_bin,
            target_dir,
            [
                "--max_blocks=64",
                "--kda_checkpoint_interval=64",
                "--kda_decode_snapshot_mode=latest_only",
                "--enable_cuda_graph=true",
                "--cuda_graph_capture_sizes=[1,2,4]",
                "--kv_cache_dtype=fp8_ds_mla",
                "--indexer_kv_dtype=mxfp4",
                "--linear_state_dtype=bf16",
                "--draft_kv_cache_dtype=fp8_e4m3",
                *mtp_flags,
            ],
        )
        try:
            q_s1 = _run_grpc(args.client_bin, q_cg.addr, [f"qs1\tprefill\t17\t\t0\t{ps_csv}"])["qs1"][1]
            q_s2 = _run_grpc(args.client_bin, q_cg.addr, [f"qs2\tprefill\t17\t\t0\t{ps_csv}"])["qs2"][1]
            assert len(q_s1) == 17 and q_s1 == q_s2 and all(0 <= tok < 256 for tok in q_s1)
            q_l = _run_grpc(args.client_bin, q_cg.addr, [f"ql\tprefill\t60\t\t0\t{pl_csv}"])["ql"][1]
            assert len(q_l) == 60 and all(0 <= tok < 256 for tok in q_l)
            q_cont_csv = ",".join(map(str, prompt_long + q_l[:57]))
            q_c1 = _run_grpc(args.client_bin, q_cg.addr, [f"qc1\tprefill\t3\t\t0\t{q_cont_csv}"])["qc1"][1]
            q_c2 = _run_grpc(args.client_bin, q_cg.addr, [f"qc2\tprefill\t3\t\t0\t{q_cont_csv}"])["qc2"][1]
            q_hits = _metric_value(q_cg.monitor_port, "laoyao_prefix_hit_tokens_total")
            assert q_hits >= 256 and len(q_c1) == 3 and q_c1 == q_c2 and all(0 <= tok < 256 for tok in q_c1), (
                f"Quantized KDA BF16 + Draft SWA FP8 @128 ckpt check failed: hits={q_hits}, c1={q_c1}, c2={q_c2}"
            )
            print(f"[PASS] MTP K=7 Full CG All-Quantized (FP8_DS_MLA + MXFP4 + KDA BF16 + Draft SWA FP8, hits={int(q_hits)})")
        finally:
            q_cg.stop()

        # 4. Multi-GPU TP=2 Full CG + 2-GPU PD NIXL Disaggregation (role=prefill context_kv_only -> role=decode).
        if ngpu >= 2:
            tp2 = _Server(
                args.server_bin,
                target_dir,
                [
                    "--max_blocks=64",
                    "--kda_checkpoint_interval=0",
                    "--enable_cuda_graph=true",
                    "--cuda_graph_capture_sizes=[1,2,4]",
                    *mtp_flags,
                ],
                tp_size=2,
            )
            try:
                tp2_s = _run_grpc(args.client_bin, tp2.addr, [f"tp2-s\tprefill\t17\t\t0\t{ps_csv}"])["tp2-s"][1]
                assert len(tp2_s) == 17 and tp2_s[:8] == ref_mtp_short[:8]
                tp2_mix = _run_grpc(
                    args.client_bin,
                    tp2.addr,
                    [
                        f"tp2-g\tprefill\t17\t\t0\t{ps_csv}",
                        f"tp2-t\tprefill\t17\t\t0\t{ps_csv}\t1.2,0.9,16,3030",
                    ],
                )
                assert all(len(v[1]) == 17 for v in tp2_mix.values())
                print("[PASS] MTP K=7 TP=2 Full CG (Target + Draft + Stochastic Markov lockstep)")
            finally:
                tp2.stop()

            # 2-GPU PD: GPU 0 Prefill (context_kv_only=True) -> NIXL RDMA -> GPU 1 Decode (Full CG K=7).
            p_srv = _Server(
                args.server_bin,
                target_dir,
                [
                    "--max_blocks=64",
                    "--kda_checkpoint_interval=0",
                    "--kv_transfer_backend=nixl",
                    "--kv_transfer_instance_id=mtp-p",
                    *mtp_flags,
                ],
                role="prefill",
                cuda_visible="0",
            )
            d_srv = _Server(
                args.server_bin,
                target_dir,
                [
                    "--max_blocks=64",
                    "--kda_checkpoint_interval=0",
                    "--enable_cuda_graph=true",
                    "--cuda_graph_capture_sizes=[1,2,4]",
                    "--kv_transfer_backend=nixl",
                    "--kv_transfer_instance_id=mtp-d",
                    *mtp_flags,
                ],
                role="decode",
                cuda_visible="1",
            )
            try:
                pd_s = _run_grpc(args.client_bin, p_srv.addr, [f"pd-s\tprefill\t17\t\t0\t{ps_csv}"], decode_addr=d_srv.addr)["pd-s"][1]
                pd_l = _run_grpc(args.client_bin, p_srv.addr, [f"pd-l\tprefill\t30\t\t0\t{pl_csv}"], decode_addr=d_srv.addr)["pd-l"][1]
                assert pd_s == ref_mtp_short, f"PD short mismatch:\n{pd_s}\n{ref_mtp_short}"
                assert pd_l == ref_mtp_long[:30], f"PD long mismatch:\n{pd_l}\n{ref_mtp_long[:30]}"
                print("[PASS] MTP K=7 2-GPU PD NIXL Disaggregation (Prefill context_kv_only -> Decode Full CG)")
            finally:
                d_srv.stop()
                p_srv.stop()

    print("ALL DSPARK MTP E2E TESTS PASSED")


if __name__ == "__main__":
    main()
