"""Real GPU verification for Stage 3a Python GPU Worker (1-GPU, TP=2 NCCL, sharded/tied weights, and C++ IPC E2E).

Uses only stdlib + torch + safetensors (zero extra dependencies).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
from typing import Any

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CacheGroupKind,
    CachedRequestExec,
    ExecutionKind,
    ExecutionPlan,
    FullSlotDelta,
    GroupSlotDelta,
    KVInitPlan,
    LocalPoolAllocation,
    NewRequestExec,
    PoolTier,
)
from laoyao_infer.kv_pool import KVPoolStore, PoolLayoutSpec
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig


PROMPT_A = [3, 17, 42, 99, 7, 13, 55, 88, 12, 21]
PROMPT_B = [3, 17, 42, 99, 61, 77]  # 与 PROMPT_A 共享前 4 个 token（完整 1 页 page_size=4）


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_synthetic_llama_weights(
    seed: int = 2026,
    tie_word_embeddings: bool = False,
    attention_bias: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    cfg: dict[str, Any] = {
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 256,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tie_word_embeddings,
        "attention_bias": attention_bias,
        "torch_dtype": "bfloat16" if dtype == torch.bfloat16 else "float32",
    }
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    hq = cfg["num_attention_heads"]
    hkv = cfg["num_key_value_heads"]
    d = cfg["head_dim"]
    v = cfg["vocab_size"]

    def w(shape: tuple[int, ...], scale: float = 0.12) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype)

    weights: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": w((v, h), 0.25),
        "model.norm.weight": (0.8 + 0.4 * torch.rand((h,), generator=gen, dtype=torch.float32)).to(dtype),
    }
    if not tie_word_embeddings:
        weights["lm_head.weight"] = w((v, h), 0.25)

    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = (0.8 + 0.4 * torch.rand((h,), generator=gen)).to(dtype)
        weights[f"{p}.post_attention_layernorm.weight"] = (0.8 + 0.4 * torch.rand((h,), generator=gen)).to(dtype)
        weights[f"{p}.self_attn.q_proj.weight"] = w((hq * d, h))
        weights[f"{p}.self_attn.k_proj.weight"] = w((hkv * d, h))
        weights[f"{p}.self_attn.v_proj.weight"] = w((hkv * d, h))
        if attention_bias:
            weights[f"{p}.self_attn.q_proj.bias"] = w((hq * d,), 0.05)
            weights[f"{p}.self_attn.k_proj.bias"] = w((hkv * d,), 0.05)
            weights[f"{p}.self_attn.v_proj.bias"] = w((hkv * d,), 0.05)
        weights[f"{p}.self_attn.o_proj.weight"] = w((h, hq * d))
        weights[f"{p}.mlp.gate_proj.weight"] = w((inter, h))
        weights[f"{p}.mlp.up_proj.weight"] = w((inter, h))
        weights[f"{p}.mlp.down_proj.weight"] = w((h, inter))
    return cfg, weights


_ST_DTYPE = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
}


def _write_safetensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    """Write a standard .safetensors file using pure PyTorch + stdlib (no numpy dependency)."""
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        t = tensor.detach().cpu().contiguous()
        nbytes = t.numel() * t.element_size()
        raw = ctypes.string_at(t.data_ptr(), nbytes)
        header[name] = {
            "dtype": _ST_DTYPE[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        chunks.append(raw)
        offset += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def save_checkpoint(model_dir: Path, cfg: dict[str, Any], weights: dict[str, torch.Tensor], sharded: bool = False) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if not sharded:
        _write_safetensors(weights, model_dir / "model.safetensors")
        return

    keys = sorted(weights.keys())
    mid = len(keys) // 2
    part1 = {k: weights[k] for k in keys[:mid]}
    part2 = {k: weights[k] for k in keys[mid:]}
    _write_safetensors(part1, model_dir / "model-00001-of-00002.safetensors")
    _write_safetensors(part2, model_dir / "model-00002-of-00002.safetensors")
    weight_map = {k: "model-00001-of-00002.safetensors" for k in part1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in part2})
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (model_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")


@torch.inference_mode()
def reference_forward_logits(
    weights: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    token_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Unpaged single-sequence pure PyTorch Llama forward returning last-token logits."""
    dtype = torch.bfloat16 if cfg["torch_dtype"] == "bfloat16" else torch.float32
    w = {k: v.to(device=device, dtype=dtype) for k, v in weights.items()}
    eps = float(cfg["rms_norm_eps"])
    hq = int(cfg["num_attention_heads"])
    hkv = int(cfg["num_key_value_heads"])
    d = int(cfg["head_dim"])
    base = float(cfg["rope_theta"])
    seq_len = len(token_ids)

    inv_freq = 1.0 / (base ** (torch.arange(0, d, 2, device=device, dtype=torch.float32) / d))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(dtype).unsqueeze(1)  # [S, 1, D/2]
    sin = freqs.sin().to(dtype).unsqueeze(1)

    def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(dtype) * weight

    def rope(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

    x = F.embedding(torch.tensor(token_ids, dtype=torch.long, device=device), w["model.embed_tokens.weight"])
    for i in range(int(cfg["num_hidden_layers"])):
        p = f"model.layers.{i}"
        xn = rms_norm(x, w[f"{p}.input_layernorm.weight"])
        q = F.linear(xn, w[f"{p}.self_attn.q_proj.weight"], w.get(f"{p}.self_attn.q_proj.bias")).view(seq_len, hq, d)
        k = F.linear(xn, w[f"{p}.self_attn.k_proj.weight"], w.get(f"{p}.self_attn.k_proj.bias")).view(seq_len, hkv, d)
        v = F.linear(xn, w[f"{p}.self_attn.v_proj.weight"], w.get(f"{p}.self_attn.v_proj.bias")).view(seq_len, hkv, d)
        q, k = rope(q), rope(k)
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            scale=1.0 / math.sqrt(d),
            is_causal=(seq_len > 1),
            enable_gqa=(hq != hkv),
        )
        attn = attn.squeeze(0).transpose(0, 1).reshape(seq_len, hq * d)
        x = x + F.linear(attn, w[f"{p}.self_attn.o_proj.weight"])

        xm = rms_norm(x, w[f"{p}.post_attention_layernorm.weight"])
        gate = F.linear(xm, w[f"{p}.mlp.gate_proj.weight"])
        up = F.linear(xm, w[f"{p}.mlp.up_proj.weight"])
        x = x + F.linear(F.silu(gate) * up, w[f"{p}.mlp.down_proj.weight"])

    x = rms_norm(x, w["model.norm.weight"])
    lm_w = w["model.embed_tokens.weight"] if cfg["tie_word_embeddings"] else w["lm_head.weight"]
    return F.linear(x[-1:], lm_w)[0]


def reference_greedy_generate(
    weights: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    prompt: list[int],
    max_new_tokens: int,
    device: torch.device,
) -> list[int]:
    seq = list(prompt)
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = reference_forward_logits(weights, cfg, seq, device)
        tok = int(torch.argmax(logits, dim=-1).item())
        out.append(tok)
        seq.append(tok)
    return out


def _run_standard_scenario(runner: ModelRunner, rank: int, output_rank: int) -> dict[str, list[int]]:
    """Run Chunked Prefill + Shared Prefix + Mixed Batch + Multi-Page Decode + Dummy + Cleanup + Re-entry."""
    spec = runner.probe_worker_spec()
    assert spec.rank == rank
    assert spec.page_size == 4
    assert len(spec.groups) == 1 and spec.groups[0].kind == CacheGroupKind.FULL
    assert len(spec.pools) == 1 and spec.pools[0].available_blocks == 64

    runner.init_kv(KVInitPlan(rank=rank, cache_namespace="test", page_size=4, pools=[LocalPoolAllocation(0, 64)]))

    gen_a: list[int] = []
    gen_b: list[int] = []
    gen_a_reentry: list[int] = []

    def check_out(out, expected_ids: list[str] | None = None):
        if rank != output_rank:
            assert out is None, f"non-output rank {rank} must return None"
            return None
        assert out is not None
        if expected_ids is not None:
            assert [it.request_id for it in out.items] == expected_ids
        return {it.request_id: it for it in out.items}

    # Step 1: A Chunked Prefill [0, 6), sample=False, pages [0, 1]
    out1 = runner.execute_plan(
        ExecutionPlan(
            step_id=1,
            rank=rank,
            kind=ExecutionKind.PREFILL,
            new_requests=[
                NewRequestExec("A", PROMPT_A, 6, [], 0, 6, False, [GroupSlotDelta(0, 0, FullSlotDelta([0, 1]))])
            ],
        )
    )
    m1 = check_out(out1, ["A"])
    if m1 is not None:
        assert m1["A"].confirmed_end == 6 and m1["A"].output_tokens == []

    # Step 2: A Chunked Prefill [6, 10), sample=True, appended page [2] -> samples A[0]
    out2 = runner.execute_plan(
        ExecutionPlan(
            step_id=2,
            rank=rank,
            kind=ExecutionKind.PREFILL,
            cached_requests=[
                CachedRequestExec("A", 6, 10, True, [GroupSlotDelta(0, 0, FullSlotDelta([2]))])
            ],
        )
    )
    m2 = check_out(out2, ["A"])
    if m2 is not None:
        assert m2["A"].confirmed_end == 10 and len(m2["A"].output_tokens) == 1
        gen_a.extend(m2["A"].output_tokens)

    # Step 3: Mixed batch — B Shared-Prefix Prefill [4, 6) sharing page 0 + A Decode [10, 11) (zero-H2D!)
    out3 = runner.execute_plan(
        ExecutionPlan(
            step_id=3,
            rank=rank,
            kind=ExecutionKind.PREFILL,
            new_requests=[
                NewRequestExec("B", PROMPT_B, 5, [], 4, 6, True, [GroupSlotDelta(0, 0, FullSlotDelta([0, 3]))])
            ],
            cached_requests=[CachedRequestExec("A", 10, 11, True, [])],
        )
    )
    m3 = check_out(out3, ["B", "A"])
    if m3 is not None:
        gen_b.extend(m3["B"].output_tokens)
        gen_a.extend(m3["A"].output_tokens)

    # Steps 4..6: Pure Batched Decode crossing page boundaries (A: 11->12->13(page 4)->14, B: 6->7->8->9(page 5))
    decode_steps = [
        (4, 11, 12, [], 6, 7, []),
        (5, 12, 13, [4], 7, 8, []),
        (6, 13, 14, [], 8, 9, [5]),
    ]
    for step_id, a_beg, a_end, a_pages, b_beg, b_end, b_pages in decode_steps:
        out = runner.execute_plan(
            ExecutionPlan(
                step_id=step_id,
                rank=rank,
                kind=ExecutionKind.DECODE,
                cached_requests=[
                    CachedRequestExec(
                        "A", a_beg, a_end, True, [GroupSlotDelta(0, 0, FullSlotDelta(a_pages))] if a_pages else []
                    ),
                    CachedRequestExec(
                        "B", b_beg, b_end, True, [GroupSlotDelta(0, 0, FullSlotDelta(b_pages))] if b_pages else []
                    ),
                ],
            )
        )
        m = check_out(out, ["A", "B"])
        if m is not None:
            gen_a.extend(m["A"].output_tokens)
            gen_b.extend(m["B"].output_tokens)

    # Step 7: DUMMY step (must use reserved slot 0 / block 0 without touching A or B)
    out_dummy = runner.execute_plan(ExecutionPlan(step_id=7, rank=rank, kind=ExecutionKind.DUMMY))
    assert out_dummy is None

    # Step 8: Post-Dummy Decode verifying KV cache integrity (A: 14->15, B: 9->10)
    out8 = runner.execute_plan(
        ExecutionPlan(
            step_id=8,
            rank=rank,
            kind=ExecutionKind.DECODE,
            cached_requests=[
                CachedRequestExec("A", 14, 15, True, []),
                CachedRequestExec("B", 9, 10, True, []),
            ],
        )
    )
    m8 = check_out(out8, ["A", "B"])
    if m8 is not None:
        gen_a.extend(m8["A"].output_tokens)
        gen_b.extend(m8["B"].output_tokens)

    # Step 9: CLEANUP freeing A and B
    out_cleanup = runner.execute_plan(
        ExecutionPlan(step_id=9, rank=rank, kind=ExecutionKind.CLEANUP, finished_request_ids=["A", "B"])
    )
    assert out_cleanup is None
    assert runner.request_slots.active_count == 0

    # Step 10: Re-entry of request_id "A" reusing freed slot & pages
    out10 = runner.execute_plan(
        ExecutionPlan(
            step_id=10,
            rank=rank,
            kind=ExecutionKind.PREFILL,
            new_requests=[
                NewRequestExec("A", PROMPT_A, 2, [], 0, 10, True, [GroupSlotDelta(0, 0, FullSlotDelta([0, 1, 2]))])
            ],
        )
    )
    m10 = check_out(out10, ["A"])
    if m10 is not None:
        gen_a_reentry.extend(m10["A"].output_tokens)

    return {"A": gen_a, "B": gen_b, "A_reentry": gen_a_reentry}


def test_single_gpu_model_runner(model_dir: Path, ref_a: list[int], ref_b: list[int]) -> None:
    init_parallel_state(rank=0, world_size=1, tp_size=1)
    runner = ModelRunner(
        WorkerConfig(model_path=str(model_dir), page_size=4, max_reqs=16, max_model_len=256, max_blocks=64),
        output_rank=0,
    )
    res = _run_standard_scenario(runner, rank=0, output_rank=0)
    assert res["A"] == ref_a[:6], f"1-GPU A mismatch: got {res['A']} vs ref {ref_a[:6]}"
    assert res["B"] == ref_b[:5], f"1-GPU B mismatch: got {res['B']} vs ref {ref_b[:5]}"
    assert res["A_reentry"] == ref_a[:1], f"1-GPU A re-entry mismatch: got {res['A_reentry']} vs ref {ref_a[:1]}"
    print("[PASS] 1-GPU ModelRunner (Chunked Prefill + Shared Prefix + Mixed + Decode + Dummy + Cleanup + Re-entry)")


def _tp2_worker_fn(rank: int, model_dir_str: str, master_port: int, ref_a: list[int], ref_b: list[int]) -> None:
    ps = init_parallel_state(
        rank=rank,
        world_size=2,
        tp_size=2,
        master_addr="127.0.0.1",
        master_port=str(master_port),
    )
    try:
        runner = ModelRunner(
            WorkerConfig(model_path=model_dir_str, page_size=4, max_reqs=16, max_model_len=256, max_blocks=64),
            output_rank=0,
        )
        res = _run_standard_scenario(runner, rank=rank, output_rank=0)
        # 验证两卡 last_sampled_token 在最终步后完全一致（由 GreedySampler TP broadcast 保障）。
        slot_a = runner.request_slots.get_slot("A")
        tok_local = int(runner.request_slots.last_sampled_token[slot_a].item())
        assert tok_local == ref_a[0], f"rank {rank} last_sampled_token mismatch: {tok_local} vs {ref_a[0]}"
        if rank == 0:
            assert res["A"] == ref_a[:6], f"TP=2 A mismatch: got {res['A']} vs ref {ref_a[:6]}"
            assert res["B"] == ref_b[:5], f"TP=2 B mismatch: got {res['B']} vs ref {ref_b[:5]}"
            assert res["A_reentry"] == ref_a[:1], f"TP=2 A re-entry mismatch: got {res['A_reentry']} vs ref {ref_a[:1]}"
    finally:
        ps.destroy()


def test_tp2_model_runner(model_dir: Path, ref_a: list[int], ref_b: list[int]) -> None:
    if torch.cuda.device_count() < 2:
        print("[SKIP] TP=2 test requires >= 2 GPUs")
        return
    port = _find_free_port()
    mp.spawn(_tp2_worker_fn, args=(str(model_dir), port, ref_a, ref_b), nprocs=2, join=True)
    print("[PASS] TP=2 2-GPU NCCL ModelRunner numerical equivalence vs unpaged PyTorch reference")


def test_sharded_tied_bias_checkpoint(tmp_root: Path) -> None:
    cfg, weights = build_synthetic_llama_weights(seed=777, tie_word_embeddings=True, attention_bias=True)
    ckpt_dir = tmp_root / "llama_sharded_tied"
    save_checkpoint(ckpt_dir, cfg, weights, sharded=True)

    device = torch.device("cuda", 0)
    ref = reference_greedy_generate(weights, cfg, PROMPT_A, max_new_tokens=3, device=device)

    init_parallel_state(rank=0, world_size=1, tp_size=1)
    runner = ModelRunner(
        WorkerConfig(model_path=str(ckpt_dir), page_size=4, max_reqs=8, max_model_len=128, max_blocks=32),
        output_rank=0,
    )
    _ = runner.probe_worker_spec()
    runner.init_kv(KVInitPlan(rank=0, cache_namespace="sharded", page_size=4, pools=[LocalPoolAllocation(0, 32)]))

    out1 = runner.execute_plan(
        ExecutionPlan(
            step_id=1,
            rank=0,
            kind=ExecutionKind.PREFILL,
            new_requests=[
                NewRequestExec("S", PROMPT_A, 3, [], 0, 10, True, [GroupSlotDelta(0, 0, FullSlotDelta([0, 1, 2]))])
            ],
        )
    )
    out2 = runner.execute_plan(
        ExecutionPlan(step_id=2, rank=0, kind=ExecutionKind.DECODE, cached_requests=[CachedRequestExec("S", 10, 11, True)])
    )
    out3 = runner.execute_plan(
        ExecutionPlan(step_id=3, rank=0, kind=ExecutionKind.DECODE, cached_requests=[CachedRequestExec("S", 11, 12, True)])
    )
    assert out1 is not None and out2 is not None and out3 is not None
    got = out1.items[0].output_tokens + out2.items[0].output_tokens + out3.items[0].output_tokens
    assert got == ref, f"sharded/tied/bias mismatch: got {got} vs ref {ref}"
    runner.close()
    print("[PASS] 2-shard safetensors index + tie_word_embeddings + attention_bias")


def test_shared_pinned_dram_kv_pool_and_model_runner(model_dir: Path, ref_a: list[int]) -> None:
    """Verify Layer-First KVPoolStore, memfd + mmap + cudaHostRegister + mlock, and ModelRunner shared DRAM init."""
    import mmap as py_mmap

    device = torch.device("cuda", 0)
    num_layers = 2
    page_bytes = 2 * 4 * 2 * 32 * 2  # 2(K/V) * page_size(4) * H_kv(2) * D(32) * bf16(2B) = 1024 B
    dram_blocks = 16
    total_bytes = dram_blocks * num_layers * page_bytes

    fd = os.memfd_create("laoyao_gpu_pool_test", os.MFD_CLOEXEC)
    os.ftruncate(fd, total_bytes)
    peer_fd = os.dup(fd)
    try:
        init_plan = KVInitPlan(
            rank=0,
            cache_namespace="gpu-pool-unit",
            page_size=4,
            pools=[
                LocalPoolAllocation(0, 8, PoolTier.DEVICE_HBM, num_layers * page_bytes, -1),
                LocalPoolAllocation(1, dram_blocks, PoolTier.HOST_DRAM, num_layers * page_bytes, 0),
            ],
        )
        specs = {
            0: PoolLayoutSpec(0, num_layers, page_bytes),
            1: PoolLayoutSpec(1, num_layers, page_bytes),
        }
        store = KVPoolStore.allocate(init_plan, specs, device, [fd], register_cuda=True)
        try:
            hbm = store.get(0)
            dram = store.get(1)
            assert hbm.data.shape == (num_layers, 9, page_bytes) and hbm.data.is_cuda and hbm.page_offset == 1
            assert torch.all(hbm.data[:, 0, :] == 0), "HBM slot 0 padding sink must be zero"
            kv_view = hbm.view_as(torch.bfloat16, (2, 4, 2, 32))
            assert kv_view.shape == (num_layers, 9, 2, 4, 2, 32) and kv_view.data_ptr() == hbm.data.data_ptr()

            assert dram.data.shape == (num_layers, dram_blocks, page_bytes) and dram.page_offset == 0
            assert dram.is_cuda_registered, "HostDRAM pool must be cudaHostRegister pinned"
            assert dram._shared_buf is not None and dram._shared_buf.backing_page_size == py_mmap.PAGESIZE
            assert dram._shared_buf.is_mlocked, "4 KiB HostDRAM pool must be mlocked"

            # 用真实异步 DMA 拷贝 GPU 页到 pinned HostDRAM，再经 peer_fd 独立 mmap 验证零拷贝可见性。
            pattern = torch.arange(page_bytes, dtype=torch.uint8, device=device)
            hbm.data[1, 3].copy_(pattern)
            dram.data[1, 5].copy_(hbm.data[1, 3], non_blocking=True)
            torch.cuda.synchronize(device)

            peer_mm = py_mmap.mmap(peer_fd, total_bytes, flags=py_mmap.MAP_SHARED, prot=py_mmap.PROT_READ | py_mmap.PROT_WRITE)
            try:
                peer_t = torch.frombuffer(peer_mm, dtype=torch.uint8).view(num_layers, dram_blocks, page_bytes)
                assert torch.equal(peer_t[1, 5], pattern.cpu()), "peer mmap did not observe DMA-written page"
                del peer_t
            finally:
                peer_mm.close()
        finally:
            store.close()
    finally:
        os.close(peer_fd)

    # 验证 ModelRunner 开启 dram_kv_blocks 后的完整两阶段握手 + 推理一致性 + close() 无泄漏清理。
    init_parallel_state(rank=0, world_size=1, tp_size=1)
    runner = ModelRunner(
        WorkerConfig(
            model_path=str(model_dir),
            page_size=4,
            max_reqs=8,
            max_model_len=128,
            max_blocks=32,
            dram_kv_blocks=16,
        ),
        output_rank=0,
    )
    spec = runner.probe_worker_spec()
    assert len(spec.pools) == 2
    assert spec.pools[0].tier == PoolTier.DEVICE_HBM and spec.pools[0].bytes_per_block > 0
    assert (
        spec.pools[1].tier == PoolTier.HOST_DRAM
        and spec.pools[1].available_blocks == 16
        and spec.pools[1].bytes_per_block == spec.pools[0].bytes_per_block
        and not spec.pools[1].tp_shared
    )

    dram_fd = os.memfd_create("laoyao_runner_dram_test", os.MFD_CLOEXEC)
    os.ftruncate(dram_fd, 16 * spec.pools[1].bytes_per_block)
    runner.init_kv(
        KVInitPlan(
            rank=0,
            cache_namespace="runner-dram",
            page_size=4,
            pools=[
                LocalPoolAllocation(0, 32, PoolTier.DEVICE_HBM, spec.pools[0].bytes_per_block, -1),
                LocalPoolAllocation(1, 16, PoolTier.HOST_DRAM, spec.pools[1].bytes_per_block, 0),
            ],
        ),
        [dram_fd],
    )
    assert runner.kv_pool_store is not None and runner.kv_pool_store.get(1).is_cuda_registered
    out = runner.execute_plan(
        ExecutionPlan(
            step_id=1,
            rank=0,
            kind=ExecutionKind.PREFILL,
            new_requests=[
                NewRequestExec("D", PROMPT_A, 1, [], 0, 10, True, [GroupSlotDelta(0, 0, FullSlotDelta([0, 1, 2]))])
            ],
        )
    )
    assert out is not None and out.items[0].output_tokens == [ref_a[0]]
    runner.close()

    # 验证 dram_kv_gb 表示整机总预算：TP=4 非共享分片按 tp_size 折算，tp_shared=True 不折算。
    from laoyao_infer.ipc.wire_codec import CacheGroupSpec
    from laoyao_infer.kv_pool import GroupPoolSpec
    g_sharded = [GroupPoolSpec(CacheGroupSpec(CacheGroupKind.FULL), num_layers=1, page_bytes_per_layer=1 << 20, tp_shared_dram=False)]
    g_shared = [GroupPoolSpec(CacheGroupSpec(CacheGroupKind.FULL), num_layers=1, page_bytes_per_layer=1 << 20, tp_shared_dram=True)]
    sp_sharded = KVPoolStore.build_worker_spec(
        rank=0, page_size=4, group_specs=g_sharded, device=device, gpu_memory_utilization=0.5,
        activation_peak_bytes=0, max_reqs=4, max_model_len=64, max_blocks=8, dram_kv_gb=1.0, tp_size=4,
    )
    sp_shared = KVPoolStore.build_worker_spec(
        rank=0, page_size=4, group_specs=g_shared, device=device, gpu_memory_utilization=0.5,
        activation_peak_bytes=0, max_reqs=4, max_model_len=64, max_blocks=8, dram_kv_gb=1.0, tp_size=4,
    )
    assert sp_sharded.pools[1].available_blocks == 256  # 4 × 256 MiB = 1 GiB 整机总预算
    assert sp_shared.pools[1].available_blocks == 1024  # 1 × 1024 MiB = 1 GiB 整机总预算
    print("[PASS] Layer-First KVPoolStore + memfd/mmap/cudaHostRegister/mlock + ModelRunner shared DRAM init")


def _host_free_2mb_hugepages() -> int:
    try:
        info = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in ("Hugepagesize:", "HugePages_Free:"):
                    info[parts[0]] = int(parts[1])
        return info.get("HugePages_Free:", 0) if info.get("Hugepagesize:") == 2048 else 0
    except OSError:
        return 0


def test_hugetlb_2mb_shared_pinned_kv_pool() -> None:
    """Verify 2MB HugeTLB auto-detection, non-2MB-aligned logical tail slicing, chunked cudaHostRegister, and cleanup."""
    import mmap as py_mmap
    from laoyao_infer.kv_pool import SharedPinnedBuffer

    if _host_free_2mb_hugepages() < 4:
        print("[SKIP] 2MB HugeTLB test requires >= 4 free 2MB hugepages")
        return

    MFD_HUGETLB = 0x0004
    MFD_HUGE_2MB = 21 << 26
    HUGE_2MB = 2 << 20

    device = torch.device("cuda", 0)
    # 故意构造非 2MB 整除的逻辑大小：2 layers × 24 blocks × 64 KiB = 3 MiB，底层 HugeTLB 向上对齐至 4 MiB。
    num_layers = 2
    dram_blocks = 24
    page_bytes = 64 << 10
    logical_bytes = num_layers * dram_blocks * page_bytes  # 3 MiB
    mapped_bytes = 4 << 20  # 4 MiB (2 × 2 MiB hugepages)

    fd = os.memfd_create("laoyao_huge2m_gpu_test", os.MFD_CLOEXEC | MFD_HUGETLB | MFD_HUGE_2MB)
    os.ftruncate(fd, mapped_bytes)
    peer_fd = os.dup(fd)
    try:
        init_plan = KVInitPlan(
            rank=0,
            cache_namespace="gpu-pool-huge2m",
            page_size=4,
            pools=[
                LocalPoolAllocation(0, 4, PoolTier.DEVICE_HBM, num_layers * page_bytes, -1),
                LocalPoolAllocation(1, dram_blocks, PoolTier.HOST_DRAM, num_layers * page_bytes, 0),
            ],
        )
        specs = {
            0: PoolLayoutSpec(0, num_layers, page_bytes),
            1: PoolLayoutSpec(1, num_layers, page_bytes),
        }
        store = KVPoolStore.allocate(init_plan, specs, device, [fd], register_cuda=True)
        try:
            hbm = store.get(0)
            dram = store.get(1)
            assert dram.data.shape == (num_layers, dram_blocks, page_bytes)
            assert dram.data.numel() == logical_bytes
            assert dram.is_cuda_registered
            assert dram._shared_buf is not None
            assert dram._shared_buf.backing_page_size == HUGE_2MB
            assert dram._shared_buf.mapped_bytes == mapped_bytes
            assert not dram._shared_buf.is_mlocked, "HugeTLB pages must skip redundant mlock"

            # 写逻辑尾部最后一块 (layer=1, block=23)，验证跨 2MB 页界与非对齐尾部的异步 DMA 与 peer 零拷贝可见性。
            pattern = (torch.arange(page_bytes, dtype=torch.int64, device=device) % 251).to(torch.uint8)
            hbm.data[1, 2].copy_(pattern)
            dram.data[1, dram_blocks - 1].copy_(hbm.data[1, 2], non_blocking=True)
            torch.cuda.synchronize(device)

            peer_mm = py_mmap.mmap(
                peer_fd, mapped_bytes, flags=py_mmap.MAP_SHARED, prot=py_mmap.PROT_READ | py_mmap.PROT_WRITE
            )
            try:
                peer_t = torch.frombuffer(peer_mm, dtype=torch.uint8)[:logical_bytes].view(
                    num_layers, dram_blocks, page_bytes
                )
                assert torch.equal(peer_t[1, dram_blocks - 1], pattern.cpu())
                del peer_t
            finally:
                peer_mm.close()
        finally:
            store.close()
    finally:
        os.close(peer_fd)

    # 额外验证多段分块 cudaHostRegister（max_chunk_bytes=2 MiB 拆成两段 2 MiB 注册并逆序解注册）。
    fd2 = os.memfd_create("laoyao_huge2m_chunk_test", os.MFD_CLOEXEC | MFD_HUGETLB | MFD_HUGE_2MB)
    os.ftruncate(fd2, mapped_bytes)
    buf = SharedPinnedBuffer(fd2, logical_bytes, align_granularity=page_bytes, max_chunk_bytes=HUGE_2MB)
    try:
        assert buf.backing_page_size == HUGE_2MB and buf.mapped_bytes == mapped_bytes
        assert buf.tensor.numel() == logical_bytes and len(buf._registered_ranges) == 2
        assert not buf.is_mlocked
    finally:
        buf.close()
        assert buf.is_closed
    print("[PASS] 2MB HugeTLB SharedPinnedBuffer + non-aligned tail slicing + chunked cudaHostRegister + DMA")


def test_cpp_e2e_binary(cpp_bin: Path, model_dir: Path, ref_a: list[int], ref_b: list[int]) -> None:
    expected_a = ",".join(str(x) for x in ref_a[:6])
    expected_b = ",".join(str(x) for x in ref_b[:5])
    tp_sizes = [1, 2] if torch.cuda.device_count() >= 2 else [1]
    for tp in tp_sizes:
        port = _find_free_port()
        cmd = [
            str(cpp_bin),
            sys.executable,
            str(PYTHON_ROOT),
            str(model_dir),
            str(tp),
            str(port),
            expected_a,
            expected_b,
        ]
        subprocess.run(cmd, check=True)
        print(f"[PASS] C++ Engine + gRPC InstanceRuntime <-> Python GPU worker_main.py E2E (TP={tp})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpp-e2e-bin", type=Path, default=None, help="Path to compiled gpu_worker_e2e_test binary")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for test_gpu_worker.py")

    device = torch.device("cuda", 0)
    with tempfile.TemporaryDirectory(prefix="laoyao_gpu_worker_test_") as td:
        tmp_root = Path(td)
        cfg, weights = build_synthetic_llama_weights(seed=2026)
        model_dir = tmp_root / "llama_tiny"
        save_checkpoint(model_dir, cfg, weights, sharded=False)

        ref_a = reference_greedy_generate(weights, cfg, PROMPT_A, max_new_tokens=6, device=device)
        ref_b = reference_greedy_generate(weights, cfg, PROMPT_B, max_new_tokens=5, device=device)
        print(f"Reference greedy tokens: A={ref_a}, B={ref_b}")

        test_single_gpu_model_runner(model_dir, ref_a, ref_b)
        test_sharded_tied_bias_checkpoint(tmp_root)
        test_shared_pinned_dram_kv_pool_and_model_runner(model_dir, ref_a)
        test_hugetlb_2mb_shared_pinned_kv_pool()
        test_tp2_model_runner(model_dir, ref_a, ref_b)
        if args.cpp_e2e_bin is not None:
            test_cpp_e2e_binary(args.cpp_e2e_bin, model_dir, ref_a, ref_b)

    print("ALL GPU WORKER TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
