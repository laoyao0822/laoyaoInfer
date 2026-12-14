"""Unit tests for `--load-format dummy` (safetensors-free GPU init) and `--zero-init-kv` Fake-PD Decode."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests" / "worker"))

from mini_k31p_fixture import build_mini_dspark_checkpoint, build_mini_k31p_checkpoint

from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CachedRequestExec,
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
    SamplingParams,
    SwaSlotDelta,
)
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig


def _allocate_runner_pools(runner: ModelRunner, page_size: int, ns: str) -> None:
    spec = runner.probe_worker_spec()
    shm_fds: list[int] = []
    allocs: list[LocalPoolAllocation] = []
    for p in spec.pools:
        fd_idx = -1
        if p.tier == PoolTier.HOST_DRAM:
            fd = os.memfd_create(f"fake_pd_{ns}_{p.local_pool_id}")
            raw = (p.available_blocks + 2) * p.bytes_per_block
            os.ftruncate(fd, ((raw + 65535) // 65536) * 65536)
            fd_idx = len(shm_fds)
            shm_fds.append(fd)
        allocs.append(LocalPoolAllocation(p.local_pool_id, p.available_blocks, p.tier, p.bytes_per_block, fd_idx))
    runner.init_kv(KVInitPlan(0, ns, page_size, allocs), shm_fds)


def _write_config_only(model_dir: Path, spec_dir: Path, block_size: int = 3) -> int:
    m_cfg, _ = build_mini_k31p_checkpoint()
    s_cfg, _ = build_mini_dspark_checkpoint(m_cfg, block_size=block_size)
    model_dir.mkdir(parents=True, exist_ok=True)
    spec_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(m_cfg), encoding="utf-8")
    (spec_dir / "config.json").write_text(json.dumps(s_cfg), encoding="utf-8")
    # 确认目录下零 .safetensors 文件，验证 dummy 模式彻底跳过权重磁盘 IO。
    assert not list(model_dir.glob("*.safetensors"))
    assert not list(spec_dir.glob("*.safetensors"))
    return int(m_cfg.get("text_config", m_cfg)["vocab_size"])


def test_dummy_weights_and_zero_init_kv_fake_prefill_decode() -> None:
    """Safetensors-free dummy load + zero-init KV + synthetic-prefix Full CG + HiSparse + DSpark Decode."""
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp) / "target_cfg_only"
        spec_dir = Path(tmp) / "dspark_cfg_only"
        vocab_size = _write_config_only(model_dir, spec_dir, block_size=3)

        page_size = 16
        k = 3
        q = 1 + k
        ps = init_parallel_state(rank=0, world_size=1, tp_size=1, dp_size=1)
        try:
            cfg = WorkerConfig(
                model_path=str(model_dir),
                speculative_model_path=str(spec_dir),
                num_speculative_tokens=k,
                page_size=page_size,
                max_reqs=8,
                max_model_len=256,
                max_blocks=64,
                linear_state_slots=8,
                enable_cuda_graph=True,
                cuda_graph_capture_sizes=(2,),
                enable_hisparse=True,
                hisparse_host_pool_gb=0.05,
                hisparse_hot_tokens_per_req=64,
                load_format="dummy",
                zero_init_kv=True,
                kv_cache_dtype="fp8_ds_mla",
                indexer_kv_dtype="mxfp4",
                linear_state_dtype="bf16",
                draft_kv_cache_dtype="bf16",
                role="decode",
            )
            runner = ModelRunner(cfg, output_rank=0, kv_transfer_enabled=False)
            try:
                _allocate_runner_pools(runner, page_size, "fake-decode")
                assert runner.kv_pool_store is not None
                for pool in runner.kv_pool_store.all_pools():
                    if pool.tier == PoolTier.DEVICE_HBM:
                        assert int(pool.data.count_nonzero().item()) == 0
                for hs in runner._hisparse_executors:
                    assert hs._gpu_slab_pool is not None
                    assert int(hs._gpu_slab_pool.data.count_nonzero().item()) == 0

                # 直接下发无 Prefill、无 initial_decode_token 的合成长 prompt（32 token = 2 页）跑真实 Full CG Decode。
                prompt_a = [(i * 5 + 3) % vocab_size for i in range(32)]
                prompt_b = [(i * 7 + 11) % vocab_size for i in range(32)]
                new_reqs = []
                for idx, (rid, prompt) in enumerate((("fake-a", prompt_a), ("fake-b", prompt_b))):
                    base = idx * 8
                    deltas = [
                        GroupSlotDelta(0, 0, LinearStateDelta(working_slot=idx)),
                        GroupSlotDelta(1, 1, FullSlotDelta(list(range(base, base + 6)))),
                        GroupSlotDelta(2, 2, FullSlotDelta(list(range(base, base + 6)))),
                        GroupSlotDelta(3, 3, SwaSlotDelta(0, list(range(base, base + 6)))),
                    ]
                    new_reqs.append(
                        NewRequestExec(
                            request_id=rid,
                            prompt_token_ids=prompt,
                            max_new_tokens=16,
                            eos_token_ids=[],
                            begin=32,
                            end=32 + q,
                            sample=True,
                            slots=deltas,
                            initial_decode_token=None,
                            sampling=SamplingParams(temperature=0.0 if idx == 0 else 0.8, top_p=0.95, top_k=16),
                        )
                    )

                out0 = runner.execute_plan(
                    ExecutionPlan(
                        step_id=1,
                        rank=0,
                        kind=ExecutionKind.DECODE,
                        new_requests=new_reqs,
                        graph_meta=GraphStepMeta(GraphMode.FULL, 2 * q, 2),
                    )
                )
                assert out0 is not None and len(out0.items) == 2
                ends = {}
                for it in out0.items:
                    assert it.confirmed_end > 32 and len(it.output_tokens) >= 1
                    assert all(0 <= t < vocab_size for t in it.output_tokens)
                    ends[it.request_id] = it.confirmed_end

                # 连续多步稳态 Decode（跨页）验证零 NaN、token 全在合法词表内。
                for step_idx in range(2, 6):
                    cached = [
                        CachedRequestExec(
                            request_id=rid,
                            begin=ends[rid],
                            end=ends[rid] + q,
                            sample=True,
                            slot_deltas=[],
                        )
                        for rid in ("fake-a", "fake-b")
                    ]
                    out = runner.execute_plan(
                        ExecutionPlan(
                            step_id=step_idx,
                            rank=0,
                            kind=ExecutionKind.DECODE,
                            cached_requests=cached,
                            graph_meta=GraphStepMeta(GraphMode.FULL, 2 * q, 2),
                        )
                    )
                    assert out is not None and len(out.items) == 2
                    for it in out.items:
                        assert it.confirmed_end > ends[it.request_id] and len(it.output_tokens) >= 1
                        assert all(0 <= t < vocab_size for t in it.output_tokens)
                        ends[it.request_id] = it.confirmed_end
            finally:
                runner.close()
        finally:
            ps.destroy()
    print("[PASS] test_dummy_weights_and_zero_init_kv_fake_prefill_decode")


def test_dummy_weights_prefill_context_kv_only() -> None:
    """Safetensors-free dummy load on role='prefill' (Kimi K3.1p + DSpark context_kv_only)."""
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp) / "target_cfg_only"
        spec_dir = Path(tmp) / "dspark_cfg_only"
        vocab_size = _write_config_only(model_dir, spec_dir, block_size=3)

        page_size = 16
        ps = init_parallel_state(rank=0, world_size=1, tp_size=1, dp_size=1)
        try:
            cfg = WorkerConfig(
                model_path=str(model_dir),
                speculative_model_path=str(spec_dir),
                num_speculative_tokens=3,
                page_size=page_size,
                max_reqs=4,
                max_model_len=256,
                max_blocks=64,
                linear_state_slots=8,
                load_format="dummy",
                role="prefill",
            )
            runner = ModelRunner(cfg, output_rank=0, kv_transfer_enabled=False)
            try:
                _allocate_runner_pools(runner, page_size, "fake-prefill")
                prompt = [(i * 3 + 5) % vocab_size for i in range(24)]
                deltas = [
                    GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)),
                    GroupSlotDelta(1, 1, FullSlotDelta([0, 1])),
                    GroupSlotDelta(2, 2, FullSlotDelta([0, 1])),
                    GroupSlotDelta(3, 3, SwaSlotDelta(0, [0, 1])),
                ]
                out = runner.execute_plan(
                    ExecutionPlan(
                        step_id=1,
                        rank=0,
                        kind=ExecutionKind.PREFILL,
                        new_requests=[
                            NewRequestExec(
                                request_id="p0",
                                prompt_token_ids=prompt,
                                max_new_tokens=4,
                                eos_token_ids=[],
                                begin=0,
                                end=len(prompt),
                                sample=True,
                                slots=deltas,
                            )
                        ],
                    )
                )
                assert out is not None and len(out.items) == 1
                assert out.items[0].confirmed_end == len(prompt) and len(out.items[0].output_tokens) == 1
                assert 0 <= out.items[0].output_tokens[0] < vocab_size
            finally:
                runner.close()
        finally:
            ps.destroy()
    print("[PASS] test_dummy_weights_prefill_context_kv_only")


if __name__ == "__main__":
    test_dummy_weights_and_zero_init_kv_fake_prefill_decode()
    test_dummy_weights_prefill_context_kv_only()
    print("ALL FAKE-PD & DUMMY WEIGHTS UNIT TESTS PASSED")
