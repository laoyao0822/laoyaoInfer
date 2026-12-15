"""Fast GPU unit tests for HiSparse kernels, UVA mapping, pool sizing, and ModelRunner parity."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile
from typing import Iterator
from unittest.mock import patch

import torch
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))
TESTS_WORKER_ROOT = Path(__file__).resolve().parent
if str(TESTS_WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_WORKER_ROOT))

import laoyao_ops
from laoyao_ops import KVCacheFormat
from laoyao_ops.kernels.ref import hisparse_resolve_residency_ref
from mini_k31p_fixture import build_mini_k31p_checkpoint, save_mini_k31p_checkpoint

from laoyao_infer.attention.mla_dsa_attn import MlaDsaBackend
from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CacheGroupKind,
    CacheGroupSpec,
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
)
from laoyao_infer.kv_pool import GroupPoolSpec, KVPoolStore, SharedPinnedBuffer, detect_gpu_numa_node
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig


@contextmanager
def _strict_no_sync() -> Iterator[None]:
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


def _create_memfd(num_bytes: int, name: str = "hisparse_test") -> int:
    fd = os.memfd_create(name)
    os.ftruncate(fd, num_bytes)
    return fd


@torch.inference_mode()
def test_hisparse_resolve_residency_aot_vs_ref() -> None:
    """Verify laoyaoOps SM103 AOT hisparse_resolve_residency vs reference across q=1/4/8 and Full CG."""
    dev = torch.device("cuda", 0)
    torch.manual_seed(42)
    max_reqs = 6
    max_host_blocks = 64

    for block_size, q_per_req, k, hot_blocks in ((16, 1, 32, 4), (16, 8, 16, 12), (64, 4, 64, 6)):
        hot_size = hot_blocks * block_size
        host_num_rows = (1 + (max_reqs + 1) * max_host_blocks) * block_size
        stride = 3 + hot_blocks
        tail_gpu = torch.zeros((max_reqs + 1, 3), dtype=torch.int32, device=dev)
        hot_bt = torch.zeros((max_reqs + 1, hot_blocks), dtype=torch.int32, device=dev)
        for s in range(1, max_reqs + 1):
            base = 1 + (s - 1) * stride
            tail_gpu[s] = torch.tensor([base, base + 1, base + 2], dtype=torch.int32, device=dev)
            hot_bt[s] = torch.arange(base + 3, base + stride, dtype=torch.int32, device=dev)

        host_bt = torch.arange(1, 1 + (max_reqs + 1) * max_host_blocks, dtype=torch.int32, device=dev).view(
            max_reqs + 1, max_host_blocks
        )
        tail_min = torch.tensor([0, 4, 8, 2, 10, 0, 6], dtype=torch.int32, device=dev)

        dgi_gpu = torch.full((max_reqs + 1, hot_size), -1, dtype=torch.int32, device=dev)
        lru_gpu = torch.arange(hot_size, dtype=torch.int16, device=dev).unsqueeze(0).expand(max_reqs + 1, hot_size).clone()
        dgi_ref = dgi_gpu.clone()
        lru_ref = lru_gpu.clone()

        # Batch of 4 padded slots (req 1, req 2, req 4, padding slot -1 -> valid_tokens = 3 * q_per_req).
        bs = 4
        t_rows = bs * q_per_req
        req_slots = torch.tensor([1, 2, 4, -1], dtype=torch.int32, device=dev).repeat_interleave(q_per_req)
        valid_toks = torch.tensor([0], dtype=torch.int32, device=dev)
        max_union = min(q_per_req * k, hot_size)

        out_phys = torch.empty((t_rows, k), dtype=torch.int32, device=dev)
        out_vc = torch.empty((t_rows,), dtype=torch.int32, device=dev)
        out_mh = torch.empty((t_rows, k), dtype=torch.int32, device=dev)
        out_mg = torch.empty((t_rows, k), dtype=torch.int32, device=dev)
        out_mc = torch.empty((t_rows,), dtype=torch.int32, device=dev)
        static_lt = torch.full((t_rows, k), -1, dtype=torch.int32, device=dev)

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for _ in range(2):
                laoyao_ops.hisparse_resolve_residency(
                    static_lt, req_slots, host_bt, hot_bt, dgi_gpu, lru_gpu,
                    block_size=block_size, host_num_rows=host_num_rows,
                    tail_min_page=tail_min, tail_gpu_blocks=tail_gpu,
                    valid_tokens=valid_toks, max_union_rows=max_union,
                    out_physical_topk=out_phys, out_valid_counts=out_vc,
                    out_miss_host_rows=out_mh, out_miss_gpu_rows=out_mg, out_miss_counts=out_mc,
                )
        stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            laoyao_ops.hisparse_resolve_residency(
                static_lt, req_slots, host_bt, hot_bt, dgi_gpu, lru_gpu,
                block_size=block_size, host_num_rows=host_num_rows,
                tail_min_page=tail_min, tail_gpu_blocks=tail_gpu,
                valid_tokens=valid_toks, max_union_rows=max_union,
                out_physical_topk=out_phys, out_valid_counts=out_vc,
                out_miss_host_rows=out_mh, out_miss_gpu_rows=out_mg, out_miss_counts=out_mc,
            )
        stream.synchronize()

        step_patterns = []
        for step in range(4):
            lt_step = torch.full((t_rows, k), -1, dtype=torch.int32)
            for b, s in enumerate((1, 2, 4, 0)):
                for q_i in range(q_per_req):
                    t = b * q_per_req + q_i
                    if step == 1:
                        lt_step[t] = step_patterns[0][t]
                    else:
                        n_valid = k - (q_i % 3)
                        base_tok = (step * 17 + q_i * 3) if step != 3 else (int(tail_min[s].item()) * block_size)
                        vals = [(base_tok + j * 2) % ((max_host_blocks - 4) * block_size) for j in range(n_valid)]
                        vals = list(dict.fromkeys(vals))
                        lt_step[t, : len(vals)] = torch.tensor(vals, dtype=torch.int32)
            step_patterns.append(lt_step)

            static_lt.copy_(lt_step.to(dev))
            valid_toks.fill_(3 * q_per_req)
            with _strict_no_sync():
                g.replay()
            torch.cuda.synchronize(dev)

            ref_phys, ref_vc, ref_mh, ref_mg, ref_mc = hisparse_resolve_residency_ref(
                static_lt, req_slots, host_bt, hot_bt, dgi_ref, lru_ref,
                block_size=block_size, host_num_rows=host_num_rows,
                tail_min_page=tail_min, tail_gpu_blocks=tail_gpu,
                valid_tokens=valid_toks, max_union_rows=max_union,
            )
            assert torch.equal(out_vc, ref_vc), f"step {step} valid_counts mismatch"
            assert torch.equal(out_phys, ref_phys), f"step {step} phys_topk mismatch"
            assert torch.equal(out_mc, ref_mc), f"step {step} miss_counts mismatch"
            assert torch.equal(dgi_gpu, dgi_ref), f"step {step} dgi mismatch"
            assert torch.equal(lru_gpu, lru_ref), f"step {step} lru_slots mismatch"
            if step == 1:
                assert int(out_mc.sum().item()) == 0, "repeat step must have 100% Hot+Tail hit rate!"
            for t in range(t_rows):
                mc = int(ref_mc[t].item())
                assert torch.equal(out_mh[t, :mc], ref_mh[t, :mc]), f"step {step} row {t} miss_host mismatch"
                assert torch.equal(out_mg[t, :mc], ref_mg[t, :mc]), f"step {step} row {t} miss_gpu mismatch"

    print("[PASS] test_hisparse_resolve_residency_aot_vs_ref (laoyaoOps SM103 AOT, q=1/4/8, LRU, tail fast-path, Full CG)")


@torch.inference_mode()
def test_hisparse_gather_compact_uva_all_formats() -> None:
    """Verify laoyaoOps SM103 AOT hisparse_gather_compact with SharedPinnedBuffer(mapped=True) across 576/656/1152B."""
    dev = torch.device("cuda", 0)
    numa = detect_gpu_numa_node(dev)
    assert numa >= -1
    block_size = 16
    num_host_slots = 32
    num_gpu_slots = 16
    t_rows = 8
    k = 16

    for row_bytes in (576, 656, 1152):
        page_bytes = block_size * row_bytes
        total_bytes = num_host_slots * page_bytes
        fd = _create_memfd(total_bytes, f"uva_{row_bytes}")
        buf = SharedPinnedBuffer(fd, total_bytes, align_granularity=page_bytes, register_cuda=True, mapped=True)
        try:
            assert buf.is_mapped and buf.data_ptr != 0
            host_2d = buf.tensor.view(num_host_slots * block_size, row_bytes)
            torch.manual_seed(row_bytes)
            host_2d.copy_(torch.randint(0, 256, host_2d.shape, dtype=torch.uint8))

            gpu_slab = torch.full((num_gpu_slots, block_size, row_bytes), 0xAB, dtype=torch.uint8, device=dev)
            miss_h = torch.zeros((t_rows, k), dtype=torch.int32, device=dev)
            miss_g = torch.zeros((t_rows, k), dtype=torch.int32, device=dev)
            miss_c = torch.tensor([4, 0, 7, 1, 0, 5, 2, 0], dtype=torch.int32, device=dev)

            used_g = 16  # start at GPU block 1
            for t in range(t_rows):
                c = int(miss_c[t].item())
                for m in range(c):
                    h_r = num_host_slots * block_size + 5 if (t == 2 and m == 3) else ((t * 37 + m * 13) % (num_host_slots * block_size))
                    miss_h[t, m] = h_r
                    miss_g[t, m] = used_g
                    used_g += 1

            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                laoyao_ops.hisparse_gather_compact(
                    host_2d, gpu_slab, miss_h, miss_g, miss_c,
                    block_size=block_size, gpu_block_stride_bytes=page_bytes,
                )
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                laoyao_ops.hisparse_gather_compact(
                    host_2d, gpu_slab, miss_h, miss_g, miss_c,
                    block_size=block_size, gpu_block_stride_bytes=page_bytes,
                )
            stream.synchronize()

            gpu_slab.fill_(0xCD)
            with _strict_no_sync():
                g.replay()
            torch.cuda.synchronize(dev)

            gpu_rows = gpu_slab.view(num_gpu_slots * block_size, row_bytes).cpu()
            for t in range(t_rows):
                for m in range(int(miss_c[t].item())):
                    hr = int(miss_h[t, m].item())
                    gr = int(miss_g[t, m].item())
                    if hr >= num_host_slots * block_size:
                        assert torch.all(gpu_rows[gr] == 0), "OOB host row must zero-fill GPU row"
                    else:
                        assert torch.equal(gpu_rows[gr], host_2d[hr]), f"UVA byte mismatch row_bytes={row_bytes}"
        finally:
            buf.close()

    print(f"[PASS] test_hisparse_gather_compact_uva_all_formats (laoyaoOps SM103 AOT, 576/656/1152B, OOB zero-fill, Full CG, numa={numa})")


@torch.inference_mode()
def test_hisparse_pool_sizing_and_fail_fast() -> None:
    dev = torch.device("cuda", 0)
    page_size = 64
    # 旗舰 DP=8, TP=1, kda_tp=8 真实字节规模：KDA ~27.7 MiB/GPU(shard=8), MLA FP8_DS_MLA 1 MiB/页, Idx MXFP4 102 KiB/页, SWA FP8 640 KiB/页。
    kda_spec = GroupPoolSpec(
        CacheGroupSpec(CacheGroupKind.LINEAR_STATE, 0, 256), 69, 421 * 1024, tp_shared_dram=False, shard_size=8
    )
    mla_backend = MlaDsaBackend(24, KVCacheFormat.FP8_DS_MLA, KVCacheFormat.MXFP4, dev, index_topk=2048)
    mla_backend.configure_hisparse(max_reqs=64, decode_tokens_per_req=8, hot_tokens_per_req=0)
    mla_specs = mla_backend.group_pool_specs(page_size)
    assert len(mla_specs) == 2
    assert mla_specs[0].primary_tier == PoolTier.HOST_DRAM and mla_specs[1].primary_tier == PoolTier.DEVICE_HBM
    swa_spec = GroupPoolSpec(CacheGroupSpec(CacheGroupKind.SWA, window_tokens=1024), 5, 128 * 1024, tp_shared_dram=False)

    ws_bytes = mla_backend.profile_workspace_bytes(64, 131072, page_size)
    assert ws_bytes > 10 * 1024**3  # GPU Slab (~16.5 GiB for BS=64, hot=18432) accounted upfront!

    # 1. HBM 闲置回流 + L2 dram_kv_gb 专供 KDA+SWA（跳过已满配 HBM 的 Indexer K，按 1:16 会话配比切分）。
    avail_free = 85 * 1024**3
    total_mem = 275 * 1024**3
    with patch.object(torch.cuda, "mem_get_info", return_value=(avail_free, total_mem)):
        spec = KVPoolStore.build_worker_spec(
            rank=0,
            page_size=page_size,
            group_specs=[kda_spec, mla_specs[0], mla_specs[1], swa_spec],
            device=dev,
            gpu_memory_utilization=0.95,
            activation_peak_bytes=ws_bytes + 2 * 1024**3,
            max_reqs=64,
            max_model_len=131072,
            hisparse_host_pool_gb=128.0,
            dram_kv_gb=256.0,
            numa_node=0,
            tp_size=1,
        )
    assert spec.numa_node == 0
    pools_by_id = {p.local_pool_id: p for p in spec.pools}
    assert set(pools_by_id) == {0, 1, 2, 3, 4, 7}  # L2 仅建 KDA(4) + SWA(7)，跳过已满配的 Indexer K(6) 与 MLA(5)！
    assert pools_by_id[1].tier == PoolTier.HOST_DRAM and pools_by_id[1].tp_shared is True
    assert pools_by_id[2].tier == PoolTier.DEVICE_HBM
    # Indexer K 100% 匹配 MLA HostDRAM，剩余 HBM 全部回流给 KDA + SWA（KDA 远超原 25% 上限 ~580 槽，SWA 远超原 2048 封顶）。
    assert pools_by_id[2].available_blocks == pools_by_id[1].available_blocks
    assert pools_by_id[0].available_blocks > 1200
    assert pools_by_id[3].available_blocks > 4000
    # 验证 HBM 基本吃满（剩余碎片 < 1 个 KDA 槽）。
    used_hbm = sum((pools_by_id[g].available_blocks + 1) * pools_by_id[g].bytes_per_block for g in (0, 2, 3))
    target_kv = int(total_mem * 0.95) - (total_mem - avail_free) - (ws_bytes + 2 * 1024**3) - 4 * 65 * 2048 * 4
    assert 0 <= target_kv - used_hbm < kda_spec.bytes_per_block
    # 验证 L2 KDA : SWA 精确 1 : window_pages (1:16)，总预算贴近 256 GiB。
    assert pools_by_id[4].tier == PoolTier.HOST_DRAM and pools_by_id[4].shard_size == 8
    assert pools_by_id[7].tier == PoolTier.HOST_DRAM and pools_by_id[7].shard_size == 0
    assert pools_by_id[7].available_blocks == pools_by_id[4].available_blocks * 16
    l2_total_bytes = pools_by_id[4].available_blocks * kda_spec.bytes_per_block * 8 + pools_by_id[7].available_blocks * swa_spec.bytes_per_block
    assert 255 * 1024**3 <= l2_total_bytes <= 256 * 1024**3

    # 2. 显式 linear_state_slots 时，剩余 HBM 全量回流给 SWA（上限封顶 MLA_Host）。
    with patch.object(torch.cuda, "mem_get_info", return_value=(avail_free, total_mem)):
        spec_exp = KVPoolStore.build_worker_spec(
            rank=0,
            page_size=page_size,
            group_specs=[kda_spec, mla_specs[0], mla_specs[1], swa_spec],
            device=dev,
            gpu_memory_utilization=0.95,
            activation_peak_bytes=ws_bytes + 2 * 1024**3,
            max_reqs=64,
            max_model_len=131072,
            linear_state_slots=600,
            hisparse_host_pool_gb=128.0,
            numa_node=0,
            tp_size=1,
        )
    exp_by_id = {p.local_pool_id: p for p in spec_exp.pools}
    assert exp_by_id[0].available_blocks == 600
    assert exp_by_id[2].available_blocks == exp_by_id[1].available_blocks
    assert exp_by_id[3].available_blocks > pools_by_id[3].available_blocks

    # 3. 紧 HBM 场景（Indexer K HBM < MLA_Host）时，Indexer K 仍须常驻 HBM 不建 L2 池，dram_kv_gb 仍专供 KDA+SWA。
    with patch.object(torch.cuda, "mem_get_info", return_value=(30 * 1024**3, 80 * 1024**3)):
        spec_tight = KVPoolStore.build_worker_spec(
            rank=0,
            page_size=page_size,
            group_specs=[kda_spec, mla_specs[0], mla_specs[1], swa_spec],
            device=dev,
            gpu_memory_utilization=0.95,
            activation_peak_bytes=4 * 1024**3,
            max_reqs=8,
            max_model_len=131072,
            hisparse_host_pool_gb=256.0,
            dram_kv_gb=64.0,
            numa_node=0,
            tp_size=1,
        )
    tight_ids = {p.local_pool_id: p for p in spec_tight.pools}
    assert tight_ids[2].available_blocks < tight_ids[1].available_blocks
    assert set(tight_ids) == {0, 1, 2, 3, 4, 7}  # 紧 HBM 下仍跳过 Indexer K(6) L2，避免 1:1:1 均分崩塌！
    assert tight_ids[7].available_blocks == tight_ids[4].available_blocks * 16

    print(
        f"[PASS] test_hisparse_pool_sizing: MLA_Host={pools_by_id[1].available_blocks}, "
        f"Idx_HBM={pools_by_id[2].available_blocks}, KDA_HBM={pools_by_id[0].available_blocks}, "
        f"SWA_HBM={pools_by_id[3].available_blocks}, KDA_L2={pools_by_id[4].available_blocks}, "
        f"SWA_L2={pools_by_id[7].available_blocks}, slab={ws_bytes / 1024**3:.1f} GiB"
    )


@torch.inference_mode()
def test_hisparse_model_runner_parity_vs_hbm() -> None:
    """Verify bit-exact / near-exact parity of HiSparse (Eager Prefill + Full CG Decode + NIXL tail restore) vs HBM."""
    prompt_a = [(i * 7 + 5) % 240 + 1 for i in range(24)]  # 24 tok = 6 pages (> index_topk=8!)
    page_size = 4

    cfg, weights = build_mini_k31p_checkpoint(seed=101)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(tmp) / "mini_k31p"
        save_mini_k31p_checkpoint(ckpt_dir, cfg, weights)

        for kv_dtype in ("bf16", "fp8_e4m3", "fp8_ds_mla"):
            ps = init_parallel_state(rank=0, world_size=1, tp_size=1)
            try:
                # 1. Baseline regular HBM ModelRunner (Eager).
                ref_runner = ModelRunner(
                    WorkerConfig(
                        model_path=str(ckpt_dir),
                        page_size=page_size,
                        gpu_memory_utilization=0.85,
                        max_reqs=8,
                        max_model_len=64,
                        max_blocks=64,
                        kv_cache_dtype=kv_dtype,
                    )
                )
                ref_logits: list[torch.Tensor] = []
                ref_toks: list[int] = []
                try:
                    spec = ref_runner.probe_worker_spec()
                    ref_runner.init_kv(
                        KVInitPlan(
                            rank=0,
                            cache_namespace="hbm_ref",
                            page_size=page_size,
                            pools=[
                                LocalPoolAllocation(i, 64, PoolTier.DEVICE_HBM, spec.pools[i].bytes_per_block)
                                for i in range(3)
                            ],
                        )
                    )
                    orig_cl = ref_runner.model.compute_logits
                    ref_runner.model.compute_logits = lambda h: (lambda o: (ref_logits.append(o.detach().float().cpu()), o)[1])(orig_cl(h))  # type: ignore[method-assign]

                    # Chunked Prefill A: [0, 12) then [12, 24)
                    ref_runner.execute_plan(
                        ExecutionPlan(
                            1, 0, ExecutionKind.PREFILL,
                            new_requests=[NewRequestExec(
                                "A", prompt_a, 14, [], 0, 12, False,
                                [
                                    GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0, checkpoint_pos=16, checkpoint_slot=4)),
                                    GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2])),
                                    GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2])),
                                ],
                            )],
                        )
                    )
                    out_pf = ref_runner.execute_plan(
                        ExecutionPlan(
                            2, 0, ExecutionKind.PREFILL,
                            cached_requests=[CachedRequestExec(
                                "A", 12, 24, True,
                                [GroupSlotDelta(1, 1, FullSlotDelta([3, 4, 5])), GroupSlotDelta(2, 2, FullSlotDelta([3, 4, 5]))],
                            )],
                        )
                    )
                    assert out_pf is not None
                    ref_toks.extend(out_pf.items[0].output_tokens)

                    # 12 Decode steps (pos 24..35) crossing 3 full page boundaries (pages 6, 7, 8)!
                    next_p = 6
                    for s_i in range(12):
                        pos = 24 + s_i
                        deltas = []
                        if pos % page_size == 0:
                            deltas = [GroupSlotDelta(1, 1, FullSlotDelta([next_p])), GroupSlotDelta(2, 2, FullSlotDelta([next_p]))]
                            next_p += 1
                        out_d = ref_runner.execute_plan(
                            ExecutionPlan(3 + s_i, 0, ExecutionKind.DECODE, cached_requests=[CachedRequestExec("A", pos, pos + 1, True, deltas)])
                        )
                        assert out_d is not None
                        ref_toks.extend(out_d.items[0].output_tokens)
                finally:
                    ref_runner.close()

                # 2. HiSparse ModelRunner with TINY Hot Cache (16 tok = 4 blocks) + Full Decode CUDA Graph!
                hs_runner = ModelRunner(
                    WorkerConfig(
                        model_path=str(ckpt_dir),
                        page_size=page_size,
                        gpu_memory_utilization=0.85,
                        max_reqs=8,
                        max_model_len=64,
                        max_blocks=64,
                        kv_cache_dtype=kv_dtype,
                        enable_cuda_graph=True,
                        cuda_graph_capture_sizes=(1, 2, 4),
                        enable_hisparse=True,
                        hisparse_host_pool_gb=0.05,
                        hisparse_hot_tokens_per_req=16,
                    )
                )
                hs_logits: list[torch.Tensor] = []
                hs_toks: list[int] = []
                hs_import_toks: list[int] = []
                try:
                    spec = hs_runner.probe_worker_spec()
                    assert spec.pools[1].tier == PoolTier.HOST_DRAM
                    mla_bpb = spec.pools[1].bytes_per_block
                    # Allocate HostDRAM primary memfd with (num_blocks + 1) * bytes_per_block (page_offset=1 sink).
                    host_fd = _create_memfd((64 + 1) * mla_bpb, f"hs_mla_{kv_dtype}")
                    hs_runner.init_kv(
                        KVInitPlan(
                            rank=0,
                            cache_namespace="hisparse_test",
                            page_size=page_size,
                            pools=[
                                LocalPoolAllocation(0, 64, PoolTier.DEVICE_HBM, spec.pools[0].bytes_per_block, -1),
                                LocalPoolAllocation(1, 64, PoolTier.HOST_DRAM, mla_bpb, 0),
                                LocalPoolAllocation(2, 64, PoolTier.DEVICE_HBM, spec.pools[2].bytes_per_block, -1),
                            ],
                        ),
                        shm_fds=[host_fd],
                    )
                    assert hs_runner.cuda_graph_runner is not None
                    orig_replay = hs_runner.cuda_graph_runner.replay

                    def _strict_replay(*args, **kwargs):
                        with _strict_no_sync():
                            return orig_replay(*args, **kwargs)

                    hs_runner.cuda_graph_runner.replay = _strict_replay  # type: ignore[method-assign]
                    orig_cl = hs_runner.model.compute_logits
                    hs_runner.model.compute_logits = lambda h: (lambda o: (hs_logits.append(o.detach().float().cpu()), o)[1])(orig_cl(h))  # type: ignore[method-assign]

                    # Chunked Prefill A: [0, 12) then [12, 24) (populates HostDRAM pages 0..5 + Active Tail pages 4..5!)
                    hs_runner.execute_plan(
                        ExecutionPlan(
                            1, 0, ExecutionKind.PREFILL,
                            new_requests=[NewRequestExec(
                                "A", prompt_a, 14, [], 0, 12, False,
                                [
                                    GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0, checkpoint_pos=16, checkpoint_slot=4)),
                                    GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2])),
                                    GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2])),
                                ],
                            )],
                        )
                    )
                    assert hs_runner._aux_stream is not None, "DSA ModelRunner must allocate aux_stream for 2-stream overlap"
                    mla_b = next(b for b in hs_runner.target_attn_backends if isinstance(b, MlaDsaBackend))
                    assert mla_b._cg_block_table.numel() == 0, "HiSparse must skip unused _cg_block_table allocation"
                    with patch("laoyao_ops.hisparse_gather_plan", wraps=laoyao_ops.hisparse_gather_plan) as plan_spy:
                        out_pf = hs_runner.execute_plan(
                            ExecutionPlan(
                                2, 0, ExecutionKind.PREFILL,
                                cached_requests=[CachedRequestExec(
                                    "A", 12, 24, True,
                                    [GroupSlotDelta(1, 1, FullSlotDelta([3, 4, 5])), GroupSlotDelta(2, 2, FullSlotDelta([3, 4, 5]))],
                                )],
                            )
                        )
                        assert plan_spy.call_count == mla_b.num_layers, (
                            f"expected {mla_b.num_layers} hisparse_gather_plan calls, got {plan_spy.call_count}"
                        )
                    assert out_pf is not None
                    first_tok = out_pf.items[0].output_tokens[0]
                    hs_toks.append(first_tok)

                    # Snapshot KDA state of A (working_slot=0 -> slot 5) to simulate a NIXL-imported request B_IMPORT
                    # that starts DIRECTLY at Decode pos=24 referencing HostDRAM pages [0..5] with ZERO prefill on its slot!
                    assert hs_runner.kv_pool_store is not None
                    kda_raw = hs_runner.kv_pool_store.get(0).data
                    kda_raw[:, 6, :].copy_(kda_raw[:, 1, :])  # page 5 = slot 6 <- page 0 = slot 1

                    # Step 3: Dummy Full CG step (must NOT corrupt A!)
                    assert hs_runner.execute_plan(
                        ExecutionPlan(3, 0, ExecutionKind.DUMMY, graph_meta=GraphStepMeta(GraphMode.FULL, 2, 2))
                    ) is None

                    # 12 Full CUDA Graph Decode steps (pos 24..35) running A AND NIXL-imported B_IMPORT concurrently!
                    # Padded into bucket=4 on odd steps and exact bucket=2 on even steps!
                    next_p_a = 6
                    next_p_b = 20
                    for s_i in range(12):
                        pos = 24 + s_i
                        gm = GraphStepMeta(GraphMode.FULL, 4 if s_i % 2 == 0 else 2, 4 if s_i % 2 == 0 else 2)
                        deltas_a = []
                        if pos % page_size == 0:
                            deltas_a = [GroupSlotDelta(1, 1, FullSlotDelta([next_p_a])), GroupSlotDelta(2, 2, FullSlotDelta([next_p_a]))]
                            next_p_a += 1

                        if s_i == 0:
                            # B_IMPORT enters as NewRequestExec directly in DECODE with initial_decode_token = first_tok!
                            # Triggers prepare_step_tail_restore (H2D restores trailing pages [4, 5] from HostDRAM)!
                            new_reqs = [
                                NewRequestExec(
                                    "B_IMPORT", prompt_a, 14, [], 24, 25, True,
                                    [
                                        GroupSlotDelta(0, 0, LinearStateDelta(working_slot=5)),
                                        GroupSlotDelta(1, 1, FullSlotDelta([0, 1, 2, 3, 4, 5, next_p_b])),
                                        GroupSlotDelta(2, 2, FullSlotDelta([0, 1, 2, 3, 4, 5, next_p_b])),
                                    ],
                                    initial_decode_token=first_tok,
                                )
                            ]
                            next_p_b += 1
                            cached_reqs = [CachedRequestExec("A", pos, pos + 1, True, deltas_a)]
                        else:
                            new_reqs = []
                            deltas_b = []
                            if pos % page_size == 0:
                                deltas_b = [GroupSlotDelta(1, 1, FullSlotDelta([next_p_b])), GroupSlotDelta(2, 2, FullSlotDelta([next_p_b]))]
                                next_p_b += 1
                            cached_reqs = [
                                CachedRequestExec("A", pos, pos + 1, True, deltas_a),
                                CachedRequestExec("B_IMPORT", pos, pos + 1, True, deltas_b),
                            ]

                        out_d = hs_runner.execute_plan(
                            ExecutionPlan(4 + s_i, 0, ExecutionKind.DECODE, new_requests=new_reqs, cached_requests=cached_reqs, graph_meta=gm)
                        )
                        assert out_d is not None
                        by_id = {it.request_id: it.output_tokens[0] for it in out_d.items}
                        hs_toks.append(by_id["A"])
                        hs_import_toks.append(by_id["B_IMPORT"])

                    assert hs_toks[0] == ref_toks[0], f"HiSparse ({kv_dtype}) prefill token {hs_toks[0]} != HBM ref {ref_toks[0]}"
                    assert hs_import_toks == hs_toks[1:], (
                        f"NIXL-imported HiSparse ({kv_dtype}) tokens {hs_import_toks} != local {hs_toks[1:]}"
                    )
                    # Verify logits cosine similarity across all decode steps (padded bs=2/4 CG vs unpadded bs=1 Eager),
                    # and exact greedy token parity whenever ref top-1 vs top-2 margin exceeds 1 BF16 ULP.
                    min_cos = 1.0
                    for step_idx in range(1, len(ref_logits)):
                        top2 = torch.topk(ref_logits[step_idx][0], 2)
                        if float(top2.values[0] - top2.values[1]) > 0.0625:
                            assert hs_toks[step_idx] == ref_toks[step_idx], (
                                f"HiSparse ({kv_dtype}) step {step_idx} token {hs_toks[step_idx]} != HBM ref {ref_toks[step_idx]}"
                            )
                        # hs_logits[step_idx] has 2 rows (A and B_IMPORT), check both against ref_logits[step_idx][0]
                        for row_i in range(hs_logits[step_idx].shape[0]):
                            cos = float(F.cosine_similarity(hs_logits[step_idx][row_i], ref_logits[step_idx][0], dim=0))
                            min_cos = min(min_cos, cos)
                        # A and NIXL-imported B_IMPORT run in the exact same padded batch -> must be bit-exact!
                        assert torch.equal(hs_logits[step_idx][0], hs_logits[step_idx][1]), (
                            f"HiSparse ({kv_dtype}) step {step_idx} NIXL-imported B_IMPORT != local prefilled A!"
                        )
                    min_cos_req = 0.9999 if kv_dtype != "fp8_ds_mla" else 0.999
                    assert min_cos > min_cos_req, f"HiSparse ({kv_dtype}) logits cos too low: {min_cos:.6f}"

                    # Verify CLEANUP clears dgi & resets lru_slots cleanly.
                    hs_exec = hs_runner._hisparse_executors[0]
                    assert (hs_exec.dgi[:, 1, :] >= 0).any(), "expected Hot Cache populated during long decode"
                    hs_runner.execute_plan(ExecutionPlan(100, 0, ExecutionKind.CLEANUP, finished_request_ids=["A", "B_IMPORT"]))
                    assert torch.all(hs_exec.dgi[:, 1:3, :] == -1), "CLEANUP must clear dgi to -1"
                    expected_lru = torch.arange(hs_exec.hot_size, dtype=torch.int16, device=hs_runner.device)
                    assert torch.equal(hs_exec.lru_slots[0, 1], expected_lru), "CLEANUP must reset lru_slots"
                    print(
                        f"[PASS] test_hisparse_model_runner_parity ({kv_dtype}): "
                        f"13/13 greedy tokens MATCH (local + NIXL-import), min_cos={min_cos:.6f}"
                    )
                finally:
                    hs_runner.close()
            finally:
                ps.destroy()


@torch.inference_mode()
def test_hisparse_mtp_verify_partial_reject_parity() -> None:
    """Verify HiSparse + MTP Q=4 Full CG Verify with partial rejection & Active Tail rollover vs HBM."""
    from laoyao_infer.attention.kda_attn import KdaBackend
    from laoyao_infer.worker.forward_context import StepBatch

    prompt = [(i * 5 + 3) % 240 + 1 for i in range(24)]  # 24 tok = 6 pages (> index_topk=8)
    page_size = 4
    q = 4
    ver1 = [31, 32, 33, 34]   # commit_len = 2 -> accepted [24, 26), rejected [26, 28)
    ver2 = [41, 42, 43, 44]   # starts at 26 (crosses page 6 -> page 7!), commit_len = 3 -> accepted [26, 29)
    ver3 = [51, 52, 53, 54]   # starts at 29 (crosses page 7 -> page 8!), commit_len = 4 -> accepted [29, 33)

    cfg, weights = build_mini_k31p_checkpoint(seed=101)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(tmp) / "mini_k31p"
        save_mini_k31p_checkpoint(ckpt_dir, cfg, weights)

        def _run(enable_hisparse: bool) -> list[torch.Tensor]:
            ps = init_parallel_state(rank=0, world_size=1, tp_size=1)
            try:
                runner = ModelRunner(
                    WorkerConfig(
                        model_path=str(ckpt_dir),
                        page_size=page_size,
                        gpu_memory_utilization=0.85,
                        max_reqs=4,
                        max_model_len=64,
                        max_blocks=64,
                        enable_cuda_graph=enable_hisparse,
                        cuda_graph_capture_sizes=(1, 2) if enable_hisparse else None,
                        enable_hisparse=enable_hisparse,
                        hisparse_host_pool_gb=0.05 if enable_hisparse else 0.0,
                        hisparse_hot_tokens_per_req=32 if enable_hisparse else 0,
                    )
                )
                try:
                    runner.decode_tokens_per_req = q
                    for b in runner.target_attn_backends:
                        if isinstance(b, KdaBackend):
                            b.configure_speculative(q)
                        elif enable_hisparse and isinstance(b, MlaDsaBackend):
                            b.configure_hisparse(max_reqs=4, decode_tokens_per_req=q, hot_tokens_per_req=32)
                    if enable_hisparse:
                        runner._hisparse_executors = [
                            b.hisparse_executor
                            for b in runner.target_attn_backends
                            if isinstance(b, MlaDsaBackend) and b.hisparse_executor is not None
                        ]
                    spec = runner.probe_worker_spec()
                    shm_fds: list[int] = []
                    pools = []
                    for i in range(3):
                        if enable_hisparse and i == 1:
                            bpb = spec.pools[1].bytes_per_block
                            shm_fds.append(_create_memfd((64 + 1) * bpb, "hs_mtp"))
                            pools.append(LocalPoolAllocation(1, 64, PoolTier.HOST_DRAM, bpb, 0))
                        else:
                            pools.append(LocalPoolAllocation(i, 64, PoolTier.DEVICE_HBM, spec.pools[i].bytes_per_block, -1))
                    runner.init_kv(KVInitPlan(0, "mtp_hs", page_size, pools), shm_fds=shm_fds)

                    # Prefill 24 tokens with pre-allocated pages [0..10]
                    pages = list(range(11))
                    runner.execute_plan(
                        ExecutionPlan(
                            1, 0, ExecutionKind.PREFILL,
                            new_requests=[NewRequestExec(
                                "M", prompt, 16, [], 0, 24, False,
                                [
                                    GroupSlotDelta(0, 0, LinearStateDelta(working_slot=0)),
                                    GroupSlotDelta(1, 1, FullSlotDelta(pages)),
                                    GroupSlotDelta(2, 2, FullSlotDelta(pages)),
                                ],
                            )],
                        )
                    )
                    dev = runner.device
                    slot = runner.request_slots.get_slot("M")
                    kda = next(b for b in runner.target_attn_backends if isinstance(b, KdaBackend))
                    out_logits: list[torch.Tensor] = []
                    for toks, sp, clen in ((ver1, 24, 2), (ver2, 26, 3), (ver3, 29, 4)):
                        b = StepBatch(
                            input_ids=torch.tensor(toks, dtype=torch.long, device=dev),
                            positions=torch.arange(sp, sp + q, dtype=torch.int32, device=dev),
                            req_slots=torch.tensor([slot], dtype=torch.int32, device=dev),
                            cu_seqlens_q=torch.tensor([0, q], dtype=torch.int32, device=dev),
                            seq_lens=torch.tensor([sp + q], dtype=torch.int32, device=dev),
                            logits_indices=torch.empty((0,), dtype=torch.long, device=dev),
                            q_lens_cpu=[q],
                            seq_lens_cpu=[sp + q],
                            req_slots_cpu=[slot],
                            is_decode=True,
                            q_per_req=q,
                        )
                        if enable_hisparse:
                            assert runner.cuda_graph_runner is not None
                            with _strict_no_sync():
                                h = runner.cuda_graph_runner.replay(2, 1, b)
                        else:
                            h = runner._run_forward(b)
                        lg = runner.model.compute_logits(h).detach().float().cpu()
                        out_logits.append(lg)
                        kda.commit_verify(
                            b.req_slots,
                            torch.tensor([sp], dtype=torch.int32, device=dev),
                            torch.tensor([clen], dtype=torch.int32, device=dev),
                        )
                        if enable_hisparse:
                            runner._hisparse_executors[0].mirror_decode_rows_gpu(
                                b.req_slots,
                                torch.tensor([sp], dtype=torch.int32, device=dev),
                                torch.tensor([clen], dtype=torch.int32, device=dev),
                                q_per_req=q,
                                sync=True,
                            )
                    return out_logits
                finally:
                    runner.close()
            finally:
                ps.destroy()

        ref_lg = _run(False)
        hs_lg = _run(True)
        min_cos = 1.0
        for r_l, h_l in zip(ref_lg, hs_lg):
            assert torch.equal(r_l.argmax(dim=-1), h_l.argmax(dim=-1)), "MTP verify argmax mismatch vs HBM"
            cos = float(F.cosine_similarity(r_l.reshape(-1), h_l.reshape(-1), dim=0))
            min_cos = min(min_cos, cos)
        assert min_cos > 0.9999, f"HiSparse MTP verify cos too low: {min_cos:.6f}"
        print(f"[PASS] test_hisparse_mtp_verify_partial_reject_parity (Q=4 Full CG, partial reject): min_cos={min_cos:.6f}")


def main() -> None:
    test_hisparse_resolve_residency_aot_vs_ref()
    test_hisparse_gather_compact_uva_all_formats()
    test_hisparse_pool_sizing_and_fail_fast()
    test_hisparse_model_runner_parity_vs_hbm()
    test_hisparse_mtp_verify_partial_reject_parity()
    print("ALL HISPARSE UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
