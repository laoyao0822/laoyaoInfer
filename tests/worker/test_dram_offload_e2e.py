"""Real GPU E2E verification for L2 Shared Host DRAM offloading (`kernels/kv_copy.py` + `ModelRunner`).

Verifies:
1. `copy_kv_pages()` unit test on real `memfd` + `SharedPinnedBuffer` + `PhysicalKVPool`:
   coalesced & scattered D2H/H2D, per-layer & all-layer, slot-0 padding sink preservation.
2. Single-GPU Hybrid Mini-K3.1p (KDA + MLA) Full CUDA Graph:
   HBM watermark Demote -> HBM pressure overwrite -> L2 DRAM Promote (both MLA pages & KDA @64 state) -> bit-exact parity.
3. Multi-GPU TP=2 L2 DRAM Offload:
   mixed `tp_shared=True` (MLA, rank-0 single-writer) + `tp_shared=False` (KDA, all-TP sharded) Demote & Promote parity.
4. Multi-GPU DP=2 EP=2 Cross-DP Shared `memfd` DRAM Reuse:
   DP 0 computes & demotes to shared DRAM -> DP 1 promotes from the same shared `memfd` -> bit-exact parity.
5. MTP DSpark (`K=7`) + Full CG + L2 DRAM Offload:
   async `_kda_stream` + `_transfer_stream` + Draft SWA/MLA/KDA Demote & Promote -> bit-exact parity.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time

import torch

TESTS_WORKER_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from laoyao_infer.ipc.wire_codec import KVTransferOp, PoolTier
from laoyao_infer.kernels import copy_kv_pages
from laoyao_infer.kv_pool import KVPoolStore, PhysicalKVPool, SharedPinnedBuffer
from laoyao_infer.worker.local_transfer_executor import LocalTransferExecutor
from test_dspark_mtp_e2e import (
    _Server,
    _metric_value,
    _run_grpc,
    build_mini_dspark_checkpoint,
    save_mini_dspark_checkpoint,
)
from test_kimi_k3_e2e import build_mini_k31p_checkpoint, save_mini_k31p_checkpoint


def test_copy_kv_pages_shared_pinned() -> None:
    dev = torch.device("cuda:0")
    num_layers, hbm_blocks, dram_blocks, page_bytes = 4, 10, 12, 2048
    hbm_data = torch.randint(0, 256, (num_layers, hbm_blocks + 1, page_bytes), dtype=torch.uint8, device=dev)
    hbm_data[:, 0, :].zero_()
    hbm_pool = PhysicalKVPool(
        local_pool_id=0,
        tier=PoolTier.DEVICE_HBM,
        num_layers=num_layers,
        num_blocks=hbm_blocks,
        page_bytes_per_layer=page_bytes,
        data=hbm_data,
        page_offset=1,
    )

    total_dram_bytes = num_layers * dram_blocks * page_bytes
    fd = os.memfd_create("test_kv_copy_dram", os.MFD_CLOEXEC)
    os.ftruncate(fd, total_dram_bytes)
    shared = SharedPinnedBuffer(fd, total_dram_bytes, align_granularity=page_bytes, register_cuda=True)
    dram_pool = PhysicalKVPool(
        local_pool_id=1,
        tier=PoolTier.HOST_DRAM,
        num_layers=num_layers,
        num_blocks=dram_blocks,
        page_bytes_per_layer=page_bytes,
        data=shared.tensor.view(num_layers, dram_blocks, page_bytes),
        page_offset=0,
        shared_buf=shared,
    )
    try:
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        # Mixed contiguous run (0,1,2 -> 4,5,6) + scattered pair (7 -> 11) => 2 coalesced runs x 4 layers = 8 descs.
        pairs = [(2, 6), (7, 11), (0, 4), (1, 5)]
        n_desc = copy_kv_pages([(hbm_pool, dram_pool, pairs)], stream=stream)
        assert n_desc == 2 * num_layers, f"expected {2 * num_layers} coalesced descriptors, got {n_desc}"
        stream.synchronize()
        for sp, dp in pairs:
            assert torch.equal(hbm_pool.data[:, sp + 1].cpu(), dram_pool.data[:, dp])

        # Overwrite HBM pages 3, 4, 8, 9 with zeros and Promote back per-layer (layer_idx=0..L-1).
        back_pairs = [(4, 3), (5, 4), (6, 8), (11, 9)]
        for _, hp in back_pairs:
            hbm_pool.data[:, hp + 1].zero_()
        stream.wait_stream(torch.cuda.current_stream(dev))
        for l_idx in range(num_layers):
            n_l = copy_kv_pages([(dram_pool, hbm_pool, back_pairs)], stream=stream, layer_idx=l_idx)
            assert n_l == 3  # (4,3)-(5,4) coalesced + (6,8) + (11,9)
        stream.synchronize()

        for (orig_hp, dp), (_, new_hp) in zip([(0, 4), (1, 5), (2, 6), (7, 11)], back_pairs):
            assert torch.equal(hbm_pool.data[:, orig_hp + 1], hbm_pool.data[:, new_hp + 1])
        assert int(hbm_pool.data[:, 0].abs().sum().item()) == 0, "HBM slot 0 padding sink corrupted!"
        print("[PASS] kernels/kv_copy.py SharedPinnedBuffer D2H/H2D (coalesced + scattered + per-layer)")
    finally:
        dram_pool.close()
        hbm_pool.close()


def _wait_metric(monitor_port: int, name: str, min_value: float, timeout_s: float = 3.0) -> float:
    deadline = time.monotonic() + timeout_s
    val = _metric_value(monitor_port, name)
    while val < min_value and time.monotonic() < deadline:
        time.sleep(0.01)
        val = _metric_value(monitor_port, name)
    return val


def test_local_transfer_executor_dual_stream_per_layer() -> None:
    """Verify dual-stream H2D+D2H overlap, interleaved KDA+MLA per-layer events, and non-blocking/drain acks."""
    dev = torch.device("cuda:0")
    specs = [(0, 3, 2048), (1, 1, 4096), (2, 2, 1024)]  # group 0 KDA(3L), group 1 MLA(1L), group 2 Draft SWA(2L)
    hbm_blocks, dram_blocks = 8, 8
    pools: dict[int, PhysicalKVPool] = {}
    for gid, n_layers, p_bytes in specs:
        hbm_t = torch.randint(0, 256, (n_layers, hbm_blocks + 1, p_bytes), dtype=torch.uint8, device=dev)
        hbm_t[:, 0, :].zero_()
        pools[gid] = PhysicalKVPool(gid, PoolTier.DEVICE_HBM, n_layers, hbm_blocks, p_bytes, hbm_t, page_offset=1)

        total_bytes = n_layers * dram_blocks * p_bytes
        fd = os.memfd_create(f"test_exec_dram_{gid}", os.MFD_CLOEXEC)
        os.ftruncate(fd, total_bytes)
        shared = SharedPinnedBuffer(fd, total_bytes, align_granularity=p_bytes, register_cuda=True)
        pools[3 + gid] = PhysicalKVPool(
            3 + gid,
            PoolTier.HOST_DRAM,
            n_layers,
            dram_blocks,
            p_bytes,
            shared.tensor.view(n_layers, dram_blocks, p_bytes),
            page_offset=0,
            shared_buf=shared,
        )

    store = KVPoolStore(pools)
    try:
        # Interleaved forward order: KDA L0, L1, L2 -> MLA L0; Draft SWA (gid=2) trails at tail.
        target_order = [(0, 0), (0, 1), (0, 2), (1, 0)]
        executor = LocalTransferExecutor(dev, store, target_order, num_target_groups=2)

        # 1. Async D2H (Demote) across all 3 pools -> drain_all() flushes all 3 transfer_ids.
        d2h_ops = [
            KVTransferOp(101, 0, 1, 3, 2),
            KVTransferOp(102, 1, 2, 4, 3),
            KVTransferOp(103, 2, 3, 5, 4),
        ]
        handles = executor.start(d2h_ops, per_layer_h2d=True)
        assert handles is None  # D2H-only needs no H2D wait handles.
        drained = executor.drain_all()
        assert [r.transfer_id for r in drained] == [101, 102, 103] and all(r.success for r in drained)

        # 2. Full-duplex simultaneous H2D (Promote with per-layer events) + D2H (Demote another page).
        for gid, dst_p in ((0, 5), (1, 6), (2, 7)):
            pools[gid].data[:, dst_p + 1].zero_()
        mixed_ops = [
            KVTransferOp(201, 3, 2, 0, 5),
            KVTransferOp(202, 4, 3, 1, 6),
            KVTransferOp(203, 5, 4, 2, 7),
            KVTransferOp(204, 0, 2, 3, 6),
        ]
        handles = executor.start(mixed_ops, per_layer_h2d=True)
        assert handles is not None and handles.layer_ready_events is not None and handles.h2d_done_event is not None
        assert list(handles.layer_ready_events.keys()) == target_order

        # Simulate Target per-layer GPU wait, then Draft tail wait on h2d_done_event.
        cstream = torch.cuda.current_stream(dev)
        for key in target_order:
            cstream.wait_event(handles.layer_ready_events[key])
        cstream.wait_event(handles.h2d_done_event)
        cstream.synchronize()

        assert torch.equal(pools[0].data[:, 2], pools[0].data[:, 6])
        assert torch.equal(pools[1].data[:, 3], pools[1].data[:, 7])
        assert torch.equal(pools[2].data[:, 4], pools[2].data[:, 8])
        # Non-blocking poll_completed() picks up finished H2D immediately; drain_all() flushes remaining D2H.
        polled = executor.poll_completed()
        drained2 = executor.drain_all()
        all_ids = sorted(r.transfer_id for r in (*polled, *drained2))
        assert all_ids == [201, 202, 203, 204]
        assert torch.equal(pools[0].data[:, 3].cpu(), pools[3].data[:, 6])
        print("[PASS] LocalTransferExecutor dual-stream full-duplex + interleaved per-layer H2D + event.query()/drain")
    finally:
        store.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", type=Path, default=REPO_ROOT / "build" / "laoyao-infer")
    ap.add_argument("--client-bin", type=Path, default=REPO_ROOT / "build" / "laoyao_grpc_client")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    ngpu = torch.cuda.device_count()

    test_copy_kv_pages_shared_pinned()
    test_local_transfer_executor_dual_stream_per_layer()

    with tempfile.TemporaryDirectory(prefix="laoyao_dram_e2e_") as td:
        tmp = Path(td)
        target_cfg, target_w = build_mini_k31p_checkpoint(seed=2026)
        target_dir = tmp / "mini_k31p"
        save_mini_k31p_checkpoint(target_dir, target_cfg, target_w)
        dspark_cfg, dspark_w = build_mini_dspark_checkpoint(target_cfg, block_size=7, seed=2027)
        dspark_dir = tmp / "mini_dspark"
        save_mini_dspark_checkpoint(dspark_dir, dspark_cfg, dspark_w)

        prefix64 = [(i * 17 + 5) % 240 + 1 for i in range(64)]
        prompt_a = prefix64 + [11, 22, 33, 44, 55, 66, 77, 88]  # len=72
        prompt_a2 = prefix64 + [91, 92, 93, 94, 95, 96, 97, 98]  # len=72 (shares @64 prefix!)
        prompt_b = [(i * 23 + 11) % 240 + 1 for i in range(72)]
        prompt_c = [(i * 29 + 19) % 240 + 1 for i in range(72)]
        pa_csv = ",".join(map(str, prompt_a))
        pa2_csv = ",".join(map(str, prompt_a2))
        pb_csv = ",".join(map(str, prompt_b))
        pc_csv = ",".join(map(str, prompt_c))

        # Cold single-GPU reference for prompt_a2 (chunk=64 exact KDA boundary alignment).
        ref_srv = _Server(
            args.server_bin,
            target_dir,
            ["--max_blocks=32", "--kda_checkpoint_interval=0", "--chunked_prefill_size=64"],
        )
        try:
            ref_a2 = _run_grpc(args.client_bin, ref_srv.addr, [f"ref-a2\tprefill\t8\t\t0\t{pa2_csv}"])["ref-a2"][1]
        finally:
            ref_srv.stop()

        # 1. Single-GPU Full CG + Tight HBM + Shared DRAM Watermark Demote -> Evict -> Promote (KDA + MLA).
        dram_flags = [
            "--max_blocks=10",
            "--linear_state_slots=3",
            "--dram_kv_blocks=24",
            "--enable_watermark=true",
            "--hbm_high_watermark=0.30",
            "--hbm_low_watermark=0.10",
            "--kda_checkpoint_interval=64",
            "--kda_decode_snapshot_mode=latest_only",
            "--chunked_prefill_size=64",
            "--enable_cuda_graph=true",
            "--cuda_graph_capture_sizes=[1,2,4]",
        ]
        s1 = _Server(args.server_bin, target_dir, dram_flags)
        try:
            _run_grpc(args.client_bin, s1.addr, [f"a1\tprefill\t6\t\t0\t{pa_csv}"])
            _run_grpc(args.client_bin, s1.addr, [f"b1\tprefill\t6\t\t0\t{pb_csv}"])
            _run_grpc(args.client_bin, s1.addr, [f"c1\tprefill\t6\t\t0\t{pc_csv}"])
            demoted = _wait_metric(s1.monitor_port, "laoyao_watermark_demote_pages_total", 5)
            assert demoted >= 5, f"expected >=5 demoted pages (4 MLA + 1 KDA), got {demoted}"

            got_a2 = _run_grpc(args.client_bin, s1.addr, [f"a2\tprefill\t8\t\t0\t{pa2_csv}"])["a2"][1]
            promoted = _wait_metric(s1.monitor_port, "laoyao_dram_promote_pages_total", 5)
            hits = _metric_value(s1.monitor_port, "laoyao_prefix_hit_tokens_total")
            assert promoted >= 5, f"expected >=5 promoted pages from DRAM (4 MLA + 1 KDA), got {promoted}"
            assert hits >= 64, f"expected >=64 prefix hit tokens from DRAM, got {hits}"
            assert got_a2 == ref_a2, f"DRAM Promote parity mismatch:\n{got_a2}\n{ref_a2}"
            print(f"[PASS] Single-GPU KDA+MLA Full CG L2 DRAM Offload (demoted={int(demoted)}, promoted={int(promoted)}, hits={int(hits)})")
        finally:
            s1.stop()

        if ngpu >= 2:
            # 2. Multi-GPU TP=2 (tp_shared=True MLA rank-0 writer + tp_shared=False KDA all-TP sharded).
            tp2_ref_srv = _Server(
                args.server_bin,
                target_dir,
                ["--max_blocks=32", "--kda_checkpoint_interval=0", "--chunked_prefill_size=64"],
                tp_size=2,
            )
            try:
                ref_tp2 = _run_grpc(args.client_bin, tp2_ref_srv.addr, [f"r\tprefill\t8\t\t0\t{pa2_csv}"])["r"][1]
            finally:
                tp2_ref_srv.stop()

            tp2 = _Server(args.server_bin, target_dir, dram_flags, tp_size=2)
            try:
                _run_grpc(args.client_bin, tp2.addr, [f"a1\tprefill\t6\t\t0\t{pa_csv}"])
                _run_grpc(args.client_bin, tp2.addr, [f"b1\tprefill\t6\t\t0\t{pb_csv}"])
                _run_grpc(args.client_bin, tp2.addr, [f"c1\tprefill\t6\t\t0\t{pc_csv}"])
                dem2 = _wait_metric(tp2.monitor_port, "laoyao_watermark_demote_pages_total", 5)
                got_tp2 = _run_grpc(args.client_bin, tp2.addr, [f"a2\tprefill\t8\t\t0\t{pa2_csv}"])["a2"][1]
                pro2 = _wait_metric(tp2.monitor_port, "laoyao_dram_promote_pages_total", 5)
                assert dem2 >= 5 and pro2 >= 5, f"TP=2 expected demote>=5 & promote>=5, got {dem2}, {pro2}"
                assert got_tp2 == ref_tp2, f"TP=2 DRAM Promote parity mismatch:\n{got_tp2}\n{ref_tp2}"
                print(f"[PASS] TP=2 Mixed tp_shared(MLA) + sharded(KDA) L2 DRAM Offload (demoted={int(dem2)}, promoted={int(pro2)})")
            finally:
                tp2.stop()

            # 3. Multi-GPU DP=2 EP=2 Cross-DP Shared memfd DRAM Reuse (DP 0 Demotes -> DP 1 Promotes!).
            dp2_flags = [
                "--dp_balance_policy=round_robin",
                "--max_blocks=10",
                "--linear_state_slots=3",
                "--dram_kv_blocks=24",
                "--enable_watermark=true",
                "--hbm_high_watermark=0.30",
                "--hbm_low_watermark=0.10",
                "--kda_checkpoint_interval=64",
                "--kda_decode_snapshot_mode=latest_only",
                "--chunked_prefill_size=64",
                "--enable_cuda_graph=true",
                "--cuda_graph_capture_sizes=[1,2]",
            ]
            dp2_ref_srv = _Server(
                args.server_bin,
                target_dir,
                ["--max_blocks=32", "--kda_checkpoint_interval=0", "--chunked_prefill_size=64"],
                dp_size=2,
                ep_size=2,
                cuda_visible="0,1",
            )
            try:
                ref_dp2 = _run_grpc(args.client_bin, dp2_ref_srv.addr, [f"r\tprefill\t8\t\t0\t{pa2_csv}"])["r"][1]
            finally:
                dp2_ref_srv.stop()

            dp2 = _Server(args.server_bin, target_dir, dp2_flags, dp_size=2, ep_size=2, cuda_visible="0,1")
            try:
                # round_robin: req0 -> DP 0 (publishes & demotes prompt_a to shared memfd DRAM),
                #              req1 -> DP 1 (unrelated), req2 -> DP 0 (pressures DP 0 HBM),
                #              req3 -> DP 1 (prompt_a2 hits shared DRAM from DP 0 -> Promotes onto DP 1 GPU 1!).
                _run_grpc(args.client_bin, dp2.addr, [f"dp-a1\tprefill\t6\t\t0\t{pa_csv}"])
                _run_grpc(args.client_bin, dp2.addr, [f"dp-b1\tprefill\t6\t\t0\t{pb_csv}"])
                _run_grpc(args.client_bin, dp2.addr, [f"dp-c1\tprefill\t6\t\t0\t{pc_csv}"])
                dem_dp = _wait_metric(dp2.monitor_port, "laoyao_watermark_demote_pages_total", 5)
                got_dp2 = _run_grpc(args.client_bin, dp2.addr, [f"dp-a2\tprefill\t8\t\t0\t{pa2_csv}"])["dp-a2"][1]
                pro_dp = _wait_metric(dp2.monitor_port, "laoyao_dram_promote_pages_total", 5)
                hits_dp = _metric_value(dp2.monitor_port, "laoyao_prefix_hit_tokens_total")
                assert dem_dp >= 5 and pro_dp >= 5 and hits_dp >= 64, (
                    f"DP=2 cross-DP DRAM reuse failed: dem={dem_dp}, pro={pro_dp}, hits={hits_dp}"
                )
                assert got_dp2 == ref_dp2, f"DP=2 cross-DP DRAM Promote mismatch:\n{got_dp2}\n{ref_dp2}"
                print(
                    f"[PASS] DP=2 EP=2 Cross-DP Shared memfd DRAM Reuse "
                    f"(DP0 demoted={int(dem_dp)} -> DP1 promoted={int(pro_dp)}, hits={int(hits_dp)})"
                )
            finally:
                dp2.stop()

        # 4. MTP DSpark (K=7) + Full CG + L2 DRAM Offload (MLA + KDA RecoverSSM + Draft SWA all in DRAM!).
        mtp_ref_srv = _Server(
            args.server_bin,
            target_dir,
            [
                "--max_blocks=32",
                "--kda_checkpoint_interval=0",
                "--chunked_prefill_size=64",
                f"--speculative_model_path={dspark_dir}",
                "--num_speculative_tokens=7",
                "--max_in_flight_steps=2",
            ],
        )
        try:
            ref_mtp = _run_grpc(args.client_bin, mtp_ref_srv.addr, [f"rm\tprefill\t12\t\t0\t{pa2_csv}"])["rm"][1]
        finally:
            mtp_ref_srv.stop()

        mtp_dram = _Server(
            args.server_bin,
            target_dir,
            [
                *dram_flags,
                f"--speculative_model_path={dspark_dir}",
                "--num_speculative_tokens=7",
                "--max_in_flight_steps=2",
            ],
        )
        try:
            _run_grpc(args.client_bin, mtp_dram.addr, [f"ma1\tprefill\t12\t\t0\t{pa_csv}"])
            _run_grpc(args.client_bin, mtp_dram.addr, [f"mb1\tprefill\t12\t\t0\t{pb_csv}"])
            _run_grpc(args.client_bin, mtp_dram.addr, [f"mc1\tprefill\t12\t\t0\t{pc_csv}"])
            dem_m = _wait_metric(mtp_dram.monitor_port, "laoyao_watermark_demote_pages_total", 9)
            got_mtp = _run_grpc(args.client_bin, mtp_dram.addr, [f"ma2\tprefill\t12\t\t0\t{pa2_csv}"])["ma2"][1]
            pro_m = _wait_metric(mtp_dram.monitor_port, "laoyao_dram_promote_pages_total", 9)
            assert dem_m >= 9 and pro_m >= 9, f"MTP DRAM expected >=9 pages (4 MLA + 4 SWA + 1 KDA), got {dem_m}, {pro_m}"
            assert got_mtp == ref_mtp, f"MTP K=7 DRAM Promote parity mismatch:\n{got_mtp}\n{ref_mtp}"
            print(f"[PASS] MTP DSpark (K=7) Full CG + KDA/MLA/SWA L2 DRAM Offload (demoted={int(dem_m)}, promoted={int(pro_m)})")
        finally:
            mtp_dram.stop()

    print("ALL L2 SHARED HOST DRAM OFFLOAD E2E TESTS PASSED")


if __name__ == "__main__":
    main()
