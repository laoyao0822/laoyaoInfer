"""Minimal test-only Python worker exercising wire_codec over socketpair."""

from __future__ import annotations

import mmap
import os
import sys
import time

from laoyao_infer.ipc.wire_codec import (
    CacheGroupKind,
    CacheGroupSpec,
    ExecutionKind,
    FullSlotDelta,
    GraphMode,
    GraphStepMeta,
    InitAck,
    IpcSocket,
    LinearStateDelta,
    LocalPoolSpec,
    MsgType,
    PoolTier,
    SwaSlotDelta,
    TransferResult,
    WorkerItemOutput,
    WorkerOutput,
    WorkerSpec,
    decode_execution_plan,
    decode_kv_init_plan,
    encode_init_ack,
    encode_worker_output,
    encode_worker_spec,
)


def main() -> int:
    rank = int(os.environ["LAOYAO_RANK"])
    output_rank = int(os.environ["LAOYAO_OUTPUT_RANK"])
    dp_rank = int(os.environ.get("LAOYAO_DP_RANK", "0"))
    ipc_fd = int(os.environ["LAOYAO_IPC_FD"])
    mode = os.environ.get("FAKE_WORKER_MODE", "normal")

    sock = IpcSocket(ipc_fd)
    shm_mm: mmap.mmap | None = None
    shm_fd = -1
    try:
        if mode in ("dp2_shm_shared", "dp2_shm_sharded"):
            tp_shared = mode == "dp2_shm_shared"
            block_bytes = 4096
            spec = WorkerSpec(
                rank=rank,
                page_size=4,
                groups=[CacheGroupSpec(CacheGroupKind.FULL)],
                pools=[
                    LocalPoolSpec(0, 16, [0], PoolTier.DEVICE_HBM, False, block_bytes),
                    LocalPoolSpec(1, 16, [0], PoolTier.HOST_DRAM, tp_shared, block_bytes),
                ],
            )
            sock.send_frame(encode_worker_spec(spec))

            msg = sock.recv_frame_with_fds()
            if msg is None or msg[0] != MsgType.INIT_KV:
                return 2
            init_plan = decode_kv_init_plan(msg[1])
            fds = msg[2]
            dram_allocs = [p for p in init_plan.pools if p.tier == PoolTier.HOST_DRAM]
            if len(dram_allocs) != 1 or len(fds) != 1 or dram_allocs[0].shm_fd_index != 0:
                sock.send_frame(encode_init_ack(InitAck(False, f"bad shm init_plan: {init_plan}, fds={fds}")))
                return 3
            shm_fd = fds[0]
            expected_bytes = dram_allocs[0].num_blocks * dram_allocs[0].bytes_per_block
            st_size = os.fstat(shm_fd).st_size
            if st_size < expected_bytes:
                sock.send_frame(encode_init_ack(InitAck(False, f"shm size too small: {st_size} < {expected_bytes}")))
                return 3
            shm_mm = mmap.mmap(shm_fd, st_size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            sock.send_frame(encode_init_ack(InitAck(True, "")))
            expected_groups = 1
        elif mode == "dp2_dram":
            # 多 DP + 共享 DRAM 模式：DP0 HBM {16, 12} -> 12，DP1 HBM {20, 18} -> 18，共享 DRAM -> 64。
            hbm_by_rank = [16, 12, 20, 18]
            spec = WorkerSpec(
                rank=rank,
                page_size=4,
                groups=[CacheGroupSpec(CacheGroupKind.FULL)],
                pools=[
                    LocalPoolSpec(0, hbm_by_rank[rank], [0], PoolTier.DEVICE_HBM, False),
                    LocalPoolSpec(1, 64, [0], PoolTier.HOST_DRAM, True),
                ],
            )
            sock.send_frame(encode_worker_spec(spec))

            msg = sock.recv_frame()
            if msg is None or msg[0] != MsgType.INIT_KV:
                return 2
            init_plan = decode_kv_init_plan(msg[1])
            expected_hbm = 12 if dp_rank == 0 else 18
            expected = {
                0: (expected_hbm, PoolTier.DEVICE_HBM),
                1: (64, PoolTier.HOST_DRAM),
            }
            actual = {p.local_pool_id: (p.num_blocks, p.tier) for p in init_plan.pools}
            if init_plan.rank != rank or init_plan.page_size != 4 or actual != expected:
                sock.send_frame(encode_init_ack(InitAck(False, f"unexpected dp2 init_plan: {actual}")))
                return 3
            sock.send_frame(encode_init_ack(InitAck(True, "")))
            expected_groups = 1
        else:
            # 故意构造跨 rank 非对称可用块数，验证 C++ KVPoolBuilder 对齐后下发的 KVInitPlan。
            full_blocks = 16 if rank == 0 else 12
            swa_blocks = 16 if rank == 0 else 14
            kda_blocks = 10 if rank == 0 else 8
            spec = WorkerSpec(
                rank=rank,
                page_size=4,
                groups=[
                    CacheGroupSpec(CacheGroupKind.FULL),
                    CacheGroupSpec(CacheGroupKind.SWA, window_tokens=4),
                    CacheGroupSpec(CacheGroupKind.LINEAR_STATE, checkpoint_interval=4),
                ],
                pools=[
                    LocalPoolSpec(0, full_blocks, [0]),
                    LocalPoolSpec(1, swa_blocks, [1]),
                    LocalPoolSpec(2, kda_blocks, [2]),
                ],
            )
            sock.send_frame(encode_worker_spec(spec))

            msg = sock.recv_frame()
            if msg is None or msg[0] != MsgType.INIT_KV:
                return 2
            init_plan = decode_kv_init_plan(msg[1])
            expected = {0: 12, 1: 14, 2: 8}
            actual = {p.local_pool_id: p.num_blocks for p in init_plan.pools}
            if init_plan.rank != rank or init_plan.page_size != 4 or actual != expected:
                sock.send_frame(encode_init_ack(InitAck(False, f"unexpected init_plan: {actual}")))
                return 3
            sock.send_frame(encode_init_ack(InitAck(True, "")))
            expected_groups = 3

        active_reqs: set[str] = set()
        scripted_tokens = [10, 20, 99]
        sample_counts: dict[str, int] = {}

        while True:
            frame = sock.recv_frame()
            if frame is None:
                return 0
            msg_type, payload = frame
            if msg_type == MsgType.SHUTDOWN:
                return 0
            if msg_type != MsgType.EXEC_PLAN:
                return 4

            plan = decode_execution_plan(payload)
            if mode == "check_graph_meta":
                expected_meta = {
                    1: GraphStepMeta(GraphMode.EAGER, 0, 0),
                    2: GraphStepMeta(GraphMode.FULL, 2, 2),
                    3: None,
                    4: GraphStepMeta(GraphMode.FULL, 1, 1),
                    5: GraphStepMeta(GraphMode.EAGER, 0, 0),
                }.get(plan.step_id)
                if plan.graph_meta != expected_meta:
                    raise RuntimeError(
                        f"rank {rank} step {plan.step_id} graph_meta mismatch: got {plan.graph_meta}, expected {expected_meta}"
                    )
            for rid in plan.finished_request_ids:
                active_reqs.discard(rid)

            for req in plan.new_requests:
                if len(req.slots) != expected_groups:
                    raise RuntimeError(f"expected {expected_groups} initial group deltas for {req.request_id}")
                assert isinstance(req.slots[0].payload, FullSlotDelta) and req.slots[0].payload.appended_pages
                if expected_groups == 3:
                    assert isinstance(req.slots[1].payload, SwaSlotDelta) and req.slots[1].payload.appended_pages
                    assert isinstance(req.slots[2].payload, LinearStateDelta) and req.slots[2].payload.working_slot is not None
                active_reqs.add(req.request_id)

            for req in plan.cached_requests:
                if req.request_id not in active_reqs:
                    raise RuntimeError(f"cached request not tracked: {req.request_id}")

            if mode in ("dp2_shm_shared", "dp2_shm_sharded"):
                assert shm_mm is not None
                # step 1 (DP0): rank 0 写标记 0xA0，rank 1 写标记 0xB1（tp_shared=True 写 offset 16，False 各自写 offset 0）。
                # step 2 (DP1): rank 2 校验可见 rank 0 的 0xA0；rank 3 校验 tp_shared=True 见 0xA0+0xB1、False 仅见 0xB1。
                if plan.step_id == 1:
                    if rank == 0:
                        shm_mm[0:4] = b"\xa0\xa1\xa2\xa3"
                    elif rank == 1:
                        off = 16 if mode == "dp2_shm_shared" else 0
                        shm_mm[off : off + 4] = b"\xb1\xb2\xb3\xb4"
                elif plan.step_id == 2:
                    if rank == 2 and shm_mm[0:4] != b"\xa0\xa1\xa2\xa3":
                        raise RuntimeError(f"rank 2 shm mismatch: {shm_mm[0:4]!r}")
                    if rank == 3:
                        if mode == "dp2_shm_shared":
                            if shm_mm[0:4] != b"\xa0\xa1\xa2\xa3" or shm_mm[16:20] != b"\xb1\xb2\xb3\xb4":
                                raise RuntimeError(f"rank 3 shared shm mismatch: {shm_mm[0:20]!r}")
                        else:
                            if shm_mm[0:4] != b"\xb1\xb2\xb3\xb4":
                                raise RuntimeError(f"rank 3 sharded shm mismatch: {shm_mm[0:4]!r}")

            # dp2_dram 中 pool 1 为 tp_shared=True 共享 DRAM：仅 D2H 写入(dst==1)限定单写者，H2D 升迁(dst==0)全 TP 并发读。
            if mode == "dp2_dram" and rank != output_rank and any(x.dst_local_pool_id == 1 for x in plan.transfers):
                raise RuntimeError(f"tp_shared single-writer violated on non-output rank {rank}")

            if plan.kind in (ExecutionKind.CLEANUP, ExecutionKind.DUMMY):
                if plan.transfers and rank == output_rank:
                    done_xfers = [TransferResult(x.transfer_id, True) for x in plan.transfers]
                    sock.send_frame(encode_worker_output(WorkerOutput(plan.step_id, rank, [], done_xfers)))
                continue

            if mode == "hang_on_exec":
                while True:
                    time.sleep(0.1)

            if rank == output_rank:
                items: list[WorkerItemOutput] = []
                for req in list(plan.new_requests) + list(plan.cached_requests):
                    tokens: list[int] = []
                    if req.sample:
                        idx = sample_counts.get(req.request_id, 0)
                        sample_counts[req.request_id] = idx + 1
                        base = 100 * dp_rank if mode == "dp2_dram" else 0
                        tok = scripted_tokens[idx] if idx < len(scripted_tokens) else 99
                        tokens = [base + tok]
                    items.append(WorkerItemOutput(req.request_id, req.end, tokens, False))
                done_xfers = [TransferResult(x.transfer_id, True) for x in plan.transfers]
                sock.send_frame(encode_worker_output(WorkerOutput(plan.step_id, rank, items, done_xfers)))
    finally:
        if shm_mm is not None:
            shm_mm.close()
        if shm_fd >= 0:
            os.close(shm_fd)
        sock.close()


if __name__ == "__main__":
    sys.exit(main())
