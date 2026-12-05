"""Minimal test-only Python worker exercising wire_codec over socketpair."""

from __future__ import annotations

import os
import sys
import time

from laoyao_infer.ipc.wire_codec import (
    CacheGroupKind,
    CacheGroupSpec,
    ExecutionKind,
    FullSlotDelta,
    InitAck,
    IpcSocket,
    LinearStateDelta,
    LocalPoolSpec,
    MsgType,
    SwaSlotDelta,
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
    ipc_fd = int(os.environ["LAOYAO_IPC_FD"])
    mode = os.environ.get("FAKE_WORKER_MODE", "normal")

    sock = IpcSocket(ipc_fd)
    try:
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
            for rid in plan.finished_request_ids:
                active_reqs.discard(rid)

            for req in plan.new_requests:
                if len(req.slots) != 3:
                    raise RuntimeError(f"expected 3 initial group deltas for {req.request_id}")
                assert isinstance(req.slots[0].payload, FullSlotDelta) and req.slots[0].payload.appended_pages
                assert isinstance(req.slots[1].payload, SwaSlotDelta) and req.slots[1].payload.appended_pages
                assert isinstance(req.slots[2].payload, LinearStateDelta) and req.slots[2].payload.working_slot is not None
                active_reqs.add(req.request_id)

            for req in plan.cached_requests:
                if req.request_id not in active_reqs:
                    raise RuntimeError(f"cached request not tracked: {req.request_id}")

            if plan.kind in (ExecutionKind.CLEANUP, ExecutionKind.DUMMY):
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
                        tokens = [scripted_tokens[idx] if idx < len(scripted_tokens) else 99]
                    items.append(WorkerItemOutput(req.request_id, req.end, tokens, False))
                sock.send_frame(encode_worker_output(WorkerOutput(plan.step_id, rank, items)))
    finally:
        sock.close()


if __name__ == "__main__":
    sys.exit(main())
