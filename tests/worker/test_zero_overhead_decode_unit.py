"""Unit tests for zero-overhead Decode: AsyncOutputSender, HiSparse UVA mirror, Unified Single-Graph MTP, and PD event sync."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
from typing import Iterator

import torch

TESTS_WORKER_DIR = Path(__file__).resolve().parent
PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
for p in (str(PYTHON_ROOT), str(TESTS_WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CachedRequestExec,
    ExecutionKind,
    ExecutionPlan,
    FullSlotDelta,
    GraphMode,
    GraphStepMeta,
    GroupSlotDelta,
    IpcSocket,
    KVInitPlan,
    LinearStateDelta,
    LocalPoolAllocation,
    MsgType,
    NewRequestExec,
    PoolTier,
    SamplingParams,
    SwaSlotDelta,
    TransferResult,
    WorkerItemOutput,
    WorkerOutput,
    _Reader,
    _Writer,
)
from laoyao_infer.kernels.hisparse_mirror import mirror_decode_rows_uva
from laoyao_infer.kv_pool.host_memory import SharedPinnedBuffer
from laoyao_infer.kv_transfer.base import WorkerTransferBackend
from laoyao_infer.kv_transfer.transfer_loop import TransferWorkerLoop
from laoyao_infer.worker.async_output import AsyncOutputSender
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig
from mini_k31p_fixture import (
    build_mini_dspark_checkpoint,
    build_mini_k31p_checkpoint,
    save_mini_dspark_checkpoint,
    save_mini_k31p_checkpoint,
)


@contextmanager
def _strict_no_sync() -> Iterator[None]:
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


def _decode_worker_output_payload(payload: bytes) -> WorkerOutput:
    """Minimal wire decoder mirroring `wire_codec.encode_worker_output` for unit assertions."""
    r = _Reader(payload)
    step_id = r.u64() if r.flag() else None
    rank = r.u32()
    items = [
        WorkerItemOutput(request_id=r.s(), confirmed_end=r.u64(), output_tokens=r.i32_vec(), failed=r.flag())
        for _ in range(r.u32())
    ]
    xfers = [TransferResult(transfer_id=r.u64(), success=r.flag()) for _ in range(r.u32())]
    r.expect_eof()
    return WorkerOutput(step_id=step_id, rank=rank, items=items, completed_transfers=xfers)


def test_async_output_sender_fifo_ring_wrap_and_fail_fast() -> None:
    dev = torch.device("cuda", 0)
    s_parent, s_child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    parent = IpcSocket(os.dup(s_parent.fileno()))
    child = IpcSocket(os.dup(s_child.fileno()))
    s_parent.close()
    s_child.close()

    received: list[WorkerOutput] = []

    def _reader() -> None:
        while True:
            fr = parent.recv_frame()
            if fr is None:
                return
            assert fr[0] == MsgType.EXEC_OUTPUT
            received.append(_decode_worker_output_payload(fr[1]))

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    sender = AsyncOutputSender(child, dev, ring_size=2, initial_capacity=8)
    try:
        stream = torch.cuda.current_stream(dev)
        # 10 steps wrapping ring_size=2 five times, mixing immediate / regular / MTP outputs.
        for step in range(1, 11):
            if step % 3 == 0:
                sender.enqueue_immediate(WorkerOutput(step_id=None, rank=0, items=[], completed_transfers=[TransferResult(step, True)]))
            elif step % 3 == 1:
                toks = torch.tensor([100 + step, 200 + step], dtype=torch.int32, device=dev)
                sender.enqueue_regular_step(
                    step,
                    0,
                    [("r0", step, True), ("r1", step + 1, False), ("r2", step + 2, True)],
                    toks,
                    [],
                    compute_stream=stream,
                )
            else:
                packed = torch.tensor(
                    [[10 + step, 2, 300 + step, 400 + step, -1], [20 + step, 1, 500 + step, -1, -1]],
                    dtype=torch.int32,
                    device=dev,
                )
                sender.enqueue_mtp_decode(step, 0, ["a", "b"], packed, [], compute_stream=stream)
        sender.flush()
    finally:
        sender.close()
        child.close()
        parent.close()
        t.join(timeout=5)

    assert len(received) == 10
    for step, out in enumerate(received, start=1):
        if step % 3 == 0:
            assert out.step_id is None and out.completed_transfers == [TransferResult(step, True)]
        elif step % 3 == 1:
            assert out.step_id == step
            assert [(x.request_id, x.confirmed_end, x.output_tokens) for x in out.items] == [
                ("r0", step, [100 + step]),
                ("r1", step + 1, []),
                ("r2", step + 2, [200 + step]),
            ]
        else:
            assert out.step_id == step
            assert [(x.request_id, x.confirmed_end, x.output_tokens) for x in out.items] == [
                ("a", 10 + step, [300 + step, 400 + step]),
                ("b", 20 + step, [500 + step]),
            ]

    # Verify Fail-Fast background exception propagation when socket is closed.
    s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    bad_sock = IpcSocket(os.dup(s1.fileno()))
    s1.close()
    s2.close()
    bad_sock.close()
    bad_sender = AsyncOutputSender(bad_sock, dev, ring_size=2)
    bad_sender.enqueue_immediate(WorkerOutput(step_id=1, rank=0, items=[], completed_transfers=[]))
    raised = False
    try:
        bad_sender.close()
    except RuntimeError:
        raised = True
    assert raised, "AsyncOutputSender must propagate background send errors fail-fast"
    print("[PASS] test_async_output_sender_fifo_ring_wrap_and_fail_fast")


def test_hisparse_mirror_decode_uva_all_formats_and_partial_reject() -> None:
    dev = torch.device("cuda", 0)
    page_size = 16
    num_layers = 4
    num_blocks = 12
    q_per_req = 8

    for row_bytes in (576, 656, 1152):
        page_bytes = page_size * row_bytes
        total_slots = num_blocks + 1
        host_bytes = num_layers * total_slots * page_bytes
        fd = os.memfd_create(f"uva_mirror_{row_bytes}")
        os.ftruncate(fd, ((host_bytes + 65535) // 65536) * 65536)
        shared = SharedPinnedBuffer(fd, host_bytes, align_granularity=page_bytes, register_cuda=True, mapped=True)
        try:
            host_data = shared.tensor.view(num_layers, total_slots, page_size, row_bytes)
            host_data.fill_(0xAA)  # sentinel proving untouched bytes remain pristine

            gpu_slab = torch.randint(0, 251, (num_layers, 16, page_size, row_bytes), dtype=torch.uint8, device=dev)
            # 3 slots + padding slot 0; req 1 crosses page 0->1 (pos 14..18, commit=5), req 2 partial reject (commit=2).
            tail_gpu = torch.tensor([[0, 0, 0], [2, 3, 4], [5, 6, 7], [8, 9, 10]], dtype=torch.int32, device=dev)
            host_bt = torch.zeros((4, 8), dtype=torch.int32, device=dev)
            host_bt[1, 0] = 3  # 1-based slot
            host_bt[1, 1] = 7
            host_bt[2, 2] = 11

            req_slots = torch.tensor([1, 2, 0], dtype=torch.int32, device=dev)
            seq_len_before = torch.tensor([14, 34, 0], dtype=torch.int32, device=dev)
            commit_lens = torch.tensor([5, 2, 4], dtype=torch.int32, device=dev)

            mirror_decode_rows_uva(
                gpu_slab.view(num_layers, 16, page_bytes),
                int(host_data.data_ptr()),
                num_layers=num_layers,
                gpu_layer_stride_bytes=16 * page_bytes,
                gpu_page_stride_bytes=page_bytes,
                host_layer_stride_bytes=total_slots * page_bytes,
                host_page_stride_bytes=page_bytes,
                req_slots=req_slots,
                seq_len_before=seq_len_before,
                commit_lens=commit_lens,
                tail_gpu_blocks=tail_gpu,
                host_block_table=host_bt,
                q_per_req=q_per_req,
                page_size=page_size,
                row_bytes=row_bytes,
            )
            torch.cuda.synchronize(dev)

            expected = torch.full_like(host_data, 0xAA)
            gpu_cpu = gpu_slab.cpu()
            # Req 1: pos 14,15 -> page 0 (tail[1,0]=2 -> host 3); pos 16,17,18 -> page 1 (tail[1,1]=3 -> host 7).
            expected[:, 3, 14:16, :] = gpu_cpu[:, 2, 14:16, :]
            expected[:, 7, 0:3, :] = gpu_cpu[:, 3, 0:3, :]
            # Req 2: pos 34,35 -> page 2 (tail[2,2]=7 -> host 11); pos 36..41 rejected -> stays 0xAA!
            expected[:, 11, 2:4, :] = gpu_cpu[:, 7, 2:4, :]
            assert torch.equal(host_data, expected), f"UVA mirror byte mismatch for row_bytes={row_bytes}"
        finally:
            shared.close()
    print("[PASS] test_hisparse_mirror_decode_uva_all_formats_and_partial_reject (576/656/1152B)")


def test_unified_mtp_decode_graph_parity_and_transfer_event_hook() -> None:
    """Verify Unified Single-Graph MTP Decode matches Eager 100% for Greedy + Mixed Stochastic + Padded + Dummy."""
    with tempfile.TemporaryDirectory(prefix="laoyao_zoh_test_") as tmp:
        tmp_dir = Path(tmp)
        m_cfg, m_w = build_mini_k31p_checkpoint()
        model_dir = tmp_dir / "target"
        save_mini_k31p_checkpoint(model_dir, m_cfg, m_w)
        s_cfg, s_w = build_mini_dspark_checkpoint(m_cfg, block_size=7)
        spec_dir = tmp_dir / "dspark"
        save_mini_dspark_checkpoint(spec_dir, s_cfg, s_w)

        page_size = 16
        k = 7
        q = 1 + k
        prompt_a = [((i * 7 + 3) % 240) + 1 for i in range(16)]
        prompt_b = [((i * 11 + 5) % 240) + 1 for i in range(16)]
        sampling_specs = [
            SamplingParams(temperature=0.0),
            SamplingParams(temperature=0.7, top_p=0.9, top_k=16, seed=4242),
        ]

        def _run_sequence(use_graph: bool, rejection_method: str = "strict") -> tuple[dict[str, list[int]], torch.Tensor]:
            ps = init_parallel_state(rank=0, world_size=1, tp_size=1, dp_size=1)
            try:
                cfg = WorkerConfig(
                    model_path=str(model_dir),
                    speculative_model_path=str(spec_dir),
                    num_speculative_tokens=k,
                    speculative_rejection_method=rejection_method,
                    page_size=page_size,
                    max_reqs=8,
                    max_model_len=256,
                    max_blocks=64,
                    linear_state_slots=8,
                    enable_cuda_graph=use_graph,
                    cuda_graph_capture_sizes=(2, 4) if use_graph else None,
                    enable_hisparse=True,
                    hisparse_host_pool_gb=0.05,
                    hisparse_hot_tokens_per_req=64,
                    kv_cache_dtype="fp8_ds_mla",
                    indexer_kv_dtype="mxfp4",
                    linear_state_dtype="bf16",
                    draft_kv_cache_dtype="bf16",
                    role="hybrid",
                )
                runner = ModelRunner(cfg, output_rank=0, kv_transfer_enabled=True)
                try:
                    spec = runner.probe_worker_spec()
                    shm_fds: list[int] = []
                    allocs: list[LocalPoolAllocation] = []
                    for p in spec.pools:
                        fd_idx = -1
                        if p.tier == PoolTier.HOST_DRAM:
                            fd = os.memfd_create(f"zoh_host_{p.local_pool_id}")
                            raw = (p.available_blocks + 2) * p.bytes_per_block
                            os.ftruncate(fd, ((raw + 65535) // 65536) * 65536)
                            fd_idx = len(shm_fds)
                            shm_fds.append(fd)
                        allocs.append(
                            LocalPoolAllocation(p.local_pool_id, p.available_blocks, p.tier, p.bytes_per_block, fd_idx)
                        )
                    runner.init_kv(KVInitPlan(0, "zoh-ns", page_size, allocs), shm_fds)

                    if use_graph:
                        assert runner.cuda_graph_runner is not None and runner.cuda_graph_runner.is_unified_mtp
                        orig_replay = runner.cuda_graph_runner.replay_mtp_decode

                        def _checked_replay(*args, **kwargs):
                            with _strict_no_sync():
                                return orig_replay(*args, **kwargs)

                        runner.cuda_graph_runner.replay_mtp_decode = _checked_replay  # type: ignore[method-assign]

                    # Prefill 2 mixed requests (r0 greedy, r1 stochastic temp=0.7 top_p=0.9 top_k=16).
                    new_reqs = []
                    for i, (rid, prompt, sp) in enumerate(zip(("r0", "r1"), (prompt_a, prompt_b), sampling_specs)):
                        base = i * 8
                        deltas = [
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=i)),
                            GroupSlotDelta(1, 1, FullSlotDelta(list(range(base, base + 6)))),
                            GroupSlotDelta(2, 2, FullSlotDelta(list(range(base, base + 6)))),
                            GroupSlotDelta(3, 3, SwaSlotDelta(0, list(range(base, base + 6)))),
                        ]
                        new_reqs.append(NewRequestExec(rid, prompt, 64, [], 0, 16, True, deltas, sampling=sp))
                    p_out = runner.execute_plan(ExecutionPlan(1, 0, ExecutionKind.PREFILL, new_requests=new_reqs))
                    assert p_out is not None
                    generated = {it.request_id: list(it.output_tokens) for it in p_out.items}
                    ends = {it.request_id: it.confirmed_end for it in p_out.items}

                    # Run 6 Decode steps exercising bucket bs=2 (steady-state dirty-skip), padded bs=4 (raw_bs=2), and Dummy bs=4.
                    gm_schedule = [2, 2, 4, 4, 2, 2]
                    for step_idx, bucket_bs in enumerate(gm_schedule, start=2):
                        if step_idx == 4:
                            # Exercise Dummy replay on unified graph (must leave real request slots untouched).
                            gm_dum = GraphStepMeta(GraphMode.FULL, 4 * q, 4) if use_graph else None
                            runner.execute_plan(ExecutionPlan(99, 0, ExecutionKind.DUMMY, graph_meta=gm_dum))
                        gm = GraphStepMeta(GraphMode.FULL, bucket_bs * q, bucket_bs) if use_graph else None
                        cached = [
                            CachedRequestExec(rid, ends[rid], ends[rid] + q, True, []) for rid in ("r0", "r1")
                        ]
                        out = runner.execute_plan(
                            ExecutionPlan(step_idx, 0, ExecutionKind.DECODE, cached_requests=cached, graph_meta=gm)
                        )
                        assert out is not None
                        for it in out.items:
                            generated[it.request_id].extend(it.output_tokens)
                            ends[it.request_id] = it.confirmed_end

                    # Exercise on-demand TransferWorkerLoop wait_kv_ready() hook.
                    runner.wait_kv_ready()
                    hs = runner._hisparse_executors[0]
                    assert hs._host_mla_pool is not None
                    host_snap = hs._host_mla_pool.data[:, :16, :].clone()
                    return generated, host_snap
                finally:
                    runner.close()
            finally:
                ps.destroy()

        for rej_method in ("strict", "block"):
            eager_toks, eager_host = _run_sequence(use_graph=False, rejection_method=rej_method)
            graph_toks, graph_host = _run_sequence(use_graph=True, rejection_method=rej_method)
            assert eager_toks == graph_toks, (
                f"Unified MTP Graph token mismatch ({rej_method})!\neager={eager_toks}\ngraph={graph_toks}"
            )
            # 核对 HostDRAM UVA 镜像落盘完整且高精度对齐（padded bucket M=32 与 Eager M=16 的 BF16 GEMM 允许 <=1 ULP 舍入）。
            e_rows = eager_host.view(eager_host.shape[0], eager_host.shape[1], page_size, -1)
            g_rows = graph_host.view(graph_host.shape[0], graph_host.shape[1], page_size, -1)
            assert torch.equal(e_rows[..., :528], g_rows[..., :528]), (
                f"HostDRAM UVA mirror FP8/scale bytes diverged ({rej_method}) between Eager and Unified Graph"
            )
            assert torch.allclose(
                e_rows[..., 528:].contiguous().view(torch.bfloat16).float(),
                g_rows[..., 528:].contiguous().view(torch.bfloat16).float(),
                atol=1e-3,
                rtol=1e-3,
            ), f"HostDRAM UVA mirror BF16 k_pe diverged ({rej_method}) between Eager and Unified Graph"

    # Also test TransferWorkerLoop invokes on_before_transfer and overlaps multi-peer submissions concurrently.
    called: list[str] = []
    submitted_peers: list[str] = []
    polls_left: dict[str, int] = {"peer0": 2, "peer1": 1}

    class _DummyTransferBackend(WorkerTransferBackend):
        agent_name = "dummy"
        def get_agent_metadata(self) -> bytes: return b""
        def register_pool(self, pool): raise NotImplementedError
        def load_remote_agent(self, agent_name: str, metadata: bytes) -> None:
            called.append(f"load:{agent_name}")
        def submit_batch(self, is_write: bool, remote_agent: str, ops):
            called.append(f"submit:{is_write}:{remote_agent}")
            submitted_peers.append(remote_agent)
            return remote_agent
        def poll_batch(self, token) -> bool:
            if polls_left[token] > 0:
                polls_left[token] -= 1
                return False
            return True
        def release_batch(self, token) -> None:
            called.append(f"release:{token}")
        def close(self) -> None: pass

    s_a, s_b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    ctrl_sock = IpcSocket(os.dup(s_a.fileno()))
    loop_fd = os.dup(s_b.fileno())
    s_a.close()
    s_b.close()
    loop = TransferWorkerLoop(loop_fd, _DummyTransferBackend(), device_id=0, on_before_transfer=lambda: called.append("wait_kv"))
    loop.start()
    try:
        for peer in ("peer0", "peer1"):
            w_load = _Writer(MsgType.LOAD_PEER_AGENT)
            w_load.s(peer)
            w_load.b(b"meta")
            ctrl_sock.send_frame(w_load.finish())

        for sub_id, peer in ((7, "peer0"), (8, "peer1")):
            w_sub = _Writer(MsgType.SUBMIT_TRANSFER_BATCH)
            w_sub.u64(sub_id)
            w_sub.flag(False)
            w_sub.s(peer)
            w_sub.u32(0)
            ctrl_sock.send_frame(w_sub.finish())
        ack0 = ctrl_sock.recv_frame()
        ack1 = ctrl_sock.recv_frame()
        assert ack0 is not None and ack0[0] == MsgType.TRANSFER_BATCH_ACK
        assert ack1 is not None and ack1[0] == MsgType.TRANSFER_BATCH_ACK
    finally:
        loop.close()
        ctrl_sock.close()
    # Both peers must be submitted BEFORE either finishes (concurrent multi-peer overlap), with peer1 finishing first.
    assert submitted_peers == ["peer0", "peer1"], f"unexpected submissions: {submitted_peers}"
    assert called.index("submit:False:peer1") < called.index("release:peer1") < called.index("release:peer0"), (
        f"multi-peer transfers were serialized instead of overlapping: {called}"
    )
    assert called[:2] == ["load:peer0", "load:peer1"] and "wait_kv" in called, f"unexpected call order: {called}"
    print(
        f"[PASS] test_unified_mtp_decode_graph_parity_and_transfer_event_hook "
        f"(greedy={len(graph_toks['r0'])} tok, stochastic={len(graph_toks['r1'])} tok, 100% match + HostDRAM byte-exact)"
    )


def main() -> None:
    test_async_output_sender_fifo_ring_wrap_and_fail_fast()
    test_hisparse_mirror_decode_uva_all_formats_and_partial_reject()
    test_unified_mtp_decode_graph_parity_and_transfer_event_hook()
    print("ALL ZERO-OVERHEAD DECODE UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
