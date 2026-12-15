"""GPU Worker process entrypoint launched by C++ IpcWorkerChannel."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import traceback

from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    InitAck,
    IpcSocket,
    MsgType,
    WorkerTransferMeta,
    decode_execution_plan,
    decode_kv_init_plan,
    encode_init_ack,
    encode_worker_spec,
)
from laoyao_infer.kv_transfer import TransferWorkerLoop, WorkerTransferBackend, create_transfer_backend
from laoyao_infer.worker.async_output import AsyncOutputSender
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="laoyaoInfer Python GPU Worker")
    parser.add_argument("--model-path", required=True, help="Directory containing HF config.json and safetensors")
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-reqs", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-blocks", type=int, default=None)
    parser.add_argument("--linear-state-slots", type=int, default=0)
    parser.add_argument("--linear-state-memory-fraction", type=float, default=0.25)
    parser.add_argument("--no-kda-decode-checkpoints", action="store_true")
    parser.add_argument("--dram-kv-gb", type=float, default=0.0)
    parser.add_argument("--dram-kv-blocks", type=int, default=0)
    parser.add_argument("--enable-hisparse", action="store_true")
    parser.add_argument("--hisparse-host-pool-gb", type=float, default=0.0)
    parser.add_argument("--hisparse-hot-tokens-per-req", type=int, default=0)
    parser.add_argument("--profile-num-tokens", type=int, default=256)
    parser.add_argument("--enable-cuda-graph", action="store_true")
    parser.add_argument("--cuda-graph-capture-sizes", type=str, default=None)
    parser.add_argument("--dtype", type=str, default=None)
    parser.add_argument("--load-format", choices=("auto", "dummy"), default="auto")
    parser.add_argument("--zero-init-kv", action="store_true")
    parser.add_argument("--kv-cache-dtype", type=str, default="auto")
    parser.add_argument("--indexer-kv-dtype", type=str, default="auto")
    parser.add_argument("--linear-state-dtype", type=str, default="auto")
    parser.add_argument("--draft-kv-cache-dtype", type=str, default="auto")
    parser.add_argument("--proj-fp8", choices=("none", "mxfp8"), default="none")
    parser.add_argument("--role", choices=("hybrid", "prefill", "decode"), default="hybrid")
    parser.add_argument("--speculative-model-path", type=str, default="")
    parser.add_argument("--num-speculative-tokens", type=int, default=0)
    parser.add_argument("--speculative-rejection-method", choices=("strict", "block"), default="strict")
    parser.add_argument("--kv-transfer-backend", type=str, default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    rank = int(os.environ["LAOYAO_RANK"])
    world_size = int(os.environ["LAOYAO_WORLD_SIZE"])
    output_rank = int(os.environ["LAOYAO_OUTPUT_RANK"])
    dp_size = int(os.environ.get("LAOYAO_DP_SIZE", "1"))
    tp_size = int(os.environ.get("LAOYAO_TP_SIZE", str(world_size // dp_size)))
    pp_size = int(os.environ.get("LAOYAO_PP_SIZE", "1"))
    cp_size = int(os.environ.get("LAOYAO_CP_SIZE", "1"))
    ep_size = int(os.environ.get("LAOYAO_EP_SIZE", "1"))
    kda_tp_size = int(os.environ.get("LAOYAO_KDA_TP_SIZE", "0"))
    ipc_fd = int(os.environ["LAOYAO_IPC_FD"])

    sock = IpcSocket(ipc_fd)
    ps = None
    runner = None
    async_sender: AsyncOutputSender | None = None
    transfer_backend: WorkerTransferBackend | None = None
    transfer_loop: TransferWorkerLoop | None = None
    nixl_loaded = False
    exit_code = 0
    try:
        ps = init_parallel_state(
            rank=rank,
            world_size=world_size,
            dp_size=dp_size,
            tp_size=tp_size,
            pp_size=pp_size,
            cp_size=cp_size,
            ep_size=ep_size,
            kda_tp_size=kda_tp_size,
            master_addr=os.environ.get("MASTER_ADDR"),
            master_port=os.environ.get("MASTER_PORT"),
        )
        cg_sizes = (
            tuple(int(tok) for tok in args.cuda_graph_capture_sizes.split(",") if tok)
            if args.cuda_graph_capture_sizes
            else None
        )
        cfg = WorkerConfig(
            model_path=args.model_path,
            page_size=args.page_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_reqs=args.max_reqs,
            max_model_len=args.max_model_len,
            max_blocks=args.max_blocks,
            linear_state_slots=args.linear_state_slots,
            linear_state_memory_fraction=args.linear_state_memory_fraction,
            kda_decode_checkpoints=not args.no_kda_decode_checkpoints,
            dram_kv_gb=args.dram_kv_gb,
            dram_kv_blocks=args.dram_kv_blocks,
            enable_hisparse=args.enable_hisparse,
            hisparse_host_pool_gb=args.hisparse_host_pool_gb,
            hisparse_hot_tokens_per_req=args.hisparse_hot_tokens_per_req,
            profile_num_tokens=args.profile_num_tokens,
            enable_cuda_graph=args.enable_cuda_graph,
            cuda_graph_capture_sizes=cg_sizes,
            dtype=args.dtype,
            load_format=args.load_format,
            zero_init_kv=args.zero_init_kv,
            kv_cache_dtype=args.kv_cache_dtype,
            indexer_kv_dtype=args.indexer_kv_dtype,
            linear_state_dtype=args.linear_state_dtype,
            draft_kv_cache_dtype=args.draft_kv_cache_dtype,
            proj_fp8=args.proj_fp8,
            role=args.role,
            speculative_model_path=args.speculative_model_path,
            num_speculative_tokens=args.num_speculative_tokens,
            speculative_rejection_method=args.speculative_rejection_method,
        )
        runner = ModelRunner(cfg, output_rank=output_rank, kv_transfer_enabled=bool(args.kv_transfer_backend))

        # 阶段 1：上报本卡模型缓存组与可用块数。
        spec = runner.probe_worker_spec()
        sock.send_frame(encode_worker_spec(spec))

        # 阶段 2：接收全局对齐后的 KVInitPlan 与可选共享内存 memfd，分配物理池、注册传输内存并回传 InitAck。
        frame = sock.recv_frame_with_fds()
        if frame is None:
            exit_code = 2
            return exit_code
        msg_type, payload, shm_fds = frame
        if msg_type != MsgType.INIT_KV:
            for fd in shm_fds:
                os.close(fd)
            exit_code = 2
            return exit_code
        init_plan = decode_kv_init_plan(payload)
        transfer_meta: WorkerTransferMeta | None = None
        try:
            runner.init_kv(init_plan, shm_fds)
            if args.kv_transfer_backend:
                if "LAOYAO_TRANSFER_FD" not in os.environ:
                    raise RuntimeError("LAOYAO_TRANSFER_FD is required when --kv-transfer-backend is enabled")
                transfer_fd = int(os.environ["LAOYAO_TRANSFER_FD"])
                inst_id = os.environ.get("LAOYAO_KV_TRANSFER_INSTANCE_ID", f"worker-{os.getpid()}")
                transfer_backend = create_transfer_backend(args.kv_transfer_backend, f"{inst_id}-r{rank}")
                nixl_loaded = args.kv_transfer_backend == "nixl"
                assert runner.kv_pool_store is not None
                reg_pools = [transfer_backend.register_pool(pool) for pool in runner.kv_pool_store.all_pools()]
                transfer_meta = WorkerTransferMeta(
                    agent_name=transfer_backend.agent_name,
                    agent_metadata=transfer_backend.get_agent_metadata(),
                    pools=reg_pools,
                )
                transfer_loop = TransferWorkerLoop(
                    transfer_fd,
                    transfer_backend,
                    device_id=runner.device.index,
                    on_before_transfer=runner.wait_kv_ready,
                )
                transfer_loop.start()
        except Exception as exc:
            sock.send_frame(encode_init_ack(InitAck(False, str(exc))))
            exit_code = 3
            return exit_code
        sock.send_frame(encode_init_ack(InitAck(True, "", transfer_meta)))

        # 冻结初始化期常驻对象（模型权重/KV 池/CUDA Graph），避免稳态 Decode 触发数十 ms 的全量 GC 停顿。
        async_sender = AsyncOutputSender(sock, runner.device)
        gc.collect()
        gc.freeze()

        # 阶段 3：主线程专职解包与发射 GPU Kernel/Graph，D2H 拷贝与 IPC 回传交由 AsyncOutputSender 后台线程重叠执行。
        while True:
            frame = sock.recv_frame()
            if frame is None:
                return 0
            msg_type, payload = frame
            if msg_type == MsgType.SHUTDOWN:
                return 0
            if msg_type != MsgType.EXEC_PLAN:
                raise RuntimeError(f"unexpected IPC message type: {msg_type}")

            plan = decode_execution_plan(payload)
            runner.execute_plan(plan, async_sender=async_sender)
    except BaseException:
        exit_code = 1
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        return exit_code
    finally:
        if async_sender is not None:
            try:
                async_sender.close()
            except BaseException:
                if exit_code == 0:
                    raise
        if transfer_loop is not None:
            transfer_loop.close()
        if transfer_backend is not None:
            transfer_backend.close()
        if runner is not None:
            runner.close()
        sock.close()
        if ps is not None:
            ps.destroy()
        if nixl_loaded:
            # nixl-cu13 wheel 自带 libnl-route-3 与宿主机 libibverbs 依赖的 libnl-route-3 在 _dl_fini 阶段双析构，
            # 所有资源已显式释放完毕，此处刷盘后直接 _exit 规避进程收尾 SIGSEGV。
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(exit_code)


if __name__ == "__main__":
    sys.exit(main())
