"""GPU Worker process entrypoint launched by C++ IpcWorkerChannel."""

from __future__ import annotations

import argparse
import os
import sys

from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    InitAck,
    IpcSocket,
    MsgType,
    decode_execution_plan,
    decode_kv_init_plan,
    encode_init_ack,
    encode_worker_output,
    encode_worker_spec,
)
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="laoyaoInfer Python GPU Worker")
    parser.add_argument("--model-path", required=True, help="Directory containing HF config.json and safetensors")
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-reqs", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-blocks", type=int, default=None)
    parser.add_argument("--dram-kv-gb", type=float, default=0.0)
    parser.add_argument("--dram-kv-blocks", type=int, default=0)
    parser.add_argument("--profile-num-tokens", type=int, default=256)
    parser.add_argument("--dtype", type=str, default=None)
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
    ipc_fd = int(os.environ["LAOYAO_IPC_FD"])

    sock = IpcSocket(ipc_fd)
    ps = None
    runner = None
    try:
        ps = init_parallel_state(
            rank=rank,
            world_size=world_size,
            dp_size=dp_size,
            tp_size=tp_size,
            pp_size=pp_size,
            cp_size=cp_size,
            master_addr=os.environ.get("MASTER_ADDR"),
            master_port=os.environ.get("MASTER_PORT"),
        )
        cfg = WorkerConfig(
            model_path=args.model_path,
            page_size=args.page_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_reqs=args.max_reqs,
            max_model_len=args.max_model_len,
            max_blocks=args.max_blocks,
            dram_kv_gb=args.dram_kv_gb,
            dram_kv_blocks=args.dram_kv_blocks,
            profile_num_tokens=args.profile_num_tokens,
            dtype=args.dtype,
        )
        runner = ModelRunner(cfg, output_rank=output_rank)

        # 阶段 1：上报本卡模型缓存组与可用块数。
        spec = runner.probe_worker_spec()
        sock.send_frame(encode_worker_spec(spec))

        # 阶段 2：接收全局对齐后的 KVInitPlan 与可选共享内存 memfd，分配 GPU/DRAM 物理池并回传 InitAck。
        frame = sock.recv_frame_with_fds()
        if frame is None:
            return 2
        msg_type, payload, shm_fds = frame
        if msg_type != MsgType.INIT_KV:
            for fd in shm_fds:
                os.close(fd)
            return 2
        init_plan = decode_kv_init_plan(payload)
        try:
            runner.init_kv(init_plan, shm_fds)
        except Exception as exc:
            sock.send_frame(encode_init_ack(InitAck(False, str(exc))))
            return 3
        sock.send_frame(encode_init_ack(InitAck(True, "")))

        # 阶段 3：单线程阻塞读帧循环，逐条执行 C++ 下发的 ExecutionPlan。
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
            output = runner.execute_plan(plan)
            if output is not None:
                sock.send_frame(encode_worker_output(output))
    finally:
        if runner is not None:
            runner.close()
        sock.close()
        if ps is not None:
            ps.destroy()


if __name__ == "__main__":
    sys.exit(main())
