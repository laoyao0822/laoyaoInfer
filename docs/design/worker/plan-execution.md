# Plan 翻译与同步执行

> **这篇文档讲什么**：Python Worker 如何接收 C++ `ExecutionPlan`，将其翻译为 5 个扁平变长张量与算子元数据，并按 Plan 显式指令完成多卡同步与采样回包。  
> **核心设计**：Worker 单线程阻塞读帧、完全听从 `ExecutionPlan` 指令，**不做隐性跨卡协商**；通过稳定 `req_slot`、`ForwardContext` 与 GPU 原地 `last_sampled_token` 写回，零气泡兼容双步重叠。

## 接收循环与 `plan.kind` 分流

`worker_main.py` 采用单线程阻塞读帧（CUDA kernel 与 NCCL 入流天然异步，发完一步立即读下一帧）：

- **`Cleanup`**：零计算、零通信，按 `finished_request_ids` 释放 `RequestSlots` 与 `attention/` 槽位，并通过 `LocalTransferExecutor.drain_all()` 同步刷空本步 `plan.transfers` 及残留跨步在途 DMA；
- **`Dummy`**：用保留槽 `0` 构造 dummy token 走完指定执行模式以配合 EP/NCCL 集合通信，不采样，步尾做非阻塞 `poll_completed()`；
- **`Prefill` / `Decode`**：走完整翻译、逐层 H2D/异步 D2H 双流搬运、前向、采样与步尾非阻塞 `poll_completed()`；
- **统一回包规则**：全类型与全 rank 共用同一判定 `expects_step = (rank == output_rank) and (kind in (Prefill, Decode) or bool(plan.transfers))`——为真时返回 `WorkerOutput(step_id=plan.step_id, ..., completed_transfers=done)`，否则仅当 `done` 非空时返回 `WorkerOutput(step_id=None, items=[], completed_transfers=done)`，空则返回 `None`。[执行计划协议](../engine/execution-plan.md) · [GPU / 共享 DRAM 物理 KV 池](kv-pool.md)

## `RequestSlots` 与 5 个通用扁平张量

`RequestSlots` 为每条入场请求从 free-list 分配稳定整数 `req_slot`（永不 compact 搬行），退场时先按排序的 `finished_request_ids` 回收（保证同名重入安全）。随后 `ModelRunner` 将本步不等长请求首尾拼成 1D 扁平变长流，生成 5 个通用张量：

| 张量 | 形状 | 含义与用途 |
| --- | --- | --- |
| **`input_ids`** | `[T]` | 本步全部新算 token ID：Prefill 切本卡缓存的 `prompt[begin:end]`；Decode **直接读 GPU 上的 `last_sampled_token[req_slot]`**（免 IPC 传 token） |
| **`positions`** | `[T]` | 各请求 `arange(begin, end)` 拼接：供 RoPE 算角度及 KV Cache 算物理写入槽 |
| **`cu_seqlens_q`** | `[B+1]` | 各请求本步 Query 长度的前缀和：供变长 Attention / KDA / conv1d 切分边界 |
| **`seq_lens`** | `[B]` | 各请求含历史 KV 在内的总有效长度 `end`：供 Paged Attention / MLA 读取全部历史页 |
| **`logits_indices`** | `[B_s]` | 仅收集 `sample = True` 请求的末 token 偏移，切片 `hidden[logits_indices]` 再过 `lm_head` |

## `ForwardContext` 与显式同步点

模型前向保持纯 PyTorch 签名 `model(input_ids, positions)`；`ModelRunner` 通过 `with ForwardContext(attn_backends, step_meta, ...)` 将本步各组元数据及 C++ `StepPlanner` 预计算的可选同步元信息透传给层内算子：

- **可选控制面元数据（未开启功能即为 `None`，对应同步路径不执行）**：
  - `layer_ready_events`：由 `LocalTransferExecutor` 为本步 Promote（H2D）按模型前向层序生成的逐层就绪 `cudaEvent` 映射；各 Attention 模块在 QKV 投影后、读 KV/State 前调用 1 行 `ctx.wait_layer_ready(self.local_group_id, self.local_layer_idx)` 完成 GPU 侧逐层等待（无 Promote 时为 `None`，零开销）；
  - `graph_meta`：指定 `Eager` 或 `FullGraph(padded_bs)`（命中 Full CUDA Graph 时于 `replay()` 前统一等待末层 H2D Event，不侵入捕获图）；
  - `ep_meta`：`EpStepMeta(padded_tokens, is_decode)`，直接消费 C++ `EpMetaPlanner` 预计算的组内对齐 token 数与步态标志（零运行期 GPU 同步，配合 `ForwardContext.is_dummy` 驱动 `mxfp4_mega_moe` 与跨 DP KDA 锁步对齐及 `Dummy` 行跳过）；
  - `cp_meta`：可选 `CpStepMeta(active_cp_size, padded_local_tokens)`，由 C++ Phase 1 `CpPlanner` 预计算下发（`cp_size == 1` 或非 Prefill 步为 `None` 零开销），驱动 `distributed/pcp_layout.py` 构造 CP 专属 Zigzag 布局计划（[PCP 设计](pcp.md)）；
  - `pp_meta`：跨 stage P2P 收发 rank 与精确 `transfer_num_tokens`（省掉控制头握手）。
- **单步内全部显式同步点**：
  1. **前向 GPU 异步入流**：按配置触发 TP `AllReduce`、CP 通信（仅 `active_cp_size > 1`）、MoE EP `All-to-All`（含 `Dummy` 卡）、PP P2P 收发；
  2. **采样后跨 TP 写回（仅末 PP stage）**：`Sampler` 仅在 `output_rank` 执行 `laoyaoOps` 四档采样（细节见 [采样参数与 GPU 采样执行](sampling.md)）→ `TP > 1` 时做 1 次微秒级 GPU NCCL `broadcast` → 全部 TP rank 原地写 `last_sampled_token[req_slot]`（天然支撑 `max_in_flight_steps = 2` 双步重叠）；
  3. **唯一一次计算回包（仅 `output_rank`）与零阻塞搬运回执**：`output_rank` 拷回几十字节新 token 并顺路附带非阻塞 `event.query()` 弹出的 `completed_transfers` 封装 `WorkerOutput(step_id=...)` 发回 C++ `Engine`；非 `output_rank` 仅在分片搬运经 `event.query()` 确认落盘时异步单向发送极小 `WorkerOutput(step_id=None, ...)` 帧，活跃计算步全程零 DMA `synchronize()`、零跨卡 `barrier`。[Python GPU Worker 总览](gpu-worker.md) · [CUDA Graph 设计](cuda-graph.md) · [GPU / 共享 DRAM 物理 KV 池](kv-pool.md)
