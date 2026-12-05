# Engine 多卡执行协调

> **这篇文档讲什么**：单个推理实例的 C++ `Engine` 如何规划 `KVLayout`、按并行拓扑把 `StepPlan` 翻译成各 rank 任务、管理 Worker 并汇总执行与 MTP 回包。  
> **核心设计**：每 DP 推理实例（含跨机单实例的主节点）唯一持有 1 个 `Engine`，负责 1 对 N 全局协调但不碰 CUDA、权重与算子；与 `Scheduler` 保持解耦，由 `InstanceRuntime` 串联驱动。

## 模块与目录划分

遵循 `plan/` 仅放纯协议数据结构、其余按职责分模块的组织方式：

```text
csrc/engine/
├── engine.{h,cpp}               # 对外总控：启动握手、异步派发、回包/MTP 规整与停机
├── types/                       # 共享值类型 DTO（worker_handshake.h / kv_delta.h）
├── plan/                        # 单步执行计划、规划草稿与回包（execution_plan.h / step_plan_draft.h）
├── topology/                    # 并行拓扑（TP/PP/CP/EP 坐标与 output_rank）与启动期 KVPoolBuilder
├── planner/                     # 运行期 per-step 规划流水线（StepPlanPipeline / StepPlanner / KvDeltaPlanner）
└── worker_channel/              # Worker 进程管理、异步 IPC/TCP 传输与死亡监控
```

```mermaid
flowchart TD
    RT["InstanceRuntime<br/>控制循环 + WakeupSignal"] -->|"start() → KVLayout<br/>submit(StepPlan) / poll_result()"| ENG["Engine"]
    ENG --> TOPO["topology/<br/>并行坐标与 KVLayout 规划"]
    ENG --> PL["planner/<br/>StepPlanPipeline + KvDeltaPlanner 等按需挂载 Planner"]
    ENG --> CH["worker_channel/<br/>异步收发与死亡监控"]
    CH --> W["Python Worker (Rank 0..N-1)<br/>GPU Forward / NCCL / Verify+Draft / Sampler"]
    W -.异步回包 + wakeup.notify().-> CH
```

## 两阶段启动握手与 KVLayout 规划

实例启动时先由 `Engine` 探测真实 GPU 显存，再构造 `KVManager` 与 `Scheduler`，最后才启动 `RequestServer` 对外接流量：[实例运行时](../runtime/instance-runtime.md)

1. **探测上报**：`Engine` 拉起全部 rank 的 Python Worker，各 Worker 加载权重并探测本卡可用显存，上报 `WorkerSpec`（本 rank 持有的缓存组规格及各物理池可用容量）。
2. **跨卡规划**：`topology/` 按并行拓扑汇总全部 `WorkerSpec`：
   - **纯 TP**（同组各卡页号 1:1 对称）：共用 1 个逻辑 `PoolId`，容量取组内全卡 `min_num_blocks`；
   - **PP / 异构 CP**（不同 stage 持有不同层或缓存组）：按 `(stage/rank, local_pool_id)` 划分 `PoolId`，跨全实例对齐最大可承载块数。
3. **下发分配与反建**：将核定的 `KVInitPlan` 下发各 Worker 分配真实 GPU KV/State Tensor 并完成 warmup / CUDA Graph 捕获；同时返回实例级 `KVLayout` 给 `InstanceRuntime` 构造 `KVManager`。[容量预留与物理页分配](../kv_manager/kv-allocator.md)

## 并行拓扑分区

所有并行拓扑差异均收口在 `Engine` 与 Worker 内部，对 `Scheduler` 保持透明（`ParallelArgs` 由 [ServerArgs](../config/server-args.md) 提供）：

| 并行方式 | `Engine` 的处理 | Worker 的处理 |
| --- | --- | --- |
| **TP** | 同份增量广播给组内各 rank；热路径仅从 `output_rank`（末 PP stage 的 TP rank 0）收包 | 切分权重 + NCCL AllReduce，各卡用相同本地 `PageId` 读写分片 |
| **PP** | 首 stage 收输入，各 stage 仅收本 stage 层的池页号，末 stage 收采样/MTP 指令并回包 | 中间 hidden states 走 NCCL P2P 直传，末 stage 跑 LM Head + Sampler |
| **CP** | 按序列切分规则映射各 CP rank 负责的区间与本地池 | 执行 Ring/Ulysses Attention 或 DCP 读写本地分片 |
| **DP / MoE EP** | 每 DP 副本独立 1 套 `InstanceRuntime` + `Engine`；MoE DP 空闲时由 `Engine` 下发 `dummy_batch` 配合 EP 同步 | 加载本 rank 专家并执行 EP All-to-All；MoE DP 轻量同步 padding / Graph 模式 |

## 回包、MTP 规整与容错

- **异步回包**：Worker 后台线程完成 D2H 拷贝后经 `WorkerChannel` 回传 `WorkerOutput`，触发 `WakeupSignal::notify()` 唤醒 `InstanceRuntime`，由 `Engine::poll_result()` 按提交顺序交回 `StepResult`。
- **MTP 与 Grammar 落点**：MTP 的 `1 + K` Verify 与 Draft 留在末 PP stage GPU 端完成，`Engine` 负责将实际接受的 token 列表与 `confirmed_end` 规整进标准 `StepResult`；后续结构化输出（Grammar）状态推进、MTP rollback 与 `vocab_bitmask` 生成亦下放在 `Engine`/末 stage 侧与 GPU 前向重叠执行。
- **故障监控**：任一 Worker 进程异常退出或通道断开时，`Engine` 将在途步标记失败并通知 `InstanceRuntime` 停机，不静默卡死。[执行计划与通道协议](execution-plan.md) · [单步调度](../scheduler/scheduler-step.md)
