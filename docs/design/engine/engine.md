# Engine 多卡执行协调

> **这篇文档讲什么**：单个共享域推理实例的全局唯一 C++ `Engine` 如何规划多级多域 `KVLayout`、按并行拓扑把 `StepPlan` 翻译成各 rank 任务、管理全部 Worker 并汇总各 DP 域回包。  
> **核心设计**：每个共享域（同机 / 同 EP-NVLink-DRAM 域，含跨机单实例主节点）全局仅持 1 个 `Engine`，统一协调全部 DP × PP × CP × TP 的 Worker，但不碰 CUDA、权重与算子；与全局 `Scheduler` 保持解耦，由 `InstanceRuntime` 串联驱动。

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

1. **探测上报**：`Engine` 拉起全部 rank 的 Python Worker，各 Worker 加载权重并探测本卡可用 HBM 显存与共享 DRAM 池容量，上报 `WorkerSpec`（本 rank 持有的缓存组规格及带 `PoolTier` 的各池可用容量）。
2. **跨卡规划**：`topology/` 按 `(dp, pp, cp, tp)` 拓扑汇总全部 `WorkerSpec`：
   - **L1 HBM 池**：同 `(dp, pp, cp)` 的 TP 组共用 1 个逻辑 `PoolId`（容量取组内 `min_num_blocks`）；不同 DP 域 / PP stage / CP 分片各自拥有独立 HBM `PoolId`；
   - **L2 整机共享 DRAM 池**：同节点全部 DP / TP / PP / CP 共享统一 `HostDRAM` `PoolId`（不按 GPU rank 静态切配额）；对 MLA/DSA 等 TP 复制型组标记 `tp_shared`，由单写者 rank 去重写回。
3. **下发分配与反建**：将核定的 `KVInitPlan` 下发各 Worker 分配真实 GPU KV/State Tensor、共同 `mmap` 共享 `/dev/shm` DRAM 池并完成 warmup / CUDA Graph 捕获；同时返回实例级 `KVLayout` 给 `InstanceRuntime` 构造全局 `KVManager`。[容量预留与物理页分配](../kv_manager/kv-allocator.md)

## 并行拓扑分区

所有并行拓扑差异均收口在 `Engine` 与 Worker 内部，对 `Scheduler` 保持硬件无关（`ParallelArgs` 由 [ServerArgs](../config/server-args.md) 提供）：

| 并行方式 | `Engine` 的处理 | Worker 的处理 |
| --- | --- | --- |
| **TP** | 同份增量广播给组内各 rank；热路径仅从该域的 `output_rank`（末 PP stage 的 TP rank 0）收包 | 切分权重 + NCCL AllReduce，各卡用相同本地 `PageId` 读写分片 |
| **PP** | 首 stage 收输入，各 stage 仅收本 stage 层的池页号，末 stage 收采样/MTP 指令并回包 | 中间 hidden states 走 NCCL P2P 直传，末 stage 跑 LM Head + Sampler |
| **CP / Dynamic CP** | 按 `StepPlan` 给定的本步计算落点（`compute_domains`）与切分规则，映射参与计算的 CP rank 区间并结合 `KVManager` 中各页实际存储池生成块表增量与必要的搬运指令 | 执行 Ring/Ulysses Attention 或 DCP 读写本地分片 |
| **DP / Dynamic DP / MoE EP** | **同一全局 `Engine` 统一管辖全部 DP 域**，`ParallelTopology` 纳入 `dp_rank` 并支持多 DP 域各自 `output_ranks()` 并行回包；非 EP 时各域独立派发，MoE EP 锁步时一步排齐全部 DP 域并自动为空闲域下发 `Dummy` 与预计算 `ep_meta` | 加载本 rank 专家并执行 EP All-to-All；全部 DP/TP Worker 共享整机 L2 DRAM 映射 |

## 回包、MTP 规整与容错

- **异步回包**：Worker 后台线程完成 D2H 拷贝后经 `WorkerChannel` 回传 `WorkerOutput`，触发 `WakeupSignal::notify()` 唤醒 `InstanceRuntime`，由 `Engine::poll_result()` 按提交顺序交回 `StepResult`。
- **MTP 与 Grammar 落点**：MTP 的 `1 + K` Verify 与 Draft 留在末 PP stage GPU 端完成，`Engine` 负责将实际接受的 token 列表与 `confirmed_end` 规整进标准 `StepResult`；后续结构化输出（Grammar）状态推进、MTP rollback 与 `vocab_bitmask` 生成亦下放在 `Engine`/末 stage 侧与 GPU 前向重叠执行。
- **故障监控**：任一 Worker 进程异常退出或通道断开时，`Engine` 将在途步标记失败并通知 `InstanceRuntime` 停机，不静默卡死。[执行计划与通道协议](execution-plan.md) · [单步调度](../scheduler/scheduler-step.md)
