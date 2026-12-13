# Engine 多卡执行协调

> **这篇文档讲什么**：单个共享域推理实例的全局唯一 C++ `Engine` 如何规划多级多域 `KVLayout`、按并行拓扑把 `StepPlan` 翻译成各 rank 任务、管理全部 Worker 并汇总各 DP 域回包。  
> **核心设计**：每个共享域（同机 / 同 EP-NVLink-DRAM 域，含跨机单实例主节点）全局仅持 1 个 `Engine`，统一协调全部 DP × PP × CP × TP 的 Worker，但不碰 CUDA、权重与算子；与全局 `Scheduler` 保持解耦，由 `InstanceRuntime` 串联驱动。

## 模块与目录划分

遵循 `plan/` 仅放纯协议数据结构、其余按职责分模块的组织方式：

```text
csrc/engine/
├── engine.{h,cpp}               # 对外总控：启动握手、串联去程规划、回程汇聚与优雅停机
├── types/                       # 共享值类型 DTO（worker_handshake.h / kv_delta.h）
├── plan/                        # 单步执行计划、规划草稿与回包纯数据结构（execution_plan.h / step_plan_draft.h）
├── topology/                    # 并行拓扑（DP/PP/CP/TP/EP 坐标与多 output_ranks）与启动期 KVPoolBuilder
├── planner/                     # 去程：StepPlan -> per-rank ExecutionPlan[]（StepPlanPipeline / KvDeltaPlanner）
├── result/                      # 回程：per-rank WorkerOutput[] -> StepResult（StepResultCollector，多域攒包/校验/未来 MTP 与 Grammar 规整）
└── worker_channel/              # Worker 进程管理、异步 IPC/TCP 传输、memfd 共享内存分发与死亡监控
```

```mermaid
flowchart TD
    RT["InstanceRuntime<br/>控制循环 + WakeupSignal"] -->|"start() → KVLayout<br/>submit(StepPlan) / poll_result()"| ENG["Engine"]
    ENG --> TOPO["topology/<br/>并行坐标与 KVLayout 规划"]
    ENG --> PL["planner/<br/>去程：StepPlanPipeline + KvDeltaPlanner"]
    ENG --> RES["result/<br/>回程：StepResultCollector（多 DP 攒包与规整）"]
    ENG --> CH["worker_channel/<br/>异步收发与死亡监控"]
    CH --> W["Python Worker (Rank 0..N-1)<br/>GPU Forward / NCCL / Verify+Draft / Sampler"]
    W -.异步回包 + wakeup.notify().-> CH
```

## 两阶段启动握手与 KVLayout 规划

实例启动时先由 `Engine` 探测真实 GPU 显存，再构造 `KVManager` 与 `Scheduler`，最后才启动 `RequestServer` 对外接流量：[实例运行时](../runtime/instance-runtime.md)

1. **探测上报**：`Engine` 拉起全部 rank 的 Python Worker，各 Worker 加载权重并探测本卡可用 HBM 显存与可选 L2 共享 DRAM 池容量，上报 `WorkerSpec`（本 rank 持有的缓存组规格及带 `PoolTier` / `tp_shared` / `bytes_per_block` 的各池可用容量）。
2. **跨卡规划（`KVPoolBuilder`）**：按 **`dp → pp → cp → tp`** 拓扑展开（`dp_size = 1` 时与单 DP 编号完全一致）汇总全部 `WorkerSpec`：
   - **L1 `DeviceHBM` 池**：按统一 `shard_size`（默认 `tp_size`）合并同 `(group_dp_base, pp, cp)` 组为 1 个逻辑 `PoolId`（容量取组内 `min`，`PoolMeta` 覆盖 `[domain_id, domain_id + domain_count)`）；跨 PP/CP 仅在覆盖同一 DP 域的 HBM 池间对齐最小块数，绝不误压缩 `HostDRAM` 容量；
   - **L2 整机共享 `HostDRAM` 池**：跨全部 `(dp, pp, cp, tp)` 按相同全局缓存组集合合并为**整机唯一共享 `PoolId`**（`domain_id = 0, domain_count = dp_size`），校验同组各 rank 的 `bytes_per_block` 与 `shard_size` 一致并规划共享内存段（`tp_shared = true` 全机 1 份，`tp_shared = false` 按 `stage_idx % shard_size` 建 `shard_size` 份跨组共享），同时自动把同组各 HBM 池的 `PoolMeta::demote_pool` 指向它。
3. **下发分配与反建**：`IpcWorkerChannel::init_kv()` 按规划创建匿名共享内存（`SharedMemoryRegion`，Linux `memfd_create`），将核定的 `KVInitPlan` 连同各 rank 对应的共享内存 `fd`（经 `SCM_RIGHTS`）下发给 Worker 完成统一 `Layer-First` GPU/DRAM 池初始化与 warmup / CUDA Graph 捕获；同时将带完整 `pool_metas` 的实例级 `KVLayout` 交给 `InstanceRuntime` 构造全局 `KVManager`。[GPU / 共享 DRAM 物理 KV 池](../worker/kv-pool.md) · [容量预留与物理页分配](../kv_manager/kv-allocator.md)

> **与 `KVManager` 的职责边界**：`Engine` **不感知也不管理** L2 DRAM 的容量分配、水位、冷热判断与淘汰（全部归 `KVManager`）；`Engine` 仅做两层纯协议透传——启动期帮 `KVManager` 探测建出多级 `KVLayout`，运行期将上层搬运指令翻译成 `ExecutionPlan.transfers` 发给 Worker，并按参与 rank 收齐各卡 `WorkerOutput` 中的搬运回执经 `StepResult::completed_transfers` 统一交回上层结算。

## 并行拓扑分区

所有并行拓扑差异均收口在 `Engine` 与 Worker 内部，对 `Scheduler` 保持硬件无关（`ParallelArgs` 由 [ServerArgs](../config/server-args.md) 提供）：

| 并行方式 | `Engine` 的处理 | Worker 的处理 |
| --- | --- | --- |
| **TP** | 同份增量广播给组内各 rank；热路径仅从该域的 `output_rank`（末 PP stage 的 TP rank 0）收包 | 切分权重 + NCCL AllReduce，各卡用相同本地 `PageId` 读写分片 |
| **PP** | 首 stage 收输入，各 stage 仅收本 stage 层的池页号，末 stage 收采样/MTP 指令并回包 | 中间 hidden states 走 NCCL P2P 直传，末 stage 跑 LM Head + Sampler |
| **CP / Dynamic CP** | 按 `StepPlan` 给定的本步计算落点（`compute_domains`）与切分规则，映射参与计算的 CP rank 区间并结合 `KVManager` 中各页实际存储池生成块表增量与必要的搬运指令 | 执行 Ring/Ulysses Attention 或 DCP 读写本地分片 |
| **DP / Dynamic DP / MoE EP** | **同一全局 `Engine` 统一管辖全部 DP 域**，`ParallelTopology` 纳入 `dp_rank` 并支持多 DP 域各自 `output_ranks()` 并行回包；非 EP 时各域独立派发，MoE EP 锁步时一步排齐全部 DP 域并自动为空闲域下发 `Dummy` 与预计算 `ep_meta` | 加载本 rank 专家并执行 EP All-to-All；全部 DP/TP Worker 共享整机 L2 DRAM 映射 |

## 回包、MTP 规整与容错

- **异步回包与多 DP 聚合（`result/StepResultCollector`）**：各 DP 域的 `output_rank(dp)`（末 PP stage、CP=0、TP=0）完成 D2H 拷贝后经 `WorkerChannel` 回传带 `step_id` 的 `WorkerOutput`（非 `output_rank` 及空闲收尾时异步发送 `step_id = nullopt` 的纯搬运 `WorkerOutput`），触发 `WakeupSignal::notify()` 唤醒 `InstanceRuntime`；`StepResultCollector` 为每个在途步记录本步实际参与计算的 `expected_output_ranks`，并独立维护跨步 `pending_transfers_`（按去程 `dispatched_plans` 登记每笔 `transfer_id` 的 `remaining_ranks` 归零收齐），在队首步的全部参与域回包齐备后合并所有 `items`（保持 `StepPlan::items` 顺序）并附带已收齐的 `completed_transfers` 交回 `StepResult`（无计算步就绪但已有搬运收齐时直接产出 `step_id = nullopt` 的纯搬运 `StepResult`）。
- **MTP 与 Grammar 落点**：MTP 的 `1 + K` Verify 与 Draft 留在末 PP stage GPU 端完成，`Engine` 负责将实际接受的 token 列表与 `confirmed_end` 规整进标准 `StepResult`；后续结构化输出（Grammar）状态推进、MTP rollback 与 `vocab_bitmask` 生成亦下放在 `Engine`/末 stage 侧与 GPU 前向重叠执行。
- **故障监控与执行事件上报**：任一 Worker 进程异常退出或通道断开时，`Engine` 将在途步标记失败并通知 `InstanceRuntime` 停机，不静默卡死；本身不保存任何累计计数器或步耗时 EMA，仅在步完成或下发 EP `Dummy` 时经可选纯接口 `EngineObserver`（默认 `nullptr`）将参与 DP 域、实测耗时与 MTP 接受数上报给 `InstanceMonitor` 统一记账，同时对外保留 `healthy()` / `in_flight_count()` 供步末热负载直读。[执行计划与通道协议](execution-plan.md) · [运行态观测](../monitor/instance-monitor.md) · [单步调度](../scheduler/scheduler-step.md)
