# StepPlanPipeline 与三阶段 Planner 架构

> **这篇文档讲什么**：`Engine` 去程 `StepPlanPipeline` 如何按固定三阶段约束编排多个正交 `StepPlanner`，把逻辑 `StepPlan` 翻译为各 rank 物理 `ExecutionPlan`，确保未来持续扩展并行维度与执行优化时不引入顺序耦合。  
> **核心设计**：用 **`PlannerPhase`（`Topology → Resource → ExecutionMeta`）** 强制单向阶段序与字段写权限；所有 `Engine` 侧 Planner 只做翻译与执行形态决策，**严禁删减或退回 `StepPlan` 中的计算请求**；同阶段内 Planner 互相正交，未启用特性零分支开销。

## 固定三阶段流水线（`PlannerPhase`）

`StepPlanPipeline` 在构造期对已挂载的 `StepPlanner` 按 `phase()` 做稳定排序（同阶段保留注册序），杜绝挂载顺序写反导致游标或元信息错乱：

```mermaid
flowchart TD
    IN["StepPlan<br/>items (compute_domains) + migrations (MigrationLease)"] --> INIT["StepPlanPipeline 初始化草稿<br/>退场 on_finish() · 按 DP 域分发 · EP 空闲域转 Dummy"]
    INIT --> P1["Phase 1 · Topology（只写 requests 归属/区间、cp_meta 与 kind）<br/>CpPlanner（cp_size > 1）· 未来：PPPlanner"]
    P1 --> P2["Phase 2 · Resource（只写 slots 与 transfers，同级正交）<br/>KvDeltaPlanner · KvTransferPlanner"]
    P2 --> P3["Phase 3 · ExecutionMeta（只读前两阶段，只写执行控制元信息）<br/>CudaGraphPlanner · EpMetaPlanner"]
    P3 --> FREEZE["StepPlanPipeline::freeze()<br/>冻结为 per-rank ExecutionPlan[]"]
```

## 阶段职责与不可逾越的边界

| 阶段 | 允许修改的草稿字段 | 典型 Planner | 约束 |
| --- | --- | --- | --- |
| **`Topology`** | `requests` 归属/区间、`include_prompt`、`sample`、`kind`、`cp_meta` | `CpPlanner`（[PCP 设计](../worker/pcp.md)）、未来 `PPPlanner` | 结束后每个 rank 跑哪些请求与切分彻底定型 |
| **`Resource`** | `requests[].slots`、`transfers` | [KvDeltaPlanner](kv-delta-planner.md)、[KvTransferPlanner](kv-transfer-planner.md) | 仅做物理池/页号翻译，不增删请求 |
| **`ExecutionMeta`** | 集合通信对齐与执行形态元信息（`graph_meta`、`ep_meta`） | [CudaGraphPlanner](cuda-graph-planner.md)、[EpMetaPlanner](../../../csrc/engine/planner/ep_meta_planner.h) | 只能 padding 或回退 Eager，**绝不踢出请求** |

- **调度与执行分离**：决定“某条请求本步算不算、显存够不够”100% 在 `Scheduler` 敲定；`StepPlanPipeline` 只负责把确定好的 `StepPlan` 翻译成各 rank 可执行的物理计划。
- **GPU 前向动态值边界**：MoE 每层 Router 选专家、MTP 实际接受长度与 EOS 命中无法在控制面提前决定，留在 GPU Worker 内部执行并随 `WorkerOutput` 回报；MTP 正常部分接受由 GPU 自治续算不排空，仅终态（EOS / Length / Fail）经 `InFlightSteps::Draining` 收口（[MTP 通用设计](../worker/mtp.md)）。
- **空域处理**：`StepPlanPipeline` 初始化草稿后，当全实例存在计算任务且 `ep_size > 1` 时，本步无计算请求的空闲 DP 域自动切为 `Dummy` 配合 EP 锁步；非 EP 或全实例无计算的纯搬运步中，仅对携带退场清理或搬运指令的 rank 下发 `Cleanup`，其余全空 rank 跳过不下发。

[流水线实现](../../../csrc/engine/planner/step_plan_pipeline.h) · [规划器基类](../../../csrc/engine/planner/step_planner.h) · [草稿定义](../../../csrc/engine/plan/step_plan_draft.h) · [KvDeltaPlanner](kv-delta-planner.md) · [KvTransferPlanner](kv-transfer-planner.md) · [CudaGraphPlanner](cuda-graph-planner.md) · [执行计划协议](execution-plan.md)
