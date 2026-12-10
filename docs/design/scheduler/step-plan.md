# StepPlan 与在途步追踪

> **这篇文档讲什么**：Scheduler 与 Engine 之间的逻辑计划/回包协议，以及异步流水线下的在途状态追踪。  
> **核心设计**：`StepPlan` 与 `StepResult` 保持硬件无关（不含物理块表与 rank 映射）；`InFlightSteps` 按 FIFO 追踪在途步，提供续排起点、安全释放门禁与 Draining 自动过滤丢弃。

Scheduler 生成硬件无关的逻辑 `StepPlan` 交给 Engine 异步执行，Engine 汇总各 rank 结果后以 `StepResult` 交回 Scheduler。物理块表与 rank 映射由 Engine 通过 `KVManager::find_request()` 读取并按 rank 生成增量。[单步调度](scheduler-step.md) · [请求账本](../kv_manager/request-kv.md)

## 逻辑计划与执行回包

- **`StepPlan`**：描述单步逻辑批次，包含递增的 `step_id`、本步类型（Prefill / Decode）、每条入选请求的计算区间 `[begin, end)`、是否采样输出、本步的**计算落点（`ScheduledItem::compute_domains`，默认 `{0}`，按 Step 可变）**，以及可选的本步随路搬运租约句柄列表 `migrations: vector<shared_ptr<const MigrationLease>>`（`step_plan.h` 仅前向声明 `MigrationLease`，保持零 `PoolId`/`PageId`/rank 泄漏，由 `Engine` 侧 `KvTransferPlanner` 统一翻译为物理 `KVTransferOp`）。
- **`StepResult`**：按提交顺序返回对应 `step_id` 的执行结果，每条请求携带实际确认完成的 KV 终点 `confirmed_end`、采样出的新 token 列表和失败标记，并透传本步完成的本地搬运回执列表 `completed_transfers: vector<TransferResult>{transfer_id, success}`；`InFlightSteps::complete()` 弹出队首 `StepPlan` 时同步交回本步持有的 `migrations`，由 `Scheduler::apply_result()` 按 `transfer_id` 配对立即经 `KVManager::exchange()` 结算。[迁址租约](../kv_manager/migration-lease.md) · [KvTransferPlanner](../engine/kv-transfer-planner.md) · [StepPlanPipeline](../engine/step-plan-pipeline.md)

## 流水线与在途步追踪

在 `max_in_flight_steps` 上限内，GPU 执行第 `N` 步期间 Scheduler 可提前提交第 `N+1` 步；`InFlightSteps` 维护所有未回报的在途计划（含随路 `MigrationLease` 生命周期保活）与请求在途状态：[计划接口](../../../csrc/scheduler/plan/step_plan.h) · [在途追踪](../../../csrc/scheduler/in_flight_steps.h)

```mermaid
flowchart LR
    S["submit(StepPlan)<br/>校验递增与区间衔接 · 推进已提交终点"] --> Q["在途队列（FIFO）<br/>最多 max_in_flight_steps 步"]
    Q --> C["complete(StepResult)<br/>按序核对队首 · 归零后放行释放"]
```

- **续排起点**：存在在途步时，Prefill 从已提交最远终点 `submitted_end` 连续分块衔接；Decode 按有界上界 `confirmed_kv_tokens + in_flight_decode_count * (1 + K)` 推进（`K = num_speculative_tokens`，每步回包立刻收回未用余量，将超额预留恒定锁死在 `<= max_in_flight_steps * (1 + K)` 内且保证 `gpu_seq_len <= scheduled.end`）。[MTP 与投机解码通用设计](../worker/mtp.md)
- **安全释放门禁**：取消、结束或失败的请求须等全部在途步归零后，才能通知 `KVManager` 释放物理页并移出活跃表。
- **收尾丢弃（Draining）**：第 `N` 步命中 EOS / 长度上限、出现失败，或 **Prefill** 仅部分确认（`confirmed_end < end`）时，若仍有第 `N+1` 步在途，标记收尾态——暂停新排程，第 `N+1` 步回包自动过滤丢弃，归零后再释放资源或从实际已确认位置续算；**Decode 正常部分接受不触发排空**（由 GPU 侧自治续算，仅终态经 `mark_draining()` 排空）。[请求进度与 KV 范围](request/request.md#进度归属)
