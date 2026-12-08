# KvTransferPlanner 本地池间搬运规划

> **这篇文档讲什么**：`KvTransferPlanner` 如何把控制面逻辑 `MigrationLease` 翻译为各 GPU rank 上的物理单页搬运指令 `KVTransferOp`，处理多 DP 过滤与 `tp_shared` 单写者去重，并与 `StepResultCollector` 协同收回搬运回执。  
> **核心设计**：作为 `StepPlanPipeline` 的 `PlannerPhase::Resource` 规划器，与 [KvDeltaPlanner](kv-delta-planner.md) 同级平行、读写字段互不重叠；仅写 `rank_draft.transfers`，全程基于 `PoolBindingTable` 与 `KVManager::pool_metas()` 纯映射翻译，零匹配直接 fail-fast。

## 输入输出与流水线定位

```mermaid
flowchart LR
    ML["StepPlan::migrations<br/>MigrationLease (src_pages / dst_pages)"] --> KVT["KvTransferPlanner<br/>(PlannerPhase::Resource)"]
    BIND["PoolBindingTable::find_local_pool()<br/>+ KVManager::pool_metas()"] --> KVT
    KVT -->|"按 DP 域过滤 + tp_shared 单写者"| EXEC["ExecutionPlan::transfers<br/>(KVTransferOp per rank)"]
    EXEC --> W["Worker 执行 D2H / H2D 拷贝"]
    W -->|"WorkerOutput::completed_transfers"| COL["StepResultCollector<br/>(StepResult::completed_transfers)"]
```

- **零物理页泄漏到上游**：`StepPlan` 仅携带不透明 `std::shared_ptr<const MigrationLease>`，`Scheduler` 不拆内部页号；所有全局→本地 `PoolId` 翻译与 rank 选择全部收口在 `KvTransferPlanner`。
- **与 `KvDeltaPlanner` 正交**：`KvDeltaPlanner` 只写 `rank_draft.requests[].slots`，`KvTransferPlanner` 只写 `rank_draft.transfers`；无搬运（`draft.migrations.empty()`）时首行 O(1) 返回零开销。

## 翻译与去重规则

对 `draft.migrations` 中每条 `MigrationLease`（校验非空且 `src_pages` / `dst_pages` 非空）：

1. **源→目标页配对**：
   - **`src_pages.size() == dst_pages.size()`**（单池 1→1 或 `tp_shared = false` 分片 N→N）：按位一一配对 `(src_pages[i], dst_pages[i])`；
   - **Demote 多源折叠至单共享 DRAM**（如多个 TP 副本 HBM 池指向同一个共享 DRAM 池）：按 `pool_metas[src.pool_id].demote_pool == dst.pool_id` 匹配，每个目标页仅取首条源页执行单次 D2H 写入，避免重复拷贝；
   - **Promote 单共享 DRAM 扇出至多目标 HBM**：按 `pool_metas[dst.pool_id].demote_pool == src.pool_id` 匹配，将单共享 DRAM 源页扇出配对给对应目标 HBM 池。
2. **按 rank 过滤与单写者 / 全员读约束**：
   - 遍历全部 rank，仅当该 rank 在 `PoolBindingTable` 中同时绑定了 `src.pool_id` 与 `dst.pool_id` 时才下发（自动跳过其他 DP 域及非对应 PP stage）；
   - **Demote（写入共享 DRAM）**：若目标池 `pool_metas[dst.pool_id].tp_shared == true`，仅派发给 `tp_rank == 0` 单写者；`tp_shared == false` 时由各 TP rank 各自写回本分片；
   - **Promote（从共享 DRAM 读向本地 HBM）**：目标池为 `DeviceHBM`（`tp_shared == false`），自动派发给目标 DP 域全部 TP rank 并发从共享 DRAM 读入各自本地 HBM；
   - 写入 `draft.ranks[rank].transfers`：`KVTransferOp{lease->migration_id(), *src_local, src.page_id, *dst_local, dst.page_id}`。
3. **零匹配 Fail-Fast**：若某对 `(src, dst)` 在全实例没有任何 rank 同时绑定了源池与目标池，立即抛 `std::logic_error`，绝不静默丢弃导致上层永等回执。

## 与 `StepResultCollector` 的回执协同

- `StepResultCollector::track_step()` 除 `Prefill` / `Decode` 外，也将携带 `!exec.transfers.empty()` 的 `output_rank` 纳入 `expected_output_ranks`。
- 即使某 DP 域本步处于 `Dummy`（无计算请求但捎带了冷页降级搬运），其 `output_rank` 回报的 `completed_transfers` 仍会按步收齐并透传至 `StepResult::completed_transfers`，在 `Scheduler::apply_result()` 中与 `InFlightSteps` 弹出的本步 `MigrationLease` 列表配对并立即经 `KVManager::exchange()` 结算。
- 同一步同时存在 Promote（H2D）与 Demote（D2H）时，Worker 严格按「H2D → Forward → D2H」顺序执行，确保本步前向立即可见已升迁的热页且不影响冷页降级回执。

[KvTransferPlanner](../../../csrc/engine/planner/kv_transfer_planner.h) · [StepPlanPipeline](step-plan-pipeline.md) · [KvDeltaPlanner](kv-delta-planner.md) · [执行计划协议](execution-plan.md) · [迁址租约](../kv_manager/migration-lease.md) · [StepPlan](../scheduler/step-plan.md)
