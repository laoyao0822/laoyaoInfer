# KvTransferPlanner 本地池间搬运规划

> **这篇文档讲什么**：`KvTransferPlanner` 如何把控制面逻辑 `MigrationLease` 翻译为各 GPU rank 上的物理单页搬运指令 `KVTransferOp`，处理多 DP 过滤与 `tp_shared` 单写者去重，并与 `StepResultCollector` 协同收回搬运回执。  
> **核心设计**：作为 `StepPlanPipeline` 的 `PlannerPhase::Resource` 规划器，与 [KvDeltaPlanner](kv-delta-planner.md) 同级平行、读写字段互不重叠；仅写 `rank_draft.transfers`，全程基于 `PoolBindingTable` 与 `KVManager::pool_metas()` 纯映射翻译，零匹配直接 fail-fast。

## 输入输出与流水线定位

```mermaid
flowchart LR
    ML["StepPlan::migrations<br/>MigrationLease (src_pages / dst_pages)"] --> KVT["KvTransferPlanner<br/>(PlannerPhase::Resource)"]
    BIND["PoolBindingTable::find_local_pool()<br/>+ KVManager::pool_metas()"] --> KVT
    KVT -->|"按 DP 域过滤 + tp_shared 单写者"| EXEC["ExecutionPlan::transfers<br/>(KVTransferOp per rank)"]
    EXEC --> W["Worker 双流异步 DMA<br/>(_h2d_stream 逐层 / _d2h_stream 跨步)"]
    W -->|"WorkerOutput<br/>(step_id 有值=步回包搭车 / nullopt=纯搬运回执)"| COL["StepResultCollector<br/>按 (transfer_id, remaining_ranks) 归零收齐"]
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

## 与 `StepResultCollector` 的跨步计数收齐

- **单一事实源登记参与 rank**：`StepResultCollector::track_step(plan, dispatched_plans)` 直接遍历 `dispatched_plans` 中每个 rank 的 `exec.transfers`，将 `transfer_id -> remaining_ranks` 登记入 `pending_transfers_`（`tp_shared = true` 自动仅含 `{tp_rank_0}`，`tp_shared = false` 自动包含全部参与分片的 TP rank），无需反查 `KVManager`；同时继续把携带 `!exec.transfers.empty()` 的 `output_rank` 纳入 `expected_output_ranks`（支持 `Dummy` / 纯迁址 `Cleanup` 步）。
- **跨步非阻塞收齐**：搬运完成回执不再与发射该搬运的 `step_id` 强绑定。Worker 在活跃计算步内零 `synchronize()`、零 `tp_group` barrier，步尾经非阻塞 `event.query()` 弹出已落盘批次：需要回传计算步的 `output_rank` 顺路搭车 `WorkerOutput(step_id=plan.step_id, ...)`，其余 rank（及空轮收尾）在有完成项时单向异步发送 `WorkerOutput(step_id=nullopt, items={}, completed_transfers=...)`。`StepResultCollector::push_output()` 统一扣减对应 `remaining_ranks` 并与已有 `success` 做逻辑与（未知/重复 `transfer_id` 或非法 rank 立即记协议错误 fail-fast），归零后移入 `ready_transfers_`：
  - 有计算步弹出时顺路附带于 `StepResult(step_id=id)`；
  - 无计算步就绪时直接由 `Engine::poll_result()` 弹出 `StepResult(step_id=nullopt, items={}, completed_transfers=...)`，全程统一走 `Scheduler::apply_result()` 结算。
- **空闲排空与故障回滚**：当全部计算步归零（`in_flight_step_count() == 0`）但仍有在途搬运（`in_flight_migration_count() > 0`）时，`InstanceRuntime` 触发一次 `Engine::submit_cleanup()`（允许 `finished_ids` 为空）通知各 rank 在 `Cleanup` 中同步刷空残留 DMA 并回传 `WorkerOutput(step_id=nullopt, ...)`，杜绝空闲悬挂；发生 Worker 崩溃或协议错误时，`StepResultCollector` 立刻将全部残余 `pending_transfers_` 排空为 `success = false`，驱动 `Scheduler` 经 RAII 自动回滚全部在途租约。
- **双流并发顺序**：同一步同时存在 Promote（H2D）与 Demote（D2H）时，Worker 通过独立 `_h2d_stream`（按模型层序逐层发射并由层内 `wait_event` 同步）与 `_d2h_stream`（全双工并行写回）执行，既保证本步前向逐层可见热页，又不阻塞当前步与后续步推进。

[KvTransferPlanner](../../../csrc/engine/planner/kv_transfer_planner.h) · [StepPlanPipeline](step-plan-pipeline.md) · [KvDeltaPlanner](kv-delta-planner.md) · [执行计划协议](execution-plan.md) · [迁址租约](../kv_manager/migration-lease.md) · [StepPlan](../scheduler/step-plan.md)
