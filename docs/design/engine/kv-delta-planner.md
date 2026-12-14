# KvDeltaPlanner 块表差量同步

> **这篇文档讲什么**：`KvDeltaPlanner` 如何维护每个 rank 的 KV 块表同步游标，把 `KVManager::RequestKV` 的全量权威块表提取为最小类型安全增量 `GroupSlotDelta`，供各 GPU 上的 Python Worker 原地更新块表。  
> **核心设计**：作为 `StepPlanPipeline` 的 `PlannerPhase::Resource` 规划器，只读写各 rank 实际参与计算的请求，仅处理 `DeviceHBM` 绑定并输出 Full / SWA / KDA 三类差量；流水线编排与搬运规划见 [StepPlanPipeline 与三阶段 Planner](step-plan-pipeline.md)。

## 为什么需要 KvDeltaPlanner

`PrefixManager` 与 `KVManager::RequestKV` 都位于 **C++ 主控进程内存**，而执行算子的 Python Worker 运行在 **独立 GPU 进程**，无法直接读取 C++ 块表，必须维护一份本卡 GPU 块表副本：

```mermaid
flowchart LR
    SP["StepPlan + KVManager<br/>全量权威块表 [P10, P20, P30]"] --> PIPE["StepPlanPipeline<br/>按 PlannerPhase 依次执行"]
    PIPE --> KVP["KvDeltaPlanner<br/>对比本 rank 游标（上次已发 2 页）→ 仅提取 +[P30]"]
    KVP -->|"冻结 ExecutionPlan"| W["Python Worker (Rank r)<br/>本卡 gpu_block_table 追加 P30 → 跑算子"]
```

- **省通信与显存写入**：32K 上下文对应数千页号；稳态 Decode 留在尾页内推进时，差量为空（0 页号传输）。
- **按卡隔离与纯 HBM 差量**：结合启动期 `KVPoolBuilder` 产出的 `PoolBindingTable`（每条绑定携带 `PoolTier`），`KvDeltaPlanner` 仅对 `DeviceHBM` 绑定提取本卡 GPU 块表增量（跳过 `HostDRAM` 绑定避免误报错；全局→本地池反查表 `find_local_pool` 另供 `KvTransferPlanner` 翻译搬运指令）；未按 `compute_domains` 分配给某 rank 的请求不会被追踪。
- **天然兼容 MTP 复用**：MTP 部分拒绝后，提前多领的尾页仍留在 `RequestKV` 与 Worker 块表里供下一步覆写，`KvDeltaPlanner` 无需回滚已发页号也不会重复发送。

## 接口与三类缓存组差量规则

- `plan_step(draft)` / `on_finish(ids)`：接入 `StepPlanPipeline`（`PlannerPhase::Resource`），对本步参与的 `(rank, req)` 设置 `is_new` 并填入 `slots`；退场时清除全部 rank 游标。
- `diff(rank, id, kv)` / `erase(ids)`：底层纯差量入口，首次返回全量初始槽位，后续仅返回发生变化的组，可脱离流水线独立单测；对已跟踪请求结合 `RequestKV::version` 与活跃 KDA 步级标记做 O(1) 快路径，稳态 Decode 块表未变更时零拷贝、零遍历直接返回空差量。

每个 rank 对每条请求的每个本地组记录 1 个游标 `{synced_base, synced_end, synced_working, synced_restore_from, synced_ckpt_pos}`，按组件类型分别产出类型安全的 `SlotDeltaPayload`：

| 缓存组 | 游标比对规则 | 产出增量类型 |
| --- | --- | --- |
| **Full** | 仅截取 `[max(base, synced_end), end)` 新领页；无新页则省略 | `FullSlotDelta{appended_pages}` |
| **SWA** | 截取新增页并检查 `base != synced_base`（滑窗是否裁剪）；有新页或窗口起点前移即输出 | `SwaSlotDelta{slot_base, appended_pages}` |
| **KDA** | 首次分配或非 MTP Decode COW 轮转（`working != synced_working`）发 `working_slot`；只读初态变更发 `restore_from`，确认释放后发 `clear_restore_from = true`；Prefill 顺路导出或 MTP Decode 持久边界快照首次挂钩（`target_pos != synced_ckpt_pos`）时附带绝对位置 `checkpoint_pos` 与 `checkpoint_slot`（复用原 `u64` wire 槽位，[LinearState 前缀快照](../kv_manager/linear-state-snapshot.md)） | `LinearStateDelta` |

[KvDeltaPlanner](../../../csrc/engine/planner/kv_delta_planner.h) · [缓存增量定义](../../../csrc/engine/types/kv_delta.h) · [StepPlanPipeline](step-plan-pipeline.md) · [执行计划协议](execution-plan.md)
