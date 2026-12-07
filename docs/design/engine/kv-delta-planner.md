# KvDeltaPlanner 与 StepPlanner 流水线

> **这篇文档讲什么**：C++ 控制进程如何通过 `StepPlanPipeline` 与 `KvDeltaPlanner` 把 `StepPlan` 与 `KVManager` 全量块表按 rank 翻译成最小增量 `ExecutionPlan`，供各 GPU 上的 Python Worker 执行。  
> **核心设计**：运行期按功能拆分独立 `StepPlanner`（按需挂载进 `StepPlanPipeline`）；`KvDeltaPlanner` 是默认挂载的 KV 增量规划器，只维护 per-rank 块表游标并提取类型安全差量，全量权威块表仍留在 `KVManager::RequestKV`。

## 为什么需要 KvDeltaPlanner

`PrefixManager` 与 `KVManager::RequestKV` 都位于 **C++ 主控进程内存**，而执行算子的 Python Worker 运行在 **独立 GPU 进程**，无法直接读取 C++ 块表，必须维护一份本卡 GPU 块表副本：

```mermaid
flowchart LR
    SP["StepPlan + KVManager<br/>全量权威块表 [P10, P20, P30]"] --> PIPE["StepPlanPipeline<br/>按序执行已挂载 StepPlanner"]
    PIPE --> KVP["KvDeltaPlanner<br/>对比本 rank 游标（上次已发 2 页）→ 仅提取 +[P30]"]
    KVP -->|"冻结 ExecutionPlan"| W["Python Worker (Rank r)<br/>本卡 gpu_block_table 追加 P30 → 跑算子"]
```

- **省通信与显存写入**：32K 上下文对应数千页号；稳态 Decode 留在尾页内推进时，差量为空（0 页号传输）。
- **按卡隔离与纯 HBM 差量**：结合启动期 `KVPoolBuilder` 产出的 `PoolBindingTable`（每条绑定携带 `PoolTier`），`KvDeltaPlanner` 仅对 `DeviceHBM` 绑定提取本卡 GPU 块表增量（跳过 `HostDRAM` 绑定避免误报错；全局→本地池反查表 `find_local_pool` 另供搬运指令翻译使用）；未按 `compute_domains` 分配给某 rank 的请求不会被追踪。
- **天然兼容 MTP 复用**：MTP 部分拒绝后，提前多领的尾页仍留在 `RequestKV` 与 Worker 块表里供下一步覆写，`KvDeltaPlanner` 无需回滚已发页号也不会重复发送。

## StepPlanPipeline 与接口边界

[流水线](../../../csrc/engine/planner/step_plan_pipeline.h) · [规划器基类](../../../csrc/engine/planner/step_planner.h) · [KvDeltaPlanner](../../../csrc/engine/planner/kv_delta_planner.h) · [缓存增量定义](../../../csrc/engine/types/kv_delta.h)

| 组件 | 核心方法 | 职责 |
| --- | --- | --- |
| **`StepPlanPipeline`** | `plan_step` / `plan_cleanup` / `plan_dummy` | 排序退场列表、先触发全部 `on_finish()`，再按每条请求的 `compute_domains` 仅将请求派发到目标 DP 域 rank（多域 CP 仅首域采样）；本步无请求的空闲 DP 域在 `ep_size > 1` 时自动切为 `Dummy` 配合 EP 锁步，`ep_size == 1` 时有清理/搬运切为 `Cleanup`、全空则跳过不下发；按序执行已挂载的 `StepPlanner::plan_step()` 并冻结为目标 rank 的 `ExecutionPlan` |
| **`KvDeltaPlanner`** | `plan_step(draft)` / `on_finish(ids)` | 作为 `StepPlanner` 接入流水线：对本步实际参与的 `(rank, req)` 设置 `is_new` 并填入增量；退场时清除全部 rank 游标 |
| | `diff(rank, id, kv)` / `erase(ids)` | 底层纯差量入口：首次返回全量初始槽位，后续仅返回发生变化的组；可脱离流水线独立单测 |

后续新增并行或执行优化特性（如 `PPPlanner`、`CPPlanner`、`DPPlanner`、`EPPlanner`、`CudaGraphPlanner`）均实现 `StepPlanner` 并按配置按需挂入 `StepPlanPipeline`，未开启零分支开销。[执行计划协议](execution-plan.md)

## 三类缓存组的差量规则

每个 rank 对每条请求的每个本地组记录 1 个游标 `{synced_base, synced_end, synced_restore_from}`，按组件类型分别产出类型安全的 `SlotDeltaPayload`：

| 缓存组 | 游标比对规则 | 产出增量类型 |
| --- | --- | --- |
| **Full** | 仅截取 `[max(base, synced_end), end)` 新领页；无新页则省略 | `FullSlotDelta{appended_pages}` |
| **SWA** | 截取新增页并检查 `base != synced_base`（滑窗是否裁剪）；有新页或窗口起点前移即输出 | `SwaSlotDelta{slot_base, appended_pages}` |
| **KDA** | 工作槽仅首次分配发一次 `working_slot`；只读初态新绑定发 `restore_from`，首步确认释放后发一次 `clear_restore_from = true` | `LinearStateDelta` |
