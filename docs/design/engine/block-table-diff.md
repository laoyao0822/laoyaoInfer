# BlockTableDiff 按 rank 块表增量翻译

> **这篇文档讲什么**：C++ 控制进程如何把 `KVManager` 的全量块表按 rank 提取成最小差量，供 `Engine` 同步给各张 GPU 上的 Python Worker。  
> **核心设计**：`BlockTableDiff` 只管纯块表游标与差量计算（不碰 `StepPlan`、`ExecutionPlan` 组装、`Cleanup` 或 `Dummy`）；全量权威块表留在 `KVManager::RequestKV`，每个 rank 仅跨进程下发新增页号、窗口起点或初态变化。

## 为什么需要 BlockTableDiff

`PrefixManager` 与 `KVManager::RequestKV` 都位于 **C++ 主控进程内存**，而真正执行 Attention 算子的 Python Worker 运行在 **各自独立的 GPU 进程**，无法直接读取 C++ 块表，必须维护一份本卡 GPU 块表副本：

```mermaid
flowchart LR
    KV["C++ KVManager::RequestKV<br/>全量权威块表 [P10, P20, P30]"] --> DIFF["BlockTableDiff<br/>对比本 rank 游标（上次已发 2 页）"]
    DIFF -->|"仅提取增量 +[P30]"| ENG["Engine 组装 ExecutionPlan"]
    ENG -->|"跨进程下发"| W["Python Worker (Rank r)<br/>本卡 gpu_block_table 追加 P30 → 跑算子"]
```

- **省通信与显存写入**：32K 上下文对应数千页号；稳态 Decode 留在尾页内推进时，差量为空（0 页号传输）。
- **按卡隔离**：结合启动期 `KVPoolBuilder` 产出的 `PoolBindingTable`，每个 rank 只提取属于自己显存池的本地 `PageId`（例如 PP Stage 1 不提取 Stage 0 的页号）。
- **天然兼容 MTP 复用**：MTP 部分拒绝后，提前多领的尾页仍留在 `RequestKV` 与 Worker 块表里供下一步直接覆写，`BlockTableDiff` 无需回滚已发页号也不会重复发送。

## 对外接口

[头文件](../../../csrc/engine/block_table/block_table_diff.h) · [实现](../../../csrc/engine/block_table/block_table_diff.cpp) · [缓存增量定义](../../../csrc/engine/types/kv_delta.h)

| 方法 | 用途 |
| --- | --- |
| `diff(rank, request_id, kv)` | 对指定 `rank` 和请求计算本次 KV 增量并推进游标：首次见到返回全量初始槽位，后续仅返回发生变化的组 |
| `erase(finished_ids)` | 清除已退场请求在全部 rank 上的同步游标（同名请求重入时重新走首次全量） |
| `is_tracked(rank, request_id)` | 查询该 rank 是否已同步过该请求（`Engine` 据此决定装入 `NewRequestExec` 还是 `CachedRequestExec`） |
| `tracked_request_count(rank)` | 只读返回指定 rank 当前游标追踪的活跃请求数 |

整份 `ExecutionPlan` 的拼装（按首/末 PP stage 裁剪 `prompt_token_ids` 与采样参数、排序 `finished_request_ids`，以及构造 `Cleanup` / `Dummy` 步）统一由上层 `Engine` 负责。[执行计划协议](execution-plan.md)

## 三类缓存组的差量规则

每个 rank 对每条请求的每个本地组记录 1 个游标 `{synced_base, synced_end, synced_restore_from}`，按组件类型分别产出类型安全的 `SlotDeltaPayload`：

| 缓存组 | 游标比对规则 | 产出增量类型 |
| --- | --- | --- |
| **Full** | 仅截取 `[max(base, synced_end), end)` 新领页；无新页则省略 | `FullSlotDelta{appended_pages}` |
| **SWA** | 截取新增页并检查 `base != synced_base`（滑窗是否裁剪）；有新页或窗口起点前移即输出 | `SwaSlotDelta{slot_base, appended_pages}` |
| **KDA** | 工作槽仅首次分配发一次 `working_slot`；只读初态新绑定发 `restore_from`，首步确认释放后发一次 `clear_restore_from = true` | `LinearStateDelta` |
