# RequestKV 请求账本

> **这篇文档讲什么**：每条活跃请求在本地实例上的 KV 块表结构，以及 Full / SWA / KDA 三类缓存组的运行态差异。  
> **核心设计**：所有组件差异全部收敛在 `components/` 下，`RequestKV` 与 `KVManager` 不做类型分支；请求侧独立持有物理页引用，对外只读暴露给 Engine 按 rank 生成块表增量。

每条活跃请求在本地实例对应一份 `RequestKV`，由 `KVManager` 按 `request_id` 持有和更新，对外仅通过 `find_request()` 只读可见。[RequestKV 接口](../../../csrc/kv_manager/request_kv.h) · [组件定义](../../../csrc/kv_manager/components/cache_group.h)

## 三类缓存组的运行态规则

| 缓存组 | 槽位推进方式 | 命中前缀复用 | 确认推进后的发布与回收 |
| --- | --- | --- | --- |
| **Full** | 按逻辑页持续向后扩展（含未满尾页） | 直接共享命中页（零拷贝） | 新写满整页自动发布进 `PrefixManager`；请求结束前不裁剪 |
| **SWA** | 按逻辑页向后扩展，只保留滑动窗口内存活页；可选 `extra_query_tokens`（如 MTP Draft）仅作用于备槽上界 `target_tokens + extra_query_tokens` 预留 scratch 槽 | 直接共享窗口内命中页；忽略已过窗的迟到页 | 仅按 `confirmed_tokens` 发布满页（绝不发布 scratch 页），再裁剪滑出窗口的老页并归还物理引用 |
| **KDA** | 持有 1 份运行期独占可写状态槽，不随长度增页 | 不占可写槽，只读快照作首步初态输入，kernel 直读写出（零额外拷贝）；忽略落后于已确认进度的旧快照 | Prefill 算子内顺路导出、非 MTP Decode 双槽 COW 轮转、MTP Decode 持久单挂钩顺路导出，均按满池 best-effort 跳过并在确认后发布；首步确认跨过快照位置后释放 `restore_from` 引用（[LinearState 前缀快照](linear-state-snapshot.md)） |

## 核心原则

- **请求侧独立引用**：进入 `RequestKV` 的每份物理页均独立持有 1 份物理引用，裁剪或请求退出时由 `KVManager` 统一归还，不依赖 `PrefixPin` 续命。
- **流水线安全**：GPU 执行第 `N` 步时，CPU 可为第 `N+1` 步调用 `prepare()` 扩展块表；未确认的窗口页和 KDA 初态快照保持存活，直到 GPU 回报 `confirm()` 推进已确认进度后才裁剪释放。
- **增量归属 Engine 与版本号快路径**：`RequestKV` 只维护当前真实块表及单调递增的变更版本号 `version`（仅在槽位/快照/裁剪实际变化时自增），同时经各组多态聚合出纯标量 Decode 水位 `decode_prepared_until()` / `decode_confirm_at()`，供 `Scheduler` 按页节流交互、`Engine` (`KvDeltaPlanner`) 按版本号 O(1) 跳过未变更请求，不把跨进程或步级同步状态耦合进 `KVManager`。[KV 总体设计](kv-cache.md)

## 单步闭环

```mermaid
flowchart LR
    C["1. confirm<br/>发布新写满整页与快照 · 推进进度并裁剪旧页"] --> E["2. exchange<br/>收异步回报 · 释放退出请求 · 水位驱动"]
    E --> P["3. prepare<br/>必选准入与跨池补槽 · 组件可选扩展"]
    P --> F["4. find_request<br/>Engine 读取真实块表，按 rank 算增量"]
```

Prefill、Decode 以及 Hybrid 走同一条路径：已有命中页或先前已分配的页自动沿用，`prepare()` 仅补齐缺口并原子完成 `WAITING` 准入；请求结束或取消经 `exchange(..., released)` 一次性归还全部物理引用。[容量预留与物理页分配](kv-allocator.md) · [单步调度](../scheduler/scheduler-step.md)
