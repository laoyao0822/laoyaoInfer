# KVAllocator 容量预留与物理页分配

> **这篇文档讲什么**：多物理池下的跨池原子预留、页号分配和物理引用计数归还机制。  
> **核心设计**：`KVAllocator` 是 `KVManager` 的内部组件，不暴露给 Scheduler；通过跨池原子预留保证“全成功或全失败”，请求、索引和在途任务各自独立持有物理页引用。

## 组件与物理池模型

每个实例的 `KVManager` 持有一个 `KVAllocator`，其下按物理池各持有一个 `GPUAllocator`（维护空闲页号与每页引用计数；KV 页池按页计数，状态池按槽计数）。[分配器接口](../../../csrc/kv_manager/kv_allocator/kv_allocator.h)

- 实例内用 `(PoolId, PageId)` 定位物理页（均从 0 起算），同一张卡上的 KV 页池和状态池各有独立 `PoolId`。
- 同一段 KV 分片存放在多张卡上时，各分片可有不同的本地页号，Engine 按 rank 下发对应页号；接入 Worker 后由 `KVLayout` 登记各池所属 rank 与容量。[KV 总体设计](kv-cache.md) · [请求账本](request-kv.md)

## 预留、分配与淘汰闭环

`KVAllocator` 内部提供 `capacities()`（只读容量快照）、`try_reserve()`（跨池原子预留）、`acquire()`（按预留领新页或为共享页加引用）、`cancel()`（退回未领余额）与 `release()`（归还引用，归零回空闲池）。每个池可直接预留的余量为 `free - reserved`。

`KVManager::prepare()` 按 3 步完成单条请求的显存补齐：[单步调度](../scheduler/scheduler-step.md#怎样组-batch)

1. **计算净缺口**：先同步该请求已就绪的 `PendingKV` 段，再按组件算出到目标位置的净缺槽数（自动沿用命中页、已有尾页并跳过 SWA 窗前旧页），按组-池映射汇总各池需求；缺口为 0 直接返回 `true`。
2. **原子预留与自动淘汰**：优先直接 `try_reserve()`；若余量不足，先预检各缺口池可达性，再按池调用 `PrefixManager::evict()` 归还索引引用补足空闲页并重试预留；仍不足则返回 `false` 且不改请求账本。[前缀淘汰](prefix-manager.md#操作语义与组件淘汰规则)
3. **领页入表**：预留成功后从对应池领页并写入 `RequestKV` 块表。

## 物理页的三条归还路径

请求、前缀索引和在途任务各自独立持有物理页引用，互不干扰：

- **确认裁剪**：`KVManager::confirm()` 先发布新写满整页，再裁剪释放 SWA 出窗老页与 KDA 已消费的只读初态快照。
- **请求退出**：请求结束或取消经 `exchange(..., released)` 时，一次性归还 `RequestKV` 持有的全部请求侧引用。
- **索引淘汰**：已发布槽位在最后一份 `PrefixPin` 解除且满足组件淘汰条件后可被淘汰，移除时归还索引引用；引用归零后物理页回到空闲池。[前缀保护](prefix-pin.md)
