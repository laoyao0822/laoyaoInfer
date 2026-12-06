# KVAllocator 容量预留与物理页分配

> **这篇文档讲什么**：多级（L1 HBM + L2 整机共享 DRAM）、多域（DP/CP）物理池下的跨池原子预留、页号分配与引用计数归还机制。  
> **核心设计**：`KVAllocator` 是全局 `KVManager` 的内部组件，不暴露给 Scheduler；底层复用同一套纯整型引用计数页分配器管理各域 HBM 池与整机共享 DRAM 池，HBM 与 DRAM 分存冷热页（有效容量严格 = `HBM + DRAM` 可叠加），通过跨池原子预留保证“全成功或全失败”。

## 组件与多级物理池模型

每个共享域实例的全局 `KVManager` 持有一个 `KVAllocator`，其下按 `PoolId` 维护多个物理池（底层均为纯整型空闲表与引用计数分配器；KV 页池按页计数，状态池按槽计数）。[分配器接口](../../../csrc/kv_manager/kv_allocator/kv_allocator.h)

- **池分级与归属（`PoolTier` + 域）**：每个 `PoolId` 标记 `PoolTier`（`DeviceHBM` 或 `HostDRAM`）及所属并行域（如各 DP/CP 域的 `HBM_0..K-1` 与整机唯一共享的 `HostDRAM` 池，并可登记 HBM→DRAM 的配对降级池）。
- **整机共享 DRAM（不按 GPU rank 划配额）**：同节点全部 DP / TP / PP / CP rank 共享整机 DRAM 池——容量按需动态分配、零跨 DP 碎片；对于 MLA/DSA 等 TP 复制型 KV，1 个 `L2 PageId` 跨 TP 仅存 1 份，省去 `TP×` 内存。
- **冷热分存与容量叠加**：默认同一逻辑页在 HBM（热）与 DRAM（冷）之间择一存放（Exclusive），不强制双份镜像，使有效容量达到 `Sum(HBM) + DRAM`（适配 HBM 与 DRAM 体量接近的大显存节点）。
- **计算与存储分离（纯存储视角 + 预留位）**：实例内统一用 `PhysicalPage{PoolId, PageId}` 按页记录实际存储归属（同一请求的页可分布在任意 HBM 池或共享 DRAM 池）；`KVManager` 不感知每步计算落点（`compute_domains` 归属 `StepPlan`），`prepare(..., target_pools)` 仅向显式指定的目标存储池领新计算页（避免误领他域 HBM 或重复领 DRAM）。由于每页原生携带 `PoolId/PoolTier`，已为未来 **Decode Sparse Offload**（同一活跃请求块表混合持有 HBM 热页与 DRAM 冷页，当前暂不实现）留好结构位置。[KV 总体设计](kv-cache.md) · [请求账本](request-kv.md)

## 预留、分配与淘汰闭环

`KVAllocator` 内部提供 `capacities()`（只读容量快照）、`try_reserve()`（跨池原子预留）、`acquire()`（按预留领新页或为共享页加引用）、`cancel()`（退回未领余额）与 `release()`（归还引用，归零回空闲池）。每个池可直接预留的余量为 `free - reserved`。

`KVManager::prepare()` 按 3 步完成单条请求的显存补齐：[单步调度](../scheduler/scheduler-step.md#怎样组-batch)

1. **计算净缺口**：先同步该请求已就绪的 `PendingKV` 段，再按组件算出到目标位置的净缺槽数（自动沿用命中页、已有尾页并跳过 SWA 窗前旧页），汇总到本次指定的目标存储池（`target_pools`，留空默认仅各组 `DeviceHBM` 池，不误领共享 DRAM）需求；缺口为 0 直接返回 `true`。
2. **原子预留与按池兜底淘汰**：`prepare()` 优先直接 `try_reserve()`；若某些目标池余量不足，先预检各缺口池的可淘汰可达性，再按目标 `PoolId` 调用 `PrefixManager::evict(..., pool)` 精准淘汰兜底并重试预留（仍不足则返回 `false` 且不改请求账本）。平时的平滑降级（HBM 高水位 → Demote 到共享 DRAM；DRAM 高水位 → Drop 最冷页）则在调度边界由 `EvictionPolicy::plan_watermark()` 产出计划，以 `MigrationLease` 显式 RAII 租约交由 Engine/Worker 异步执行并在 `exchange()` 结算，避免阻塞 `prepare()` 热路径。[前缀淘汰与水位策略](prefix-manager.md#操作语义与分级水位驱逐) · [迁址租约](migration-lease.md)
3. **领页入表**：预留成功后从对应池领页并写入 `RequestKV` 块表。

## 物理页的三条归还路径

请求、前缀索引和在途任务各自独立持有物理页引用，互不干扰：

- **确认裁剪**：`KVManager::confirm()` 先发布新写满整页，再裁剪释放 SWA 出窗老页与 KDA 已消费的只读初态快照。
- **请求退出**：请求结束或取消经 `exchange(..., released)` 时，一次性归还 `RequestKV` 持有的全部请求侧引用。
- **索引淘汰**：已发布槽位在最后一份 `PrefixPin` 解除且满足组件淘汰条件后可被淘汰，移除时归还索引引用；引用归零后物理页回到空闲池。[前缀保护](prefix-pin.md)
