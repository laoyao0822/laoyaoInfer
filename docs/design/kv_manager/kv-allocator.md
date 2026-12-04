# KVAllocator 容量预留与物理页分配

每个推理实例的 `KVManager` 持有一个 C++ `KVAllocator`，通过它为各 rank 的物理池统一办理预留。`KVAllocator` 为每个物理池持有一个 `GPUAllocator`，负责该池的页号分配和物理引用计数。KV 页池按页计数，状态池按槽计数。

请求块表由 `KVManager` 按组件写入每条请求的 `RequestKV`。命中的页沿用已有页号并增加请求侧引用，新分配的页由 `KVManager` 内部经 `KVAllocator` 领取。[KV 总体设计](kv-cache.md) · [请求账本](request-kv.md)

## 组件与文件

| 组件 | `csrc/kv_manager/kv_allocator/` 下的文件 | 职责 |
| --- | --- | --- |
| `KVAllocator` | `kv_allocator.{h,cpp}` | 每个实例一份。管理各物理池，按编号保存每笔预留在各池的剩余额度，并维护每池已预留的总数。 |
| `GPUAllocator` | `gpu_allocator.{h,cpp}` | 每个物理池一份。维护空闲页号列表，按页号记录物理引用数。 |

## 物理池与 rank

当前实现按启动时传入的容量数组创建物理池，数组下标就是实例内唯一的 `PoolId`。接入 Worker 时，`KVManager` 将为每个池登记所属 rank、本地池编号和页规格。同一张卡上的 KV 页池和状态池各有自己的 `PoolId`。[分配器构造](../../../csrc/kv_manager/kv_allocator/kv_allocator.cpp)

`PageId` 是池内页号，实例内用 `(PoolId, PageId)` 定位物理页。同一段 KV 分片存放在多张卡上时，各分片可以有不同的本地页号，Engine 按 rank 下发对应的页号。`PoolCapacity` 表示一个物理池的容量，按卡上报时随容量标明所属 rank 和 `PoolId`。

## KVManager 如何调用 KVAllocator

`pool` 是实例内的物理池编号，`pages` 是该池的一批页号。池号和池内页号均从 0 起算。`counts` 按池号给出各池的新增需求。`reservation` 是一次成功预留的编号，可以跨 step 使用，直到额度领完或撤销。[C++ 接口](../../../csrc/kv_manager/kv_allocator/kv_allocator.h)

| 接口 | 返回值 | 调用约定 |
| --- | --- | --- |
| `capacity(pool)` | `PoolCapacity` | `total`、`free`、`reserved` 分别为该池的总容量、空闲数量和已承诺但尚未领取的数量。 |
| `capacities()` | `std::vector<PoolCapacity>` | 实例控制线程通过 `KVManager::capacities()` 一次读取各池的容量。数组下标为 `PoolId`，物理池列表为空时返回空数组。 |
| `try_reserve(counts)` | 预留编号或空 | 所需各池都有足够余量时，登记整笔预留。任一池不足则返回空，本次申请占用的额度为零。 |
| `cancel(reservation)` | `void` | 归还这笔预留中尚未领取的额度，并关闭预留。已经领到的页通过 `release` 归还。 |
| `acquire(pool, reservation, count)` | 新分配的页号列表 | 从这笔预留在指定池的余额中领取 `count` 页，可以分次领取。该池的空闲数和预留数各减去 `count`，每个新页建立一份物理引用。 |
| `acquire(pool, pages)` | `void` | 为列表中每个仍被持有的页增加一份物理引用，供另一个使用者独立持有和归还。共享已有页无需预留。 |
| `release(pool, pages)` | `void` | 为列表中的每个页号归还一份物理引用。引用数降到零的页回到该池的空闲列表。 |

## 容量查询与内部预留分配

`KVAllocator` 的按池预留（`ReservationId`）、分次领页和引用计数是 **`KVManager` 内部机制**，对外不暴露给 Scheduler。对外仅提供请求级 `KVManager::prepare()`；内部借 `try_reserve()` 保证跨多物理池“全成功或全失败”的原子性，以及未来供内部传输任务分批领页。

每个池可直接预留的数量为 `free - reserved`，可淘汰页在归还物理池后计入 `free`。[单步调度](../scheduler/scheduler-step.md#怎样组-batch)

1. **计算请求净缺口。** `KVManager::prepare()` 先同步该请求已就绪的 `PendingKV` 段，再按各组组件算出到目标位置的净缺槽数（自动跳过已命中页、已有尾页与 SWA 窗前旧页），按组-池映射汇总各池需求。净缺口为 0 时直接成功返回。
2. **跨池原子预留与自动淘汰。** 内部先尝试直接预留；若某池余量不足，先预检各缺口池的可达性，再按池淘汰关联缓存组并归还索引物理引用，补足空闲页后重试预留；仍不足则返回 `false`，请求块表不变。[前缀淘汰](prefix-manager.md#操作语义)
3. **领页写入块表。** 预留成功后，按组从对应物理池领取物理页并写入 `RequestKV` 块表。

## 物理页的归还

请求、前缀索引和在途任务各自独立持有物理页引用，归还路径互不干扰：

- **确认裁剪**：GPU 回报后，`KVManager::confirm()` 先将新写满整页发布共享，再裁剪释放 SWA 出窗老页与 KDA 已消费的只读初态快照。
- **请求退出**：请求结束或取消经 `exchange(..., released)` 时，一次性归还 `RequestKV` 持有的全部请求侧物理引用。
- **索引淘汰**：已发布槽位在最后一个 `PrefixPin` 解除且满足组件淘汰条件后进入淘汰候选；索引移除时归还索引引用，物理引用归零后回到空闲池复用。[前缀保护](prefix-pin.md)
