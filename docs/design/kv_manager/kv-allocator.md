# KVAllocator 容量预留与物理页分配

每个推理实例的 `KVManager` 持有一个 C++ `KVAllocator`，通过它为各 rank 的物理池统一办理预留。`KVAllocator` 为每个物理池持有一个 `GPUAllocator`，负责该池的页号分配和物理引用计数。KV 页池按页计数，状态池按槽计数。

请求块表由 `KVManager` 写入每条请求的 `RequestKV`，按缓存组记录逻辑页对应的物理页号。命中的页沿用已有页号，新分配的页使用 `KVAllocator` 返回的页号。[KV 总体设计](kv-cache.md)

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

## 容量查询与预留

每个池可直接预留的数量为 `free - reserved`。可淘汰的页在实际归还物理池后计入 `free`。Scheduler 对可回收空间的估算另取自 `PrefixManager` 的淘汰候选数。入批以实际预留结果为准。[单步调度](../scheduler/scheduler-step.md#怎样组-batch)

跨 rank 的请求将各参与池的新增需求放入同一次 `try_reserve(counts)`。若每段 KV 在每个参与池各需一页，可新增的段数取这些池可预留页数的最小值。若各池每页容纳的 token 数不同，则按本步的 token 范围和各池已有的页分别计算新增页数。

1. **计算需求。** `KVManager` 先匹配并 pin 本批命中的本地页，只为新增的计算页、传输接收页或可写状态槽申请空间。登记 `PendingKV` 时即可确定生产者和依赖。多个请求等待同一缓存组的同一目标页时，由生产任务统一预留和分配一次。[待发布租约](pending-kv.md)
2. **办理预留。** 控制线程调用 `KVManager::try_reserve(counts)`。快路径直接由 `KVAllocator::try_reserve(counts)` 办理；若某池余量不足，先预检各缺口池均未超出 `total - reserved` 且至少有一个关联缓存组存在可淘汰叶槽，再按池调用 `KVManager::evict(pool, shortfall)`（由其逐槽调用 `PrefixManager::evict(group_id, 1)` 并通过 `release(pool, pages)` 归还索引持有的物理引用），待各池实际回到空闲列表的页数满足需求后再重试预留。[前缀淘汰](prefix-manager.md#操作语义)
3. **领取页号。** 计算或传输准备提交时，`KVManager` 凭预留编号调用 `acquire(pool, reservation, count)`，将返回的页号记入请求块表或交给生产任务。放弃尚未领取的额度时调用 `cancel(reservation)`。

## 物理页的归还

请求、已发布的前缀索引和在途任务可以各自持有同一物理页的引用。异步任务要独立使用已有页时，`KVManager` 在提交任务前调用 `acquire(pool, pages)`。请求结束或取消时只归还请求持有的引用。任务的引用由 `KVManager` 在收到完成或确认停止的回报后通过 `release(pool, pages)` 归还。

已发布页上的最后一个 `PrefixPin` 解除后，该页进入淘汰候选。`PrefixManager` 移除该页的索引记录时，`KVManager` 通过 `KVAllocator` 归还索引持有的那份物理引用。物理引用数降到零，`GPUAllocator` 才将该页计为空闲，供下一次分配使用。[前缀保护](prefix-pin.md)
