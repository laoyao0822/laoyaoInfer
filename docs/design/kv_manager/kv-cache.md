# KV Cache 总体设计

> **这篇文档讲什么**：单个共享域推理实例内 `KVManager`（统一管辖各 GPU HBM 与整机共享 DRAM）的模块分层、对外接口与复用/释放主链路。  
> **核心设计**：每个共享域实例（P、D 严格分角色独立，不混部）全局仅持 1 份 `KVManager`；对外收敛为 6 个请求级与只读接口，内部以 `RequestKV` 托管 Full / SWA / KDA 块表，P/D 各自的 L1（HBM）与 L2（整机共享 DRAM）均接入同一 `PrefixManager`，由 `KVAllocator` 统一管多级多域物理池、`EvictionPolicy` 承接水位驱逐、`PendingKV` 原生支撑 per-layer 异步传输。

## 组件关系

每个共享域推理实例通过全局唯一的 `KVManager` 统一管理本域内所有 GPU 的 L1（HBM）池与整机共享的 L2（Pinned DRAM）池。完整页或状态快照就绪并发布后，即可被域内任意计算域的新请求命中。[KVManager 接口](../../../csrc/kv_manager/kv_manager.h)

```mermaid
flowchart TD
    S["Global Scheduler"] -->|exchange / prepare / confirm| K["KVManager"]
    S -.per-layer / 异步传输持有.-> W["PendingKV"]
    S -.L1↔L2 水位迁址持有.-> M["MigrationLease"]
    E_ENG["Global Engine / 路由"] -.capacities / search / find_request.-> K
    K -->|按请求托管块表与租约| R["RequestKV · GroupKV"]
    K -->|L1+L2 统一前缀匹配 / 发布 / 淘汰| P["PrefixManager"]
    K -->|托管保护| H["PrefixPin"]
    K -->|按段登记唯一生产权| W
    K -->|按水位颁发原地迁址租约| M
    K -->|跨级跨域原子预留与领页| A["KVAllocator (HBM_0..K-1 + Shared DRAM)"]
    P -->|满池淘汰与水位 Demote/Drop 决策| EV["EvictionPolicy"]
```

- **租约归属**：已就绪资源的 `PrefixPin` 由 `KVManager` 在 `RequestKV` 中托管，随裁剪或 `exchange(..., released)` 自动归还；登记异步或共享生产目标（`targets`）时外部持有 `PendingKV`；实例内部 L1↔L2 水位迁址时外部持有 `MigrationLease` 作为在途搬运与 RAII 回滚凭证。[请求账本](request-kv.md) · [前缀保护](prefix-pin.md) · [待发布租约](pending-kv.md) · [迁址租约](migration-lease.md)
- **内部协作者拆解（高内聚、按需装配）**：`KVManager` 门面仅管请求账本与 6 个对外入口编排，内部拆分为两块独立组件——[PoolReserver](../../../csrc/kv_manager/pool_reserver.h) 统一承接多池目标解析（含拓扑无关的 `KVLayout::group_striped` 条带轮询 `pools[idx % N]`，见 [PCP 设计](../worker/pcp.md)）、淘汰兜底原子预留与物理页批量增减引用；[TieredMigrator](../../../csrc/kv_manager/tiered_migrator.h) 专管 L1↔L2 双向迁址（Demote / Drop / Promote / 结算），仅在 `KVLayout` 含 `HostDRAM` 池时实例化，未开启 L2 时为 `nullopt` 零开销跳过。

## 对外 6 个接口

物理池编号、页号与预留机制全部封装在内部：

| 类别 | 接口 | 职责 |
| --- | --- | --- |
| **只读查询** | `capacities(include_reclaimable)` / `search()` / `prefix_hits_by_pools()` / `find_request()` | 读取各池物理容量（`include_reclaimable=true` 计入 `pins == 0` 可回收缓存供 `InstanceMonitor`）、近似前缀命中长度、按候选存储池集合（`PoolId` 视角，空集合匹配全池）统计的连续可恢复前缀命中（不加 pin、不污染 LRU）与单条请求真实块表 |
| **批量交接** | `exchange(requests, completions, released, migrations, plan_watermark)` | 调度边界依次结算 `PendingKV` 与 `MigrationLease` 回报、释放退出请求、为显式请求匹配前缀入表（支持可选 `allowed_pools` 仅复用全部物理页均落在指定池集合内的槽位，与 `prepare(..., target_pools)` 纯存储视角一致）与登记生产目标，并按需执行水位 Drop 与颁发新 `MigrationLease` |
| **备齐显存** | `prepare(items, target_pools, promotions)` | 调度主路径的统一准入与备槽入口：先按 FCFS 逐条完成必选准入——对未入表 `WAITING` 请求原子合并前缀匹配与必选槽预留（失败立即回滚释放 `PrefixPin` 与临时账本，零副作用留在 `WAITING`），对已入表请求合并 L2 `Promote` 与新增缺口一次原子 `try_reserve`（不足自动按目标 `PoolId` 淘汰 `pins == 0` 缓存），首条不足即截断返回 `admitted`；再仅对已放行的 `0..admitted-1` 用剩余池余量按组委派组件执行 best-effort 可选扩展（`Full`/`SWA` 空操作，`LinearState` 执行 Prefill 导出或 Decode COW 轮转，满池静默跳过） |
| **确认发布** | `confirm(request_id, confirmed_inputs, is_terminal)` | GPU 回报后将新写满整页（Full/SWA）及各组件已确认的只读快照（[LinearState 前缀快照](linear-state-snapshot.md)）自动发布进 `PrefixManager`，再裁剪 SWA 出窗老页与 KDA 只读初态快照 |

## 选批前近似查询（`search`）

`search(requests, include_potential = false)` 供调度器或外部路由做非阻塞近似查询（逐页短锁，遇到锁争用近似视作未命中）：

- `ready_tokens`：当前已发布且所有必需缓存组都能恢复的最长前缀长度。
- `potential_tokens`：默认 `-1`；开启预测后计入仍在生产中的槽位（失败段及其下游已摘除），返回总可恢复长度。

## 共享匹配与在途生产

成批处理新增前缀需求时，重叠的页和缓存组只登记唯一生产者，分叉后的段分别分配生产权：[前缀复用](prefix-manager.md) · [物理页分配](kv-allocator.md)

| 资源情况 | KVManager 的处理 |
| --- | --- |
| 前缀已就绪且可恢复 | 匹配并将命中页写入 `RequestKV`，以 `PrefixPin` 和请求侧物理引用持续保护；最后一份 pin 解除后页仍可命中直到淘汰 |
| 所需段已有生产者 | 在申请方的 `PendingKV` 中标明前置依赖，复用同一次计算或传输 |
| 所需段尚无人生产 | 为缺失的页和缓存组登记唯一生产者，把发布权交给该任务 |

- **本地 L1↔L2 双向迁址闭环（`MigrationLease`）**：实例内部 L1（HBM）与 L2（整机共享 DRAM）之间的水位降级（`Demote`）与命中升迁（`Promote`）不走跨实例的 `TransferManager`，也不暴露裸页回收或散装 commit 接口；统一通过显式 RAII 租约 **`MigrationLease`** 经 `Engine` 下发 `ExecutionPlan.transfers` 并在 `exchange()` 边界统一结算（未开启 L2 时零开销、零行为变化）。[迁址租约](migration-lease.md)
- **跨实例 / L3 边界**：仅 L3（SSD / 分布式集群存储）与跨实例（P→D）搬运由 `TransferManager` 独立接入，不侵入本地 L1/L2 核心账本；Decode Sparse Offload 当前暂不实现，仅在多级池与策略接口预留扩展位。[组件与多级物理池模型](kv-allocator.md#组件与多级物理池模型) · [待发布租约](pending-kv.md)
