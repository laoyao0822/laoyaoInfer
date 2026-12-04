# KV Cache 总体设计

每个推理实例通过一个 `KVManager` 管理本地设备 KV。无论来自计算还是传输，完整页或状态快照在本地就绪并发布后，才能被其他请求命中。

## 组件关系

```mermaid
flowchart TD
    S["Scheduler"] -->|按 step 批量交接| K["KVManager"]
    S -->|异步生产任务持有| W["PendingKV"]
    K -->|匹配与发布| P["PrefixManager"]
    K -->|持有租约并保护资源| H["PrefixPin"]
    K -->|持有租约并按段分配生产权| W
    K -->|预留与分配| A["KVAllocator（每实例一个）"]
    A -->|按物理池持有| D["GPUAllocator（每池一个）"]
    P -->|匹配时创建| H
    P -->|选择淘汰目标| E["EvictionPolicy"]
```

已就绪资源的 `PrefixPin` 由 `KVManager` 在 `RequestKV` 中托管，随请求裁剪或退出自动归还；仅在登记异步或共享生产目标（`targets`）时，外部在途任务另持一份 `PendingKV` 租约作为完成回报凭证。

`PrefixManager` 维护 `BlockHash → PrefixEntry` 索引。同一个页前缀下，Full Attention、SWA 的页和 KDA 快照分别登记在各自的缓存组。`PrefixManager` 计算所有必需组都能恢复的最长前缀，由 `KVManager` 将命中页写入 `RequestKV` 并以 `PrefixPin` 和请求侧物理引用持续保护，直到裁剪或请求经 `exchange(..., released)` 退出。[前缀条目与匹配规则](prefix-manager.md)

`KVManager` 在每条请求的 `RequestKV` 中按组件维护块表与状态槽，统一登记命中页、就绪异步段和新分配页，并对外提供请求级入口。内部通过 `KVAllocator` 跨池原子预留与领页、通过 `PrefixManager` 按组件规则发布与淘汰。[请求账本与组件状态](request-kv.md) · [容量预留与物理页分配](kv-allocator.md)

## 结构和调用关系总图

下图对应当前 C++ 实现。实线从持有者指向成员或引用的对象，虚线表示函数调用或返回。`KVManager` 对外仅暴露请求级与查询接口（`capacities`、`search`、`exchange`、`prepare`、`confirm`、`find_request`），物理池编号与预留细节全部封装在内部。[KVManager 接口](../../../csrc/kv_manager/kv_manager.h) · [租约与页记录](../../../csrc/kv_manager/kv_lease/pending_kv.h) · [请求账本](../../../csrc/kv_manager/request_kv.h)

```mermaid
flowchart TB
    C["调用方（Scheduler / Engine）"]
    K["实例的 KV 管理入口<br/>KVManager"]
    C -.->|"批量交接 exchange / 备齐槽位 prepare / 确认 confirm"| K
    C -.->|"选批前查询 search / capacities / 只读查表 find_request"| K
    K -.->|"按请求顺序返回前缀长度"| Q["SearchResult · ready_tokens / potential_tokens"]
    K -.->|"exchange 返回"| O["整批调用的返回值 · BatchResult<br/>grants 是申请结果列表<br/>accepted 是完成回报的接收结果"]

    K -->|"requests_ 表，按请求 ID 保存"| R["一条请求的 KV 账本 · RequestKV<br/>哈希链 / 租约 / 已确认进度 / 各组块表"]
    R -->|"按缓存组编号"| GKV["组件请求态 · GroupKV<br/>Full / SWA / KDA 各自管理槽位"]
    R -->|"grant 字段按值保存"| G["一条申请的结果 · Grant<br/>matched_tokens / pin / pending"]
    O -->|"grants 数组保存 Grant 的值拷贝"| G

    K -->|"producers_ 表，按页哈希和缓存组查找"| W["正在生产的页表<br/>每个键保存一个共享页记录"]
    K -->|"prefixes_ 成员"| P["管理已就绪页 · PrefixManager<br/>匹配 / 查询 / 发布 / 淘汰"]
    K -->|"allocator_ 成员"| A["物理池与引用计数 · KVAllocator"]

    G -->|"pending 共享引用"| L["一次申请的目标列表 · PendingKV<br/>parts_ 按申请顺序保存各项"]
    L -->|"parts_ 数组中的一个元素"| T["本次申请中的一项 · Part<br/>segment 指向页记录<br/>produces 表示本项有权交回结果"]
    T -->|"segment 共享引用"| S["一张目标页的记录 · Segment<br/>状态、前置页，以及就绪后的资源"]
    W -->|"表里的值也指向这份记录"| S

    G -->|"pin 共享引用"| H["保护已就绪资源 · PrefixPin"]
    L -->|"prefix_ 保留输入前缀的保护"| H
    S -->|"pin 成员保护本项就绪的那一页"| H

    P -->|"index_ 持有"| I["已发布页的底层索引 · PrefixIndex<br/>按页哈希找到条目，再按缓存组找到资源"]
    H -.->|"取得或归还时更新页的引用计数"| I
```

## 选批前查询

`KVManager::search(requests, include_potential = false)` 只读取每条请求的 `token_ids`，按输入顺序返回 `kv::SearchResult`。Scheduler 可以查询尚未登记的请求，用结果比较候选。实际使用资源时通过 `exchange()` 取得租约。

| 字段 | 含义 |
| --- | --- |
| `ready_tokens` | 当前已发布且所有必需缓存组都能恢复的最长前缀，单位为 token。 |
| `potential_tokens` | 默认返回 `-1`，跳过在途生产查询。开启后返回仍可完成的生产全部发布时能恢复的**总前缀长度**，其中包含 `ready_tokens`。 |

两项长度沿同一条完整页哈希链计算。开启预测时，只在缺页处查询仍在生产中的槽位（失败段及其下游已级联摘除）。读取采用逐页非阻塞短锁，不阻塞主控制线程，适合 Scheduler 选批或外部路由线程做近似前缀查询；遇到锁争用时将该页近似视为未命中，始终直接返回结果数组。[查询接口](../../../csrc/kv_manager/kv_manager.h)

## 匹配与发布

`KVManager` 成批处理新增的前缀需求。A、B 各自取得租约，重叠的页和缓存组只登记一个生产者，分叉后的段分别分配生产权。Scheduler 每个 step 选批一次，依据手中租约的前置关系和已确认的完成结果安排可执行的段。[PrefixPin 接口](prefix-pin.md)

| 资源情况 | KVManager 的处理 |
| --- | --- |
| 前缀已就绪且可恢复 | 匹配并取得 `PrefixPin`。多个使用者可以各自 pin 同一页，共享一份物理 KV。最后一份 pin 归还后，页仍可命中，直到被淘汰。 |
| 所需段已有生产者 | 在申请方的 `PendingKV` 中标明该前置依赖，复用同一次计算或传输。 |
| 所需段尚无人生产 | 为缺失的页和缓存组登记唯一生产者，把这一段的发布权交给它。例如某个边界只缺 KDA 快照，就只登记该快照。 |

租约可以跨 step 持有。GPU 计算由相应的执行结果确认，KV 传输由搬运任务单独报告完成或失败。传输耗时不定，期间 Scheduler 可以继续调度其他就绪段。Scheduler 在调度边界成批交回已确认的结果，由 `KVManager` 发布成功的范围并处理失败的生产记录。供新请求匹配的长度只计入已发布且可恢复的前缀。

## 实现范围

`KVManager` 对外收敛为 6 个请求级与查询接口（物理池、页号与预留机制全部封装在内部）：

- `capacities()` / `search()` / `find_request()`：只读查询各池容量、近似前缀命中长度与单条请求的真实块表（Engine 据此按 rank 生成块表增量）。
- `exchange()`：每轮调度边界批量结算异步/共享 `PendingKV` 回报、释放退出请求的全部物理页引用，并为新请求匹配前缀自动入表及登记生产目标。[批量交接与租约](pending-kv.md)
- `prepare()`：同步该请求已就绪的 `PendingKV` 段，按组件计算到目标位置的净缺口（含尾页），内部通过 `KVAllocator` 跨池原子预留（不足自动淘汰可淘汰前缀缓存）并领页写入 `RequestKV`；显存不足时返回 `false` 且原状态不变。[请求账本](request-kv.md)
- `confirm()`：GPU `StepResult` 回报后，按组件规则自动将新写满整页（Full/SWA）发布进 `PrefixManager`，再推进已确认进度并裁剪释放 SWA 出窗老页与 KDA 只读初态快照。

Worker 上报物理池布局、Scheduler 与 Engine 主循环对接，以及 `TransferManager` 跨节点搬运接入，属于后续集成。[物理池与 rank](kv-allocator.md#物理池与-rank)
