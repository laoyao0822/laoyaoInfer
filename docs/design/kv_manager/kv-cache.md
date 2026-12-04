# KV Cache 总体设计

每个推理实例通过一个 `KVManager` 管理本地设备 KV。无论来自计算还是传输，完整页或状态快照在本地就绪并发布后，才能被其他请求命中。

## 组件关系

```mermaid
flowchart TD
    S["Scheduler"] -->|按 step 批量交接| K["KVManager"]
    S -->|持有就绪资源租约| H["PrefixPin"]
    S -->|持有待发布范围租约| W["PendingKV"]
    K -->|匹配与发布| P["PrefixManager"]
    K -->|持有租约并保护资源| H
    K -->|持有租约并按段分配生产权| W
    K -->|预留与分配| A["KVAllocator（每实例一个）"]
    A -->|按物理池持有| D["GPUAllocator（每池一个）"]
    P -->|匹配时创建| H
    P -->|选择淘汰目标| E["EvictionPolicy"]
```

对于 `PrefixPin` 和 `PendingKV`，`KVManager` 和 Scheduler 各持同一次租约的一份引用。`KVManager` 维护资源保护和各段的生产登记，Scheduler 用自己持有的租约安排请求和在途任务。

`PrefixManager` 维护 `BlockHash → PrefixEntry` 索引。同一个页前缀下，Full Attention、SWA 的页和 KDA 快照分别登记在各自的缓存组。`PrefixManager` 计算所有必需组都能恢复的最长前缀，由 `KVManager` 将命中长度和 `PrefixPin` 返回给 Scheduler。设备读取期间，租约持续保护用到的资源。[前缀条目与匹配规则](prefix-manager.md)

`KVManager` 在每条请求的 `RequestKV` 中维护块表，登记命中的页号和新分配的页号。它通过 `KVAllocator` 预留各池容量、分配物理页和归还引用。需要回收时，`PrefixManager` 按各组组件的淘汰资格与独立的 `EvictionPolicy` 移除可淘汰缓存，`GPUAllocator` 在最后一份物理引用归还后复用该页。[容量预留与物理页分配](kv-allocator.md)

## 结构和调用关系总图

下图对应当前 C++ 实现。实线从持有者指向成员或引用的对象，虚线表示函数调用或返回。`exchange()` 当前由 KV 单元测试调用，Scheduler 的接入仍待完成。[KVManager 接口](../../../csrc/kv_manager/kv_manager.h) · [租约与页记录](../../../csrc/kv_manager/kv_lease/pending_kv.h) · [请求记录](../../../csrc/kv_manager/request_kv.h)

```mermaid
flowchart TB
    C["调用方<br/>提交申请、完成结果、归还的请求 ID"]
    K["实例的 KV 管理入口<br/>KVManager"]
    C -.->|"批量交接 exchange / 直接发布 publish_ready"| K
    C -.->|"选批前查询 search"| K
    K -.->|"按请求顺序返回前缀长度"| Q["SearchResult · ready_tokens / potential_tokens"]
    K -.->|"exchange 返回"| O["整批调用的返回值 · BatchResult<br/>grants 是申请结果列表<br/>accepted 是完成回报的接收结果"]

    K -->|"requests_ 表，按请求 ID 保存"| R["一条请求的 KV 记录 · RequestKV<br/>chain 是完整页的哈希链<br/>grant 是当前申请结果"]
    R -->|"grant 字段按值保存"| G["一条申请的结果 · Grant<br/>matched_tokens / pin / pending"]
    O -->|"grants 数组保存 Grant 的值拷贝"| G

    K -->|"producers_ 表，按页哈希和缓存组查找"| W["正在生产的页表<br/>每个键保存一个共享页记录"]
    K -->|"prefixes_ 成员"| P["管理已就绪页 · PrefixManager<br/>匹配 / 查询 / 发布 / 淘汰"]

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

`KVManager::exchange` 支持批量申请、按段交回计算或传输结果、归还请求引用。调用方和管理器共享前缀 pin 与待发布租约，`PrefixManager` 负责查询、发布和淘汰。[批量交接与租约](pending-kv.md)

`KVManager` 持有实例的 `KVAllocator`，构造时通过 `KVLayout` 接收前缀组布局、各池容量以及缓存组到物理池的映射 `group_pools`（由 `KVPoolMap` 校验并生成正反向表），控制线程通过 `capacities()` 读取各池容量，通过 `try_reserve()` / `evict()` / `cancel_reservation()` / `acquire_pages()` / `release_pages()` 管理预留、淘汰回收和物理页引用。配置了物理池时，首次发布进 `PrefixManager` 的槽位会自动增加一份索引物理引用；`evict(pool, target_pages)` 按该池关联的缓存组逐槽调用 `PrefixManager::evict()` 并归还索引物理引用，返回实际新腾出的空闲页数；`try_reserve()` 在余量不足时调用 `evict()` 补足缺口再重试预留。Worker 上报物理池布局、按请求维护 `RequestKV` 块表，以及 Scheduler 与 Engine、传输回报的对接，属于后续集成。[物理池与 rank](kv-allocator.md#物理池与-rank)
