# PrefixManager 前缀复用

每个推理实例的 C++ `KVManager` 持有一个 `PrefixManager`。`PrefixManager` 计算命中长度并创建 pin，`KVManager` 通过批量交接将长度和同一份 pin 的只读引用交给 Scheduler。[批量交接入口](../../../csrc/kv_manager/kv_manager.h)

## 索引归属

`PrefixManager` 持有本实例的哈希表 `BlockHash → PrefixEntry`。发布、匹配并 pin、解除 pin 和淘汰都经由 `KVManager` 操作这张表。一个哈希块对应一个完整的逻辑 KV 页。P 和 D 共用链式哈希规则，在模型权重、KV 布局和输入上下文兼容时复用 KV。以纯文本为例，从约定的根哈希 `H[0]` 开始，逐页计算 `H[i] = hash(H[i-1], page_tokens)`。每个键标识从序列起点到本页末尾的整个前缀。[vLLM 的块哈希](https://github.com/vllm-project/vllm/blob/f5f451f7d83bdaf746a4e13043bf9d9eea1048cb/vllm/v1/core/kv_cache_utils.py#L703)

`BlockHashChain` 对外提供只追加的哈希链。`KVManager` 先核对目标边界和依赖，办理申请时调用 `extend`，仅计算新增完整页的哈希。[哈希链接口](../../../csrc/kv_manager/prefix_manager/block_hash.h)

`PrefixManager` 索引本实例的设备缓存。DRAM 缓存由外部实例管理。传入的 KV 在本地设备就绪并发布后参与匹配。`KVManager` 在 `RequestKV` 中按组件记录命中页与新分配页，并在内部通过 `KVAllocator` 跨池原子预留与领页。`TransferManager` 负责搬运。全局路由可读取前缀元数据的近似视图。[请求账本与组件状态](request-kv.md) · [容量预留与物理页分配](kv-allocator.md) · [单步调度](../scheduler/scheduler-step.md#怎样组-batch)

## PrefixEntry 的布局

一个 `PrefixEntry` 对应一个页边界，`PrefixEntry.slots[group_id]` 按缓存组编号定位槽位。所有条目共用模型加载时确定的组布局，其中记录组类型、SWA 窗口长度或 KDA 快照间隔。使用不同窗口的两组 SWA 各占一个槽位。

`PrefixKey{hash, group_id}` 定位一个槽。槽内的 `PrefixResource` 记录缓存组、从序列起点计数的页末位置 `end` 和非空的物理页列表 `pages`。每项由实例内的池号 `pool_id` 和池内页号 `page_id` 定位。同一个逻辑页或状态快照可以在多个 rank 上有分片，也可以在一个池里占用多页。槽位持有整份列表，原请求结束后仍可读取。[键与资源定义](../../../csrc/kv_manager/prefix_manager/prefix_resource.h) · [物理池与 rank](kv-allocator.md#物理池与-rank)

设页末位置为 `n`，SWA 组恢复所需的窗口长度为 `W`。

| 缓存组 | 当前条目的槽内记录 | 从位置 `n` 恢复时需要 pin 的资源 |
| --- | --- | --- |
| Full Attention | 本页的 Full KV 页引用 | 连续覆盖 `[0, n)` 的全部 Full KV 页 |
| SWA | 本页在该窗口组的 SWA KV 页引用 | 连续覆盖 `[max(0, n - W), n)` 的 SWA 页 |
| KDA | 处理完前 `n` 个 token 后的只读状态快照引用，仅在保存快照的边界登记 | 位置 `n` 的这一份快照，包含该组各层续算所需的递推状态和卷积历史 |

请求从 KDA 快照恢复时，执行侧首步直接以只读快照为初态输入、结果直接写入请求独占的可写状态槽（无需额外拷贝），后续 step 原地更新该可写槽；首步确认完成后释放只读快照引用。[请求账本](request-kv.md)

## 匹配边界

发布方按实际计算的输入确认连续 KV 范围 `[0, confirmed_end)`。Decode 的生成输出保留到首个 EOS（含），已算好的 KV 仍按实际输入序列建索引。跨请求匹配只取完整页。例如每页 4 个 token、`confirmed_end = 7` 时，共享索引最多命中 4 个 token。原请求可使用全部 7 个 token 的 KV 续算，P/D 交接也可携带尾页中有效的 3 个位置。[请求进度与 KV 范围](../scheduler/request/request.md#进度归属)

`PrefixManager::match_and_pin(chain)` 沿块哈希序列检查所有必需组，取本地可恢复的最远页末作为本次匹配的 `matched_tokens`。中间边界缺少 KDA 快照时，继续检查后续边界。`PrefixManager` 在同一次操作中取得恢复所需的页和快照，返回 `PrefixMatch{matched_tokens, pin}`。归还 `pin` 后，这次匹配的 `matched_tokens` 仍可读取。[PrefixPin 设计](prefix-pin.md)

例如每页 4 个 token，SWA 窗口为 8 个 token。恢复到位置 16 需要同时保护前 4 页 Full KV、覆盖 `[8, 16)` 的最后 2 页 SWA KV，以及位置 16 的 KDA 快照。这些资源就绪时，即使更早的 SWA 页已被淘汰、位置 12 的 KDA 槽为空，也能命中 16。

## 操作语义

| 操作 | 完成后的结果 |
| --- | --- |
| `can_publish(end, group_id)` | 按实例布局检查边界。组号有效且 `end` 为正的整页边界时，Full 和 SWA 组返回 `true`。KDA 组还要求 `end` 对齐快照间隔。其余情况返回 `false`。 |
| `publish(chain, resource)` | 从链中取出页末的哈希，首次登记槽位时接收非空的物理页列表并返回 `true`。边界无效、物理页为空、超出哈希链或重复发布时返回 `false`，重复发布保留原资源。组号越界抛出 `std::out_of_range`。 |
| `match_and_pin(chain, min_tokens)` | 在一次本地原子操作中确定恢复位置；仅在命中长度严格大于 `min_tokens`（默认 0）时保护所需资源并返回，否则返回长度 0 和空 pin，避免无增长时重复 pin/unpin。刷新匹配时先取得新 pin，再归还旧 pin。 |
| `pin_ready(key)` | 返回只保护指定槽位的 `PrefixPin`。组号越界或槽位缺失时返回空 pin。例如 Full 页已到位置 8、KDA 快照仍在生成时，可以单独保护这张 Full 页。 |
| `publish_and_pin(key, resource, parent)` | 在同一把索引锁内发布并保护槽位，返回 `PrefixPublishResult{accepted, pin}`。首次发布时索引接收新引用，`accepted` 为 `true`；对需要保护父页的缓存组（如 Full），传入父页哈希可建立父子保护。重复发布时为 `false`，pin 保护已登记的资源，新提交的引用仍归提交者。键与资源的组号不一致、物理页为空或未通过 `can_publish` 时，返回 `false` 和空 pin。 |
| `unpin(pin)` | 归还这份 pin 持有的引用。其他请求持有的 pin 继续有效。最后一个 pin 解除后，已发布的资源仍可命中，并在满足本组组件的淘汰资格时交回策略参与淘汰。 |
| `evict(group_id, count)` | 由该组独立的 `EvictionPolicy` 实例从其自身维护的可淘汰集合中选择最多 `count` 项。各组组件定义淘汰资格：Full Attention 组要求未被 pin 且没有在缓存子页（`pins == 0 && children == 0`，叶槽移除后父槽才恢复资格），SWA 和 KDA 组只要求未被 pin（`pins == 0`）。每个被移除的槽返回一份 `PrefixResource`，其中的物理页列表随资源一并归还。接入分配器后，`KVManager` 可按池归还引用。物理引用数降到零的页才计入该池的空闲容量。 |

在途生产交接时，`KVManager` 使用 `publish_and_pin` 取得单份 pin，同一段的使用者通过共享的 `PendingKV::Segment` 读取同一份资源记录。[C++ 索引接口](../../../csrc/kv_manager/prefix_manager/prefix_manager.h)

## 代码组织与共享示例

`PrefixPin` 位于 `csrc/kv_manager/kv_lease/`，缓存组组件位于 `csrc/kv_manager/components/`，前缀索引、匹配和淘汰策略位于 `csrc/kv_manager/prefix_manager/`。[请求账本](request-kv.md)

```mermaid
flowchart TD
    S["Scheduler"] --> K["KVManager"]
    K --> R["RequestKV<br/>request_kv.h"]
    K --> P["PrefixManager<br/>prefix_manager.{h,cpp}"]
    K --> A["KVAllocator<br/>跨池原子预留与物理页分配"]
    R --> C["components/<br/>各组件的恢复、淘汰、发布与请求槽状态"]
    P --> H["block_hash.{h,cpp}<br/>计算链式块哈希"]
    P --> C
    P --> E["eviction_policy/<br/>每组独立策略，内部维护可淘汰集合与元数据"]
```

以单个本地池的 Full Attention 为例。请求 A 发布一段前缀并结束，B 和 C 随后命中同一批页，各自取得 pin。B 解除 pin 后，C 仍受保护。C 也解除 pin 后，这段前缀可继续被新请求命中，直到淘汰策略选中它、`PrefixManager` 撤销对应的索引引用。
