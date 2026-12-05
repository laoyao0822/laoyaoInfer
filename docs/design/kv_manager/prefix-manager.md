# PrefixManager 前缀复用

> **这篇文档讲什么**：实例内前缀缓存如何通过链式哈希建索引、跨多类缓存组计算最长可恢复前缀，以及按组件规则发布与淘汰。  
> **核心设计**：用链式 256 位 SHA-256 唯一标识整页前缀，同一页边界下按组存放 Full / SWA / KDA 资源；命中、发布、淘汰均按各缓存组组件规则统一处理，不写死模型类型。

## 链式索引与槽位布局

每个推理实例的 `KVManager` 持有一个 `PrefixManager`，维护 `BlockHash → PrefixEntry` 索引。[索引接口](../../../csrc/kv_manager/prefix_manager/prefix_manager.h) · [哈希链接口](../../../csrc/kv_manager/prefix_manager/block_hash.h)

- **链式块哈希**：一个哈希块对应一个完整逻辑页，从命名空间根哈希 `H[0]` 开始逐页计算 `H[i] = SHA256(H[i-1], page_tokens)`。P 和 D 在权重与 KV 布局兼容时共用同一命名空间即可跨实例复用。`BlockHashChain` 只追加计算新增整页。
- **按组存放资源**：每个 `PrefixEntry` 对应一个页边界，按 `group_id` 存放该组的 `PrefixResource`（含页末位置 `end` 与跨池物理页列表 `pages`）。`PrefixKey{hash, group_id}` 唯一定位一个槽位。[键与资源定义](../../../csrc/kv_manager/prefix_manager/prefix_resource.h)

设页末位置为 `n`，SWA 窗口长度为 `W`：

| 缓存组 | 槽内记录 | 恢复到位置 `n` 时必须同时保护的资源 |
| --- | --- | --- |
| **Full Attention** | 本页 Full KV 引用 | 连续覆盖 `[0, n)` 的全部 Full KV 页 |
| **SWA** | 本页 SWA KV 引用 | 连续覆盖 `[max(0, n - W), n)` 的窗口内 SWA 页 |
| **KDA** | 位置 `n` 的只读状态快照（仅快照边界登记） | 位置 `n` 的单份只读快照（首步直读写入独占可写槽，确认后释放快照引用）[请求账本](request-kv.md) |

## 匹配边界

- 跨请求共享只索引**完整页**（例如每页 4 个 token、`confirmed_end = 7` 时最多共享前 4 个 token，尾页由原请求自用或随 P/D 交接传递）。[请求进度与 KV 范围](../scheduler/request/request.md#进度归属)
- `match_and_pin(chain, min_tokens)` 沿哈希链找到**所有必需组均可恢复的最远页末**；仅在命中长度严格大于 `min_tokens` 时一次性保护全部所需资源，避免无增长时重复加/解 pin。
- 例如页长 4、SWA 窗口 8：恢复到位置 16 需要保护前 4 页 Full、覆盖 `[8, 16)` 的 2 页 SWA 和位置 16 的 KDA 快照——即使更早的 SWA 页已淘汰、位置 12 无 KDA 快照，依然可命中 16。

## 操作语义与组件淘汰规则

| 操作 | 行为 |
| --- | --- |
| `can_publish` / `publish` / `publish_and_pin` | 检查组边界（Full/SWA 对齐整页，KDA 对齐快照间隔）；首次发布接收索引侧物理引用并可同时取得 pin，重复发布保留原资源（返回未接收，新引用归提交者）；对需要父页保护的组（Full）同步建立父子计数。 |
| `match_and_pin` / `pin_ready` | 整段匹配并保护恢复所需的全部槽位，或按 `PrefixKey` 保护单个已就绪槽位。 |
| `unpin` | 归还一份 `PrefixPin`；最后一个 pin 解除后槽位仍可命中，并在满足组件条件时进入淘汰候选。[前缀保护](prefix-pin.md) |
| `evict(group_id, count)` | 由各组独立的 `EvictionPolicy`（如 LRU）选出最多 `count` 个可淘汰槽并返回对应 `PrefixResource`，由 `KVManager` 归还物理引用。**Full 组**要求无 pin 且无在缓存子页（叶先淘汰），**SWA / KDA 组**只要求无 pin。 |

`PrefixManager` 仅索引本实例设备缓存；DRAM 缓存和跨节点搬运由外部或 `TransferManager` 负责，就绪并发布后即参与匹配。[KV 总体设计](kv-cache.md) · [物理页分配](kv-allocator.md)
