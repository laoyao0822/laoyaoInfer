# PrefixManager 前缀复用

> **这篇文档讲什么**：全局唯一 `PrefixManager` 如何通过链式哈希统一索引 L1（各域 HBM）与 L2（整机共享 DRAM）前缀页，以及如何将分级水位驱逐决策完全下沉给 `EvictionPolicy`。  
> **核心设计**：用链式 256 位 SHA-256 唯一标识整页前缀，P、D 严格分角色独立实例且各自的 L1 与 L2 均接入全局 `PrefixManager`；`PrefixManager` 主体结构保持无 Tier 侵入（靠 `PhysicalPage.pool_id` 自然表达所在池与层级），容量与水位驱逐全部收敛进 `EvictionPolicy`。

## 链式索引与槽位布局

每个共享域推理实例的 `KVManager` 全局仅持 1 份 `PrefixManager`，统一索引本域内全部 GPU 的 HBM 池与整机共享 DRAM 池，维护 `BlockHash → PrefixEntry` 映射（避免多 DP 拆分多份前缀索引）。[索引接口](../../../csrc/kv_manager/prefix_manager/prefix_manager.h) · [哈希链接口](../../../csrc/kv_manager/prefix_manager/block_hash.h)

- **链式块哈希**：一个哈希块对应一个完整逻辑页，从命名空间根哈希 `H[0]` 开始逐页计算 `H[i] = SHA256(H[i-1], page_tokens)`（含多模态区间重叠时自动混入 `mm-hash` 与页内相对偏移，见 [多模态推理架构](../worker/multimodal.md)）。P 和 D 在权重与 KV 布局兼容时共用同一命名空间即可跨实例复用。`BlockHashChain` 只追加计算新增整页。
- **按组存放资源**：每个 `PrefixEntry` 对应一个页边界，按 `group_id` 存放该组的 `PrefixResource`（含页末位置 `end` 与跨池物理页列表 `pages`）。`PrefixKey{hash, group_id}` 唯一定位一个槽位。[键与资源定义](../../../csrc/kv_manager/prefix_manager/prefix_resource.h)

设页末位置为 `n`，SWA 窗口长度为 `W`：

| 缓存组 | 槽内记录 | 恢复到位置 `n` 时必须同时保护的资源 |
| --- | --- | --- |
| **Full Attention** | 本页 Full KV 引用 | 连续覆盖 `[0, n)` 的全部 Full KV 页 |
| **SWA** | 本页 SWA KV 引用 | 连续覆盖 `[max(0, n - W), n)` 的窗口内 SWA 页 |
| **KDA** | 位置 `n` 的只读状态快照（仅快照边界登记） | 位置 `n` 的单份只读快照（首步直读写入独占可写槽，确认后释放快照引用）[请求账本](request-kv.md) |

## 匹配边界

- 跨请求共享只索引**完整页**（例如每页 4 个 token、`confirmed_end = 7` 时最多共享前 4 个 token，尾页由原请求自用或随 P/D 交接传递）。[请求进度与 KV 范围](../scheduler/request/request.md#进度归属)
- `match_and_pin(chain, min_tokens, allowed_pools)` 沿哈希链找到**所有必需组均可恢复的最远页末**；仅在命中长度严格大于 `min_tokens` 时一次性保护全部所需资源，避免无增长时重复加/解 pin。多池场景可传入可选 `allowed_pools`（仅允许全部物理页落在该池集合内的槽位），在纯 `PoolId` 视角下杜绝跨池错配；同时提供只读 `match_tokens_by_pools(chain, pool_sets)` 在单次持锁下按多个候选 `PoolId` 集合并行统计可恢复连续前缀长度（支持单池探测、单域多池与 L1+L2 联合探测），不加 pin 且不刷新 LRU。
- 例如页长 4、SWA 窗口 8：恢复到位置 16 需要保护前 4 页 Full、覆盖 `[8, 16)` 的 2 页 SWA 和位置 16 的 KDA 快照——即使更早的 SWA 页已淘汰、位置 12 无 KDA 快照，依然可命中 16。

## 操作语义与分级水位驱逐

| 操作 | 行为 |
| --- | --- |
| `can_publish` / `publish` / `publish_and_pin` | 检查组边界（Full/SWA 对齐整页，KDA 对齐快照间隔）；首次发布接收索引侧物理引用并可同时取得 pin，重复发布保留原资源（返回未接收，新引用归提交者）；对需要父页保护的组（Full）同步建立父子计数。 |
| `match_and_pin` / `pin_ready` / `pin_for_migration` | 整段匹配并保护恢复所需的全部槽位，或按 `PrefixKey` 保护单个已就绪槽位；调用方根据返回的 `PhysicalPage.pool_id` 判定命中在 L1 HBM（即用）还是 L2 DRAM（Prefill 走 `PendingKV` 触发 per-layer H2D 升入 HBM）。其中 `pin_for_migration` 专供后台 `MigrationLease` 锁源页，不刷新 LRU 访问时间（避免污染降级后 DRAM 的冷热序）。 |
| `unpin` | 归还一份 `PrefixPin`；最后一个 pin 解除后槽位仍可命中，并在满足组件条件时进入淘汰候选。[前缀保护](prefix-pin.md) |
| `evict(group_id, count, pool)` / `evict_key(key)` | **Full 组**要求无 pin 且无在缓存子页（叶先淘汰），**SWA / KDA 组**只要求无 pin；传入可选 `pool` 时仅按目标物理池精准淘汰（防止跨 DP/跨层级误删），`evict_key` 供水位 Drop 按指定键精准摘除可淘汰槽位。 |
| `relocate(key / PrefixPin&, new_pages)` | 原地替换已发布槽位的物理页位置（如 `HBM ↔ DRAM` 迁址），保留 Full 前缀树父子链不断并同步更新 `EvictionPolicy` 的池分桶，返回旧物理页供 `KVAllocator` 回收。为保护活跃读者的 `PrefixPin::operator[]` 不可变，**仅允许零 pin 或调用方持有该槽位唯一 pin（`pins == 1`）时迁址**（迁址成功同时原子释放该 pin；若拷贝中途被新请求命中变热导致 `pins > 1`，直接拒绝返回空以自动取消降级）。[迁址租约](migration-lease.md) |
| `plan_watermark(group_id, caps, metas)` / `EvictionPolicy` | 加锁透传各池容量快照与 `PoolMeta` 给 `EvictionPolicy`：`on_insert` / `on_relocate` 天然感知 `PoolId`，策略按池维护淘汰（叶先）与降级（无 pin 即可，支持 Full 整链非叶页平滑降级）集合，按高低水位与单步限流产出 **Demote（HBM→共享 DRAM，保留前缀）** 与 **Drop（DRAM→释放）** 决策；未来接入 Decode Sparse Offload 时，活跃冷页的水位降级策略亦直接扩展在 `EvictionPolicy` 内，不侵入 `PrefixManager` 主体结构。 |

L2（整机共享 Pinned DRAM）已纳入本实例内部 `KVManager` 与 `PrefixManager` 统一管理；仅 L3（SSD / 分布式存储）与跨节点搬运由外部或 `TransferManager` 负责，就绪并发布后即参与匹配。[KV 总体设计](kv-cache.md) · [物理页分配](kv-allocator.md)
