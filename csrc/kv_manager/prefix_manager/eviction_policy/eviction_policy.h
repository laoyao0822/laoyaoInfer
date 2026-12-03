#pragma once

#include "kv_manager/prefix_manager/block_hash.h"
#include "kv_manager/prefix_manager/prefix_resource.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>

namespace laoyao::infer {

// 每个缓存组持有一个独立的淘汰策略实例，由策略内部自行维护可淘汰集合和所需元数据。
class EvictionPolicy {
public:
    virtual ~EvictionPolicy() = default;

    // 槽位首次发布进前缀索引时调用，策略可记录自身需要的元数据。
    virtual void on_insert(const BlockHash& key, const PrefixResource& resource) = 0;
    // 槽位被命中或访问时调用（如 LRU 刷新时间、LFU 增加频次，FIFO 可留空）。
    virtual void on_access(const BlockHash& key) { (void)key; }
    // 槽位满足组件的淘汰资格时调用，进入策略内部的可淘汰集合。
    virtual void on_evictable(const BlockHash& key) = 0;
    // 槽位受 pin 或子页保护时调用，移出可淘汰集合但保留策略元数据。
    virtual void on_protected(const BlockHash& key) = 0;
    // 选出并移除下一个淘汰目标，同时清理其元数据；无可淘汰项时返回空。
    [[nodiscard]] virtual std::optional<BlockHash> pop_victim() = 0;
    // 返回当前具备淘汰资格的槽位数。
    [[nodiscard]] virtual std::size_t evictable_count() const = 0;
};

using EvictionPolicyFactory = std::function<std::unique_ptr<EvictionPolicy>()>;

// 创建默认的最近最少使用（LRU）淘汰策略。
[[nodiscard]] std::unique_ptr<EvictionPolicy> make_lru_eviction_policy();

}  // namespace laoyao::infer
