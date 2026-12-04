#pragma once

#include "kv_manager/prefix_manager/components/cache_group.h"
#include "kv_manager/prefix_manager/eviction_policy/eviction_policy.h"
#include "kv_manager/types/physical_page.h"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

// 单个推理实例的 KV 布局：描述前缀缓存组、淘汰策略及各物理显存池映射。
struct KVLayout {
    std::size_t page_size = 0;
    std::string cache_namespace;
    std::vector<CacheGroup> groups;
    EvictionPolicyFactory policy_factory = make_lru_eviction_policy;
    std::vector<std::size_t> pool_sizes{};
    std::vector<std::vector<PoolId>> group_pools{};
};

namespace detail {

// 维护缓存组与物理池的正反向映射，供 KVManager 分配与按池淘汰查询。
class KVPoolMap {
public:
    KVPoolMap() = default;
    // 校验组与物理池的映射关系并建立正反向查询表。
    [[nodiscard]] static KVPoolMap build(std::size_t group_count, std::size_t pool_count,
                                         std::vector<std::vector<PoolId>> group_pools);

    bool empty() const { return pool_groups_.empty(); }
    std::span<const PoolId> pools_of(std::size_t group_id) const { return group_pools_.at(group_id); }
    std::span<const std::size_t> groups_of(PoolId pool) const { return pool_groups_.at(pool); }

private:
    std::vector<std::vector<PoolId>> group_pools_;        // group_id -> 该组使用的物理池列表。
    std::vector<std::vector<std::size_t>> pool_groups_;   // pool_id -> 往该池存放页的缓存组列表。
};

}  // namespace detail
}  // namespace laoyao::infer
