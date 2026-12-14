#pragma once

#include "kv_manager/components/cache_group.h"
#include "kv_manager/prefix_manager/eviction_policy/eviction_policy.h"
#include "kv_manager/types/physical_page.h"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

// 单个共享域推理实例的 KV 布局：描述前缀缓存组、淘汰策略及多级多域物理池映射。
struct KVLayout {
    std::size_t page_size = 0;
    std::string cache_namespace;
    std::vector<CacheGroup> groups;
    EvictionPolicyFactory policy_factory = make_lru_eviction_policy;
    std::vector<std::size_t> pool_sizes{};
    std::vector<std::vector<PoolId>> group_pools{};
    // 可选条带轮询标记：留空默认全 false；为 true 时该组逻辑页 idx 只向 alloc_pools[idx % N] 领 1 块。
    std::vector<bool> group_striped{};
    // 可选池元信息：留空时默认所有池均为 {PoolTier::DeviceHBM, domain_id=0}。
    std::vector<PoolMeta> pool_metas{};
};

namespace detail {

// 维护缓存组与多级物理池的正反向映射，区分全部关联池与默认主分配池（DeviceHBM）。
class KVPoolMap {
public:
    KVPoolMap() = default;
    // 校验组与物理池的映射关系并建立正反向查询表。
    [[nodiscard]] static KVPoolMap build(std::size_t group_count, std::size_t pool_count,
                                         std::vector<std::vector<PoolId>> group_pools,
                                         std::span<const PoolMeta> pool_metas = {},
                                         std::vector<bool> group_striped = {});

    bool empty() const { return pool_groups_.empty(); }
    // 返回该组关联的全部物理池（含 HBM 与共享 DRAM）。
    std::span<const PoolId> pools_of(std::size_t group_id) const { return group_pools_.at(group_id); }
    // 返回该组默认的主分配池（优先 DeviceHBM，若该组仅配置了 HostDRAM 则返回其 HostDRAM 主池）。
    std::span<const PoolId> alloc_pools_of(std::size_t group_id) const { return alloc_group_pools_.at(group_id); }
    std::span<const std::size_t> groups_of(PoolId pool) const { return pool_groups_.at(pool); }
    bool is_striped(std::size_t group_id) const {
        return group_id < group_striped_.size() && group_striped_[group_id];
    }
    bool is_host_primary(std::size_t group_id) const {
        return group_id < group_host_primary_.size() && group_host_primary_[group_id];
    }

private:
    std::vector<std::vector<PoolId>> group_pools_;        // group_id -> 该组使用的全部物理池列表。
    std::vector<std::vector<PoolId>> alloc_group_pools_;  // group_id -> 该组默认的主分配池列表（HBM 优先，无 HBM 则 HostDRAM）。
    std::vector<std::vector<std::size_t>> pool_groups_;   // pool_id -> 往该池存放页的缓存组列表。
    std::vector<bool> group_striped_;                     // group_id -> 是否按逻辑页号轮询条带分配。
    std::vector<bool> group_host_primary_;                // group_id -> 是否以 HostDRAM 为唯一主分配层（HiSparse）。
};

}  // namespace detail
}  // namespace laoyao::infer
