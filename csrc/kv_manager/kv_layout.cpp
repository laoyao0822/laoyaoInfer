#include "kv_manager/kv_layout.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace laoyao::infer::detail {

KVPoolMap KVPoolMap::build(std::size_t group_count, std::size_t pool_count,
                           std::vector<std::vector<PoolId>> group_pools, std::span<const PoolMeta> pool_metas,
                           std::vector<bool> group_striped) {
    KVPoolMap map;
    if (!pool_metas.empty() && pool_metas.size() != pool_count) {
        throw std::invalid_argument("KV pool_metas count must match pool_sizes count");
    }
    if (!group_striped.empty() && group_striped.size() != group_count) {
        throw std::invalid_argument("KV group_striped count must match group_count");
    }
    if (pool_count == 0) {
        if (!group_pools.empty()) throw std::invalid_argument("KV group pools require physical pools");
        return map;
    }

    if (group_pools.empty()) {
        if (group_count == 1) {
            std::vector<PoolId> all_pools(pool_count);
            std::iota(all_pools.begin(), all_pools.end(), PoolId{0});
            group_pools.push_back(std::move(all_pools));
        } else if (group_count == pool_count) {
            group_pools.reserve(group_count);
            for (PoolId pool = 0; pool < pool_count; ++pool) group_pools.push_back({pool});
        } else {
            throw std::invalid_argument("ambiguous KV group-to-pool mapping");
        }
    } else if (group_pools.size() != group_count) {
        throw std::invalid_argument("expected one pool list per cache group");
    }

    map.pool_groups_.resize(pool_count);
    map.alloc_group_pools_.resize(group_count);
    map.group_host_primary_.assign(group_count, false);
    for (std::size_t g = 0; g < group_pools.size(); ++g) {
        std::vector<PoolId> seen_in_group;
        seen_in_group.reserve(group_pools[g].size());
        std::vector<PoolId> dram_in_group;
        for (const auto pool : group_pools[g]) {
            if (pool >= pool_count) throw std::out_of_range("KV pool id out of range");
            if (std::ranges::find(seen_in_group, pool) != seen_in_group.end()) {
                throw std::invalid_argument("duplicate KV pool id in cache group");
            }
            seen_in_group.push_back(pool);
            auto& mapped = map.pool_groups_[pool];
            if (std::ranges::find(mapped, g) == mapped.end()) mapped.push_back(g);

            const PoolTier tier = pool_metas.empty() ? PoolTier::DeviceHBM : pool_metas[pool].tier;
            if (tier == PoolTier::DeviceHBM) {
                map.alloc_group_pools_[g].push_back(pool);
            } else {
                dram_in_group.push_back(pool);
            }
        }
        if (map.alloc_group_pools_[g].empty()) {
            if (dram_in_group.empty()) {
                throw std::invalid_argument("cache group has no physical pool configured");
            }
            map.alloc_group_pools_[g] = std::move(dram_in_group);
            map.group_host_primary_[g] = true;
        }
    }
    map.group_pools_ = std::move(group_pools);
    map.group_striped_ = group_striped.empty() ? std::vector<bool>(group_count, false) : std::move(group_striped);
    return map;
}

}  // namespace laoyao::infer::detail
