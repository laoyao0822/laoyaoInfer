#include "kv_manager/kv_layout.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace laoyao::infer::detail {

KVPoolMap KVPoolMap::build(std::size_t group_count, std::size_t pool_count,
                           std::vector<std::vector<PoolId>> group_pools) {
    KVPoolMap map;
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
    for (std::size_t g = 0; g < group_pools.size(); ++g) {
        for (const auto pool : group_pools[g]) {
            if (pool >= pool_count) throw std::out_of_range("KV pool id out of range");
            auto& mapped = map.pool_groups_[pool];
            if (std::ranges::find(mapped, g) == mapped.end()) mapped.push_back(g);
        }
    }
    map.group_pools_ = std::move(group_pools);
    return map;
}

}  // namespace laoyao::infer::detail
