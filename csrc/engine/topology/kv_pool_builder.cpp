#include "engine/topology/kv_pool_builder.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace laoyao::infer {
namespace {

bool same_pool_structure(const WorkerSpec& a, const WorkerSpec& b) {
    if (a.groups != b.groups || a.pools.size() != b.pools.size()) return false;
    for (std::size_t i = 0; i < a.pools.size(); ++i) {
        if (a.pools[i].local_pool_id != b.pools[i].local_pool_id ||
            a.pools[i].group_indices != b.pools[i].group_indices) {
            return false;
        }
    }
    return true;
}

void validate_worker_spec(const WorkerSpec& spec) {
    if (spec.page_size == 0) throw std::invalid_argument("WorkerSpec page_size must be positive");
    if (spec.groups.empty() || spec.pools.empty()) {
        throw std::invalid_argument("WorkerSpec groups and pools must not be empty");
    }
    for (const auto& group : spec.groups) (void)group.to_cache_group();

    std::unordered_set<PoolId> seen_pools;
    std::vector<bool> group_covered(spec.groups.size(), false);
    for (const auto& pool : spec.pools) {
        if (pool.available_blocks == 0) throw std::invalid_argument("local pool available_blocks must be positive");
        if (!seen_pools.insert(pool.local_pool_id).second) {
            throw std::invalid_argument("duplicate local_pool_id in WorkerSpec");
        }
        if (pool.group_indices.empty()) {
            throw std::invalid_argument("local pool must serve at least one cache group");
        }
        std::unordered_set<std::size_t> seen_groups;
        for (const auto group_idx : pool.group_indices) {
            if (group_idx >= spec.groups.size() || !seen_groups.insert(group_idx).second) {
                throw std::invalid_argument("invalid or duplicate group_index in LocalPoolSpec");
            }
            group_covered[group_idx] = true;
        }
    }
    if (std::ranges::any_of(group_covered, [](bool covered) { return !covered; })) {
        throw std::invalid_argument("every cache group in WorkerSpec must belong to a local pool");
    }
}

}  // namespace

BuiltKVPools KVPoolBuilder::build(const ParallelTopology& topology, std::string cache_namespace,
                                  std::span<const WorkerSpec> specs) {
    const auto world_size = topology.world_size();
    if (specs.size() != world_size) {
        throw std::invalid_argument("WorkerSpec count does not match parallel world_size");
    }

    std::vector<const WorkerSpec*> by_rank(world_size, nullptr);
    for (const auto& spec : specs) {
        if (spec.rank >= world_size || by_rank[spec.rank] != nullptr) {
            throw std::invalid_argument("invalid or duplicate rank in WorkerSpec list");
        }
        validate_worker_spec(spec);
        by_rank[spec.rank] = &spec;
    }

    const auto page_size = by_rank[0]->page_size;
    for (const auto* spec : by_rank) {
        if (spec->page_size != page_size) throw std::invalid_argument("all ranks must report the same page_size");
    }

    // 按 (CacheGroupSpec, stage 内同规格序次) 归并跨 PP/CP 的全局缓存组，避免同 stage 多个同类型组碰撞。
    struct GlobalGroupKey {
        CacheGroupSpec spec;
        std::size_t occurrence = 0;
        bool operator==(const GlobalGroupKey&) const = default;
    };
    std::vector<GlobalGroupKey> global_keys;
    std::vector<CacheGroup> global_groups;
    std::vector<std::size_t> global_pool_sizes;
    std::vector<std::vector<PoolId>> group_pools;
    PoolBindingTable bindings{.by_rank = std::vector<std::vector<RankGroupBinding>>(world_size)};

    struct WorkerPoolRef {
        PoolId local_pool_id = 0;
        PoolId global_pool_id = 0;
    };
    std::vector<std::vector<WorkerPoolRef>> worker_pool_refs(world_size);

    const auto& pargs = topology.args();
    for (std::size_t pp = 0; pp < pargs.pp_size; ++pp) {
        for (std::size_t cp = 0; cp < pargs.cp_size; ++cp) {
            const auto leader_rank = topology.rank_of(pp, cp, 0);
            const auto& leader = *by_rank[leader_rank];

            // 同一 TP 组内所有 rank 必须结构一致，各本地池取组内最小可用块数共用 1 个全局池。
            std::vector<std::size_t> min_blocks(leader.pools.size(), std::numeric_limits<std::size_t>::max());
            for (std::size_t tp = 0; tp < pargs.tp_size; ++tp) {
                const auto& peer = *by_rank[topology.rank_of(pp, cp, tp)];
                if (!same_pool_structure(leader, peer)) {
                    throw std::invalid_argument("TP peers must report identical cache groups and local pool layout");
                }
                for (std::size_t p = 0; p < peer.pools.size(); ++p) {
                    min_blocks[p] = std::min(min_blocks[p], peer.pools[p].available_blocks);
                }
            }

            // 将本 (pp, cp) 的每个本地缓存组映射到全局 group_id。
            std::vector<std::size_t> local_to_global(leader.groups.size(), 0);
            for (std::size_t lg = 0; lg < leader.groups.size(); ++lg) {
                std::size_t occurrence = 0;
                for (std::size_t prev = 0; prev < lg; ++prev) {
                    if (leader.groups[prev] == leader.groups[lg]) ++occurrence;
                }
                const GlobalGroupKey key{leader.groups[lg], occurrence};
                const auto it = std::ranges::find(global_keys, key);
                if (it != global_keys.end()) {
                    local_to_global[lg] = static_cast<std::size_t>(it - global_keys.begin());
                } else {
                    local_to_global[lg] = global_groups.size();
                    global_keys.push_back(key);
                    global_groups.push_back(leader.groups[lg].to_cache_group());
                    group_pools.emplace_back();
                }
            }

            // 为本 (pp, cp) 的每个本地池创建全局池，并登记组内所有 TP rank 的本地绑定。
            for (std::size_t p = 0; p < leader.pools.size(); ++p) {
                const auto global_pool_id = static_cast<PoolId>(global_pool_sizes.size());
                global_pool_sizes.push_back(min_blocks[p]);
                const auto local_pool_id = leader.pools[p].local_pool_id;
                for (const auto lg : leader.pools[p].group_indices) {
                    group_pools[local_to_global[lg]].push_back(global_pool_id);
                }
                for (std::size_t tp = 0; tp < pargs.tp_size; ++tp) {
                    const auto r = topology.rank_of(pp, cp, tp);
                    worker_pool_refs[r].push_back({local_pool_id, global_pool_id});
                    for (const auto lg : leader.pools[p].group_indices) {
                        bindings.by_rank[r].push_back(
                            {local_to_global[lg], global_pool_id, lg, local_pool_id, leader.groups[lg].kind});
                    }
                }
            }
        }
    }

    // 跨 PP/CP 对齐同一全局缓存组下的全部物理池容量，避免高余量 stage 浪费显存。
    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto& pools : group_pools) {
            std::size_t aligned = std::numeric_limits<std::size_t>::max();
            for (const PoolId pool : pools) aligned = std::min(aligned, global_pool_sizes[pool]);
            for (const PoolId pool : pools) {
                if (global_pool_sizes[pool] > aligned) {
                    global_pool_sizes[pool] = aligned;
                    changed = true;
                }
            }
        }
    }

    std::vector<KVInitPlan> worker_plans(world_size);
    for (std::size_t r = 0; r < world_size; ++r) {
        worker_plans[r].rank = r;
        worker_plans[r].cache_namespace = cache_namespace;
        worker_plans[r].page_size = page_size;
        worker_plans[r].pools.reserve(worker_pool_refs[r].size());
        for (const auto& ref : worker_pool_refs[r]) {
            worker_plans[r].pools.push_back({ref.local_pool_id, global_pool_sizes[ref.global_pool_id]});
        }
    }

    // 预先校验构造出的映射合法，确保交回 KVManager 时无结构错误。
    (void)detail::KVPoolMap::build(global_groups.size(), global_pool_sizes.size(), group_pools);

    KVLayout kv_layout{.page_size = page_size,
                       .cache_namespace = std::move(cache_namespace),
                       .groups = std::move(global_groups),
                       .pool_sizes = std::move(global_pool_sizes),
                       .group_pools = std::move(group_pools)};
    return {std::move(kv_layout), std::move(worker_plans), std::move(bindings)};
}

}  // namespace laoyao::infer
