#include "engine/topology/kv_pool_builder.h"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace laoyao::infer {
namespace {

bool same_pool_structure(const WorkerSpec& a, const WorkerSpec& b) {
    if (a.groups != b.groups || a.pools.size() != b.pools.size()) return false;
    for (std::size_t i = 0; i < a.pools.size(); ++i) {
        if (a.pools[i].local_pool_id != b.pools[i].local_pool_id ||
            a.pools[i].group_indices != b.pools[i].group_indices || a.pools[i].tier != b.pools[i].tier ||
            a.pools[i].tp_shared != b.pools[i].tp_shared ||
            a.pools[i].bytes_per_block != b.pools[i].bytes_per_block ||
            a.pools[i].shard_size != b.pools[i].shard_size) {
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
    std::vector<bool> covered(spec.groups.size(), false);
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
            covered[group_idx] = true;
        }
    }
    if (std::ranges::any_of(covered, [](bool c) { return !c; })) {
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

    // 按 (CacheGroupSpec, stage 内同规格序次) 归并跨 DP/PP/CP 的全局缓存组，避免同 stage 多个同类型组碰撞。
    struct GlobalGroupKey {
        CacheGroupSpec spec;
        std::size_t occurrence = 0;
        bool operator==(const GlobalGroupKey&) const = default;
    };
    std::vector<GlobalGroupKey> global_keys;
    std::vector<CacheGroup> global_groups;
    std::vector<std::size_t> global_pool_sizes;
    std::vector<std::size_t> global_pool_bytes_per_block;
    std::vector<PoolMeta> global_pool_metas;
    std::vector<std::vector<PoolId>> group_pools;
    std::vector<bool> group_striped;
    PoolBindingTable bindings{.by_rank = std::vector<std::vector<RankGroupBinding>>(world_size)};

    // 按已排序的全局缓存组集合归并整机 L2 共享 HostDRAM 池，并按统一分片组键合并 DeviceHBM 及 HostDRAM 主池。
    std::map<std::vector<std::size_t>, PoolId> shared_dram_by_groups;
    using DomainPoolKey = std::tuple<std::size_t, std::size_t, std::size_t, std::vector<std::size_t>>;
    std::map<DomainPoolKey, PoolId> hbm_by_key;
    std::map<DomainPoolKey, PoolId> primary_dram_by_key;
    std::vector<std::vector<std::size_t>> pool_group_signatures;

    struct WorkerPoolRef {
        PoolId local_pool_id = 0;
        PoolId global_pool_id = 0;
        PoolTier tier = PoolTier::DeviceHBM;
        std::size_t bytes_per_block = 0;
        bool tp_shared = false;
        std::size_t shard_size = 1;
        bool is_primary = true;
        std::int32_t numa_node = -1;
    };
    std::vector<std::vector<WorkerPoolRef>> worker_pool_refs(world_size);

    const auto& pargs = topology.args();
    for (std::size_t dp = 0; dp < pargs.dp_size; ++dp) {
        for (std::size_t pp = 0; pp < pargs.pp_size; ++pp) {
            for (std::size_t cp = 0; cp < pargs.cp_size; ++cp) {
                const auto leader_rank = topology.rank_of(dp, pp, cp, 0);
                const auto& leader = *by_rank[leader_rank];

                // 同一 TP 组内所有 rank 必须结构一致，各本地池取组内最小可用块数。
                std::vector<std::size_t> min_blocks(leader.pools.size(), std::numeric_limits<std::size_t>::max());
                for (std::size_t tp = 0; tp < pargs.tp_size; ++tp) {
                    const auto& peer = *by_rank[topology.rank_of(dp, pp, cp, tp)];
                    if (!same_pool_structure(leader, peer)) {
                        throw std::invalid_argument(
                            "TP peers must report identical cache groups and local pool layout");
                    }
                    for (std::size_t p = 0; p < peer.pools.size(); ++p) {
                        min_blocks[p] = std::min(min_blocks[p], peer.pools[p].available_blocks);
                    }
                }

                // 将本 (dp, pp, cp) 的每个本地缓存组映射到全局 group_id。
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
                        group_striped.push_back(false);
                    }
                }

                std::vector<bool> local_has_hbm(leader.groups.size(), false);
                for (const auto& ps : leader.pools) {
                    if (ps.tier == PoolTier::DeviceHBM) {
                        for (const auto lg : ps.group_indices) local_has_hbm[lg] = true;
                    }
                }

                // DeviceHBM 与 HostDRAM 主池按 (group_dp_base, pp, cp_key, groups) 建池：
                // - cp_size > 1 的 Full 池按 cp 拆分为条带池（group_striped=true），每 CP 独立池；
                // - 跨秩分片池（如 KDA shard_size=CP*TP 或跨 DP）按分片组归并为单全局池；
                // - cp_size > 1 的非条带本地池（如 Draft SWA）跨 CP 归并为单共享池（cp_key=0）；
                // - L2 降级 HostDRAM（对应组存在 DeviceHBM 池）按全局组集合合并为整机唯一共享池。
                const std::size_t cp_tp = pargs.cp_size * pargs.tp_size;
                const std::size_t stage_ranks = pargs.dp_size * cp_tp;
                for (std::size_t p = 0; p < leader.pools.size(); ++p) {
                    const auto& pool_spec = leader.pools[p];
                    const std::size_t shard_size = pool_spec.shard_size > 0 ? pool_spec.shard_size : pargs.tp_size;
                    if (shard_size < pargs.tp_size || shard_size % pargs.tp_size != 0 ||
                        stage_ranks % shard_size != 0) {
                        throw std::invalid_argument(
                            "LocalPoolSpec shard_size must be divisible by tp_size and divide dp_size * cp_size * tp_size");
                    }
                    if (shard_size > pargs.tp_size && shard_size % cp_tp != 0) {
                        throw std::invalid_argument(
                            "cross-rank LocalPoolSpec shard_size must be divisible by cp_size * tp_size");
                    }
                    if (pool_spec.tp_shared && shard_size != pargs.tp_size) {
                        throw std::invalid_argument("tp_shared pool cannot use cross-rank shard_size");
                    }
                    bool is_primary_dram = false;
                    if (pool_spec.tier == PoolTier::HostDRAM) {
                        bool any_hbm = false;
                        bool any_dram_only = false;
                        for (const auto lg : pool_spec.group_indices) {
                            if (local_has_hbm[lg]) any_hbm = true;
                            else any_dram_only = true;
                        }
                        if (any_hbm && any_dram_only) {
                            throw std::invalid_argument(
                                "HostDRAM pool cannot mix DeviceHBM-backed and HostDRAM-primary cache groups");
                        }
                        is_primary_dram = any_dram_only;
                    }
                    const bool is_primary = pool_spec.tier == PoolTier::DeviceHBM || is_primary_dram;
                    const bool all_full = std::ranges::all_of(pool_spec.group_indices, [&](std::size_t lg) {
                        return leader.groups[lg].kind == CacheGroupKind::Full;
                    });
                    const bool is_cp_striped = pargs.cp_size > 1 && pool_spec.tier == PoolTier::DeviceHBM &&
                                               all_full && shard_size == pargs.tp_size;
                    const std::size_t dp_span = shard_size > pargs.tp_size ? (shard_size / cp_tp) : std::size_t{1};
                    const std::size_t group_dp_base = (dp / dp_span) * dp_span;
                    const std::size_t cp_key = is_cp_striped ? cp : std::size_t{0};

                    std::vector<std::size_t> global_group_sig;
                    global_group_sig.reserve(pool_spec.group_indices.size());
                    for (const auto lg : pool_spec.group_indices) global_group_sig.push_back(local_to_global[lg]);
                    std::ranges::sort(global_group_sig);

                    PoolId global_pool_id = 0;
                    if (pool_spec.tier == PoolTier::HostDRAM && !is_primary_dram) {
                        if (auto it = shared_dram_by_groups.find(global_group_sig); it != shared_dram_by_groups.end()) {
                            global_pool_id = it->second;
                            if (global_pool_metas[global_pool_id].tp_shared != pool_spec.tp_shared) {
                                throw std::invalid_argument("conflicting tp_shared setting on shared HostDRAM pool");
                            }
                            if (global_pool_metas[global_pool_id].shard_size != shard_size) {
                                throw std::invalid_argument("conflicting shard_size setting on shared HostDRAM pool");
                            }
                            if (global_pool_bytes_per_block[global_pool_id] != pool_spec.bytes_per_block) {
                                throw std::invalid_argument("conflicting bytes_per_block on shared HostDRAM pool");
                            }
                            global_pool_sizes[global_pool_id] =
                                std::min(global_pool_sizes[global_pool_id], min_blocks[p]);
                        } else {
                            global_pool_id = static_cast<PoolId>(global_pool_sizes.size());
                            global_pool_sizes.push_back(min_blocks[p]);
                            global_pool_bytes_per_block.push_back(pool_spec.bytes_per_block);
                            global_pool_metas.push_back(PoolMeta{
                                .tier = PoolTier::HostDRAM,
                                .domain_id = 0,
                                .demote_pool = std::nullopt,
                                .tp_shared = pool_spec.tp_shared,
                                .domain_count = pargs.dp_size,
                                .shard_size = shard_size,
                            });
                            pool_group_signatures.push_back(global_group_sig);
                            shared_dram_by_groups.emplace(global_group_sig, global_pool_id);
                            for (const auto gg : global_group_sig) group_pools[gg].push_back(global_pool_id);
                        }
                    } else {
                        auto& domain_map = (pool_spec.tier == PoolTier::DeviceHBM) ? hbm_by_key : primary_dram_by_key;
                        const DomainPoolKey dom_key{group_dp_base, pp, cp_key, global_group_sig};
                        if (auto it = domain_map.find(dom_key); it != domain_map.end()) {
                            global_pool_id = it->second;
                            if (global_pool_metas[global_pool_id].tp_shared != pool_spec.tp_shared ||
                                global_pool_metas[global_pool_id].shard_size != shard_size ||
                                global_pool_bytes_per_block[global_pool_id] != pool_spec.bytes_per_block) {
                                throw std::invalid_argument("conflicting layout on shared domain primary pool");
                            }
                            global_pool_sizes[global_pool_id] =
                                std::min(global_pool_sizes[global_pool_id], min_blocks[p]);
                        } else {
                            global_pool_id = static_cast<PoolId>(global_pool_sizes.size());
                            global_pool_sizes.push_back(min_blocks[p]);
                            global_pool_bytes_per_block.push_back(pool_spec.bytes_per_block);
                            global_pool_metas.push_back(PoolMeta{
                                .tier = pool_spec.tier,
                                .domain_id = group_dp_base,
                                .demote_pool = std::nullopt,
                                .tp_shared = pool_spec.tp_shared,
                                .domain_count = dp_span,
                                .shard_size = shard_size,
                                .is_host_primary = is_primary_dram,
                            });
                            pool_group_signatures.push_back(global_group_sig);
                            domain_map.emplace(dom_key, global_pool_id);
                            for (const auto lg : pool_spec.group_indices) {
                                const auto gg = local_to_global[lg];
                                group_pools[gg].push_back(global_pool_id);
                                if (is_cp_striped) group_striped[gg] = true;
                            }
                        }
                    }

                    const auto local_pool_id = pool_spec.local_pool_id;
                    const std::int32_t pool_numa = is_primary_dram ? leader.numa_node : -1;
                    for (std::size_t tp = 0; tp < pargs.tp_size; ++tp) {
                        const auto r = topology.rank_of(dp, pp, cp, tp);
                        worker_pool_refs[r].push_back(
                            {local_pool_id, global_pool_id, pool_spec.tier, pool_spec.bytes_per_block,
                             pool_spec.tp_shared, shard_size, is_primary, pool_numa});
                        for (const auto lg : pool_spec.group_indices) {
                            bindings.by_rank[r].push_back({local_to_global[lg], global_pool_id, lg, local_pool_id,
                                                           leader.groups[lg].kind, pool_spec.tier, is_cp_striped,
                                                           is_primary});
                        }
                    }
                }
            }
        }
    }

    // 自动将各 DeviceHBM 池的 demote_pool 链接到覆盖相同全局组集合的整机共享 HostDRAM 池。
    for (PoolId pid = 0; pid < global_pool_metas.size(); ++pid) {
        if (global_pool_metas[pid].tier != PoolTier::DeviceHBM) continue;
        if (const auto it = shared_dram_by_groups.find(pool_group_signatures[pid]); it != shared_dram_by_groups.end()) {
            global_pool_metas[pid].demote_pool = it->second;
        }
    }

    // 仅在同一 DP 域内的 DeviceHBM 池间跨 PP/CP 对齐最小块数，绝不误将大 HostDRAM 池压缩为 HBM 块数。
    for (std::size_t dp = 0; dp < pargs.dp_size; ++dp) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& pools : group_pools) {
                std::size_t aligned = std::numeric_limits<std::size_t>::max();
                for (const PoolId pool : pools) {
                    const auto& meta = global_pool_metas[pool];
                    if (meta.tier == PoolTier::DeviceHBM && meta.covers_domain(dp)) {
                        aligned = std::min(aligned, global_pool_sizes[pool]);
                    }
                }
                if (aligned == std::numeric_limits<std::size_t>::max()) continue;
                for (const PoolId pool : pools) {
                    const auto& meta = global_pool_metas[pool];
                    if (meta.tier == PoolTier::DeviceHBM && meta.covers_domain(dp) &&
                        global_pool_sizes[pool] > aligned) {
                        global_pool_sizes[pool] = aligned;
                        changed = true;
                    }
                }
            }
        }
    }

    // 按 (global_pool_id, pp_rank, tp_shared ? 0 : stage_idx % shard_size) 规划跨进程共享内存段。
    using SharedRegionKey = std::tuple<PoolId, std::size_t, std::size_t>;
    std::map<SharedRegionKey, std::size_t> region_by_key;
    std::vector<SharedRegionSpec> shared_regions;

    std::vector<KVInitPlan> worker_plans(world_size);
    for (std::size_t r = 0; r < world_size; ++r) {
        const auto coord = topology.coord_of(r);
        worker_plans[r].rank = r;
        worker_plans[r].cache_namespace = cache_namespace;
        worker_plans[r].page_size = page_size;
        worker_plans[r].pools.reserve(worker_pool_refs[r].size());
        for (const auto& ref : worker_pool_refs[r]) {
            const auto num_blocks = global_pool_sizes[ref.global_pool_id];
            std::int32_t shm_fd_index = -1;
            if (ref.tier == PoolTier::HostDRAM && ref.bytes_per_block > 0) {
                // HostDRAM 主池预留 0 号 padding sink（page_offset=1）；L2 降级 HostDRAM 池 page_offset=0。
                const std::size_t total_slots = ref.is_primary ? (num_blocks + 1) : num_blocks;
                if (total_slots > std::numeric_limits<std::size_t>::max() / ref.bytes_per_block) {
                    throw std::overflow_error("HostDRAM shared region byte size overflow");
                }
                const std::size_t stage_idx =
                    (coord.dp_rank * pargs.cp_size + coord.cp_rank) * pargs.tp_size + coord.tp_rank;
                const SharedRegionKey key{ref.global_pool_id, coord.pp_rank,
                                          ref.tp_shared ? std::size_t{0} : (stage_idx % ref.shard_size)};
                auto [it, inserted] = region_by_key.emplace(key, shared_regions.size());
                if (inserted) {
                    shared_regions.push_back({it->second, total_slots * ref.bytes_per_block, ref.numa_node});
                }
                shm_fd_index = static_cast<std::int32_t>(worker_plans[r].shm_region_ids.size());
                worker_plans[r].shm_region_ids.push_back(it->second);
            }
            worker_plans[r].pools.push_back(
                {ref.local_pool_id, num_blocks, ref.tier, ref.bytes_per_block, shm_fd_index});
        }
    }

    // 预先校验构造出的映射与池元数据合法，确保交回 KVManager 时无结构错误。
    (void)detail::KVPoolMap::build(global_groups.size(), global_pool_sizes.size(), group_pools, global_pool_metas,
                                   group_striped);

    std::vector<CacheGroupSpec> group_specs;
    group_specs.reserve(global_keys.size());
    for (const auto& key : global_keys) group_specs.push_back(key.spec);

    KVLayout kv_layout{.page_size = page_size,
                       .cache_namespace = std::move(cache_namespace),
                       .groups = std::move(global_groups),
                       .pool_sizes = std::move(global_pool_sizes),
                       .group_pools = std::move(group_pools),
                       .group_striped = std::move(group_striped),
                       .pool_metas = std::move(global_pool_metas)};
    return {std::move(kv_layout), std::move(worker_plans), std::move(bindings), std::move(shared_regions),
            std::move(group_specs)};
}

}  // namespace laoyao::infer
