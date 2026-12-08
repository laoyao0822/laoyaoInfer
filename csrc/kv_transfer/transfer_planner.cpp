#include "kv_transfer/transfer_planner.h"

#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace laoyao::infer {
namespace {

using CoordKey = std::tuple<std::size_t, std::size_t, std::size_t>;  // (pp, cp, tp)

// 按 (pp, cp, tp) 收集指定全局池的物理区段；HostDRAM 多 DP 共享同一段，自动按 (pp, cp, tp) 去重。
std::map<CoordKey, const PoolRegionInfo*> collect_pool_regions(const PeerTransportInfo& info, PoolId global_pool_id) {
    std::map<CoordKey, const PoolRegionInfo*> by_coord;
    for (const auto& region : info.pools) {
        if (region.global_pool_id != global_pool_id) continue;
        const CoordKey key{region.pp_rank, region.cp_rank, region.tp_rank};
        auto [it, inserted] = by_coord.emplace(key, &region);
        if (!inserted && region.tier != PoolTier::HostDRAM) {
            throw std::invalid_argument("duplicate non-shared PoolRegionInfo for same (global_pool_id, pp, cp, tp)");
        }
    }
    return by_coord;
}

}  // namespace

PeerTransportInfo build_peer_transport_info(
    std::string instance_id, const ParallelTopology& topology, const KVManager& kv_manager,
    const PoolBindingTable& bindings, std::span<const KVInitPlan> worker_plans,
    std::span<const CacheGroupSpec> group_specs, std::string transport_endpoint,
    TransferDirection preferred_direction) {
    const auto world_size = topology.world_size();
    if (bindings.by_rank.size() != world_size || worker_plans.size() != world_size) {
        throw std::invalid_argument("bindings and worker_plans size must match topology world_size");
    }
    if (group_specs.size() != kv_manager.groups().size()) {
        throw std::invalid_argument("group_specs size must match KVManager group count");
    }

    PeerTransportInfo info;
    info.instance_id = std::move(instance_id);
    info.cache_namespace = kv_manager.cache_namespace();
    info.page_size = kv_manager.page_size();
    info.dp_size = topology.args().dp_size;
    info.tp_size = topology.args().tp_size;
    info.pp_size = topology.args().pp_size;
    info.cp_size = topology.args().cp_size;
    info.preferred_direction = preferred_direction;
    info.groups.assign(group_specs.begin(), group_specs.end());

    const auto pool_metas = kv_manager.pool_metas();
    for (std::size_t r = 0; r < world_size; ++r) {
        const auto coord = topology.coord_of(r);
        std::unordered_map<PoolId, const LocalPoolAllocation*> alloc_by_local;
        for (const auto& alloc : worker_plans[r].pools) {
            alloc_by_local.emplace(alloc.local_pool_id, &alloc);
        }
        std::set<std::pair<PoolId, PoolId>> seen;
        for (const auto& binding : bindings.by_rank[r]) {
            if (!seen.emplace(binding.global_pool_id, binding.local_pool_id).second) continue;
            const auto it = alloc_by_local.find(binding.local_pool_id);
            if (it == alloc_by_local.end()) {
                throw std::invalid_argument("missing LocalPoolAllocation for PoolBindingTable entry");
            }
            const auto& alloc = *it->second;
            const bool tp_shared =
                binding.global_pool_id < pool_metas.size() ? pool_metas[binding.global_pool_id].tp_shared : false;
            info.pools.push_back(PoolRegionInfo{
                .rank = r,
                .dp_rank = coord.dp_rank,
                .pp_rank = coord.pp_rank,
                .cp_rank = coord.cp_rank,
                .tp_rank = coord.tp_rank,
                .global_pool_id = binding.global_pool_id,
                .local_pool_id = binding.local_pool_id,
                .tier = binding.tier,
                .tp_shared = tp_shared,
                .bytes_per_block = alloc.bytes_per_block,
                .num_blocks = alloc.num_blocks,
                .base_addr = 0,
                .rkey = 0,
                .transport_endpoint = transport_endpoint,
            });
        }
    }
    return info;
}

void TransferPlanner::validate_compatible(const PeerTransportInfo& src, const PeerTransportInfo& dst) {
    if (src.page_size == 0 || src.page_size != dst.page_size) {
        throw std::invalid_argument("incompatible page_size between transfer peers");
    }
    if (src.cache_namespace != dst.cache_namespace) {
        throw std::invalid_argument("incompatible cache_namespace between transfer peers");
    }
    if (src.pp_size != dst.pp_size || src.cp_size != dst.cp_size) {
        throw std::invalid_argument("incompatible PP/CP topology between transfer peers");
    }
    if (src.groups != dst.groups) {
        throw std::invalid_argument("incompatible CacheGroup layout between transfer peers");
    }
}

std::vector<RemoteCopyOp> TransferPlanner::plan(const PeerTransportInfo& src, const PeerTransportInfo& dst,
                                                std::span<const PageCopyPair> pairs, TransferDirection direction) {
    validate_compatible(src, dst);
    if (pairs.empty()) return {};

    std::unordered_map<PoolId, std::map<CoordKey, const PoolRegionInfo*>> src_cache;
    std::unordered_map<PoolId, std::map<CoordKey, const PoolRegionInfo*>> dst_cache;

    auto lookup_regions = [](const PeerTransportInfo& info, PoolId pool_id,
                             std::unordered_map<PoolId, std::map<CoordKey, const PoolRegionInfo*>>& cache)
        -> const std::map<CoordKey, const PoolRegionInfo*>& {
        auto [it, inserted] = cache.try_emplace(pool_id);
        if (inserted) it->second = collect_pool_regions(info, pool_id);
        if (it->second.empty()) {
            throw std::invalid_argument("global_pool_id not found in PeerTransportInfo");
        }
        return it->second;
    };

    std::vector<RemoteCopyOp> ops;
    ops.reserve(pairs.size() * dst.tp_size);

    for (const auto& pair : pairs) {
        const auto& src_regions = lookup_regions(src, pair.src_global_pool_id, src_cache);
        const auto& dst_regions = lookup_regions(dst, pair.dst_global_pool_id, dst_cache);

        const auto* src_sample = src_regions.begin()->second;
        const auto* dst_sample = dst_regions.begin()->second;
        if (src_sample->tp_shared != dst_sample->tp_shared) {
            throw std::invalid_argument("mismatched tp_shared flag between source and destination pools");
        }
        if (src_sample->bytes_per_block == 0 || src_sample->bytes_per_block != dst_sample->bytes_per_block) {
            throw std::invalid_argument("incompatible or zero bytes_per_block between source and destination pools");
        }
        if (!src_sample->tp_shared && src.tp_size != dst.tp_size) {
            throw std::invalid_argument("hetero-TP transfer is only supported for tp_shared pools");
        }

        const auto block_bytes = src_sample->bytes_per_block;
        for (const auto& [dst_coord, dst_region] : dst_regions) {
            const auto [pp, cp, dst_tp] = dst_coord;
            const auto src_tp = src_sample->tp_shared ? (dst_tp % src.tp_size) : dst_tp;
            const auto sit = src_regions.find(CoordKey{pp, cp, src_tp});
            if (sit == src_regions.end()) {
                throw std::invalid_argument("missing matching source rank region for (pp, cp, tp)");
            }
            const auto* src_region = sit->second;
            if (pair.src_page_id >= src_region->num_blocks || pair.dst_page_id >= dst_region->num_blocks) {
                throw std::out_of_range("page_id exceeds pool num_blocks in TransferPlanner");
            }
            ops.push_back(RemoteCopyOp{
                .direction = direction,
                .src_endpoint = src_region->transport_endpoint,
                .src_rank = src_region->rank,
                .src_local_pool_id = src_region->local_pool_id,
                .src_base_addr = src_region->base_addr,
                .src_rkey = src_region->rkey,
                .src_offset = pair.src_page_id * block_bytes,
                .dst_endpoint = dst_region->transport_endpoint,
                .dst_rank = dst_region->rank,
                .dst_local_pool_id = dst_region->local_pool_id,
                .dst_base_addr = dst_region->base_addr,
                .dst_rkey = dst_region->rkey,
                .dst_offset = pair.dst_page_id * block_bytes,
                .num_bytes = block_bytes,
            });
        }
    }

    return ops;
}

}  // namespace laoyao::infer
