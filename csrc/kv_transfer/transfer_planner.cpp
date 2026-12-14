#include "kv_transfer/transfer_planner.h"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace laoyao::infer {
namespace {

using CoordKey = std::pair<std::size_t, std::size_t>;  // (pp, shard_rank)

std::size_t effective_shard_size(const PeerTransportInfo& info, const PoolRegionInfo& region) {
    return region.shard_size > 0 ? region.shard_size : info.tp_size;
}

std::size_t effective_shard_rank(const PoolRegionInfo& region) {
    return region.shard_size > 0 ? region.shard_rank : region.tp_rank;
}

// 按 (pp, shard_rank) 收集指定全局池的物理区段；共享 HostDRAM 或跨 CP 合并池（如 Draft SWA）自动去重并保留最小 cp_rank。
std::map<CoordKey, const PoolRegionInfo*> collect_pool_regions(const PeerTransportInfo& info, PoolId global_pool_id) {
    std::map<CoordKey, const PoolRegionInfo*> by_coord;
    for (const auto& region : info.pools) {
        if (region.global_pool_id != global_pool_id) continue;
        const CoordKey key{region.pp_rank, effective_shard_rank(region)};
        auto [it, inserted] = by_coord.emplace(key, &region);
        if (!inserted) {
            if (region.tier == PoolTier::HostDRAM || (info.cp_size > 1 && region.cp_rank != it->second->cp_rank)) {
                if (std::tie(region.cp_rank, region.tp_rank, region.dp_rank) <
                    std::tie(it->second->cp_rank, it->second->tp_rank, it->second->dp_rank)) {
                    it->second = &region;
                }
            } else {
                throw std::invalid_argument(
                    "duplicate non-shared PoolRegionInfo for same (global_pool_id, pp, cp, shard)");
            }
        }
    }
    return by_coord;
}

}  // namespace

PeerTransportInfo build_peer_transport_info(
    std::string instance_id, const ParallelTopology& topology, const KVManager& kv_manager,
    const PoolBindingTable& bindings, std::span<const KVInitPlan> worker_plans,
    std::span<const CacheGroupSpec> group_specs, std::string transport_endpoint,
    TransferDirection preferred_direction,
    std::span<const std::optional<WorkerTransferMeta>> worker_transfer_metas) {
    const auto world_size = topology.world_size();
    if (bindings.by_rank.size() != world_size || worker_plans.size() != world_size) {
        throw std::invalid_argument("bindings and worker_plans size must match topology world_size");
    }
    if (group_specs.size() != kv_manager.groups().size()) {
        throw std::invalid_argument("group_specs size must match KVManager group count");
    }
    if (!worker_transfer_metas.empty() && worker_transfer_metas.size() != world_size) {
        throw std::invalid_argument("worker_transfer_metas size must match topology world_size");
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

        const WorkerTransferMeta* wtm =
            (!worker_transfer_metas.empty() && worker_transfer_metas[r]) ? &*worker_transfer_metas[r] : nullptr;
        std::unordered_map<PoolId, const RegisteredPoolInfo*> reg_by_local;
        std::string rank_endpoint = transport_endpoint;
        if (wtm) {
            if (!wtm->agent_name.empty()) {
                rank_endpoint = wtm->agent_name;
                info.agent_metadatas.push_back({wtm->agent_name, wtm->agent_metadata});
            }
            for (const auto& rp : wtm->pools) reg_by_local.emplace(rp.local_pool_id, &rp);
        }

        std::set<std::pair<PoolId, PoolId>> seen;
        for (const auto& binding : bindings.by_rank[r]) {
            if (!seen.emplace(binding.global_pool_id, binding.local_pool_id).second) continue;
            const auto it = alloc_by_local.find(binding.local_pool_id);
            if (it == alloc_by_local.end()) {
                throw std::invalid_argument("missing LocalPoolAllocation for PoolBindingTable entry");
            }
            const auto& alloc = *it->second;
            const auto* pm = binding.global_pool_id < pool_metas.size() ? &pool_metas[binding.global_pool_id] : nullptr;
            const bool tp_shared = pm != nullptr ? pm->tp_shared : false;
            const std::size_t shard_size =
                (pm != nullptr && pm->shard_size > 0) ? pm->shard_size : topology.args().tp_size;
            const std::size_t stage_idx =
                (coord.dp_rank * topology.args().cp_size + coord.cp_rank) * topology.args().tp_size + coord.tp_rank;
            // 共享 HostDRAM + tp_shared=true 全 TP 仅持唯一物理缓冲区，归并至 shard_rank=0 避免重复 RDMA。
            const std::size_t shard_rank = (binding.tier == PoolTier::HostDRAM && tp_shared)
                                               ? std::size_t{0}
                                               : (tp_shared ? coord.tp_rank : (stage_idx % shard_size));
            PoolRegionInfo region{
                .rank = r,
                .dp_rank = coord.dp_rank,
                .pp_rank = coord.pp_rank,
                .cp_rank = coord.cp_rank,
                .tp_rank = coord.tp_rank,
                .shard_rank = shard_rank,
                .shard_size = shard_size,
                .global_pool_id = binding.global_pool_id,
                .local_pool_id = binding.local_pool_id,
                .tier = binding.tier,
                .tp_shared = tp_shared,
                .bytes_per_block = alloc.bytes_per_block,
                .num_blocks = alloc.num_blocks,
                .transport_endpoint = rank_endpoint,
            };
            if (const auto rit = reg_by_local.find(binding.local_pool_id); rit != reg_by_local.end()) {
                const auto& rp = *rit->second;
                region.num_layers = rp.num_layers;
                region.page_bytes_per_layer = rp.page_bytes_per_layer;
                region.page_offset = rp.page_offset;
                region.layer_stride_bytes = rp.layer_stride_bytes;
                region.device_id = rp.device_id;
                region.base_addr = rp.base_addr;
                region.rkey = rp.rkey;
            }
            info.pools.push_back(std::move(region));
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
    const bool cp_ok = src.cp_size == dst.cp_size || src.cp_size == 1 || dst.cp_size == 1;
    if (src.pp_size != dst.pp_size || !cp_ok) {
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
        const std::size_t src_shard_size = effective_shard_size(src, *src_sample);
        const std::size_t dst_shard_size = effective_shard_size(dst, *dst_sample);
        if (!src_sample->tp_shared && src_shard_size != dst_shard_size) {
            throw std::invalid_argument("hetero-shard transfer is only supported for tp_shared pools");
        }

        const auto block_bytes = src_sample->bytes_per_block;
        const bool src_single_dram = src_sample->tier == PoolTier::HostDRAM && src_sample->tp_shared;
        for (const auto& [dst_coord, dst_region] : dst_regions) {
            const auto [pp, dst_shard] = dst_coord;
            const auto src_shard =
                src_single_dram ? std::size_t{0} : (src_sample->tp_shared ? (dst_shard % src_shard_size) : dst_shard);
            const auto sit = src_regions.find(CoordKey{pp, src_shard});
            if (sit == src_regions.end()) {
                throw std::invalid_argument("missing matching source rank region for (pp, shard)");
            }
            const auto* src_region = sit->second;
            if (pair.src_page_id >= src_region->num_blocks || pair.dst_page_id >= dst_region->num_blocks) {
                throw std::out_of_range("page_id exceeds pool num_blocks in TransferPlanner");
            }
            auto make_op = [&](std::size_t src_off, std::size_t dst_off, std::size_t bytes) {
                return RemoteCopyOp{
                    .direction = direction,
                    .src_endpoint = src_region->transport_endpoint,
                    .src_rank = src_region->rank,
                    .src_local_pool_id = src_region->local_pool_id,
                    .src_tier = src_region->tier,
                    .src_device_id = src_region->device_id,
                    .src_base_addr = src_region->base_addr,
                    .src_rkey = src_region->rkey,
                    .src_offset = src_off,
                    .dst_endpoint = dst_region->transport_endpoint,
                    .dst_rank = dst_region->rank,
                    .dst_local_pool_id = dst_region->local_pool_id,
                    .dst_tier = dst_region->tier,
                    .dst_device_id = dst_region->device_id,
                    .dst_base_addr = dst_region->base_addr,
                    .dst_rkey = dst_region->rkey,
                    .dst_offset = dst_off,
                    .num_bytes = bytes,
                };
            };
            const bool layer_first = src_region->num_layers > 0 || dst_region->num_layers > 0;
            if (!layer_first) {
                ops.push_back(make_op(pair.src_page_id * block_bytes, pair.dst_page_id * block_bytes, block_bytes));
            } else {
                if (src_region->num_layers == 0 || src_region->num_layers != dst_region->num_layers ||
                    src_region->page_bytes_per_layer == 0 ||
                    src_region->page_bytes_per_layer != dst_region->page_bytes_per_layer ||
                    src_region->layer_stride_bytes == 0 || dst_region->layer_stride_bytes == 0) {
                    throw std::invalid_argument("incompatible Layer-First geometry between transfer pools");
                }
                const auto pbytes = src_region->page_bytes_per_layer;
                for (std::size_t l = 0; l < src_region->num_layers; ++l) {
                    const auto src_off =
                        l * src_region->layer_stride_bytes + (pair.src_page_id + src_region->page_offset) * pbytes;
                    const auto dst_off =
                        l * dst_region->layer_stride_bytes + (pair.dst_page_id + dst_region->page_offset) * pbytes;
                    ops.push_back(make_op(src_off, dst_off, pbytes));
                }
            }
        }
    }

    // 合并同对 (src_pool, dst_pool) 下地址连续的相邻切片，减少 RDMA descriptor 数。
    if (ops.size() > 1) {
        std::ranges::sort(ops, [](const RemoteCopyOp& a, const RemoteCopyOp& b) {
            return std::tie(a.src_endpoint, a.src_rank, a.src_local_pool_id, a.dst_endpoint, a.dst_rank,
                            a.dst_local_pool_id, a.src_offset, a.dst_offset) <
                   std::tie(b.src_endpoint, b.src_rank, b.src_local_pool_id, b.dst_endpoint, b.dst_rank,
                            b.dst_local_pool_id, b.src_offset, b.dst_offset);
        });
        std::vector<RemoteCopyOp> merged;
        merged.reserve(ops.size());
        for (auto& op : ops) {
            if (!merged.empty()) {
                auto& prev = merged.back();
                const bool same_endpoints = prev.direction == op.direction && prev.src_endpoint == op.src_endpoint &&
                                            prev.src_rank == op.src_rank &&
                                            prev.src_local_pool_id == op.src_local_pool_id &&
                                            prev.src_tier == op.src_tier && prev.src_device_id == op.src_device_id &&
                                            prev.src_base_addr == op.src_base_addr &&
                                            prev.dst_endpoint == op.dst_endpoint && prev.dst_rank == op.dst_rank &&
                                            prev.dst_local_pool_id == op.dst_local_pool_id &&
                                            prev.dst_tier == op.dst_tier && prev.dst_device_id == op.dst_device_id &&
                                            prev.dst_base_addr == op.dst_base_addr;
                if (same_endpoints && prev.src_offset + prev.num_bytes == op.src_offset &&
                    prev.dst_offset + prev.num_bytes == op.dst_offset) {
                    prev.num_bytes += op.num_bytes;
                    continue;
                }
            }
            merged.push_back(std::move(op));
        }
        ops = std::move(merged);
    }

    return ops;
}

}  // namespace laoyao::infer
