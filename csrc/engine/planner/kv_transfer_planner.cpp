#include "engine/planner/kv_transfer_planner.h"

#include "kv_manager/kv_lease/migration_lease.h"
#include "kv_manager/kv_manager.h"

#include <stdexcept>
#include <utility>

namespace laoyao::infer {
namespace {

PhysicalPage resolve_src_page(std::span<const PhysicalPage> src_pages, const PhysicalPage& dst, std::size_t dst_idx,
                              std::size_t dst_count, std::span<const PoolMeta> metas) {
    if (src_pages.size() == dst_count) return src_pages[dst_idx];
    // Demote 多源折叠至单共享 DRAM：匹配 demote_pool == dst.pool_id 的首条源页。
    for (const auto& src : src_pages) {
        if (src.pool_id < metas.size() && metas[src.pool_id].demote_pool == dst.pool_id) return src;
    }
    // Promote 单共享 DRAM 扇出至多目标 HBM：匹配 dst.demote_pool == src.pool_id 的源页。
    if (dst.pool_id < metas.size() && metas[dst.pool_id].demote_pool) {
        for (const auto& src : src_pages) {
            if (src.pool_id == *metas[dst.pool_id].demote_pool) return src;
        }
    }
    throw std::logic_error("MigrationLease dst page has no matching src pool via demote_pool");
}

}  // namespace

KvTransferPlanner::KvTransferPlanner(PoolBindingTable bindings) : bindings_(std::move(bindings)) {}

void KvTransferPlanner::plan_step(StepPlanDraft& draft) {
    if (draft.migrations.empty()) return;
    if (!draft.topology || !draft.kv_manager) {
        throw std::invalid_argument("StepPlanDraft requires non-null ParallelTopology and KVManager");
    }

    const auto metas = draft.kv_manager->pool_metas();
    for (const auto& lease : draft.migrations) {
        if (!lease) throw std::invalid_argument("MigrationLease in StepPlanDraft must not be null");
        const auto src_pages = lease->src_pages();
        const auto dst_pages = lease->dst_pages();
        if (src_pages.empty() || dst_pages.empty()) {
            throw std::logic_error("MigrationLease must have non-empty src_pages and dst_pages");
        }

        // 1 对 1 / 分片 N 对 N 按位配对；tp_shared 多源折叠时每个 dst 匹配首条 demote_pool 对应的 src。
        for (std::size_t i = 0; i < dst_pages.size(); ++i) {
            const auto& dst = dst_pages[i];
            if (dst.pool_id >= metas.size()) throw std::out_of_range("MigrationLease dst pool_id out of range");
            const auto src = resolve_src_page(src_pages, dst, i, dst_pages.size(), metas);
            const auto& pargs = draft.topology->args();
            const bool single_writer_dst =
                metas[dst.pool_id].tier == PoolTier::HostDRAM && metas[dst.pool_id].tp_shared;
            const bool check_cp0_owner =
                pargs.cp_size > 1 && metas[src.pool_id].shard_size == pargs.tp_size &&
                metas[dst.pool_id].shard_size == pargs.tp_size;

            bool dispatched = false;
            for (auto& rank_draft : draft.ranks) {
                const auto src_local = bindings_.find_local_pool(rank_draft.rank, src.pool_id);
                const auto dst_local = bindings_.find_local_pool(rank_draft.rank, dst.pool_id);
                if (!src_local || !dst_local) continue;
                const auto coord = draft.topology->coord_of(rank_draft.rank);
                if (single_writer_dst && coord.tp_rank != 0) continue;
                if (check_cp0_owner && coord.cp_rank != 0) {
                    const auto cp0 = draft.topology->rank_of(coord.dp_rank, coord.pp_rank, 0, coord.tp_rank);
                    if (bindings_.find_local_pool(cp0, src.pool_id) && bindings_.find_local_pool(cp0, dst.pool_id)) {
                        continue;
                    }
                }
                rank_draft.transfers.push_back(
                    {lease->migration_id(), *src_local, src.page_id, *dst_local, dst.page_id});
                dispatched = true;
            }
            if (!dispatched) {
                throw std::logic_error("MigrationLease pair has no rank holding both src and dst pools");
            }
        }
    }
}

}  // namespace laoyao::infer
