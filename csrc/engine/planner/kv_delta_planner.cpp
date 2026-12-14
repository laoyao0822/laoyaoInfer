#include "engine/planner/kv_delta_planner.h"

#include "kv_manager/kv_manager.h"
#include "kv_manager/request_kv.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace laoyao::infer {
namespace {

std::optional<PageId> find_pool_page(std::span<const PhysicalPage> pages, PoolId pool_id) {
    for (const auto& page : pages) {
        if (page.pool_id == pool_id) return page.page_id;
    }
    return std::nullopt;
}

std::vector<PageId> collect_slot_pages(const GroupKV& group_kv, PoolId pool_id, std::size_t begin, std::size_t end,
                                       bool allow_missing = false) {
    std::vector<PageId> pages;
    if (end <= begin) return pages;
    pages.reserve(end - begin);
    for (std::size_t idx = begin; idx < end; ++idx) {
        const auto slot_pages = group_kv.slot(idx);
        if (slot_pages.empty()) continue;
        const auto page = find_pool_page(slot_pages, pool_id);
        if (!page) {
            if (allow_missing) continue;
            throw std::logic_error("missing physical page for bound global_pool_id");
        }
        pages.push_back(*page);
    }
    return pages;
}

}  // namespace

KvDeltaPlanner::KvDeltaPlanner(PoolBindingTable bindings)
    : bindings_(std::move(bindings)), cursors_(bindings_.by_rank.size()) {}

void KvDeltaPlanner::on_finish(std::span<const std::string> finished_ids) { erase(finished_ids); }

void KvDeltaPlanner::plan_step(StepPlanDraft& draft) {
    // 先完成跨 rank 只读校验并缓存指针，避免重复查找及中途抛异常破坏前序 rank 游标。
    std::vector<const RequestKV*> resolved;
    for (const auto& rank_draft : draft.ranks) {
        if (rank_draft.requests.empty()) continue;
        if (rank_draft.rank >= cursors_.size()) throw std::out_of_range("rank out of range in StepPlanDraft");
        if (!draft.kv_manager) throw std::invalid_argument("StepPlanDraft requires non-null KVManager");
        for (const auto& req : rank_draft.requests) {
            const auto* kv = draft.kv_manager->find_request(req.request_id);
            if (!kv) throw std::out_of_range("request not found in KVManager: " + req.request_id);
            resolved.push_back(kv);
        }
    }

    std::size_t idx = 0;
    for (auto& rank_draft : draft.ranks) {
        for (auto& req : rank_draft.requests) {
            req.is_new = !is_tracked(rank_draft.rank, req.request_id);
            req.slots = diff(rank_draft.rank, req.request_id, *resolved[idx++], req.begin, req.end);
        }
    }
}

bool KvDeltaPlanner::is_tracked(std::size_t rank, const std::string& request_id) const {
    return cursors_.at(rank).contains(request_id);
}

std::size_t KvDeltaPlanner::tracked_request_count(std::size_t rank) const { return cursors_.at(rank).size(); }

void KvDeltaPlanner::erase(std::span<const std::string> finished_ids) {
    for (auto& rank_cursors : cursors_) {
        for (const auto& id : finished_ids) rank_cursors.erase(id);
    }
}

std::optional<GroupSlotDelta> KvDeltaPlanner::diff_group(const RankGroupBinding& binding, const GroupKV& group_kv,
                                                         GroupCursor& cursor, bool is_new, std::size_t step_begin,
                                                         std::size_t step_end) {
    const auto base = group_kv.slot_base();
    const auto end = base + group_kv.slot_count();

    switch (binding.kind) {
    case CacheGroupKind::Full: {
        const auto start = is_new ? base : std::max(base, cursor.synced_end);
        auto pages = collect_slot_pages(group_kv, binding.global_pool_id, start, end, binding.striped);
        cursor = {base, end, std::nullopt, std::nullopt};
        if (pages.empty()) return std::nullopt;
        return GroupSlotDelta{binding.local_group_id, binding.local_pool_id, FullSlotDelta{std::move(pages)}};
    }
    case CacheGroupKind::Swa: {
        const auto start = is_new ? base : std::max(base, cursor.synced_end);
        auto pages = collect_slot_pages(group_kv, binding.global_pool_id, start, end);
        const bool base_changed = !is_new && base != cursor.synced_base;
        cursor = {base, end, std::nullopt, std::nullopt};
        if (pages.empty() && !base_changed) return std::nullopt;
        return GroupSlotDelta{binding.local_group_id, binding.local_pool_id, SwaSlotDelta{base, std::move(pages)}};
    }
    case CacheGroupKind::LinearState: {
        const auto working = collect_slot_pages(group_kv, binding.global_pool_id, 0, group_kv.slot_count());
        // restore_from 仅作用于起点恰好等于 restore_end 的那一步（双步重叠时，后续步虽尚未 confirm 但必须改读新 working_slot）。
        const bool use_restore = step_end == 0 || step_begin == group_kv.restore_end();
        const auto restore =
            use_restore ? find_pool_page(group_kv.restore_from(), binding.global_pool_id) : std::nullopt;
        const std::optional<PageId> cur_working =
            !working.empty() ? std::optional<PageId>{working[0]} : std::nullopt;
        const std::optional<PageId> new_working =
            (cur_working && (is_new || cur_working != cursor.synced_working)) ? cur_working : std::nullopt;
        const bool set_restore = restore.has_value() && (is_new || restore != cursor.synced_restore_from);
        const bool clear_restore = !is_new && !restore.has_value() && cursor.synced_restore_from.has_value();

        std::size_t checkpoint_pos = 0;
        std::optional<PageId> checkpoint_slot;
        if (step_end > step_begin) {
            if (const auto exp = group_kv.step_export(step_begin, step_end);
                exp.checkpoint_pos > 0 && !exp.pages.empty() &&
                (is_new || exp.checkpoint_pos != cursor.synced_ckpt_pos)) {
                checkpoint_slot = find_pool_page(exp.pages, binding.global_pool_id);
                if (!checkpoint_slot) {
                    throw std::logic_error("missing checkpoint physical page for bound global_pool_id");
                }
                checkpoint_pos = exp.checkpoint_pos;
            }
        }

        const auto next_ckpt_pos = checkpoint_pos > 0 ? checkpoint_pos : cursor.synced_ckpt_pos;
        cursor = {0, working.size(), cur_working, restore, next_ckpt_pos};
        if (!new_working && !set_restore && !clear_restore && checkpoint_pos == 0) return std::nullopt;
        return GroupSlotDelta{binding.local_group_id, binding.local_pool_id,
                              LinearStateDelta{new_working, set_restore ? restore : std::nullopt, clear_restore,
                                               checkpoint_pos, checkpoint_slot}};
    }
    }
    throw std::logic_error("unhandled CacheGroupKind");
}

std::vector<GroupSlotDelta> KvDeltaPlanner::diff(std::size_t rank, const std::string& request_id, const RequestKV& kv,
                                                 std::size_t step_begin, std::size_t step_end) {
    const auto& rank_bindings = bindings_.by_rank.at(rank);
    auto& rank_cursors = cursors_.at(rank);
    auto it = rank_cursors.find(request_id);
    const bool is_new = it == rank_cursors.end();
    if (!is_new && it->second.synced_version == kv.version && !it->second.needs_step_check) {
        return {};
    }

    // 在临时副本上计算游标，确保越界或缺失页抛异常时不破坏已有游标状态。
    std::vector<GroupCursor> next_cursors =
        is_new ? std::vector<GroupCursor>(rank_bindings.size()) : it->second.groups;
    std::vector<GroupSlotDelta> deltas;
    deltas.reserve(rank_bindings.size());
    bool needs_step_check = false;
    for (std::size_t b = 0; b < rank_bindings.size(); ++b) {
        const auto& binding = rank_bindings[b];
        if (!binding.is_primary) continue;
        const auto& group_kv = kv.groups.at(binding.global_group_id);
        if (auto delta = diff_group(binding, group_kv, next_cursors[b], is_new, step_begin, step_end)) {
            deltas.push_back(std::move(*delta));
        }
        if (binding.kind == CacheGroupKind::LinearState &&
            (!group_kv.restore_from().empty() || group_kv.has_pending_step_export())) {
            needs_step_check = true;
        }
    }
    if (is_new) {
        rank_cursors.emplace(request_id, RequestCursor{kv.version, needs_step_check, std::move(next_cursors)});
    } else {
        it->second.synced_version = kv.version;
        it->second.needs_step_check = needs_step_check;
        it->second.groups = std::move(next_cursors);
    }
    return deltas;
}

}  // namespace laoyao::infer
