#include "engine/planner/step_plan_pipeline.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace laoyao::infer {

StepPlanPipeline::StepPlanPipeline(ParallelTopology topology, std::vector<std::unique_ptr<StepPlanner>> planners)
    : topology_(topology), planners_(std::move(planners)) {
    for (const auto& planner : planners_) {
        if (!planner) throw std::invalid_argument("StepPlanner in StepPlanPipeline must not be null");
    }
    std::ranges::stable_sort(planners_, [](const auto& a, const auto& b) {
        return static_cast<std::uint8_t>(a->phase()) < static_cast<std::uint8_t>(b->phase());
    });
}

std::vector<std::string> StepPlanPipeline::retire_finished(std::span<const std::string> primary,
                                                           std::span<const std::string> extra) {
    std::vector<std::string> ids;
    ids.reserve(primary.size() + extra.size());
    ids.insert(ids.end(), primary.begin(), primary.end());
    ids.insert(ids.end(), extra.begin(), extra.end());
    std::ranges::sort(ids);
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (!ids.empty()) {
        for (auto& planner : planners_) planner->on_finish(ids);
    }
    return ids;
}

StepPlanDraft StepPlanPipeline::make_draft(std::uint64_t step_id, ExecutionKind kind,
                                           const std::vector<std::string>& finished,
                                           const KVManager* kv_manager) const {
    const auto world_size = topology_.world_size();
    StepPlanDraft draft{step_id, &topology_, kv_manager, {}, std::vector<RankPlanDraft>(world_size)};
    for (std::size_t r = 0; r < world_size; ++r) {
        draft.ranks[r].rank = r;
        draft.ranks[r].kind = kind;
        draft.ranks[r].emit = true;
        draft.ranks[r].finished_request_ids = finished;
    }
    return draft;
}

std::vector<ExecutionPlan> StepPlanPipeline::freeze(StepPlanDraft&& draft) {
    std::vector<ExecutionPlan> plans;
    plans.reserve(draft.ranks.size());
    for (auto& rank_draft : draft.ranks) {
        const bool has_work = !rank_draft.requests.empty() || !rank_draft.finished_request_ids.empty() ||
                              !rank_draft.transfers.empty();
        if (!rank_draft.emit && !has_work) continue;
        const auto frozen_kind =
            (!rank_draft.emit && rank_draft.requests.empty() && rank_draft.kind != ExecutionKind::Dummy)
                ? ExecutionKind::Cleanup
                : rank_draft.kind;
        ExecutionPlan exec{
            .step_id = draft.step_id,
            .rank = rank_draft.rank,
            .kind = frozen_kind,
            .finished_request_ids = std::move(rank_draft.finished_request_ids),
            .transfers = std::move(rank_draft.transfers),
            .graph_meta = frozen_kind == ExecutionKind::Cleanup ? std::nullopt : rank_draft.graph_meta,
            .ep_meta = frozen_kind == ExecutionKind::Cleanup ? std::nullopt : rank_draft.ep_meta,
            .cp_meta = frozen_kind == ExecutionKind::Cleanup ? std::nullopt : rank_draft.cp_meta,
        };
        for (auto& req : rank_draft.requests) {
            if (req.is_new) {
                NewRequestExec item{
                    .request_id = std::move(req.request_id),
                    .begin = req.begin,
                    .end = req.end,
                    .sample = req.sample,
                    .slots = std::move(req.slots),
                };
                if (req.new_meta) {
                    if (req.include_prompt) {
                        item.prompt_token_ids = req.new_meta->prompt_token_ids;
                        if (frozen_kind == ExecutionKind::Prefill) {
                            for (const auto& mm : req.new_meta->multimodal_items) {
                                if (mm.span.offset + mm.span.length > item.begin) {
                                    item.multimodal_items.push_back(mm);
                                }
                            }
                        }
                    }
                    item.max_new_tokens = req.new_meta->max_new_tokens;
                    item.eos_token_ids = req.new_meta->eos_token_ids;
                    item.initial_decode_token = req.new_meta->initial_decode_token;
                    item.sampling = req.new_meta->sampling;
                }
                exec.new_requests.push_back(std::move(item));
            } else {
                exec.cached_requests.push_back(CachedRequestExec{
                    .request_id = std::move(req.request_id),
                    .begin = req.begin,
                    .end = req.end,
                    .sample = req.sample,
                    .slot_deltas = std::move(req.slots),
                });
            }
        }
        plans.push_back(std::move(exec));
    }
    return plans;
}

std::vector<ExecutionPlan> StepPlanPipeline::plan_step(const StepPlan& step_plan, const KVManager& kv_manager,
                                                       std::span<const std::string> extra_finished) {
    // 先校验全部请求的计算落点合法，避免非法计划破坏前序退场游标。
    const auto dp_size = topology_.dp_size();
    for (const auto& item : step_plan.items) {
        if (item.compute_domains.empty()) {
            throw std::invalid_argument("ScheduledItem compute_domains must not be empty");
        }
        std::unordered_set<std::size_t> seen_domains;
        for (const auto dp : item.compute_domains) {
            if (dp >= dp_size) throw std::out_of_range("ScheduledItem compute_domain out of range");
            if (!seen_domains.insert(dp).second) {
                throw std::invalid_argument("duplicate domain in ScheduledItem compute_domains");
            }
        }
    }

    const auto finished = retire_finished(step_plan.finished_request_ids, extra_finished);
    const bool has_compute = !step_plan.items.empty();
    const auto kind = !has_compute                          ? ExecutionKind::Cleanup
                      : step_plan.kind == StepKind::Prefill ? ExecutionKind::Prefill
                                                            : ExecutionKind::Decode;
    auto draft = make_draft(step_plan.step_id, kind, finished, &kv_manager);
    draft.migrations = step_plan.migrations;

    std::unordered_map<std::string, const NewRequestMeta*> new_meta;
    new_meta.reserve(step_plan.new_requests.size());
    for (const auto& meta : step_plan.new_requests) new_meta.emplace(meta.request_id, &meta);

    const bool ep_lockstep = topology_.lockstep_group_size() > 1;
    for (auto& rank_draft : draft.ranks) {
        const auto dp = topology_.coord_of(rank_draft.rank).dp_rank;
        for (const auto& item : step_plan.items) {
            if (std::ranges::find(item.compute_domains, dp) == item.compute_domains.end()) continue;
            const auto it = new_meta.find(item.request_id);
            const bool primary_domain = (dp == item.compute_domains.front());
            rank_draft.requests.push_back(RankRequestDraft{
                .request_id = item.request_id,
                .begin = item.begin,
                .end = item.end,
                .sample = item.sample && primary_domain,
                .new_meta = it != new_meta.end() ? it->second : nullptr,
            });
        }
        if (rank_draft.requests.empty()) {
            if (has_compute && ep_lockstep) {
                // MoE EP 锁步：仅在全实例存在计算任务时，空闲 DP 域自动切为 Dummy 参与集合通信。
                rank_draft.kind = ExecutionKind::Dummy;
                rank_draft.emit = true;
            } else if (!rank_draft.finished_request_ids.empty()) {
                rank_draft.kind = ExecutionKind::Cleanup;
                rank_draft.emit = true;
            } else {
                rank_draft.emit = false;
            }
        }
    }

    for (auto& planner : planners_) planner->plan_step(draft);
    return freeze(std::move(draft));
}

std::vector<ExecutionPlan> StepPlanPipeline::plan_cleanup(std::uint64_t step_id,
                                                          std::span<const std::string> finished_ids) {
    const auto finished = retire_finished(finished_ids);
    return freeze(make_draft(step_id, ExecutionKind::Cleanup, finished, nullptr));
}

std::vector<ExecutionPlan> StepPlanPipeline::plan_dummy(std::uint64_t step_id,
                                                        std::span<const std::string> finished_ids) {
    const auto finished = retire_finished(finished_ids);
    auto draft = make_draft(step_id, ExecutionKind::Dummy, finished, nullptr);
    for (auto& planner : planners_) planner->plan_step(draft);
    return freeze(std::move(draft));
}

}  // namespace laoyao::infer
