#include "engine/planner/step_plan_pipeline.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace laoyao::infer {

StepPlanPipeline::StepPlanPipeline(ParallelTopology topology, std::vector<std::unique_ptr<StepPlanner>> planners)
    : topology_(topology), planners_(std::move(planners)) {
    for (const auto& planner : planners_) {
        if (!planner) throw std::invalid_argument("StepPlanner in StepPlanPipeline must not be null");
    }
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
    StepPlanDraft draft{step_id, &topology_, kv_manager, std::vector<RankPlanDraft>(world_size)};
    for (std::size_t r = 0; r < world_size; ++r) {
        draft.ranks[r].rank = r;
        draft.ranks[r].kind = kind;
        draft.ranks[r].finished_request_ids = finished;
    }
    return draft;
}

std::vector<ExecutionPlan> StepPlanPipeline::freeze(StepPlanDraft&& draft) {
    std::vector<ExecutionPlan> plans;
    plans.reserve(draft.ranks.size());
    for (auto& rank_draft : draft.ranks) {
        ExecutionPlan exec{
            .step_id = draft.step_id,
            .rank = rank_draft.rank,
            .kind = rank_draft.kind,
            .finished_request_ids = std::move(rank_draft.finished_request_ids),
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
                    if (req.include_prompt) item.prompt_token_ids = req.new_meta->prompt_token_ids;
                    item.max_new_tokens = req.new_meta->max_new_tokens;
                    item.eos_token_ids = req.new_meta->eos_token_ids;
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
    const auto finished = retire_finished(step_plan.finished_request_ids, extra_finished);
    const auto kind = step_plan.kind == StepKind::Prefill ? ExecutionKind::Prefill : ExecutionKind::Decode;
    auto draft = make_draft(step_plan.step_id, kind, finished, &kv_manager);

    std::unordered_map<std::string, const NewRequestMeta*> new_meta;
    new_meta.reserve(step_plan.new_requests.size());
    for (const auto& meta : step_plan.new_requests) new_meta.emplace(meta.request_id, &meta);

    for (auto& rank_draft : draft.ranks) {
        rank_draft.requests.reserve(step_plan.items.size());
        for (const auto& item : step_plan.items) {
            const auto it = new_meta.find(item.request_id);
            rank_draft.requests.push_back(RankRequestDraft{
                .request_id = item.request_id,
                .begin = item.begin,
                .end = item.end,
                .sample = item.sample,
                .new_meta = it != new_meta.end() ? it->second : nullptr,
            });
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
