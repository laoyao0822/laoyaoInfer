#include "scheduler/batching/scheduling_policy.h"

#include "scheduler/request/active_request/active_request.h"

#include <algorithm>
#include <stdexcept>

namespace laoyao::infer {
namespace {

std::vector<BatchItem> make_batch(std::size_t candidate_count, BatchBudget budget) {
    std::vector<BatchItem> batch;
    batch.reserve(std::min({candidate_count, budget.request_slots, budget.tokens}));
    return batch;
}

std::span<const Candidate> in_arrival_order(std::span<const Candidate> candidates, std::vector<Candidate>& scratch) {
    auto received_at = [](const Candidate& candidate) { return candidate.request.get().input().received_at; };
    if (std::ranges::is_sorted(candidates, {}, received_at)) return candidates;

    scratch.assign(candidates.begin(), candidates.end());
    std::ranges::stable_sort(scratch, {}, received_at);
    return scratch;
}

}  // namespace

std::vector<BatchItem> SchedulingPolicy::select_batch(std::span<const Candidate> candidates,
                                                      BatchBudget budget) const {
    switch (kind_) {
    case SchedulePolicyKind::Fcfs:
        return select_fcfs(candidates, budget);
    case SchedulePolicyKind::FcfsMaxBatch:
        return select_fcfs_maxbatch(candidates, budget);
    }
    throw std::logic_error("unhandled scheduling policy");
}

std::vector<BatchItem> SchedulingPolicy::select_fcfs(std::span<const Candidate> candidates, BatchBudget budget) const {
    if (budget.request_slots == 0 || budget.tokens == 0) return {};
    std::vector<Candidate> scratch;
    auto batch = make_batch(candidates.size(), budget);
    for (const auto& candidate : in_arrival_order(candidates, scratch)) {
        if (!try_append(candidate, budget, batch)) break;
    }
    return batch;
}

std::vector<BatchItem> SchedulingPolicy::select_fcfs_maxbatch(std::span<const Candidate> candidates,
                                                             BatchBudget budget) const {
    if (budget.request_slots == 0 || budget.tokens == 0 || candidates.empty()) return {};
    std::vector<Candidate> scratch;
    candidates = in_arrival_order(candidates, scratch);
    auto batch = make_batch(candidates.size(), budget);
    if (!try_append(candidates.front(), budget, batch)) return batch;

    for (const auto& candidate : candidates.subspan(1)) {
        if (budget.request_slots == 0 || budget.tokens == 0) break;
        try_append(candidate, budget, batch);
    }
    return batch;
}

bool SchedulingPolicy::try_append(const Candidate& candidate, BatchBudget& budget, std::vector<BatchItem>& batch) const {
    if (budget.request_slots == 0 || budget.tokens == 0 || candidate.begin >= candidate.limit) return false;
    std::size_t tokens = role_ == InstanceRole::Decode ? 1 : candidate.limit - candidate.begin;
    // 队首可截短，后续候选只在完整 chunk 能放下时入批。
    if (batch.empty()) tokens = std::min(tokens, budget.tokens);
    if (tokens > budget.tokens) return false;

    batch.push_back({candidate.request, candidate.begin, candidate.begin + tokens});
    --budget.request_slots;
    budget.tokens -= tokens;
    return true;
}

}  // namespace laoyao::infer
