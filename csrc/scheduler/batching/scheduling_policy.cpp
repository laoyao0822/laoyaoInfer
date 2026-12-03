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
    if (candidates.empty() || budget.request_slots == 0 || budget.tokens == 0) return {};
    std::vector<Candidate> scratch;
    candidates = in_arrival_order(candidates, scratch);
    switch (kind_) {
    case SchedulePolicyKind::Fcfs:
        return select_fcfs(candidates, budget);
    case SchedulePolicyKind::FcfsMaxBatch:
        return select_fcfs_maxbatch(candidates, budget);
    }
    throw std::logic_error("unhandled scheduling policy");
}

std::vector<BatchItem> SchedulingPolicy::select_fcfs(std::span<const Candidate> candidates, BatchBudget budget) const {
    auto batch = make_batch(candidates.size(), budget);
    for (const auto& candidate : candidates.first(std::min(candidates.size(), budget.request_slots))) {
        if (!try_append(candidate, budget.tokens, batch)) break;
    }
    return batch;
}

std::vector<BatchItem> SchedulingPolicy::select_fcfs_maxbatch(std::span<const Candidate> candidates,
                                                             BatchBudget budget) const {
    auto batch = make_batch(candidates.size(), budget);
    for (const auto& candidate : candidates) {
        if (batch.size() == budget.request_slots || budget.tokens == 0) break;
        // 队首必须能放下，之后再跳过放不下的候选。
        if (!try_append(candidate, budget.tokens, batch) && batch.empty()) break;
    }
    return batch;
}

bool SchedulingPolicy::try_append(const Candidate& candidate, std::size_t& remaining_tokens,
                                  std::vector<BatchItem>& batch) const {
    if (candidate.begin >= candidate.limit) return false;
    const auto end = role_ == InstanceRole::Decode ? candidate.begin + 1 : candidate.limit;
    const auto tokens = end - candidate.begin;
    if (tokens > remaining_tokens) return false;

    batch.push_back({candidate.request, candidate.begin, end});
    remaining_tokens -= tokens;
    return true;
}

}  // namespace laoyao::infer
