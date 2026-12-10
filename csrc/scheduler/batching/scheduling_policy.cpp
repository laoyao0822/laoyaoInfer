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

std::vector<BatchItem> SchedulingPolicy::select_batch(std::span<const Candidate> candidates, BatchBudget budget,
                                                      bool allow_truncate) const {
    if (candidates.empty() || budget.request_slots == 0 || budget.tokens == 0) return {};
    std::vector<Candidate> scratch;
    candidates = in_arrival_order(candidates, scratch);
    switch (kind_) {
    case SchedulePolicyKind::Fcfs:
        return select_fcfs(candidates, budget, allow_truncate);
    }
    throw std::logic_error("unhandled scheduling policy");
}

std::vector<BatchItem> SchedulingPolicy::select_fcfs(std::span<const Candidate> candidates, BatchBudget budget,
                                                     bool allow_truncate) const {
    auto batch = make_batch(candidates.size(), budget);
    for (const auto& candidate : candidates.first(std::min(candidates.size(), budget.request_slots))) {
        if (!try_append(candidate, budget.tokens, batch, allow_truncate)) break;
    }
    return batch;
}

bool SchedulingPolicy::try_append(const Candidate& candidate, std::size_t& remaining_tokens,
                                  std::vector<BatchItem>& batch, bool allow_truncate) const {
    if (candidate.begin >= candidate.limit || remaining_tokens == 0) return false;
    const auto needed = candidate.limit - candidate.begin;
    if (!allow_truncate && remaining_tokens < needed) return false;
    const auto tokens = std::min(needed, remaining_tokens);

    batch.push_back({candidate.request, candidate.begin, candidate.begin + tokens});
    remaining_tokens -= tokens;
    return true;
}

}  // namespace laoyao::infer
