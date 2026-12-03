#pragma once

#include "config/groups/scheduler_args.h"
#include "config/instance_role.h"

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace laoyao::infer {

class ActiveRequest;

// 请求归 Scheduler 所有，区间从本轮尚未提交的位置开始。
struct Candidate {
    std::reference_wrapper<const ActiveRequest> request;
    std::size_t begin;
    std::size_t limit;
};

struct BatchBudget {
    std::size_t request_slots;
    std::size_t tokens;
};

struct BatchItem {
    std::reference_wrapper<const ActiveRequest> request;
    std::size_t begin;
    std::size_t end;
};

class SchedulingPolicy {
public:
    SchedulingPolicy(InstanceRole role, SchedulePolicyKind kind) : role_(role), kind_(kind) {}

    [[nodiscard]] std::vector<BatchItem> select_batch(std::span<const Candidate> candidates,
                                                      BatchBudget budget) const;

private:
    std::vector<BatchItem> select_fcfs(std::span<const Candidate> candidates, BatchBudget budget) const;
    std::vector<BatchItem> select_fcfs_maxbatch(std::span<const Candidate> candidates, BatchBudget budget) const;
    bool try_append(const Candidate& candidate, std::size_t& remaining_tokens, std::vector<BatchItem>& batch) const;

    InstanceRole role_;
    SchedulePolicyKind kind_;
};

}  // namespace laoyao::infer
