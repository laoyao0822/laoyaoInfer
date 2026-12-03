#pragma once

#include "scheduler/batching/scheduling_policy.h"
#include "scheduler/request/active_request/active_request_table.h"

#include <cstdint>
#include <string>

namespace laoyao::infer {

class RequestIO;

class Scheduler {
public:
    explicit Scheduler(RequestIO& request_io, SchedulerArgs args = {}, InstanceRole role = InstanceRole::Prefill);
    void run();
    [[nodiscard]] std::vector<BatchItem> select_batch(std::span<const Candidate> candidates, BatchBudget budget) const;

private:
    void step();
    void cancel_request(const std::string& request_id);

    RequestIO& request_io_;
    SchedulingPolicy policy_;
    ActiveRequestTable active_requests_;
    std::uint64_t next_step_id_ = 0;
};

}  // namespace laoyao::infer
