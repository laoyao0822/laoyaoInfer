#include "scheduler/scheduler.h"

#include "scheduler/request/request_io/request_io.h"

#include <utility>
#include <variant>

namespace laoyao::infer {

Scheduler::Scheduler(RequestIO& request_io, SchedulerArgs args, InstanceRole role)
    : request_io_(request_io), policy_(role, args.schedule_policy) {}

std::vector<BatchItem> Scheduler::select_batch(std::span<const Candidate> candidates, BatchBudget budget) const {
    return policy_.select_batch(candidates, budget);
}

void Scheduler::run() {
    for (;;) {
        step();
    }
}

void Scheduler::step() {
    for (auto& message : request_io_.take_for_step(next_step_id_++)) {
        if (auto* submit = std::get_if<GatewayRequest>(&message)) {
            (void)active_requests_.insert(std::move(*submit));
        } else {
            cancel_request(std::get<CancelRequest>(message).request_id);
        }
    }
}

void Scheduler::cancel_request(const std::string& request_id) {
    auto* request = active_requests_.find(request_id);
    if (!request) return;

    request->cancel();
    // 当前 Waiting 请求尚未提交计算或传输，可以立即确认取消。
    if (request->state() != RequestState::Waiting) return;
    auto update = request->confirm_cancellation();
    if (!update.output) return;

    request_io_.enqueue_output(std::move(*update.output));
    if (request->finish_after_cleanup()) (void)active_requests_.erase_finished(request_id);
}

}  // namespace laoyao::infer
