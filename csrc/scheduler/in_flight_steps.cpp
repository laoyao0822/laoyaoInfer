#include "scheduler/in_flight_steps.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace laoyao::infer {

void InFlightSteps::submit(StepPlan plan) {
    if (plan.items.empty() && plan.migrations.empty()) throw std::invalid_argument("StepPlan must not be empty");
    if (last_submitted_step_ && plan.step_id <= *last_submitted_step_) {
        throw std::invalid_argument("StepPlan step_id must be strictly increasing");
    }
    const bool is_decode = plan.kind == StepKind::Decode;
    for (const auto& item : plan.items) {
        if (item.request_id.empty() || item.begin >= item.end) {
            throw std::invalid_argument("invalid ScheduledItem range");
        }
        if (const auto it = by_request_.find(item.request_id); it != by_request_.end()) {
            if (it->second.draining || (!is_decode && item.begin < it->second.submitted_end)) {
                throw std::invalid_argument("request is draining or range overlaps in-flight step");
            }
        }
    }

    last_submitted_step_ = plan.step_id;
    for (const auto& item : plan.items) {
        auto& tracking = by_request_[item.request_id];
        ++tracking.count;
        tracking.is_decode = is_decode;
        tracking.submitted_end = is_decode ? std::max(tracking.submitted_end, item.end) : item.end;
    }
    in_flight_migrations_ += plan.migrations.size();
    pending_.push_back(std::move(plan));
}

StepResult InFlightSteps::complete(StepResult result,
                                   std::vector<std::shared_ptr<const MigrationLease>>* completed_migrations) {
    if (pending_.empty() || result.step_id != pending_.front().step_id ||
        result.items.size() != pending_.front().items.size()) {
        throw std::invalid_argument("StepResult does not match earliest in-flight StepPlan");
    }
    const auto& expected = pending_.front().items;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (result.items[i].request_id != expected[i].request_id ||
            (!result.items[i].failed && result.items[i].confirmed_end > expected[i].end)) {
            throw std::invalid_argument("StepResult item does not match scheduled request or range");
        }
    }

    auto plan = std::move(pending_.front());
    pending_.pop_front();
    in_flight_migrations_ -= plan.migrations.size();
    if (completed_migrations) *completed_migrations = std::move(plan.migrations);
    StepResult accepted{.step_id = plan.step_id, .completed_transfers = std::move(result.completed_transfers)};
    accepted.items.reserve(plan.items.size());

    for (std::size_t i = 0; i < plan.items.size(); ++i) {
        const auto& scheduled = plan.items[i];
        auto& res = result.items[i];
        auto it = by_request_.find(scheduled.request_id);
        const bool discarded = it->second.draining;
        --it->second.count;
        const bool partial_prefill = plan.kind == StepKind::Prefill && res.confirmed_end < scheduled.end;
        if (!discarded && (res.failed || partial_prefill) && it->second.count > 0) {
            it->second.draining = true;
        }
        if (it->second.count == 0) by_request_.erase(it);
        if (!discarded) accepted.items.push_back(std::move(res));
    }
    return accepted;
}

void InFlightSteps::mark_draining(const std::string& request_id) {
    if (auto it = by_request_.find(request_id); it != by_request_.end()) it->second.draining = true;
}

bool InFlightSteps::has_in_flight(const std::string& request_id) const { return by_request_.contains(request_id); }

bool InFlightSteps::is_draining(const std::string& request_id) const {
    const auto it = by_request_.find(request_id);
    return it != by_request_.end() && it->second.draining;
}

std::size_t InFlightSteps::submitted_end(const std::string& request_id, std::size_t confirmed_kv_tokens,
                                         std::size_t decode_step_tokens) const {
    const auto it = by_request_.find(request_id);
    if (it == by_request_.end()) return confirmed_kv_tokens;
    if (it->second.is_decode) return confirmed_kv_tokens + it->second.count * decode_step_tokens;
    return std::max(it->second.submitted_end, confirmed_kv_tokens);
}

}  // namespace laoyao::infer
