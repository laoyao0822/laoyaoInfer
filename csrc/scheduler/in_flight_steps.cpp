#include "scheduler/in_flight_steps.h"

#include "kv_manager/kv_lease/migration_lease.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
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

    for (const auto& lease : plan.migrations) {
        if (!lease) throw std::invalid_argument("MigrationLease in StepPlan must not be null");
        if (pending_migrations_.contains(lease->migration_id())) {
            throw std::invalid_argument("duplicate MigrationLease migration_id in InFlightSteps");
        }
    }

    last_submitted_step_ = plan.step_id;
    for (const auto& item : plan.items) {
        auto& tracking = by_request_[item.request_id];
        ++tracking.count;
        tracking.is_decode = is_decode;
        tracking.submitted_end = is_decode ? std::max(tracking.submitted_end, item.end) : item.end;
    }
    for (auto& lease : plan.migrations) {
        const auto id = lease->migration_id();
        pending_migrations_.emplace(id, std::move(lease));
    }
    plan.migrations.clear();
    pending_.push_back(std::move(plan));
}

StepResult InFlightSteps::complete(StepResult result) {
    if (!result.step_id || pending_.empty() || *result.step_id != pending_.front().step_id ||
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

std::vector<std::pair<std::shared_ptr<const MigrationLease>, bool>> InFlightSteps::take_completed_migrations(
    std::span<const TransferResult> results) {
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(results.size());
    for (const auto& done : results) {
        if (!seen.insert(done.transfer_id).second) {
            throw std::logic_error("duplicate transfer_id in StepResult");
        }
        if (!pending_migrations_.contains(done.transfer_id)) {
            throw std::logic_error("unknown transfer_id in StepResult");
        }
    }
    std::vector<std::pair<std::shared_ptr<const MigrationLease>, bool>> out;
    out.reserve(results.size());
    for (const auto& done : results) {
        auto node = pending_migrations_.extract(done.transfer_id);
        out.emplace_back(std::move(node.mapped()), done.success);
    }
    return out;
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
