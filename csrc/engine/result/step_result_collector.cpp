#include "engine/result/step_result_collector.h"

#include "kv_manager/kv_lease/migration_lease.h"

#include <algorithm>
#include <unordered_set>
#include <utility>

namespace laoyao::infer {

StepResultCollector::StepResultCollector(ParallelTopology topology, EngineObserver* observer)
    : topology_(topology), observer_(observer) {}

void StepResultCollector::track_step(const StepPlan& plan, std::span<const ExecutionPlan> dispatched_plans) {
    PendingStep pending{.step_id = plan.step_id};
    if (observer_) pending.submitted_at = std::chrono::steady_clock::now();
    pending.items.reserve(plan.items.size());
    for (const auto& item : plan.items) {
        const auto primary_dp = item.compute_domains.empty() ? std::size_t{0} : item.compute_domains.front();
        const auto primary_rank =
            primary_dp < topology_.dp_size() ? topology_.output_rank(primary_dp) : topology_.output_rank(0);
        pending.items.push_back({item.request_id, item.end, primary_rank});
    }
    pending.expected_transfer_ids.reserve(plan.migrations.size());
    for (const auto& lease : plan.migrations) {
        if (lease) pending.expected_transfer_ids.push_back(lease->migration_id());
    }

    for (const auto& exec : dispatched_plans) {
        if (exec.rank < topology_.world_size() && topology_.is_output_rank(exec.rank) &&
            (exec.kind == ExecutionKind::Prefill || exec.kind == ExecutionKind::Decode || !exec.transfers.empty())) {
            pending.expected_output_ranks.push_back(exec.rank);
        }
    }
    std::ranges::sort(pending.expected_output_ranks);
    pending.expected_output_ranks.erase(
        std::unique(pending.expected_output_ranks.begin(), pending.expected_output_ranks.end()),
        pending.expected_output_ranks.end());

    pending_steps_.push_back(std::move(pending));
    in_flight_count_.store(pending_steps_.size(), std::memory_order_release);
}

void StepResultCollector::push_output(WorkerOutput output) {
    if (output.rank >= topology_.world_size() || !topology_.is_output_rank(output.rank)) {
        record_protocol_error("received WorkerOutput from non-output rank");
        return;
    }
    auto& step_outputs = ready_outputs_[output.step_id];
    if (!step_outputs.emplace(output.rank, std::move(output)).second) {
        record_protocol_error("duplicate WorkerOutput for step");
    }
}

std::optional<StepResult> StepResultCollector::try_pop_result(bool has_fatal_error) {
    if (pending_steps_.empty()) return std::nullopt;

    const auto& front = pending_steps_.front();
    if (const auto it = ready_outputs_.find(front.step_id); it != ready_outputs_.end()) {
        const bool all_arrived = !front.expected_output_ranks.empty() &&
                                 std::ranges::all_of(front.expected_output_ranks,
                                                     [&](std::size_t rank) { return it->second.contains(rank); });
        if (all_arrived) {
            auto pending = std::move(pending_steps_.front());
            pending_steps_.pop_front();
            in_flight_count_.store(pending_steps_.size(), std::memory_order_release);
            auto outputs = std::move(it->second);
            ready_outputs_.erase(it);
            return assemble(pending, std::move(outputs));
        }
    }

    if (has_fatal_error || protocol_error_.has_value()) {
        auto pending = std::move(pending_steps_.front());
        pending_steps_.pop_front();
        in_flight_count_.store(pending_steps_.size(), std::memory_order_release);
        ready_outputs_.erase(pending.step_id);
        return make_failed_result(pending);
    }
    return std::nullopt;
}

StepResult StepResultCollector::assemble(const PendingStep& step,
                                         std::unordered_map<std::size_t, WorkerOutput> outputs) {
    if (outputs.size() != step.expected_output_ranks.size()) {
        record_protocol_error("received WorkerOutput from unexpected output_rank for step");
        return make_failed_result(step);
    }

    // 按 (rank, request_id) 建立索引：同 rank 内禁止重复 request_id；多域 CP 取主域输出并汇聚失败标记。
    std::unordered_map<std::size_t, std::unordered_map<std::string, WorkerItemOutput*>> by_rank_id;
    std::unordered_set<std::string> failed_anywhere;
    std::vector<std::uint64_t> transfer_order;
    std::unordered_map<std::uint64_t, bool> transfer_ok;
    StepResult result{.step_id = step.step_id};

    for (const auto rank : step.expected_output_ranks) {
        auto& out = outputs.at(rank);
        auto& rank_map = by_rank_id[rank];
        rank_map.reserve(out.items.size());
        for (auto& item : out.items) {
            if (!rank_map.emplace(item.request_id, &item).second) {
                record_protocol_error("duplicate request_id in WorkerOutput: " + item.request_id);
                return make_failed_result(step);
            }
            if (item.failed) failed_anywhere.insert(item.request_id);
        }
        for (const auto& done : out.completed_transfers) {
            auto [it, inserted] = transfer_ok.emplace(done.transfer_id, done.success);
            if (inserted) {
                transfer_order.push_back(done.transfer_id);
            } else {
                it->second = it->second && done.success;
            }
        }
    }
    result.completed_transfers.reserve(transfer_order.size() + step.expected_transfer_ids.size());
    for (const auto id : transfer_order) result.completed_transfers.push_back(TransferResult{id, transfer_ok.at(id)});
    for (const auto expected_id : step.expected_transfer_ids) {
        if (!transfer_ok.contains(expected_id)) {
            result.completed_transfers.push_back(TransferResult{expected_id, /*success=*/false});
        }
    }

    result.items.reserve(step.items.size());
    std::size_t mtp_accepted = 0;
    for (const auto& expected : step.items) {
        const auto rank_it = by_rank_id.find(expected.primary_output_rank);
        if (rank_it == by_rank_id.end()) {
            result.items.push_back(ItemResult{expected.request_id, 0, {}, /*failed=*/true});
            continue;
        }
        const auto it = rank_it->second.find(expected.request_id);
        if (it == rank_it->second.end()) {
            result.items.push_back(ItemResult{expected.request_id, 0, {}, /*failed=*/true});
            continue;
        }
        auto& item = *it->second;
        const bool failed = item.failed || failed_anywhere.contains(expected.request_id);
        if (!failed && item.confirmed_end > expected.scheduled_end) {
            record_protocol_error("WorkerOutput confirmed_end exceeded scheduled range");
            result.items.push_back(ItemResult{expected.request_id, 0, {}, /*failed=*/true});
            continue;
        }
        if (!failed && item.output_tokens.size() > 1) {
            mtp_accepted += (item.output_tokens.size() - 1);
        }
        result.items.push_back(ItemResult{
            .request_id = expected.request_id,
            .confirmed_end = failed ? 0 : item.confirmed_end,
            .output_tokens = failed ? std::vector<TokenId>{} : std::move(item.output_tokens),
            .failed = failed,
        });
    }

    if (observer_ && !step.items.empty()) {
        const auto elapsed = std::chrono::steady_clock::now() - step.submitted_at;
        const auto latency_us = static_cast<std::uint64_t>(
            std::max<std::int64_t>(0, std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()));
        std::vector<std::size_t> dp_domains;
        dp_domains.reserve(step.expected_output_ranks.size());
        for (const auto rank : step.expected_output_ranks) dp_domains.push_back(topology_.coord_of(rank).dp_rank);
        observer_->on_step_completed(dp_domains, latency_us, mtp_accepted);
    }
    return result;
}

StepResult StepResultCollector::make_failed_result(const PendingStep& step) {
    StepResult result{.step_id = step.step_id};
    result.items.reserve(step.items.size());
    for (const auto& expected : step.items) {
        result.items.push_back(ItemResult{expected.request_id, 0, {}, /*failed=*/true});
    }
    result.completed_transfers.reserve(step.expected_transfer_ids.size());
    for (const auto transfer_id : step.expected_transfer_ids) {
        result.completed_transfers.push_back(TransferResult{transfer_id, /*success=*/false});
    }
    return result;
}

void StepResultCollector::record_protocol_error(std::string message) {
    if (!protocol_error_) protocol_error_ = std::move(message);
}

}  // namespace laoyao::infer
