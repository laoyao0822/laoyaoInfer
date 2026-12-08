#include "scheduler/scheduler.h"

#include "kv_manager/kv_lease/migration_lease.h"
#include "kv_manager/kv_manager.h"
#include "scheduler/request/request_io/request_io.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>

namespace laoyao::infer {

Scheduler::Scheduler(RequestIO& request_io, SchedulerArgs args, InstanceRole role, KVManager* kv_manager,
                     SchedulerObserver* observer, std::size_t dp_size, bool enable_watermark)
    : request_io_(request_io),
      args_(args),
      role_(role),
      kv_manager_(kv_manager),
      observer_(observer),
      policy_(role, args.schedule_policy),
      router_(role, args.dp_balance_policy, dp_size,
              kv_manager ? kv_manager->pool_metas() : std::span<const PoolMeta>{}),
      enable_watermark_(enable_watermark) {
    validate_scheduler_args(args_);
}

std::vector<BatchItem> Scheduler::select_batch(std::span<const Candidate> candidates, BatchBudget budget) const {
    return policy_.select_batch(candidates, budget);
}

std::vector<std::string> Scheduler::take_finished_request_ids() {
    std::ranges::sort(pending_finished_);
    pending_finished_.erase(std::unique(pending_finished_.begin(), pending_finished_.end()), pending_finished_.end());
    return std::exchange(pending_finished_, {});
}

std::optional<StepPlan> Scheduler::step(std::span<const DomainLoad> domain_loads) {
    router_.validate_loads(domain_loads);
    const auto step_id = next_step_id_++;
    take_inbound(step_id);
    const bool can_dispatch = kv_manager_ && in_flight_.step_count() < args_.max_in_flight_steps;
    auto migrations = retire_and_admit(domain_loads, can_dispatch);
    if (!can_dispatch) return std::nullopt;
    return build_step_plan(step_id, std::move(migrations));
}

void Scheduler::apply_result(StepResult result) {
    std::vector<std::shared_ptr<const MigrationLease>> leases;
    const auto accepted = in_flight_.complete(std::move(result), &leases);
    if (!leases.empty() || !accepted.completed_transfers.empty()) {
        settle_migrations(std::move(leases), accepted.completed_transfers);
    }
    for (const auto& item : accepted.items) {
        auto* request = active_requests_.find(item.request_id);
        if (!request) continue;
        if (item.failed) {
            if (auto update = request->fail(); update.output) {
                if (observer_) observer_->on_request_failed();
                request_io_.enqueue_output(std::move(*update.output));
            }
            in_flight_.mark_draining(item.request_id);
            continue;
        }
        auto update = request->confirm_computation(item.confirmed_end, item.output_tokens);
        if (!update.accepted) continue;
        if (observer_ && !item.output_tokens.empty()) observer_->on_tokens_generated(item.output_tokens.size());
        if (kv_manager_) confirm_kv(*request, item.confirmed_end);
        if (update.output) request_io_.enqueue_output(std::move(*update.output));
        if (request->finish_reason()) in_flight_.mark_draining(item.request_id);
    }
}

void Scheduler::take_inbound(std::uint64_t step_id) {
    for (auto& message : request_io_.take_for_step(step_id)) {
        if (auto* submit = std::get_if<GatewayRequest>(&message)) {
            (void)active_requests_.insert(std::move(*submit));
        } else if (auto* request = active_requests_.find(std::get<CancelRequest>(message).request_id)) {
            request->cancel();
        }
    }
}

void Scheduler::settle_migrations(std::vector<std::shared_ptr<const MigrationLease>> leases,
                                  std::span<const TransferResult> results) {
    std::unordered_map<std::uint64_t, bool> by_id;
    by_id.reserve(results.size());
    for (const auto& done : results) {
        if (!by_id.emplace(done.transfer_id, done.success).second) {
            throw std::logic_error("duplicate transfer_id in StepResult");
        }
    }
    std::vector<KVManager::MigrationCompletion> completions;
    completions.reserve(leases.size());
    for (auto& lease : leases) {
        const auto it = by_id.find(lease->migration_id());
        if (it == by_id.end()) throw std::logic_error("missing transfer_id in StepResult");
        completions.push_back({std::move(lease), it->second});
        by_id.erase(it);
    }
    if (!by_id.empty()) throw std::logic_error("unknown transfer_id in StepResult");
    if (!completions.empty()) (void)kv_manager_->exchange({}, {}, {}, completions);
}

std::vector<std::shared_ptr<const MigrationLease>> Scheduler::retire_and_admit(std::span<const DomainLoad> domain_loads,
                                                                               bool allow_watermark) {
    std::vector<std::string> released;
    std::vector<const ActiveRequest*> waiting_kv;
    for (auto& [id, request] : active_requests_) {
        if (request.stopping()) {
            if (in_flight_.has_in_flight(id)) continue;
            if (!request.finish_reason()) {
                if (auto update = request.confirm_cancellation(); update.output) {
                    request_io_.enqueue_output(std::move(*update.output));
                }
            }
            if (request.finish_after_cleanup()) {
                if (observer_) {
                    if (request.finish_reason() == FinishReason::Cancelled) {
                        observer_->on_request_cancelled();
                    } else if (request.finish_reason() != FinishReason::Error) {
                        observer_->on_request_finished();
                    }
                }
                released.push_back(id);
            }
            continue;
        }
        if (role_ == InstanceRole::Prefill && request.state() == RequestState::PromptLast) {
            if (in_flight_.has_in_flight(id)) continue;
            request_io_.enqueue_output(RequestOutput{id, {}, std::nullopt, true});
            if (request.finish_after_handoff()) {
                if (observer_) observer_->on_request_finished();
                released.push_back(id);
            }
            continue;
        }
        if (request.state() == RequestState::Waiting) {
            if (request.input().max_new_tokens == 0) {
                if (observer_) observer_->on_request_admitted(request.input().prompt_token_ids.size());
                if (auto update = request.admit(0); update.output) {
                    request_io_.enqueue_output(std::move(*update.output));
                }
                if (request.finish_after_cleanup()) {
                    if (observer_) observer_->on_request_finished();
                    released.push_back(id);
                }
            } else if (kv_manager_) {
                waiting_kv.push_back(&request);
            }
        }
    }

    for (const auto& id : released) {
        router_.unbind(id);
        if (dispatched_requests_.erase(id) > 0) pending_finished_.push_back(id);
    }

    auto kv_requests = kv_manager_ && !waiting_kv.empty()
                           ? router_.route_waiting(std::move(waiting_kv), domain_loads, *kv_manager_)
                           : std::vector<KVManager::Request>{};

    const bool plan_watermark =
        enable_watermark_ && allow_watermark && in_flight_.in_flight_migration_count() == 0;

    if (kv_manager_ && (!kv_requests.empty() || !released.empty() || plan_watermark)) {
        auto batch = kv_manager_->exchange(kv_requests, {}, released, {}, plan_watermark);
        for (const auto& id : released) (void)active_requests_.erase_finished(id);
        for (std::size_t i = 0; i < kv_requests.size(); ++i) {
            auto* request = active_requests_.find(kv_requests[i].request_id);
            const auto prompt_size = request->input().prompt_token_ids.size();
            const auto matched = batch.grants[i].matched_tokens;
            if (role_ == InstanceRole::Prefill) {
                // 全量命中时保留最后 1 个 token，确保 Prefill 末块能采样出首 token。
                const auto ready = prompt_size == 0 ? 0 : std::min(matched, prompt_size - 1);
                if (observer_) observer_->on_request_admitted(prompt_size);
                if (auto update = request->admit(ready); update.output) {
                    request_io_.enqueue_output(std::move(*update.output));
                }
            } else if (matched == prompt_size) {
                if (observer_) observer_->on_request_admitted(prompt_size);
                if (auto update = request->admit(prompt_size); update.output) {
                    request_io_.enqueue_output(std::move(*update.output));
                }
            } else {
                (void)request->confirm_prefix(matched);
            }
        }
        return std::move(batch.migrations);
    }
    for (const auto& id : released) (void)active_requests_.erase_finished(id);
    return {};
}

std::optional<StepPlan> Scheduler::build_step_plan(std::uint64_t step_id,
                                                   std::vector<std::shared_ptr<const MigrationLease>> migrations) {
    const auto dp_size = router_.dp_size();
    std::vector<std::vector<Candidate>> candidates_by_domain(dp_size);
    const auto chunk_limit = std::min(args_.chunked_prefill_size, args_.max_batch_tokens);
    bool any_candidate = false;
    for (const auto& [id, request] : active_requests_) {
        if (request.stopping() || in_flight_.is_draining(id)) continue;
        const auto state = request.state();
        const auto prompt_size = request.input().prompt_token_ids.size();
        const auto begin = in_flight_.submitted_end(id, request.confirmed_kv_tokens());
        const auto dp = router_.domain_of(id).value_or(0);
        if (role_ == InstanceRole::Prefill) {
            if ((state != RequestState::Ready && state != RequestState::Prompt) || begin >= prompt_size) continue;
            candidates_by_domain[dp].push_back({request, begin, std::min(prompt_size, begin + chunk_limit)});
            any_candidate = true;
        } else {
            if (state != RequestState::Ready && state != RequestState::Decode) continue;
            const auto max_end = prompt_size + request.input().max_new_tokens;
            if (begin >= max_end) continue;
            candidates_by_domain[dp].push_back({request, begin, max_end});
            any_candidate = true;
        }
    }
    if (!any_candidate && migrations.empty()) return std::nullopt;

    std::vector<std::shared_ptr<const MigrationLease>> promotions;
    StepPlan plan{step_id, role_ == InstanceRole::Prefill ? StepKind::Prefill : StepKind::Decode, {}};
    for (std::size_t dp = 0; dp < dp_size; ++dp) {
        if (candidates_by_domain[dp].empty()) continue;
        const auto target_pools = router_.target_pools(dp);
        for (const auto& item :
             policy_.select_batch(candidates_by_domain[dp], {args_.max_batch_size, args_.max_batch_tokens})) {
            const auto& req = item.request.get();
            const auto& id = req.input().request_id;
            if (!kv_manager_->prepare(id, item.end, target_pools, &promotions)) break;
            const bool sample = role_ == InstanceRole::Decode || item.end == req.input().prompt_token_ids.size();
            plan.items.push_back({id, item.begin, item.end, sample, {dp}});
        }
    }
    // Promote（H2D）排在 Demote（D2H）之前，确保同一步内先升迁热页、前向计算、再降级冷页。
    plan.migrations = std::move(promotions);
    plan.migrations.insert(plan.migrations.end(), std::make_move_iterator(migrations.begin()),
                           std::make_move_iterator(migrations.end()));
    if (plan.items.empty() && plan.migrations.empty()) return std::nullopt;

    for (const auto& item : plan.items) {
        auto* request = active_requests_.find(item.request_id);
        if (request->state() == RequestState::Ready) {
            const auto& input = request->input();
            plan.new_requests.push_back(
                {input.request_id, input.prompt_token_ids, input.max_new_tokens, input.eos_token_ids});
            dispatched_requests_.insert(input.request_id);
            if (role_ == InstanceRole::Prefill) {
                (void)request->begin_prefill();
            } else {
                (void)request->begin_decode();
            }
        }
    }
    plan.finished_request_ids = take_finished_request_ids();
    in_flight_.submit(plan);
    return plan;
}

void Scheduler::confirm_kv(const ActiveRequest& request, std::size_t confirmed_end) {
    const auto& prompt = request.input().prompt_token_ids;
    if (confirmed_end <= prompt.size()) {
        kv_manager_->confirm(request.input().request_id, std::span(prompt).first(confirmed_end));
        return;
    }
    std::vector<TokenId> inputs;
    inputs.reserve(confirmed_end);
    inputs.insert(inputs.end(), prompt.begin(), prompt.end());
    const auto generated = request.generated_tokens();
    const auto extra = std::min(confirmed_end - prompt.size(), generated.size());
    inputs.insert(inputs.end(), generated.begin(), generated.begin() + static_cast<std::ptrdiff_t>(extra));
    kv_manager_->confirm(request.input().request_id, inputs);
}

SchedulerLoad Scheduler::load() const {
    SchedulerLoad out;
    out.domain_activity.assign(router_.dp_size(), {0, 0});
    for (const auto& [id, req] : active_requests_) {
        if (req.state() == RequestState::Waiting) {
            ++out.waiting_requests;
        } else {
            const auto dp = router_.domain_of(id).value_or(0);
            ++out.domain_activity[dp].first;
            out.domain_activity[dp].second += req.input().prompt_token_ids.size() + req.generated_tokens().size();
        }
    }
    out.active_requests = active_requests_.size();
    return out;
}

}  // namespace laoyao::infer
