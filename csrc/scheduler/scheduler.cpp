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
                     SchedulerObserver* observer, std::size_t dp_size, bool enable_watermark,
                     KVTransferCoordinator* transfer)
    : request_io_(request_io),
      args_(args),
      role_(role),
      kv_manager_(kv_manager),
      observer_(observer),
      transfer_(transfer),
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
    std::unordered_set<std::string> released_exports;
    if (transfer_) {
        for (const auto& rel : transfer_->take_released_exports()) {
            released_exports.insert(rel.request_id);
        }
        for (auto& outcome : transfer_->take_pull_outcomes()) {
            pulling_requests_.erase(outcome.request_id);
            auto* req = active_requests_.find(outcome.request_id);
            if (!req || req->stopping() || req->state() != RequestState::Waiting) continue;
            if (outcome.is_handoff) {
                if (!outcome.succeeded) {
                    if (auto update = req->fail(); update.output) {
                        if (observer_) observer_->on_request_failed();
                        request_io_.enqueue_output(std::move(*update.output));
                    }
                    continue;
                }
                const auto prompt_size = req->input().prompt_token_ids.size();
                if (!outcome.handoff_tokens.empty()) {
                    pending_handoff_tokens_[outcome.request_id] = std::move(outcome.handoff_tokens);
                }
                if (observer_) observer_->on_request_admitted(prompt_size);
                if (auto update = req->admit(prompt_size); update.output) {
                    request_io_.enqueue_output(std::move(*update.output));
                }
            } else {
                // P->P / D->P：无论远端命中还是回退本地 Prefill，均转入常规 Waiting 前缀匹配与准入流程。
                pull_done_fallback_.insert(outcome.request_id);
            }
        }
    }

    std::vector<std::string> released;
    std::vector<const ActiveRequest*> waiting_kv;
    std::vector<const ActiveRequest*> waiting_pull;
    for (auto& [id, request] : active_requests_) {
        if (request.stopping()) {
            if (in_flight_.has_in_flight(id)) continue;
            if (transfer_) {
                if (pulling_requests_.erase(id) > 0) transfer_->cancel_pull(id);
                if (exported_handoffs_.erase(id) > 0) transfer_->cancel_export(id);
            }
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
        if (request.state() == RequestState::PromptLast) {
            if (in_flight_.has_in_flight(id)) continue;
            if (role_ == InstanceRole::Hybrid) {
                (void)request.begin_decode();
                continue;
            }
            if (role_ == InstanceRole::Prefill) {
                if (!transfer_) {
                    request_io_.enqueue_output(RequestOutput{id, {}, std::nullopt, true});
                    if (request.finish_after_handoff()) {
                        if (observer_) observer_->on_request_finished();
                        released.push_back(id);
                    }
                    continue;
                }
                // D-Pull 两阶段防死锁：首轮冻结 RequestKV 并立刻回传 HandoffComplete(meta)，留守保页直至 ReleaseSource 或 TTL 到期。
                if (!exported_handoffs_.contains(id)) {
                    auto meta = transfer_->export_request(id, request.generated_tokens());
                    exported_handoffs_.insert(id);
                    request_io_.enqueue_output(RequestOutput{id, {}, std::nullopt, true, std::move(meta)});
                    continue;
                }
                if (released_exports.contains(id)) {
                    exported_handoffs_.erase(id);
                    if (request.finish_after_handoff()) {
                        if (observer_) observer_->on_request_finished();
                        released.push_back(id);
                    }
                }
                continue;
            }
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
                if (transfer_ && request.input().remote_kv && !pull_done_fallback_.contains(id)) {
                    if (!pulling_requests_.contains(id)) waiting_pull.push_back(&request);
                } else {
                    waiting_kv.push_back(&request);
                }
            }
        }
    }

    if (transfer_ && kv_manager_ && !waiting_pull.empty()) {
        const auto pull_kv_reqs = router_.route_waiting(std::move(waiting_pull), domain_loads, *kv_manager_);
        for (const auto& kvr : pull_kv_reqs) {
            const auto* req = active_requests_.find(kvr.request_id);
            const auto dp = router_.domain_of(kvr.request_id).value_or(0);
            transfer_->submit_pull(kvr.request_id, *req->input().remote_kv, req->input().prompt_token_ids,
                                   kvr.allowed_pools, router_.target_pools(dp));
            pulling_requests_.insert(kvr.request_id);
        }
    }

    for (const auto& id : released) {
        router_.unbind(id);
        pull_done_fallback_.erase(id);
        pending_handoff_tokens_.erase(id);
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
            if (role_ != InstanceRole::Decode) {
                pull_done_fallback_.erase(kv_requests[i].request_id);
                // 全量命中时保留最后 1 个 token，确保 Prefill 末块能采样出首 token。
                const auto ready = prompt_size == 0 ? 0 : std::min(matched, prompt_size - 1);
                if (observer_) observer_->on_request_admitted(prompt_size);
                if (auto update = request->admit(ready); update.output) {
                    request_io_.enqueue_output(std::move(*update.output));
                }
            } else if (matched == prompt_size) {
                pull_done_fallback_.erase(kv_requests[i].request_id);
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
    std::vector<std::vector<Candidate>> prefill_by_domain(dp_size);
    std::vector<std::vector<Candidate>> decode_by_domain(dp_size);
    const auto chunk_limit = std::min(args_.chunked_prefill_size, args_.max_batch_tokens);
    bool any_prefill = false;
    bool any_decode = false;
    for (const auto& [id, request] : active_requests_) {
        if (request.stopping() || in_flight_.is_draining(id)) continue;
        const auto state = request.state();
        const auto prompt_size = request.input().prompt_token_ids.size();
        const auto begin = in_flight_.submitted_end(id, request.confirmed_kv_tokens());
        const auto dp = router_.domain_of(id).value_or(0);
        if (role_ != InstanceRole::Decode && (state == RequestState::Ready || state == RequestState::Prompt) &&
            begin < prompt_size) {
            prefill_by_domain[dp].push_back({request, begin, std::min(prompt_size, begin + chunk_limit)});
            any_prefill = true;
        } else if (role_ != InstanceRole::Prefill &&
                   (state == RequestState::Decode || (state == RequestState::Ready && begin == prompt_size))) {
            const auto remaining = request.input().max_new_tokens - request.generated_tokens().size();
            const auto max_end = request.confirmed_kv_tokens() + remaining;
            if (begin >= max_end) continue;
            decode_by_domain[dp].push_back({request, begin, std::min(max_end, begin + 1)});
            any_decode = true;
        }
    }
    if (!any_prefill && !any_decode && migrations.empty()) return std::nullopt;

    // Prefill-First：有待算 Prefill 时优先跑 Prefill 步，否则全部 Decode 合批以命中 Full CUDA Graph。
    const auto step_kind =
        any_prefill ? StepKind::Prefill
                    : (any_decode ? StepKind::Decode
                                  : (role_ == InstanceRole::Decode ? StepKind::Decode : StepKind::Prefill));
    auto& candidates_by_domain = step_kind == StepKind::Prefill ? prefill_by_domain : decode_by_domain;

    std::vector<std::shared_ptr<const MigrationLease>> promotions;
    StepPlan plan{step_id, step_kind, {}};
    for (std::size_t dp = 0; dp < dp_size; ++dp) {
        if (candidates_by_domain[dp].empty()) continue;
        const auto target_pools = router_.target_pools(dp);
        for (const auto& item :
             policy_.select_batch(candidates_by_domain[dp], {args_.max_batch_size, args_.max_batch_tokens})) {
            const auto& req = item.request.get();
            const auto& id = req.input().request_id;
            if (!kv_manager_->prepare(id, item.end, target_pools, &promotions)) break;
            const bool sample = step_kind == StepKind::Decode || item.end == req.input().prompt_token_ids.size();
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
            std::vector<TokenId> handoff;
            std::optional<TokenId> initial_decode_token;
            if (plan.kind == StepKind::Decode) {
                if (auto it = pending_handoff_tokens_.find(input.request_id); it != pending_handoff_tokens_.end()) {
                    handoff = std::move(it->second);
                    pending_handoff_tokens_.erase(it);
                    if (!handoff.empty()) initial_decode_token = handoff.back();
                }
            }
            plan.new_requests.push_back({input.request_id, input.prompt_token_ids, input.max_new_tokens,
                                         input.eos_token_ids, initial_decode_token, input.sampling});
            dispatched_requests_.insert(input.request_id);
            if (plan.kind == StepKind::Prefill) {
                (void)request->begin_prefill();
            } else {
                (void)request->begin_decode(handoff);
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
        } else if (role_ != InstanceRole::Prefill || req.state() != RequestState::PromptLast) {
            const auto dp = router_.domain_of(id).value_or(0);
            ++out.domain_activity[dp].first;
            out.domain_activity[dp].second += req.input().prompt_token_ids.size() + req.generated_tokens().size();
        }
    }
    out.active_requests = active_requests_.size();
    return out;
}

}  // namespace laoyao::infer
