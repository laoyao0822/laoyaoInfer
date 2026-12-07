#include "scheduler/scheduler.h"

#include "kv_manager/kv_manager.h"
#include "scheduler/request/request_io/request_io.h"

#include <algorithm>
#include <string>
#include <utility>
#include <variant>

namespace laoyao::infer {

Scheduler::Scheduler(RequestIO& request_io, SchedulerArgs args, InstanceRole role, KVManager* kv_manager,
                     SchedulerObserver* observer)
    : request_io_(request_io),
      args_(args),
      role_(role),
      kv_manager_(kv_manager),
      observer_(observer),
      policy_(role, args.schedule_policy) {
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

std::optional<StepPlan> Scheduler::step() {
    const auto step_id = next_step_id_++;
    take_inbound(step_id);
    retire_and_admit();
    if (!kv_manager_ || in_flight_.step_count() >= args_.max_in_flight_steps) return std::nullopt;
    return build_step_plan(step_id);
}

void Scheduler::apply_result(StepResult result) {
    const auto accepted = in_flight_.complete(std::move(result));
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

void Scheduler::retire_and_admit() {
    std::vector<std::string> released;
    std::vector<KVManager::Request> kv_requests;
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
                kv_requests.push_back({id, request.input().prompt_token_ids});
            }
        }
    }

    for (const auto& id : released) {
        if (dispatched_requests_.erase(id) > 0) pending_finished_.push_back(id);
    }

    if (kv_manager_ && (!kv_requests.empty() || !released.empty())) {
        const auto batch = kv_manager_->exchange(kv_requests, {}, released);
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
        return;
    }
    for (const auto& id : released) (void)active_requests_.erase_finished(id);
}

std::optional<StepPlan> Scheduler::build_step_plan(std::uint64_t step_id) {
    std::vector<Candidate> candidates;
    const auto chunk_limit = std::min(args_.chunked_prefill_size, args_.max_batch_tokens);
    for (const auto& [id, request] : active_requests_) {
        if (request.stopping() || in_flight_.is_draining(id)) continue;
        const auto state = request.state();
        const auto prompt_size = request.input().prompt_token_ids.size();
        const auto begin = in_flight_.submitted_end(id, request.confirmed_kv_tokens());
        if (role_ == InstanceRole::Prefill) {
            if ((state != RequestState::Ready && state != RequestState::Prompt) || begin >= prompt_size) continue;
            candidates.push_back({request, begin, std::min(prompt_size, begin + chunk_limit)});
        } else {
            if (state != RequestState::Ready && state != RequestState::Decode) continue;
            const auto max_end = prompt_size + request.input().max_new_tokens;
            if (begin >= max_end) continue;
            candidates.push_back({request, begin, max_end});
        }
    }
    if (candidates.empty()) return std::nullopt;

    StepPlan plan{step_id, role_ == InstanceRole::Prefill ? StepKind::Prefill : StepKind::Decode, {}};
    for (const auto& item : policy_.select_batch(candidates, {args_.max_batch_size, args_.max_batch_tokens})) {
        const auto& req = item.request.get();
        const auto& id = req.input().request_id;
        if (!kv_manager_->prepare(id, item.end)) break;
        const bool sample = role_ == InstanceRole::Decode || item.end == req.input().prompt_token_ids.size();
        plan.items.push_back({id, item.begin, item.end, sample});
    }
    if (plan.items.empty()) return std::nullopt;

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
    std::size_t running_reqs = 0;
    std::size_t running_tokens = 0;
    for (const auto& [_, req] : active_requests_) {
        if (req.state() == RequestState::Waiting) {
            ++out.waiting_requests;
        } else {
            ++running_reqs;
            running_tokens += req.input().prompt_token_ids.size() + req.generated_tokens().size();
        }
    }
    out.active_requests = active_requests_.size();
    out.domain_activity.push_back({running_reqs, running_tokens});
    return out;
}

}  // namespace laoyao::infer
