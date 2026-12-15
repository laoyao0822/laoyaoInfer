#include "scheduler/scheduler.h"

#include "kv_manager/kv_lease/migration_lease.h"
#include "kv_manager/kv_manager.h"
#include "scheduler/request/request_io/request_io.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>

namespace laoyao::infer {

Scheduler::Scheduler(RequestIO& request_io, SchedulerArgs args, InstanceRole role, KVManager* kv_manager,
                     SchedulerObserver* observer, std::size_t dp_size, bool enable_watermark,
                     KVTransferCoordinator* transfer, std::size_t num_speculative_tokens,
                     std::size_t max_domain_active_requests)
    : request_io_(request_io),
      args_(args),
      role_(role),
      kv_manager_(kv_manager),
      observer_(observer),
      transfer_(transfer),
      policy_(args.schedule_policy),
      router_(role, args.dp_balance_policy, dp_size,
              kv_manager ? kv_manager->pool_metas() : std::span<const PoolMeta>{}),
      enable_watermark_(enable_watermark),
      decode_step_tokens_(1 + num_speculative_tokens),
      domain_cap_(max_domain_active_requests > 0 ? max_domain_active_requests : args.max_batch_size) {
    validate_scheduler_args(args_);
    if (domain_cap_ > args_.max_batch_size) {
        throw std::invalid_argument("Scheduler max_domain_active_requests must not exceed scheduler.max_batch_size");
    }
    if (args_.max_batch_tokens < decode_step_tokens_) {
        throw std::invalid_argument("scheduler.max_batch_tokens must be >= 1 + num_speculative_tokens");
    }
}

std::vector<std::size_t> Scheduler::domain_remaining_slots() const {
    std::vector<std::size_t> slots(router_.dp_size(), 0);
    for (const auto& [id, req] : active_requests_) {
        if (req.state() != RequestState::Waiting || pulling_requests_.contains(id)) {
            ++slots[router_.domain_of(id).value_or(0)];
        }
    }
    for (auto& count : slots) count = count < domain_cap_ ? domain_cap_ - count : 0;
    return slots;
}

std::vector<BatchItem> Scheduler::select_batch(std::span<const Candidate> candidates, BatchBudget budget) const {
    return policy_.select_batch(candidates, budget, role_ != InstanceRole::Decode);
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
    return build_step_plan(step_id, domain_loads, std::move(migrations));
}

void Scheduler::apply_result(StepResult result) {
    if (!result.step_id) {
        if (!result.items.empty()) {
            throw std::invalid_argument("transfer-only StepResult must have empty items");
        }
        if (!result.completed_transfers.empty()) settle_migrations(result.completed_transfers);
        return;
    }
    const auto accepted = in_flight_.complete(std::move(result));
    if (!accepted.completed_transfers.empty()) {
        settle_migrations(accepted.completed_transfers);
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
        const bool was_decode = request->state() == RequestState::Decode;
        auto update = request->confirm_computation(item.confirmed_end, item.output_tokens);
        if (!update.accepted) continue;
        if (observer_ && !item.output_tokens.empty()) observer_->on_tokens_generated(item.output_tokens.size());
        const bool is_terminal = request->finish_reason().has_value();
        if (kv_manager_) {
            bool need_confirm = !was_decode || is_terminal;
            if (!need_confirm) {
                const auto wm = decode_watermarks_.find(item.request_id);
                need_confirm = wm == decode_watermarks_.end() || item.confirmed_end >= wm->second.confirm_at;
            }
            if (need_confirm) {
                confirm_kv(*request, item.confirmed_end, is_terminal);
                if (was_decode && !is_terminal) refresh_decode_watermark(item.request_id);
            }
        }
        if (update.output) request_io_.enqueue_output(std::move(*update.output));
        if (is_terminal) in_flight_.mark_draining(item.request_id);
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

void Scheduler::settle_migrations(std::span<const TransferResult> results) {
    auto taken = in_flight_.take_completed_migrations(results);
    if (taken.empty()) return;
    std::vector<KVManager::MigrationCompletion> completions;
    completions.reserve(taken.size());
    for (auto& [lease, ok] : taken) {
        completions.push_back({std::move(lease), ok});
    }
    (void)kv_manager_->exchange({}, {}, {}, completions);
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
                const bool want_pull =
                    transfer_ && !pull_done_fallback_.contains(id) &&
                    (request.input().remote_kv.has_value() ||
                     (role_ == InstanceRole::Decode && transfer_->accepts_synthetic_pull()));
                if (want_pull) {
                    if (!pulling_requests_.contains(id)) waiting_pull.push_back(&request);
                } else if (role_ == InstanceRole::Decode) {
                    // 纯 Decode 实例需提前经 exchange() 核验本地前缀是否已覆盖完整 prompt；
                    // Prefill / Hybrid 本地新请求留在 WAITING，推迟到 build_step_plan() 经批量 prepare 原子准入。
                    waiting_kv.push_back(&request);
                }
            }
        }
    }

    for (const auto& id : released) {
        router_.unbind(id);
        decode_watermarks_.erase(id);
        pull_done_fallback_.erase(id);
        pending_handoff_tokens_.erase(id);
        if (dispatched_requests_.erase(id) > 0) pending_finished_.push_back(id);
    }

    std::vector<KVManager::Request> kv_requests;
    std::vector<std::vector<MultimodalSpan>> kv_mm_spans;
    if (kv_manager_ && !waiting_kv.empty()) {
        const auto remaining = domain_remaining_slots();
        const auto routed = router_.route_waiting(std::move(waiting_kv), domain_loads, *kv_manager_,
                                                  std::numeric_limits<std::size_t>::max(), false, remaining);
        kv_requests.reserve(routed.size());
        kv_mm_spans.reserve(routed.size());
        for (const auto& entry : routed) {
            const auto& in = entry.request->input();
            kv_mm_spans.push_back(extract_multimodal_spans(in.multimodal_items));
            KVManager::Request req{in.request_id, in.prompt_token_ids, {}, router_.allowed_pools(entry.domain_id)};
            req.mm_spans = kv_mm_spans.back();
            kv_requests.push_back(std::move(req));
        }
    }

    const bool plan_watermark =
        enable_watermark_ && allow_watermark && in_flight_.in_flight_migration_count() == 0;

    std::vector<std::shared_ptr<const MigrationLease>> migrations;
    if (kv_manager_ && (!kv_requests.empty() || !released.empty() || plan_watermark)) {
        auto batch = kv_manager_->exchange(kv_requests, {}, released, {}, plan_watermark);
        for (const auto& id : released) (void)active_requests_.erase_finished(id);
        for (std::size_t i = 0; i < kv_requests.size(); ++i) {
            auto* request = active_requests_.find(kv_requests[i].request_id);
            const auto prompt_size = request->input().prompt_token_ids.size();
            const auto matched = batch.grants[i].matched_tokens;
            if (matched == prompt_size) {
                pull_done_fallback_.erase(kv_requests[i].request_id);
                if (observer_) observer_->on_request_admitted(prompt_size);
                if (auto update = request->admit(prompt_size); update.output) {
                    request_io_.enqueue_output(std::move(*update.output));
                }
            } else {
                (void)request->confirm_prefix(matched);
            }
        }
        migrations = std::move(batch.migrations);
    } else {
        for (const auto& id : released) (void)active_requests_.erase_finished(id);
    }

    if (transfer_ && kv_manager_ && !waiting_pull.empty()) {
        // 按单 DP 域并发槽位上限限流准入，满域请求留在 Waiting 排队，防止超出 RequestSlots 或 CUDA Graph 上限。
        const auto remaining = domain_remaining_slots();
        for (const auto& entry : router_.route_waiting(std::move(waiting_pull), domain_loads, *kv_manager_,
                                                       std::numeric_limits<std::size_t>::max(), false, remaining)) {
            const auto& in = entry.request->input();
            const auto mm_spans = extract_multimodal_spans(in.multimodal_items);
            const RemoteKVHint hint = in.remote_kv.value_or(RemoteKVHint{});
            transfer_->submit_pull(in.request_id, hint, in.prompt_token_ids,
                                   router_.allowed_pools(entry.domain_id), router_.target_pools(entry.domain_id),
                                   mm_spans);
            pulling_requests_.insert(in.request_id);
        }
    }
    return migrations;
}

void Scheduler::admit_domain_batches(StepKind kind, std::span<const std::vector<Candidate>> by_domain, StepPlan& plan,
                                     std::vector<std::shared_ptr<const MigrationLease>>& promotions,
                                     std::unordered_map<std::string, std::size_t>& admitted_waiting_ready) {
    plan.kind = kind;
    const bool is_prefill = kind == StepKind::Prefill;
    for (std::size_t dp = 0; dp < by_domain.size(); ++dp) {
        if (by_domain[dp].empty()) continue;
        const auto selected =
            policy_.select_batch(by_domain[dp], {domain_cap_, args_.max_batch_tokens}, is_prefill);
        const auto targets = router_.target_pools(dp);
        if (is_prefill) {
            std::vector<KVManager::StepRequest> step_reqs;
            std::vector<std::vector<MultimodalSpan>> step_mm_spans;
            step_reqs.reserve(selected.size());
            step_mm_spans.reserve(selected.size());
            const auto allowed = router_.allowed_pools(dp);
            for (const auto& item : selected) {
                const auto& req = item.request.get();
                KVManager::StepRequest sr{req.input().request_id, item.begin, item.end};
                sr.is_prefill = true;
                if (req.state() == RequestState::Waiting) {
                    sr.prompt_tokens = req.input().prompt_token_ids;
                    sr.allowed_pools = allowed;
                    step_mm_spans.push_back(extract_multimodal_spans(req.input().multimodal_items));
                    sr.mm_spans = step_mm_spans.back();
                }
                step_reqs.push_back(std::move(sr));
            }
            const auto prep = kv_manager_->prepare(step_reqs, targets, &promotions);
            for (std::size_t i = 0; i < prep.admitted; ++i) {
                const auto& item = selected[i];
                const auto& req = item.request.get();
                const auto prompt_size = req.input().prompt_token_ids.size();
                auto begin = item.begin;
                if (req.state() == RequestState::Waiting) {
                    const auto ready = prompt_size == 0 ? 0 : std::min(prep.matched_tokens[i], prompt_size - 1);
                    admitted_waiting_ready.emplace(req.input().request_id, ready);
                    begin = ready;
                }
                plan.items.push_back({req.input().request_id, begin, item.end, item.end == prompt_size, {dp}});
            }
            continue;
        }

        // Decode 按页水位快路径：本步与下一步均在已备槽范围内则零 KVManager 交互；
        // 仅当本步已覆盖而下一步将溢页时，best-effort 提前 1 步预备下一页；本步超界或首步走必选准入。
        std::vector<KVManager::StepRequest> mandatory_reqs;
        std::vector<std::size_t> mandatory_indices;
        std::vector<KVManager::StepRequest> prealloc_reqs;
        std::vector<bool> admitted_mask(selected.size(), true);

        for (std::size_t i = 0; i < selected.size(); ++i) {
            const auto& item = selected[i];
            const auto& req = item.request.get();
            const auto& id = req.input().request_id;
            const auto wm = decode_watermarks_.find(id);
            if (wm == decode_watermarks_.end() || item.end > wm->second.prepared_until) {
                mandatory_reqs.push_back(
                    KVManager::StepRequest{.request_id = id, .begin = item.begin, .end = item.end, .is_prefill = false});
                mandatory_indices.push_back(i);
                continue;
            }
            const auto max_end =
                req.confirmed_kv_tokens() + (req.input().max_new_tokens - req.generated_tokens().size());
            const auto next_end = std::min(max_end, item.end + decode_step_tokens_);
            if (next_end > wm->second.prepared_until) {
                prealloc_reqs.push_back(
                    KVManager::StepRequest{.request_id = id, .begin = item.begin, .end = next_end, .is_prefill = false});
            }
        }

        bool mandatory_oom = false;
        if (!mandatory_reqs.empty()) {
            const auto prep = kv_manager_->prepare(mandatory_reqs, targets, &promotions);
            for (std::size_t k = 0; k < prep.admitted; ++k) {
                refresh_decode_watermark(mandatory_reqs[k].request_id);
            }
            for (std::size_t k = prep.admitted; k < mandatory_reqs.size(); ++k) {
                admitted_mask[mandatory_indices[k]] = false;
                mandatory_oom = true;
            }
        }
        if (!prealloc_reqs.empty() && !mandatory_oom) {
            const auto pre_prep = kv_manager_->prepare(prealloc_reqs, targets, &promotions);
            for (std::size_t k = 0; k < pre_prep.admitted; ++k) {
                refresh_decode_watermark(prealloc_reqs[k].request_id);
            }
        }
        for (std::size_t i = 0; i < selected.size(); ++i) {
            if (!admitted_mask[i]) continue;
            const auto& item = selected[i];
            plan.items.push_back({item.request.get().input().request_id, item.begin, item.end, true, {dp}});
        }
    }
}

void Scheduler::commit_plan_requests(StepPlan& plan,
                                     const std::unordered_map<std::string, std::size_t>& admitted_waiting_ready) {
    for (const auto& item : plan.items) {
        auto* request = active_requests_.find(item.request_id);
        const auto& input = request->input();
        if (request->state() == RequestState::Waiting) {
            pull_done_fallback_.erase(input.request_id);
            if (observer_) observer_->on_request_admitted(input.prompt_token_ids.size());
            if (auto update = request->admit(admitted_waiting_ready.at(input.request_id)); update.output) {
                request_io_.enqueue_output(std::move(*update.output));
            }
        }
        if (request->state() != RequestState::Ready) continue;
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
                                     input.eos_token_ids, initial_decode_token, input.sampling,
                                     plan.kind == StepKind::Prefill ? input.multimodal_items
                                                                    : std::vector<MultimodalItem>{}});
        dispatched_requests_.insert(input.request_id);
        if (plan.kind == StepKind::Prefill) (void)request->begin_prefill();
        else (void)request->begin_decode(handoff);
    }
}

std::optional<StepPlan> Scheduler::build_step_plan(std::uint64_t step_id, std::span<const DomainLoad> domain_loads,
                                                   std::vector<std::shared_ptr<const MigrationLease>> migrations) {
    const auto dp_size = router_.dp_size();
    std::vector<std::vector<Candidate>> prefill_by_domain(dp_size);
    std::vector<std::vector<Candidate>> decode_by_domain(dp_size);
    std::vector<const ActiveRequest*> waiting_prefill;
    const auto chunk_limit = std::min(args_.chunked_prefill_size, args_.max_batch_tokens);
    bool any_prefill = false;
    bool any_decode = false;
    for (const auto& [id, request] : active_requests_) {
        if (request.stopping() || in_flight_.is_draining(id)) continue;
        const auto state = request.state();
        const auto prompt_size = request.input().prompt_token_ids.size();
        if (role_ != InstanceRole::Decode && state == RequestState::Waiting) {
            if (request.input().max_new_tokens > 0 &&
                !(transfer_ && request.input().remote_kv && !pull_done_fallback_.contains(id))) {
                waiting_prefill.push_back(&request);
            }
            continue;
        }
        const auto begin = in_flight_.submitted_end(id, request.confirmed_kv_tokens(), decode_step_tokens_);
        const auto dp = router_.domain_of(id).value_or(0);
        if (role_ != InstanceRole::Decode && (state == RequestState::Ready || state == RequestState::Prompt) &&
            begin < prompt_size) {
            prefill_by_domain[dp].push_back({request, begin, std::min(prompt_size, begin + chunk_limit)});
            any_prefill = true;
        } else if (role_ != InstanceRole::Prefill &&
                   (state == RequestState::Decode || (state == RequestState::Ready && begin == prompt_size))) {
            const auto max_end =
                request.confirmed_kv_tokens() + (request.input().max_new_tokens - request.generated_tokens().size());
            if (begin >= max_end) continue;
            decode_by_domain[dp].push_back({request, begin, std::min(max_end, begin + decode_step_tokens_)});
            any_decode = true;
        }
    }
    const auto remaining = domain_remaining_slots();
    const bool any_slot = std::ranges::any_of(remaining, [](std::size_t r) { return r > 0; });
    const bool has_prefill = any_prefill || (any_slot && !waiting_prefill.empty());
    if (!has_prefill && !any_decode && migrations.empty()) return std::nullopt;

    std::vector<std::shared_ptr<const MigrationLease>> promotions;
    std::unordered_map<std::string, std::size_t> admitted_waiting_ready;
    StepPlan plan{step_id, role_ == InstanceRole::Decode ? StepKind::Decode : StepKind::Prefill, {}};

    // Prefill-First：有待算 Prefill（且尚有域空位放行 Waiting）时优先推进；满域或满池时自动转排 Decode 腾槽/腾显存。
    if (has_prefill) {
        std::vector<RoutedWaiting> probed;
        if (any_slot && !waiting_prefill.empty()) {
            probed = router_.route_waiting(waiting_prefill, domain_loads, *kv_manager_, domain_cap_ * dp_size,
                                           /*probe_matched=*/true, remaining);
        }
        for (const auto& entry : probed) {
            const auto prompt_size = entry.request->input().prompt_token_ids.size();
            const auto ready = prompt_size == 0 ? 0 : std::min(entry.matched_tokens, prompt_size - 1);
            if (ready < prompt_size) {
                prefill_by_domain[entry.domain_id].push_back(
                    {*entry.request, ready, std::min(prompt_size, ready + chunk_limit)});
            }
        }
        admit_domain_batches(StepKind::Prefill, prefill_by_domain, plan, promotions, admitted_waiting_ready);
        for (const auto& entry : probed) {
            const auto& id = entry.request->input().request_id;
            if (entry.newly_bound && !admitted_waiting_ready.contains(id)) router_.unbind(id);
        }
        if (plan.items.empty() && role_ == InstanceRole::Hybrid && any_decode) {
            admit_domain_batches(StepKind::Decode, decode_by_domain, plan, promotions, admitted_waiting_ready);
        }
    } else if (any_decode) {
        admit_domain_batches(StepKind::Decode, decode_by_domain, plan, promotions, admitted_waiting_ready);
    }

    // Promote（H2D）排在 Demote（D2H）之前，确保同一步内先升迁热页、前向计算、再降级冷页。
    plan.migrations = std::move(promotions);
    plan.migrations.insert(plan.migrations.end(), std::make_move_iterator(migrations.begin()),
                           std::make_move_iterator(migrations.end()));
    if (plan.items.empty() && plan.migrations.empty()) return std::nullopt;

    commit_plan_requests(plan, admitted_waiting_ready);
    plan.finished_request_ids = take_finished_request_ids();
    in_flight_.submit(plan);
    return plan;
}

void Scheduler::confirm_kv(const ActiveRequest& request, std::size_t confirmed_end, bool is_terminal) {
    const auto& prompt = request.input().prompt_token_ids;
    if (confirmed_end <= prompt.size()) {
        kv_manager_->confirm(request.input().request_id, std::span(prompt).first(confirmed_end), is_terminal);
        return;
    }
    std::vector<TokenId> inputs;
    inputs.reserve(confirmed_end);
    inputs.insert(inputs.end(), prompt.begin(), prompt.end());
    const auto generated = request.generated_tokens();
    const auto extra = std::min(confirmed_end - prompt.size(), generated.size());
    inputs.insert(inputs.end(), generated.begin(), generated.begin() + static_cast<std::ptrdiff_t>(extra));
    // 仅当 EOS 未中途截断确认区间时允许 LinearState 走终态工作槽直出，避免将已推进更远的工作槽误发给较早边界。
    kv_manager_->confirm(request.input().request_id, inputs, is_terminal && inputs.size() == confirmed_end);
}

void Scheduler::refresh_decode_watermark(const std::string& request_id) {
    if (!kv_manager_) return;
    if (const auto* kv = kv_manager_->find_request(request_id)) {
        decode_watermarks_[request_id] = {kv->decode_prepared_until(), kv->decode_confirm_at()};
    }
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
