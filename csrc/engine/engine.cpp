#include "engine/engine.h"

#include "engine/planner/kv_delta_planner.h"

#include <stdexcept>
#include <utility>

namespace laoyao::infer {

Engine::Engine(ParallelTopology topology, std::unique_ptr<WorkerChannel> channel, std::string cache_namespace,
               PlannerFactory planner_factory)
    : topology_(topology),
      channel_(std::move(channel)),
      cache_namespace_(std::move(cache_namespace)),
      planner_factory_(std::move(planner_factory)) {
    if (!channel_) throw std::invalid_argument("Engine requires non-null WorkerChannel");
}

Engine::~Engine() { shutdown(); }

void Engine::set_wakeup(WorkerChannel::WakeupCallback callback) { channel_->set_wakeup(std::move(callback)); }

KVLayout Engine::start() {
    if (started_) throw std::logic_error("Engine has already started");
    if (shutdown_) throw std::logic_error("Engine has already shut down");

    const auto specs = channel_->handshake_probe();
    auto built = KVPoolBuilder::build(topology_, cache_namespace_, specs);

    std::vector<std::unique_ptr<StepPlanner>> planners;
    if (planner_factory_) {
        planners = planner_factory_(topology_, std::move(built.bindings));
    } else {
        planners.push_back(std::make_unique<KvDeltaPlanner>(std::move(built.bindings)));
    }
    StepPlanPipeline pipeline(topology_, std::move(planners));

    channel_->init_kv(built.worker_plans);
    pipeline_.emplace(std::move(pipeline));
    started_ = true;
    return std::move(built.kv_layout);
}

void Engine::submit(const StepPlan& plan, const KVManager& kv_manager) {
    if (!started_ || !pipeline_) throw std::logic_error("Engine must be started before submit");
    if (shutdown_) throw std::logic_error("Engine has already shut down");
    if (plan.items.empty()) throw std::invalid_argument("StepPlan must not be empty");

    PendingStep pending{.step_id = plan.step_id};
    pending.items.reserve(plan.items.size());
    for (const auto& item : plan.items) pending.items.push_back({item.request_id, item.end});

    record_channel_error();
    if (!fatal_error_) dispatch_safe(pipeline_->plan_step(plan, kv_manager));
    pending_steps_.push_back(std::move(pending));
    in_flight_count_.store(pending_steps_.size(), std::memory_order_release);
}

void Engine::submit_cleanup(std::uint64_t step_id, std::span<const std::string> finished_ids) {
    if (!started_ || !pipeline_) throw std::logic_error("Engine must be started before submit_cleanup");
    if (shutdown_ || finished_ids.empty()) return;

    record_channel_error();
    if (!fatal_error_) dispatch_safe(pipeline_->plan_cleanup(step_id, finished_ids));
}

void Engine::submit_dummy(std::uint64_t step_id, std::span<const std::string> finished_ids) {
    if (!started_ || !pipeline_) throw std::logic_error("Engine must be started before submit_dummy");
    if (shutdown_) return;

    record_channel_error();
    if (!fatal_error_) dispatch_safe(pipeline_->plan_dummy(step_id, finished_ids));
}

std::optional<StepResult> Engine::poll_result() {
    while (auto out = channel_->try_recv_output()) {
        if (out->rank != topology_.output_rank()) {
            if (!fatal_error_) fatal_error_ = "received WorkerOutput from non-output rank";
            continue;
        }
        if (!ready_outputs_.emplace(out->step_id, std::move(*out)).second && !fatal_error_) {
            fatal_error_ = "duplicate WorkerOutput for step";
        }
    }
    record_channel_error();

    if (pending_steps_.empty()) return std::nullopt;

    const auto next_step_id = pending_steps_.front().step_id;
    if (const auto it = ready_outputs_.find(next_step_id); it != ready_outputs_.end()) {
        auto pending = std::move(pending_steps_.front());
        pending_steps_.pop_front();
        in_flight_count_.store(pending_steps_.size(), std::memory_order_release);
        auto out = std::move(it->second);
        ready_outputs_.erase(it);
        return normalize_output(pending, std::move(out));
    }

    if (fatal_error_) {
        auto pending = std::move(pending_steps_.front());
        pending_steps_.pop_front();
        in_flight_count_.store(pending_steps_.size(), std::memory_order_release);
        return make_failed_result(pending);
    }
    return std::nullopt;
}

void Engine::shutdown() {
    if (shutdown_) return;
    shutdown_ = true;
    channel_->shutdown();
}

std::optional<std::string> Engine::error() const {
    if (fatal_error_) return fatal_error_;
    return channel_->worker_error();
}

void Engine::record_channel_error() {
    if (fatal_error_) return;
    if (auto err = channel_->worker_error()) fatal_error_ = std::move(*err);
}

void Engine::dispatch_safe(std::span<const ExecutionPlan> plans) {
    try {
        channel_->dispatch(plans);
    } catch (const std::runtime_error& err) {
        record_channel_error();
        if (!fatal_error_) fatal_error_ = err.what();
    }
}

StepResult Engine::normalize_output(const PendingStep& step, WorkerOutput output) {
    std::unordered_map<std::string, WorkerItemOutput*> by_id;
    by_id.reserve(output.items.size());
    for (auto& item : output.items) {
        if (!by_id.emplace(item.request_id, &item).second) {
            if (!fatal_error_) fatal_error_ = "duplicate request_id in WorkerOutput: " + item.request_id;
            return make_failed_result(step);
        }
    }

    StepResult result{.step_id = step.step_id};
    result.items.reserve(step.items.size());
    for (const auto& expected : step.items) {
        const auto it = by_id.find(expected.request_id);
        if (it == by_id.end()) {
            result.items.push_back(ItemResult{expected.request_id, 0, {}, /*failed=*/true});
            continue;
        }
        auto& item = *it->second;
        if (!item.failed && item.confirmed_end > expected.scheduled_end) {
            if (!fatal_error_) fatal_error_ = "WorkerOutput confirmed_end exceeded scheduled range";
            result.items.push_back(ItemResult{expected.request_id, 0, {}, /*failed=*/true});
            continue;
        }
        result.items.push_back(ItemResult{
            .request_id = expected.request_id,
            .confirmed_end = item.confirmed_end,
            .output_tokens = std::move(item.output_tokens),
            .failed = item.failed,
        });
    }
    return result;
}

StepResult Engine::make_failed_result(const PendingStep& step) {
    StepResult result{.step_id = step.step_id};
    result.items.reserve(step.items.size());
    for (const auto& expected : step.items) {
        result.items.push_back(ItemResult{expected.request_id, 0, {}, /*failed=*/true});
    }
    return result;
}

}  // namespace laoyao::infer
