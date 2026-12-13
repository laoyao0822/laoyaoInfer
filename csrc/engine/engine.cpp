#include "engine/engine.h"

#include "engine/planner/cp_planner.h"
#include "engine/planner/ep_meta_planner.h"
#include "engine/planner/kv_delta_planner.h"
#include "engine/planner/kv_transfer_planner.h"

#include <stdexcept>
#include <utility>

namespace laoyao::infer {

Engine::Engine(ParallelTopology topology, std::unique_ptr<WorkerChannel> channel, std::string cache_namespace,
               PlannerFactory planner_factory, EngineObserver* observer)
    : topology_(topology),
      channel_(std::move(channel)),
      cache_namespace_(std::move(cache_namespace)),
      planner_factory_(std::move(planner_factory)),
      observer_(observer),
      results_(topology, observer) {
    if (!channel_) throw std::invalid_argument("Engine requires non-null WorkerChannel");
}

Engine::~Engine() { shutdown(); }

void Engine::set_wakeup(WorkerChannel::WakeupCallback callback) { channel_->set_wakeup(std::move(callback)); }

KVLayout Engine::start() {
    if (started_) throw std::logic_error("Engine has already started");
    if (shutdown_) throw std::logic_error("Engine has already shut down");

    const auto specs = channel_->handshake_probe();
    auto built = KVPoolBuilder::build(topology_, cache_namespace_, specs);
    bindings_ = built.bindings;
    worker_plans_ = built.worker_plans;
    group_specs_ = std::move(built.group_specs);

    std::vector<std::unique_ptr<StepPlanner>> planners;
    if (planner_factory_) {
        planners = planner_factory_(topology_, std::move(built.bindings));
    } else {
        if (topology_.args().cp_size > 1) {
            planners.push_back(std::make_unique<CpPlanner>());
        }
        planners.push_back(std::make_unique<KvDeltaPlanner>(built.bindings));
        planners.push_back(std::make_unique<KvTransferPlanner>(std::move(built.bindings)));
        if (topology_.lockstep_group_size() > 1) {
            planners.push_back(std::make_unique<EpMetaPlanner>());
        }
    }
    StepPlanPipeline pipeline(topology_, std::move(planners));

    channel_->init_kv(built.worker_plans, built.shared_regions);
    pipeline_.emplace(std::move(pipeline));
    started_ = true;
    return std::move(built.kv_layout);
}

void Engine::submit(const StepPlan& plan, const KVManager& kv_manager) {
    if (!started_ || !pipeline_) throw std::logic_error("Engine must be started before submit");
    if (shutdown_) throw std::logic_error("Engine has already shut down");
    if (plan.items.empty() && plan.migrations.empty()) throw std::invalid_argument("StepPlan must not be empty");

    record_channel_error();
    std::vector<ExecutionPlan> exec_plans;
    if (!fatal_error_) {
        exec_plans = pipeline_->plan_step(plan, kv_manager);
        if (observer_) {
            std::size_t dummy_count = 0;
            for (const auto& exec : exec_plans) {
                if (topology_.is_output_rank(exec.rank) && exec.kind == ExecutionKind::Dummy) ++dummy_count;
            }
            if (dummy_count > 0) observer_->on_dummy_steps(dummy_count);
        }
        dispatch_safe(exec_plans);
    }
    results_.track_step(plan, exec_plans);
}

void Engine::submit_cleanup(std::uint64_t step_id, std::span<const std::string> finished_ids) {
    if (!started_ || !pipeline_) throw std::logic_error("Engine must be started before submit_cleanup");
    if (shutdown_) return;

    record_channel_error();
    if (!fatal_error_) dispatch_safe(pipeline_->plan_cleanup(step_id, finished_ids));
}

void Engine::submit_dummy(std::uint64_t step_id, std::span<const std::string> finished_ids) {
    if (!started_ || !pipeline_) throw std::logic_error("Engine must be started before submit_dummy");
    if (shutdown_) return;

    record_channel_error();
    if (!fatal_error_) {
        if (observer_) observer_->on_dummy_steps(topology_.dp_size());
        dispatch_safe(pipeline_->plan_dummy(step_id, finished_ids));
    }
}

std::optional<StepResult> Engine::poll_result() {
    while (auto out = channel_->try_recv_output()) results_.push_output(std::move(*out));
    record_channel_error();
    if (!fatal_error_ && results_.protocol_error()) fatal_error_ = results_.protocol_error();
    auto res = results_.try_pop_result(fatal_error_.has_value());
    if (!fatal_error_ && results_.protocol_error()) fatal_error_ = results_.protocol_error();
    return res;
}

void Engine::shutdown() {
    if (shutdown_) return;
    shutdown_ = true;
    channel_->shutdown();
}

std::optional<std::string> Engine::error() const {
    if (fatal_error_) return fatal_error_;
    if (results_.protocol_error()) return results_.protocol_error();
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

}  // namespace laoyao::infer
