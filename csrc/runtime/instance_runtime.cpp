#include "runtime/instance_runtime.h"

#include <stdexcept>
#include <utility>

namespace laoyao::infer {

InstanceRuntime::InstanceRuntime(ServerArgs args, KVManager* kv_manager)
    : args_(std::move(args)),
      io_([this] { wakeup_.notify(); }),
      server_(io_),
      kv_manager_(kv_manager) {
    scheduler_.emplace(io_, args_.scheduler, args_.role, kv_manager_);
}

InstanceRuntime::InstanceRuntime(ServerArgs args, std::unique_ptr<WorkerChannel> worker_channel,
                                 std::string cache_namespace, Engine::PlannerFactory planner_factory)
    : args_(std::move(args)),
      io_([this] { wakeup_.notify(); }),
      server_(io_),
      engine_(std::make_unique<Engine>(ParallelTopology(args_.parallel), std::move(worker_channel),
                                       std::move(cache_namespace), std::move(planner_factory))) {
    engine_->set_wakeup([this] { wakeup_.notify(); });
}

InstanceRuntime::~InstanceRuntime() {
    if (engine_) engine_->shutdown();
}

void InstanceRuntime::start_engine() {
    if (engine_ && !engine_->started()) {
        auto layout = engine_->start();
        owned_kv_manager_ = std::make_unique<KVManager>(std::move(layout));
        kv_manager_ = owned_kv_manager_.get();
        scheduler_.emplace(io_, args_.scheduler, args_.role, kv_manager_);
    }
}

bool InstanceRuntime::start(int* bound_port) {
    start_engine();
    if (!server_.start(args_.listen_address, bound_port)) {
        if (engine_) engine_->shutdown();
        return false;
    }
    return true;
}

bool InstanceRuntime::drain_engine_results() {
    if (!engine_ || !scheduler_) return false;
    bool progressed = false;
    while (auto result = engine_->poll_result()) {
        scheduler_->apply_result(std::move(*result));
        progressed = true;
    }
    return progressed;
}

bool InstanceRuntime::stop_if_unhealthy() {
    if (!engine_ || engine_->healthy()) return false;
    (void)drain_engine_results();
    wakeup_.stop();
    return true;
}

bool InstanceRuntime::drive_once() {
    bool progressed = drain_engine_results();
    if (stop_if_unhealthy()) return true;
    if (!scheduler_) return progressed;

    if (!engine_) return scheduler_->step().has_value() || progressed;

    while (auto plan = scheduler_->step()) {
        engine_->submit(*plan, *kv_manager_);
        progressed = true;
        if (stop_if_unhealthy()) return true;
    }

    if (const auto finished = scheduler_->take_finished_request_ids(); !finished.empty()) {
        engine_->submit_cleanup(next_cleanup_step_id_++, finished);
        progressed = true;
    }
    return progressed;
}

void InstanceRuntime::run() {
    if (engine_ && !engine_->started()) {
        throw std::logic_error("InstanceRuntime::start() must succeed before run()");
    }
    while (!wakeup_.stopped()) {
        wakeup_.clear();
        if (!drive_once()) wakeup_.wait();
    }
    server_.stop();
    if (engine_) {
        (void)drain_engine_results();
        engine_->shutdown();
    } else if (scheduler_) {
        (void)scheduler_->step();
    }
}

void InstanceRuntime::stop() { wakeup_.stop(); }

}  // namespace laoyao::infer
