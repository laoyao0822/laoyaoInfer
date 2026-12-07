#include "engine/worker_channel/in_process_worker_channel.h"

#include <stdexcept>
#include <utility>

namespace laoyao::infer {

InProcessWorkerChannel::InProcessWorkerChannel(std::vector<WorkerSpec> specs, DispatchHandler on_dispatch)
    : specs_(std::move(specs)), on_dispatch_(std::move(on_dispatch)) {}

void InProcessWorkerChannel::set_dispatch_handler(DispatchHandler on_dispatch) {
    std::lock_guard lock(mutex_);
    on_dispatch_ = std::move(on_dispatch);
}

void InProcessWorkerChannel::set_wakeup(WakeupCallback callback) {
    std::lock_guard lock(mutex_);
    wakeup_ = std::move(callback);
}

std::vector<WorkerSpec> InProcessWorkerChannel::handshake_probe() {
    std::lock_guard lock(mutex_);
    if (shutdown_) throw std::logic_error("WorkerChannel has been shut down");
    if (error_) throw std::runtime_error(*error_);
    return specs_;
}

void InProcessWorkerChannel::init_kv(std::span<const KVInitPlan> plans,
                                     std::span<const SharedRegionSpec> shared_regions) {
    (void)shared_regions;
    std::lock_guard lock(mutex_);
    if (shutdown_) throw std::logic_error("WorkerChannel has been shut down");
    if (error_) throw std::runtime_error(*error_);
    init_plans_.assign(plans.begin(), plans.end());
}

void InProcessWorkerChannel::dispatch(std::span<const ExecutionPlan> plans) {
    DispatchHandler handler;
    {
        std::lock_guard lock(mutex_);
        if (shutdown_) throw std::logic_error("WorkerChannel has been shut down");
        if (error_) throw std::runtime_error(*error_);
        handler = on_dispatch_;
    }
    if (handler) handler(plans);
}

std::optional<WorkerOutput> InProcessWorkerChannel::try_recv_output() {
    std::lock_guard lock(mutex_);
    if (outputs_.empty()) return std::nullopt;
    auto output = std::move(outputs_.front());
    outputs_.pop_front();
    return output;
}

std::optional<std::string> InProcessWorkerChannel::worker_error() const {
    std::lock_guard lock(mutex_);
    return error_;
}

void InProcessWorkerChannel::shutdown() {
    std::lock_guard lock(mutex_);
    shutdown_ = true;
}

void InProcessWorkerChannel::push_output(WorkerOutput output) {
    WakeupCallback cb;
    {
        std::lock_guard lock(mutex_);
        outputs_.push_back(std::move(output));
        cb = wakeup_;
    }
    if (cb) cb();
}

void InProcessWorkerChannel::report_error(std::string message) {
    WakeupCallback cb;
    {
        std::lock_guard lock(mutex_);
        if (!error_) error_ = std::move(message);
        cb = wakeup_;
    }
    if (cb) cb();
}

std::vector<KVInitPlan> InProcessWorkerChannel::init_plans() const {
    std::lock_guard lock(mutex_);
    return init_plans_;
}

bool InProcessWorkerChannel::is_shutdown() const {
    std::lock_guard lock(mutex_);
    return shutdown_;
}

}  // namespace laoyao::infer
