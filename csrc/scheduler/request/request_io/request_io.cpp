#include "scheduler/request/request_io/request_io.h"

#include <chrono>
#include <utility>

namespace laoyao::infer {

RequestIO::RequestIO(std::function<void()> wake_scheduler) : wake_scheduler_(std::move(wake_scheduler)) {}

template <class T>
bool RequestIO::push_input(T&& message) {
    {
        std::lock_guard lock(inbound_mutex_);
        if (server_state_ == ServerState::Closed) return false;
        inbound_.emplace_back(std::forward<T>(message));
    }
    if (wake_scheduler_) wake_scheduler_();
    return true;
}

bool RequestIO::try_submit(GatewayRequest&& request) {
    using Clock = std::chrono::steady_clock;
    if (request.received_at == Clock::time_point::min()) request.received_at = Clock::now();
    return push_input(std::move(request));
}

bool RequestIO::try_cancel(CancelRequest&& cancel) {
    return push_input(std::move(cancel));
}

std::vector<RequestIO::InboundMessage> RequestIO::take_for_step(std::uint64_t step_id) {
    if (last_step_ && step_id <= *last_step_) return {};
    last_step_ = step_id;
    std::lock_guard lock(inbound_mutex_);
    // 整批移交给 Scheduler，此后入队的消息留到下一步。
    return std::exchange(inbound_, {});
}

void RequestIO::enqueue_output(RequestOutput output) {
    std::lock_guard lock(outbound_mutex_);
    if (server_state_ == ServerState::Closed) return;
    outbound_.push_back(std::move(output));
    if (wake_server_) wake_server_();
}

std::vector<RequestOutput> RequestIO::take_outputs() {
    std::lock_guard lock(outbound_mutex_);
    return std::exchange(outbound_, {});
}

bool RequestIO::attach_server(std::function<void()> wake) {
    std::scoped_lock lock(inbound_mutex_, outbound_mutex_);
    if (server_state_ != ServerState::Idle) return false;
    wake_server_ = std::move(wake);
    server_state_ = ServerState::Running;
    return true;
}

void RequestIO::release_server(ServerState next) {
    std::vector<RequestOutput> discarded;
    {
        std::scoped_lock lock(inbound_mutex_, outbound_mutex_);
        wake_server_ = {};
        server_state_ = next;
        if (next == ServerState::Closed) outbound_.swap(discarded);
    }
    if (next == ServerState::Closed && wake_scheduler_) wake_scheduler_();
}

}  // namespace laoyao::infer
