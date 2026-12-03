#pragma once

#include "scheduler/request/request_io/gateway_request.h"

#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <variant>
#include <vector>

namespace laoyao::infer {

// 每个推理实例由一个收发线程和一个 Scheduler 线程共享。
class RequestIO {
public:
    using InboundMessage = std::variant<GatewayRequest, CancelRequest>;

    // wake_scheduler 只发送唤醒信号，实际取件仍在调度线程中进行。
    explicit RequestIO(std::function<void()> wake_scheduler = {});

    // 收发线程调用。服务关闭后，提交和取消返回 false。
    [[nodiscard]] bool try_submit(GatewayRequest&& request);
    [[nodiscard]] bool try_cancel(CancelRequest&& cancel);
    [[nodiscard]] std::vector<RequestOutput> take_outputs();

    // Scheduler 线程调用。空轮也使用新的 step_id，重复或过期的编号返回空批次。
    [[nodiscard]] std::vector<InboundMessage> take_for_step(std::uint64_t step_id);
    // 实例停机后丢弃晚到的输出，调用方可继续收尾。
    void enqueue_output(RequestOutput output);

private:
    friend class RequestServer;
    enum class ServerState { Idle, Running, Closed };
    bool attach_server(std::function<void()> wake);
    void release_server(ServerState next);

    template <class T>
    bool push_input(T&& message);

    std::mutex inbound_mutex_;
    std::vector<InboundMessage> inbound_;
    std::optional<std::uint64_t> last_step_;
    std::function<void()> wake_scheduler_;
    std::mutex outbound_mutex_;
    std::vector<RequestOutput> outbound_;
    std::function<void()> wake_server_;
    // 两个方向分别加锁，更新服务状态时同时持有两把锁。
    ServerState server_state_ = ServerState::Idle;
};

}  // namespace laoyao::infer
