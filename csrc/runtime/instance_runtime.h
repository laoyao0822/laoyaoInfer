#pragma once

#include "config/server_args.h"
#include "runtime/wakeup_signal.h"
#include "scheduler/request/request_io/request_io.h"
#include "scheduler/request/request_io/server/request_server.h"
#include "scheduler/scheduler.h"

namespace laoyao::infer {

class KVManager;

// 单个推理实例的运行时容器，统一管理模块装配、控制线程事件循环与优雅停机。
class InstanceRuntime {
public:
    explicit InstanceRuntime(ServerArgs args = {}, KVManager* kv_manager = nullptr);
    ~InstanceRuntime();
    InstanceRuntime(const InstanceRuntime&) = delete;
    InstanceRuntime& operator=(const InstanceRuntime&) = delete;

    // 启动 gRPC 收发服务（使用 0 端口时可通过 bound_port 获取实际端口）。
    [[nodiscard]] bool start(int* bound_port = nullptr);
    // 在控制线程运行事件循环，收到 stop() 后按顺序停止收发服务并排空最后取消消息。
    void run();
    // 线程安全地请求停机并唤醒控制循环。
    void stop();

    RequestIO& io() { return io_; }
    const Scheduler& scheduler() const { return scheduler_; }

private:
    ServerArgs args_;
    WakeupSignal wakeup_;
    RequestIO io_;
    RequestServer server_;
    Scheduler scheduler_;
};

}  // namespace laoyao::infer
