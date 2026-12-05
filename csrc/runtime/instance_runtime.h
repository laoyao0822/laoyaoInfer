#pragma once

#include "config/server_args.h"
#include "engine/engine.h"
#include "kv_manager/kv_manager.h"
#include "runtime/wakeup_signal.h"
#include "scheduler/request/request_io/request_io.h"
#include "scheduler/request/request_io/server/request_server.h"
#include "scheduler/scheduler.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace laoyao::infer {

// 单个推理实例的运行时容器，统一管理模块装配、控制线程事件循环与优雅停机。
class InstanceRuntime {
public:
    // 轻量构造（无 Engine，兼容纯调度/接入层测试）。
    explicit InstanceRuntime(ServerArgs args = {}, KVManager* kv_manager = nullptr);
    // 完整实例构造：由 start() 先执行 Engine 显存握手建池，再反建 KVManager/Scheduler 并启动 gRPC 服务。
    InstanceRuntime(ServerArgs args, std::unique_ptr<WorkerChannel> worker_channel,
                    std::string cache_namespace = "default", Engine::PlannerFactory planner_factory = {});
    ~InstanceRuntime();
    InstanceRuntime(const InstanceRuntime&) = delete;
    InstanceRuntime& operator=(const InstanceRuntime&) = delete;

    // 仅完成 Engine 启动握手与 KVManager/Scheduler 装配（幂等；不启动 gRPC 监听）。
    void start_engine();
    // 启动实例（若有 Engine 先握手建池，再启动 gRPC 收发服务；0 端口时可通过 bound_port 获取实际端口）。
    [[nodiscard]] bool start(int* bound_port = nullptr);
    // 在控制线程运行事件循环，收到 stop() 或 Worker 崩溃后按顺序停止收发服务并安全收尾。
    void run();
    // 线程安全地请求停机并唤醒控制循环。
    void stop();

    RequestIO& io() { return io_; }
    const Scheduler& scheduler() const { return *scheduler_; }
    const Engine* engine() const { return engine_.get(); }
    const KVManager* kv_manager() const { return kv_manager_; }

private:
    bool drain_engine_results();
    bool stop_if_unhealthy();
    bool drive_once();

    ServerArgs args_;
    WakeupSignal wakeup_;
    RequestIO io_;
    RequestServer server_;
    std::unique_ptr<Engine> engine_;
    std::unique_ptr<KVManager> owned_kv_manager_;
    KVManager* kv_manager_ = nullptr;
    std::optional<Scheduler> scheduler_;
    std::uint64_t next_cleanup_step_id_ = 1;
};

}  // namespace laoyao::infer
