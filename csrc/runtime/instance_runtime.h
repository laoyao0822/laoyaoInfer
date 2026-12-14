#pragma once

#include "config/server_args.h"
#include "engine/engine.h"
#include "kv_manager/kv_manager.h"
#include "kv_transfer/transfer_manager.h"
#include "monitor/instance_monitor.h"
#include "monitor/monitor_http_server.h"
#include "runtime/wakeup_signal.h"
#include "scheduler/request/request_io/request_io.h"
#include "scheduler/request/request_io/server/request_server.h"
#include "scheduler/scheduler.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace laoyao::infer {

// 单个推理实例的运行时容器，统一管理模块装配、控制线程事件循环、监控观测与优雅停机。
class InstanceRuntime {
public:
    // 轻量构造（无 Engine，兼容纯调度/接入层测试）。
    explicit InstanceRuntime(ServerArgs args = {}, KVManager* kv_manager = nullptr);
    // 完整实例构造：由 start() 先执行 Engine 显存握手建池，再反建 KVManager/Scheduler 并启动 gRPC/监控服务。
    InstanceRuntime(ServerArgs args, std::unique_ptr<WorkerChannel> worker_channel,
                    std::string cache_namespace = "default", Engine::PlannerFactory planner_factory = {});
    ~InstanceRuntime();
    InstanceRuntime(const InstanceRuntime&) = delete;
    InstanceRuntime& operator=(const InstanceRuntime&) = delete;

    // 启用跨实例 KV 传输（需在 start() 前调用）：start_engine() 建池后自动装配 TransferManager 并复用 gRPC 端口。
    void enable_kv_transfer(std::string instance_id, std::shared_ptr<TransportBackend> transport,
                            TransferManagerConfig config = {}, std::string transport_endpoint = {});
    // 手动挂载已构造的 TransferManager（用于无 Engine 的轻量测试实例）。
    void attach_transfer_manager(std::unique_ptr<TransferManager> transfer);
    [[nodiscard]] std::function<void()> wakeup_callback() { return [this] { wakeup_.notify(); }; }

    // 仅完成 Engine 启动握手与 KVManager/Scheduler 装配（幂等；不启动 gRPC 与监控监听）。
    void start_engine();
    // 启动实例（若有 Engine 先握手建池，再启动 gRPC 收发服务与可选旁路监控 HTTP 服务）。
    [[nodiscard]] bool start(int* bound_port = nullptr, int* monitor_bound_port = nullptr);
    // 在控制线程运行事件循环，收到 stop() 或 Worker 崩溃后按顺序停止收发服务并安全收尾。
    void run();
    // 线程安全地请求停机（立即标记健康状态为不健康）并唤醒控制循环。
    void stop();

    RequestIO& io() { return io_; }
    const Scheduler& scheduler() const { return *scheduler_; }
    const Engine* engine() const { return engine_.get(); }
    const KVManager* kv_manager() const { return kv_manager_; }
    TransferManager* transfer_manager() { return transfer_manager_.get(); }
    const TransferManager* transfer_manager() const { return transfer_manager_.get(); }
    const InstanceMonitor& monitor() const { return monitor_; }
    [[nodiscard]] int monitor_port() const { return monitor_http_ ? monitor_http_->bound_port() : 0; }

private:
    bool drain_engine_results();
    bool stop_if_unhealthy();
    bool drive_once();
    void sync_monitor();
    KVTransferCoordinator* transfer_coordinator() const noexcept {
        return transfer_manager_ ? static_cast<KVTransferCoordinator*>(transfer_manager_.get()) : fake_transfer_.get();
    }

    struct PendingTransferSpec {
        std::string instance_id;
        std::shared_ptr<TransportBackend> transport;
        TransferManagerConfig config;
        std::string transport_endpoint;
    };

    ServerArgs args_;
    WakeupSignal wakeup_;
    RequestIO io_;
    RequestServer server_;
    InstanceMonitor monitor_;
    std::unique_ptr<MonitorHttpServer> monitor_http_;
    std::unique_ptr<Engine> engine_;
    std::unique_ptr<KVManager> owned_kv_manager_;
    KVManager* kv_manager_ = nullptr;
    std::optional<PendingTransferSpec> pending_transfer_;
    std::unique_ptr<TransferManager> transfer_manager_;
    std::unique_ptr<KVTransferCoordinator> fake_transfer_;
    bool transfer_service_registered_ = false;
    std::optional<Scheduler> scheduler_;
    std::uint64_t next_cleanup_step_id_ = 1;
    bool transfer_drain_dispatched_ = false;
};

}  // namespace laoyao::infer
