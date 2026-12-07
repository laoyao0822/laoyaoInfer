#pragma once

#include "monitor/instance_monitor.h"

#include <atomic>
#include <string>
#include <thread>

namespace laoyao::infer {

// 同进程旁路只读 HTTP/1.1 监控服务线程（纯 POSIX socket + poll）：
// 仅依赖 const InstanceMonitor&，对外提供 GET /health、/load (JSON)、/metrics (Prometheus)，
// 任何连接或 IO 异常均在旁路消化，绝不阻塞或影响推理主控线程。
class MonitorHttpServer {
public:
    explicit MonitorHttpServer(const InstanceMonitor& monitor);
    ~MonitorHttpServer();
    MonitorHttpServer(const MonitorHttpServer&) = delete;
    MonitorHttpServer& operator=(const MonitorHttpServer&) = delete;

    // 绑定 "host:port"（支持 port=0 随机端口）并启动旁路监听线程；失败返回 false。
    [[nodiscard]] bool start(const std::string& listen_address, int* bound_port = nullptr);
    // 幂等优雅关闭监听线程与全部 fd。
    void stop();

    [[nodiscard]] bool running() const noexcept { return running_.load(std::memory_order_acquire); }
    [[nodiscard]] int bound_port() const noexcept { return bound_port_; }

    // 纯格式化辅助（便于脱离 socket 独立单测）。
    [[nodiscard]] static std::string format_load_json(const InstanceLoadSnapshot& load);
    [[nodiscard]] static std::string format_prometheus_metrics(const InstanceLoadSnapshot& load,
                                                               const InstanceMetricsSnapshot& metrics);

private:
    void serve_loop();
    void handle_client(int client_fd) const;

    const InstanceMonitor& monitor_;
    int listen_fd_ = -1;
    int stop_pipe_[2] = {-1, -1};
    int bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::thread thread_;
};

}  // namespace laoyao::infer
