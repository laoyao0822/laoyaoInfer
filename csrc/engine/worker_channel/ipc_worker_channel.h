#pragma once

#include "engine/topology/parallel_topology.h"
#include "engine/worker_channel/worker_channel.h"

#include <sys/types.h>

#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace laoyao::infer {

struct ServerArgs;

// 单机多进程 Worker 启动配置：通过匿名 socketpair 与环境变量传入 rank / fd 信息。
struct WorkerLaunchConfig {
    ParallelTopology topology{};
    std::vector<std::string> command;  // 例如 {"python3", "/path/to/worker.py"}
    std::vector<std::pair<std::string, std::string>> env = {};
    std::size_t dram_hugepage_bytes = 0;  // 0 走常规 4 KiB 页；2 MiB / 1 GiB 走 Linux HugeTLB。
    bool enable_transfer_channel = false; // 开启时为每个 Worker 额外建一条独立异步 KV 传输 socketpair（LAOYAO_TRANSFER_FD）。
    int handshake_timeout_ms = 30000;
    int shutdown_timeout_ms = 3000;
};

// 将 ServerArgs（engine + parallel + scheduler）转换为单机多进程 WorkerLaunchConfig。
[[nodiscard]] WorkerLaunchConfig build_worker_launch_config(const ServerArgs& args);

// 单机跨进程 WorkerChannel：基于 POSIX socketpair(AF_UNIX) + fork/exec + poll 后台监控线程。
class IpcWorkerChannel final : public WorkerChannel {
public:
    explicit IpcWorkerChannel(WorkerLaunchConfig config);
    ~IpcWorkerChannel() override;
    IpcWorkerChannel(const IpcWorkerChannel&) = delete;
    IpcWorkerChannel& operator=(const IpcWorkerChannel&) = delete;

    void set_wakeup(WakeupCallback callback) override;

    [[nodiscard]] std::vector<WorkerSpec> handshake_probe() override;
    void init_kv(std::span<const KVInitPlan> plans,
                 std::span<const SharedRegionSpec> shared_regions = {}) override;
    [[nodiscard]] std::span<const std::optional<WorkerTransferMeta>> worker_transfer_metas() const override {
        return transfer_metas_;
    }
    [[nodiscard]] std::vector<int> take_transfer_fds() override;
    void dispatch(std::span<const ExecutionPlan> plans) override;
    [[nodiscard]] std::optional<WorkerOutput> try_recv_output() override;
    [[nodiscard]] std::optional<std::string> worker_error() const override;
    void shutdown() override;

    // 只读返回各 rank 子进程 PID（供诊断与故障注入测试使用）。
    [[nodiscard]] std::vector<pid_t> worker_pids() const;

private:
    struct WorkerProc {
        pid_t pid = -1;
        int fd = -1;
        int transfer_fd = -1;
        bool reaped = false;
    };

    void spawn_workers();
    void monitor_loop();
    void set_error(std::string message);
    std::string describe_worker_exit(std::size_t rank);
    void stop_and_reap_workers();

    WorkerLaunchConfig config_;
    mutable std::mutex mutex_;
    WakeupCallback wakeup_;
    std::deque<WorkerOutput> outputs_;
    std::optional<std::string> error_;
    std::vector<WorkerProc> workers_;
    std::vector<std::optional<WorkerTransferMeta>> transfer_metas_;
    int stop_pipe_[2] = {-1, -1};
    std::thread monitor_thread_;
    bool spawned_ = false;
    bool initialized_ = false;
    bool shutdown_ = false;
};

}  // namespace laoyao::infer
