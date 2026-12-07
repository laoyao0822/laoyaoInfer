#pragma once

#include "engine/worker_channel/worker_channel.h"

#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

// 进程内内存通道：供单测直连 Mock Worker，无隐藏线程且线程安全，支持同步/异步回包与崩溃注入。
class InProcessWorkerChannel final : public WorkerChannel {
public:
    using DispatchHandler = std::function<void(std::span<const ExecutionPlan>)>;

    explicit InProcessWorkerChannel(std::vector<WorkerSpec> specs, DispatchHandler on_dispatch = {});

    void set_dispatch_handler(DispatchHandler on_dispatch);
    void set_wakeup(WakeupCallback callback) override;

    [[nodiscard]] std::vector<WorkerSpec> handshake_probe() override;
    void init_kv(std::span<const KVInitPlan> plans,
                 std::span<const SharedRegionSpec> shared_regions = {}) override;
    void dispatch(std::span<const ExecutionPlan> plans) override;
    [[nodiscard]] std::optional<WorkerOutput> try_recv_output() override;
    [[nodiscard]] std::optional<std::string> worker_error() const override;
    void shutdown() override;

    // 测试/Mock Worker 侧注入入口：压入回包或报告致命崩溃并触发唤醒回调。
    void push_output(WorkerOutput output);
    void report_error(std::string message);

    [[nodiscard]] std::vector<KVInitPlan> init_plans() const;
    [[nodiscard]] bool is_shutdown() const;

private:
    mutable std::mutex mutex_;
    std::vector<WorkerSpec> specs_;
    DispatchHandler on_dispatch_;
    WakeupCallback wakeup_;
    std::vector<KVInitPlan> init_plans_;
    std::deque<WorkerOutput> outputs_;
    std::optional<std::string> error_;
    bool shutdown_ = false;
};

}  // namespace laoyao::infer
