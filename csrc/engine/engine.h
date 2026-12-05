#pragma once

#include "engine/planner/step_plan_pipeline.h"
#include "engine/topology/kv_pool_builder.h"
#include "engine/topology/parallel_topology.h"
#include "engine/worker_channel/worker_channel.h"
#include "kv_manager/kv_layout.h"
#include "scheduler/plan/step_plan.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace laoyao::infer {

class KVManager;

// 单个 DP 推理实例的 C++ 多卡执行协调器：负责启动握手建池、单步规划派发、在途保序与 MTP 回包规整。
class Engine {
public:
    // 可选扩展规划器工厂：默认仅挂载 KvDeltaPlanner；开启 PP/CP/DP/EP/Graph 时可按需组装自定义 Planner 链。
    using PlannerFactory =
        std::function<std::vector<std::unique_ptr<StepPlanner>>(const ParallelTopology&, PoolBindingTable)>;

    Engine(ParallelTopology topology, std::unique_ptr<WorkerChannel> channel, std::string cache_namespace = "default",
           PlannerFactory planner_factory = {});
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // 绑定异步唤醒回调（Worker 回包或崩溃时触发，通常连接到 InstanceRuntime 的 WakeupSignal::notify）。
    void set_wakeup(WorkerChannel::WakeupCallback callback);

    // 两阶段启动握手：探测各卡显存 -> KVPoolBuilder 对齐建池 -> 下发 KVInitPlan -> 返回全局 KVLayout。
    [[nodiscard]] KVLayout start();

    // 翻译并异步派发单步计算计划；若 Worker 已崩溃则记录故障并保留在途占位，由 poll_result() 统一以失败交回。
    void submit(const StepPlan& plan, const KVManager& kv_manager);
    // 空轮无计算任务时，下发排序后的退场清理计划（不产生 StepResult）。
    void submit_cleanup(std::uint64_t step_id, std::span<const std::string> finished_ids);
    // 生成同步用空计算步（例如 MoE DP 空闲 rank 配合 EP 同步，不产生 StepResult）。
    void submit_dummy(std::uint64_t step_id, std::span<const std::string> finished_ids = {});

    // 非阻塞按提交顺序弹出一条规整后的 StepResult；若发生致命故障，逐条返回在途步的失败结果。
    [[nodiscard]] std::optional<StepResult> poll_result();

    // 幂等优雅关闭全部 Worker 与底层通道。
    void shutdown();

    [[nodiscard]] const ParallelTopology& topology() const { return topology_; }
    [[nodiscard]] bool started() const { return started_; }
    [[nodiscard]] bool healthy() const { return !error().has_value(); }
    [[nodiscard]] std::optional<std::string> error() const;
    [[nodiscard]] std::size_t in_flight_count() const { return in_flight_count_.load(std::memory_order_acquire); }

private:
    struct ExpectedItem {
        std::string request_id;
        std::size_t scheduled_end = 0;
    };

    struct PendingStep {
        std::uint64_t step_id = 0;
        std::vector<ExpectedItem> items;
    };

    void record_channel_error();
    void dispatch_safe(std::span<const ExecutionPlan> plans);
    StepResult normalize_output(const PendingStep& step, WorkerOutput output);
    static StepResult make_failed_result(const PendingStep& step);

    ParallelTopology topology_;
    std::unique_ptr<WorkerChannel> channel_;
    std::string cache_namespace_;
    PlannerFactory planner_factory_;
    std::optional<StepPlanPipeline> pipeline_;
    std::deque<PendingStep> pending_steps_;
    std::atomic<std::size_t> in_flight_count_{0};
    std::unordered_map<std::uint64_t, WorkerOutput> ready_outputs_;
    std::optional<std::string> fatal_error_;
    bool started_ = false;
    bool shutdown_ = false;
};

}  // namespace laoyao::infer
