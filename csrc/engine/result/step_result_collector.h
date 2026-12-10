#pragma once

#include "engine/plan/execution_plan.h"
#include "engine/topology/parallel_topology.h"
#include "monitor/observer/engine_observer.h"
#include "scheduler/plan/step_plan.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace laoyao::infer {

// 回程结果汇聚器（与去程 StepPlanPipeline 对称）：
// 追踪在途步的期望输出域、按 (step_id, rank) 暂存多 DP 域 WorkerOutput，
// 在队首步全部参与域回包齐备后按 StepPlan 顺序规整为逻辑 StepResult（含协议校验与故障排空）。
class StepResultCollector {
public:
    explicit StepResultCollector(ParallelTopology topology, EngineObserver* observer = nullptr);
    StepResultCollector(const StepResultCollector&) = delete;
    StepResultCollector& operator=(const StepResultCollector&) = delete;

    // 登记一条新提交的在途步，并从已生成的 ExecutionPlan 提取期望回包的 output_ranks。
    void track_step(const StepPlan& plan, std::span<const ExecutionPlan> dispatched_plans = {});

    // 接收一条 Worker 回包；若检测到非 output_rank 或重复回包，则记录协议错误。
    void push_output(WorkerOutput output);

    // 若队首步的全部期望 output_ranks 已齐备，按提交顺序弹出并规整为 StepResult；
    // 若外层已发生致命故障（has_fatal_error == true），直接将队首在途步排空为全失败结果。
    [[nodiscard]] std::optional<StepResult> try_pop_result(bool has_fatal_error = false);

    [[nodiscard]] std::size_t in_flight_count() const {
        return in_flight_count_.load(std::memory_order_acquire);
    }
    [[nodiscard]] const std::optional<std::string>& protocol_error() const { return protocol_error_; }

private:
    struct ExpectedItem {
        std::string request_id;
        std::size_t scheduled_end = 0;
        std::size_t primary_output_rank = 0;
    };

    struct PendingStep {
        std::uint64_t step_id = 0;
        std::chrono::steady_clock::time_point submitted_at{};
        std::vector<ExpectedItem> items;
        std::vector<std::size_t> expected_output_ranks;
    };

    struct PendingTransfer {
        std::unordered_set<std::size_t> remaining_ranks;
        bool success = true;
    };

    StepResult assemble(const PendingStep& step, std::unordered_map<std::size_t, WorkerOutput> outputs);
    static StepResult make_failed_result(const PendingStep& step);
    void flush_pending_transfers_as_failed();
    void record_protocol_error(std::string message);

    ParallelTopology topology_;
    EngineObserver* observer_ = nullptr;
    std::deque<PendingStep> pending_steps_;
    std::atomic<std::size_t> in_flight_count_{0};
    std::unordered_map<std::uint64_t, std::unordered_map<std::size_t, WorkerOutput>> ready_outputs_;
    std::unordered_map<std::uint64_t, PendingTransfer> pending_transfers_;
    std::vector<TransferResult> ready_transfers_;
    std::optional<std::string> protocol_error_;
};

}  // namespace laoyao::infer
