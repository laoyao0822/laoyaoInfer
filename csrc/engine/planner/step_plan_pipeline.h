#pragma once

#include "engine/plan/execution_plan.h"
#include "engine/planner/step_planner.h"
#include "engine/topology/parallel_topology.h"
#include "scheduler/plan/step_plan.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

class KVManager;

// Engine 运行期单步规划流水线：按注册顺序依次执行已挂载的 StepPlanner，产出全部 rank 的 ExecutionPlan。
class StepPlanPipeline {
public:
    StepPlanPipeline(ParallelTopology topology, std::vector<std::unique_ptr<StepPlanner>> planners);

    // 翻译逻辑 StepPlan 为全部 world_size 个 rank 的物理执行计划（先触发退场清理，再按序跑各 StepPlanner）。
    [[nodiscard]] std::vector<ExecutionPlan> plan_step(const StepPlan& step_plan, const KVManager& kv_manager,
                                                       std::span<const std::string> extra_finished = {});
    // 空轮无计算任务时，下发排序后的退场清理计划并通知各 StepPlanner 清理状态。
    [[nodiscard]] std::vector<ExecutionPlan> plan_cleanup(std::uint64_t step_id,
                                                          std::span<const std::string> finished_ids);
    // 生成同步用空计算步（例如 MoE DP 空闲 rank 配合 EP 同步，同时允许已挂载 Planner 写入对齐元数据）。
    [[nodiscard]] std::vector<ExecutionPlan> plan_dummy(std::uint64_t step_id,
                                                        std::span<const std::string> finished_ids = {});

    [[nodiscard]] const ParallelTopology& topology() const { return topology_; }
    [[nodiscard]] std::size_t planner_count() const { return planners_.size(); }

private:
    std::vector<std::string> retire_finished(std::span<const std::string> primary,
                                             std::span<const std::string> extra = {});
    StepPlanDraft make_draft(std::uint64_t step_id, ExecutionKind kind, const std::vector<std::string>& finished,
                             const KVManager* kv_manager) const;
    static std::vector<ExecutionPlan> freeze(StepPlanDraft&& draft);

    ParallelTopology topology_;
    std::vector<std::unique_ptr<StepPlanner>> planners_;
};

}  // namespace laoyao::infer
