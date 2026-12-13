#pragma once

#include "engine/planner/step_planner.h"

namespace laoyao::infer {

// Phase 1（Topology）上下文并行规划器：为每个 CP rank 预计算 Zigzag 两段切分与对齐本地 token 数，并裁剪非 0 号 CP 卡采样。
class CpPlanner final : public StepPlanner {
public:
    [[nodiscard]] PlannerPhase phase() const override { return PlannerPhase::Topology; }
    void plan_step(StepPlanDraft& draft) override;
};

}  // namespace laoyao::infer
