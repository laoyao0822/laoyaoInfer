#pragma once

#include "engine/planner/step_planner.h"

#include <cstddef>

namespace laoyao::infer {

// MoE Expert Parallel 元信息规划器（PlannerPhase::ExecutionMeta）：
// 只读前序阶段产出的请求、kind 与可选 GraphStepMeta，在 ep_size > 1 时按 EP 组统一计算
// 每卡对齐 token 数并写入 EpStepMeta，绝不增删请求。
class EpMetaPlanner final : public StepPlanner {
public:
    explicit EpMetaPlanner(std::size_t decode_tokens_per_req = 1);

    [[nodiscard]] PlannerPhase phase() const override { return PlannerPhase::ExecutionMeta; }
    void plan_step(StepPlanDraft& draft) override;

private:
    std::size_t decode_tokens_per_req_ = 1;
};

}  // namespace laoyao::infer
