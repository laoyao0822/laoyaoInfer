#pragma once

#include "engine/plan/step_plan_draft.h"

#include <span>
#include <string>

namespace laoyao::infer {

// Engine 运行期 per-step 规划器统一接口（按并行/执行特性独立实现，按配置按需挂载）。
class StepPlanner {
public:
    virtual ~StepPlanner() = default;

    // 在单步草稿上完成本维度的路由、切分、块表差量或同步元数据预计算。
    virtual void plan_step(StepPlanDraft& draft) = 0;

    // 退场请求通知（先于同一步 plan_step 调用，供游标表、亲和表等清理状态）。
    virtual void on_finish(std::span<const std::string> /*finished_ids*/) {}
};

}  // namespace laoyao::infer
