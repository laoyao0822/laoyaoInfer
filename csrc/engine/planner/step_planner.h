#pragma once

#include "engine/plan/step_plan_draft.h"

#include <cstdint>
#include <span>
#include <string>

namespace laoyao::infer {

// StepPlanPipeline 固定三阶段单向约束：跨阶段顺序由构造期稳定排序保证，严禁下游退回 StepPlan 请求。
enum class PlannerPhase : std::uint8_t {
    Topology = 0,       // Phase 1：拓扑切分与角色裁剪（如 PPPlanner / CPPlanner，只改 requests 与 kind）
    Resource = 1,       // Phase 2：物理池与搬运翻译（KvDeltaPlanner / KvTransferPlanner，只写 slots 与 transfers）
    ExecutionMeta = 2,  // Phase 3：集合通信与执行形态元信息（如 EpMetaPlanner / CudaGraphPlanner）
};

// Engine 运行期 per-step 规划器统一接口（按并行/执行特性独立实现，按配置按需挂载）。
class StepPlanner {
public:
    virtual ~StepPlanner() = default;

    [[nodiscard]] virtual PlannerPhase phase() const { return PlannerPhase::Resource; }

    // 在单步草稿上完成本维度的路由、切分、块表差量或同步元数据预计算。
    virtual void plan_step(StepPlanDraft& draft) = 0;

    // 退场请求通知（先于同一步 plan_step 调用，供游标表、亲和表等清理状态）。
    virtual void on_finish(std::span<const std::string> /*finished_ids*/) {}
};

}  // namespace laoyao::infer
