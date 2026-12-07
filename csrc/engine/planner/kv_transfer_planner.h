#pragma once

#include "engine/planner/step_planner.h"
#include "engine/topology/kv_pool_builder.h"

namespace laoyao::infer {

// 本地池间搬运规划器：将 StepPlan::migrations 中的逻辑 MigrationLease
// 按 PoolBindingTable 与 PoolMeta 翻译为各参与 rank 的物理 KVTransferOp（含按域过滤与 tp_shared 单写者去重）。
class KvTransferPlanner final : public StepPlanner {
public:
    explicit KvTransferPlanner(PoolBindingTable bindings);

    [[nodiscard]] PlannerPhase phase() const override { return PlannerPhase::Resource; }
    void plan_step(StepPlanDraft& draft) override;

private:
    PoolBindingTable bindings_;
};

}  // namespace laoyao::infer
