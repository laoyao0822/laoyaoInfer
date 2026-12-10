#pragma once

#include "config/groups/engine_args.h"
#include "engine/planner/step_planner.h"

#include <cstddef>
#include <span>
#include <vector>

namespace laoyao::infer {

struct CudaGraphPlannerConfig {
    // 严格递增的正整数 Decode Full CUDA Graph 捕获档位（如 {1, 2, 4, 8, 12, 16, 24, 32, ...}）。
    std::vector<std::size_t> decode_capture_sizes = {};
    // 单请求 Decode 静态图每步固定 token 宽度（常规为 1，MTP 为 1 + K）。
    std::size_t decode_tokens_per_req = 1;

    bool operator==(const CudaGraphPlannerConfig&) const = default;
};

// 生成默认 Decode Full CUDA Graph 捕获档位（1,2,4,8,12 起按 8/16/32 步长递增，截断并包含 max_bs）。
[[nodiscard]] std::vector<std::size_t> default_decode_capture_sizes(std::size_t max_bs);

// 按 EngineArgs 与 scheduler.max_batch_size 解析最终捕获 bs 列表（显式列表优先，否则按 max_bs 自动生成）。
[[nodiscard]] std::vector<std::size_t> resolve_decode_capture_sizes(const EngineArgs& engine,
                                                                    std::size_t max_batch_size);

// 执行形态与 Bucket 规划器（PlannerPhase::ExecutionMeta）：
// 只读前两阶段产出的请求与 kind，按锁步分组统一为各计算 rank 写入 GraphStepMeta，绝不增删请求。
class CudaGraphPlanner final : public StepPlanner {
public:
    explicit CudaGraphPlanner(CudaGraphPlannerConfig config);

    [[nodiscard]] PlannerPhase phase() const override { return PlannerPhase::ExecutionMeta; }
    void plan_step(StepPlanDraft& draft) override;

    [[nodiscard]] const CudaGraphPlannerConfig& config() const { return config_; }

private:
    [[nodiscard]] GraphStepMeta decide_group(std::span<RankPlanDraft* const> group) const;

    CudaGraphPlannerConfig config_;
};

}  // namespace laoyao::infer
