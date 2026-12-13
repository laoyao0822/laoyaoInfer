#pragma once

#include "engine/plan/execution_plan.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

class KVManager;
class MigrationLease;
class ParallelTopology;
struct NewRequestMeta;

// 单步规划期单个 rank 上的单条请求草稿，供各 StepPlanner 按顺序补充或裁剪。
struct RankRequestDraft {
    std::string request_id;
    std::size_t begin = 0;
    std::size_t end = 0;
    bool sample = false;
    bool is_new = false;
    bool include_prompt = true;
    const NewRequestMeta* new_meta = nullptr;  // 指向 StepPlan::new_requests，避免草稿期跨 rank 重复拷贝。
    std::vector<GroupSlotDelta> slots = {};
};

// 单步规划期单个 rank 的可变计划草稿，流水线结束后冻结为 ExecutionPlan。
struct RankPlanDraft {
    std::size_t rank = 0;
    ExecutionKind kind = ExecutionKind::Prefill;
    bool emit = true;  // 非 EP 下空闲 DP 域无任务且无清理/搬运时置 false 跳过下发。
    std::vector<RankRequestDraft> requests = {};
    std::vector<std::string> finished_request_ids = {};
    std::vector<KVTransferOp> transfers = {};
    std::optional<GraphStepMeta> graph_meta = std::nullopt;
    std::optional<EpStepMeta> ep_meta = std::nullopt;
    std::optional<CpStepMeta> cp_meta = std::nullopt;
};

// 单步全实例草稿：贯穿 StepPlanPipeline，连接各可选 StepPlanner 与最终 ExecutionPlan。
struct StepPlanDraft {
    std::uint64_t step_id = 0;
    const ParallelTopology* topology = nullptr;
    const KVManager* kv_manager = nullptr;
    std::span<const std::shared_ptr<const MigrationLease>> migrations = {};
    std::vector<RankPlanDraft> ranks = {};
};

}  // namespace laoyao::infer
