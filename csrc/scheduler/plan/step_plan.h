#pragma once

#include "scheduler/request/request_io/gateway_request.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace laoyao::infer {

class MigrationLease;

enum class StepKind { Prefill, Decode };

// 单条请求在本步中的逻辑计算区间与计算落点，不包含物理页号或 rank 细节。
struct ScheduledItem {
    std::string request_id;
    std::size_t begin = 0;                          // 从 prompt 起点计数的逻辑起点。
    std::size_t end = 0;                            // 本步计划计算的终点，覆盖区间 [begin, end)。
    bool sample = false;                            // Prefill 末块或 Decode 步采样输出，中间 chunk 为 false。
    std::vector<std::size_t> compute_domains = {0}; // 本步计算落点（DP 域编号列表，按 Step 可变，默认域 0）。

    bool operator==(const ScheduledItem&) const = default;
};

// 请求首次进入 StepPlan 时携带一次的静态元信息，供 Engine 构造首步执行输入，避免反查 Scheduler。
struct NewRequestMeta {
    std::string request_id;
    std::vector<TokenId> prompt_token_ids;
    std::size_t max_new_tokens = 0;
    std::vector<TokenId> eos_token_ids;
    // P->D 交接进入 Decode 首步时，P 侧末块已采样的首 token（写入 Worker 侧 last_sampled_token）。
    std::optional<TokenId> initial_decode_token = std::nullopt;
    SamplingParams sampling = {};
    // Prefill 首步携带的多模态输入项（Decode 步为空；Engine 下发前按 initial_begin 裁剪已命中项）。
    std::vector<MultimodalItem> multimodal_items = {};

    bool operator==(const NewRequestMeta&) const = default;
};

// Scheduler 生成的单步逻辑调度计划，由 Engine 翻译为各 rank 执行计划。
struct StepPlan {
    std::uint64_t step_id = 0;
    StepKind kind = StepKind::Prefill;
    std::vector<ScheduledItem> items;
    std::vector<NewRequestMeta> new_requests = {};
    std::vector<std::string> finished_request_ids = {};
    // 可选本步随路下发的本地池间迁址租约（不透明只读句柄，零物理页泄漏，由 Engine 的 KvTransferPlanner 翻译）。
    std::vector<std::shared_ptr<const MigrationLease>> migrations = {};

    bool operator==(const StepPlan&) const = default;
};

// Engine 回报的单条请求执行结果。
struct ItemResult {
    std::string request_id;
    std::size_t confirmed_end = 0;       // 实际确认完成 KV 计算的连续终点 [0, confirmed_end)。
    std::vector<TokenId> output_tokens;  // 本步采样出的新 token，中间 Prefill chunk 为空。
    bool failed = false;

    bool operator==(const ItemResult&) const = default;
};

// 本地 L1 <-> L2 异步搬运（如 MigrationLease）的完成回执，经 WorkerOutput -> StepResult 透传回控制面。
struct TransferResult {
    std::uint64_t transfer_id = 0;
    bool success = true;

    bool operator==(const TransferResult&) const = default;
};

// Engine 汇总各 rank 结果后交回 Scheduler 的执行回包（step_id 为空表示无计算步就绪时的纯搬运完成回执）。
struct StepResult {
    std::optional<std::uint64_t> step_id = std::nullopt;
    std::vector<ItemResult> items = {};
    std::vector<TransferResult> completed_transfers = {};

    bool operator==(const StepResult&) const = default;
};

}  // namespace laoyao::infer
