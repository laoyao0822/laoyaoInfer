#pragma once

#include "scheduler/request/request_io/gateway_request.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace laoyao::infer {

enum class StepKind { Prefill, Decode };

// 单条请求在本步中的逻辑计算区间，不包含物理页号或 rank 细节。
struct ScheduledItem {
    std::string request_id;
    std::size_t begin = 0;  // 从 prompt 起点计数的逻辑起点。
    std::size_t end = 0;    // 本步计划计算的终点，覆盖区间 [begin, end)。
    bool sample = false;    // Prefill 末块或 Decode 步采样输出，中间 chunk 为 false。

    bool operator==(const ScheduledItem&) const = default;
};

// 请求首次进入 StepPlan 时携带一次的静态元信息，供 Engine 构造首步执行输入，避免反查 Scheduler。
struct NewRequestMeta {
    std::string request_id;
    std::vector<TokenId> prompt_token_ids;
    std::size_t max_new_tokens = 0;
    std::vector<TokenId> eos_token_ids;

    bool operator==(const NewRequestMeta&) const = default;
};

// Scheduler 生成的单步逻辑调度计划，由 Engine 翻译为各 rank 执行计划。
struct StepPlan {
    std::uint64_t step_id = 0;
    StepKind kind = StepKind::Prefill;
    std::vector<ScheduledItem> items;
    std::vector<NewRequestMeta> new_requests = {};
    std::vector<std::string> finished_request_ids = {};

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

// Engine 汇总各 rank 结果后交回 Scheduler 的单步执行回包。
struct StepResult {
    std::uint64_t step_id = 0;
    std::vector<ItemResult> items;

    bool operator==(const StepResult&) const = default;
};

}  // namespace laoyao::infer
