#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace laoyao::infer {

using TokenId = std::int32_t;

enum class FinishReason { Eos, Length, Cancelled, Error };

struct GatewayRequest {
    enum class Stage { Prefill, Decode };

    std::string request_id;
    std::vector<TokenId> prompt_token_ids;
    std::size_t max_new_tokens = 0;
    std::vector<TokenId> eos_token_ids;
    Stage entry_stage = Stage::Prefill;
    // 本实例收发侧首次收到完整提交的时间。
    std::chrono::steady_clock::time_point received_at = std::chrono::steady_clock::time_point::min();
};

struct CancelRequest {
    std::string request_id;
};

struct RequestOutput {
    std::string request_id;
    std::vector<TokenId> new_token_ids;
    std::optional<FinishReason> finish_reason;
    bool handoff_complete = false;
};

}  // namespace laoyao::infer
