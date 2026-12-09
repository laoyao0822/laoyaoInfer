#pragma once

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace laoyao::infer {

using TokenId = std::int32_t;

enum class FinishReason { Eos, Length, Cancelled, Error };

// 跨实例 KV 拉取提示（可选）：由 Gateway 附带在 SubmitRequest 中，触发目标实例从源实例异步 Pull KV。
struct RemoteKVHint {
    enum class Mode {
        PrefixPull,      // P->P / D->P：按链式 BlockHash[] 从源端拉取共享前缀。
        RequestHandoff,  // P->D：按 export_id 从源端拉取整请求冻结 KV（含尾页与 KDA 活槽）。
    };

    std::string source_address;  // 源实例 gRPC 地址（host:port）。
    std::string export_id;       // RequestHandoff 必填；PrefixPull 留空。
    Mode mode = Mode::PrefixPull;
};

// P 侧进入 PromptLast 冻结导出后随 HandoffComplete 返回给 Gateway 的交接定位信息。
struct HandoffMeta {
    std::string source_address;
    std::string export_id;
};

struct SamplingParams {
    float temperature = 0.0f;  // 0.0 表示 Greedy；须有限且 >= 0。
    float top_p = 1.0f;        // 须有限且在 (0, 1]。
    std::int32_t top_k = 0;    // 0 表示关闭；须 >= 0。
    std::optional<std::int64_t> seed = std::nullopt;

    bool operator==(const SamplingParams&) const = default;
};

[[nodiscard]] inline bool is_valid_sampling_params(const SamplingParams& p) noexcept {
    return std::isfinite(p.temperature) && p.temperature >= 0.0f &&
           std::isfinite(p.top_p) && p.top_p > 0.0f && p.top_p <= 1.0f &&
           p.top_k >= 0;
}

struct GatewayRequest {
    enum class Stage { Prefill, Decode };

    std::string request_id;
    std::vector<TokenId> prompt_token_ids;
    std::size_t max_new_tokens = 0;
    std::vector<TokenId> eos_token_ids;
    Stage entry_stage = Stage::Prefill;
    // 本实例收发侧首次收到完整提交的时间。
    std::chrono::steady_clock::time_point received_at = std::chrono::steady_clock::time_point::min();
    // 可选跨实例 KV 源提示（未开启跨实例传输时为空）。
    std::optional<RemoteKVHint> remote_kv;
    SamplingParams sampling = {};
};

struct CancelRequest {
    std::string request_id;
};

struct RequestOutput {
    std::string request_id;
    std::vector<TokenId> new_token_ids;
    std::optional<FinishReason> finish_reason;
    bool handoff_complete = false;
    std::optional<HandoffMeta> handoff_meta;
};

}  // namespace laoyao::infer
