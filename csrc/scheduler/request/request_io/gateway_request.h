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
