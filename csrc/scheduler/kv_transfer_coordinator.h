#pragma once

#include "kv_manager/types/physical_page.h"
#include "scheduler/request/request_io/gateway_request.h"

#include <chrono>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

// 单条跨实例 KV 拉取任务的控制面结算回执（交由 Scheduler 在 Waiting 阶段推进状态机）。
struct PullOutcome {
    std::string request_id;
    bool succeeded = false;
    bool is_handoff = false;
    std::size_t ready_tokens = 0;
    std::vector<TokenId> handoff_tokens;
};

// 已收到远端 ReleaseSource 或 TTL 到期的 PromptLast 整请求导出通知（交由 Scheduler 退出 PromptLast）。
struct ExportRelease {
    std::string request_id;
};

// Scheduler / InstanceRuntime 面向跨实例 KV 传输的纯 C++ 控制面接口（零 gRPC/传输实现依赖）。
// 未挂载（nullptr）时 Scheduler 保持原立即交接行为，零开销。
class KVTransferCoordinator {
public:
    virtual ~KVTransferCoordinator() = default;

    // 仅 Fake 传输协调器返回 true：允许 Decode 实例对无 remote_kv 的本地请求合成前缀跳过 Prefill。
    [[nodiscard]] virtual bool accepts_synthetic_pull() const { return false; }

    // 控制线程每轮统一驱动（位于 Engine 收口之后、Scheduler 排班之前）：
    // 处理远端 AcquireSource(prefix)/ReleaseSource、清理 TTL 过期导出并批量结算已完成 Pull。
    virtual bool drive() = 0;

    // 返回下一次需要唤醒控制线程处理 TTL 过期的最早截止时间（无活跃导出时返回空）。
    [[nodiscard]] virtual std::optional<std::chrono::steady_clock::time_point> next_deadline() const = 0;

    // P 侧进入 PromptLast 时冻结 RequestKV 为不可变只读导出，立刻返回 HandoffMeta 发给 Gateway。
    [[nodiscard]] virtual HandoffMeta export_request(const std::string& request_id,
                                                     std::span<const TokenId> handoff_tokens) = 0;

    // 取消尚未退出的 PromptLast 导出（如请求在保页期间被取消），立刻摘除导出表项。
    virtual void cancel_export(const std::string& request_id) = 0;

    // D / P 侧为 Waiting 请求异步发起跨实例 KV 拉取（在控制线程登记，不阻塞其他请求调度）。
    virtual void submit_pull(const std::string& request_id, const RemoteKVHint& hint,
                             std::span<const TokenId> prompt_token_ids,
                             std::span<const PoolId> allowed_pools,
                             std::span<const PoolId> target_pools,
                             std::span<const MultimodalSpan> mm_spans = {}) = 0;

    // 取消在途拉取（如客户端在 Waiting 阶段取消请求）。
    virtual void cancel_pull(const std::string& request_id) = 0;

    // 取走本轮已结算的拉取结果。
    [[nodiscard]] virtual std::vector<PullOutcome> take_pull_outcomes() = 0;

    // 取走本轮已释放或 TTL 到期的 PromptLast 导出记录。
    [[nodiscard]] virtual std::vector<ExportRelease> take_released_exports() = 0;
};

}  // namespace laoyao::infer
