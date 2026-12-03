#pragma once

#include "scheduler/request/request_io/gateway_request.h"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace laoyao::infer {

enum class RequestState { Waiting, Ready, Prompt, PromptLast, Decode, DecodeLast, Finished };

// 本实例的 Scheduler 独占请求，每个生命周期阶段只有一个写入方法。
class ActiveRequest {
public:
    // accepted 区分无效转换和只更新 KV 的成功转换，output 可直接移入出站队列。
    struct Update {
        bool accepted = false;
        std::optional<RequestOutput> output;
    };

    explicit ActiveRequest(GatewayRequest input);
    ActiveRequest(const ActiveRequest&) = delete;
    ActiveRequest& operator=(const ActiveRequest&) = delete;
    ActiveRequest(ActiveRequest&&) = default;
    ActiveRequest& operator=(ActiveRequest&&) = delete;

    const GatewayRequest& input() const { return input_; }
    RequestState state() const { return state_; }
    std::optional<FinishReason> finish_reason() const { return finish_reason_; }
    bool stopping() const { return cancel_requested_ || finish_reason_.has_value() || state_ == RequestState::Finished; }

    std::size_t confirmed_kv_tokens() const { return confirmed_kv_tokens_; }
    std::span<const TokenId> generated_tokens() const { return generated_tokens_; }

    // 前缀就绪只更新 KV 长度，最后一个 Prefill chunk 的计算结果确认后才进入 PromptLast。
    [[nodiscard]] bool confirm_prefix(std::size_t ready_prefix_tokens);
    [[nodiscard]] Update admit(std::size_t ready_prefix_tokens);
    [[nodiscard]] bool begin_prefill();
    // 跨实例交接时恢复已确认的 token 历史，已有的 RequestOutput 由 Gateway 中转。
    [[nodiscard]] bool begin_decode(std::span<const TokenId> handoff_output = {});
    // Scheduler 按提交顺序传入已校验的结果。实际输入的连续有效 KV 覆盖 [0, confirmed_end)，从 prompt 起点计数。
    // 常规 Prefill 中间块的 output 为空，末块采样的首 token 计 1 个生成 token。它作为输入计算后才有自己的 KV。
    [[nodiscard]] Update confirm_computation(std::size_t confirmed_end, std::span<const TokenId> output = {});

    void cancel();
    // 取消前已提交的工作处理完毕后，Scheduler 确认取消生效。
    [[nodiscard]] Update confirm_cancellation();
    [[nodiscard]] Update fail();
    // Scheduler 在终止输出入队、在途工作和资源均已收尾后调用。
    [[nodiscard]] bool finish_after_cleanup();
    // P 侧交接完成、通知已入队且本地资源已收尾后调用，本地进入 Finished，finish_reason 留空。
    [[nodiscard]] bool finish_after_handoff();

private:
    enum class Completion { TerminalOutput, PrefillHandoff };

    bool can_confirm_prefix(std::size_t ready_prefix_tokens) const;
    // 恢复交接历史时只追加 token，处理本地回包时同时生成增量输出。
    [[nodiscard]] std::optional<FinishReason> append_tokens(std::span<const TokenId> tokens, Update* update = nullptr);
    Update finish_with(FinishReason reason);
    void stop_generation(FinishReason reason);
    bool finish(Completion completion);

    GatewayRequest input_;
    RequestState state_ = RequestState::Waiting;
    std::optional<FinishReason> finish_reason_;
    bool cancel_requested_ = false;

    std::size_t confirmed_kv_tokens_ = 0;
    std::vector<TokenId> generated_tokens_;
};

}  // namespace laoyao::infer
