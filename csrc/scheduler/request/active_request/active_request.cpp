#include "scheduler/request/active_request/active_request.h"

#include <algorithm>
#include <utility>

namespace laoyao::infer {

ActiveRequest::ActiveRequest(GatewayRequest input) : input_(std::move(input)) {}

bool ActiveRequest::can_confirm_prefix(std::size_t ready_prefix_tokens) const {
    return !stopping() && ready_prefix_tokens >= confirmed_kv_tokens_ &&
           ready_prefix_tokens <= input_.prompt_token_ids.size();
}

bool ActiveRequest::confirm_prefix(std::size_t ready_prefix_tokens) {
    if (state_ != RequestState::Waiting && state_ != RequestState::Ready && state_ != RequestState::Prompt) {
        return false;
    }
    if (!can_confirm_prefix(ready_prefix_tokens)) {
        return false;
    }
    confirmed_kv_tokens_ = ready_prefix_tokens;
    return true;
}

ActiveRequest::Update ActiveRequest::admit(std::size_t ready_prefix_tokens) {
    if (state_ != RequestState::Waiting || !can_confirm_prefix(ready_prefix_tokens)) {
        return {};
    }
    Update update{true, std::nullopt};
    if (input_.max_new_tokens == 0) update = finish_with(FinishReason::Length);
    confirmed_kv_tokens_ = ready_prefix_tokens;
    state_ = RequestState::Ready;
    return update;
}

bool ActiveRequest::begin_prefill() {
    if (state_ != RequestState::Ready || stopping() ||
        confirmed_kv_tokens_ == input_.prompt_token_ids.size()) {
        return false;
    }
    state_ = RequestState::Prompt;
    return true;
}

bool ActiveRequest::begin_decode(std::span<const TokenId> handoff_output) {
    if ((state_ != RequestState::Ready && state_ != RequestState::PromptLast) || stopping() ||
        confirmed_kv_tokens_ != input_.prompt_token_ids.size()) {
        return false;
    }
    if (!handoff_output.empty() && !generated_tokens_.empty()) {
        return false;
    }
    const auto reason = append_tokens(handoff_output);
    state_ = RequestState::Decode;
    if (reason) stop_generation(*reason);
    return true;
}

ActiveRequest::Update ActiveRequest::confirm_computation(std::size_t confirmed_end,
                                                         std::span<const TokenId> output) {
    if (finish_reason_ || confirmed_end < confirmed_kv_tokens_) {
        return {};
    }

    const auto prompt_size = input_.prompt_token_ids.size();
    const bool prefill = state_ == RequestState::Prompt;
    if (prefill) {
        if (confirmed_end > prompt_size || (confirmed_end < prompt_size && !output.empty())) {
            return {};
        }
    } else if (state_ != RequestState::Decode || confirmed_end - prompt_size > input_.max_new_tokens) {
        return {};
    }

    Update update{true, std::nullopt};
    const auto reason = append_tokens(output, &update);
    // 多 token Decode 的输出保留到首个 EOS（含）。发布 KV 时按实际输入序列建索引，可覆盖 EOS 后已算好的位置。
    confirmed_kv_tokens_ = confirmed_end;
    if (prefill && confirmed_end == prompt_size) {
        state_ = RequestState::PromptLast;
    }
    if (reason) stop_generation(*reason);
    return update;
}

void ActiveRequest::cancel() {
    if (state_ != RequestState::Finished) {
        cancel_requested_ = true;
    }
}

ActiveRequest::Update ActiveRequest::confirm_cancellation() {
    if (!cancel_requested_) {
        return {};
    }
    return finish_with(FinishReason::Cancelled);
}

ActiveRequest::Update ActiveRequest::fail() {
    return finish_with(FinishReason::Error);
}

ActiveRequest::Update ActiveRequest::finish_with(FinishReason reason) {
    if (finish_reason_ || state_ == RequestState::Finished) {
        return {};
    }
    RequestOutput terminal{input_.request_id, {}, reason};
    stop_generation(reason);
    return {true, std::move(terminal)};
}

void ActiveRequest::stop_generation(FinishReason reason) {
    finish_reason_ = reason;
    if (state_ == RequestState::Decode) {
        state_ = RequestState::DecodeLast;
    }
}

std::optional<FinishReason> ActiveRequest::append_tokens(std::span<const TokenId> tokens, Update* update) {
    const auto remaining = input_.max_new_tokens - generated_tokens_.size();
    auto accepted = tokens.first(std::min(tokens.size(), remaining));
    const auto eos = std::ranges::find_first_of(accepted, input_.eos_token_ids);
    std::optional<FinishReason> reason;
    if (eos != accepted.end()) {
        accepted = accepted.first(static_cast<std::size_t>(eos - accepted.begin()) + 1);
        reason = FinishReason::Eos;
    } else if (accepted.size() == remaining) {
        reason = FinishReason::Length;
    }

    if (update && (!accepted.empty() || reason)) {
        update->output = RequestOutput{input_.request_id, {accepted.begin(), accepted.end()}, reason};
        accepted = update->output->new_token_ids;
    }
    if (!accepted.empty()) {
        generated_tokens_.insert(generated_tokens_.end(), accepted.begin(), accepted.end());
    }
    return reason;
}

bool ActiveRequest::finish_after_cleanup() {
    return finish(Completion::TerminalOutput);
}

bool ActiveRequest::finish_after_handoff() {
    return finish(Completion::PrefillHandoff);
}

bool ActiveRequest::finish(Completion completion) {
    if (completion == Completion::PrefillHandoff) {
        if (state_ != RequestState::PromptLast || stopping()) return false;
    } else if (!finish_reason_) {
        return false;
    }
    state_ = RequestState::Finished;
    return true;
}

}  // namespace laoyao::infer
