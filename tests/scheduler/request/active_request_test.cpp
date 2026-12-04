#include "../check.h"
#include "scheduler/request/active_request/active_request.h"
#include "scheduler/request/active_request/active_request_table.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

using namespace laoyao::infer;

namespace {

bool emits(const ActiveRequest::Update& update, std::string_view id, std::initializer_list<TokenId> tokens,
           std::optional<FinishReason> reason = {}) {
    const auto& output = update.output;
    return update.accepted && output && output->request_id == id && output->finish_reason == reason &&
           std::ranges::equal(output->new_token_ids, tokens);
}

void chunked_prefill_then_decode() {
    ActiveRequest request({"local", {1, 2, 3, 4, 5, 6}, 2, {99}});
    CHECK(request.state() == RequestState::Waiting);
    CHECK(request.confirm_prefix(2) && request.confirmed_kv_tokens() == 2);
    auto admitted = request.admit(2);
    CHECK(admitted.accepted && !admitted.output);
    CHECK(request.state() == RequestState::Ready);

    CHECK(request.begin_prefill());
    auto invalid = request.confirm_computation(4, std::array<TokenId, 1>{55});
    CHECK(!invalid.accepted && !invalid.output);
    auto chunk = request.confirm_computation(4);
    CHECK(chunk.accepted && !chunk.output);
    CHECK(request.state() == RequestState::Prompt);
    CHECK(!request.confirm_computation(3).accepted && request.confirmed_kv_tokens() == 4);

    CHECK(request.confirm_prefix(6));
    CHECK(request.confirmed_kv_tokens() == 6 && request.state() == RequestState::Prompt);
    auto first = request.confirm_computation(6, std::array<TokenId, 1>{20});
    CHECK(request.state() == RequestState::PromptLast);
    CHECK(request.begin_decode() && request.state() == RequestState::Decode);
    auto last = request.confirm_computation(7, std::array<TokenId, 2>{21, 22});
    CHECK(emits(first, "local", {20}));
    CHECK(emits(last, "local", {21}, FinishReason::Length));
    CHECK(request.confirmed_kv_tokens() == 7 && request.state() == RequestState::DecodeLast);
    CHECK(request.finish_after_cleanup() && request.state() == RequestState::Finished);
}

void pd_handoff_preserves_history_and_emits_only_new_tokens() {
    GatewayRequest submission{"remote", {1, 2, 3}, 8, {98, 99}};
    ActiveRequestTable prefill_requests;
    auto* prefill = prefill_requests.insert(GatewayRequest(submission));
    CHECK(prefill && prefill->admit(0).accepted && prefill->begin_prefill());
    CHECK(!prefill->finish_after_handoff());
    auto first = prefill->confirm_computation(3, std::array<TokenId, 1>{20});
    CHECK(emits(first, "remote", {20}));
    CHECK(!prefill->finish_after_cleanup() && !prefill_requests.erase_finished("remote"));
    CHECK(prefill->finish_after_handoff());
    CHECK(prefill->state() == RequestState::Finished && prefill->stopping() && !prefill->finish_reason());
    CHECK(!prefill->fail().output);
    CHECK(prefill_requests.erase_finished("remote") && prefill_requests.find("remote") == nullptr);

    submission.entry_stage = GatewayRequest::Stage::Decode;
    ActiveRequest decode(std::move(submission));
    CHECK(decode.admit(3).accepted && decode.begin_decode(first.output->new_token_ids));
    auto last = decode.confirm_computation(4, std::array<TokenId, 2>{98, 50});
    CHECK(emits(last, "remote", {98}, FinishReason::Eos));
    CHECK(std::ranges::equal(decode.generated_tokens(), std::array<TokenId, 2>{20, 98}));
    CHECK(!decode.confirm_computation(5).accepted && decode.confirmed_kv_tokens() == 4);
}

void terminal_messages_without_tokens() {
    ActiveRequest request({"failure", {1, 2, 3, 4}, 4, {}});
    CHECK(request.admit(1).accepted && request.begin_prefill());
    CHECK(emits(request.fail(), "failure", {}, FinishReason::Error));
    CHECK(!request.confirm_computation(4, std::array<TokenId, 1>{7}).accepted);
    CHECK(request.confirmed_kv_tokens() == 1 && request.generated_tokens().empty());

    ActiveRequest zero({"zero", {1}, 0, {}});
    CHECK(emits(zero.admit(0), "zero", {}, FinishReason::Length));
    CHECK(!zero.fail().output);
    CHECK(zero.finish_after_cleanup());
}

void cancellation_drains_before_table_erasure() {
    ActiveRequestTable table;
    CHECK(table.empty() && table.size() == 0);
    auto* first = table.insert({"A", {1, 2}, 4, {}});
    auto* other = table.insert({"B", {2}, 4, {}});
    CHECK(first && other && table.size() == 2 && !table.empty());
    const ActiveRequestTable& const_table = table;
    CHECK(const_table.find("A") == first && const_table.find("missing") == nullptr);
    std::size_t visited = 0;
    for (const auto& [id, req] : const_table) {
        CHECK(id == req.input().request_id);
        ++visited;
    }
    CHECK(visited == 2);
    CHECK(table.find("A") == first && table.find("B") == other);
    CHECK(first->admit(2).accepted && first->begin_decode(std::array<TokenId, 1>{10}));

    GatewayRequest duplicate{"A", {9}, 1, {}};
    CHECK(table.insert(std::move(duplicate)) == nullptr);
    CHECK(duplicate.request_id == "A" && duplicate.prompt_token_ids == std::vector<TokenId>{9});
    CHECK(table.find("A") == first && first->input().prompt_token_ids == std::vector<TokenId>{1, 2});
    first->cancel();
    CHECK(first->stopping() && !first->finish_reason());
    CHECK(!first->finish_after_cleanup() && !table.erase_finished("A"));
    CHECK(emits(first->confirm_computation(3, std::array<TokenId, 1>{11}), "A", {11}));
    CHECK(emits(first->confirm_computation(4, std::array<TokenId, 1>{12}), "A", {12}));
    CHECK(emits(first->confirm_cancellation(), "A", {}, FinishReason::Cancelled));
    CHECK(!first->confirm_cancellation().output);
    CHECK(std::ranges::equal(first->generated_tokens(), std::array<TokenId, 3>{10, 11, 12}));
    CHECK(first->state() == RequestState::DecodeLast && first->finish_reason() == FinishReason::Cancelled);
    CHECK(!table.erase_finished("A") && table.find("A") == first);
    CHECK(first->finish_after_cleanup());
    CHECK(table.erase_finished("A"));
    CHECK(table.find("A") == nullptr && !table.erase_finished("A"));
    CHECK(table.find("B") == other);
    CHECK(table.insert({"A", {3}, 4, {}}) != nullptr);
}

}  // namespace

int main() {
    chunked_prefill_then_decode();
    pd_handoff_preserves_history_and_emits_only_new_tokens();
    terminal_messages_without_tokens();
    cancellation_drains_before_table_erasure();
}
