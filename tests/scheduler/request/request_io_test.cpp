#include "../check.h"
#include "scheduler/request/request_io/request_io.h"

#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

using namespace laoyao::infer;

namespace {

void step_takes_the_whole_burst_in_order() {
    using Clock = std::chrono::steady_clock;
    constexpr std::size_t count = 2048;
    RequestIO io;
    CHECK(io.take_for_step(0).empty());
    const auto from_server = Clock::time_point{};
    CHECK(io.try_submit({"A", {1}, 8, {}, GatewayRequest::Stage::Prefill, from_server}));
    const auto before_submit = Clock::now();
    CHECK(io.try_submit({"B", {2}, 8, {}, GatewayRequest::Stage::Decode}));
    const auto after_submit = Clock::now();
    for (std::size_t i = 0; i < count; ++i) {
        const auto id = std::to_string(i);
        CHECK(io.try_cancel({id}));
        io.enqueue_output({id, {42}, FinishReason::Eos});
    }
    CHECK(io.take_for_step(0).empty());

    auto batch = io.take_for_step(1);
    auto outputs = io.take_outputs();
    CHECK(batch.size() == count + 2 && outputs.size() == count);
    CHECK(std::get<GatewayRequest>(batch[0]).received_at == from_server);
    const auto& b = std::get<GatewayRequest>(batch[1]);
    CHECK(b.request_id == "B" && b.entry_stage == GatewayRequest::Stage::Decode);
    CHECK(before_submit <= b.received_at && b.received_at <= after_submit);
    for (std::size_t i = 0; i < count; ++i) {
        CHECK(std::get<CancelRequest>(batch[i + 2]).request_id == std::to_string(i));
        CHECK(outputs[i].request_id == std::to_string(i) && outputs[i].new_token_ids == std::vector<TokenId>{42});
    }
    CHECK(io.try_cancel({"next"}));
    CHECK(io.take_for_step(0).empty());
    CHECK(io.take_for_step(1).empty());
    const auto next = io.take_for_step(2);
    CHECK(next.size() == 1 && std::get<CancelRequest>(next[0]).request_id == "next");
    CHECK(io.take_outputs().empty());
}

void two_threads_exchange_ordered_messages() {
    constexpr int count = 2048;
    RequestIO io;
    std::thread transport([&] {
        for (int i = 0; i < count; ++i) CHECK(io.try_cancel({std::to_string(i)}));
        int received = 0;
        while (received < count) {
            for (const auto& output : io.take_outputs()) {
                CHECK(output.request_id == std::to_string(received));
                ++received;
            }
            std::this_thread::yield();
        }
    });

    int processed = 0;
    for (std::uint64_t step = 0; processed < count; ++step) {
        for (auto& message : io.take_for_step(step)) {
            auto& cancel = std::get<CancelRequest>(message);
            CHECK(cancel.request_id == std::to_string(processed));
            io.enqueue_output({std::move(cancel.request_id), {}, FinishReason::Cancelled});
            ++processed;
        }
        std::this_thread::yield();
    }
    transport.join();
}

}  // namespace

int main() {
    step_takes_the_whole_burst_in_order();
    two_threads_exchange_ordered_messages();
}
