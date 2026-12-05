#include "../scheduler/check.h"
#include "runtime/instance_runtime.h"
#include "runtime/wakeup_signal.h"

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

using namespace laoyao::infer;

namespace {

using namespace std::chrono_literals;

GatewayRequest make_request(std::string id, std::vector<TokenId> prompt) {
    GatewayRequest req;
    req.request_id = std::move(id);
    req.prompt_token_ids = std::move(prompt);
    req.max_new_tokens = 4;
    return req;
}

std::vector<RequestOutput> wait_for_outputs(RequestIO& io) {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (std::chrono::steady_clock::now() < deadline) {
        if (auto outputs = io.take_outputs(); !outputs.empty()) return outputs;
        std::this_thread::sleep_for(2ms);
    }
    return {};
}

void wakeup_signal_preserves_sticky_notify_and_wakes_waiter() {
    WakeupSignal signal;
    // 先 notify 再 wait 不丢唤醒。
    signal.notify();
    signal.wait();
    CHECK(!signal.stopped());

    // clear 后跨线程 notify 正常唤醒。
    signal.clear();
    std::atomic<bool> woken{false};
    std::thread waiter([&] {
        signal.wait();
        woken.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(10ms);
    CHECK(!woken.load(std::memory_order_acquire));
    signal.notify();
    waiter.join();
    CHECK(woken.load(std::memory_order_acquire));

    // stop 唤醒阻塞中的等待方并置位停止状态。
    signal.clear();
    std::thread stop_waiter([&] { signal.wait(); });
    std::this_thread::sleep_for(10ms);
    signal.stop();
    stop_waiter.join();
    CHECK(signal.stopped());
}

void runtime_sleeps_when_idle_and_wakes_on_request() {
    InstanceRuntime runtime;
    std::thread loop([&] { runtime.run(); });

    // 空闲等待期间应阻塞挂起而非忙等空转。
    std::this_thread::sleep_for(30ms);

    CHECK(runtime.io().try_submit(make_request("req-1", {1, 2, 3})));
    CHECK(runtime.io().try_cancel({"req-1"}));
    const auto outputs = wait_for_outputs(runtime.io());
    CHECK(outputs.size() == 1 && outputs[0].request_id == "req-1" &&
          outputs[0].finish_reason == FinishReason::Cancelled);

    runtime.stop();
    loop.join();
    CHECK(runtime.scheduler().active_request_count() == 0);
    CHECK(runtime.scheduler().in_flight_step_count() == 0);
    // 空闲挂起时 step 次数应为个位数（初始轮 + 唤醒轮 + 停机排空轮），而非 30ms 空转的数十万次。
    CHECK(runtime.scheduler().step_count() <= 10);
}

void runtime_drains_final_cancellation_on_stop() {
    InstanceRuntime runtime;
    CHECK(runtime.io().try_submit(make_request("req-2", {7, 8})));
    CHECK(runtime.io().try_cancel({"req-2"}));
    runtime.stop();
    runtime.run();

    const auto outputs = runtime.io().take_outputs();
    CHECK(outputs.size() == 1 && outputs[0].request_id == "req-2" &&
          outputs[0].finish_reason == FinishReason::Cancelled);
    CHECK(runtime.scheduler().active_request_count() == 0);
    CHECK(runtime.scheduler().step_count() == 1);
}

}  // namespace

int main() {
    wakeup_signal_preserves_sticky_notify_and_wakes_waiter();
    runtime_sleeps_when_idle_and_wakes_on_request();
    runtime_drains_final_cancellation_on_stop();
    return 0;
}
