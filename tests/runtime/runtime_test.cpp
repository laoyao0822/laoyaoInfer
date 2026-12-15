#include "../scheduler/check.h"
#include "engine/worker_channel/in_process_worker_channel.h"
#include "request_service.grpc.pb.h"
#include "runtime/instance_runtime.h"
#include "runtime/wakeup_signal.h"

#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>

#include <array>
#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

using namespace laoyao::infer;

namespace {

using namespace std::chrono_literals;

GatewayRequest make_request(std::string id, std::vector<TokenId> prompt, std::size_t max_new_tokens = 4,
                            std::vector<TokenId> eos = {}) {
    GatewayRequest req;
    req.request_id = std::move(id);
    req.prompt_token_ids = std::move(prompt);
    req.max_new_tokens = max_new_tokens;
    req.eos_token_ids = std::move(eos);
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

template <class Predicate>
bool wait_until(Predicate&& pred) {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return pred();
}

std::vector<WorkerSpec> make_tp2_specs() {
    const std::vector<CacheGroupSpec> groups{{.kind = CacheGroupKind::Full}};
    return {
        {0, 4, groups, {{0, 16, {0}}}},
        {1, 4, groups, {{0, 16, {0}}}},
    };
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

// 验证 Engine 接入 InstanceRuntime：两段 Chunked Prefill 采样交接并在空轮自动下发 Cleanup。
void runtime_with_engine_runs_chunked_prefill_and_cleanup() {
    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.role = InstanceRole::Prefill;
    args.scheduler.chunked_prefill_size = 4;
    args.scheduler.max_batch_tokens = 4;
    args.parallel.tp_size = 2;

    std::atomic<int> prefill_steps{0};
    std::atomic<int> cleanup_steps{0};
    std::mutex mu;
    std::vector<std::string> cleaned_ids;

    auto channel = std::make_unique<InProcessWorkerChannel>(make_tp2_specs());
    auto* ch = channel.get();
    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        CHECK(plans.size() == 2);
        const auto& p0 = plans[0];
        if (p0.kind == ExecutionKind::Cleanup) {
            {
                std::lock_guard lock(mu);
                cleaned_ids = p0.finished_request_ids;
            }
            cleanup_steps.fetch_add(1, std::memory_order_release);
            return;
        }
        prefill_steps.fetch_add(1, std::memory_order_release);
        WorkerOutput out{.step_id = p0.step_id, .rank = 0};
        for (const auto& req : p0.new_requests) {
            out.items.push_back({req.request_id, req.end, req.sample ? std::vector<TokenId>{42} : std::vector<TokenId>{}, false});
        }
        for (const auto& req : p0.cached_requests) {
            out.items.push_back({req.request_id, req.end, req.sample ? std::vector<TokenId>{42} : std::vector<TokenId>{}, false});
        }
        ch->push_output(std::move(out));
    });

    InstanceRuntime runtime(args, std::move(channel), "rt-prefill");
    runtime.start_engine();
    CHECK(runtime.kv_manager() != nullptr && runtime.engine() != nullptr && runtime.engine()->started());

    std::thread loop([&] { runtime.run(); });
    CHECK(runtime.io().try_submit(make_request("req-p", {1, 2, 3, 4, 5, 6, 7, 8}, 4)));

    std::vector<RequestOutput> collected;
    CHECK(wait_until([&] {
        auto batch = runtime.io().take_outputs();
        collected.insert(collected.end(), batch.begin(), batch.end());
        return !collected.empty() && collected.back().handoff_complete;
    }));
    CHECK(wait_until([&] { return cleanup_steps.load(std::memory_order_acquire) >= 1; }));

    runtime.stop();
    loop.join();

    CHECK(prefill_steps.load(std::memory_order_acquire) == 2);
    CHECK(collected.size() == 2);
    CHECK(collected[0].request_id == "req-p" && collected[0].new_token_ids == std::vector<TokenId>{42} &&
          !collected[0].handoff_complete);
    CHECK(collected[1].request_id == "req-p" && collected[1].new_token_ids.empty() && collected[1].handoff_complete);
    CHECK(cleaned_ids == std::vector<std::string>{"req-p"});
    CHECK(runtime.scheduler().active_request_count() == 0);
    CHECK(ch->is_shutdown());
}

// 验证 Engine 接入 InstanceRuntime：多步 Decode 流水线流式吐 token 直到 EOS 并完成清理。
void runtime_with_engine_streams_decode_until_eos() {
    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.role = InstanceRole::Decode;
    args.scheduler.max_in_flight_steps = 2;
    args.parallel.tp_size = 2;

    std::atomic<int> decode_idx{0};
    std::atomic<int> cleanup_steps{0};
    const std::array<TokenId, 3> scripted_tokens{10, 20, 99};

    auto channel = std::make_unique<InProcessWorkerChannel>(make_tp2_specs());
    auto* ch = channel.get();
    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        const auto& p0 = plans[0];
        if (p0.kind == ExecutionKind::Cleanup) {
            cleanup_steps.fetch_add(1, std::memory_order_release);
            return;
        }
        WorkerOutput out{.step_id = p0.step_id, .rank = 0};
        const auto idx = static_cast<std::size_t>(decode_idx.fetch_add(1, std::memory_order_relaxed));
        const TokenId tok = idx < scripted_tokens.size() ? scripted_tokens[idx] : 99;
        for (const auto& req : p0.new_requests) out.items.push_back({req.request_id, req.end, {tok}, false});
        for (const auto& req : p0.cached_requests) out.items.push_back({req.request_id, req.end, {tok}, false});
        ch->push_output(std::move(out));
    });

    InstanceRuntime runtime(args, std::move(channel), "rt-decode");
    runtime.start_engine();
    std::thread loop([&] { runtime.run(); });

    CHECK(runtime.io().try_submit(make_request("req-d", {}, 5, {99})));

    std::vector<TokenId> streamed_tokens;
    std::optional<FinishReason> finish_reason;
    CHECK(wait_until([&] {
        for (const auto& out : runtime.io().take_outputs()) {
            streamed_tokens.insert(streamed_tokens.end(), out.new_token_ids.begin(), out.new_token_ids.end());
            if (out.finish_reason) finish_reason = out.finish_reason;
        }
        return finish_reason.has_value();
    }));
    CHECK(wait_until([&] { return cleanup_steps.load(std::memory_order_acquire) >= 1; }));

    runtime.stop();
    loop.join();

    CHECK(streamed_tokens == (std::vector<TokenId>{10, 20, 99}));
    CHECK(finish_reason == FinishReason::Eos);
    CHECK(runtime.scheduler().active_request_count() == 0);
}

// 验证在途期间 Worker 崩溃：自动失败并回报给客户端，InstanceRuntime 自行退出不卡死。
void runtime_exits_cleanly_and_fails_requests_on_worker_crash() {
    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.role = InstanceRole::Prefill;
    args.parallel.tp_size = 2;

    std::atomic<bool> dispatched{false};
    auto channel = std::make_unique<InProcessWorkerChannel>(
        make_tp2_specs(), [&](std::span<const ExecutionPlan>) { dispatched.store(true, std::memory_order_release); });
    auto* ch = channel.get();

    InstanceRuntime runtime(args, std::move(channel), "rt-crash");
    runtime.start_engine();
    std::thread loop([&] { runtime.run(); });

    CHECK(runtime.io().try_submit(make_request("req-c", {1, 2, 3, 4}, 4)));
    CHECK(wait_until([&] { return dispatched.load(std::memory_order_acquire); }));

    ch->report_error("simulated cuda crash");
    // 不手动调用 runtime.stop()，控制循环应检测到崩溃后自行排空失败并退出。
    loop.join();

    const auto outputs = runtime.io().take_outputs();
    CHECK(outputs.size() == 1 && outputs[0].request_id == "req-c" && outputs[0].finish_reason == FinishReason::Error);
    CHECK(!runtime.engine()->healthy());
    CHECK(ch->is_shutdown());
}

// 真实 gRPC 端到端闭环：gRPC 客户端 -> RequestServer -> Scheduler -> KVManager -> Engine -> Mock Worker -> 流式返回。
void runtime_with_engine_serves_real_grpc_stream() {
    namespace wire = laoyao::infer::v1;

    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.role = InstanceRole::Decode;
    args.scheduler.max_in_flight_steps = 2;
    args.parallel.tp_size = 2;

    std::atomic<int> decode_idx{0};
    const std::array<TokenId, 3> scripted_tokens{10, 20, 99};

    auto channel = std::make_unique<InProcessWorkerChannel>(make_tp2_specs());
    auto* ch = channel.get();
    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        const auto& p0 = plans[0];
        if (p0.kind == ExecutionKind::Cleanup) return;
        WorkerOutput out{.step_id = p0.step_id, .rank = 0};
        const auto idx = static_cast<std::size_t>(decode_idx.fetch_add(1, std::memory_order_relaxed));
        const TokenId tok = idx < scripted_tokens.size() ? scripted_tokens[idx] : 99;
        for (const auto& req : p0.new_requests) out.items.push_back({req.request_id, req.end, {tok}, false});
        for (const auto& req : p0.cached_requests) out.items.push_back({req.request_id, req.end, {tok}, false});
        ch->push_output(std::move(out));
    });

    InstanceRuntime runtime(args, std::move(channel), "rt-grpc");
    int bound_port = 0;
    CHECK(runtime.start(&bound_port) && bound_port > 0);
    std::thread loop([&] { runtime.run(); });

    auto stub = wire::RequestService::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(bound_port), grpc::InsecureChannelCredentials()));
    grpc::ClientContext ctx;
    auto stream = stub->Run(&ctx);

    wire::RequestCommand cmd;
    auto* submit = cmd.mutable_submit();
    submit->set_request_id("grpc-req-1");
    submit->set_max_new_tokens(5);
    submit->add_eos_token_ids(99);
    submit->set_entry_stage(wire::STAGE_DECODE);
    CHECK(stream->Write(cmd));

    std::vector<TokenId> received_tokens;
    wire::FinishReason finish = wire::FINISH_UNSPECIFIED;
    wire::RequestEvent ev;
    while (stream->Read(&ev)) {
        CHECK(ev.request_id() == "grpc-req-1");
        received_tokens.insert(received_tokens.end(), ev.new_token_ids().begin(), ev.new_token_ids().end());
        if (ev.has_finish_reason()) finish = ev.finish_reason();
    }
    CHECK(stream->Finish().ok());
    CHECK(received_tokens == (std::vector<TokenId>{10, 20, 99}));
    CHECK(finish == wire::FINISH_EOS);

    runtime.stop();
    loop.join();
    CHECK(ch->is_shutdown());
}

void runtime_auto_mounts_cuda_graph_planner_from_server_args() {
    auto ch_ptr = std::make_unique<InProcessWorkerChannel>(make_tp2_specs());
    auto* ch = ch_ptr.get();
    std::mutex mu;
    std::vector<std::optional<GraphStepMeta>> seen_metas;
    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        for (const auto& p : plans) {
            if (p.rank != 0 || p.kind == ExecutionKind::Cleanup) continue;
            {
                std::lock_guard<std::mutex> lock(mu);
                seen_metas.push_back(p.graph_meta);
            }
            WorkerOutput out{.step_id = p.step_id, .rank = p.rank};
            for (const auto& r : p.new_requests) out.items.push_back({r.request_id, r.end, {99}, false});
            for (const auto& r : p.cached_requests) out.items.push_back({r.request_id, r.end, {99}, false});
            ch->push_output(std::move(out));
        }
    });

    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.role = InstanceRole::Decode;
    args.parallel.tp_size = 2;
    args.scheduler.max_batch_size = 16;
    args.engine.enable_cuda_graph = true;
    args.engine.cuda_graph_max_bs = 6;  // 自动解析为 {1, 2, 4, 6}

    InstanceRuntime runtime(args, std::move(ch_ptr), "rt-cg-auto");
    runtime.start_engine();
    // 同时提交 9 条 Decode 请求（超出 cuda_graph_max_bs=6）：
    // 必须按 6 条 + 3 条分两批排队执行，两批均命中 Full CUDA Graph（6 -> 4），绝不退回 Eager！
    for (int i = 1; i <= 9; ++i) {
        CHECK(runtime.io().try_submit(make_request("d" + std::to_string(i), {}, 1, {99})));
    }
    std::thread loop([&] { runtime.run(); });

    std::size_t finished = 0;
    CHECK(wait_until([&] {
        for (const auto& out : runtime.io().take_outputs()) {
            if (out.finish_reason.has_value()) ++finished;
        }
        return finished == 9;
    }));

    runtime.stop();
    loop.join();
    CHECK(seen_metas.size() >= 2);
    for (const auto& m : seen_metas) CHECK(m.has_value() && m->mode == GraphMode::Full);
    CHECK(seen_metas.front() == (GraphStepMeta{GraphMode::Full, 6, 6}));
}

void runtime_drains_idle_cross_step_migrations_via_cleanup() {
    const std::vector<CacheGroupSpec> groups{{CacheGroupKind::Full}};
    const std::vector<WorkerSpec> specs{
        {0, 4, groups, {{0, 4, {0}, PoolTier::DeviceHBM, false}, {1, 8, {0}, PoolTier::HostDRAM, true}}},
    };
    auto ch_ptr = std::make_unique<InProcessWorkerChannel>(specs);
    auto* ch = ch_ptr.get();
    std::mutex mu;
    std::vector<std::uint64_t> pending_xfers;
    std::size_t drain_cleanup_count = 0;

    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        for (const auto& p : plans) {
            if (p.kind == ExecutionKind::Cleanup && p.transfers.empty()) {
                std::vector<std::uint64_t> drained;
                {
                    std::lock_guard<std::mutex> lock(mu);
                    ++drain_cleanup_count;
                    drained.swap(pending_xfers);
                }
                if (!drained.empty()) {
                    WorkerOutput ack{.step_id = std::nullopt, .rank = p.rank};
                    for (const auto id : drained) ack.completed_transfers.push_back({id, true});
                    ch->push_output(std::move(ack));
                }
                continue;
            }
            if (!p.transfers.empty()) {
                std::lock_guard<std::mutex> lock(mu);
                for (const auto& x : p.transfers) pending_xfers.push_back(x.transfer_id);
            }
            WorkerOutput out{.step_id = p.step_id, .rank = p.rank};
            for (const auto& r : p.new_requests) out.items.push_back({r.request_id, r.end, {99}, false});
            ch->push_output(std::move(out));  // 故意延迟搬运回执，等空闲 submit_cleanup 排空！
        }
    });

    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.role = InstanceRole::Prefill;
    args.parallel.tp_size = 1;
    args.kv_manager.enable_watermark = true;
    args.kv_manager.hbm_high_watermark = 0.25;
    args.kv_manager.hbm_low_watermark = 0.0;
    args.kv_manager.max_demote_per_step = 2;

    InstanceRuntime runtime(args, std::move(ch_ptr), "rt-idle-drain");
    runtime.start_engine();
    CHECK(runtime.io().try_submit(make_request("r1", {1, 2, 3, 4, 5, 6, 7, 8}, 1, {99})));
    std::thread loop([&] { runtime.run(); });

    CHECK(wait_until([&] {
        return runtime.kv_manager()->capacities()[0].used() == 0 &&
               runtime.kv_manager()->capacities()[1].used() == 2 &&
               runtime.scheduler().in_flight_migration_count() == 0;
    }));
    runtime.stop();
    loop.join();
    CHECK(drain_cleanup_count >= 1);
}

}  // namespace

int main() {
    wakeup_signal_preserves_sticky_notify_and_wakes_waiter();
    runtime_sleeps_when_idle_and_wakes_on_request();
    runtime_drains_final_cancellation_on_stop();
    runtime_with_engine_runs_chunked_prefill_and_cleanup();
    runtime_with_engine_streams_decode_until_eos();
    runtime_exits_cleanly_and_fails_requests_on_worker_crash();
    runtime_with_engine_serves_real_grpc_stream();
    runtime_auto_mounts_cuda_graph_planner_from_server_args();
    runtime_drains_idle_cross_step_migrations_via_cleanup();
    return 0;
}
