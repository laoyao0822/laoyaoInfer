#include "../scheduler/check.h"
#include "engine/engine.h"
#include "engine/worker_channel/ipc_worker_channel.h"
#include "engine/worker_channel/wire_codec.h"
#include "kv_manager/kv_manager.h"
#include "request_service.grpc.pb.h"
#include "runtime/instance_runtime.h"

#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>

#include <array>
#include <chrono>
#include <csignal>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace laoyao::infer;

namespace {

using namespace std::chrono_literals;

template <class Predicate>
bool wait_until(Predicate&& pred, std::chrono::milliseconds timeout = 5000ms) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(5ms);
    }
    return pred();
}

WorkerLaunchConfig make_launch_config(const std::string& python_root, const std::string& worker_script,
                                      std::string mode = "normal") {
    WorkerLaunchConfig cfg;
    cfg.topology = ParallelTopology({.tp_size = 2});
    cfg.command = {"python3", worker_script};
    cfg.env = {{"PYTHONPATH", python_root}, {"PYTHONDONTWRITEBYTECODE", "1"}, {"FAKE_WORKER_MODE", std::move(mode)}};
    cfg.handshake_timeout_ms = 10000;
    cfg.shutdown_timeout_ms = 3000;
    return cfg;
}

// 1. 验证二进制 wire_codec 全 6 类消息编解码闭环与截断帧检测。
void wire_codec_round_trips_all_message_types() {
    const WorkerSpec spec{
        .rank = 1,
        .page_size = 16,
        .groups = {{CacheGroupKind::Full}, {CacheGroupKind::Swa, 64, 0}, {CacheGroupKind::LinearState, 0, 32}},
        .pools = {{0, 128, {0}}, {1, 64, {1, 2}}},
    };
    const auto spec_frame = wire::encode_worker_spec(spec);
    CHECK(wire::decode_worker_spec(std::span(spec_frame).subspan(wire::kFrameHeaderBytes)) == spec);

    const KVInitPlan init{1, "ns-1", 16, {{0, 100}, {1, 50}}};
    const auto init_frame = wire::encode_kv_init_plan(init);
    CHECK(wire::decode_kv_init_plan(std::span(init_frame).subspan(wire::kFrameHeaderBytes)) == init);

    const wire::InitAck ack{false, "oom"};
    const auto ack_frame = wire::encode_init_ack(ack);
    CHECK(wire::decode_init_ack(std::span(ack_frame).subspan(wire::kFrameHeaderBytes)) == ack);

    const ExecutionPlan plan{
        .step_id = 42,
        .rank = 0,
        .kind = ExecutionKind::Prefill,
        .new_requests = {{
            .request_id = "r1",
            .prompt_token_ids = {1, -2, 3},
            .max_new_tokens = 16,
            .eos_token_ids = {99},
            .begin = 0,
            .end = 3,
            .sample = true,
            .slots = {
                {0, 0, FullSlotDelta{{10, 20}}},
                {1, 1, SwaSlotDelta{2, {30}}},
                {2, 2, LinearStateDelta{40, 50, false}},
            },
        }},
        .cached_requests = {{
            .request_id = "r2",
            .begin = 4,
            .end = 5,
            .sample = true,
            .slot_deltas = {{2, 2, LinearStateDelta{std::nullopt, std::nullopt, true}}},
        }},
        .finished_request_ids = {"old-a", "old-b"},
    };
    const auto plan_frame = wire::encode_execution_plan(plan);
    CHECK(wire::decode_execution_plan(std::span(plan_frame).subspan(wire::kFrameHeaderBytes)) == plan);

    const WorkerOutput output{42, 0, {{"r1", 3, {7, 8}, false}, {"r2", 0, {}, true}}};
    const auto out_frame = wire::encode_worker_output(output);
    CHECK(wire::decode_worker_output(std::span(out_frame).subspan(wire::kFrameHeaderBytes)) == output);

    const auto shutdown_frame = wire::encode_shutdown();
    CHECK(shutdown_frame.size() == wire::kFrameHeaderBytes &&
          shutdown_frame[4] == static_cast<std::uint8_t>(wire::MsgType::Shutdown));

    bool threw = false;
    try {
        (void)wire::decode_worker_output(std::span(out_frame).subspan(wire::kFrameHeaderBytes, 3));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

// 2. 验证 TP=2 真多进程 Python Worker 握手对齐、Full+SWA+KDA 增量、Cleanup/Dummy 与优雅停机。
void ipc_tp2_hybrid_engine_lifecycle(const std::string& python_root, const std::string& worker_script) {
    auto channel = std::make_unique<IpcWorkerChannel>(make_launch_config(python_root, worker_script));
    Engine engine(ParallelTopology({.tp_size = 2}), std::move(channel), "ipc-tp2");

    const auto layout = engine.start();
    CHECK(layout.page_size == 4 && layout.groups.size() == 3);
    CHECK(layout.pool_sizes == (std::vector<std::size_t>{12, 14, 8}));

    KVManager kv(layout);
    const std::vector<TokenId> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    (void)kv.exchange(std::array{KVManager::Request{"A", prompt}});
    CHECK(kv.prepare("A", 8));

    // Step 1: Prefill [0, 8) -> 两卡建立 Full/SWA/KDA 初始块表。
    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"A", 0, 8, false}},
                   .new_requests = {{"A", prompt, 4, {99}}}},
                  kv);
    std::optional<StepResult> r1;
    CHECK(wait_until([&] {
        r1 = engine.poll_result();
        return r1.has_value();
    }));
    CHECK(r1->step_id == 1 && r1->items.size() == 1 && r1->items[0] == (ItemResult{"A", 8, {}, false}));

    // Step 2: 确认 [0, 8) 触发 SWA 裁剪与新页增量，Prefill 末块 [8, 10) 采样出首 token 10。
    kv.confirm("A", std::span(prompt).first(8));
    CHECK(kv.prepare("A", 10));
    engine.submit({.step_id = 2, .kind = StepKind::Prefill, .items = {{"A", 8, 10, true}}}, kv);
    std::optional<StepResult> r2;
    CHECK(wait_until([&] {
        r2 = engine.poll_result();
        return r2.has_value();
    }));
    CHECK(r2->step_id == 2 && r2->items.size() == 1 && r2->items[0] == (ItemResult{"A", 10, {10}, false}));

    // Step 3: 同尾页零增量 Decode [10, 11) 采样出 20；随后 Cleanup + Dummy + 停机。
    kv.confirm("A", prompt);
    CHECK(kv.prepare("A", 11));
    engine.submit({.step_id = 3, .kind = StepKind::Decode, .items = {{"A", 10, 11, true}}}, kv);
    std::optional<StepResult> r3;
    CHECK(wait_until([&] {
        r3 = engine.poll_result();
        return r3.has_value();
    }));
    CHECK(r3->step_id == 3 && r3->items[0] == (ItemResult{"A", 11, {20}, false}));

    engine.submit_cleanup(4, std::array<std::string, 1>{"A"});
    engine.submit_dummy(5);
    CHECK(engine.healthy());
    engine.shutdown();
}

// 3. 真实全链路：gRPC 客户端 -> InstanceRuntime -> Scheduler -> KVManager -> Engine -> IpcWorkerChannel -> 2 个 Python 进程。
void ipc_real_grpc_end_to_end_with_two_python_workers(const std::string& python_root,
                                                      const std::string& worker_script) {
    namespace wire_pb = laoyao::infer::v1;

    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.role = InstanceRole::Decode;
    args.scheduler.max_in_flight_steps = 2;
    args.parallel.tp_size = 2;

    auto channel = std::make_unique<IpcWorkerChannel>(make_launch_config(python_root, worker_script));
    InstanceRuntime runtime(args, std::move(channel), "ipc-grpc");
    int bound_port = 0;
    CHECK(runtime.start(&bound_port) && bound_port > 0);
    std::thread loop([&] { runtime.run(); });

    auto stub = wire_pb::RequestService::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(bound_port), grpc::InsecureChannelCredentials()));
    grpc::ClientContext ctx;
    auto stream = stub->Run(&ctx);

    wire_pb::RequestCommand cmd;
    auto* submit = cmd.mutable_submit();
    submit->set_request_id("ipc-grpc-1");
    submit->set_max_new_tokens(5);
    submit->add_eos_token_ids(99);
    submit->set_entry_stage(wire_pb::STAGE_DECODE);
    CHECK(stream->Write(cmd));

    std::vector<TokenId> received;
    wire_pb::FinishReason finish = wire_pb::FINISH_UNSPECIFIED;
    wire_pb::RequestEvent ev;
    while (stream->Read(&ev)) {
        CHECK(ev.request_id() == "ipc-grpc-1");
        received.insert(received.end(), ev.new_token_ids().begin(), ev.new_token_ids().end());
        if (ev.has_finish_reason()) finish = ev.finish_reason();
    }
    CHECK(stream->Finish().ok());
    CHECK(received == (std::vector<TokenId>{10, 20, 99}));
    CHECK(finish == wire_pb::FINISH_EOS);

    runtime.stop();
    loop.join();
    CHECK(runtime.engine()->healthy());
}

// 4. 容错测试：强杀非 output_rank（Rank 1）Python Worker，验证秒级检测、失败回报并自动优雅停机。
void ipc_sigkill_non_output_rank_fails_in_flight_and_exits(const std::string& python_root,
                                                           const std::string& worker_script) {
    ServerArgs args;
    args.role = InstanceRole::Prefill;
    args.parallel.tp_size = 2;

    auto channel = std::make_unique<IpcWorkerChannel>(make_launch_config(python_root, worker_script, "hang_on_exec"));
    auto* ipc = channel.get();

    InstanceRuntime runtime(args, std::move(channel), "ipc-crash");
    runtime.start_engine();
    const auto pids = ipc->worker_pids();
    CHECK(pids.size() == 2 && pids[0] > 0 && pids[1] > 0);

    std::thread loop([&] { runtime.run(); });

    GatewayRequest req;
    req.request_id = "crash-req";
    req.prompt_token_ids = {1, 2, 3, 4};
    req.max_new_tokens = 4;
    CHECK(runtime.io().try_submit(std::move(req)));
    CHECK(wait_until([&] { return runtime.engine()->in_flight_count() == 1; }));

    // 强杀非回包卡 Rank 1，monitor 线程应立即捕获 EOF/SIGKILL 并唤醒主循环失败收尾。
    CHECK(::kill(pids[1], SIGKILL) == 0);
    loop.join();

    const auto outputs = runtime.io().take_outputs();
    CHECK(outputs.size() == 1 && outputs[0].request_id == "crash-req" &&
          outputs[0].finish_reason == FinishReason::Error);
    CHECK(!runtime.engine()->healthy() && runtime.engine()->error().has_value());
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 3);
    const std::string python_root = argv[1];
    const std::string worker_script = argv[2];

    wire_codec_round_trips_all_message_types();
    ipc_tp2_hybrid_engine_lifecycle(python_root, worker_script);
    ipc_real_grpc_end_to_end_with_two_python_workers(python_root, worker_script);
    ipc_sigkill_non_output_rank_fails_in_flight_and_exits(python_root, worker_script);
    return 0;
}
