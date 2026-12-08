#include "../scheduler/check.h"
#include "engine/engine.h"
#include "engine/planner/cuda_graph_planner.h"
#include "engine/planner/kv_delta_planner.h"
#include "engine/planner/kv_transfer_planner.h"
#include "engine/worker_channel/ipc_worker_channel.h"
#include "engine/worker_channel/shared_memory_region.h"
#include "engine/worker_channel/wire_codec.h"
#include "kv_manager/kv_manager.h"
#include "request_service.grpc.pb.h"
#include "runtime/instance_runtime.h"

#include <arpa/inet.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <csignal>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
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
        .pools = {{0, 128, {0}, PoolTier::DeviceHBM, false, 4096}, {1, 64, {1, 2}, PoolTier::HostDRAM, true, 8192}},
    };
    const auto spec_frame = wire::encode_worker_spec(spec);
    CHECK(wire::decode_worker_spec(std::span(spec_frame).subspan(wire::kFrameHeaderBytes)) == spec);

    const KVInitPlan init{1, "ns-1", 16, {{0, 100, PoolTier::DeviceHBM, 4096, -1}, {1, 50, PoolTier::HostDRAM, 8192, 0}}};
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
        .transfers = {{77, 0, 5, 1, 12}, {78, 1, 13, 0, 6}},
    };
    const auto plan_frame = wire::encode_execution_plan(plan);
    CHECK(wire::decode_execution_plan(std::span(plan_frame).subspan(wire::kFrameHeaderBytes)) == plan);

    ExecutionPlan plan_eager = plan;
    plan_eager.graph_meta = GraphStepMeta{.mode = GraphMode::Eager, .padded_tokens = 0, .padded_bs = 0};
    const auto eager_frame = wire::encode_execution_plan(plan_eager);
    CHECK(wire::decode_execution_plan(std::span(eager_frame).subspan(wire::kFrameHeaderBytes)) == plan_eager);

    ExecutionPlan plan_full = plan;
    plan_full.kind = ExecutionKind::Decode;
    plan_full.graph_meta = GraphStepMeta{.mode = GraphMode::Full, .padded_tokens = 8, .padded_bs = 8};
    const auto full_frame = wire::encode_execution_plan(plan_full);
    CHECK(wire::decode_execution_plan(std::span(full_frame).subspan(wire::kFrameHeaderBytes)) == plan_full);

    auto bad_graph_frame = full_frame;
    bad_graph_frame[bad_graph_frame.size() - 17] = 99;  // invalid GraphMode byte
    bool bad_graph_threw = false;
    try {
        (void)wire::decode_execution_plan(std::span(bad_graph_frame).subspan(wire::kFrameHeaderBytes));
    } catch (const std::runtime_error&) {
        bad_graph_threw = true;
    }
    CHECK(bad_graph_threw);

    const WorkerOutput output{42, 0, {{"r1", 3, {7, 8}, false}, {"r2", 0, {}, true}}, {{77, true}, {78, false}}};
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

// 5. 真实 4 进程 DP=2×TP=2 + 共享 DRAM 测试：双 output_rank(0, 2) 并发回包聚合、单 DP 步及强杀 DP1 rank 3 容错。
void ipc_dp2_tp2_four_python_workers_with_shared_dram(const std::string& python_root,
                                                      const std::string& worker_script) {
    WorkerLaunchConfig cfg;
    cfg.topology = ParallelTopology({.tp_size = 2, .dp_size = 2});
    cfg.command = {"python3", worker_script};
    cfg.env = {{"PYTHONPATH", python_root}, {"PYTHONDONTWRITEBYTECODE", "1"}, {"FAKE_WORKER_MODE", "dp2_dram"}};
    cfg.handshake_timeout_ms = 10000;
    cfg.shutdown_timeout_ms = 3000;

    auto channel = std::make_unique<IpcWorkerChannel>(cfg);
    auto* ipc = channel.get();
    Engine engine(cfg.topology, std::move(channel), "ipc-dp2-dram");

    const auto layout = engine.start();
    // 4 个真实 Python 进程握手产出：pool 0 = DP0 HBM(12), pool 1 = Shared DRAM(64, tp_shared), pool 2 = DP1 HBM(18)。
    CHECK(layout.pool_sizes == (std::vector<std::size_t>{12, 64, 18}));
    CHECK(layout.pool_metas.size() == 3);
    CHECK(layout.pool_metas[0].tier == PoolTier::DeviceHBM && layout.pool_metas[0].domain_id == 0 &&
          layout.pool_metas[0].demote_pool == PoolId{1});
    CHECK(layout.pool_metas[1].tier == PoolTier::HostDRAM && layout.pool_metas[1].tp_shared);
    CHECK(layout.pool_metas[2].tier == PoolTier::DeviceHBM && layout.pool_metas[2].domain_id == 1 &&
          layout.pool_metas[2].demote_pool == PoolId{1});

    KVManager kv(layout);
    const std::vector<TokenId> pa{1, 2, 3, 4};
    const std::vector<TokenId> pb{5, 6, 7, 8};
    (void)kv.exchange(std::array{KVManager::Request{"A", pa}, KVManager::Request{"B", pb}});
    CHECK(kv.prepare("A", 4, std::array<PoolId, 1>{0}));
    CHECK(kv.prepare("B", 4, std::array<PoolId, 1>{2}));

    // Step 1: 双 DP 并发（A -> DP0 output_rank 0, B -> DP1 output_rank 2），验证 Engine 跨进程双口汇聚。
    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"A", 0, 4, true, {0}}, {"B", 0, 4, true, {1}}},
                   .new_requests = {{"A", pa, 4, {}}, {"B", pb, 4, {}}}},
                  kv);
    std::optional<StepResult> r1;
    CHECK(wait_until([&] {
        r1 = engine.poll_result();
        return r1.has_value();
    }));
    CHECK(r1->step_id == 1 && r1->items.size() == 2);
    CHECK(r1->items[0] == (ItemResult{"A", 4, {10}, false}));
    CHECK(r1->items[1] == (ItemResult{"B", 4, {110}, false}));

    // Step 2: 仅 DP1 执行 Decode -> 只唤醒 ranks 2,3，output_rank 2 独立回包。
    kv.confirm("B", pb);
    CHECK(kv.prepare("B", 5, std::array<PoolId, 1>{2}));
    engine.submit({.step_id = 2, .kind = StepKind::Decode, .items = {{"B", 4, 5, true, {1}}}}, kv);
    std::optional<StepResult> r2;
    CHECK(wait_until([&] {
        r2 = engine.poll_result();
        return r2.has_value();
    }));
    CHECK(r2->step_id == 2 && r2->items.size() == 1 && r2->items[0] == (ItemResult{"B", 5, {120}, false}));

    // 强杀 DP1 非输出 rank 3，验证 monitor 线程实时感知异常并标记不健康。
    const auto pids = ipc->worker_pids();
    CHECK(pids.size() == 4 && pids[3] > 0);
    CHECK(::kill(pids[3], SIGKILL) == 0);
    CHECK(wait_until([&] { return !engine.healthy(); }));
    engine.shutdown();
}

std::string http_get(int port, std::string_view path) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    CHECK(::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);

    const std::string req = "GET " + std::string(path) + " HTTP/1.1\r\nHost: localhost\r\n\r\n";
    CHECK(::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
    std::string raw;
    char buf[1024];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return raw;
}

TokenId run_grpc_prefill_one(int grpc_port, const std::string& req_id, const std::vector<TokenId>& prompt) {
    namespace wire = laoyao::infer::v1;
    auto stub = wire::RequestService::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(grpc_port), grpc::InsecureChannelCredentials()));
    grpc::ClientContext ctx;
    auto stream = stub->Run(&ctx);

    wire::RequestCommand cmd;
    auto* submit = cmd.mutable_submit();
    submit->set_request_id(req_id);
    for (TokenId tok : prompt) submit->add_prompt_token_ids(tok);
    submit->set_max_new_tokens(4);
    submit->set_entry_stage(wire::STAGE_PREFILL);
    CHECK(stream->Write(cmd));

    TokenId first_token = -1;
    bool got_handoff = false;
    wire::RequestEvent ev;
    while (stream->Read(&ev)) {
        CHECK(ev.request_id() == req_id);
        if (ev.new_token_ids_size() > 0) first_token = ev.new_token_ids(0);
        if (ev.has_handoff_complete()) got_handoff = true;
    }
    CHECK(stream->Finish().ok());
    CHECK(got_handoff && first_token >= 0);
    return first_token;
}

// 6. 真实 4 进程 DP=2×TP=2×EP=2 全闭环：InstanceRuntime + DpLoadBalancer + DomainPlacement + gRPC + HTTP 监控。
void ipc_dp2_tp2_ep2_instance_runtime_end_to_end_grpc_and_monitor(const std::string& python_root,
                                                                  const std::string& worker_script) {
    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.monitor.monitor_address = "127.0.0.1:0";
    args.monitor.enable_metrics = true;
    args.role = InstanceRole::Prefill;
    args.scheduler.dp_balance_policy = DpBalancePolicy::PrefixAffinity;
    args.parallel = {.tp_size = 2, .pp_size = 1, .cp_size = 1, .dp_size = 2, .ep_size = 2};

    WorkerLaunchConfig cfg;
    cfg.topology = ParallelTopology(args.parallel);
    cfg.command = {"python3", worker_script};
    cfg.env = {{"PYTHONPATH", python_root}, {"PYTHONDONTWRITEBYTECODE", "1"}, {"FAKE_WORKER_MODE", "dp2_dram"}};
    cfg.handshake_timeout_ms = 10000;
    cfg.shutdown_timeout_ms = 3000;

    InstanceRuntime runtime(args, std::make_unique<IpcWorkerChannel>(cfg), "ipc-dp2-ep2-e2e");
    int grpc_port = 0;
    int monitor_port = 0;
    CHECK(runtime.start(&grpc_port, &monitor_port) && grpc_port > 0 && monitor_port > 0);

    // 启动即通过 HTTP /load 看到两个 DP 域各自的 HBM 容量（12 / 18）与整机共享 DRAM（64）。
    const auto init_load = http_get(monitor_port, "/load");
    CHECK(init_load.find("200 OK") != std::string::npos);
    CHECK(init_load.find("\"dram_total_pages\":64") != std::string::npos);
    CHECK(init_load.find("\"domain_id\":0") != std::string::npos);
    CHECK(init_load.find("\"hbm_total_pages\":12") != std::string::npos);
    CHECK(init_load.find("\"domain_id\":1") != std::string::npos);
    CHECK(init_load.find("\"hbm_total_pages\":18") != std::string::npos);

    std::thread loop([&] { runtime.run(); });

    // 1) 单条请求走 DP 0（token=10），另一域 DP 1 自动走 EP 锁步 Dummy。
    CHECK(run_grpc_prefill_one(grpc_port, "ep-r1", {1, 2, 3, 4}) == 10);
    CHECK(wait_until([&] {
        const auto m = runtime.monitor().metrics_snapshot();
        return m && m->requests_finished_total == 1 && m->dummy_steps_total >= 1;
    }));

    // 2) 同前缀请求通过 PrefixAffinity 路由回 DP 0（仍返回 token=10）并命中 4 个前缀 token。
    CHECK(run_grpc_prefill_one(grpc_port, "ep-r2", {1, 2, 3, 4}) == 10);
    CHECK(wait_until([&] {
        const auto m = runtime.monitor().metrics_snapshot();
        return m && m->requests_finished_total == 2 && m->prefix_hit_tokens_total == 4;
    }));

    // 3) 新不相关前缀避开已有显存占用和历史步耗时的 DP 0，路由到空闲 DP 1（返回 token=110）。
    CHECK(run_grpc_prefill_one(grpc_port, "ep-r3", {9, 10, 11, 12}) == 110);

    // 4) 双线程并发提交两条新请求，验证多 DP 并发流式返回均正确无错乱。
    TokenId t4 = -1;
    TokenId t5 = -1;
    std::thread c4([&] { t4 = run_grpc_prefill_one(grpc_port, "ep-r4", {21, 22, 23, 24}); });
    std::thread c5([&] { t5 = run_grpc_prefill_one(grpc_port, "ep-r5", {31, 32, 33, 34}); });
    c4.join();
    c5.join();
    CHECK(t4 == 10 || t4 == 110);
    CHECK(t5 == 10 || t5 == 110);

    CHECK(wait_until([&] {
        const auto m = runtime.monitor().metrics_snapshot();
        return m && m->requests_finished_total == 5;
    }));

    const auto metrics = http_get(monitor_port, "/metrics");
    CHECK(metrics.find("200 OK") != std::string::npos);
    CHECK(metrics.find("laoyao_requests_finished_total 5\n") != std::string::npos);
    CHECK(metrics.find("laoyao_prefix_hit_tokens_total 4\n") != std::string::npos);
    CHECK(metrics.find("laoyao_domain_hbm_total_pages{domain=\"0\"} 12\n") != std::string::npos);
    CHECK(metrics.find("laoyao_domain_hbm_total_pages{domain=\"1\"} 18\n") != std::string::npos);
    CHECK(runtime.monitor().metrics_snapshot()->dummy_steps_total >= 3);

    runtime.stop();
    loop.join();
}

// 7. 真实 4 进程 DP=2×TP=2×EP=2 水位降级闭环：HBM 触达高水位 -> 自动颁发 MigrationLease -> IPC KVTransferOp
//    (tp_shared 单写者仅下发 rank 0/2) -> TransferResult 回执 relocate 释放 HBM -> HTTP /load & /metrics 实时可观测。
void ipc_dp2_tp2_ep2_watermark_demote_closed_loop(const std::string& python_root,
                                                  const std::string& worker_script) {
    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.monitor.monitor_address = "127.0.0.1:0";
    args.monitor.enable_metrics = true;
    args.role = InstanceRole::Prefill;
    args.scheduler.dp_balance_policy = DpBalancePolicy::RoundRobin;
    args.parallel = {.tp_size = 2, .pp_size = 1, .cp_size = 1, .dp_size = 2, .ep_size = 2};
    args.kv_manager = {
        .enable_watermark = true,
        .hbm_high_watermark = 0.50,
        .hbm_low_watermark = 0.25,
        .dram_high_watermark = 0.90,
        .dram_low_watermark = 0.80,
        .max_demote_per_step = 3,
        .max_drop_per_step = 16,
    };

    WorkerLaunchConfig cfg;
    cfg.topology = ParallelTopology(args.parallel);
    cfg.command = {"python3", worker_script};
    cfg.env = {{"PYTHONPATH", python_root}, {"PYTHONDONTWRITEBYTECODE", "1"}, {"FAKE_WORKER_MODE", "dp2_dram"}};
    cfg.handshake_timeout_ms = 10000;
    cfg.shutdown_timeout_ms = 3000;

    InstanceRuntime runtime(args, std::make_unique<IpcWorkerChannel>(cfg), "ipc-dp2-wm");
    int grpc_port = 0;
    int monitor_port = 0;
    CHECK(runtime.start(&grpc_port, &monitor_port) && grpc_port > 0 && monitor_port > 0);
    std::thread loop([&] { runtime.run(); });

    auto make_seq = [](TokenId base, std::size_t count) {
        std::vector<TokenId> out(count);
        for (std::size_t i = 0; i < count; ++i) out[i] = base + static_cast<TokenId>(i);
        return out;
    };

    // 请求 1（RoundRobin -> DP 0，总 HBM 12 页）：40 token = 10 页 (> 50%)，退场后经 2 步限流自动降级 6 页至 DRAM。
    CHECK(run_grpc_prefill_one(grpc_port, "wm-r1", make_seq(1000, 40)) == 10);
    CHECK(wait_until([&] {
        const auto m = runtime.monitor().metrics_snapshot();
        const auto l = runtime.monitor().load_snapshot();
        return m && l && m->watermark_demote_pages_total == 6 && l->dram_free_pages == 58 &&
               l->domains[0].hbm_free_pages == 8 && l->domains[1].hbm_free_pages == 18;
    }));

    // 请求 2（RoundRobin -> DP 1，总 HBM 18 页）：48 token = 12 页 (66.7% > 50%)，经限流自动降级 3 页 (12 -> 9 == 50%)。
    CHECK(run_grpc_prefill_one(grpc_port, "wm-r2", make_seq(2000, 48)) == 110);
    CHECK(wait_until([&] {
        const auto m = runtime.monitor().metrics_snapshot();
        const auto l = runtime.monitor().load_snapshot();
        return m && l && m->watermark_demote_pages_total == 9 && l->dram_free_pages == 55 &&
               l->domains[0].hbm_free_pages == 8 && l->domains[1].hbm_free_pages == 9;
    }));

    const auto load_resp = http_get(monitor_port, "/load");
    CHECK(load_resp.find("200 OK") != std::string::npos);
    CHECK(load_resp.find("\"dram_free_pages\":55") != std::string::npos);
    CHECK(load_resp.find("\"dram_total_pages\":64") != std::string::npos);

    const auto metrics_resp = http_get(monitor_port, "/metrics");
    CHECK(metrics_resp.find("200 OK") != std::string::npos);
    CHECK(metrics_resp.find("laoyao_watermark_demote_pages_total 9\n") != std::string::npos);
    CHECK(metrics_resp.find("laoyao_dram_free_pages 55\n") != std::string::npos);
    CHECK(metrics_resp.find("laoyao_domain_hbm_free_pages{domain=\"0\"} 8\n") != std::string::npos);
    CHECK(metrics_resp.find("laoyao_domain_hbm_free_pages{domain=\"1\"} 9\n") != std::string::npos);

    // 请求 3（RoundRobin -> DP 0）：复用 wm-r1 40-token 前缀（其中 6 页已降级至共享 DRAM、4 页仍在 DP 0 HBM）+ 4 新 token，
    // 自动触发 6 页 DRAM -> DP 0 HBM 升迁并释放共享 DRAM（64 - 9 + 6 = 61 空闲，随后退场可能再度触发水位降级）。
    CHECK(run_grpc_prefill_one(grpc_port, "wm-r3", make_seq(1000, 44)) == 10);
    CHECK(wait_until([&] {
        const auto m = runtime.monitor().metrics_snapshot();
        return m && m->dram_promote_pages_total == 6;
    }));
    const auto promote_metrics = http_get(monitor_port, "/metrics");
    CHECK(promote_metrics.find("laoyao_dram_promote_pages_total 6\n") != std::string::npos);

    runtime.stop();
    loop.join();
    CHECK(runtime.engine()->healthy());
}

void run_dp2_tp2_shm_zero_copy_case(const std::string& python_root, const std::string& worker_script,
                                    const std::string& mode, std::size_t hugepage_bytes = 0) {
    WorkerLaunchConfig cfg;
    cfg.topology = ParallelTopology({.tp_size = 2, .dp_size = 2});
    cfg.command = {"python3", worker_script};
    cfg.env = {{"PYTHONPATH", python_root}, {"PYTHONDONTWRITEBYTECODE", "1"}, {"FAKE_WORKER_MODE", mode}};
    cfg.dram_hugepage_bytes = hugepage_bytes;
    cfg.handshake_timeout_ms = 10000;
    cfg.shutdown_timeout_ms = 3000;

    Engine engine(cfg.topology, std::make_unique<IpcWorkerChannel>(cfg),
                  "ipc-" + mode + (hugepage_bytes > 0 ? "-huge" : ""));
    const auto layout = engine.start();
    CHECK(layout.pool_sizes == (std::vector<std::size_t>{16, 16, 16}));
    CHECK(layout.pool_metas[1].tier == PoolTier::HostDRAM &&
          layout.pool_metas[1].tp_shared == (mode == "dp2_shm_shared"));

    KVManager kv(layout);
    const std::vector<TokenId> pa{1, 2, 3, 4};
    const std::vector<TokenId> pb{5, 6, 7, 8};
    (void)kv.exchange(std::array{KVManager::Request{"A", pa}, KVManager::Request{"B", pb}});
    CHECK(kv.prepare("A", 4, std::array<PoolId, 1>{0}));
    CHECK(kv.prepare("B", 4, std::array<PoolId, 1>{2}));

    // Step 1: 仅唤醒 DP0 (ranks 0, 1) 向各自映射的 memfd 写入特征字节。
    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"A", 0, 4, true, {0}}},
                   .new_requests = {{"A", pa, 4, {}}}},
                  kv);
    std::optional<StepResult> r1;
    CHECK(wait_until([&] {
        r1 = engine.poll_result();
        return r1.has_value();
    }));
    CHECK(r1->step_id == 1 && !r1->items[0].failed);
    std::this_thread::sleep_for(30ms);

    // Step 2: 唤醒 DP1 (ranks 2, 3) 从共享 memfd 直接零拷贝读取并校验 DP0 写入的字节。
    engine.submit({.step_id = 2,
                   .kind = StepKind::Prefill,
                   .items = {{"B", 0, 4, true, {1}}},
                   .new_requests = {{"B", pb, 4, {}}}},
                  kv);
    std::optional<StepResult> r2;
    CHECK(wait_until([&] {
        r2 = engine.poll_result();
        return r2.has_value();
    }));
    CHECK(r2->step_id == 2 && !r2->items[0].failed);
    std::this_thread::sleep_for(30ms);
    CHECK(engine.healthy());
    engine.shutdown();
}

// 8. 真实 4 进程 memfd + SCM_RIGHTS 跨进程共享内存零拷贝测试（同时覆盖 tp_shared=true 与 tp_shared=false 跨 DP 分片共享）。
void ipc_dp2_tp2_memfd_scm_rights_zero_copy_sharing(const std::string& python_root,
                                                    const std::string& worker_script) {
    run_dp2_tp2_shm_zero_copy_case(python_root, worker_script, "dp2_shm_shared");
    run_dp2_tp2_shm_zero_copy_case(python_root, worker_script, "dp2_shm_sharded");
}

bool host_has_free_2mb_hugepages(std::size_t min_pages) {
#ifdef __linux__
    std::ifstream in("/proc/meminfo");
    std::size_t huge_size_kb = 0;
    std::size_t huge_free = 0;
    std::string key;
    while (in >> key) {
        if (key == "Hugepagesize:") in >> huge_size_kb;
        else if (key == "HugePages_Free:") in >> huge_free;
        in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return huge_size_kb == 2048 && huge_free >= min_pages;
#else
    (void)min_pages;
    return false;
#endif
}

// 9. SharedMemoryRegion 多线程预触页、fail-fast 校验与 2MB HugeTLB（含 IPC 跨进程分发）测试。
void shared_memory_region_prefault_and_hugetlb(const std::string& python_root, const std::string& worker_script) {
    auto rejects_invalid_arg = [](auto&& fn) {
        try {
            fn();
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    CHECK(rejects_invalid_arg([] { (void)SharedMemoryRegion::create("bad_zero", 0, 0); }));
    CHECK(rejects_invalid_arg([] { (void)SharedMemoryRegion::create("bad_hp", 4096, std::size_t{4} << 20); }));

    ServerArgs sargs;
    sargs.engine.model_path = "/tmp/fake-model";
    sargs.engine.dram_kv_hugepage_size = HugePageSize::Size2MB;
    CHECK(build_worker_launch_config(sargs).dram_hugepage_bytes == (std::size_t{2} << 20));

    // 80 MiB 超过 64 MiB 阈值，验证多线程预触页路径与首尾读写一致。
    constexpr std::size_t kMultiThreadBytes = std::size_t{80} << 20;
    auto reg4k = SharedMemoryRegion::create("laoyao_mt_4k", kMultiThreadBytes, 0);
    CHECK(reg4k.fd() >= 0 && reg4k.num_bytes() == kMultiThreadBytes && reg4k.page_size() > 0);
    void* p = ::mmap(nullptr, kMultiThreadBytes, PROT_READ | PROT_WRITE, MAP_SHARED, reg4k.fd(), 0);
    CHECK(p != MAP_FAILED);
    auto* bytes = static_cast<std::uint8_t*>(p);
    CHECK(bytes[0] == 0 && bytes[kMultiThreadBytes - 1] == 0);
    bytes[0] = 0x5A;
    bytes[kMultiThreadBytes - 1] = 0xA5;
    CHECK(bytes[0] == 0x5A && bytes[kMultiThreadBytes - 1] == 0xA5);
    CHECK(::munmap(p, kMultiThreadBytes) == 0);

    // 宿主机预留有空闲 2MB HugeTLB 时，覆盖非对齐向上取整、fstatvfs 页粒度与 4 进程 SCM_RIGHTS 零拷贝共享。
    if (host_has_free_2mb_hugepages(4)) {
        constexpr std::size_t k2MB = std::size_t{2} << 20;
        auto reg2m = SharedMemoryRegion::create("laoyao_huge2m", std::size_t{3} << 20, k2MB);
        CHECK(reg2m.fd() >= 0 && reg2m.num_bytes() == (std::size_t{4} << 20) && reg2m.page_size() == k2MB);
        struct stat st{};
        CHECK(::fstat(reg2m.fd(), &st) == 0 && static_cast<std::size_t>(st.st_size) == (std::size_t{4} << 20));
        struct statvfs vfs{};
        CHECK(::fstatvfs(reg2m.fd(), &vfs) == 0 && static_cast<std::size_t>(vfs.f_bsize) == k2MB);

        run_dp2_tp2_shm_zero_copy_case(python_root, worker_script, "dp2_shm_shared", k2MB);
    }
}

// 10. C++ CudaGraphPlanner -> IpcWorkerChannel -> Python wire_codec 跨进程 GraphStepMeta 校验。
void ipc_cuda_graph_planner_wire_interop(const std::string& python_root, const std::string& worker_script) {
    auto channel = std::make_unique<IpcWorkerChannel>(make_launch_config(python_root, worker_script, "check_graph_meta"));
    Engine::PlannerFactory factory = [](const ParallelTopology&, PoolBindingTable bindings) {
        std::vector<std::unique_ptr<StepPlanner>> planners;
        planners.push_back(std::make_unique<KvDeltaPlanner>(bindings));
        planners.push_back(std::make_unique<KvTransferPlanner>(std::move(bindings)));
        planners.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{{1, 2, 4}}));
        return planners;
    };
    Engine engine(ParallelTopology({.tp_size = 2}), std::move(channel), "ipc-cg", std::move(factory));
    const auto layout = engine.start();
    KVManager kv(layout);

    const std::vector<TokenId> prompt{1, 2, 3, 4};
    (void)kv.exchange(std::array{KVManager::Request{"A", prompt}, KVManager::Request{"B", prompt}});
    CHECK(kv.prepare("A", 4) && kv.prepare("B", 4));

    // step 1: Prefill -> Python 校验 Eager(0, 0)。
    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"A", 0, 4, true, {0}}, {"B", 0, 4, true, {0}}},
                   .new_requests = {{"A", prompt, 4, {}}, {"B", prompt, 4, {}}}},
                  kv);
    std::optional<StepResult> r1;
    CHECK(wait_until([&] { return (r1 = engine.poll_result()).has_value(); }));
    CHECK(r1 && r1->items.size() == 2);

    // step 2: 2 条 Decode -> Python 校验 Full(2, 2)。
    CHECK(kv.prepare("A", 5) && kv.prepare("B", 5));
    engine.submit({.step_id = 2,
                   .kind = StepKind::Decode,
                   .items = {{"A", 4, 5, true, {0}}, {"B", 4, 5, true, {0}}}},
                  kv);
    std::optional<StepResult> r2;
    CHECK(wait_until([&] { return (r2 = engine.poll_result()).has_value(); }));
    CHECK(r2 && r2->items.size() == 2);

    // step 3: Cleanup -> Python 校验 graph_meta is None；step 4: Dummy -> Python 校验 Full(1, 1)。
    engine.submit_cleanup(3, std::array<std::string, 2>{"A", "B"});
    engine.submit_dummy(4);

    // step 5: 新 Prefill 回包作同步栅栏，确保两卡已完成 step 3/4 的 graph_meta 校验后再停机。
    const std::vector<TokenId> prompt_c{5, 6, 7, 8};
    (void)kv.exchange(std::array{KVManager::Request{"C", prompt_c}});
    CHECK(kv.prepare("C", 4));
    engine.submit({.step_id = 5,
                   .kind = StepKind::Prefill,
                   .items = {{"C", 0, 4, true, {0}}},
                   .new_requests = {{"C", prompt_c, 4, {}}}},
                  kv);
    std::optional<StepResult> r5;
    CHECK(wait_until([&] { return (r5 = engine.poll_result()).has_value(); }));
    CHECK(r5 && r5->items.size() == 1 && !r5->items[0].failed);
    engine.shutdown();
    CHECK(engine.healthy());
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
    ipc_dp2_tp2_four_python_workers_with_shared_dram(python_root, worker_script);
    ipc_dp2_tp2_ep2_instance_runtime_end_to_end_grpc_and_monitor(python_root, worker_script);
    ipc_dp2_tp2_ep2_watermark_demote_closed_loop(python_root, worker_script);
    ipc_dp2_tp2_memfd_scm_rights_zero_copy_sharing(python_root, worker_script);
    shared_memory_region_prefault_and_hugetlb(python_root, worker_script);
    ipc_cuda_graph_planner_wire_interop(python_root, worker_script);
    return 0;
}
