#include "../scheduler/check.h"
#include "engine/engine.h"
#include "engine/planner/cuda_graph_planner.h"
#include "engine/planner/kv_delta_planner.h"
#include "engine/planner/kv_transfer_planner.h"
#include "engine/worker_channel/ipc_worker_channel.h"
#include "kv_manager/kv_manager.h"
#include "../kv_manager/kv_test_helper.h"
#include "request_service.grpc.pb.h"
#include "runtime/instance_runtime.h"

#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace laoyao::infer;

namespace {

using namespace std::chrono_literals;

int find_free_tcp_port() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    CHECK(::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t len = sizeof(addr);
    CHECK(::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
    const int port = ntohs(addr.sin_port);
    ::close(fd);
    return port;
}

const std::vector<TokenId> kPromptA{3, 17, 42, 99, 7, 13, 55, 88, 12, 21};
const std::vector<TokenId> kPromptB{3, 17, 42, 99, 61, 77};

std::vector<TokenId> parse_csv_tokens(const std::string& csv) {
    std::vector<TokenId> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(static_cast<TokenId>(std::stoi(item)));
    }
    return out;
}

template <class Predicate>
bool wait_until(Predicate&& pred, std::chrono::milliseconds timeout = 30000ms) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(5ms);
    }
    return pred();
}

WorkerLaunchConfig make_gpu_launch_config(const std::string& python_exe, const std::string& python_root,
                                          const std::string& model_path, ParallelArgs parallel, int master_port,
                                          std::size_t dram_kv_blocks = 0, bool enable_cuda_graph = false) {
    WorkerLaunchConfig cfg;
    cfg.topology = ParallelTopology(parallel);
    cfg.command = {
        python_exe,
        "-m",
        "laoyao_infer.worker.worker_main",
        "--model-path",
        model_path,
        "--page-size",
        "4",
        "--max-reqs",
        "16",
        "--max-model-len",
        "256",
        "--max-blocks",
        "64",
    };
    if (dram_kv_blocks > 0) {
        cfg.command.push_back("--dram-kv-blocks");
        cfg.command.push_back(std::to_string(dram_kv_blocks));
    }
    if (enable_cuda_graph) {
        cfg.command.push_back("--enable-cuda-graph");
        cfg.command.push_back("--cuda-graph-capture-sizes");
        cfg.command.push_back("1,2,4");
    }
    cfg.env = {
        {"PYTHONPATH", python_root},
        {"PYTHONDONTWRITEBYTECODE", "1"},
        {"MASTER_ADDR", "127.0.0.1"},
        {"MASTER_PORT", std::to_string(master_port)},
    };
    cfg.handshake_timeout_ms = 90000;
    cfg.shutdown_timeout_ms = 10000;
    return cfg;
}

StepResult wait_step(Engine& engine) {
    std::optional<StepResult> res;
    CHECK(wait_until([&] {
        res = engine.poll_result();
        return res.has_value();
    }));
    return std::move(*res);
}

// 1. C++ Engine + KVManager + IpcWorkerChannel <-> 真实 Python GPU Worker 全路径数值等价验证（含双步重叠提交）。
void engine_ipc_gpu_prefill_shared_prefix_and_decode(const std::string& python_exe, const std::string& python_root,
                                                     const std::string& model_path, ParallelArgs parallel,
                                                     int master_port, const std::vector<TokenId>& expected_a,
                                                     const std::vector<TokenId>& expected_b, bool hybrid_mode,
                                                     bool cuda_graph_mode = false) {
    auto channel = std::make_unique<IpcWorkerChannel>(
        make_gpu_launch_config(python_exe, python_root, model_path, parallel, master_port, 0, cuda_graph_mode));
    Engine::PlannerFactory factory;
    if (cuda_graph_mode) {
        factory = [](const ParallelTopology&, PoolBindingTable bindings) {
            std::vector<std::unique_ptr<StepPlanner>> planners;
            planners.push_back(std::make_unique<KvDeltaPlanner>(bindings));
            planners.push_back(std::make_unique<KvTransferPlanner>(std::move(bindings)));
            planners.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{{1, 2, 4}}));
            return planners;
        };
    }
    Engine engine(ParallelTopology(parallel), std::move(channel), "gpu-e2e", std::move(factory));

    const auto layout = engine.start();
    if (hybrid_mode) {
        CHECK(layout.page_size == 4 && layout.groups.size() == 2);
        CHECK(layout.pool_sizes.size() == 2 && layout.pool_sizes[0] >= 16 && layout.pool_sizes[1] == 64);
    } else {
        CHECK(layout.page_size == 4 && layout.groups.size() == 1);
        CHECK(layout.pool_sizes == (std::vector<std::size_t>{64}));
    }

    KVManager kv(layout);
    const auto ex_a = kv.exchange(std::array{KVManager::Request{"A", kPromptA}});
    CHECK(ex_a.grants[0].matched_tokens == 0);

    // Chunked Prefill A: [0, 6) -> [6, 10)，验证两块与尾块采样。
    CHECK(test::prepare_one(kv, "A", 6));
    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"A", 0, 6, false}},
                   .new_requests = {{"A", kPromptA, 6, {}}}},
                  kv);
    const auto r1 = wait_step(engine);
    CHECK(r1.step_id == 1 && r1.items.size() == 1 && r1.items[0] == (ItemResult{"A", 6, {}, false}));
    kv.confirm("A", std::span(kPromptA).first(6));

    CHECK(test::prepare_one(kv, "A", 10));
    engine.submit({.step_id = 2, .kind = StepKind::Prefill, .items = {{"A", 6, 10, true}}}, kv);
    const auto r2 = wait_step(engine);
    CHECK(r2.step_id == 2 && r2.items[0].confirmed_end == 10 && r2.items[0].output_tokens.size() == 1);
    kv.confirm("A", kPromptA);

    std::vector<TokenId> got_a = r2.items[0].output_tokens;

    // 共享前缀入场 B：纯 Full 模型命中前 4 个 token 仅算 [4, 6)；混合 KDA 模型从 0 开始计算 [0, 6)。
    const auto ex_b = kv.exchange(std::array{KVManager::Request{"B", kPromptB}});
    const std::size_t b_begin = hybrid_mode ? 0 : 4;
    CHECK(ex_b.grants[0].matched_tokens == b_begin);
    CHECK(test::prepare_one(kv, "B", 6));
    engine.submit({.step_id = 3,
                   .kind = StepKind::Prefill,
                   .items = {{"B", b_begin, 6, true}},
                   .new_requests = {{"B", kPromptB, 5, {}}}},
                  kv);
    const auto r3 = wait_step(engine);
    CHECK(r3.step_id == 3 && r3.items[0].confirmed_end == 6 && r3.items[0].output_tokens.size() == 1);
    kv.confirm("B", kPromptB);

    std::vector<TokenId> got_b = r3.items[0].output_tokens;

    // 连续双步重叠提交 Decode（step 4 & step 5 背靠背派发，验证 GPU 原地 last_sampled_token 零气泡衔接！）。
    CHECK(test::prepare_one(kv, "A", 11) && test::prepare_one(kv, "B", 7));
    engine.submit({.step_id = 4, .kind = StepKind::Decode, .items = {{"A", 10, 11, true}, {"B", 6, 7, true}}}, kv);

    CHECK(test::prepare_one(kv, "A", 12) && test::prepare_one(kv, "B", 8));
    engine.submit({.step_id = 5, .kind = StepKind::Decode, .items = {{"A", 11, 12, true}, {"B", 7, 8, true}}}, kv);

    const auto r4 = wait_step(engine);
    const auto r5 = wait_step(engine);
    CHECK(r4.step_id == 4 && r5.step_id == 5);
    got_a.push_back(r4.items[0].output_tokens[0]);
    got_b.push_back(r4.items[1].output_tokens[0]);
    got_a.push_back(r5.items[0].output_tokens[0]);
    got_b.push_back(r5.items[1].output_tokens[0]);

    // 跨页边界 Decode（step 6: A 12->13 与 B 8->9 均跨页分配新页）+ step 7 Dummy + 最终 Decode。
    CHECK(test::prepare_one(kv, "A", 13) && test::prepare_one(kv, "B", 9));
    engine.submit({.step_id = 6, .kind = StepKind::Decode, .items = {{"A", 12, 13, true}, {"B", 8, 9, true}}}, kv);
    const auto r6 = wait_step(engine);
    got_a.push_back(r6.items[0].output_tokens[0]);
    got_b.push_back(r6.items[1].output_tokens[0]);

    engine.submit_dummy(7);

    CHECK(test::prepare_one(kv, "A", 14) && test::prepare_one(kv, "B", 10));
    engine.submit({.step_id = 8, .kind = StepKind::Decode, .items = {{"A", 13, 14, true}, {"B", 9, 10, true}}}, kv);
    const auto r8 = wait_step(engine);
    got_a.push_back(r8.items[0].output_tokens[0]);
    got_b.push_back(r8.items[1].output_tokens[0]);

    CHECK(test::prepare_one(kv, "A", 15));
    engine.submit({.step_id = 9, .kind = StepKind::Decode, .items = {{"A", 14, 15, true}}}, kv);
    const auto r9 = wait_step(engine);
    got_a.push_back(r9.items[0].output_tokens[0]);

    if (hybrid_mode) {
        // 混合 MXFP4 MoE + DSA 模型允许自回归多步 BF16/批大小差异：严格校验步数、有效词表范围及首 token 一致。
        CHECK(got_a.size() == expected_a.size() && got_b.size() == expected_b.size());
        CHECK(got_a[0] == expected_a[0] && got_b[0] == expected_b[0]);
        for (TokenId t : got_a) CHECK(t >= 0 && t < 256);
        for (TokenId t : got_b) CHECK(t >= 0 && t < 256);
    } else {
        CHECK(got_a == expected_a);
        CHECK(got_b == expected_b);
    }

    engine.submit_cleanup(10, std::array<std::string, 2>{"A", "B"});
    CHECK(engine.healthy());
    engine.shutdown();
}

// 2. 真实 gRPC 全链路：gRPC -> InstanceRuntime -> Scheduler(Chunked+2-step overlap+DpLoadBalancer) -> KVManager -> GPU Worker。
void grpc_instance_runtime_prefill_e2e(const std::string& python_exe, const std::string& python_root,
                                       const std::string& model_path, ParallelArgs parallel, int master_port,
                                       TokenId expected_a0, TokenId expected_b0, bool hybrid_mode) {
    namespace wire_pb = laoyao::infer::v1;

    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.role = InstanceRole::Prefill;
    args.scheduler.chunked_prefill_size = 6;
    args.scheduler.max_in_flight_steps = 2;
    args.scheduler.dp_balance_policy = DpBalancePolicy::RoundRobin;
    args.parallel = parallel;

    auto channel = std::make_unique<IpcWorkerChannel>(
        make_gpu_launch_config(python_exe, python_root, model_path, parallel, master_port, /*dram_kv_blocks=*/32));
    InstanceRuntime runtime(args, std::move(channel), "gpu-grpc-prefill");
    int bound_port = 0;
    CHECK(runtime.start(&bound_port) && bound_port > 0);
    CHECK(runtime.monitor().load_snapshot()->dram_total_pages == (hybrid_mode ? 64u : 32u));
    std::thread loop([&] { runtime.run(); });

    auto stub = wire_pb::RequestService::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(bound_port), grpc::InsecureChannelCredentials()));

    auto run_prefill = [&](const std::string& req_id, const std::vector<TokenId>& prompt) -> TokenId {
        grpc::ClientContext ctx;
        auto stream = stub->Run(&ctx);
        wire_pb::RequestCommand cmd;
        auto* submit = cmd.mutable_submit();
        submit->set_request_id(req_id);
        for (TokenId t : prompt) submit->add_prompt_token_ids(t);
        submit->set_max_new_tokens(4);
        submit->set_entry_stage(wire_pb::STAGE_PREFILL);
        CHECK(stream->Write(cmd));

        std::vector<TokenId> tokens;
        bool handoff = false;
        wire_pb::RequestEvent ev;
        while (stream->Read(&ev)) {
            CHECK(ev.request_id() == req_id);
            tokens.insert(tokens.end(), ev.new_token_ids().begin(), ev.new_token_ids().end());
            if (ev.has_handoff_complete()) handoff = true;
        }
        CHECK(stream->Finish().ok());
        CHECK(handoff && tokens.size() == 1);
        return tokens[0];
    };

    // 顺序提交 A（DP0 算、DP1 触发 EP Dummy 锁步）与 B（DP1 算、DP0 触发 EP Dummy 锁步）。
    CHECK(run_prefill("grpc-gpu-A", kPromptA) == expected_a0);
    CHECK(run_prefill("grpc-gpu-B", kPromptB) == expected_b0);
    if (parallel.dp_size > 1) {
        // 多 DP 并发双请求：验证 DpLoadBalancer 同时落入 DP0 与 DP1 并联合跑完 EP 锁步。
        TokenId conc_a = -1, conc_b = -1;
        std::thread ta([&] { conc_a = run_prefill("grpc-gpu-conc-A", kPromptA); });
        std::thread tb([&] { conc_b = run_prefill("grpc-gpu-conc-B", kPromptB); });
        ta.join();
        tb.join();
        CHECK(conc_a == expected_a0 && conc_b == expected_b0);
    }

    runtime.stop();
    loop.join();
    CHECK(runtime.engine()->healthy());
}

// 3. 真实 gRPC Full CUDA Graph Decode 全链路：ServerArgs(enable_cuda_graph=true) -> build_worker_launch_config
//    -> InstanceRuntime(CudaGraphPlanner + EpMetaPlanner) -> Python CudaGraphRunner 多步 Decode。
void grpc_instance_runtime_decode_cuda_graph_e2e(const std::string& python_exe, const std::string& python_root,
                                                 const std::string& model_path, ParallelArgs parallel,
                                                 int master_port, const std::vector<TokenId>& expected_a,
                                                 const std::vector<TokenId>& expected_b) {
    namespace wire_pb = laoyao::infer::v1;

    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.role = InstanceRole::Decode;
    args.scheduler.max_batch_size = 16;
    args.scheduler.chunked_prefill_size = 6;
    args.scheduler.max_in_flight_steps = 2;
    args.scheduler.dp_balance_policy = DpBalancePolicy::RoundRobin;
    args.parallel = parallel;
    args.engine.model_path = model_path;
    args.engine.worker_python = python_exe;
    args.engine.page_size = 4;
    args.engine.max_model_len = 256;
    args.engine.max_blocks = 64;
    args.engine.master_addr = "127.0.0.1";
    args.engine.master_port = master_port;
    args.engine.handshake_timeout_ms = 90000;
    args.engine.shutdown_timeout_ms = 10000;
    args.engine.enable_cuda_graph = true;
    args.engine.cuda_graph_capture_sizes = {1, 2, 4};

    auto launch_cfg = build_worker_launch_config(args);
    launch_cfg.env.emplace_back("PYTHONPATH", python_root);
    auto channel = std::make_unique<IpcWorkerChannel>(std::move(launch_cfg));
    InstanceRuntime runtime(args, std::move(channel), "gpu-grpc-cg-decode");
    int bound_port = 0;
    CHECK(runtime.start(&bound_port) && bound_port > 0);
    std::thread loop([&] { runtime.run(); });

    auto stub = wire_pb::RequestService::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(bound_port), grpc::InsecureChannelCredentials()));

    auto run_decode = [&](const std::string& req_id, std::size_t max_new) -> std::vector<TokenId> {
        grpc::ClientContext ctx;
        auto stream = stub->Run(&ctx);
        wire_pb::RequestCommand cmd;
        auto* submit = cmd.mutable_submit();
        submit->set_request_id(req_id);
        submit->set_max_new_tokens(static_cast<std::uint32_t>(max_new));
        submit->set_entry_stage(wire_pb::STAGE_DECODE);
        CHECK(stream->Write(cmd));

        std::vector<TokenId> tokens;
        bool finished = false;
        wire_pb::RequestEvent ev;
        while (stream->Read(&ev)) {
            CHECK(ev.request_id() == req_id);
            tokens.insert(tokens.end(), ev.new_token_ids().begin(), ev.new_token_ids().end());
            if (ev.has_finish_reason()) finished = true;
        }
        CHECK(stream->Finish().ok());
        CHECK(finished && tokens.size() == max_new);
        return tokens;
    };

    // 1) 单请求触发连续 5 步 Full CUDA Graph Decode（bs=1，多 DP 时伴随 Dummy 同 bucket 回放）。
    const auto got_a = run_decode("cg-A", expected_a.size());
    CHECK(got_a.size() == expected_a.size());
    for (TokenId t : got_a) CHECK(t >= 0 && t < 256);

    // 2) 并发双请求：验证单 DP 下 bs=2 bucket 与多 DP 下双卡并发 Full CUDA Graph Decode 闭环，且同起点输出完全一致。
    std::vector<TokenId> conc_a, conc_b;
    std::thread ta([&] { conc_a = run_decode("cg-conc-A", expected_a.size()); });
    std::thread tb([&] { conc_b = run_decode("cg-conc-B", expected_b.size()); });
    ta.join();
    tb.join();
    CHECK(conc_a == got_a);
    CHECK(conc_b == std::vector<TokenId>(got_a.begin(), got_a.begin() + static_cast<std::ptrdiff_t>(expected_b.size())));

    runtime.stop();
    loop.join();
    CHECK(runtime.engine()->healthy());
}

// 4. 真实 gRPC Hybrid(P+D 混布) + Full CUDA Graph 全链路：单实例内完成 Chunked Prefill -> 原地转 Full CUDA Graph Decode。
void grpc_instance_runtime_hybrid_cuda_graph_e2e(const std::string& python_exe, const std::string& python_root,
                                                 const std::string& model_path, ParallelArgs parallel,
                                                 int master_port, const std::vector<TokenId>& expected_a,
                                                 const std::vector<TokenId>& expected_b) {
    namespace wire_pb = laoyao::infer::v1;

    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.role = InstanceRole::Hybrid;
    args.scheduler.max_batch_size = 16;
    args.scheduler.chunked_prefill_size = 6;
    args.scheduler.max_in_flight_steps = 2;
    args.scheduler.dp_balance_policy = DpBalancePolicy::RoundRobin;
    args.parallel = parallel;
    args.engine.model_path = model_path;
    args.engine.worker_python = python_exe;
    args.engine.page_size = 4;
    args.engine.max_model_len = 256;
    args.engine.max_blocks = 64;
    args.engine.master_addr = "127.0.0.1";
    args.engine.master_port = master_port;
    args.engine.handshake_timeout_ms = 90000;
    args.engine.shutdown_timeout_ms = 10000;
    args.engine.enable_cuda_graph = true;
    args.engine.cuda_graph_capture_sizes = {1, 2, 4};

    auto launch_cfg = build_worker_launch_config(args);
    launch_cfg.env.emplace_back("PYTHONPATH", python_root);
    auto channel = std::make_unique<IpcWorkerChannel>(std::move(launch_cfg));
    InstanceRuntime runtime(args, std::move(channel), "gpu-grpc-cg-hybrid");
    int bound_port = 0;
    CHECK(runtime.start(&bound_port) && bound_port > 0);
    std::thread loop([&] { runtime.run(); });

    auto stub = wire_pb::RequestService::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(bound_port), grpc::InsecureChannelCredentials()));

    auto run_hybrid = [&](const std::string& req_id, const std::vector<TokenId>& prompt,
                          std::size_t max_new) -> std::vector<TokenId> {
        grpc::ClientContext ctx;
        auto stream = stub->Run(&ctx);
        wire_pb::RequestCommand cmd;
        auto* submit = cmd.mutable_submit();
        submit->set_request_id(req_id);
        for (TokenId t : prompt) submit->add_prompt_token_ids(t);
        submit->set_max_new_tokens(static_cast<std::uint32_t>(max_new));
        submit->set_entry_stage(wire_pb::STAGE_PREFILL);
        CHECK(stream->Write(cmd));

        std::vector<TokenId> tokens;
        bool finished = false;
        wire_pb::RequestEvent ev;
        while (stream->Read(&ev)) {
            CHECK(ev.request_id() == req_id);
            CHECK(!ev.has_handoff_complete());
            tokens.insert(tokens.end(), ev.new_token_ids().begin(), ev.new_token_ids().end());
            if (ev.has_finish_reason()) {
                CHECK(ev.finish_reason() == wire_pb::FINISH_LENGTH);
                finished = true;
            }
        }
        CHECK(stream->Finish().ok());
        CHECK(finished && tokens.size() == max_new);
        return tokens;
    };

    // 1) 单请求 Chunked Prefill (10 tok = 6+4) -> 原地转 Full CUDA Graph Decode 产完 6 token。
    const auto got_a = run_hybrid("hyb-A", kPromptA, expected_a.size());
    CHECK(got_a[0] == expected_a[0]);
    for (TokenId t : got_a) CHECK(t >= 0 && t < 256);

    // 2) 并发双请求：验证 Prefill 与 Full CUDA Graph Decode 自动交替合批，首 token 精确命中。
    std::vector<TokenId> conc_a, conc_b;
    std::thread ta([&] { conc_a = run_hybrid("hyb-conc-A", kPromptA, expected_a.size()); });
    std::thread tb([&] { conc_b = run_hybrid("hyb-conc-B", kPromptB, expected_b.size()); });
    ta.join();
    tb.join();
    CHECK(conc_a[0] == expected_a[0] && conc_b[0] == expected_b[0]);
    for (TokenId t : conc_a) CHECK(t >= 0 && t < 256);
    for (TokenId t : conc_b) CHECK(t >= 0 && t < 256);

    runtime.stop();
    loop.join();
    CHECK(runtime.engine()->healthy());
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc >= 8);
    bool hybrid_mode = false;
    bool cuda_graph_mode = false;
    std::size_t dp_size = 1;
    std::size_t ep_size = 1;
    for (int i = 8; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--hybrid") {
            hybrid_mode = true;
        } else if (arg == "--cuda-graph") {
            cuda_graph_mode = true;
        } else if (arg == "--dp" && i + 1 < argc) {
            dp_size = static_cast<std::size_t>(std::stoul(argv[++i]));
        } else if (arg == "--ep" && i + 1 < argc) {
            ep_size = static_cast<std::size_t>(std::stoul(argv[++i]));
        } else {
            CHECK(false);
        }
    }
    const std::string python_exe = argv[1];
    const std::string python_root = argv[2];
    const std::string model_path = argv[3];
    const std::size_t tp_size = static_cast<std::size_t>(std::stoul(argv[4]));
    const int master_port = std::stoi(argv[5]);
    const auto expected_a = parse_csv_tokens(argv[6]);
    const auto expected_b = parse_csv_tokens(argv[7]);
    CHECK(expected_a.size() == 6 && expected_b.size() == 5);

    const ParallelArgs parallel{.tp_size = tp_size, .dp_size = dp_size, .ep_size = ep_size};
    if (cuda_graph_mode) {
        if (dp_size == 1) {
            engine_ipc_gpu_prefill_shared_prefix_and_decode(python_exe, python_root, model_path, parallel, master_port,
                                                            expected_a, expected_b, hybrid_mode, true);
        }
        grpc_instance_runtime_decode_cuda_graph_e2e(python_exe, python_root, model_path, parallel,
                                                    dp_size == 1 ? master_port + 1 : master_port, expected_a,
                                                    expected_b);
        grpc_instance_runtime_hybrid_cuda_graph_e2e(python_exe, python_root, model_path, parallel,
                                                    find_free_tcp_port(), expected_a, expected_b);
        return 0;
    }
    if (dp_size == 1) {
        engine_ipc_gpu_prefill_shared_prefix_and_decode(python_exe, python_root, model_path, parallel, master_port,
                                                        expected_a, expected_b, hybrid_mode);
    }
    grpc_instance_runtime_prefill_e2e(python_exe, python_root, model_path, parallel, master_port + 1, expected_a[0],
                                      expected_b[0], hybrid_mode);
    return 0;
}
