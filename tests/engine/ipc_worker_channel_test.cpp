#include "../scheduler/check.h"
#include "engine/engine.h"
#include "engine/planner/cuda_graph_planner.h"
#include "engine/planner/kv_delta_planner.h"
#include "engine/planner/kv_transfer_planner.h"
#include "engine/worker_channel/ipc_worker_channel.h"
#include "engine/worker_channel/shared_memory_region.h"
#include "engine/worker_channel/wire_codec.h"
#include "kv_manager/kv_manager.h"
#include "../kv_manager/kv_test_helper.h"
#include "runtime/instance_runtime.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <csignal>
#include <fstream>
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

    const wire::InitAck ack_xfer{
        true,
        "",
        WorkerTransferMeta{
            .agent_name = "p0-r1",
            .agent_metadata = std::string("\x00\xfe\xffnixl-blob", 12),
            .pools = {
                {0, PoolTier::DeviceHBM, 0x7f0000100000ULL, 32, 4096, 1, 413696, 1, 0},
                {1, PoolTier::HostDRAM, 0x7f0000800000ULL, 32, 4096, 0, 204800, 0, 0},
            },
        },
    };
    const auto ack_xfer_frame = wire::encode_init_ack(ack_xfer);
    CHECK(wire::decode_init_ack(std::span(ack_xfer_frame).subspan(wire::kFrameHeaderBytes)) == ack_xfer);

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
                {2, 2, LinearStateDelta{40, 50, false, 16, 55}},
            },
            .initial_decode_token = 12345,
            .sampling = SamplingParams{0.75f, 0.9f, 40, 424242LL},
        }, {
            .request_id = "r1b",
            .prompt_token_ids = {4},
            .max_new_tokens = 2,
            .begin = 0,
            .end = 1,
            .sample = true,
            .sampling = SamplingParams{0.0f, 1.0f, 0, std::nullopt},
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
    plan_full.ep_meta = EpStepMeta{.padded_tokens = 4};
    const auto full_frame = wire::encode_execution_plan(plan_full);
    CHECK(wire::decode_execution_plan(std::span(full_frame).subspan(wire::kFrameHeaderBytes)) == plan_full);

    auto bad_graph_frame = full_frame;
    bad_graph_frame[bad_graph_frame.size() - 28] = 99;  // invalid GraphMode byte (before 16B graph + 1B ep flag + 9B ep + 1B cp flag)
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

    const WorkerOutput transfer_only{std::nullopt, 1, {}, {{91, true}}};
    const auto xfer_only_frame = wire::encode_worker_output(transfer_only);
    CHECK(wire::decode_worker_output(std::span(xfer_only_frame).subspan(wire::kFrameHeaderBytes)) == transfer_only);

    const auto shutdown_frame = wire::encode_shutdown();
    CHECK(shutdown_frame.size() == wire::kFrameHeaderBytes &&
          shutdown_frame[4] == static_cast<std::uint8_t>(wire::MsgType::Shutdown));

    const wire::LoadPeerAgentMsg load_msg{"p0-r0", std::string("\x00\xff\x01meta", 7)};
    const auto load_frame = wire::encode_load_peer_agent(load_msg);
    CHECK(wire::decode_load_peer_agent(std::span(load_frame).subspan(wire::kFrameHeaderBytes)) == load_msg);

    const wire::TransferBatchMsg batch_msg{
        .sub_batch_id = 9,
        .is_write = true,
        .remote_agent = "d0-r1",
        .ops = {{0x1000, 0x2000, 4096, 0, 1, PoolTier::DeviceHBM, PoolTier::HostDRAM}},
    };
    const auto batch_frame = wire::encode_transfer_batch(batch_msg);
    CHECK(wire::decode_transfer_batch(std::span(batch_frame).subspan(wire::kFrameHeaderBytes)) == batch_msg);

    const wire::TransferBatchAckMsg batch_ack{9, false, "rdma err"};
    const auto batch_ack_frame = wire::encode_transfer_batch_ack(batch_ack);
    CHECK(wire::decode_transfer_batch_ack(std::span(batch_ack_frame).subspan(wire::kFrameHeaderBytes)) == batch_ack);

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
    CHECK(test::prepare_one(kv, "A", 8));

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
    CHECK(test::prepare_one(kv, "A", 10));
    engine.submit({.step_id = 2, .kind = StepKind::Prefill, .items = {{"A", 8, 10, true}}}, kv);
    std::optional<StepResult> r2;
    CHECK(wait_until([&] {
        r2 = engine.poll_result();
        return r2.has_value();
    }));
    CHECK(r2->step_id == 2 && r2->items.size() == 1 && r2->items[0] == (ItemResult{"A", 10, {10}, false}));

    // Step 3: 同尾页零增量 Decode [10, 11) 采样出 20；随后 Cleanup + Dummy + 停机。
    kv.confirm("A", prompt);
    CHECK(test::prepare_one(kv, "A", 11));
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

// 3. 容错测试：强杀非 output_rank（Rank 1）Python Worker，验证秒级检测、失败回报并自动优雅停机。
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
    CHECK(test::prepare_one(kv, "A", 4, std::array<PoolId, 1>{0}));
    CHECK(test::prepare_one(kv, "B", 4, std::array<PoolId, 1>{2}));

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

    // 开启 CUDA Graph 时，build_worker_launch_config 必须透传 --enable-cuda-graph 与解析后的档位列表。
    sargs.scheduler.max_batch_size = 16;
    sargs.engine.enable_cuda_graph = true;
    sargs.engine.cuda_graph_max_bs = 6;  // 解析为 1,2,4,6
    const auto cg_cfg = build_worker_launch_config(sargs);
    auto has_arg = [&](const std::string& flag) {
        return std::find(cg_cfg.command.begin(), cg_cfg.command.end(), flag) != cg_cfg.command.end();
    };
    CHECK(has_arg("--enable-cuda-graph"));
    const auto it_sizes = std::find(cg_cfg.command.begin(), cg_cfg.command.end(), "--cuda-graph-capture-sizes");
    CHECK(it_sizes != cg_cfg.command.end() && std::next(it_sizes) != cg_cfg.command.end() &&
          *std::next(it_sizes) == "1,2,4,6");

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
    CHECK(test::prepare_one(kv, "A", 4) && test::prepare_one(kv, "B", 4));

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
    CHECK(test::prepare_one(kv, "A", 5) && test::prepare_one(kv, "B", 5));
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
    CHECK(test::prepare_one(kv, "C", 4));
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
    ipc_sigkill_non_output_rank_fails_in_flight_and_exits(python_root, worker_script);
    ipc_dp2_tp2_memfd_scm_rights_zero_copy_sharing(python_root, worker_script);
    shared_memory_region_prefault_and_hugetlb(python_root, worker_script);
    ipc_cuda_graph_planner_wire_interop(python_root, worker_script);
    return 0;
}
