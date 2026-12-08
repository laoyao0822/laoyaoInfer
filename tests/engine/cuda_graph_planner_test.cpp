#include "../scheduler/check.h"
#include "engine/engine.h"
#include "engine/planner/cuda_graph_planner.h"
#include "engine/planner/kv_delta_planner.h"
#include "engine/planner/kv_transfer_planner.h"
#include "engine/planner/step_plan_pipeline.h"
#include "engine/worker_channel/in_process_worker_channel.h"
#include "kv_manager/kv_manager.h"

#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace laoyao::infer;

namespace {

template <class Error, class Operation>
bool rejects(Operation operation) {
    try {
        operation();
    } catch (const Error&) {
        return true;
    }
    return false;
}

std::vector<TokenId> make_tokens(TokenId start, std::size_t count) {
    std::vector<TokenId> out(count);
    for (std::size_t i = 0; i < count; ++i) out[i] = start + static_cast<TokenId>(i);
    return out;
}

// 1. 校验默认档位生成与非法配置 fail-fast。
void config_validation_and_default_sizes() {
    CHECK(rejects<std::invalid_argument>([] { (void)default_decode_capture_sizes(0); }));
    CHECK(default_decode_capture_sizes(1) == (std::vector<std::size_t>{1}));
    CHECK(default_decode_capture_sizes(6) == (std::vector<std::size_t>{1, 2, 4, 6}));
    CHECK(default_decode_capture_sizes(16) == (std::vector<std::size_t>{1, 2, 4, 8, 12, 16}));
    CHECK(default_decode_capture_sizes(32) == (std::vector<std::size_t>{1, 2, 4, 8, 12, 16, 24, 32}));

    const auto sizes_600 = default_decode_capture_sizes(600);
    CHECK(!sizes_600.empty() && sizes_600.front() == 1 && sizes_600.back() == 600);
    for (std::size_t i = 1; i < sizes_600.size(); ++i) CHECK(sizes_600[i] > sizes_600[i - 1]);

    CHECK(rejects<std::invalid_argument>([] { (void)CudaGraphPlanner({.decode_capture_sizes = {}}); }));
    CHECK(rejects<std::invalid_argument>([] { (void)CudaGraphPlanner({.decode_capture_sizes = {0, 1, 2}}); }));
    CHECK(rejects<std::invalid_argument>([] { (void)CudaGraphPlanner({.decode_capture_sizes = {1, 4, 4, 8}}); }));
    CHECK(rejects<std::invalid_argument>([] { (void)CudaGraphPlanner({.decode_capture_sizes = {1, 8, 4}}); }));

    const CudaGraphPlanner planner({.decode_capture_sizes = {1, 2, 4}});
    CHECK(planner.phase() == PlannerPhase::ExecutionMeta);

    // resolve_decode_capture_sizes: 复用 scheduler.max_batch_size / 指定 cuda_graph_max_bs / 显式列表 / 互斥报错。
    CHECK(resolve_decode_capture_sizes({.enable_cuda_graph = true}, 16) ==
          (std::vector<std::size_t>{1, 2, 4, 8, 12, 16}));
    CHECK(resolve_decode_capture_sizes({.enable_cuda_graph = true, .cuda_graph_max_bs = 6}, 64) ==
          (std::vector<std::size_t>{1, 2, 4, 6}));
    CHECK(resolve_decode_capture_sizes({.enable_cuda_graph = true, .cuda_graph_capture_sizes = {1, 3, 7}}, 64) ==
          (std::vector<std::size_t>{1, 3, 7}));
    CHECK(rejects<std::invalid_argument>(
        [] { (void)resolve_decode_capture_sizes({.enable_cuda_graph = true, .cuda_graph_max_bs = 16, .cuda_graph_capture_sizes = {1, 2}}, 64); }));
    CHECK(rejects<std::invalid_argument>(
        [] { (void)resolve_decode_capture_sizes({.enable_cuda_graph = true, .cuda_graph_max_bs = 32}, 16); }));
}

// 2. 验证未挂载零开销（graph_meta == nullopt）以及挂载后 Cleanup 步保持 nullopt。
void unmounted_zero_overhead_and_cleanup_nullopt() {
    const ParallelTopology topo({.tp_size = 2});
    KVLayout layout{.page_size = 4, .cache_namespace = "cg-none", .groups = {CacheGroup::full()}};
    KVManager kv(layout);

    StepPlanPipeline no_cg(topo, {});
    const auto pre = no_cg.plan_step({.step_id = 1, .kind = StepKind::Prefill, .items = {{"r1", 0, 4, true, {0}}}}, kv);
    const auto dec = no_cg.plan_step({.step_id = 2, .kind = StepKind::Decode, .items = {{"r1", 4, 5, true, {0}}}}, kv);
    const auto cln = no_cg.plan_cleanup(3, std::array<std::string, 1>{"r1"});
    const auto dum = no_cg.plan_dummy(4);
    for (const auto& p : pre) CHECK(!p.graph_meta.has_value());
    for (const auto& p : dec) CHECK(!p.graph_meta.has_value());
    for (const auto& p : cln) CHECK(!p.graph_meta.has_value());
    for (const auto& p : dum) CHECK(!p.graph_meta.has_value());

    std::vector<std::unique_ptr<StepPlanner>> planners;
    planners.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{{1, 2, 4}}));
    StepPlanPipeline with_cg(topo, std::move(planners));
    const auto cln_cg = with_cg.plan_cleanup(5, std::array<std::string, 1>{"r1"});
    CHECK(cln_cg.size() == 2);
    for (const auto& p : cln_cg) CHECK(p.kind == ExecutionKind::Cleanup && !p.graph_meta.has_value());

    const auto fin_only = with_cg.plan_step({.step_id = 6, .finished_request_ids = {"r2"}}, kv);
    CHECK(fin_only.size() == 2);
    for (const auto& p : fin_only) CHECK(p.kind == ExecutionKind::Cleanup && !p.graph_meta.has_value());
}

// 3. 单 DP TP=2：Prefill 回退 Eager、纯 Decode lower_bound 命中、溢出回退 Eager、非单 token 回退 Eager、Dummy 命中最小档。
void single_dp_tp_decode_bucket_prefill_and_overflow() {
    const ParallelTopology topo({.tp_size = 2});
    KVLayout layout{.page_size = 4, .cache_namespace = "cg-tp2", .groups = {CacheGroup::full()}};
    KVManager kv(layout);

    std::vector<std::unique_ptr<StepPlanner>> planners;
    planners.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{{1, 2, 4, 8}}));
    StepPlanPipeline pipeline(topo, std::move(planners));

    const GraphStepMeta eager{.mode = GraphMode::Eager, .padded_tokens = 0, .padded_bs = 0};
    auto check_all = [](const std::vector<ExecutionPlan>& plans, const GraphStepMeta& expected) {
        CHECK(plans.size() == 2);
        for (const auto& p : plans) CHECK(p.graph_meta == expected);
    };

    // 即使 1 token Prefill 也必须回退 Eager。
    check_all(pipeline.plan_step({.step_id = 1, .kind = StepKind::Prefill, .items = {{"p1", 0, 1, true, {0}}}}, kv),
              eager);

    // 1 / 3 / 8 条单 token Decode 分别命中 bucket 1 / 4 / 8。
    check_all(pipeline.plan_step({.step_id = 2, .kind = StepKind::Decode, .items = {{"d1", 4, 5, true, {0}}}}, kv),
              GraphStepMeta{GraphMode::Full, 1, 1});
    check_all(pipeline.plan_step({.step_id = 3,
                                  .kind = StepKind::Decode,
                                  .items = {{"d1", 4, 5, true, {0}}, {"d2", 8, 9, true, {0}}, {"d3", 12, 13, true, {0}}}},
                                 kv),
              GraphStepMeta{GraphMode::Full, 4, 4});

    StepPlan dec8{.step_id = 4, .kind = StepKind::Decode};
    for (int i = 0; i < 8; ++i) dec8.items.push_back({"d" + std::to_string(i), 4, 5, true, {0}});
    check_all(pipeline.plan_step(dec8, kv), GraphStepMeta{GraphMode::Full, 8, 8});

    // 9 条溢出最大 bucket -> 回退 Eager。
    StepPlan dec9 = dec8;
    dec9.step_id = 5;
    dec9.items.push_back({"d8", 4, 5, true, {0}});
    check_all(pipeline.plan_step(dec9, kv), eager);

    // 非单 token Decode (end - begin == 2) -> 回退 Eager。
    check_all(pipeline.plan_step({.step_id = 6,
                                  .kind = StepKind::Decode,
                                  .items = {{"d0", 4, 5, true, {0}}, {"d1", 4, 6, true, {0}}}},
                                 kv),
              eager);

    // plan_dummy 命中最小 bucket。
    check_all(pipeline.plan_dummy(7), GraphStepMeta{GraphMode::Full, 1, 1});

    // 最小 bucket 为 4 时，plan_dummy 命中 4。
    std::vector<std::unique_ptr<StepPlanner>> planners_min4;
    planners_min4.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{{4, 8}}));
    StepPlanPipeline pipeline_min4(topo, std::move(planners_min4));
    check_all(pipeline_min4.plan_dummy(8), GraphStepMeta{GraphMode::Full, 4, 4});
}

// 4. 多 DP + EP 锁步与非 EP 独立 DP 域对比验证。
void multi_dp_ep_lockstep_and_independent_dp() {
    // 4a. DP=2 × TP=2, EP=2 锁步：跨 DP 取最大请求数对齐 bucket，空闲 Dummy 域同步拿到一致 GraphStepMeta。
    {
        const ParallelTopology topo({.tp_size = 2, .dp_size = 2, .ep_size = 2});
        KVLayout layout{.page_size = 4, .cache_namespace = "cg-ep2", .groups = {CacheGroup::full()}};
        KVManager kv(layout);

        std::vector<std::unique_ptr<StepPlanner>> planners;
        planners.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{{1, 2, 4, 8}}));
        StepPlanPipeline pipeline(topo, std::move(planners));

        // DP0 3 条 Decode + DP1 1 条 Decode -> 全 4 卡统一 Full(4, 4)。
        const auto p_asym = pipeline.plan_step(
            {.step_id = 1,
             .kind = StepKind::Decode,
             .items = {{"a1", 4, 5, true, {0}}, {"a2", 4, 5, true, {0}}, {"a3", 4, 5, true, {0}}, {"b1", 4, 5, true, {1}}}},
            kv);
        CHECK(p_asym.size() == 4);
        for (const auto& p : p_asym) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Full, 4, 4}));

        // DP0 5 条 Decode + DP1 空闲转 Dummy -> 全 4 卡（含 rank 2/3 Dummy）统一 Full(8, 8)。
        StepPlan dp0_5{.step_id = 2, .kind = StepKind::Decode};
        for (int i = 0; i < 5; ++i) dp0_5.items.push_back({"a" + std::to_string(i), 4, 5, true, {0}});
        const auto p_idle = pipeline.plan_step(dp0_5, kv);
        CHECK(p_idle.size() == 4);
        CHECK(p_idle[0].kind == ExecutionKind::Decode && p_idle[1].kind == ExecutionKind::Decode);
        CHECK(p_idle[2].kind == ExecutionKind::Dummy && p_idle[3].kind == ExecutionKind::Dummy);
        for (const auto& p : p_idle) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Full, 8, 8}));

        // DP0 9 条溢出 + DP1 1 条 -> 全 4 卡统一 Eager。
        StepPlan dp0_9{.step_id = 3, .kind = StepKind::Decode, .items = {{"b1", 4, 5, true, {1}}}};
        for (int i = 0; i < 9; ++i) dp0_9.items.push_back({"a" + std::to_string(i), 4, 5, true, {0}});
        const auto p_overflow = pipeline.plan_step(dp0_9, kv);
        CHECK(p_overflow.size() == 4);
        for (const auto& p : p_overflow) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Eager, 0, 0}));

        // DP0 1 条 Prefill + DP1 空闲 Dummy -> 全 4 卡（含 Dummy）统一 Eager。
        const auto p_prefill =
            pipeline.plan_step({.step_id = 4, .kind = StepKind::Prefill, .items = {{"p0", 0, 4, true, {0}}}}, kv);
        CHECK(p_prefill.size() == 4 && p_prefill[2].kind == ExecutionKind::Dummy);
        for (const auto& p : p_prefill) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Eager, 0, 0}));
    }

    // 4b. 非 EP (DP=2, TP=1, EP=1)：各 DP 域独立选 bucket，空闲清理域保持 Cleanup + nullopt。
    {
        const ParallelTopology topo({.tp_size = 1, .dp_size = 2, .ep_size = 1});
        KVLayout layout{.page_size = 4, .cache_namespace = "cg-noep", .groups = {CacheGroup::full()}};
        KVManager kv(layout);

        std::vector<std::unique_ptr<StepPlanner>> planners;
        planners.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{{1, 2, 4, 8}}));
        StepPlanPipeline pipeline(topo, std::move(planners));

        const auto plans = pipeline.plan_step(
            {.step_id = 1,
             .kind = StepKind::Decode,
             .items = {{"a1", 4, 5, true, {0}}, {"a2", 4, 5, true, {0}}, {"a3", 4, 5, true, {0}}, {"b1", 4, 5, true, {1}}}},
            kv);
        CHECK(plans.size() == 2);
        CHECK(plans[0].rank == 0 && plans[0].graph_meta == (GraphStepMeta{GraphMode::Full, 4, 4}));
        CHECK(plans[1].rank == 1 && plans[1].graph_meta == (GraphStepMeta{GraphMode::Full, 1, 1}));

        const auto plans_with_fin = pipeline.plan_step(
            {.step_id = 2,
             .kind = StepKind::Decode,
             .items = {{"a1", 5, 6, true, {0}}, {"a2", 5, 6, true, {0}}},
             .finished_request_ids = {"b1"}},
            kv);
        CHECK(plans_with_fin.size() == 2);
        CHECK(plans_with_fin[0].rank == 0 && plans_with_fin[0].kind == ExecutionKind::Decode &&
              plans_with_fin[0].graph_meta == (GraphStepMeta{GraphMode::Full, 2, 2}));
        CHECK(plans_with_fin[1].rank == 1 && plans_with_fin[1].kind == ExecutionKind::Cleanup &&
              !plans_with_fin[1].graph_meta.has_value());
    }
}

// 5. Engine + PlannerFactory（故意乱序注册验证 Phase 排序）端到端派发验证。
void engine_integration_with_planner_factory() {
    const ParallelTopology topo({.tp_size = 2});
    const std::vector<CacheGroupSpec> groups{{.kind = CacheGroupKind::Full}};
    const std::vector<WorkerSpec> specs{
        {0, 4, groups, {{0, 16, {0}}}},
        {1, 4, groups, {{0, 16, {0}}}},
    };

    std::vector<std::vector<ExecutionPlan>> dispatched;
    auto ch_ptr = std::make_unique<InProcessWorkerChannel>(specs);
    auto* ch = ch_ptr.get();
    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        dispatched.emplace_back(plans.begin(), plans.end());
        for (const auto& p : plans) {
            if (p.rank != 0 || p.kind == ExecutionKind::Cleanup || p.kind == ExecutionKind::Dummy) continue;
            WorkerOutput out{.step_id = p.step_id, .rank = p.rank};
            for (const auto& r : p.new_requests) out.items.push_back({r.request_id, r.end, {11}, false});
            for (const auto& r : p.cached_requests) out.items.push_back({r.request_id, r.end, {12}, false});
            ch->push_output(std::move(out));
        }
    });

    Engine::PlannerFactory factory = [](const ParallelTopology&, PoolBindingTable bindings) {
        std::vector<std::unique_ptr<StepPlanner>> planners;
        // 故意把 ExecutionMeta 排在最前，验证 StepPlanPipeline 自动按 phase 稳定排序。
        planners.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{{1, 2, 4}}));
        planners.push_back(std::make_unique<KvDeltaPlanner>(bindings));
        planners.push_back(std::make_unique<KvTransferPlanner>(std::move(bindings)));
        return planners;
    };

    Engine engine(topo, std::move(ch_ptr), "cg-engine", std::move(factory));
    const auto layout = engine.start();
    KVManager kv(layout);

    const auto pA = make_tokens(1, 4);
    const auto pB = make_tokens(10, 4);
    (void)kv.exchange(std::array{KVManager::Request{"A", pA}, KVManager::Request{"B", pB}});
    CHECK(kv.prepare("A", 4) && kv.prepare("B", 4));

    // Step 1: Prefill -> Eager。
    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"A", 0, 4, true, {0}}, {"B", 0, 4, true, {0}}},
                   .new_requests = {{"A", pA, 4, {}}, {"B", pB, 4, {}}}},
                  kv);
    CHECK(engine.poll_result().has_value());
    CHECK(dispatched.back().size() == 2);
    for (const auto& p : dispatched.back()) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Eager, 0, 0}));

    // Step 2: 2 条 Decode -> Full(2, 2)。
    CHECK(kv.prepare("A", 5) && kv.prepare("B", 5));
    engine.submit({.step_id = 2,
                   .kind = StepKind::Decode,
                   .items = {{"A", 4, 5, true, {0}}, {"B", 4, 5, true, {0}}}},
                  kv);
    CHECK(engine.poll_result().has_value());
    CHECK(dispatched.back().size() == 2);
    for (const auto& p : dispatched.back()) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Full, 2, 2}));

    // Step 3: Cleanup -> nullopt。
    engine.submit_cleanup(3, std::array<std::string, 2>{"A", "B"});
    CHECK(dispatched.back().size() == 2);
    for (const auto& p : dispatched.back()) CHECK(!p.graph_meta.has_value());

    // Step 4: Dummy -> Full(1, 1)。
    engine.submit_dummy(4);
    CHECK(dispatched.back().size() == 2);
    for (const auto& p : dispatched.back()) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Full, 1, 1}));
}

}  // namespace

int main() {
    config_validation_and_default_sizes();
    unmounted_zero_overhead_and_cleanup_nullopt();
    single_dp_tp_decode_bucket_prefill_and_overflow();
    multi_dp_ep_lockstep_and_independent_dp();
    engine_integration_with_planner_factory();
    return 0;
}
