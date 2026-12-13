#include "../scheduler/check.h"
#include "engine/engine.h"
#include "engine/planner/cuda_graph_planner.h"
#include "engine/planner/ep_meta_planner.h"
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

template <class Error, class Op>
bool rejects(Op op) {
    try {
        op();
    } catch (const Error&) {
        return true;
    }
    return false;
}

StepPlanPipeline make_pipeline(const ParallelTopology& topo, std::vector<std::size_t> sizes) {
    std::vector<std::unique_ptr<StepPlanner>> planners;
    planners.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{std::move(sizes)}));
    if (topo.args().ep_size > 1) planners.push_back(std::make_unique<EpMetaPlanner>());
    return StepPlanPipeline(topo, std::move(planners));
}

StepPlan make_decode(std::uint64_t step_id, std::size_t n_dp0, std::size_t n_dp1 = 0) {
    StepPlan plan{.step_id = step_id, .kind = StepKind::Decode};
    for (std::size_t i = 0; i < n_dp0; ++i) plan.items.push_back({"a" + std::to_string(i), 4, 5, true, {0}});
    for (std::size_t i = 0; i < n_dp1; ++i) plan.items.push_back({"b" + std::to_string(i), 4, 5, true, {1}});
    return plan;
}

void config_and_bucket_resolution() {
    CHECK(rejects<std::invalid_argument>([] { (void)default_decode_capture_sizes(0); }));
    CHECK(default_decode_capture_sizes(6) == (std::vector<std::size_t>{1, 2, 4, 6}));
    CHECK(default_decode_capture_sizes(32) == (std::vector<std::size_t>{1, 2, 4, 8, 12, 16, 24, 32}));
    CHECK(resolve_decode_capture_sizes({.enable_cuda_graph = true}, 16) ==
          (std::vector<std::size_t>{1, 2, 4, 8, 12, 16}));
    CHECK(resolve_decode_capture_sizes({.enable_cuda_graph = true, .cuda_graph_max_bs = 6}, 64) ==
          (std::vector<std::size_t>{1, 2, 4, 6}));
    CHECK(resolve_decode_capture_sizes({.enable_cuda_graph = true, .cuda_graph_capture_sizes = {1, 3, 7}}, 64) ==
          (std::vector<std::size_t>{1, 3, 7}));

    CHECK(rejects<std::invalid_argument>([] { (void)CudaGraphPlanner({{}}); }));
    CHECK(rejects<std::invalid_argument>([] { (void)CudaGraphPlanner({{1, 4, 4}}); }));
    CHECK(rejects<std::invalid_argument>(
        [] { (void)resolve_decode_capture_sizes({.enable_cuda_graph = true, .cuda_graph_max_bs = 32}, 16); }));
    CHECK(CudaGraphPlanner({{1, 2}}).phase() == PlannerPhase::ExecutionMeta);
}

void single_dp_and_ep_lockstep_planning() {
    const GraphStepMeta eager{GraphMode::Eager, 0, 0};
    KVManager kv({.page_size = 4, .cache_namespace = "cg", .groups = {CacheGroup::full()}});

    // 未挂载时 graph_meta 恒为 nullopt；挂载后 Cleanup 仍保持 nullopt。
    const ParallelTopology tp2({.tp_size = 2});
    StepPlanPipeline no_cg(tp2, {});
    for (const auto& p : no_cg.plan_step(make_decode(1, 2), kv)) CHECK(!p.graph_meta.has_value());

    auto pipe = make_pipeline(tp2, {1, 2, 4, 8});
    for (const auto& p : pipe.plan_cleanup(2, std::array<std::string, 1>{"a0"})) CHECK(!p.graph_meta.has_value());
    for (const auto& p : pipe.plan_step({.step_id = 3, .kind = StepKind::Prefill, .items = {{"p", 0, 1, true, {0}}}}, kv)) {
        CHECK(p.graph_meta == eager);
    }
    for (const auto& p : pipe.plan_step(make_decode(4, 3), kv)) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Full, 4, 4}));
    for (const auto& p : pipe.plan_step(make_decode(5, 9), kv)) CHECK(p.graph_meta == eager);
    for (const auto& p : pipe.plan_step({.step_id = 6, .kind = StepKind::Decode, .items = {{"d", 4, 6, true, {0}}}}, kv)) {
        CHECK(p.graph_meta == eager);
    }
    for (const auto& p : pipe.plan_dummy(7)) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Full, 1, 1}));

    // DP=2 × TP=2 × EP=2 锁步：跨 DP 取最大请求数，空闲 Dummy 卡同步对齐，Prefill / 溢出全员回退 Eager。
    auto ep = make_pipeline(ParallelTopology({.tp_size = 2, .dp_size = 2, .ep_size = 2}), {1, 2, 4, 8});
    for (const auto& p : ep.plan_step(make_decode(8, 3, 1), kv)) {
        CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Full, 4, 4}) && p.ep_meta == (EpStepMeta{2}));
    }
    const auto idle_ep = ep.plan_step(make_decode(9, 5, 0), kv);
    CHECK(idle_ep.size() == 4 && idle_ep[2].kind == ExecutionKind::Dummy);
    for (const auto& p : idle_ep) {
        CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Full, 8, 8}) && p.ep_meta == (EpStepMeta{4}));
    }
    for (const auto& p : ep.plan_step(make_decode(10, 9, 1), kv)) {
        CHECK(p.graph_meta == eager);
        CHECK(p.ep_meta == (EpStepMeta{p.rank < 2 ? 5u : 1u}));
    }
    for (const auto& p : ep.plan_step({.step_id = 11, .kind = StepKind::Prefill, .items = {{"p", 0, 4, true, {0}}}}, kv)) {
        CHECK(p.graph_meta == eager);
        CHECK(p.ep_meta == (EpStepMeta{p.rank < 2 ? 2u : 1u, p.rank >= 2}));
    }
    auto ep4 = make_pipeline(ParallelTopology({.tp_size = 2, .dp_size = 2, .ep_size = 4}), {1, 2, 4, 8});
    for (const auto& p : ep4.plan_step({.step_id = 12, .kind = StepKind::Prefill, .items = {{"p", 0, 7, true, {0}}}}, kv)) {
        CHECK(p.ep_meta == (EpStepMeta{4, false}));
    }
    for (const auto& p : ep4.plan_dummy(13)) CHECK(p.ep_meta == (EpStepMeta{1}));

    // 非 EP (DP=2, EP=1)：各 DP 域独立选 bucket，ep_meta 保持 nullopt，空闲清理域保持 Cleanup + nullopt。
    auto no_ep = make_pipeline(ParallelTopology({.tp_size = 1, .dp_size = 2, .ep_size = 1}), {1, 2, 4, 8});
    const auto split = no_ep.plan_step(make_decode(12, 3, 1), kv);
    CHECK(split[0].graph_meta == (GraphStepMeta{GraphMode::Full, 4, 4}) && !split[0].ep_meta.has_value());
    CHECK(split[1].graph_meta == (GraphStepMeta{GraphMode::Full, 1, 1}) && !split[1].ep_meta.has_value());
    auto fin = make_decode(13, 2, 0);
    fin.finished_request_ids = {"b0"};
    const auto fin_plans = no_ep.plan_step(fin, kv);
    CHECK(fin_plans[0].graph_meta == (GraphStepMeta{GraphMode::Full, 2, 2}));
    CHECK(fin_plans[1].kind == ExecutionKind::Cleanup && !fin_plans[1].graph_meta.has_value());
}

void engine_planner_factory_integration() {
    const std::vector<WorkerSpec> specs{{0, 4, {{CacheGroupKind::Full}}, {{0, 16, {0}}}},
                                        {1, 4, {{CacheGroupKind::Full}}, {{0, 16, {0}}}}};
    std::vector<ExecutionPlan> last_plans;
    auto ch_ptr = std::make_unique<InProcessWorkerChannel>(specs);
    auto* ch = ch_ptr.get();
    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        last_plans.assign(plans.begin(), plans.end());
        for (const auto& p : plans) {
            if (p.rank != 0 || p.kind == ExecutionKind::Cleanup || p.kind == ExecutionKind::Dummy) continue;
            WorkerOutput out{.step_id = p.step_id, .rank = 0};
            for (const auto& r : p.new_requests) out.items.push_back({r.request_id, r.end, {11}, false});
            for (const auto& r : p.cached_requests) out.items.push_back({r.request_id, r.end, {12}, false});
            ch->push_output(std::move(out));
        }
    });

    Engine::PlannerFactory factory = [](const ParallelTopology&, PoolBindingTable bindings) {
        std::vector<std::unique_ptr<StepPlanner>> planners;
        planners.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{{1, 2, 4}}));
        planners.push_back(std::make_unique<KvDeltaPlanner>(bindings));
        planners.push_back(std::make_unique<KvTransferPlanner>(std::move(bindings)));
        return planners;
    };

    Engine engine(ParallelTopology({.tp_size = 2}), std::move(ch_ptr), "cg-eng", std::move(factory));
    KVManager kv(engine.start());
    const std::vector<TokenId> p4{1, 2, 3, 4};
    (void)kv.exchange(std::array{KVManager::Request{"A", p4}, KVManager::Request{"B", p4}});
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"A", 0, 4}, KVManager::StepRequest{"B", 0, 4}}).admitted == 2);

    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"A", 0, 4, true, {0}}, {"B", 0, 4, true, {0}}},
                   .new_requests = {{"A", p4, 4, {}}, {"B", p4, 4, {}}}},
                  kv);
    CHECK(engine.poll_result().has_value());
    for (const auto& p : last_plans) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Eager, 0, 0}));

    CHECK(kv.prepare(std::array{KVManager::StepRequest{"A", 4, 5}, KVManager::StepRequest{"B", 4, 5}}).admitted == 2);
    engine.submit({.step_id = 2, .kind = StepKind::Decode, .items = {{"A", 4, 5, true, {0}}, {"B", 4, 5, true, {0}}}}, kv);
    CHECK(engine.poll_result().has_value());
    for (const auto& p : last_plans) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Full, 2, 2}));

    engine.submit_cleanup(3, std::array<std::string, 2>{"A", "B"});
    for (const auto& p : last_plans) CHECK(!p.graph_meta.has_value());
    engine.submit_dummy(4);
    for (const auto& p : last_plans) CHECK(p.graph_meta == (GraphStepMeta{GraphMode::Full, 1, 1}));
}

void mtp_decode_tokens_per_req_and_ep_meta() {
    const ParallelTopology topo({.tp_size = 1, .dp_size = 2, .ep_size = 2});
    std::vector<std::unique_ptr<StepPlanner>> planners;
    planners.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{{1, 2, 4}, /*decode_tokens_per_req=*/8}));
    planners.push_back(std::make_unique<EpMetaPlanner>(/*decode_tokens_per_req=*/8));
    StepPlanPipeline pipe(topo, std::move(planners));
    KVManager kv({.page_size = 16, .cache_namespace = "mtp-cg", .groups = {CacheGroup::full()}, .pool_sizes = {16}});

    // DP0 2 条请求（其中 B 末步被 max_end 截短到 3 <= 8），DP1 空闲转 Dummy -> 统一命中 Full(padded_bs=2, padded_tokens=16)。
    const StepPlan plan{
        .step_id = 1,
        .kind = StepKind::Decode,
        .items = {{"A", 16, 24, true, {0}}, {"B", 16, 19, true, {0}}},
    };
    const auto execs = pipe.plan_step(plan, kv);
    CHECK(execs.size() == 2);
    CHECK(execs[0].graph_meta == (GraphStepMeta{GraphMode::Full, 16, 2}));
    CHECK(execs[1].kind == ExecutionKind::Dummy && execs[1].graph_meta == (GraphStepMeta{GraphMode::Full, 16, 2}));
    CHECK(execs[0].ep_meta == (EpStepMeta{16}) && execs[1].ep_meta == (EpStepMeta{16}));

    // Eager Decode + EP > 1：末步截短时 EpMetaPlanner 仍按 requests.size() * 8 对齐，防 MoE 越界。
    std::vector<std::unique_ptr<StepPlanner>> eager_planners;
    eager_planners.push_back(std::make_unique<EpMetaPlanner>(/*decode_tokens_per_req=*/8));
    StepPlanPipeline eager_pipe(topo, std::move(eager_planners));
    const auto eager_execs = eager_pipe.plan_step(plan, kv);
    CHECK(eager_execs[0].ep_meta == (EpStepMeta{16}) && eager_execs[1].ep_meta == (EpStepMeta{16}));
}

}  // namespace

int main() {
    config_and_bucket_resolution();
    single_dp_and_ep_lockstep_planning();
    engine_planner_factory_integration();
    mtp_decode_tokens_per_req_and_ep_meta();
    return 0;
}
