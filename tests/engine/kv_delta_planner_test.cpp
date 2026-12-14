#include "../scheduler/check.h"
#include "engine/planner/kv_delta_planner.h"
#include "engine/planner/step_plan_pipeline.h"
#include "engine/topology/kv_pool_builder.h"
#include "kv_manager/kv_manager.h"
#include "../kv_manager/kv_test_helper.h"

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <variant>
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

// 1. 验证 KvDeltaPlanner 底层 diff / erase：TP=2 下 Full + SWA + KDA 全量、增量、零增量及擦除重入。
void tp_incremental_full_swa_kda_deltas_and_erase() {
    const ParallelTopology topo({.tp_size = 2, .pp_size = 1});
    const std::vector<CacheGroupSpec> groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::Swa, .window_tokens = 4},
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 4},
    };
    const std::vector<WorkerSpec> specs{
        {0, 4, groups, {{0, 12, {0}}, {1, 12, {1}}, {2, 8, {2}}}},
        {1, 4, groups, {{0, 12, {0}}, {1, 12, {1}}, {2, 8, {2}}}},
    };
    const auto built = KVPoolBuilder::build(topo, "hybrid-tp", specs);
    KVManager kv(built.kv_layout);
    KvDeltaPlanner planner(built.bindings);

    // 预热前缀 [1, 2, 3, 4]：发布全部 3 组（含 KDA 位置 4 的只读快照）。
    const std::vector<std::int32_t> prefix{1, 2, 3, 4};
    const std::array<PendingKV::Target, 3> seed_targets{{{0, 4, {}}, {1, 4, {}}, {2, 4, {}}}};
    const auto seed_batch = kv.exchange(std::array{KVManager::Request{"seed", prefix, seed_targets}});
    CHECK(test::prepare_one(kv, "seed", 4));
    const auto* seed_kv = kv.find_request("seed");
    const auto full_p0 = seed_kv->groups[0].slot(0)[0];
    const auto swa_p0 = seed_kv->groups[1].slot(0)[0];
    const auto kda_snap = seed_kv->groups[2].slot(0)[0];
    const std::array<KVManager::Completion, 3> comps{{
        {seed_batch.grants[0].pending, 0, {full_p0}},
        {seed_batch.grants[0].pending, 1, {swa_p0}},
        {seed_batch.grants[0].pending, 2, {kda_snap}},
    }};
    (void)kv.exchange({}, comps, std::array<std::string, 1>{"seed"});

    // 请求 A 命中前缀 4，新算 [4, 8)。
    const std::vector<std::int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const auto admit = kv.exchange(std::array{KVManager::Request{"A", prompt}});
    CHECK(admit.grants[0].matched_tokens == 4 && test::prepare_one(kv, "A", 8));
    const auto* a_kv = kv.find_request("A");

    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(!planner.is_tracked(r, "A"));
        const auto deltas = planner.diff(r, "A", *a_kv);
        CHECK(planner.is_tracked(r, "A") && planner.tracked_request_count(r) == 1);
        CHECK(deltas.size() == 3);

        CHECK(deltas[0].local_group_id == 0 && deltas[0].local_pool_id == 0);
        const auto& full_d = std::get<FullSlotDelta>(deltas[0].payload);
        CHECK(full_d.appended_pages == (std::vector<PageId>{full_p0.page_id, a_kv->groups[0].slot(1)[0].page_id}));

        CHECK(deltas[1].local_group_id == 1 && deltas[1].local_pool_id == 1);
        const auto& swa_d = std::get<SwaSlotDelta>(deltas[1].payload);
        CHECK(swa_d.slot_base == 0 && swa_d.appended_pages.size() == 2);

        CHECK(deltas[2].local_group_id == 2 && deltas[2].local_pool_id == 2);
        const auto& kda_d = std::get<LinearStateDelta>(deltas[2].payload);
        CHECK(kda_d.working_slot == a_kv->groups[2].slot(0)[0].page_id &&
              kda_d.restore_from == kda_snap.page_id && !kda_d.clear_restore_from);
    }

    // 确认 [0, 8)：SWA 裁剪页 0 (slot_base 0 -> 1)，KDA 释放只读快照 restore_from。
    kv.confirm("A", std::span(prompt).first(8));
    CHECK(test::prepare_one(kv, "A", 10));
    for (std::size_t r = 0; r < 2; ++r) {
        const auto deltas = planner.diff(r, "A", *a_kv);
        CHECK(deltas.size() == 3);

        const auto& full_d = std::get<FullSlotDelta>(deltas[0].payload);
        CHECK(full_d.appended_pages == (std::vector<PageId>{a_kv->groups[0].slot(2)[0].page_id}));

        const auto& swa_d = std::get<SwaSlotDelta>(deltas[1].payload);
        CHECK(swa_d.slot_base == 1 &&
              swa_d.appended_pages == (std::vector<PageId>{a_kv->groups[1].slot(2)[0].page_id}));

        const auto& kda_d = std::get<LinearStateDelta>(deltas[2].payload);
        CHECK(!kda_d.working_slot && !kda_d.restore_from && kda_d.clear_restore_from);
    }

    // 留在同一尾页内推进（[10, 11) 仍在页 2）：0 块表增量。
    kv.confirm("A", prompt);
    CHECK(test::prepare_one(kv, "A", 11));
    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(planner.diff(r, "A", *a_kv).empty());
    }

    // 擦除游标后，同名请求再次 diff 重新走首次全量。
    const std::array<std::string, 1> finished{"A"};
    planner.erase(finished);
    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(!planner.is_tracked(r, "A") && planner.tracked_request_count(r) == 0);
        const auto fresh = planner.diff(r, "A", *a_kv);
        CHECK(fresh.size() == 3);
        CHECK(std::get<FullSlotDelta>(fresh[0].payload).appended_pages.size() == 3);
    }
}

// 2. 验证 PP=2 × TP=2 下各 stage 只提取本 stage 绑定的本地池页号及越界保护。
void pp_extracts_only_stage_local_pools() {
    const ParallelTopology topo({.tp_size = 2, .pp_size = 2});
    const std::vector<CacheGroupSpec> stage0_groups{{.kind = CacheGroupKind::Full}};
    const std::vector<CacheGroupSpec> stage1_groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 4},
    };
    const std::vector<WorkerSpec> specs{
        {0, 4, stage0_groups, {{0, 10, {0}}}},
        {1, 4, stage0_groups, {{0, 10, {0}}}},
        {2, 4, stage1_groups, {{0, 10, {0}}, {1, 6, {1}}}},
        {3, 4, stage1_groups, {{0, 10, {0}}, {1, 6, {1}}}},
    };
    const auto built = KVPoolBuilder::build(topo, "pp-diff", specs);
    KVManager kv(built.kv_layout);
    KvDeltaPlanner planner(built.bindings);

    const std::vector<std::int32_t> prompt{11, 12, 13, 14};
    (void)kv.exchange(std::array{KVManager::Request{"R1", prompt}});
    CHECK(test::prepare_one(kv, "R1", 4));
    const auto* r1_kv = kv.find_request("R1");

    for (std::size_t r : {0, 1}) {
        const auto deltas = planner.diff(r, "R1", *r1_kv);
        CHECK(deltas.size() == 1 && deltas[0].local_group_id == 0 && deltas[0].local_pool_id == 0);
        CHECK(std::get<FullSlotDelta>(deltas[0].payload).appended_pages ==
              (std::vector<PageId>{r1_kv->groups[0].slot(0)[0].page_id}));
    }
    for (std::size_t r : {2, 3}) {
        const auto deltas = planner.diff(r, "R1", *r1_kv);
        CHECK(deltas.size() == 2);
        CHECK(deltas[0].local_group_id == 0 && deltas[0].local_pool_id == 0 &&
              std::get<FullSlotDelta>(deltas[0].payload).appended_pages ==
                  (std::vector<PageId>{r1_kv->groups[0].slot(0)[1].page_id}));
        CHECK(deltas[1].local_group_id == 1 && deltas[1].local_pool_id == 1 &&
              std::get<LinearStateDelta>(deltas[1].payload).working_slot == r1_kv->groups[1].slot(0)[0].page_id);
    }

    CHECK(rejects<std::out_of_range>([&] { (void)planner.diff(4, "R1", *r1_kv); }));
}

// 3. 验证 StepPlanPipeline + KvDeltaPlanner：首次入场、续步增量、同名重入、Cleanup 与 Dummy。
void pipeline_runs_prefill_decode_reuse_cleanup_and_dummy() {
    const ParallelTopology topo({.tp_size = 2});
    const std::vector<CacheGroupSpec> groups{{.kind = CacheGroupKind::Full}};
    const std::vector<WorkerSpec> specs{
        {0, 4, groups, {{0, 16, {0}}}},
        {1, 4, groups, {{0, 16, {0}}}},
    };
    const auto built = KVPoolBuilder::build(topo, "pipe-tp", specs);
    KVManager kv(built.kv_layout);

    auto kv_planner = std::make_unique<KvDeltaPlanner>(built.bindings);
    const auto* kv_planner_ptr = kv_planner.get();
    std::vector<std::unique_ptr<StepPlanner>> planners;
    planners.push_back(std::move(kv_planner));
    StepPlanPipeline pipeline(topo, std::move(planners));
    CHECK(pipeline.planner_count() == 1);

    const std::vector<TokenId> prompt{1, 2, 3, 4};
    (void)kv.exchange(std::array{KVManager::Request{"A", prompt}});
    CHECK(test::prepare_one(kv, "A", 4));
    const auto p0 = kv.find_request("A")->groups[0].slot(0)[0].page_id;

    // Step 1: Prefill 首次入场 -> new_requests。
    const StepPlan step1{
        .step_id = 1,
        .kind = StepKind::Prefill,
        .items = {{"A", 0, 4, true}},
        .new_requests = {{"A", prompt, 8, {99}}},
    };
    const auto exec1 = pipeline.plan_step(step1, kv);
    CHECK(exec1.size() == 2);
    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(exec1[r].step_id == 1 && exec1[r].rank == r && exec1[r].kind == ExecutionKind::Prefill);
        CHECK(exec1[r].new_requests.size() == 1 && exec1[r].cached_requests.empty());
        CHECK(exec1[r].new_requests[0].request_id == "A" && exec1[r].new_requests[0].prompt_token_ids == prompt &&
              exec1[r].new_requests[0].max_new_tokens == 8 && exec1[r].new_requests[0].eos_token_ids == std::vector<TokenId>{99} &&
              exec1[r].new_requests[0].begin == 0 && exec1[r].new_requests[0].end == 4 && exec1[r].new_requests[0].sample);
        CHECK(exec1[r].new_requests[0].slots.size() == 1);
        CHECK(std::get<FullSlotDelta>(exec1[r].new_requests[0].slots[0].payload).appended_pages == std::vector<PageId>{p0});
    }

    // Step 2: Decode 跨进页 1 -> cached_requests 只带增量页 1。
    kv.confirm("A", prompt);
    CHECK(test::prepare_one(kv, "A", 5));
    const auto p1 = kv.find_request("A")->groups[0].slot(1)[0].page_id;
    const StepPlan step2{.step_id = 2, .kind = StepKind::Decode, .items = {{"A", 4, 5, true}}};
    const auto exec2 = pipeline.plan_step(step2, kv);
    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(exec2[r].kind == ExecutionKind::Decode && exec2[r].new_requests.empty() && exec2[r].cached_requests.size() == 1);
        CHECK(exec2[r].cached_requests[0].begin == 4 && exec2[r].cached_requests[0].end == 5);
        CHECK(exec2[r].cached_requests[0].slot_deltas.size() == 1);
        CHECK(std::get<FullSlotDelta>(exec2[r].cached_requests[0].slot_deltas[0].payload).appended_pages == std::vector<PageId>{p1});
    }

    // Step 3: 同一步退场旧 A 并重入新 A（finished_request_ids 排序去重且先于 plan_step 清理游标）。
    const std::vector<TokenId> prompt2{10, 20, 30, 40};
    (void)kv.exchange(std::array{KVManager::Request{"A", prompt2}}, {}, std::array<std::string, 1>{"A"});
    CHECK(test::prepare_one(kv, "A", 4));
    const StepPlan step3{
        .step_id = 3,
        .kind = StepKind::Prefill,
        .items = {{"A", 0, 4, true}},
        .new_requests = {{"A", prompt2, 2, {}}},
        .finished_request_ids = {"Z", "A"},
    };
    const std::array<std::string, 1> extra_finished{"A"};
    const auto exec3 = pipeline.plan_step(step3, kv, extra_finished);
    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(exec3[r].finished_request_ids == (std::vector<std::string>{"A", "Z"}));
        CHECK(exec3[r].new_requests.size() == 1 && exec3[r].cached_requests.empty());
        CHECK(exec3[r].new_requests[0].prompt_token_ids == prompt2);
    }

    // Cleanup 清掉全部 rank 游标；Dummy 在无 KVManager 下安全执行。
    const auto cleanup = pipeline.plan_cleanup(4, std::array<std::string, 2>{"B", "A"});
    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(cleanup[r].step_id == 4 && cleanup[r].kind == ExecutionKind::Cleanup);
        CHECK(cleanup[r].finished_request_ids == (std::vector<std::string>{"A", "B"}));
        CHECK(kv_planner_ptr->tracked_request_count(r) == 0);
    }
    const auto dummy = pipeline.plan_dummy(5, std::array<std::string, 1>{"C"});
    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(dummy[r].step_id == 5 && dummy[r].kind == ExecutionKind::Dummy &&
              dummy[r].new_requests.empty() && dummy[r].cached_requests.empty() &&
              dummy[r].finished_request_ids == (std::vector<std::string>{"C"}));
    }
}

// 4. 验证可插拔前置/后置自定义 StepPlanner（模拟 Dynamic DP 路由与后置元数据观测）及异常安全。
void custom_planners_compose_before_and_after_kv_delta_planner() {
    class MockPlacementPlanner final : public StepPlanner {
    public:
        void plan_step(StepPlanDraft& draft) override {
            // 仅保留 rank 0 的计算请求，rank 1 切为 Dummy（模拟 Dynamic DP 空闲卡）。
            if (draft.ranks.size() > 1 && !draft.ranks[1].requests.empty()) {
                draft.ranks[1].requests.clear();
                draft.ranks[1].kind = ExecutionKind::Dummy;
            }
        }
        void on_finish(std::span<const std::string> ids) override { finished_seen += ids.size(); }
        std::size_t finished_seen = 0;
    };

    class MockPostObserverPlanner final : public StepPlanner {
    public:
        void plan_step(StepPlanDraft& draft) override {
            observed_rank0_deltas = draft.ranks[0].requests.empty() ? 0 : draft.ranks[0].requests[0].slots.size();
        }
        std::size_t observed_rank0_deltas = 0;
    };

    const ParallelTopology topo({.tp_size = 2});
    const std::vector<CacheGroupSpec> groups{{.kind = CacheGroupKind::Full}};
    const std::vector<WorkerSpec> specs{
        {0, 4, groups, {{0, 8, {0}}}},
        {1, 4, groups, {{0, 8, {0}}}},
    };
    const auto built = KVPoolBuilder::build(topo, "plug", specs);
    KVManager kv(built.kv_layout);

    auto pre = std::make_unique<MockPlacementPlanner>();
    auto mid = std::make_unique<KvDeltaPlanner>(built.bindings);
    auto post = std::make_unique<MockPostObserverPlanner>();
    const auto* pre_ptr = pre.get();
    const auto* mid_ptr = mid.get();
    const auto* post_ptr = post.get();

    std::vector<std::unique_ptr<StepPlanner>> planners;
    planners.push_back(std::move(pre));
    planners.push_back(std::move(mid));
    planners.push_back(std::move(post));
    StepPlanPipeline pipeline(topo, std::move(planners));

    const std::vector<TokenId> prompt{7, 8, 9, 10};
    (void)kv.exchange(std::array{KVManager::Request{"A", prompt}});
    CHECK(test::prepare_one(kv, "A", 4));

    const StepPlan step1{
        .step_id = 10,
        .kind = StepKind::Prefill,
        .items = {{"A", 0, 4, true}},
        .new_requests = {{"A", prompt, 4, {}}},
    };
    const auto exec = pipeline.plan_step(step1, kv);
    // rank 0 正常收到新请求与 KV 增量；rank 1 为 Dummy 且未污染其 KV 游标；后置 Planner 能读到已填入的 slots。
    CHECK(exec[0].kind == ExecutionKind::Prefill && exec[0].new_requests.size() == 1);
    CHECK(exec[1].kind == ExecutionKind::Dummy && exec[1].new_requests.empty() && exec[1].cached_requests.empty());
    CHECK(mid_ptr->is_tracked(0, "A") && !mid_ptr->is_tracked(1, "A"));
    CHECK(post_ptr->observed_rank0_deltas == 1);

    // 缺失请求抛异常且不破坏已有游标；空 Planner 指针被流水线拒绝。
    const StepPlan bad_step{.step_id = 11, .kind = StepKind::Decode, .items = {{"MISSING", 0, 4, true}}};
    CHECK(rejects<std::out_of_range>([&] { (void)pipeline.plan_step(bad_step, kv); }));
    CHECK(mid_ptr->tracked_request_count(0) == 1 && mid_ptr->tracked_request_count(1) == 0);

    (void)pipeline.plan_cleanup(12, std::array<std::string, 1>{"A"});
    CHECK(pre_ptr->finished_seen == 1 && mid_ptr->tracked_request_count(0) == 0);

    CHECK(rejects<std::invalid_argument>([&] {
        std::vector<std::unique_ptr<StepPlanner>> bad_planners;
        bad_planners.push_back(nullptr);
        (void)StepPlanPipeline(topo, std::move(bad_planners));
    }));
}

// 5. 验证 DP=2×TP=2 + 共享 DRAM：按 compute_domains 精准路由、非 EP 空闲域跳过、EP>1 空闲域自动 Dummy 且跳过 DRAM 绑定。
void multi_dp_compute_domains_routing_ep_dummy_and_dram_binding() {
    const std::vector<CacheGroupSpec> full{{.kind = CacheGroupKind::Full}};
    const std::vector<WorkerSpec> specs{
        {0, 4, full, {{0, 12, {0}, PoolTier::DeviceHBM}, {1, 32, {0}, PoolTier::HostDRAM, true}}},
        {1, 4, full, {{0, 12, {0}, PoolTier::DeviceHBM}, {1, 32, {0}, PoolTier::HostDRAM, true}}},
        {2, 4, full, {{0, 12, {0}, PoolTier::DeviceHBM}, {1, 32, {0}, PoolTier::HostDRAM, true}}},
        {3, 4, full, {{0, 12, {0}, PoolTier::DeviceHBM}, {1, 32, {0}, PoolTier::HostDRAM, true}}},
    };

    // 5a. ep_size=1（独立 DP）：仅 DP0 有请求时，不给 DP1 下发计算计划；双 DP 均有请求时各域只看本域 HBM 增量。
    const ParallelTopology topo_dp2({.tp_size = 2, .dp_size = 2, .ep_size = 1});
    const auto built = KVPoolBuilder::build(topo_dp2, "dp2-pipe", specs);
    KVManager kv(built.kv_layout);
    std::vector<std::unique_ptr<StepPlanner>> planners;
    planners.push_back(std::make_unique<KvDeltaPlanner>(built.bindings));
    StepPlanPipeline pipeline(topo_dp2, std::move(planners));

    const std::vector<TokenId> pa{1, 2, 3, 4};
    const std::vector<TokenId> pb{5, 6, 7, 8};
    (void)kv.exchange(std::array{KVManager::Request{"A", pa}, KVManager::Request{"B", pb}});
    CHECK(test::prepare_one(kv, "A", 4, std::array<PoolId, 1>{0}));
    CHECK(test::prepare_one(kv, "B", 4, std::array<PoolId, 1>{2}));

    const StepPlan dp0_only{
        .step_id = 1,
        .kind = StepKind::Prefill,
        .items = {{"A", 0, 4, true, {0}}},
        .new_requests = {{"A", pa, 4, {}}},
    };
    const auto exec1 = pipeline.plan_step(dp0_only, kv);
    CHECK(exec1.size() == 2 && exec1[0].rank == 0 && exec1[1].rank == 1);
    CHECK(exec1[0].new_requests.size() == 1 && exec1[0].new_requests[0].slots.size() == 1);
    CHECK(exec1[0].new_requests[0].slots[0].local_pool_id == 0);

    const StepPlan both_dps{
        .step_id = 2,
        .kind = StepKind::Prefill,
        .items = {{"A", 0, 4, true, {0}}, {"B", 0, 4, true, {1}}},
        .new_requests = {{"B", pb, 4, {}}},
    };
    const auto exec2 = pipeline.plan_step(both_dps, kv);
    CHECK(exec2.size() == 4);
    CHECK(exec2[0].cached_requests.size() == 1 && exec2[0].cached_requests[0].request_id == "A");
    CHECK(exec2[2].new_requests.size() == 1 && exec2[2].new_requests[0].request_id == "B" &&
          exec2[2].new_requests[0].slots.size() == 1);

    // 非法 compute_domains（空、越界、重复）均抛异常。
    CHECK(rejects<std::invalid_argument>([&] {
        (void)pipeline.plan_step({.step_id = 3, .kind = StepKind::Decode, .items = {{"A", 0, 4, true, {}}}}, kv);
    }));
    CHECK(rejects<std::out_of_range>([&] {
        (void)pipeline.plan_step({.step_id = 3, .kind = StepKind::Decode, .items = {{"A", 0, 4, true, {2}}}}, kv);
    }));
    CHECK(rejects<std::invalid_argument>([&] {
        (void)pipeline.plan_step({.step_id = 3, .kind = StepKind::Decode, .items = {{"A", 0, 4, true, {0, 0}}}}, kv);
    }));

    // 5b. ep_size=2（EP 锁步）：仅 DP0 有请求时，空闲 DP1（ranks 2,3）必须自动生成 ExecutionKind::Dummy。
    const ParallelTopology topo_ep({.tp_size = 2, .dp_size = 2, .ep_size = 2});
    const auto built_ep = KVPoolBuilder::build(topo_ep, "ep-pipe", specs);
    KVManager kv_ep(built_ep.kv_layout);
    (void)kv_ep.exchange(std::array{KVManager::Request{"A", pa}});
    CHECK(test::prepare_one(kv_ep, "A", 4, std::array<PoolId, 1>{0}));
    std::vector<std::unique_ptr<StepPlanner>> ep_planners;
    ep_planners.push_back(std::make_unique<KvDeltaPlanner>(built_ep.bindings));
    StepPlanPipeline ep_pipeline(topo_ep, std::move(ep_planners));

    const auto exec_ep = ep_pipeline.plan_step(dp0_only, kv_ep);
    CHECK(exec_ep.size() == 4);
    CHECK(exec_ep[0].kind == ExecutionKind::Prefill && exec_ep[1].kind == ExecutionKind::Prefill);
    CHECK(exec_ep[2].kind == ExecutionKind::Dummy && exec_ep[2].new_requests.empty());
    CHECK(exec_ep[3].kind == ExecutionKind::Dummy && exec_ep[3].new_requests.empty());
}

// 验证 KvDeltaPlanner 对 KDA 一次性 Prefill 顺路导出（checkpoint_pos/slot）及 Decode 双槽 COW 轮转（synced_working）的增量同步。
void kda_checkpoint_export_and_working_slot_rotation_deltas() {
    const ParallelTopology topo({.tp_size = 1});
    const std::vector<CacheGroupSpec> groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 4},
    };
    const std::array specs{WorkerSpec{0, 4, groups, {{0, 16, {0}}, {1, 8, {1}}}}};
    const auto built = KVPoolBuilder::build(topo, "kda-delta", specs);
    KVManager kv(built.kv_layout);
    KvDeltaPlanner planner(built.bindings);

    const std::vector<TokenId> prompt{1, 2, 3, 4, 5, 6};
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"R", 0, 6, prompt, {}, true}}).admitted == 1);
    const auto* rkv = kv.find_request("R");
    const auto exp = rkv->groups[1].step_export(0, 6);
    CHECK(exp.checkpoint_pos == 4 && exp.pages.size() == 1);

    // Prefill [0, 6)：首次下发 working_slot + 一次性 checkpoint_pos/slot。
    const auto d0 = planner.diff(0, "R", *rkv, 0, 6);
    CHECK(d0.size() == 2);
    const auto& kda0 = std::get<LinearStateDelta>(d0[1].payload);
    CHECK(kda0.working_slot == rkv->groups[1].slot(0)[0].page_id && !kda0.restore_from && !kda0.clear_restore_from);
    CHECK(kda0.checkpoint_pos == 4 && kda0.checkpoint_slot == exp.pages[0].page_id);

    // 确认 Prefill 后进入 Decode [6, 7) -> [7, 8) -> 跨边界 [8, 9) 触发工作槽轮转。
    kv.confirm("R", prompt);
    std::vector<TokenId> seq = prompt;
    for (std::size_t pos = 6; pos < 8; ++pos) {
        seq.push_back(static_cast<TokenId>(10 + pos));
        CHECK(kv.prepare(std::array{KVManager::StepRequest{"R", pos, pos + 1}}).admitted == 1);
        const auto d_mid = planner.diff(0, "R", *kv.find_request("R"), pos, pos + 1);
        for (const auto& g : d_mid) CHECK(g.local_group_id != 1);  // 稳态 Decode KDA 无差量
        kv.confirm("R", seq);
    }

    const auto old_work = kv.find_request("R")->groups[1].slot(0)[0].page_id;
    seq.push_back(18);
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"R", 8, 9}}).admitted == 1);
    const auto new_work = kv.find_request("R")->groups[1].slot(0)[0].page_id;
    CHECK(new_work != old_work);
    const auto d_rot = planner.diff(0, "R", *kv.find_request("R"), 8, 9);
    const auto it_kda = std::ranges::find_if(d_rot, [](const auto& d) { return d.local_group_id == 1; });
    CHECK(it_kda != d_rot.end());
    const auto& kda_rot = std::get<LinearStateDelta>(it_kda->payload);
    CHECK(kda_rot.working_slot == new_work && kda_rot.restore_from == old_work && !kda_rot.clear_restore_from &&
          kda_rot.checkpoint_pos == 0 && !kda_rot.checkpoint_slot);

    // 双步重叠：尚未 confirm(9)（C++ 仍保活 restore_from 供 GPU 读完）即排下一步 [9, 10) -> 必须立即发 clear_restore_from = true！
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"R", 9, 10}}).admitted == 1);
    CHECK(!kv.find_request("R")->groups[1].restore_from().empty());
    const auto d_clr = planner.diff(0, "R", *kv.find_request("R"), 9, 10);
    const auto it_clr = std::ranges::find_if(d_clr, [](const auto& d) { return d.local_group_id == 1; });
    CHECK(it_clr != d_clr.end());
    const auto& kda_clr = std::get<LinearStateDelta>(it_clr->payload);
    CHECK(!kda_clr.working_slot && !kda_clr.restore_from && kda_clr.clear_restore_from);
    // 确认 [8, 9) 裁剪 restore_from 后，再排 [10, 11) 不应重复发 KDA 差量；
    // 且后续页内稳态步版本号未变时快路径直接返回空差量，跨新页后版本号自增即精准补发新页。
    kv.confirm("R", seq);
    CHECK(kv.find_request("R")->groups[1].restore_from().empty());
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"R", 10, 11}}).admitted == 1);
    for (const auto& d : planner.diff(0, "R", *kv.find_request("R"), 10, 11)) CHECK(d.local_group_id != 1);
    const auto v_steady = kv.find_request("R")->version;
    CHECK(planner.diff(0, "R", *kv.find_request("R"), 11, 12).empty());
    CHECK(kv.find_request("R")->version == v_steady);
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"R", 11, 13}}).admitted == 1);
    CHECK(kv.find_request("R")->version > v_steady);
    const auto d_new_page = planner.diff(0, "R", *kv.find_request("R"), 11, 12);
    CHECK(d_new_page.size() == 1 && d_new_page[0].local_group_id == 0 &&
          std::get<FullSlotDelta>(d_new_page[0].payload).appended_pages.size() == 1);
    CHECK(planner.diff(0, "R", *kv.find_request("R"), 12, 13).empty());
}

}  // namespace

int main() {
    tp_incremental_full_swa_kda_deltas_and_erase();
    pp_extracts_only_stage_local_pools();
    pipeline_runs_prefill_decode_reuse_cleanup_and_dummy();
    custom_planners_compose_before_and_after_kv_delta_planner();
    multi_dp_compute_domains_routing_ep_dummy_and_dram_binding();
    kda_checkpoint_export_and_working_slot_rotation_deltas();
    return 0;
}
