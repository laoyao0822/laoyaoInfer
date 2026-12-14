#include "../scheduler/check.h"
#include "engine/engine.h"
#include "engine/planner/kv_delta_planner.h"
#include "engine/result/step_result_collector.h"
#include "engine/worker_channel/in_process_worker_channel.h"
#include "engine/worker_channel/wire_codec.h"
#include "kv_manager/kv_manager.h"
#include "../kv_manager/kv_test_helper.h"

#include <array>
#include <atomic>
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

std::vector<WorkerSpec> make_tp2_specs() {
    const std::vector<CacheGroupSpec> groups{{.kind = CacheGroupKind::Full}};
    return {
        {0, 4, groups, {{0, 16, {0}}}},
        {1, 4, groups, {{0, 12, {0}}}},
    };
}

// 1. 验证两阶段启动握手（TP=2 取 min=12）、Prefill/Decode 增量派发、Cleanup/Dummy 与幂等停机。
void handshake_builds_kv_layout_and_dispatches_tp_deltas() {
    std::vector<std::vector<ExecutionPlan>> dispatched;
    auto channel = std::make_unique<InProcessWorkerChannel>(
        make_tp2_specs(), [&](std::span<const ExecutionPlan> plans) {
            dispatched.emplace_back(plans.begin(), plans.end());
        });
    auto* ch = channel.get();

    Engine engine(ParallelTopology({.tp_size = 2}), std::move(channel), "tp2-ns");
    CHECK(!engine.started() && engine.healthy() && engine.in_flight_count() == 0);

    const auto layout = engine.start();
    CHECK(engine.started() && layout.page_size == 4 && layout.cache_namespace == "tp2-ns");
    CHECK(layout.pool_sizes == std::vector<std::size_t>{12});
    CHECK(ch->init_plans().size() == 2);
    CHECK(ch->init_plans()[0].pools == (std::vector<LocalPoolAllocation>{{0, 12}}));
    CHECK(ch->init_plans()[1].pools == (std::vector<LocalPoolAllocation>{{0, 12}}));
    CHECK(rejects<std::logic_error>([&] { (void)engine.start(); }));

    KVManager kv(layout);
    const std::vector<TokenId> prompt{1, 2, 3, 4};
    (void)kv.exchange(std::array{KVManager::Request{"A", prompt}});
    CHECK(test::prepare_one(kv, "A", 4));
    const auto p0 = kv.find_request("A")->groups[0].slot(0)[0].page_id;

    // Step 1: Prefill -> new_requests 带全量页 0。
    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"A", 0, 4, true}},
                   .new_requests = {{"A", prompt, 4, {99}}}},
                  kv);
    CHECK(engine.in_flight_count() == 1 && dispatched.size() == 1 && dispatched[0].size() == 2);
    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(dispatched[0][r].kind == ExecutionKind::Prefill && dispatched[0][r].new_requests.size() == 1);
        CHECK(std::get<FullSlotDelta>(dispatched[0][r].new_requests[0].slots[0].payload).appended_pages ==
              std::vector<PageId>{p0});
    }

    ch->push_output({.step_id = 1, .rank = 0, .items = {{"A", 4, {11}, false}}});
    const auto res1 = engine.poll_result();
    CHECK(res1 && res1->step_id == 1 && res1->items.size() == 1 &&
          res1->items[0] == (ItemResult{"A", 4, {11}, false}));
    CHECK(engine.in_flight_count() == 0);

    // Step 2: Decode 跨页 -> cached_requests 只带页 1。
    kv.confirm("A", prompt);
    CHECK(test::prepare_one(kv, "A", 5));
    const auto p1 = kv.find_request("A")->groups[0].slot(1)[0].page_id;
    engine.submit({.step_id = 2, .kind = StepKind::Decode, .items = {{"A", 4, 5, true}}}, kv);
    CHECK(dispatched.size() == 2);
    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(dispatched[1][r].kind == ExecutionKind::Decode && dispatched[1][r].new_requests.empty() &&
              dispatched[1][r].cached_requests.size() == 1);
        CHECK(std::get<FullSlotDelta>(dispatched[1][r].cached_requests[0].slot_deltas[0].payload).appended_pages ==
              std::vector<PageId>{p1});
    }
    ch->push_output({.step_id = 2, .rank = 0, .items = {{"A", 5, {99}, false}}});
    CHECK(engine.poll_result().has_value() && engine.in_flight_count() == 0);

    // Cleanup 与 Dummy 不占在途队列。
    engine.submit_cleanup(3, std::array<std::string, 2>{"B", "A"});
    engine.submit_dummy(4, std::array<std::string, 1>{"C"});
    CHECK(engine.in_flight_count() == 0 && dispatched.size() == 4);
    CHECK(dispatched[2][0].kind == ExecutionKind::Cleanup &&
          dispatched[2][0].finished_request_ids == (std::vector<std::string>{"A", "B"}));
    CHECK(dispatched[3][0].kind == ExecutionKind::Dummy &&
          dispatched[3][0].finished_request_ids == (std::vector<std::string>{"C"}));

    engine.shutdown();
    engine.shutdown();
    CHECK(ch->is_shutdown());
}

// 2. 验证双步重叠 FIFO 保序、步内请求顺序重排与 MTP 多 token / 部分 confirmed_end 规整。
void pipelined_in_flight_ordering_item_reordering_and_mtp() {
    auto channel = std::make_unique<InProcessWorkerChannel>(make_tp2_specs());
    auto* ch = channel.get();

    Engine engine(ParallelTopology({.tp_size = 2}), std::move(channel));
    KVManager kv(engine.start());

    const std::vector<TokenId> pa{1, 2, 3, 4};
    const std::vector<TokenId> pb{5, 6, 7, 8};
    (void)kv.exchange(std::array{KVManager::Request{"A", pa}, KVManager::Request{"B", pb}});
    CHECK(test::prepare_one(kv, "A", 8) && test::prepare_one(kv, "B", 8));

    engine.submit({.step_id = 10,
                   .kind = StepKind::Decode,
                   .items = {{"A", 4, 8, true}, {"B", 4, 6, true}},
                   .new_requests = {{"A", pa, 8, {}}, {"B", pb, 8, {}}}},
                  kv);
    engine.submit({.step_id = 11, .kind = StepKind::Decode, .items = {{"A", 8, 9, true}, {"B", 6, 7, true}}}, kv);
    CHECK(engine.in_flight_count() == 2);

    // step 11 先到，poll_result 应暂存等待 step 10，绝不乱序吐出。
    ch->push_output({.step_id = 11, .rank = 0, .items = {{"A", 9, {301}, false}, {"B", 7, {401}, false}}});
    CHECK(!engine.poll_result().has_value() && engine.in_flight_count() == 2);

    // step 10 后到，且内部顺序为 [B, A]，其中 A 携带 MTP 2 token 与部分确认终点 6 (< 8)。
    ch->push_output({.step_id = 10, .rank = 0, .items = {{"B", 6, {201, 202}, false}, {"A", 6, {101, 102}, false}}});

    const auto r10 = engine.poll_result();
    CHECK(r10 && r10->step_id == 10 && r10->items.size() == 2);
    CHECK(r10->items[0] == (ItemResult{"A", 6, {101, 102}, false}));
    CHECK(r10->items[1] == (ItemResult{"B", 6, {201, 202}, false}));

    const auto r11 = engine.poll_result();
    CHECK(r11 && r11->step_id == 11 && r11->items.size() == 2);
    CHECK(r11->items[0] == (ItemResult{"A", 9, {301}, false}));
    CHECK(r11->items[1] == (ItemResult{"B", 7, {401}, false}));
    CHECK(!engine.poll_result().has_value() && engine.in_flight_count() == 0);
}

// 3. 验证 Worker 崩溃触发唤醒、标记不健康并按 FIFO 排空全部在途步为 failed。
void worker_crash_drains_all_in_flight_steps_as_failed_and_triggers_wakeup() {
    auto channel = std::make_unique<InProcessWorkerChannel>(make_tp2_specs());
    auto* ch = channel.get();

    std::atomic<int> wakeups{0};
    Engine engine(ParallelTopology({.tp_size = 2}), std::move(channel));
    engine.set_wakeup([&] { wakeups.fetch_add(1, std::memory_order_relaxed); });
    KVManager kv(engine.start());

    const std::vector<TokenId> prompt{1, 2, 3, 4};
    (void)kv.exchange(std::array{KVManager::Request{"A", prompt}});
    CHECK(test::prepare_one(kv, "A", 6));

    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"A", 0, 4, true}},
                   .new_requests = {{"A", prompt, 4, {}}}},
                  kv);
    engine.submit({.step_id = 2, .kind = StepKind::Decode, .items = {{"A", 4, 5, true}}}, kv);

    ch->report_error("rank 1 worker exited with signal 9");
    CHECK(wakeups.load(std::memory_order_relaxed) == 1);
    CHECK(!engine.healthy() && engine.error() == "rank 1 worker exited with signal 9");

    // 崩溃后若上层仍补交了已生成的 StepPlan，不抛未捕获异常，而是由 poll_result 统一失败交回。
    engine.submit({.step_id = 3, .kind = StepKind::Decode, .items = {{"A", 5, 6, true}}}, kv);
    CHECK(engine.in_flight_count() == 3);

    for (std::uint64_t expected_step : {1ULL, 2ULL, 3ULL}) {
        const auto res = engine.poll_result();
        CHECK(res && res->step_id == expected_step && res->items.size() == 1 && res->items[0].request_id == "A" &&
              res->items[0].failed);
    }
    CHECK(!engine.poll_result().has_value() && engine.in_flight_count() == 0);
}

// 4. 验证自定义 PlannerFactory 挂载额外 StepPlanner 生效。
void custom_planner_factory_mounts_extra_planner() {
    class DummyRank1Planner final : public StepPlanner {
    public:
        void plan_step(StepPlanDraft& draft) override {
            if (draft.ranks.size() > 1 && !draft.ranks[1].requests.empty()) {
                draft.ranks[1].requests.clear();
                draft.ranks[1].kind = ExecutionKind::Dummy;
            }
        }
    };

    std::vector<ExecutionPlan> last_plans;
    auto channel = std::make_unique<InProcessWorkerChannel>(
        make_tp2_specs(), [&](std::span<const ExecutionPlan> plans) { last_plans.assign(plans.begin(), plans.end()); });

    Engine engine(ParallelTopology({.tp_size = 2}), std::move(channel), "custom",
                  [](const ParallelTopology&, PoolBindingTable bindings) {
                      std::vector<std::unique_ptr<StepPlanner>> planners;
                      planners.push_back(std::make_unique<DummyRank1Planner>());
                      planners.push_back(std::make_unique<KvDeltaPlanner>(std::move(bindings)));
                      return planners;
                  });
    KVManager kv(engine.start());

    const std::vector<TokenId> prompt{9, 8, 7, 6};
    (void)kv.exchange(std::array{KVManager::Request{"X", prompt}});
    CHECK(test::prepare_one(kv, "X", 4));
    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"X", 0, 4, true}},
                   .new_requests = {{"X", prompt, 2, {}}}},
                  kv);
    CHECK(last_plans.size() == 2);
    CHECK(last_plans[0].kind == ExecutionKind::Prefill && last_plans[0].new_requests.size() == 1);
    CHECK(last_plans[1].kind == ExecutionKind::Dummy && last_plans[1].new_requests.empty());
}

// 5. 验证 DP=2×TP=2 多输出域并行回包合并、单域独立推进与 EP 锁步 Dummy。
void multi_dp_parallel_output_aggregation_ep_dummy_and_transfers() {
    const std::vector<CacheGroupSpec> full{{.kind = CacheGroupKind::Full}};
    const std::vector<WorkerSpec> specs{
        {0, 4, full, {{0, 12, {0}, PoolTier::DeviceHBM}, {1, 32, {0}, PoolTier::HostDRAM, true}}},
        {1, 4, full, {{0, 12, {0}, PoolTier::DeviceHBM}, {1, 32, {0}, PoolTier::HostDRAM, true}}},
        {2, 4, full, {{0, 12, {0}, PoolTier::DeviceHBM}, {1, 32, {0}, PoolTier::HostDRAM, true}}},
        {3, 4, full, {{0, 12, {0}, PoolTier::DeviceHBM}, {1, 32, {0}, PoolTier::HostDRAM, true}}},
    };

    std::vector<std::vector<ExecutionPlan>> dispatched;
    auto channel = std::make_unique<InProcessWorkerChannel>(
        specs, [&](std::span<const ExecutionPlan> plans) { dispatched.emplace_back(plans.begin(), plans.end()); });
    auto* ch = channel.get();

    Engine engine(ParallelTopology({.tp_size = 2, .dp_size = 2, .ep_size = 1}), std::move(channel), "dp2-eng");
    KVManager kv(engine.start());

    const std::vector<TokenId> pa{1, 2, 3, 4};
    const std::vector<TokenId> pb{5, 6, 7, 8};
    (void)kv.exchange(std::array{KVManager::Request{"A", pa}, KVManager::Request{"B", pb}});
    CHECK(test::prepare_one(kv, "A", 4, std::array<PoolId, 1>{0}));
    CHECK(test::prepare_one(kv, "B", 4, std::array<PoolId, 1>{2}));

    // Step 1: 双 DP 并发（A 在 DP0, B 在 DP1）-> 两个 output_rank(0, 2) 乱序回包均到达后合并为 1 份有序 StepResult。
    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"A", 0, 4, true, {0}}, {"B", 0, 4, true, {1}}},
                   .new_requests = {{"A", pa, 4, {}}, {"B", pb, 4, {}}}},
                  kv);
    CHECK(dispatched.back().size() == 4 && engine.in_flight_count() == 1);

    ch->push_output({.step_id = 1,
                     .rank = 2,
                     .items = {{"B", 4, {202}, false}}});
    CHECK(!engine.poll_result().has_value());  // 还在等 DP0 (rank 0)

    ch->push_output({.step_id = 1,
                     .rank = 0,
                     .items = {{"A", 4, {101}, false}}});
    const auto r1 = engine.poll_result();
    CHECK(r1 && r1->step_id == 1 && r1->items.size() == 2);
    CHECK(r1->items[0] == (ItemResult{"A", 4, {101}, false}));
    CHECK(r1->items[1] == (ItemResult{"B", 4, {202}, false}));
    CHECK(r1->completed_transfers.empty());

    // Step 2: 仅 DP1 运行 Decode -> 仅下发 ranks 2, 3，仅 rank 2 回包即完成。
    kv.confirm("B", pb);
    CHECK(test::prepare_one(kv, "B", 5, std::array<PoolId, 1>{2}));
    engine.submit({.step_id = 2, .kind = StepKind::Decode, .items = {{"B", 4, 5, true, {1}}}}, kv);
    CHECK(dispatched.back().size() == 2 && dispatched.back()[0].rank == 2 && dispatched.back()[1].rank == 3);
    ch->push_output({.step_id = 2, .rank = 2, .items = {{"B", 5, {203}, false}}});
    const auto r2 = engine.poll_result();
    CHECK(r2 && r2->step_id == 2 && r2->items.size() == 1 && r2->items[0] == (ItemResult{"B", 5, {203}, false}));

    // EP 锁步模式（ep_size=4）：校验 ep_group_of 与非法 EP 拓扑拒绝；仅 DP0 有请求时 DP1 下发 Dummy 且 ep_padded_tokens 对齐。
    {
        const ParallelTopology t4({.tp_size = 2, .dp_size = 2, .ep_size = 4});
        CHECK(t4.ep_group_of(0) == (std::vector<std::size_t>{0, 1, 2, 3}));
        CHECK(t4.ep_group_of(3) == (std::vector<std::size_t>{0, 1, 2, 3}));
        const ParallelTopology t2({.tp_size = 2, .dp_size = 2, .ep_size = 2});
        CHECK(t2.ep_group_of(1) == (std::vector<std::size_t>{0, 1}));
        CHECK(t2.ep_group_of(2) == (std::vector<std::size_t>{2, 3}));
        bool bad_ep = false;
        try {
            (void)ParallelTopology({.tp_size = 4, .dp_size = 1, .ep_size = 2});
        } catch (const std::invalid_argument&) {
            bad_ep = true;
        }
        CHECK(bad_ep);
    }
    std::vector<ExecutionPlan> ep_dispatched;
    auto ep_ch_uptr = std::make_unique<InProcessWorkerChannel>(
        specs, [&](std::span<const ExecutionPlan> plans) { ep_dispatched.assign(plans.begin(), plans.end()); });
    auto* ep_ch = ep_ch_uptr.get();
    Engine ep_engine(ParallelTopology({.tp_size = 2, .dp_size = 2, .ep_size = 4}), std::move(ep_ch_uptr), "ep-eng");
    KVManager kv_ep(ep_engine.start());
    (void)kv_ep.exchange(std::array{KVManager::Request{"A", pa}});
    CHECK(test::prepare_one(kv_ep, "A", 4, std::array<PoolId, 1>{0}));
    ep_engine.submit({.step_id = 1,
                      .kind = StepKind::Prefill,
                      .items = {{"A", 0, 4, true, {0}}},
                      .new_requests = {{"A", pa, 4, {}}}},
                     kv_ep);
    CHECK(ep_dispatched.size() == 4 && ep_dispatched[2].kind == ExecutionKind::Dummy &&
          ep_dispatched[3].kind == ExecutionKind::Dummy);
    for (const auto& p : ep_dispatched) CHECK(p.ep_meta == (EpStepMeta{2, false}));
    ep_ch->push_output({.step_id = 1, .rank = 0, .items = {{"A", 4, {77}, false}}});
    const auto rep = ep_engine.poll_result();
    CHECK(rep && rep->step_id == 1 && rep->items.size() == 1 && rep->items[0] == (ItemResult{"A", 4, {77}, false}));
}

// 6. 独立单测 StepResultCollector：协议异常（非 output_rank、多余域回包、重复 request_id、越界 confirmed_end）检测与排空。
void step_result_collector_protocol_validation_and_draining() {
    const ParallelTopology topo({.tp_size = 2, .dp_size = 2});

    // 6a. 非 output_rank 回包应立刻记录协议错误并排空在途步为 failed。
    {
        StepResultCollector collector(topo);
        const StepPlan plan{.step_id = 1, .kind = StepKind::Prefill, .items = {{"A", 0, 4, true, {0}}}};
        const std::array<ExecutionPlan, 1> dispatched{{{.step_id = 1, .rank = 0, .kind = ExecutionKind::Prefill}}};
        collector.track_step(plan, dispatched);
        collector.push_output({.step_id = 1, .rank = 1, .items = {{"A", 4, {1}, false}}});
        CHECK(collector.protocol_error().has_value());
        const auto res = collector.try_pop_result();
        CHECK(res && res->step_id == 1 && res->items.size() == 1 && res->items[0].failed);
        CHECK(collector.in_flight_count() == 0);
    }

    // 6b. 未参与该步的多余 output_rank 回包应记录协议错误。
    {
        StepResultCollector collector(topo);
        const StepPlan plan{.step_id = 2, .kind = StepKind::Decode, .items = {{"A", 4, 5, true, {0}}}};
        const std::array<ExecutionPlan, 1> dispatched{{{.step_id = 2, .rank = 0, .kind = ExecutionKind::Decode}}};
        collector.track_step(plan, dispatched);
        collector.push_output({.step_id = 2, .rank = 2, .items = {}});  // DP1 未参与本步
        collector.push_output({.step_id = 2, .rank = 0, .items = {{"A", 5, {9}, false}}});
        const auto res = collector.try_pop_result();
        CHECK(res && res->items.size() == 1 && res->items[0].failed);
        CHECK(collector.protocol_error().has_value());
    }

    // 6c. confirmed_end > scheduled_end 越界确认应标该项失败并记录协议错误；重复 request_id 整步失败。
    {
        StepResultCollector collector(topo);
        const StepPlan plan{.step_id = 3, .kind = StepKind::Prefill, .items = {{"A", 0, 4, true, {0}}}};
        const std::array<ExecutionPlan, 1> dispatched{{{.step_id = 3, .rank = 0, .kind = ExecutionKind::Prefill}}};
        collector.track_step(plan, dispatched);
        collector.push_output({.step_id = 3, .rank = 0, .items = {{"A", 5, {1}, false}}});  // 5 > 4
        const auto res = collector.try_pop_result();
        CHECK(res && res->items.size() == 1 && res->items[0].failed && collector.protocol_error().has_value());
    }
    {
        StepResultCollector collector(topo);
        const StepPlan plan{.step_id = 4, .kind = StepKind::Prefill, .items = {{"A", 0, 4, true, {0}}}};
        const std::array<ExecutionPlan, 1> dispatched{{{.step_id = 4, .rank = 0, .kind = ExecutionKind::Prefill}}};
        collector.track_step(plan, dispatched);
        collector.push_output({.step_id = 4, .rank = 0, .items = {{"A", 4, {1}, false}, {"A", 4, {2}, false}}});
        const auto res = collector.try_pop_result();
        CHECK(res && res->items.size() == 1 && res->items[0].failed && collector.protocol_error().has_value());
    }
}

void multimodal_prefix_hit_clipping_and_wire_codec_roundtrip() {
    std::vector<std::vector<ExecutionPlan>> dispatched;
    const std::vector<WorkerSpec> specs{{0, 4, {{.kind = CacheGroupKind::Full}}, {{0, 16, {0}}}}};
    auto channel = std::make_unique<InProcessWorkerChannel>(
        specs, [&](std::span<const ExecutionPlan> plans) { dispatched.emplace_back(plans.begin(), plans.end()); });
    Engine engine(ParallelTopology({.tp_size = 1, .dp_size = 1}), std::move(channel), "mm-eng");
    const auto layout = engine.start();
    KVManager kv(layout);
    const std::vector<TokenId> prompt(16, 100);

    BlockHash h1{};
    h1.fill(0x11);
    BlockHash h2{};
    h2.fill(0x22);
    const MultimodalItem img1{.span = {h1, 0, 4}, .payload = "img1-bytes"};
    const MultimodalItem img2{.span = {h2, 6, 4}, .payload = "img2-bytes"};
    const std::vector<MultimodalSpan> spans = {img1.span, img2.span};

    // Prefill 从 begin=4 开始（img1 [0, 4) 已被前缀命中，img2 [6, 10) 未命中）：仅保留 img2。
    const KVManager::StepRequest sr{"mm-req", 4, 16, prompt, {}, true, spans};
    CHECK(kv.prepare({&sr, 1}).admitted == 1);
    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"mm-req", 4, 16, true, {0}}},
                   .new_requests = {{"mm-req", prompt, 4, {}, std::nullopt, {}, {img1, img2}}}},
                  kv);
    CHECK(dispatched.size() == 1 && dispatched[0].size() == 1 && dispatched[0][0].new_requests.size() == 1);
    CHECK(dispatched[0][0].new_requests[0].multimodal_items.size() == 1);
    CHECK(dispatched[0][0].new_requests[0].multimodal_items[0] == img2);

    // wire_codec 往返编码保持 MultimodalItem 字节全等。
    const auto frame = wire::encode_execution_plan(dispatched[0][0]);
    const auto decoded = wire::decode_execution_plan(std::span(frame).subspan(wire::kFrameHeaderBytes));
    CHECK(decoded == dispatched[0][0]);

    // Decode 首步永不下发 multimodal_items。
    const KVManager::StepRequest sr_dec{"mm-dec", 16, 17, prompt, {}, false, spans};
    CHECK(kv.prepare({&sr_dec, 1}).admitted == 1);
    engine.submit({.step_id = 2,
                   .kind = StepKind::Decode,
                   .items = {{"mm-dec", 16, 17, true, {0}}},
                   .new_requests = {{"mm-dec", prompt, 4, {}, 7, {}, {img1, img2}}}},
                  kv);
    CHECK(dispatched.size() == 2 && dispatched[1][0].new_requests.size() == 1);
    CHECK(dispatched[1][0].new_requests[0].multimodal_items.empty());
}

}  // namespace

int main() {
    handshake_builds_kv_layout_and_dispatches_tp_deltas();
    pipelined_in_flight_ordering_item_reordering_and_mtp();
    worker_crash_drains_all_in_flight_steps_as_failed_and_triggers_wakeup();
    custom_planner_factory_mounts_extra_planner();
    multi_dp_parallel_output_aggregation_ep_dummy_and_transfers();
    step_result_collector_protocol_validation_and_draining();
    multimodal_prefix_hit_clipping_and_wire_codec_roundtrip();
    return 0;
}
