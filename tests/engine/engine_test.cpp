#include "../scheduler/check.h"
#include "engine/engine.h"
#include "engine/planner/kv_delta_planner.h"
#include "engine/worker_channel/in_process_worker_channel.h"
#include "kv_manager/kv_manager.h"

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
    CHECK(kv.prepare("A", 4));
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
    CHECK(kv.prepare("A", 5));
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
    CHECK(kv.prepare("A", 8) && kv.prepare("B", 8));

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
    CHECK(kv.prepare("A", 6));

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
    CHECK(kv.prepare("X", 4));
    engine.submit({.step_id = 1,
                   .kind = StepKind::Prefill,
                   .items = {{"X", 0, 4, true}},
                   .new_requests = {{"X", prompt, 2, {}}}},
                  kv);
    CHECK(last_plans.size() == 2);
    CHECK(last_plans[0].kind == ExecutionKind::Prefill && last_plans[0].new_requests.size() == 1);
    CHECK(last_plans[1].kind == ExecutionKind::Dummy && last_plans[1].new_requests.empty());
}

}  // namespace

int main() {
    handshake_builds_kv_layout_and_dispatches_tp_deltas();
    pipelined_in_flight_ordering_item_reordering_and_mtp();
    worker_crash_drains_all_in_flight_steps_as_failed_and_triggers_wakeup();
    custom_planner_factory_mounts_extra_planner();
    return 0;
}
