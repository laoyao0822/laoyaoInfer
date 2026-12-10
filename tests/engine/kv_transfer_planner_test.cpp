#include "../scheduler/check.h"
#include "engine/engine.h"
#include "engine/planner/kv_delta_planner.h"
#include "engine/planner/kv_transfer_planner.h"
#include "engine/planner/step_plan_pipeline.h"
#include "engine/topology/kv_pool_builder.h"
#include "engine/worker_channel/in_process_worker_channel.h"
#include "kv_manager/kv_lease/migration_lease.h"
#include "kv_manager/kv_manager.h"
#include "monitor/instance_monitor.h"
#include "scheduler/request/request_io/request_io.h"
#include "scheduler/scheduler.h"

#include <array>
#include <cstdint>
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

// 1. 验证 StepPlanPipeline 构造期按 PlannerPhase 自动 stable_sort（同 Phase 保持注册顺序）。
void pipeline_sorts_planners_by_phase_stably() {
    struct RecordingPlanner final : StepPlanner {
        RecordingPlanner(PlannerPhase p, std::string name, std::vector<std::string>& log)
            : phase_(p), name_(std::move(name)), log_(log) {}
        PlannerPhase phase() const override { return phase_; }
        void plan_step(StepPlanDraft&) override { log_.push_back(name_); }

        PlannerPhase phase_;
        std::string name_;
        std::vector<std::string>& log_;
    };

    std::vector<std::string> log;
    std::vector<std::unique_ptr<StepPlanner>> planners;
    planners.push_back(std::make_unique<RecordingPlanner>(PlannerPhase::ExecutionMeta, "meta-1", log));
    planners.push_back(std::make_unique<RecordingPlanner>(PlannerPhase::Resource, "res-1", log));
    planners.push_back(std::make_unique<RecordingPlanner>(PlannerPhase::Topology, "topo-1", log));
    planners.push_back(std::make_unique<RecordingPlanner>(PlannerPhase::Resource, "res-2", log));
    planners.push_back(std::make_unique<RecordingPlanner>(PlannerPhase::ExecutionMeta, "meta-2", log));
    planners.push_back(std::make_unique<RecordingPlanner>(PlannerPhase::Topology, "topo-2", log));

    ParallelTopology topo({.tp_size = 1});
    StepPlanPipeline pipeline(topo, std::move(planners));

    KVLayout layout{.page_size = 4, .cache_namespace = "phase", .groups = {CacheGroup::full()}};
    KVManager kv(layout);
    (void)pipeline.plan_step({.step_id = 1, .kind = StepKind::Prefill, .items = {{"r1", 0, 4, true, {0}}}}, kv);
    CHECK(log == (std::vector<std::string>{"topo-1", "topo-2", "res-1", "res-2", "meta-1", "meta-2"}));
}

// 2. 验证 KvTransferPlanner 的多 DP 过滤、tp_shared 单写者、tp_shared=false 全 TP 分片搬运、多源折叠与零匹配报错。
void transfer_planner_filters_by_dp_and_tp_shared() {
    // 2a. DP=2 × TP=2，共享 DRAM tp_shared=true：DP0 仅 rank 0 写，DP1 仅 rank 2 写。
    {
        const ParallelTopology topo({.tp_size = 2, .dp_size = 2, .ep_size = 2});
        const std::vector<CacheGroupSpec> groups{{.kind = CacheGroupKind::Full}};
        std::vector<WorkerSpec> specs;
        for (std::size_t r = 0; r < 4; ++r) {
            specs.push_back({r, 4, groups, {{0, 8, {0}, PoolTier::DeviceHBM, false}, {1, 16, {0}, PoolTier::HostDRAM, true}}});
        }
        auto built = KVPoolBuilder::build(topo, "xfer-dp2", specs);
        WatermarkConfig wm{.hbm_high_watermark = 0.50, .hbm_low_watermark = 0.25, .max_demote_per_step = 4};
        built.kv_layout.policy_factory = [wm] { return make_watermark_lru_policy(wm); };
        KVManager kv(built.kv_layout);

        // 填充 DP0 (pool 0) 6 页 (> 50%)，DP1 (pool 2) 6 页 (> 50%)，释放使全部页变为可降级冷页。
        const auto p0 = make_tokens(1, 24);
        const auto p1 = make_tokens(100, 24);
        (void)kv.exchange(std::array{KVManager::Request{"a", p0}, KVManager::Request{"b", p1}});
        CHECK(kv.prepare(std::array{KVManager::StepRequest{"a", 0, 24}}, std::array<PoolId, 1>{0}).admitted == 1);
        CHECK(kv.prepare(std::array{KVManager::StepRequest{"b", 0, 24}}, std::array<PoolId, 1>{2}).admitted == 1);
        kv.confirm("a", p0);
        kv.confirm("b", p1);

        const auto batch = kv.exchange({}, {}, std::array<std::string, 2>{"a", "b"}, {}, /*plan_watermark=*/true);
        // 每个 DP 域各需要从 6 降到 2（受 max_demote_per_step=4 限制，首批 4 条属于 pool 0）。
        CHECK(batch.migrations.size() == 4);

        std::vector<std::unique_ptr<StepPlanner>> planners;
        planners.push_back(std::make_unique<KvTransferPlanner>(built.bindings));
        StepPlanPipeline pipeline(topo, std::move(planners));

        const auto plans = pipeline.plan_step({.step_id = 1, .migrations = batch.migrations}, kv);
        // 仅 rank 0 持有 pool 0 + pool 1 且 tp_rank == 0 -> 仅下发给 rank 0（Cleanup 步，无无效 Dummy）。
        CHECK(plans.size() == 1);
        CHECK(plans[0].rank == 0 && plans[0].kind == ExecutionKind::Cleanup);
        CHECK(plans[0].transfers.size() == 4);
        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(plans[0].transfers[i].transfer_id == batch.migrations[i]->migration_id());
            CHECK(plans[0].transfers[i].src_local_pool_id == 0);
            CHECK(plans[0].transfers[i].dst_local_pool_id == 1);
            CHECK(plans[0].transfers[i].src_page_id == batch.migrations[i]->src_pages()[0].page_id);
            CHECK(plans[0].transfers[i].dst_page_id == batch.migrations[i]->dst_pages()[0].page_id);
        }

        // 结算 DP0 的 4 条后再次触发水位，应轮到 DP1 (pool 2) -> 仅下发给 rank 2。
        std::vector<KVManager::MigrationCompletion> done;
        for (const auto& lease : batch.migrations) done.push_back({lease, true});
        const auto batch2 = kv.exchange({}, {}, {}, done, /*plan_watermark=*/true);
        CHECK(batch2.migrations.size() == 4);
        const auto plans2 = pipeline.plan_step({.step_id = 2, .migrations = batch2.migrations}, kv);
        CHECK(plans2.size() == 1 && plans2[0].rank == 2 && plans2[0].transfers.size() == 4);
    }

    // 2b. TP=2 且 DRAM tp_shared=false：两个 TP rank 均收到分片搬运指令。
    {
        const ParallelTopology topo({.tp_size = 2});
        const std::vector<CacheGroupSpec> groups{{.kind = CacheGroupKind::Full}};
        const std::vector<WorkerSpec> specs{
            {0, 4, groups, {{0, 6, {0}, PoolTier::DeviceHBM, false}, {1, 12, {0}, PoolTier::HostDRAM, false}}},
            {1, 4, groups, {{0, 6, {0}, PoolTier::DeviceHBM, false}, {1, 12, {0}, PoolTier::HostDRAM, false}}},
        };
        auto built = KVPoolBuilder::build(topo, "xfer-tp-sharded", specs);
        WatermarkConfig wm{.hbm_high_watermark = 0.50, .hbm_low_watermark = 0.25, .max_demote_per_step = 2};
        built.kv_layout.policy_factory = [wm] { return make_watermark_lru_policy(wm); };
        KVManager kv(built.kv_layout);

        const auto p = make_tokens(1, 16);
        (void)kv.exchange(std::array{KVManager::Request{"r", p}});
        CHECK(kv.prepare(std::array{KVManager::StepRequest{"r", 0, 16}}).admitted == 1);
        kv.confirm("r", p);
        const auto batch = kv.exchange({}, {}, std::array<std::string, 1>{"r"}, {}, /*plan_watermark=*/true);
        CHECK(batch.migrations.size() == 2);

        std::vector<std::unique_ptr<StepPlanner>> planners;
        planners.push_back(std::make_unique<KvTransferPlanner>(built.bindings));
        StepPlanPipeline pipeline(topo, std::move(planners));

        const auto plans = pipeline.plan_step({.step_id = 1, .migrations = batch.migrations}, kv);
        CHECK(plans.size() == 2);
        CHECK(plans[0].rank == 0 && plans[0].transfers.size() == 2);
        CHECK(plans[1].rank == 1 && plans[1].transfers.size() == 2);
        CHECK(plans[0].transfers == plans[1].transfers);
    }

    // 2c. 多源 HBM 折叠到单个 tp_shared=true DRAM 页（src_pages.size()=2 > dst_pages.size()=1）与零匹配 fail-fast。
    {
        // 手动构造 2 个 HBM 池 (pool 0, pool 1) 均指向同一个共享 DRAM 池 (pool 2, tp_shared=true)。
        WatermarkConfig wm{.hbm_high_watermark = 0.50, .hbm_low_watermark = 0.25, .max_demote_per_step = 2};
        KVLayout layout{
            .page_size = 4,
            .cache_namespace = "multi-src",
            .groups = {CacheGroup::full()},
            .policy_factory = [wm] { return make_watermark_lru_policy(wm); },
            .pool_sizes = {4, 4, 8},
            .group_pools = {{0, 1, 2}},
            .pool_metas = {
                {PoolTier::DeviceHBM, 0, PoolId{2}, false},
                {PoolTier::DeviceHBM, 0, PoolId{2}, false},
                {PoolTier::HostDRAM, 0, std::nullopt, true},
            },
        };
        KVManager kv(layout);
        const auto p = make_tokens(1, 12);
        (void)kv.exchange(std::array{KVManager::Request{"m", p}});
        CHECK(kv.prepare(std::array{KVManager::StepRequest{"m", 0, 12}}, std::array<PoolId, 2>{0, 1}).admitted == 1);
        kv.confirm("m", p);
        const auto batch = kv.exchange({}, {}, std::array<std::string, 1>{"m"}, {}, /*plan_watermark=*/true);
        CHECK(batch.migrations.size() == 2);
        CHECK(batch.migrations[0]->src_pages().size() == 2 && batch.migrations[0]->dst_pages().size() == 1);

        const ParallelTopology topo({.tp_size = 1});
        PoolBindingTable bindings{.by_rank = {{
            {0, 0, 0, 10, CacheGroupKind::Full, PoolTier::DeviceHBM},
            {0, 2, 0, 20, CacheGroupKind::Full, PoolTier::HostDRAM},
        }}};
        std::vector<std::unique_ptr<StepPlanner>> planners;
        planners.push_back(std::make_unique<KvTransferPlanner>(bindings));
        StepPlanPipeline pipeline(topo, std::move(planners));
        const auto plans = pipeline.plan_step({.step_id = 1, .migrations = batch.migrations}, kv);
        CHECK(plans.size() == 1 && plans[0].transfers.size() == 2);
        CHECK(plans[0].transfers[0].src_local_pool_id == 10 && plans[0].transfers[0].dst_local_pool_id == 20);

        // 零匹配 fail-fast：绑定表不包含共享 DRAM 池 -> 必须立即抛 logic_error。
        PoolBindingTable broken{.by_rank = {{{0, 0, 0, 10, CacheGroupKind::Full, PoolTier::DeviceHBM}}}};
        std::vector<std::unique_ptr<StepPlanner>> broken_planners;
        broken_planners.push_back(std::make_unique<KvTransferPlanner>(broken));
        StepPlanPipeline broken_pipeline(topo, std::move(broken_planners));
        CHECK(rejects<std::logic_error>(
            [&] { (void)broken_pipeline.plan_step({.step_id = 2, .migrations = batch.migrations}, kv); }));
    }
}

// 3. 验证 Scheduler + InFlightSteps + Engine 全闭环：限流多步空闲降级（7 -> 5 -> 3，零过冲）与指标观测。
void scheduler_engine_watermark_idle_draining_closed_loop() {
    const ParallelTopology topo({.tp_size = 2});
    const std::vector<CacheGroupSpec> groups{{.kind = CacheGroupKind::Full}};
    const std::vector<WorkerSpec> specs{
        {0, 4, groups, {{0, 8, {0}, PoolTier::DeviceHBM, false}, {1, 16, {0}, PoolTier::HostDRAM, true}}},
        {1, 4, groups, {{0, 8, {0}, PoolTier::DeviceHBM, false}, {1, 16, {0}, PoolTier::HostDRAM, true}}},
    };

    std::vector<std::vector<ExecutionPlan>> dispatched;
    auto ch_ptr = std::make_unique<InProcessWorkerChannel>(specs);
    auto* ch = ch_ptr.get();
    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        dispatched.emplace_back(plans.begin(), plans.end());
        for (const auto& p : plans) {
            if (p.rank != 0) {
                CHECK(p.transfers.empty());  // tp_shared=true 单写者：rank 1 永不收搬运指令。
                continue;
            }
            if (p.kind == ExecutionKind::Cleanup && p.transfers.empty()) continue;
            WorkerOutput out{.step_id = p.step_id, .rank = p.rank};
            for (const auto& req : p.new_requests) out.items.push_back({req.request_id, req.end, {42}, false});
            for (const auto& req : p.cached_requests) out.items.push_back({req.request_id, req.end, {42}, false});
            for (const auto& x : p.transfers) out.completed_transfers.push_back({x.transfer_id, true});
            ch->push_output(std::move(out));
        }
    });

    InstanceMonitor monitor(1, true);
    Engine engine(topo, std::move(ch_ptr), "wm-idle", {}, &monitor);
    auto layout = engine.start();
    WatermarkConfig wm{.hbm_high_watermark = 0.50, .hbm_low_watermark = 0.25, .max_demote_per_step = 2};
    layout.policy_factory = [wm] { return make_watermark_lru_policy(wm); };
    KVManager kv(std::move(layout), &monitor);

    RequestIO io;
    SchedulerArgs sargs{.max_in_flight_steps = 2};
    Scheduler scheduler(io, sargs, InstanceRole::Prefill, &kv, &monitor, 1, /*enable_watermark=*/true);

    // 提交 28-token 请求（7 页 / 8 页 = 87.5% > 50%）。
    CHECK(io.try_submit(GatewayRequest{"r1", make_tokens(1, 28), 4, {}}));
    const auto p1 = scheduler.step();
    CHECK(p1 && p1->items.size() == 1 && p1->migrations.empty());
    engine.submit(*p1, kv);
    const auto r1 = engine.poll_result();
    CHECK(r1.has_value());
    scheduler.apply_result(*r1);
    CHECK(kv.capacities()[0].used() == 7 && kv.capacities()[1].used() == 0);

    // 下一轮：r1 退场解 pin -> 水位触发首批 2 页降级（受 max_demote_per_step=2 限流），生成纯搬运 StepPlan。
    const auto p2 = scheduler.step();
    CHECK(p2 && p2->items.empty() && p2->migrations.size() == 2);
    CHECK(p2->finished_request_ids == (std::vector<std::string>{"r1"}));
    CHECK(scheduler.in_flight_migration_count() == 2);
    // 在途搬运未回报前再次调用 step() 不得重复颁发新租约（防止过冲低水位）。
    CHECK(!scheduler.step().has_value());

    engine.submit(*p2, kv);
    const auto r2 = engine.poll_result();
    CHECK(r2 && r2->items.empty() && r2->completed_transfers.size() == 2);
    scheduler.apply_result(*r2);
    // apply_result() 当场结算首批：HBM 7 -> 5，DRAM 2 已提交，在途搬运归零。
    CHECK(scheduler.in_flight_migration_count() == 0);
    CHECK(kv.capacities()[0].used() == 5 && kv.capacities()[1].used() == 2);

    // 下一轮 step() 检测到 HBM 5/8 仍 > 50%，自动颁发第 2 批 2 页降级（DRAM = 2 已提交 + 2 在途预占 = 4）。
    const auto p3 = scheduler.step();
    CHECK(p3 && p3->items.empty() && p3->migrations.size() == 2);
    CHECK(kv.capacities()[0].used() == 5 && kv.capacities()[1].used() == 4);

    engine.submit(*p3, kv);
    const auto r3 = engine.poll_result();
    CHECK(r3 && r3->completed_transfers.size() == 2);
    scheduler.apply_result(*r3);
    // apply_result() 当场结算第 2 批：HBM 5 -> 3 <= 50%，DRAM = 4，后续不再发新搬运步。
    CHECK(kv.capacities()[0].used() == 3 && kv.capacities()[1].used() == 4);
    CHECK(!scheduler.step().has_value());
    monitor.publish();
    CHECK(monitor.metrics_snapshot()->watermark_demote_pages_total == 4);
}

// 4. 验证异常/冲突场景安全回滚：Worker 失败回执、搬运中途热点命中冲突、以及 Worker 崩溃排空。
void watermark_migration_rollback_on_failure_conflict_and_crash() {
    const ParallelTopology topo({.tp_size = 1});
    const std::vector<CacheGroupSpec> groups{{.kind = CacheGroupKind::Full}};
    const std::vector<WorkerSpec> specs{
        {0, 4, groups, {{0, 8, {0}, PoolTier::DeviceHBM, false}, {1, 16, {0}, PoolTier::HostDRAM, true}}},
    };

    enum class Mode { ComputeOk, TransferFail, TransferOk, DropTransfer } mode = Mode::ComputeOk;
    auto ch_ptr = std::make_unique<InProcessWorkerChannel>(specs);
    auto* ch = ch_ptr.get();
    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        for (const auto& p : plans) {
            if (mode == Mode::DropTransfer && !p.transfers.empty()) return;  // 模拟在途崩溃前未回包。
            WorkerOutput out{.step_id = p.step_id, .rank = p.rank};
            for (const auto& req : p.new_requests) out.items.push_back({req.request_id, req.end, {42}, false});
            for (const auto& x : p.transfers) {
                out.completed_transfers.push_back({x.transfer_id, mode != Mode::TransferFail});
            }
            if (!out.items.empty() || !out.completed_transfers.empty()) ch->push_output(std::move(out));
        }
    });

    InstanceMonitor monitor(1, true);
    Engine engine(topo, std::move(ch_ptr), "wm-rollback", {}, &monitor);
    auto layout = engine.start();
    WatermarkConfig wm{.hbm_high_watermark = 0.50, .hbm_low_watermark = 0.25, .max_demote_per_step = 2};
    layout.policy_factory = [wm] { return make_watermark_lru_policy(wm); };
    KVManager kv(std::move(layout), &monitor);

    {
        RequestIO io;
        Scheduler scheduler(io, {.max_in_flight_steps = 2}, InstanceRole::Prefill, &kv, &monitor, 1, true);

        // 预热 6 页进 HBM (75% > 50%)。
        const auto prompt = make_tokens(1, 24);
        CHECK(io.try_submit(GatewayRequest{"seed", prompt, 4, {}}));
        const auto s1 = scheduler.step();
        CHECK(s1.has_value());
        engine.submit(*s1, kv);
        scheduler.apply_result(*engine.poll_result());
        CHECK(kv.capacities()[0].used() == 6 && kv.capacities()[1].used() == 0);

        // 4a. Worker 返回 TransferResult{id, false} -> apply_result() 当场回滚 DRAM 预领页，HBM 保持 6 页，demote 指标为 0。
        mode = Mode::TransferFail;
        const auto m1 = scheduler.step();
        CHECK(m1 && m1->items.empty() && m1->migrations.size() == 2);
        CHECK(kv.capacities()[1].used() == 2);  // 在途期间预占 2 页 DRAM。
        engine.submit(*m1, kv);
        scheduler.apply_result(*engine.poll_result());
        CHECK(kv.capacities()[0].used() == 6 && kv.capacities()[1].used() == 0);

        // 4b. 新发 2 页迁址 m2；在途期间新请求 "hot" 命中同前缀变热 -> 即使回执 ok 也当场拒绝迁址并退回 DRAM。
        mode = Mode::TransferOk;
        const auto m2 = scheduler.step();
        CHECK(m2 && m2->migrations.size() == 2);
        CHECK(kv.capacities()[0].used() == 6 && kv.capacities()[1].used() == 2);

        CHECK(io.try_submit(GatewayRequest{"hot", prompt, 4, {}}));
        const auto hot_step = scheduler.step();
        CHECK(hot_step && hot_step->items.size() == 1 && hot_step->migrations.empty());

        // 先按 FIFO 顺序完成 m2（回执 ok，但 "hot" 仍持有 pin -> relocate 拒绝并立即退回 DRAM），再完成 hot_step。
        engine.submit(*m2, kv);
        scheduler.apply_result(*engine.poll_result());
        CHECK(kv.capacities()[0].used() == 6 && kv.capacities()[1].used() == 0);
        monitor.publish();
        CHECK(monitor.metrics_snapshot()->watermark_demote_pages_total == 0);

        engine.submit(*hot_step, kv);
        scheduler.apply_result(*engine.poll_result());

        // 4c. 释放 "hot" 后触发新一轮降级 m3，模拟 Worker 崩溃排空失败回执 -> 当场回滚 DRAM。
        mode = Mode::DropTransfer;
        const auto m3 = scheduler.step();
        CHECK(m3 && m3->items.empty() && m3->migrations.size() == 2);
        CHECK(kv.capacities()[1].used() == 2);

        engine.submit(*m3, kv);
        ch->report_error("simulated worker crash during D2H");
        const auto crash_res = engine.poll_result();
        CHECK(crash_res && crash_res->completed_transfers.size() == 2);
        CHECK(!crash_res->completed_transfers[0].success && !crash_res->completed_transfers[1].success);
        scheduler.apply_result(*crash_res);
        CHECK(kv.capacities()[0].used() == 6 && kv.capacities()[1].used() == 0);

        // 4d. 再发起一轮 m4 不做任何结算直接离开作用域销毁 Scheduler/InFlightSteps，验证 RAII 自动回滚。
        const auto m4 = scheduler.step();
        CHECK(m4 && m4->migrations.size() == 2 && kv.capacities()[1].used() == 2);
    }
    CHECK(kv.capacities()[0].used() == 6 && kv.capacities()[1].used() == 0);
    monitor.publish();
    CHECK(monitor.metrics_snapshot()->watermark_demote_pages_total == 0);
}

// 5. 端到端跨 DP 域 Demote -> Promote 闭环（DP=2×TP=2, tp_shared=true）：
//    DP0 预热 2 页 -> 水位 Demote（仅 tp_rank=0 rank 0 收 D2H）-> 同前缀路由到 DP1 ->
//    DP1 全部 TP rank (2, 3) 均收到 H2D Promote + 同一步仅算尾块 -> 结算切回 DP1 HBM、后续直接 L1 命中。
void scheduler_engine_cross_dp_demote_to_promote_closed_loop() {
    ParallelTopology topo({.tp_size = 2, .dp_size = 2, .ep_size = 2});
    const std::vector<CacheGroupSpec> groups{{CacheGroupKind::Full}};
    std::vector<WorkerSpec> specs;
    for (std::size_t r = 0; r < 4; ++r) {
        specs.push_back({r, 4, groups, {{0, 4, {0}, PoolTier::DeviceHBM, false}, {1, 8, {0}, PoolTier::HostDRAM, true}}});
    }

    std::vector<std::vector<KVTransferOp>> captured(4);
    auto ch_ptr = std::make_unique<InProcessWorkerChannel>(specs);
    auto* ch = ch_ptr.get();
    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        for (const auto& p : plans) {
            captured[p.rank].insert(captured[p.rank].end(), p.transfers.begin(), p.transfers.end());
            if (!topo.is_output_rank(p.rank)) {
                if (!p.transfers.empty()) {
                    WorkerOutput ack{.step_id = std::nullopt, .rank = p.rank};
                    for (const auto& x : p.transfers) ack.completed_transfers.push_back({x.transfer_id, true});
                    ch->push_output(std::move(ack));
                }
                continue;
            }
            WorkerOutput out{.step_id = p.step_id, .rank = p.rank};
            for (const auto& req : p.new_requests) out.items.push_back({req.request_id, req.end, {77}, false});
            for (const auto& x : p.transfers) out.completed_transfers.push_back({x.transfer_id, true});
            if (!out.items.empty() || !out.completed_transfers.empty()) ch->push_output(std::move(out));
        }
    });

    InstanceMonitor monitor(2, true);
    Engine engine(topo, std::move(ch_ptr), "dp-promote-e2e", {}, &monitor);
    auto layout = engine.start();
    WatermarkConfig wm{.hbm_high_watermark = 0.25, .hbm_low_watermark = 0.0, .max_demote_per_step = 4};
    layout.policy_factory = [wm] { return make_watermark_lru_policy(wm); };
    KVManager kv(std::move(layout), &monitor);

    RequestIO io;
    Scheduler scheduler(io, {.dp_balance_policy = DpBalancePolicy::RoundRobin, .max_in_flight_steps = 2},
                        InstanceRole::Prefill, &kv, &monitor, 2, true);

    auto sync_loads = [&] {
        monitor.update_scheduler_load(scheduler.load());
        monitor.update_kv_load(kv.capacities(), kv.pool_metas());
        monitor.publish();
    };

    // Step 1: r1 (8 tokens = 2 pages) 路由到 DP0 (pool 0) -> 预热并退场。
    const auto p8 = make_tokens(9000, 8);
    CHECK(io.try_submit(GatewayRequest{"r1", p8, 4, {}}));
    sync_loads();
    const auto s1 = scheduler.step(monitor.domains());
    CHECK(s1 && s1->items.size() == 1 && s1->items[0].compute_domains == (std::vector<std::size_t>{0}));
    engine.submit(*s1, kv);
    scheduler.apply_result(*engine.poll_result());

    // Step 2: 空闲水位 Demote 将 DP0 的 2 页降入共享 DRAM (pool 1)，且仅 rank 0 (tp_rank==0) 收到 D2H！
    for (auto& v : captured) v.clear();
    sync_loads();
    const auto s2 = scheduler.step(monitor.domains());
    CHECK(s2 && s2->items.empty() && s2->migrations.size() == 2);
    engine.submit(*s2, kv);
    scheduler.apply_result(*engine.poll_result());
    CHECK(captured[0].size() == 2 && captured[1].empty() && captured[2].empty() && captured[3].empty());
    CHECK(kv.capacities()[0].used() == 0 && kv.capacities()[1].used() == 2 && kv.capacities()[2].used() == 0);

    // Step 3: r2 (同前缀 8 token + 4 新 token) 由 RoundRobin 路由到 DP1 (pool 2)！
    //         跨 DP 命中共享 DRAM 8 token，同一步只算 [8, 12)，且 DP1 的全部 TP rank (rank 2 & 3) 均收到 2 条 H2D Promote！
    for (auto& v : captured) v.clear();
    const auto p12 = make_tokens(9000, 12);
    CHECK(io.try_submit(GatewayRequest{"r2", p12, 4, {}}));
    sync_loads();
    const auto s3 = scheduler.step(monitor.domains());
    CHECK(s3 && s3->items.size() == 1 && s3->items[0].begin == 8 && s3->items[0].end == 12 &&
          s3->items[0].compute_domains == (std::vector<std::size_t>{1}));
    CHECK(s3->migrations.size() == 2);
    CHECK(s3->migrations[0]->kind() == MigrationLease::Kind::Promote &&
          s3->migrations[1]->kind() == MigrationLease::Kind::Promote);

    engine.submit(*s3, kv);
    scheduler.apply_result(*engine.poll_result());
    CHECK(captured[0].empty() && captured[1].empty() && captured[2].size() == 2 && captured[3].size() == 2);
    for (const auto& op : captured[2]) CHECK(op.src_local_pool_id == 1 && op.dst_local_pool_id == 0);
    for (const auto& op : captured[3]) CHECK(op.src_local_pool_id == 1 && op.dst_local_pool_id == 0);
    // 结算后 2 页切回 DP1 HBM + 1 页新算页 = DP1 占 3 页，DRAM 归 0，指标记录 dram_promote_pages_total == 2！
    CHECK(kv.capacities()[1].used() == 0 && kv.capacities()[2].used() == 3);
    monitor.publish();
    CHECK(monitor.metrics_snapshot()->watermark_demote_pages_total == 2);
    CHECK(monitor.metrics_snapshot()->dram_promote_pages_total == 2);
}

// 6. 验证 TP=2 分片池跨步非阻塞 Demote、多 rank 计数收齐、Promote 请求先退场后异步回执保活，以及空闲崩溃排空。
void async_cross_step_sharded_demote_and_late_promote_ack() {
    const ParallelTopology topo({.tp_size = 2});
    const std::vector<CacheGroupSpec> groups{{CacheGroupKind::Full}};
    // tp_shared=false：每卡独立分片 DRAM，Demote 与 Promote 均需 rank 0 与 rank 1 全员确认归零。
    const std::vector<WorkerSpec> specs{
        {0, 4, groups, {{0, 4, {0}, PoolTier::DeviceHBM, false}, {1, 8, {0}, PoolTier::HostDRAM, false}}},
        {1, 4, groups, {{0, 4, {0}, PoolTier::DeviceHBM, false}, {1, 8, {0}, PoolTier::HostDRAM, false}}},
    };

    std::vector<std::uint64_t> deferred_r0;
    std::vector<std::uint64_t> deferred_r1;
    bool defer_acks = false;
    auto ch_ptr = std::make_unique<InProcessWorkerChannel>(specs);
    auto* ch = ch_ptr.get();
    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        for (const auto& p : plans) {
            if (defer_acks) {
                for (const auto& x : p.transfers) {
                    (p.rank == 0 ? deferred_r0 : deferred_r1).push_back(x.transfer_id);
                }
            }
            if (!topo.is_output_rank(p.rank)) {
                if (!defer_acks && !p.transfers.empty()) {
                    WorkerOutput ack{.step_id = std::nullopt, .rank = p.rank};
                    for (const auto& x : p.transfers) ack.completed_transfers.push_back({x.transfer_id, true});
                    ch->push_output(std::move(ack));
                }
                continue;
            }
            if (p.kind == ExecutionKind::Cleanup && p.transfers.empty()) continue;
            WorkerOutput out{.step_id = p.step_id, .rank = p.rank};
            for (const auto& req : p.new_requests) out.items.push_back({req.request_id, req.end, {42}, false});
            if (!defer_acks) {
                for (const auto& x : p.transfers) out.completed_transfers.push_back({x.transfer_id, true});
            }
            ch->push_output(std::move(out));
        }
    });

    InstanceMonitor monitor(1, true);
    Engine engine(topo, std::move(ch_ptr), "tp2-async-xfer", {}, &monitor);
    auto layout = engine.start();
    WatermarkConfig wm{.hbm_high_watermark = 0.25, .hbm_low_watermark = 0.0, .max_demote_per_step = 2};
    layout.policy_factory = [wm] { return make_watermark_lru_policy(wm); };
    KVManager kv(std::move(layout), &monitor);

    RequestIO io;
    Scheduler scheduler(io, {.max_in_flight_steps = 2}, InstanceRole::Prefill, &kv, &monitor, 1, true);

    // 6a. 预热 2 页进 HBM。
    const auto p8 = make_tokens(5000, 8);
    CHECK(io.try_submit(GatewayRequest{"seed", p8, 4, {}}));
    const auto s1 = scheduler.step();
    CHECK(s1.has_value());
    engine.submit(*s1, kv);
    scheduler.apply_result(*engine.poll_result());
    CHECK(kv.capacities()[0].used() == 2 && kv.capacities()[1].used() == 0);

    // 6b. 触发跨步非阻塞 Demote：计算步立即返回（completed_transfers 为空），租约跨步留存。
    defer_acks = true;
    const auto s2 = scheduler.step();
    CHECK(s2 && s2->items.empty() && s2->migrations.size() == 2);
    engine.submit(*s2, kv);
    const auto r2 = engine.poll_result();
    CHECK(r2 && r2->step_id == s2->step_id && r2->completed_transfers.empty());
    scheduler.apply_result(*r2);
    CHECK(scheduler.in_flight_step_count() == 0 && scheduler.in_flight_migration_count() == 2);
    CHECK(deferred_r0.size() == 2 && deferred_r1.size() == 2);

    // 6c. 仅 rank 0 回报 -> 仍在等 rank 1，尚未结算；rank 1 发 step_id=nullopt 纯搬运回执 -> 立即归零结算！
    WorkerOutput r0_ack{.step_id = std::nullopt, .rank = 0};
    for (const auto id : deferred_r0) r0_ack.completed_transfers.push_back({id, true});
    ch->push_output(std::move(r0_ack));
    CHECK(!engine.poll_result().has_value());
    CHECK(scheduler.in_flight_migration_count() == 2);

    WorkerOutput r1_ack{.step_id = std::nullopt, .rank = 1};
    for (const auto id : deferred_r1) r1_ack.completed_transfers.push_back({id, true});
    ch->push_output(std::move(r1_ack));
    const auto xfer_done = engine.poll_result();
    CHECK(xfer_done && !xfer_done->step_id.has_value() && xfer_done->items.empty() &&
          xfer_done->completed_transfers.size() == 2);
    scheduler.apply_result(*xfer_done);
    CHECK(scheduler.in_flight_migration_count() == 0);
    // 2 页 HBM 已释放，2 页分片 DRAM 已落账（Pool 0 HBM = 0, Pool 1 DRAM = 2）。
    CHECK(kv.capacities().size() == 2 && kv.capacities()[0].used() == 0 && kv.capacities()[1].used() == 2);

    // 6d. 命中 DRAM Promote：请求在 rank 1 迟到回执前已算完并退场释放，验证 Promote 租约独立引用保活 dst_pages 不悬空！
    deferred_r0.clear();
    deferred_r1.clear();
    const auto p12 = make_tokens(5000, 12);
    CHECK(io.try_submit(GatewayRequest{"late-promote", p12, 4, {}}));
    const auto s3 = scheduler.step();
    CHECK(s3 && s3->items.size() == 1 && s3->items[0].begin == 8 && s3->migrations.size() == 2);
    engine.submit(*s3, kv);
    const auto r3 = engine.poll_result();
    CHECK(r3 && r3->step_id == s3->step_id && r3->completed_transfers.empty());
    scheduler.apply_result(*r3);
    // 下一轮 step() 立即退场释放 "late-promote"（此时 Promote 尚未结算！）。
    CHECK(!scheduler.step().has_value());
    CHECK(scheduler.active_request_count() == 0 && scheduler.in_flight_migration_count() == 2);
    CHECK(kv.capacities()[0].used() == 3);  // 2 页由 Promote 租约保活 + 1 页新发布页在 PrefixIndex。

    // 迟到的 rank 0 + rank 1 Promote 回执到达 -> 成功 relocate 回 HBM 且释放 DRAM，零泄漏零崩溃！
    WorkerOutput p_r0{.step_id = std::nullopt, .rank = 0};
    WorkerOutput p_r1{.step_id = std::nullopt, .rank = 1};
    for (const auto id : deferred_r0) p_r0.completed_transfers.push_back({id, true});
    for (const auto id : deferred_r1) p_r1.completed_transfers.push_back({id, true});
    ch->push_output(std::move(p_r0));
    ch->push_output(std::move(p_r1));
    const auto p_done = engine.poll_result();
    CHECK(p_done && !p_done->step_id.has_value() && p_done->completed_transfers.size() == 2);
    scheduler.apply_result(*p_done);
    CHECK(scheduler.in_flight_migration_count() == 0);
    CHECK(kv.capacities()[0].used() == 3 && kv.capacities()[1].used() == 0);

    // 6e. 无在途计算步但仍有跨步 Demote 时发生 Worker 崩溃 -> poll_result() 排出 step_id=nullopt 全失败回执并回滚！
    deferred_r0.clear();
    deferred_r1.clear();
    const auto s4 = scheduler.step();
    CHECK(s4 && s4->items.empty() && s4->migrations.size() == 2);
    engine.submit(*s4, kv);
    scheduler.apply_result(*engine.poll_result());
    CHECK(scheduler.in_flight_step_count() == 0 && scheduler.in_flight_migration_count() == 2);
    CHECK(kv.capacities()[1].used() == 2);

    ch->report_error("crash while cross-step demote pending");
    const auto crash_xfer = engine.poll_result();
    CHECK(crash_xfer && !crash_xfer->step_id.has_value() && crash_xfer->completed_transfers.size() == 2);
    CHECK(!crash_xfer->completed_transfers[0].success && !crash_xfer->completed_transfers[1].success);
    scheduler.apply_result(*crash_xfer);
    CHECK(scheduler.in_flight_migration_count() == 0);
    CHECK(kv.capacities()[0].used() == 3 && kv.capacities()[1].used() == 0);
}

}  // namespace

int main() {
    pipeline_sorts_planners_by_phase_stably();
    transfer_planner_filters_by_dp_and_tp_shared();
    scheduler_engine_watermark_idle_draining_closed_loop();
    watermark_migration_rollback_on_failure_conflict_and_crash();
    scheduler_engine_cross_dp_demote_to_promote_closed_loop();
    async_cross_step_sharded_demote_and_late_promote_ack();
    return 0;
}
