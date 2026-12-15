#include "check.h"
#include "kv_manager/kv_manager.h"
#include "monitor/instance_monitor.h"
#include "runtime/instance_runtime.h"
#include "scheduler/request/request_io/request_io.h"
#include "scheduler/routing/domain_placement.h"
#include "scheduler/scheduler.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

using namespace laoyao::infer;

namespace {

template <class Err, class Op>
bool throws(Op&& op) {
    try {
        op();
    } catch (const Err&) {
        return true;
    }
    return false;
}

KVLayout make_dp2_layout(std::size_t dp0_pages = 16, std::size_t dp1_pages = 16) {
    return KVLayout{
        .page_size = 4,
        .cache_namespace = "multi-dp-sched",
        .groups = {CacheGroup::full()},
        .pool_sizes = {dp0_pages, 32, dp1_pages},
        .group_pools = {{0, 1, 2}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{1}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
            {.tier = PoolTier::DeviceHBM, .domain_id = 1, .demote_pool = PoolId{1}},
        },
    };
}

GatewayRequest make_req(std::string id, std::vector<TokenId> prompt, std::size_t max_new_tokens = 4,
                        std::chrono::steady_clock::time_point at = std::chrono::steady_clock::now()) {
    GatewayRequest req;
    req.request_id = std::move(id);
    req.prompt_token_ids = std::move(prompt);
    req.max_new_tokens = max_new_tokens;
    req.received_at = at;
    return req;
}

void domain_placement_binding_and_validation() {
    CHECK(throws<std::invalid_argument>([] { (void)DomainPlacement(0); }));

    const std::vector<PoolMeta> missing_dp1{
        {.tier = PoolTier::DeviceHBM, .domain_id = 0},
        {.tier = PoolTier::HostDRAM, .domain_id = 0},
    };
    CHECK(throws<std::invalid_argument>([&] { (void)DomainPlacement(2, missing_dp1); }));

    const std::vector<PoolMeta> out_of_range{
        {.tier = PoolTier::DeviceHBM, .domain_id = 2},
    };
    CHECK(throws<std::out_of_range>([&] { (void)DomainPlacement(2, out_of_range); }));

    const std::vector<PoolMeta> metas{
        {.tier = PoolTier::DeviceHBM, .domain_id = 0},
        {.tier = PoolTier::HostDRAM, .domain_id = 0},
        {.tier = PoolTier::DeviceHBM, .domain_id = 1},
    };
    DomainPlacement placement(2, metas);
    CHECK(placement.dp_size() == 2);
    CHECK(placement.hbm_pools(0).size() == 1 && placement.hbm_pools(0)[0] == 0);
    CHECK(placement.hbm_pools(1).size() == 1 && placement.hbm_pools(1)[0] == 2);
    CHECK(placement.all_hbm_pools().size() == 2);

    // HiSparse HostDRAM 主池（is_host_primary=true）归入对应域 primary pools。
    const std::vector<PoolMeta> hisparse_metas{
        {.tier = PoolTier::HostDRAM, .domain_id = 0, .is_host_primary = true},
        {.tier = PoolTier::DeviceHBM, .domain_id = 0},
        {.tier = PoolTier::HostDRAM, .domain_id = 1, .is_host_primary = true},
        {.tier = PoolTier::DeviceHBM, .domain_id = 1},
    };
    DomainPlacement hs_placement(2, hisparse_metas);
    CHECK(hs_placement.hbm_pools(0).size() == 2 && hs_placement.hbm_pools(0)[0] == 0 && hs_placement.hbm_pools(0)[1] == 1);
    CHECK(hs_placement.hbm_pools(1).size() == 2 && hs_placement.hbm_pools(1)[0] == 2 && hs_placement.hbm_pools(1)[1] == 3);

    placement.bind("r1", 1);
    CHECK(placement.domain_of("r1") == 1 && placement.bound_count() == 1);
    CHECK(throws<std::logic_error>([&] { placement.bind("r1", 0); }));
    CHECK(throws<std::out_of_range>([&] { placement.bind("r2", 2); }));
    placement.unbind("r1");
    CHECK(!placement.domain_of("r1").has_value() && placement.bound_count() == 0);
}

void multi_dp_scheduler_fail_fast_validation() {
    RequestIO io;
    KVManager kv(make_dp2_layout());
    Scheduler scheduler(io, {}, InstanceRole::Prefill, &kv, nullptr, /*dp_size=*/2);

    // dp_size > 1 时缺失或长度不匹配的 domain_loads 必须 fail-fast。
    CHECK(throws<std::invalid_argument>([&] { (void)scheduler.step(); }));
    const std::vector<DomainLoad> wrong_len(1);
    CHECK(throws<std::invalid_argument>([&] { (void)scheduler.step(wrong_len); }));

    // InstanceRuntime 拒绝非 EP 多 DP（dp_size > 1 && ep_size == 1）。
    ServerArgs invalid_args;
    invalid_args.parallel.dp_size = 2;
    invalid_args.parallel.ep_size = 1;
    CHECK(throws<std::invalid_argument>([&] { (void)InstanceRuntime(invalid_args); }));
}

void multi_dp_scheduler_batch_routing_per_domain_budget_and_load() {
    RequestIO io;
    InstanceMonitor monitor(/*dp_size=*/2, /*enable_metrics=*/true);
    KVManager kv(make_dp2_layout());
    monitor.update_kv_load(kv.capacities(), kv.pool_metas());
    monitor.publish();

    SchedulerArgs args;
    args.dp_balance_policy = DpBalancePolicy::LeastLoaded;
    args.max_batch_size = 2;  // 每 DP 域独立上限 2，两域合计本步可同时选 4 条！
    Scheduler scheduler(io, args, InstanceRole::Prefill, &kv, &monitor, /*dp_size=*/2);

    const auto t0 = std::chrono::steady_clock::now();
    CHECK(io.try_submit(make_req("r1", {1, 2, 3, 4}, 4, t0)));
    CHECK(io.try_submit(make_req("r2", {5, 6, 7, 8}, 4, t0 + std::chrono::milliseconds(1))));
    CHECK(io.try_submit(make_req("r3", {9, 10, 11, 12}, 4, t0 + std::chrono::milliseconds(2))));
    CHECK(io.try_submit(make_req("r4", {13, 14, 15, 16}, 4, t0 + std::chrono::milliseconds(3))));

    const auto plan = scheduler.step(monitor.domains());
    CHECK(plan.has_value() && plan->items.size() == 4);

    // 同批 4 条请求经 DpLoadBalancer 虚拟负载投影均匀打散：DP 0 占 2 条、DP 1 占 2 条，且每条落在各自 HBM 池。
    std::size_t dp0_count = 0;
    std::size_t dp1_count = 0;
    for (const auto& item : plan->items) {
        CHECK(item.compute_domains.size() == 1);
        const auto dp = item.compute_domains[0];
        CHECK(scheduler.domain_of(item.request_id) == dp);
        const auto* rkv = kv.find_request(item.request_id);
        CHECK(rkv != nullptr && rkv->groups[0].slot(0).front().pool_id == (dp == 0 ? PoolId{0} : PoolId{2}));
        if (dp == 0) ++dp0_count;
        else ++dp1_count;
    }
    CHECK(dp0_count == 2 && dp1_count == 2);

    // Scheduler::load() 应准确反映各 DP 域各自的活跃请求数与 token 数。
    const auto s_load = scheduler.load();
    CHECK(s_load.domain_activity.size() == 2);
    CHECK(s_load.domain_activity[0] == (std::pair<std::size_t, std::size_t>{2, 8}));
    CHECK(s_load.domain_activity[1] == (std::pair<std::size_t, std::size_t>{2, 8}));

    // 回包完成后退场应同步清理 DomainPlacement。
    StepResult res{.step_id = plan->step_id};
    for (const auto& item : plan->items) res.items.push_back({item.request_id, item.end, {42}, false});
    scheduler.apply_result(std::move(res));
    CHECK(!scheduler.step(monitor.domains()).has_value());
    CHECK(scheduler.active_request_count() == 0);
    CHECK(!scheduler.domain_of("r1").has_value() && !scheduler.domain_of("r4").has_value());
}

void multi_dp_scheduler_prefix_affinity_and_overload_spillover() {
    RequestIO io;
    InstanceMonitor monitor(/*dp_size=*/2, /*enable_metrics=*/true);
    KVManager kv(make_dp2_layout(), &monitor);
    monitor.update_kv_load(kv.capacities(), kv.pool_metas());
    monitor.publish();

    SchedulerArgs args;
    args.dp_balance_policy = DpBalancePolicy::PrefixAffinity;
    Scheduler scheduler(io, args, InstanceRole::Prefill, &kv, &monitor, /*dp_size=*/2);

    const std::vector<TokenId> shared_prompt{10, 20, 30, 40, 50, 60, 70, 80};
    // 1) A 落入 DP 0 并完成发布（前缀页全部在 pool 0 = DP 0 HBM）。
    CHECK(io.try_submit(make_req("A", shared_prompt)));
    const auto p1 = scheduler.step(monitor.domains());
    CHECK(p1.has_value() && p1->items.size() == 1 && p1->items[0].compute_domains == (std::vector<std::size_t>{0}));
    scheduler.apply_result({p1->step_id, {{"A", 8, {99}, false}}});
    CHECK(!scheduler.step(monitor.domains()).has_value());

    // 2) 两域均空闲时提交同前缀 B：即便轮询游标已移向 DP 1，前缀亲和仍将其路由回 DP 0 并命中 8 个前缀 token！
    monitor.update_kv_load(kv.capacities(), kv.pool_metas());
    monitor.publish();
    CHECK(io.try_submit(make_req("B", shared_prompt)));
    const auto p2 = scheduler.step(monitor.domains());
    CHECK(p2.has_value() && p2->items.size() == 1);
    CHECK(p2->items[0].compute_domains == (std::vector<std::size_t>{0}));
    CHECK(p2->items[0].begin == 7 && p2->items[0].end == 8);  // 保留末 1 token 采样首 token
    monitor.publish();
    CHECK(monitor.metrics_snapshot()->prefix_hit_tokens_total == 8);
    scheduler.apply_result({p2->step_id, {{"B", 8, {99}, false}}});
    CHECK(!scheduler.step(monitor.domains()).has_value());

    // 3) 模拟 DP 0 处于 HBM 高水位（95%），再提交同前缀 C：应溢出到 DP 1，且因为 allowed_pools={2}，
    //    C 不会错误拿到 DP 0 的物理页，而是从 begin=0 在 DP 1 HBM（pool 2）干净重算！
    const std::vector<DomainLoad> dp0_hot{
        {.domain_id = 0, .active_requests = 10, .active_tokens = 8000, .hbm_free_pages = 1, .hbm_total_pages = 20, .ema_step_latency_us = 2000.0},
        {.domain_id = 1, .active_requests = 0, .active_tokens = 0, .hbm_free_pages = 16, .hbm_total_pages = 16, .ema_step_latency_us = 100.0},
    };
    CHECK(io.try_submit(make_req("C", shared_prompt)));
    const auto p3 = scheduler.step(dp0_hot);
    CHECK(p3.has_value() && p3->items.size() == 1);
    CHECK(p3->items[0].compute_domains == (std::vector<std::size_t>{1}));
    CHECK(p3->items[0].begin == 0 && p3->items[0].end == 8);
    const auto* kv_c = kv.find_request("C");
    CHECK(kv_c != nullptr && kv_c->groups[0].slot(0).front().pool_id == 2 && kv_c->groups[0].slot(1).front().pool_id == 2);
}

void multi_dp_scheduler_one_domain_oom_does_not_block_other_domain() {
    RequestIO io;
    // DP 0 仅 1 页（装不下 8 token = 2 页），DP 1 有 8 页。
    KVManager kv(make_dp2_layout(/*dp0_pages=*/1, /*dp1_pages=*/8));
    SchedulerArgs args;
    args.dp_balance_policy = DpBalancePolicy::RoundRobin;  // 强行 R1->DP0, R2->DP1
    Scheduler scheduler(io, args, InstanceRole::Prefill, &kv, nullptr, /*dp_size=*/2);

    const std::vector<DomainLoad> loads{
        {.domain_id = 0, .hbm_free_pages = 1, .hbm_total_pages = 1},
        {.domain_id = 1, .hbm_free_pages = 8, .hbm_total_pages = 8},
    };
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(io.try_submit(make_req("oom-dp0", {1, 2, 3, 4, 5, 6, 7, 8}, 4, t0)));
    CHECK(io.try_submit(make_req("ok-dp1", {9, 10, 11, 12, 13, 14, 15, 16}, 4, t0 + std::chrono::milliseconds(1))));

    // DP 0 prepare 返回 false，但 DP 1 的请求仍应正常入选本步 StepPlan！
    const auto plan = scheduler.step(loads);
    CHECK(plan.has_value() && plan->items.size() == 1);
    CHECK(plan->items[0].request_id == "ok-dp1" && plan->items[0].compute_domains == (std::vector<std::size_t>{1}));
}

void multi_dp_hisparse_l2_kda_swa_routes_to_owning_domain() {
    // 模拟 DP=2 HiSparse（G0 MLA 每域 HostDRAM 主池 + G1 KDA 共享 HBM/L2 DRAM）：
    // 在 DP1 上预热前缀后将 KDA 降级到 L2 DRAM，下轮同前缀到达时 DpRouter 应精准路由到 DP1（而非误判全 0 落 DP0）！
    const WatermarkConfig wm{.hbm_high_watermark = 0.20, .hbm_low_watermark = 0.0, .max_demote_per_step = 4};
    KVManager kv({
        .page_size = 4,
        .cache_namespace = "dp2-hisparse-l2-route",
        .groups = {CacheGroup::full(), CacheGroup::kda(4)},
        .policy_factory = [wm] { return make_watermark_lru_policy(wm); },
        .pool_sizes = {8, 8, 2, 4},  // 0: DP0 MLA HostPrimary, 1: DP1 MLA HostPrimary, 2: KDA HBM, 3: KDA L2
        .group_pools = {{0, 1}, {2, 3}},
        .pool_metas = {
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true, .is_host_primary = true},
            {.tier = PoolTier::HostDRAM, .domain_id = 1, .tp_shared = true, .is_host_primary = true},
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{3}, .domain_count = 2, .shard_size = 2},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .domain_count = 2, .shard_size = 2},
        },
    });
    const std::vector<TokenId> shared_prompt{10, 20, 30, 40, 50, 60, 70, 80};
    const std::array<PoolId, 2> dp1_target{1, 2};
    const std::array<PoolId, 3> dp1_allow{1, 2, 3};
    const std::array<PendingKV::Target, 1> kda_target{{{1, 8, {}}}};
    auto g0 = kv.exchange(std::array{KVManager::Request{"seed-dp1", shared_prompt, kda_target, dp1_allow}});
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"seed-dp1", 0, 8}}, dp1_target).admitted == 1);
    kv.confirm("seed-dp1", shared_prompt);
    const auto kda_page = kv.find_request("seed-dp1")->groups[1].slot(0)[0];
    CHECK(kv.exchange({}, std::array{KVManager::Completion{g0.grants[0].pending, 0, {kda_page}}},
                      std::array<std::string, 1>{"seed-dp1"})
              .accepted[0]);
    g0.grants.clear();
    // Demote KDA checkpoint -> L2 (pool 3)
    auto dem = kv.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(dem.migrations.size() == 1);
    (void)kv.exchange({}, {}, {}, std::array{KVManager::MigrationCompletion{dem.migrations[0], true}});
    CHECK(kv.capacities()[2].used() == 0 && kv.capacities()[3].used() == 1);

    // 此时 DP0 与 DP1 均完全空闲；提交共享前 8 token 的新请求，DpRouter 必须识别 DP1 的 HostPrimary+L2 亲和并路由到 DP1！
    RequestIO io;
    SchedulerArgs args;
    args.dp_balance_policy = DpBalancePolicy::PrefixAffinity;
    Scheduler scheduler(io, args, InstanceRole::Hybrid, &kv, nullptr, /*dp_size=*/2, /*enable_watermark=*/true);
    const std::vector<DomainLoad> idle_loads{
        {.domain_id = 0, .hbm_free_pages = 8, .hbm_total_pages = 8},
        {.domain_id = 1, .hbm_free_pages = 8, .hbm_total_pages = 8},
    };
    const std::vector<TokenId> turn2{10, 20, 30, 40, 50, 60, 70, 80, 90, 91};
    CHECK(io.try_submit(make_req("turn2", turn2)));
    const auto plan = scheduler.step(idle_loads);
    CHECK(plan.has_value() && plan->items.size() == 1);
    CHECK(plan->items[0].compute_domains == (std::vector<std::size_t>{1}));
    CHECK(plan->items[0].begin == 8 && plan->items[0].end == 10);
    CHECK(plan->migrations.size() == 1 && plan->migrations[0]->kind() == MigrationLease::Kind::Promote);
}

void multi_dp_domain_cap_queues_excess_in_waiting_and_never_overflows() {
    // DP=2 Hybrid，单域并发上限 domain_cap=2（如 CUDA Graph 最大档位=2，低于 max_batch_size=4），
    // chunked prefill 每次仅放 1 条/域；提交 6 条请求，必须精准均分至两域各 2 条、其余 2 条留 Waiting 排队，
    // 全满后自动切 Decode 排空并放行剩余 2 条，全程单域活跃数绝不超过 2。
    RequestIO io;
    KVManager kv(make_dp2_layout(/*dp0_pages=*/32, /*dp1_pages=*/32));
    InstanceMonitor monitor(/*dp_size=*/2);
    monitor.update_kv_load(kv.capacities(), kv.pool_metas());
    monitor.publish();

    SchedulerArgs args;
    args.max_batch_size = 4;
    args.max_batch_tokens = 4;
    args.chunked_prefill_size = 4;
    args.max_in_flight_steps = 1;
    args.dp_balance_policy = DpBalancePolicy::RoundRobin;
    Scheduler scheduler(io, args, InstanceRole::Hybrid, &kv, &monitor, /*dp_size=*/2, /*enable_watermark=*/false,
                        /*transfer=*/nullptr, /*num_speculative_tokens=*/0, /*max_domain_active_requests=*/2);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 6; ++i) {
        CHECK(io.try_submit(make_req("r" + std::to_string(i), {1 + i * 10, 2 + i * 10, 3 + i * 10, 4 + i * 10}, 2,
                                     t0 + std::chrono::milliseconds(i))));
    }

    std::size_t finished = 0;
    std::size_t decode_steps = 0;
    for (int step = 0; step < 30 && finished < 6; ++step) {
        monitor.update_scheduler_load(scheduler.load());
        monitor.update_kv_load(kv.capacities(), kv.pool_metas());
        monitor.publish();
        const auto plan = scheduler.step(monitor.domains());
        if (!plan) break;

        // 任何时刻单 DP 域活跃请求数均不得超过 domain_cap=2。
        const auto ld = scheduler.load();
        for (const auto& [reqs, toks] : ld.domain_activity) {
            (void)toks;
            CHECK(reqs <= 2);
        }
        if (plan->kind == StepKind::Decode) {
            ++decode_steps;
            std::array<std::size_t, 2> dec_per_dp{0, 0};
            for (const auto& it : plan->items) ++dec_per_dp[it.compute_domains[0]];
            CHECK(dec_per_dp[0] <= 2 && dec_per_dp[1] <= 2);
        }

        StepResult res{.step_id = plan->step_id};
        for (const auto& it : plan->items) res.items.push_back({it.request_id, it.end, {99}, false});
        scheduler.apply_result(std::move(res));
        for (const auto& out : io.take_outputs()) {
            if (out.finish_reason.has_value()) ++finished;
        }
    }
    CHECK(finished == 6 && decode_steps >= 2);
    // 收尾空轮清理已完结请求。
    (void)scheduler.step(monitor.domains());
    CHECK(scheduler.active_request_count() == 0);
}

}  // namespace

int main() {
    domain_placement_binding_and_validation();
    multi_dp_scheduler_fail_fast_validation();
    multi_dp_scheduler_batch_routing_per_domain_budget_and_load();
    multi_dp_scheduler_prefix_affinity_and_overload_spillover();
    multi_dp_scheduler_one_domain_oom_does_not_block_other_domain();
    multi_dp_hisparse_l2_kda_swa_routes_to_owning_domain();
    multi_dp_domain_cap_queues_excess_in_waiting_and_never_overflows();
    return 0;
}
