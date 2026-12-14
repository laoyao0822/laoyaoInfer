#include "../scheduler/check.h"
#include "kv_manager/kv_manager.h"
#include "kv_test_helper.h"

#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace laoyao::infer;

namespace {

std::vector<std::int32_t> make_tokens(std::int32_t base, std::size_t count) {
    std::vector<std::int32_t> out(count);
    for (std::size_t i = 0; i < count; ++i) out[i] = base + static_cast<std::int32_t>(i);
    return out;
}

KVManager::Grant match_req(KVManager& mgr, std::string id, std::span<const std::int32_t> input) {
    const std::array reqs{KVManager::Request{std::move(id), input}};
    return mgr.exchange(reqs).grants.front();
}

template <typename Fn>
void expect_throw(Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}

// 1. 验证 KVAllocator 多级 PoolMeta、按层查询、非法配置校验及 KVPoolMap 缺少 HBM 池拦截。
void kv_allocator_pool_tiers_and_validation() {
    const std::array<std::size_t, 3> sizes{4, 4, 8};
    const std::array<PoolMeta, 3> metas{{
        {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{2}, .tp_shared = false},
        {.tier = PoolTier::DeviceHBM, .domain_id = 1, .demote_pool = PoolId{2}, .tp_shared = false},
        {.tier = PoolTier::HostDRAM, .domain_id = 0, .demote_pool = std::nullopt, .tp_shared = true},
    }};
    KVAllocator alloc(sizes, metas);
    CHECK(alloc.pool_count() == 3);
    CHECK(alloc.tier(0) == PoolTier::DeviceHBM && alloc.tier(1) == PoolTier::DeviceHBM);
    CHECK(alloc.tier(2) == PoolTier::HostDRAM && alloc.meta(2).tp_shared);
    CHECK(alloc.demote_pool(0) == PoolId{2} && alloc.demote_pool(1) == PoolId{2} && !alloc.demote_pool(2).has_value());
    CHECK(alloc.pools_of_tier(PoolTier::DeviceHBM) == (std::vector<PoolId>{0, 1}));
    CHECK(alloc.pools_of_tier(PoolTier::HostDRAM) == (std::vector<PoolId>{2}));
    CHECK(alloc.capacity(0).used_ratio() == 0.0);

    expect_throw([&] { (void)KVAllocator(sizes, std::span(metas).first(2)); });
    expect_throw([&] {
        const std::array<PoolMeta, 2> bad{{{.tier = PoolTier::DeviceHBM, .demote_pool = PoolId{1}},
                                           {.tier = PoolTier::DeviceHBM}}};
        (void)KVAllocator(std::span(sizes).first(2), bad);
    });
    expect_throw([&] {
        const std::array<PoolMeta, 2> bad{{{.tier = PoolTier::DeviceHBM, .demote_pool = PoolId{0}},
                                           {.tier = PoolTier::HostDRAM}}};
        (void)KVAllocator(std::span(sizes).first(2), bad);
    });
    expect_throw([&] {
        const std::array<PoolMeta, 2> bad{{{.tier = PoolTier::DeviceHBM, .demote_pool = PoolId{9}},
                                           {.tier = PoolTier::HostDRAM}}};
        (void)KVAllocator(std::span(sizes).first(2), bad);
    });

    // 空池列表的组应在构造阶段拦截；仅含 HostDRAM 的组则作为 HiSparse 主池合法构建且跳过升迁。
    expect_throw([&] {
        KVManager bad_mgr({
            .page_size = 4,
            .cache_namespace = "empty-group-pool",
            .groups = {CacheGroup::full(), CacheGroup::swa(8)},
            .pool_sizes = {4},
            .group_pools = {{0}, {}},
            .pool_metas = {{.tier = PoolTier::DeviceHBM}},
        });
        (void)bad_mgr;
    });
    {
        KVManager hisparse_mgr({
            .page_size = 4,
            .cache_namespace = "hisparse-host-primary",
            .groups = {CacheGroup::full(), CacheGroup::full()},
            .pool_sizes = {8, 8},
            .group_pools = {{0}, {1}},
            .pool_metas = {{.tier = PoolTier::HostDRAM}, {.tier = PoolTier::DeviceHBM}},
        });
        const std::vector<std::int32_t> tok{10, 11, 12, 13, 14, 15, 16, 17};
        (void)hisparse_mgr.exchange(std::array{KVManager::Request{.request_id = "h1", .token_ids = tok}});
        std::vector<std::shared_ptr<const MigrationLease>> migrations;
        CHECK(hisparse_mgr
                  .prepare(
                      std::array{KVManager::StepRequest{.request_id = "h1", .begin = 0, .end = 8, .is_prefill = true}},
                      {}, &migrations)
                  .admitted == 1);
        CHECK(migrations.empty());
        hisparse_mgr.confirm("h1", tok, true);
        (void)hisparse_mgr.exchange({}, {}, std::array<std::string, 1>{"h1"});
        const auto ex = hisparse_mgr.exchange(std::array{KVManager::Request{.request_id = "h2", .token_ids = tok}});
        CHECK(ex.grants[0].matched_tokens == 8);
        CHECK(hisparse_mgr
                  .prepare(
                      std::array{KVManager::StepRequest{.request_id = "h2", .begin = 8, .end = 9, .is_prefill = false}},
                      {}, &migrations)
                  .admitted == 1);
        // HostDRAM 主池命中前缀后绝不触发 HBM 升迁租约。
        CHECK(migrations.empty());
    }
    // 同一个缓存组内重复登记同一 PoolId 应在构造阶段拦截。
    expect_throw([&] {
        KVManager dup_pool_mgr({
            .page_size = 4,
            .cache_namespace = "dup-group-pool",
            .groups = {CacheGroup::full()},
            .pool_sizes = {4},
            .group_pools = {{0, 0}},
        });
        (void)dup_pool_mgr;
    });
}

// 2. 验证 KVManager::prepare(..., target_pools) 隔离分配、多 DP 漏传报错及单域 TP 默认 HBM-only。
void prepare_with_target_pools_and_default_hbm_only() {
    KVManager mgr({
        .page_size = 4,
        .cache_namespace = "dp2-dram",
        .groups = {CacheGroup::full()},
        .pool_sizes = {4, 4, 8},
        .group_pools = {{0, 1, 2}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{2}},
            {.tier = PoolTier::DeviceHBM, .domain_id = 1, .demote_pool = PoolId{2}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
        },
    });

    const auto tok_a = make_tokens(1, 8);
    const auto tok_b = make_tokens(100, 8);
    const auto tok_c = make_tokens(200, 4);

    (void)match_req(mgr, "A", tok_a);
    const std::array<PoolId, 1> dp0{0};
    CHECK(test::prepare_one(mgr, "A", 8, dp0));
    CHECK(mgr.capacities()[0].free == 2 && mgr.capacities()[1].free == 4 && mgr.capacities()[2].free == 8);

    (void)match_req(mgr, "B", tok_b);
    const std::array<PoolId, 1> dp1{1};
    CHECK(test::prepare_one(mgr, "B", 8, dp1));
    CHECK(mgr.capacities()[0].free == 2 && mgr.capacities()[1].free == 2 && mgr.capacities()[2].free == 8);

    // Dynamic CP=2 跨 {0, 1} 原子领页，仍不触碰 DRAM(pool 2)。
    (void)match_req(mgr, "C", tok_c);
    const std::array<PoolId, 2> cp2{0, 1};
    CHECK(test::prepare_one(mgr, "C", 4, cp2));
    CHECK(mgr.capacities()[0].free == 1 && mgr.capacities()[1].free == 1 && mgr.capacities()[2].free == 8);
    CHECK(mgr.find_request("C")->groups[0].slot(0).size() == 2);

    // 多 DP 实例漏传 target_pools 必须抛异常，防止静默在全部 DP 域双倍分配。
    const auto tok_e = make_tokens(300, 4);
    (void)match_req(mgr, "E", tok_e);
    expect_throw([&] { (void)test::prepare_one(mgr, "E", 4); });
    expect_throw([&] {
        const std::array<PoolId, 1> oob{9};
        (void)test::prepare_one(mgr, "E", 4, oob);
    });
    expect_throw([&] {
        const std::array<PoolId, 2> dup{0, 0};
        (void)test::prepare_one(mgr, "E", 4, dup);
    });

    // 单域 TP=2（同属 domain_id=0）+ 共享 DRAM：默认 target_pools={} 仅分配两个 HBM 池，不误领 DRAM。
    KVManager tp2_single_dp({
        .page_size = 4,
        .cache_namespace = "tp2-dp1-dram",
        .groups = {CacheGroup::full()},
        .pool_sizes = {4, 4, 6},
        .group_pools = {{0, 1, 2}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{2}},
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{2}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
        },
    });
    (void)match_req(tp2_single_dp, "D", tok_c);
    CHECK(test::prepare_one(tp2_single_dp, "D", 4));
    CHECK(tp2_single_dp.capacities()[0].free == 3 && tp2_single_dp.capacities()[1].free == 3 &&
          tp2_single_dp.capacities()[2].free == 6);
}

// 3. 验证按池分桶 LRU 淘汰：HBM_0 满池触发强驱逐时，仅淘汰 HBM_0 的前缀，绝不误删 HBM_1 的前缀。
void per_pool_lru_eviction_isolates_domains() {
    KVManager mgr({
        .page_size = 4,
        .cache_namespace = "pool-iso",
        .groups = {CacheGroup::full()},
        .pool_sizes = {2, 2, 4},
        .group_pools = {{0, 1, 2}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{2}},
            {.tier = PoolTier::DeviceHBM, .domain_id = 1, .demote_pool = PoolId{2}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0},
        },
    });

    const auto tok_dp0 = make_tokens(10, 8);
    const auto tok_dp1 = make_tokens(50, 8);
    const auto tok_new = make_tokens(90, 4);
    const std::array<PoolId, 1> dp0{0};
    const std::array<PoolId, 1> dp1{1};

    (void)match_req(mgr, "old-dp1", tok_dp1);
    CHECK(test::prepare_one(mgr, "old-dp1", 8, dp1));
    mgr.confirm("old-dp1", tok_dp1);
    (void)mgr.exchange({}, {}, std::array<std::string, 1>{"old-dp1"});

    (void)match_req(mgr, "new-dp0", tok_dp0);
    CHECK(test::prepare_one(mgr, "new-dp0", 8, dp0));
    mgr.confirm("new-dp0", tok_dp0);
    (void)mgr.exchange({}, {}, std::array<std::string, 1>{"new-dp0"});
    CHECK(mgr.capacities()[0].free == 0 && mgr.capacities()[1].free == 0);

    (void)match_req(mgr, "fresh-dp0", tok_new);
    CHECK(test::prepare_one(mgr, "fresh-dp0", 4, dp0));
    const auto sr = mgr.search(std::array{KVManager::Request{"q1", tok_dp1}, KVManager::Request{"q0", tok_dp0}});
    CHECK(sr[0].ready_tokens == 8 && sr[1].ready_tokens == 4);
}

// 4. 验证 PrefixManager::pin_for_migration 不污染 LRU，且 relocate() 严格校验零 pin / 独占 pin。
void prefix_manager_relocate_guards_and_non_lru_pin() {
    PrefixManager prefixes(4, {CacheGroup::full()});

    BlockHashChain chain_old(4, "reloc-guard");
    chain_old.extend(make_tokens(1, 4));
    BlockHashChain chain_new(4, "reloc-guard");
    chain_new.extend(make_tokens(100, 4));

    CHECK(prefixes.publish(chain_old, {0, 4, {{0, 10}}}));
    CHECK(prefixes.publish(chain_new, {0, 4, {{1, 20}}}));

    // pin_for_migration 锁住冷页后不刷新 LRU 时间戳；再 relocate 到 pool 1 后，chain_old 仍应比 chain_new 更老先被淘汰。
    auto mig_pin = prefixes.pin_for_migration({chain_old.pages()[0], 0});
    CHECK(mig_pin.size() == 1);
    // 已有 pin 时，第二次 pin_for_migration 和无 pin relocate 均须拒绝。
    CHECK(prefixes.pin_for_migration({chain_old.pages()[0], 0}).size() == 0);
    CHECK(!prefixes.relocate({chain_old.pages()[0], 0}, {{1, 99}}).has_value());

    // 模拟拷贝中途新请求命中变热（pins == 2）：独占 pin 版 relocate 必须拒绝，且活跃读者看到的 HBM 地址丝毫不变。
    auto reader_pin = prefixes.pin_ready({chain_old.pages()[0], 0});
    CHECK(reader_pin.size() == 1 && reader_pin[0].pages[0] == (PhysicalPage{0, 10}));
    CHECK(!prefixes.relocate(mig_pin, {{1, 99}}).has_value());
    CHECK(mig_pin.size() == 1);  // 拒绝时无副作用
    CHECK(reader_pin[0].pages[0] == (PhysicalPage{0, 10}));

    // 读者离开后（重新只剩 mig_pin 唯一 pin）：relocate 成功且原子释放 mig_pin。
    PrefixManager::unpin(reader_pin);
    auto old_pages = prefixes.relocate(mig_pin, {{1, 99}});
    CHECK(old_pages.has_value() && old_pages->size() == 1 && (*old_pages)[0] == (PhysicalPage{0, 10}));
    CHECK(mig_pin.size() == 0);

    // 验证 pin_for_migration 确实没污染 LRU：此时 pool 1 有 chain_old(先插但经 reader 变热) 与 chain_new；
    // 再用全新的两页单独验证纯后台 pin_for_migration 绝不反转冷热序。
    PrefixManager lru_check(4, {CacheGroup::full()});
    CHECK(lru_check.publish(chain_old, {0, 4, {{0, 1}}}));  // 更冷（clock=1）
    CHECK(lru_check.publish(chain_new, {0, 4, {{1, 2}}}));  // 更热（clock=2）
    auto bg_pin = lru_check.pin_for_migration({chain_old.pages()[0], 0});
    CHECK(bg_pin.size() == 1);
    auto moved = lru_check.relocate(bg_pin, {{1, 3}});
    CHECK(moved.has_value() && bg_pin.size() == 0);
    // 此时 pool 1 里有 chain_old(clock=1) 和 chain_new(clock=2)，淘汰 1 页必须先删更冷的 chain_old！
    const auto evicted = lru_check.evict(0, 1, PoolId{1});
    CHECK(evicted.size() == 1 && evicted[0].pages[0] == (PhysicalPage{1, 3}));

    // 零 pin 状态下直接 relocate(key, ...) 允许成功。
    auto moved2 = lru_check.relocate({chain_new.pages()[0], 0}, {{0, 77}});
    CHECK(moved2.has_value() && (*moved2)[0] == (PhysicalPage{1, 2}));
}

// 5. 端到端验证 MigrationLease 经 KVManager::exchange() 的完整闭环：
//    正常降级提交、在途防重复选中、拷贝中途变热自动取消、显式失败、RAII 析构回滚、幂等/跨实例拒绝、DRAM 满池 Drop 腾挪及租约长寿安全。
void migration_lease_full_lifecycle_via_exchange() {
    const WatermarkConfig wm{
        .hbm_high_watermark = 0.75,
        .hbm_low_watermark = 0.25,
        .dram_high_watermark = 0.90,
        .dram_low_watermark = 0.50,
        .max_demote_per_step = 2,
        .max_drop_per_step = 4,
    };
    KVManager mgr({
        .page_size = 4,
        .cache_namespace = "mig-e2e",
        .groups = {CacheGroup::full()},
        .policy_factory = [wm] { return make_watermark_lru_policy(wm); },
        .pool_sizes = {4, 2},  // pool 0: HBM(4 页), pool 1: Shared DRAM(2 页)
        .group_pools = {{0, 1}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{1}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
        },
    });

    // 发布一条 4 页（16 token）Full 链并释放请求 -> HBM 4/4 (100% > 75%), DRAM 0/2。
    const auto tok16 = make_tokens(1, 16);
    (void)match_req(mgr, "seed", tok16);
    CHECK(test::prepare_one(mgr, "seed", 16));
    mgr.confirm("seed", tok16);
    // 默认 plan_watermark=false 不应触发任何降级或分配。
    const auto no_wm = mgr.exchange({}, {}, std::array<std::string, 1>{"seed"});
    CHECK(no_wm.migrations.empty());
    CHECK(mgr.capacities()[0].free == 0 && mgr.capacities()[1].free == 2);

    // 5a. 开启 plan_watermark=true -> 选出前 2 个非叶父页颁发 MigrationLease，预领 2 页 DRAM。
    auto step1 = mgr.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(step1.migrations.size() == 2);
    CHECK(step1.migrations[0]->migration_id() == 1 && step1.migrations[1]->migration_id() == 2);
    CHECK(step1.migrations[0]->state() == MigrationLease::State::Pending);
    CHECK(step1.migrations[0]->src_pages().size() == 1 && step1.migrations[0]->src_pages()[0].pool_id == 0);
    CHECK(step1.migrations[0]->dst_pages().size() == 1 && step1.migrations[0]->dst_pages()[0].pool_id == 1);
    CHECK(mgr.capacities()[0].free == 0 && mgr.capacities()[1].free == 0);  // DRAM 2 页已预领

    // 在途期间再次 plan_watermark：DRAM 已无空闲且前 2 页已 pin，不重复选中。
    auto step_dup = mgr.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(step_dup.migrations.empty());

    // 5b. 拷贝成功结算前 2 条 MigrationLease -> 立即回收 2 页 HBM，整条 16-token 前缀完整命中（前 2 页在 DRAM、后 2 页在 HBM）。
    const std::array<KVManager::MigrationCompletion, 2> ok_migs{{
        {step1.migrations[0], true},
        {step1.migrations[1], true},
    }};
    const auto settled = mgr.exchange({}, {}, {}, ok_migs);
    CHECK(settled.migration_accepted == (std::vector<bool>{true, true}));
    CHECK(step1.migrations[0]->state() == MigrationLease::State::Committed);
    CHECK(step1.migrations[1]->state() == MigrationLease::State::Committed);
    CHECK(mgr.capacities()[0].free == 2 && mgr.capacities()[1].free == 0);

    // 重复提交同一已 Committed 租约应幂等拒绝且无副作用。
    const auto dup_commit = mgr.exchange({}, {}, {}, std::span(ok_migs).first(1));
    CHECK(dup_commit.migration_accepted == (std::vector<bool>{false}));
    CHECK(mgr.capacities()[0].free == 2 && mgr.capacities()[1].free == 0);

    // 验证整条 16-token 前缀仍完整可命中，且前 2 页已位于 pool 1(DRAM)、后 2 页在 pool 0(HBM)。
    const auto hit = match_req(mgr, "check-hit", tok16);
    CHECK(hit.matched_tokens == 16);
    const auto* kv = mgr.find_request("check-hit");
    CHECK(kv->groups[0].slot(0)[0].pool_id == 1 && kv->groups[0].slot(1)[0].pool_id == 1);
    CHECK(kv->groups[0].slot(2)[0].pool_id == 0 && kv->groups[0].slot(3)[0].pool_id == 0);
    (void)mgr.exchange({}, {}, std::array<std::string, 1>{"check-hit"});

    // 5c. 填满剩余 2 页 HBM（新 8-token 链 tok_b）-> HBM 再次 4/4 (100%)，DRAM 2/2 满；
    //     此时只有 tok16 前 2 页在 DRAM（因有 HBM 子页保护不能 Drop），故先测单独一套可 Drop 的 DRAM 满池场景，
    //     先释放 tok_b 触发热命中与失败/RAII 回滚测试：
    KVManager mgr2({
        .page_size = 4,
        .cache_namespace = "mig-abort-raii",
        .groups = {CacheGroup::full()},
        .policy_factory = [wm] { return make_watermark_lru_policy(wm); },
        .pool_sizes = {4, 4},
        .group_pools = {{0, 1}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{1}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
        },
    });
    const auto tok_x = make_tokens(500, 16);
    (void)match_req(mgr2, "x", tok_x);
    CHECK(test::prepare_one(mgr2, "x", 16));
    mgr2.confirm("x", tok_x);
    (void)mgr2.exchange({}, {}, std::array<std::string, 1>{"x"});
    CHECK(mgr2.capacities()[0].free == 0 && mgr2.capacities()[1].free == 4);

    // 5d. 发起 2 条降级租约：第 0 条模拟拷贝中途被新请求命中变热；第 1 条模拟显式上报失败。
    auto batch = mgr2.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(batch.migrations.size() == 2);
    CHECK(mgr2.capacities()[1].free == 2);

    // 新请求命中 tok_x 前 16 token（包括正在降级的第 0 页，pins: 1 -> 2）。
    auto hot_hit = match_req(mgr2, "hot-reader", tok_x);
    CHECK(hot_hit.matched_tokens == 16);
    const auto orig_page0 = mgr2.find_request("hot-reader")->groups[0].slot(0)[0];
    CHECK(orig_page0.pool_id == 0);

    // 提交第 0 条 success=true（因变热应拒绝并回滚 DRAM）+ 第 1 条 success=false（显式失败回滚 DRAM）。
    const std::array<KVManager::MigrationCompletion, 2> mixed{{
        {batch.migrations[0], true},
        {batch.migrations[1], false},
    }};
    const auto res_mixed = mgr2.exchange({}, {}, {}, mixed);
    CHECK(res_mixed.migration_accepted == (std::vector<bool>{false, true}));
    CHECK(batch.migrations[0]->state() == MigrationLease::State::Aborted);
    CHECK(batch.migrations[1]->state() == MigrationLease::State::Aborted);
    CHECK(mgr2.capacities()[1].free == 4);  // 2 页预领 DRAM 全部归还
    CHECK((*hot_hit.pin)[0].pages[0] == orig_page0);  // 活跃读者的 PrefixPin 视图完好无损

    // 跨实例错交租约必须拒绝。
    const std::array<KVManager::MigrationCompletion, 1> foreign{{batch.migrations[0], true}};
    CHECK(mgr.exchange({}, {}, {}, foreign).migration_accepted == (std::vector<bool>{false}));

    // 释放 hot-reader 及外层持有的 Grant.pin 后，再发起新降级并直接丢弃租约 -> 验证 RAII 析构自动退回 DRAM 并解锁源页。
    (void)mgr2.exchange({}, {}, std::array<std::string, 1>{"hot-reader"});
    CHECK(mgr2.exchange({}, {}, {}, {}, /*plan_watermark=*/true).migrations.empty());  // 外层 Grant.pin 仍在保护
    hot_hit.pin.reset();
    {
        auto ephemeral = mgr2.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
        CHECK(ephemeral.migrations.size() == 2);
        CHECK(mgr2.capacities()[1].free == 2);
    }  // 离开作用域：2 份 Pending MigrationLease 析构触发 RAII 自动回滚！
    CHECK(mgr2.capacities()[1].free == 4);
    CHECK(mgr2.capacities()[0].free == 0);

    // 5e. 验证 DRAM 满池时 plan_watermark 自动 Drop 最冷 DRAM 叶页并为 HBM 降级腾位。
    KVManager mgr3({
        .page_size = 4,
        .cache_namespace = "mig-dram-drop",
        .groups = {CacheGroup::full()},
        .policy_factory = [wm] { return make_watermark_lru_policy(wm); },
        .pool_sizes = {4, 1},  // HBM 4 页, DRAM 仅 1 页
        .group_pools = {{0, 1}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{1}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
        },
    });
    // 放入 4 条独立的 1 页链（全部是可 Drop 叶页），先降级第 1 条到 DRAM(占满 1/1)。
    for (int i = 0; i < 4; ++i) {
        const auto id = "p" + std::to_string(i);
        const auto tok = make_tokens(1000 + i * 10, 4);
        (void)match_req(mgr3, id, tok);
        CHECK(test::prepare_one(mgr3, id, 4));
        mgr3.confirm(id, tok);
        (void)mgr3.exchange({}, {}, std::array<std::string, 1>{id});
    }
    auto d_first = mgr3.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(d_first.migrations.size() == 1);  // DRAM 仅 1 页，只颁发 1 份
    const std::array<KVManager::MigrationCompletion, 1> c_first{{d_first.migrations[0], true}};
    CHECK(mgr3.exchange({}, {}, {}, c_first).migration_accepted == (std::vector<bool>{true}));
    CHECK(mgr3.capacities()[0].free == 1 && mgr3.capacities()[1].free == 0);  // HBM 3/4, DRAM 1/1

    // 再塞 1 条新链把 HBM 填回 4/4 (100% > 75%)，此时 DRAM 1/1 (100% > 90%)；
    // 调 plan_watermark=true 必须先 Drop 掉 DRAM 里最老的 p0，再立刻复用该 DRAM 页颁发 p1 的 MigrationLease！
    const auto tok_p4 = make_tokens(1040, 4);
    (void)match_req(mgr3, "p4", tok_p4);
    CHECK(test::prepare_one(mgr3, "p4", 4));
    mgr3.confirm("p4", tok_p4);
    (void)mgr3.exchange({}, {}, std::array<std::string, 1>{"p4"});
    CHECK(mgr3.capacities()[0].free == 0 && mgr3.capacities()[1].free == 0);

    auto d_second = mgr3.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(d_second.migrations.size() == 1);
    // p0 已被 Drop，p1 正在降级；提交后 HBM 腾出 1 页、p1 住在 DRAM。
    CHECK(mgr3.search(std::array{KVManager::Request{"q0", make_tokens(1000, 4)}})[0].ready_tokens == 0);
    const std::array<KVManager::MigrationCompletion, 1> c_second{{d_second.migrations[0], true}};
    CHECK(mgr3.exchange({}, {}, {}, c_second).migration_accepted == (std::vector<bool>{true}));
    CHECK(mgr3.capacities()[0].free == 1 && mgr3.capacities()[1].free == 0);

    // 5f. 验证租约生命周期长于 KVManager 时析构安全无悬空。
    std::shared_ptr<const MigrationLease> outliving_lease;
    {
        KVManager short_lived({
            .page_size = 4,
            .cache_namespace = "outlive",
            .groups = {CacheGroup::full()},
            .policy_factory = [wm] { return make_watermark_lru_policy(wm); },
            .pool_sizes = {4, 2},
            .group_pools = {{0, 1}},
            .pool_metas = {
                {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{1}},
                {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
            },
        });
        const auto tok = make_tokens(2000, 16);
        (void)match_req(short_lived, "s", tok);
        CHECK(test::prepare_one(short_lived, "s", 16));
        short_lived.confirm("s", tok);
        (void)short_lived.exchange({}, {}, std::array<std::string, 1>{"s"});
        auto res = short_lived.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
        CHECK(!res.migrations.empty());
        outliving_lease = res.migrations.front();
    }  // short_lived 先销毁，RollbackBridge 弱引用失效
    CHECK(outliving_lease->state() == MigrationLease::State::Pending);
    outliving_lease.reset();  // 晚于 KVManager 销毁，应安全无 UAF
}

// 6. 验证多池槽位的水位降级：TP=2 MLA (tp_shared=true) 折叠为 1 页共享 DRAM；CP=2 (tp_shared=false) 领 2 页 DRAM。
void multi_pool_tp_shared_and_cp_watermark_demotion() {
    const WatermarkConfig wm{
        .hbm_high_watermark = 0.75,
        .hbm_low_watermark = 0.50,
        .dram_high_watermark = 0.90,
        .dram_low_watermark = 0.50,
        .max_demote_per_step = 4,
        .max_drop_per_step = 4,
    };

    // 6a. TP=2 MLA（tp_shared=true）：每槽占 HBM_0 + HBM_1 共 2 页，降级折叠为 1 页共享 DRAM，且不因双池重复记账多选！
    KVManager tp2_mla({
        .page_size = 4,
        .cache_namespace = "tp2-mla",
        .groups = {CacheGroup::full()},
        .policy_factory = [wm] { return make_watermark_lru_policy(wm); },
        .pool_sizes = {2, 2, 4},
        .group_pools = {{0, 1, 2}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{2}},
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{2}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
        },
    });
    const auto tok8 = make_tokens(3000, 8);
    (void)match_req(tp2_mla, "m", tok8);
    CHECK(test::prepare_one(tp2_mla, "m", 8));  // 单域 TP=2：pool 0 和 pool 1 各领 2 页
    tp2_mla.confirm("m", tok8);
    (void)tp2_mla.exchange({}, {}, std::array<std::string, 1>{"m"});
    CHECK(tp2_mla.capacities()[0].free == 0 && tp2_mla.capacities()[1].free == 0 && tp2_mla.capacities()[2].free == 4);

    // 2/2 -> 目标 1/2，因此只需降级 1 个槽（而非重复算两池降级 2 个槽），且目标折叠为 1 页 DRAM！
    auto mla_demote = tp2_mla.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(mla_demote.migrations.size() == 1);
    CHECK(mla_demote.migrations[0]->src_pages().size() == 2);
    CHECK(mla_demote.migrations[0]->dst_pages().size() == 1 && mla_demote.migrations[0]->dst_pages()[0].pool_id == 2);
    CHECK(tp2_mla.capacities()[2].free == 3);

    const std::array<KVManager::MigrationCompletion, 1> mla_ok{{mla_demote.migrations[0], true}};
    CHECK(tp2_mla.exchange({}, {}, {}, mla_ok).migration_accepted == (std::vector<bool>{true}));
    // 落账后两个 TP HBM 池各腾出 1 页，DRAM 仅耗 1 页！
    CHECK(tp2_mla.capacities()[0].free == 1 && tp2_mla.capacities()[1].free == 1 && tp2_mla.capacities()[2].free == 3);

    // 6b. Dynamic CP=2（tp_shared=false）：跨 DP0/DP1 两分片各存不同 KV，降级至同一共享 DRAM 池须分配 2 页不同 DRAM 页；
    //     且当 DRAM 满池（仅 2 页）需要淘汰该 CP=2 叶槽时，应准确按 2 页记账腾挪出 2 页供下一条 CP=2 降级！
    KVManager cp2_non_shared({
        .page_size = 4,
        .cache_namespace = "cp2-shards",
        .groups = {CacheGroup::full()},
        .policy_factory = [wm] { return make_watermark_lru_policy(wm); },
        .pool_sizes = {2, 2, 2},  // DRAM 仅 2 页：恰好容纳 1 个 CP=2 双分片槽
        .group_pools = {{0, 1, 2}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{2}},
            {.tier = PoolTier::DeviceHBM, .domain_id = 1, .demote_pool = PoolId{2}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = false},
        },
    });
    const std::array<PoolId, 2> cp2_pools{0, 1};
    // 放入两条独立的 1 页 CP=2 链（都是可 Drop 叶槽），先降级第一条占满 DRAM(2/2)。
    const auto tok_cp0 = make_tokens(4000, 4);
    const auto tok_cp1 = make_tokens(4100, 4);
    const auto tok_cp2 = make_tokens(4200, 4);
    for (const auto& [id, tok] : std::array<std::pair<std::string, std::vector<std::int32_t>>, 2>{{
             {"c0", tok_cp0}, {"c1", tok_cp1}}}) {
        (void)match_req(cp2_non_shared, id, tok);
        CHECK(test::prepare_one(cp2_non_shared, id, 4, cp2_pools));
        cp2_non_shared.confirm(id, tok);
        (void)cp2_non_shared.exchange({}, {}, std::array<std::string, 1>{id});
    }

    auto cp_demote = cp2_non_shared.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(cp_demote.migrations.size() == 1);
    CHECK(cp_demote.migrations[0]->src_pages().size() == 2);
    CHECK(cp_demote.migrations[0]->dst_pages().size() == 2);
    CHECK(cp_demote.migrations[0]->dst_pages()[0].pool_id == 2 && cp_demote.migrations[0]->dst_pages()[1].pool_id == 2);
    CHECK(cp_demote.migrations[0]->dst_pages()[0].page_id != cp_demote.migrations[0]->dst_pages()[1].page_id);
    CHECK(cp2_non_shared.capacities()[2].free == 0);

    const std::array<KVManager::MigrationCompletion, 1> cp_ok{{cp_demote.migrations[0], true}};
    CHECK(cp2_non_shared.exchange({}, {}, {}, cp_ok).migration_accepted == (std::vector<bool>{true}));
    CHECK(cp2_non_shared.capacities()[0].free == 1 && cp2_non_shared.capacities()[1].free == 1 &&
          cp2_non_shared.capacities()[2].free == 0);

    // 再塞一条 CP=2 链把 HBM 填满 2/2；此时 DRAM 2/2 满且只存了 1 个占 2 页的 c0 槽 ->
    // plan_watermark Drop 掉 c0 必须准确记账释放 2 页 DRAM，从而当步立刻为 c1 颁发 2 页新降级租约！
    (void)match_req(cp2_non_shared, "c2", tok_cp2);
    CHECK(test::prepare_one(cp2_non_shared, "c2", 4, cp2_pools));
    cp2_non_shared.confirm("c2", tok_cp2);
    (void)cp2_non_shared.exchange({}, {}, std::array<std::string, 1>{"c2"});

    auto cp_demote2 = cp2_non_shared.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(cp_demote2.migrations.size() == 1 && cp_demote2.migrations[0]->dst_pages().size() == 2);
    const std::array<KVManager::MigrationCompletion, 1> cp_ok2{{cp_demote2.migrations[0], true}};
    CHECK(cp2_non_shared.exchange({}, {}, {}, cp_ok2).migration_accepted == (std::vector<bool>{true}));
    CHECK(cp2_non_shared.capacities()[0].free == 1 && cp2_non_shared.capacities()[1].free == 1 &&
          cp2_non_shared.capacities()[2].free == 0);
}

// 7. 验证 Step 2B L2 DRAM -> L1 HBM 升迁闭环：Full/SWA/KDA 混合升迁、多 DP 并发读 Pin 机会式切回、HBM 不足原子回退与失败不二次释放。
void dram_promote_lifecycle_concurrent_and_hybrid_groups() {
    // 7a. Full + SWA + KDA 混合组：Demote 至共享 DRAM -> 命中后 prepare() 原子升迁回 HBM -> 结算切回热 HBM。
    const WatermarkConfig wm{
        .hbm_high_watermark = 0.20,
        .hbm_low_watermark = 0.0,
        .dram_high_watermark = 0.95,
        .dram_low_watermark = 0.80,
        .max_demote_per_step = 8,
        .max_drop_per_step = 4,
    };
    KVManager hybrid({
        .page_size = 4,
        .cache_namespace = "hybrid-promote",
        .groups = {CacheGroup::full(), CacheGroup::swa(4), CacheGroup::kda(4)},
        .policy_factory = [wm] { return make_watermark_lru_policy(wm); },
        .pool_sizes = {6, 8, 6, 8, 4, 4},  // (HBM, DRAM) × 3 组
        .group_pools = {{0, 1}, {2, 3}, {4, 5}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{1}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{3}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{5}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
        },
    });
    const auto tok8 = make_tokens(6000, 8);
    // 预热 Full(2页) + SWA(2页) + KDA(1个 checkpoint 在 end=8)。
    const std::array<PendingKV::Target, 1> kda_targets{{{2, 8, {}}}};
    auto g0 = hybrid.exchange(std::array{KVManager::Request{"seed", tok8, kda_targets}});
    CHECK(test::prepare_one(hybrid, "seed", 8));
    hybrid.confirm("seed", tok8);
    const auto kda_page = hybrid.find_request("seed")->groups[2].slot(0)[0];
    CHECK(hybrid.exchange({}, std::array{KVManager::Completion{g0.grants[0].pending, 0, {kda_page}}},
                          std::array<std::string, 1>{"seed"})
              .accepted[0]);
    g0.grants.clear();
    // 确认 3 组 HBM 均被占（Full 2, SWA 2, KDA 1）。
    CHECK(hybrid.capacities()[0].used() == 2 && hybrid.capacities()[2].used() == 2 && hybrid.capacities()[4].used() == 1);

    // 水位 Demote 将 3 组全部冷页降入各自 DRAM（Full 2, SWA 2, KDA 1 -> 共 5 条 Demote 租约）。
    auto dem = hybrid.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(dem.migrations.size() == 5);
    std::vector<KVManager::MigrationCompletion> dem_done;
    for (const auto& l : dem.migrations) {
        CHECK(l->kind() == MigrationLease::Kind::Demote);
        dem_done.push_back({l, true});
    }
    (void)hybrid.exchange({}, {}, {}, dem_done);
    CHECK(hybrid.capacities()[0].used() == 0 && hybrid.capacities()[2].used() == 0 && hybrid.capacities()[4].used() == 0);
    CHECK(hybrid.capacities()[1].used() == 2 && hybrid.capacities()[3].used() == 2 && hybrid.capacities()[5].used() == 1);

    // 新请求命中全部 8 token（均位于 DRAM）：不传 promotions 必须 fail-fast！
    const auto tok12 = make_tokens(6000, 12);
    auto hit = match_req(hybrid, "r1", tok12);
    CHECK(hit.matched_tokens == 8);
    hit.pin.reset();  // 释放测试侧额外拷贝，与 Scheduler 行为一致。
    bool threw_no_out = false;
    try {
        (void)test::prepare_one(hybrid, "r1", 12);
    } catch (const std::logic_error&) {
        threw_no_out = true;
    }
    CHECK(threw_no_out);

    // 传入 promotions：Full 升迁 2 页 + 新 1 页；SWA 仅窗口内 1 页升迁 + 新 1 页；KDA 升迁 restore_from 1 页 + 新 working 1 页。
    std::vector<std::shared_ptr<const MigrationLease>> promos;
    CHECK(test::prepare_one(hybrid, "r1", 12, {}, &promos));
    CHECK(promos.size() == 4);  // Full:2 + SWA:1 + KDA:1
    for (const auto& l : promos) {
        CHECK(l->kind() == MigrationLease::Kind::Promote);
        CHECK(hybrid.pool_tier(l->src_pages()[0].pool_id) == PoolTier::HostDRAM);
        CHECK(hybrid.pool_tier(l->dst_pages()[0].pool_id) == PoolTier::DeviceHBM);
    }
    // 确认 RequestKV 中全部页已原地切换为 HBM（KvDeltaPlanner 零感知 DRAM）。
    const auto* r1_kv = hybrid.find_request("r1");
    CHECK(r1_kv->groups[0].slot(0)[0].pool_id == 0 && r1_kv->groups[0].slot(1)[0].pool_id == 0 &&
          r1_kv->groups[0].slot(2)[0].pool_id == 0);
    CHECK(r1_kv->groups[1].slot(1)[0].pool_id == 2 && r1_kv->groups[1].slot(2)[0].pool_id == 2);
    CHECK(r1_kv->groups[2].restore_from()[0].pool_id == 4 && r1_kv->groups[2].slot(0)[0].pool_id == 4);

    // 结算全部 Promote：无并发读 -> 机会式切回热 HBM，对应 DRAM 页立即释放！
    std::vector<KVManager::MigrationCompletion> pro_done;
    for (const auto& l : promos) pro_done.push_back({l, true});
    const auto pro_res = hybrid.exchange({}, {}, {}, pro_done);
    CHECK(std::ranges::all_of(pro_res.migration_accepted, [](bool ok) { return ok; }));
    // Full 2 页、SWA 窗口页(idx 1)、KDA checkpoint 已切回 HBM 并释放 DRAM（SWA 过期页 idx 0 留在 DRAM）。
    CHECK(hybrid.capacities()[1].used() == 0 && hybrid.capacities()[3].used() == 1 && hybrid.capacities()[5].used() == 0);
    hybrid.confirm("r1", tok12);
    (void)hybrid.exchange({}, {}, std::array<std::string, 1>{"r1"});

    // 下一条请求再命中 tok8（KDA 未发布 end=12 快照，因此 3 组共同可恢复前缀为 8 token）：已全部在 L1 HBM，prepare() 产出 0 条 Promote 租约！
    auto hit2 = match_req(hybrid, "r2", tok12);
    CHECK(hit2.matched_tokens == 8);
    hit2.pin.reset();
    std::vector<std::shared_ptr<const MigrationLease>> promos2;
    CHECK(test::prepare_one(hybrid, "r2", 12, {}, &promos2));
    CHECK(promos2.empty());
    (void)hybrid.exchange({}, {}, std::array<std::string, 1>{"r2"});

    // 7b. 多 DP 同一步并发 Promote 同一共享 DRAM 页 + 7c. HBM 不足原子回退与失败不二次释放。
    KVManager multi_dp({
        .page_size = 4,
        .cache_namespace = "dp-concurrent-promote",
        .groups = {CacheGroup::full()},
        .policy_factory = [wm] { return make_watermark_lru_policy(wm); },
        .pool_sizes = {2, 4, 2},  // pool 0: DP0 HBM(2), pool 1: Shared DRAM(4), pool 2: DP1 HBM(2)
        .group_pools = {{0, 1, 2}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{1}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true},
            {.tier = PoolTier::DeviceHBM, .domain_id = 1, .demote_pool = PoolId{1}},
        },
    });
    const auto tok4 = make_tokens(7000, 4);
    const std::array<PoolId, 1> dp0_hbm{0};
    const std::array<PoolId, 1> dp1_hbm{2};
    const std::array<PoolId, 2> dp0_allow{0, 1};
    const std::array<PoolId, 2> dp1_allow{2, 1};
    (void)multi_dp.exchange(std::array{KVManager::Request{"s0", tok4, {}, dp0_allow}});
    CHECK(test::prepare_one(multi_dp, "s0", 4, dp0_hbm));
    multi_dp.confirm("s0", tok4);
    (void)multi_dp.exchange({}, {}, std::array<std::string, 1>{"s0"});
    auto d0 = multi_dp.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(d0.migrations.size() == 1);
    (void)multi_dp.exchange({}, {}, {}, std::array{KVManager::MigrationCompletion{d0.migrations[0], true}});
    CHECK(multi_dp.capacities()[0].free == 2 && multi_dp.capacities()[1].used() == 1 &&
          multi_dp.capacities()[2].free == 2);

    // 同一步中 DP0("a") 与 DP1("b") 并发命中同一共享 DRAM 页并各自升迁到本域 HBM。
    const auto tok8_p = make_tokens(7000, 8);
    auto g_ab = multi_dp.exchange(std::array{
        KVManager::Request{"a", tok8_p, {}, dp0_allow},
        KVManager::Request{"b", tok8_p, {}, dp1_allow},
    });
    CHECK(g_ab.grants[0].matched_tokens == 4 && g_ab.grants[1].matched_tokens == 4);
    g_ab.grants.clear();

    // 先测 HBM 不足原子回退：要求 target_tokens=12（需 1 升迁 + 2 新页 = 3 > HBM 容量 2）必须失败且零副作用！
    std::vector<std::shared_ptr<const MigrationLease>> failed_p;
    CHECK(!test::prepare_one(multi_dp, "a", 12, dp0_hbm, &failed_p));
    CHECK(failed_p.empty() && multi_dp.capacities()[0].free == 2 && multi_dp.find_request("a")->groups[0].slot(0)[0].pool_id == 1);

    // 正常并发升迁（各需 1 升迁 + 1 新页 = 2 == HBM 容量）。
    std::vector<std::shared_ptr<const MigrationLease>> pa_leases;
    std::vector<std::shared_ptr<const MigrationLease>> pb_leases;
    CHECK(test::prepare_one(multi_dp, "a", 8, dp0_hbm, &pa_leases));
    CHECK(test::prepare_one(multi_dp, "b", 8, dp1_hbm, &pb_leases));
    CHECK(pa_leases.size() == 1 && pb_leases.size() == 1);
    CHECK(multi_dp.capacities()[0].free == 0 && multi_dp.capacities()[2].free == 0 && multi_dp.capacities()[1].used() == 1);

    // 结算 a（pins==2，保留 DRAM 副本）；再结算 b（pins==1，机会式切回 DP1 HBM 并释放 DRAM）。
    const auto sa = multi_dp.exchange({}, {}, {}, std::array{KVManager::MigrationCompletion{pa_leases[0], true}});
    CHECK(sa.migration_accepted == (std::vector<bool>{true}) && pa_leases[0]->state() == MigrationLease::State::Committed);
    CHECK(multi_dp.capacities()[1].used() == 1);

    const auto sb = multi_dp.exchange({}, {}, {}, std::array{KVManager::MigrationCompletion{pb_leases[0], true}});
    CHECK(sb.migration_accepted == (std::vector<bool>{true}) && pb_leases[0]->state() == MigrationLease::State::Committed);
    CHECK(multi_dp.capacities()[1].used() == 0);  // DRAM 已释放！

    // 退场两请求：DP0 HBM 2 页全部释放，DP1 HBM 留 1 页已切回的前缀页（DRAM 0 页），零泄漏！
    (void)multi_dp.exchange({}, {}, std::array<std::string, 2>{"a", "b"});
    CHECK(multi_dp.capacities()[0].free == 2 && multi_dp.capacities()[1].used() == 0 &&
          multi_dp.capacities()[2].used() == 1);

    // 7c. 验证 Promote H2D 失败时不误释放 RequestKV HBM 页，请求退场后全额归还且 DRAM 完好。
    auto d1 = multi_dp.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(d1.migrations.size() == 1);
    (void)multi_dp.exchange({}, {}, {}, std::array{KVManager::MigrationCompletion{d1.migrations[0], true}});
    auto g_fail = multi_dp.exchange(std::array{KVManager::Request{"f", tok8_p, {}, dp0_allow}});
    g_fail.grants.clear();
    std::vector<std::shared_ptr<const MigrationLease>> pf;
    CHECK(test::prepare_one(multi_dp, "f", 8, dp0_hbm, &pf));
    CHECK(pf.size() == 1 && multi_dp.capacities()[0].free == 0);
    // 上报 H2D 失败：仅解锁源 DRAM pin，不双重释放 RequestKV 的 HBM 页；待请求 f 退出时统一归还。
    const auto sf = multi_dp.exchange({}, {}, {}, std::array{KVManager::MigrationCompletion{pf[0], false}});
    CHECK(sf.migration_accepted == (std::vector<bool>{true}) && pf[0]->state() == MigrationLease::State::Aborted);
    CHECK(multi_dp.capacities()[0].free == 0 && multi_dp.capacities()[1].used() == 1);
    (void)multi_dp.exchange({}, {}, std::array<std::string, 1>{"f"});
    CHECK(multi_dp.capacities()[0].free == 2 && multi_dp.capacities()[1].used() == 1);
}

// 8. 验证 HiSparse 四组拓扑（MLA HostPrimary + Idx 无 L2 HBM + KDA HBM/L2 + SWA HBM/L2）下的水位协同：
//    MLA 主池与无 L2 的 Indexer K 均不被 Watermark 提前 Drop，仅 KDA/SWA 平滑 Demote 到 L2 且命中时仅 KDA/SWA Promote。
void hisparse_kda_swa_l2_watermark_and_promote() {
    const WatermarkConfig wm{
        .hbm_high_watermark = 0.20,
        .hbm_low_watermark = 0.0,
        .dram_high_watermark = 0.50,
        .dram_low_watermark = 0.0,
        .max_demote_per_step = 8,
        .max_drop_per_step = 4,
    };
    // Pool 0: G0 MLA (HostDRAM primary, 无 L2)
    // Pool 1: G1 Indexer K (DeviceHBM, 无 L2)
    // Pool 2/3: G2 KDA (DeviceHBM + L2 HostDRAM)
    // Pool 4/5: G3 SWA (DeviceHBM + L2 HostDRAM)
    KVManager mgr({
        .page_size = 4,
        .cache_namespace = "hisparse-l2-kda-swa",
        .groups = {CacheGroup::full(), CacheGroup::full(), CacheGroup::kda(4), CacheGroup::swa(4)},
        .policy_factory = [wm] { return make_watermark_lru_policy(wm); },
        .pool_sizes = {2, 2, 2, 2, 2, 2},
        .group_pools = {{0}, {1}, {2, 3}, {4, 5}},
        .pool_metas = {
            {.tier = PoolTier::HostDRAM, .domain_id = 0, .tp_shared = true, .is_host_primary = true},
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .tp_shared = true},
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{3}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0},
            {.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{5}},
            {.tier = PoolTier::HostDRAM, .domain_id = 0},
        },
    });
    const std::array<PoolId, 4> target_primary{0, 1, 2, 4};
    const std::array<PoolId, 6> allowed_all{0, 1, 2, 3, 4, 5};
    const auto tok8 = make_tokens(8000, 8);

    // 预热 2 页（8 token）：MLA 主池 2/2 (100% > dram_high=50%)、Idx HBM 2/2 (100% > hbm_high=20%)、KDA 1/2、SWA 2/2。
    const std::array<PendingKV::Target, 1> kda_target{{{2, 8, {}}}};
    auto g0 = mgr.exchange(std::array{KVManager::Request{"seed", tok8, kda_target, allowed_all}});
    CHECK(test::prepare_one(mgr, "seed", 8, target_primary));
    mgr.confirm("seed", tok8);
    const auto kda_page = mgr.find_request("seed")->groups[2].slot(0)[0];
    CHECK(mgr.exchange({}, std::array{KVManager::Completion{g0.grants[0].pending, 0, {kda_page}}},
                       std::array<std::string, 1>{"seed"})
              .accepted[0]);
    g0.grants.clear();
    CHECK(mgr.capacities()[0].used() == 2 && mgr.capacities()[1].used() == 2 &&
          mgr.capacities()[2].used() == 1 && mgr.capacities()[4].used() == 2);

    // 触发 plan_watermark=true：
    // - MLA 主池(100% > 50%) 与无 L2 的 Indexer K(100% > 20%) 均绝不被 Drop；
    // - 仅 KDA(1 槽) + SWA(2 页) 产出 3 条 Demote 租约！
    auto dem = mgr.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(dem.migrations.size() == 3);
    std::vector<KVManager::MigrationCompletion> dem_done;
    for (const auto& l : dem.migrations) {
        CHECK(l->kind() == MigrationLease::Kind::Demote);
        const auto sp = l->src_pages()[0].pool_id;
        CHECK(sp == PoolId{2} || sp == PoolId{4});
        dem_done.push_back({l, true});
    }
    (void)mgr.exchange({}, {}, {}, dem_done);
    CHECK(mgr.capacities()[0].used() == 2 && mgr.capacities()[1].used() == 2);  // MLA & Idx 完好无损！
    CHECK(mgr.capacities()[2].used() == 0 && mgr.capacities()[3].used() == 1);  // KDA 已降级到 L2！
    CHECK(mgr.capacities()[4].used() == 0 && mgr.capacities()[5].used() == 2);  // SWA 已降级到 L2！

    // 新请求命中全部 8 token（MLA 在 HostPrimary、Idx 在 HBM、KDA/SWA 在 L2）：
    // prepare() 仅对 KDA(1) + SWA 窗口页(1) 产出 2 条 Promote，绝不对 MLA 主池 Promote！
    const auto tok12 = make_tokens(8000, 12);
    auto hit = mgr.exchange(std::array{KVManager::Request{"r1", tok12, {}, allowed_all}});
    CHECK(hit.grants[0].matched_tokens == 8);
    hit.grants.clear();
    std::vector<std::shared_ptr<const MigrationLease>> promos;
    CHECK(test::prepare_one(mgr, "r1", 8, target_primary, &promos));
    CHECK(promos.size() == 2);  // 仅 KDA(restore_from:1) + SWA(窗口页 idx=1:1)
    for (const auto& l : promos) {
        CHECK(l->kind() == MigrationLease::Kind::Promote);
        const auto dp = l->dst_pages()[0].pool_id;
        CHECK(dp == PoolId{2} || dp == PoolId{4});
    }
    const auto* r1_kv = mgr.find_request("r1");
    CHECK(r1_kv->groups[0].slot(0)[0].pool_id == 0 && r1_kv->groups[0].slot(1)[0].pool_id == 0);  // MLA 仍留 HostPrimary
    CHECK(r1_kv->groups[1].slot(0)[0].pool_id == 1 && r1_kv->groups[1].slot(1)[0].pool_id == 1);  // Idx 仍留 HBM
    CHECK(r1_kv->groups[2].restore_from()[0].pool_id == 2 && r1_kv->groups[2].slot(0)[0].pool_id == 2);
    CHECK(r1_kv->groups[3].slot(1)[0].pool_id == 4);

    std::vector<KVManager::MigrationCompletion> pro_done;
    for (const auto& l : promos) pro_done.push_back({l, true});
    (void)mgr.exchange({}, {}, std::array<std::string, 1>{"r1"}, pro_done);
    // 再次触发 plan_watermark：KDA(pool 2) 1/2 (50% > 20%) 与 SWA(pool 4) 1/2 (50% > 20%) 再次平滑 Demote。
    auto dem2 = mgr.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(dem2.migrations.size() == 2);
    std::vector<KVManager::MigrationCompletion> dem2_done;
    for (const auto& l : dem2.migrations) dem2_done.push_back({l, true});
    (void)mgr.exchange({}, {}, {}, dem2_done);
    CHECK(mgr.capacities()[5].used() == 2);  // L2 SWA 2/2 (100% > dram_high=50%)
    // 下轮 plan_watermark：L2 SWA (is_host_primary=false) 超过 50% 正常 Drop，而 MLA 主池 (is_host_primary=true) 与 Idx 仍 2/2 不动！
    auto drop_l2 = mgr.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(drop_l2.migrations.empty());
    CHECK(mgr.capacities()[5].used() == 0 && mgr.capacities()[0].used() == 2 && mgr.capacities()[1].used() == 2);
}

}  // namespace

int main() {
    kv_allocator_pool_tiers_and_validation();
    prepare_with_target_pools_and_default_hbm_only();
    per_pool_lru_eviction_isolates_domains();
    prefix_manager_relocate_guards_and_non_lru_pin();
    migration_lease_full_lifecycle_via_exchange();
    multi_pool_tp_shared_and_cp_watermark_demotion();
    dram_promote_lifecycle_concurrent_and_hybrid_groups();
    hisparse_kda_swa_l2_watermark_and_promote();
    return 0;
}
