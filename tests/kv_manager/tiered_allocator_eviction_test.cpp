#include "../scheduler/check.h"
#include "kv_manager/kv_manager.h"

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

    // 自动推断若将某个组只映射到 HostDRAM（无 DeviceHBM），构造阶段即应报错。
    expect_throw([&] {
        KVManager bad_mgr({
            .page_size = 4,
            .cache_namespace = "no-hbm-group",
            .groups = {CacheGroup::full(), CacheGroup::swa(8)},
            .pool_sizes = {4, 4},
            .pool_metas = {{.tier = PoolTier::DeviceHBM}, {.tier = PoolTier::HostDRAM}},
        });
        (void)bad_mgr;
    });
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
    CHECK(mgr.prepare("A", 8, dp0));
    CHECK(mgr.capacities()[0].free == 2 && mgr.capacities()[1].free == 4 && mgr.capacities()[2].free == 8);

    (void)match_req(mgr, "B", tok_b);
    const std::array<PoolId, 1> dp1{1};
    CHECK(mgr.prepare("B", 8, dp1));
    CHECK(mgr.capacities()[0].free == 2 && mgr.capacities()[1].free == 2 && mgr.capacities()[2].free == 8);

    // Dynamic CP=2 跨 {0, 1} 原子领页，仍不触碰 DRAM(pool 2)。
    (void)match_req(mgr, "C", tok_c);
    const std::array<PoolId, 2> cp2{0, 1};
    CHECK(mgr.prepare("C", 4, cp2));
    CHECK(mgr.capacities()[0].free == 1 && mgr.capacities()[1].free == 1 && mgr.capacities()[2].free == 8);
    CHECK(mgr.find_request("C")->groups[0].slot(0).size() == 2);

    // 多 DP 实例漏传 target_pools 必须抛异常，防止静默在全部 DP 域双倍分配。
    const auto tok_e = make_tokens(300, 4);
    (void)match_req(mgr, "E", tok_e);
    expect_throw([&] { (void)mgr.prepare("E", 4); });
    expect_throw([&] {
        const std::array<PoolId, 1> oob{9};
        (void)mgr.prepare("E", 4, oob);
    });
    expect_throw([&] {
        const std::array<PoolId, 2> dup{0, 0};
        (void)mgr.prepare("E", 4, dup);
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
    CHECK(tp2_single_dp.prepare("D", 4));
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
    CHECK(mgr.prepare("old-dp1", 8, dp1));
    mgr.confirm("old-dp1", tok_dp1);
    (void)mgr.exchange({}, {}, std::array<std::string, 1>{"old-dp1"});

    (void)match_req(mgr, "new-dp0", tok_dp0);
    CHECK(mgr.prepare("new-dp0", 8, dp0));
    mgr.confirm("new-dp0", tok_dp0);
    (void)mgr.exchange({}, {}, std::array<std::string, 1>{"new-dp0"});
    CHECK(mgr.capacities()[0].free == 0 && mgr.capacities()[1].free == 0);

    (void)match_req(mgr, "fresh-dp0", tok_new);
    CHECK(mgr.prepare("fresh-dp0", 4, dp0));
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
    CHECK(mgr.prepare("seed", 16));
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
    CHECK(mgr2.prepare("x", 16));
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
        CHECK(mgr3.prepare(id, 4));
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
    CHECK(mgr3.prepare("p4", 4));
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
        CHECK(short_lived.prepare("s", 16));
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
    CHECK(tp2_mla.prepare("m", 8));  // 单域 TP=2：pool 0 和 pool 1 各领 2 页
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
        CHECK(cp2_non_shared.prepare(id, 4, cp2_pools));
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
    CHECK(cp2_non_shared.prepare("c2", 4, cp2_pools));
    cp2_non_shared.confirm("c2", tok_cp2);
    (void)cp2_non_shared.exchange({}, {}, std::array<std::string, 1>{"c2"});

    auto cp_demote2 = cp2_non_shared.exchange({}, {}, {}, {}, /*plan_watermark=*/true);
    CHECK(cp_demote2.migrations.size() == 1 && cp_demote2.migrations[0]->dst_pages().size() == 2);
    const std::array<KVManager::MigrationCompletion, 1> cp_ok2{{cp_demote2.migrations[0], true}};
    CHECK(cp2_non_shared.exchange({}, {}, {}, cp_ok2).migration_accepted == (std::vector<bool>{true}));
    CHECK(cp2_non_shared.capacities()[0].free == 1 && cp2_non_shared.capacities()[1].free == 1 &&
          cp2_non_shared.capacities()[2].free == 0);
}

}  // namespace

int main() {
    kv_allocator_pool_tiers_and_validation();
    prepare_with_target_pools_and_default_hbm_only();
    per_pool_lru_eviction_isolates_domains();
    prefix_manager_relocate_guards_and_non_lru_pin();
    migration_lease_full_lifecycle_via_exchange();
    multi_pool_tp_shared_and_cp_watermark_demotion();
    return 0;
}
