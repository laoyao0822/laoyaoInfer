#include "../check.h"
#include "scheduler/routing/dp_load_balancer.h"

#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace laoyao::infer;

namespace {

template <class Op>
bool throws_invalid_arg(Op&& op) {
    try {
        op();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

DomainLoad make_domain(std::size_t id, std::size_t reqs, std::size_t tokens, std::size_t free_pages,
                       std::size_t total_pages, double ema_us = 0.0) {
    return DomainLoad{
        .domain_id = id,
        .active_requests = reqs,
        .active_tokens = tokens,
        .hbm_free_pages = free_pages,
        .hbm_total_pages = total_pages,
        .ema_step_latency_us = ema_us,
    };
}

void rejects_empty_domains_and_invalid_config() {
    CHECK(throws_invalid_arg([] { (void)DpLoadBalancer(InstanceRole::Prefill, DpBalancePolicy::PrefixAffinity, {.hbm_high_watermark = 0.0}); }));
    CHECK(throws_invalid_arg([] { (void)DpLoadBalancer(InstanceRole::Prefill, DpBalancePolicy::PrefixAffinity, {.hbm_high_watermark = 1.1}); }));
    CHECK(throws_invalid_arg([] {
        (void)DpLoadBalancer(InstanceRole::Prefill, DpBalancePolicy::PrefixAffinity,
                             {.hbm_high_watermark = std::numeric_limits<double>::quiet_NaN()});
    }));
    CHECK(throws_invalid_arg([] { (void)DpLoadBalancer(InstanceRole::Prefill, DpBalancePolicy::PrefixAffinity, {.prefill_prefix_weight = -0.1}); }));
    CHECK(throws_invalid_arg([] { (void)DpLoadBalancer(InstanceRole::Prefill, DpBalancePolicy::PrefixAffinity, {.decode_prefix_weight = 1.5}); }));

    DpLoadBalancer lb;
    const std::vector<DomainLoad> empty;
    CHECK(throws_invalid_arg([&] { (void)lb.select_domain(empty); }));
    CHECK(throws_invalid_arg([&] { (void)lb.select_domains(empty, {}); }));

    // 单 DP 快速路径直接返回该域 domain_id。
    const std::vector<DomainLoad> single{make_domain(0, 5, 1024, 10, 100, 500.0)};
    CHECK(lb.select_domain(single) == 0);
    const std::vector<RouteRequest> three(3, {.prompt_tokens = 64});
    CHECK(lb.select_domains(single, three) == (std::vector<std::size_t>{0, 0, 0}));
}

void round_robin_rotates_regardless_of_load() {
    DpLoadBalancer lb(InstanceRole::Prefill, DpBalancePolicy::RoundRobin);
    const std::vector<DomainLoad> domains{
        make_domain(0, 50, 50000, 1, 100, 9000.0),
        make_domain(1, 0, 0, 100, 100, 10.0),
        make_domain(2, 10, 1000, 80, 100, 100.0),
    };
    CHECK(lb.select_domain(domains) == 0);
    CHECK(lb.select_domain(domains) == 1);
    const std::vector<RouteRequest> batch(4, {.prompt_tokens = 128});
    CHECK(lb.select_domains(domains, batch) == (std::vector<std::size_t>{2, 0, 1, 2}));
}

void least_loaded_avoids_busy_slow_and_high_watermark_domains() {
    DpLoadBalancer lb(InstanceRole::Prefill, DpBalancePolicy::LeastLoaded);

    // 1) 活跃 token 偏斜：选负载最轻的 DP 1。
    const std::vector<DomainLoad> token_skew{
        make_domain(0, 4, 4000, 60, 100, 200.0),
        make_domain(1, 1, 200, 60, 100, 200.0),
    };
    CHECK(lb.select_domain(token_skew) == 1);

    // 2) 仅步耗时 EMA 偏斜：避开慢域 DP 0，选快域 DP 1。
    const std::vector<DomainLoad> ema_skew{
        make_domain(0, 2, 500, 60, 100, 3000.0),
        make_domain(1, 2, 500, 60, 100, 400.0),
    };
    CHECK(lb.select_domain(ema_skew) == 1);

    // 3) HBM 高水位避让：DP 0 虽然当前 0 活跃请求但显存已达 92% >= 90%，应避开选 DP 1。
    const std::vector<DomainLoad> hbm_guard{
        make_domain(0, 0, 0, 8, 100, 100.0),
        make_domain(1, 10, 8000, 50, 100, 500.0),
    };
    CHECK(lb.select_domain(hbm_guard) == 1);

    // 4) 全域均超 HBM 高水位：选剩余空闲页最多的 DP 2，绝不卡死。
    const std::vector<DomainLoad> all_high{
        make_domain(0, 1, 100, 2, 100, 100.0),
        make_domain(1, 1, 100, 5, 100, 100.0),
        make_domain(2, 1, 100, 9, 100, 100.0),
    };
    CHECK(lb.select_domain(all_high) == 2);

    // 5) 负载完全相同时平手轮询，不永远打 DP 0。
    DpLoadBalancer tie_lb(InstanceRole::Decode, DpBalancePolicy::LeastLoaded);
    const std::vector<DomainLoad> idle{
        make_domain(0, 0, 0, 100, 100, 0.0),
        make_domain(1, 0, 0, 100, 100, 0.0),
    };
    CHECK(tie_lb.select_domain(idle) == 0);
    CHECK(tie_lb.select_domain(idle) == 1);
    CHECK(tie_lb.select_domain(idle) == 0);
}

void prefix_affinity_prefill_vs_decode_and_overload_spillover() {
    DpLoadBalancer prefill_lb(InstanceRole::Prefill, DpBalancePolicy::PrefixAffinity);
    DpLoadBalancer decode_lb(InstanceRole::Decode, DpBalancePolicy::PrefixAffinity);

    // 1) Prefill 负载均衡时，80% 前缀命中 DP 1 自动亲和选 DP 1（即便游标在 DP 0）。
    const std::vector<DomainLoad> balanced{
        make_domain(0, 2, 1000, 60, 100, 500.0),
        make_domain(1, 2, 1000, 60, 100, 500.0),
    };
    const std::array<std::size_t, 2> hit_dp1{0, 800};
    CHECK(prefill_lb.select_domain(balanced, {.prompt_tokens = 1000, .prefix_hit_tokens_by_domain = hit_dp1}) == 1);

    // 2) Prefill 热点域过载：DP 1 有 50% 前缀命中，但满载/高显存/慢步，应自动溢出到空闲 DP 0。
    const std::vector<DomainLoad> overloaded_dp1{
        make_domain(0, 0, 0, 95, 100, 100.0),
        make_domain(1, 20, 12000, 15, 100, 4000.0),
    };
    const std::array<std::size_t, 2> half_hit_dp1{0, 500};
    CHECK(prefill_lb.select_domain(overloaded_dp1, {.prompt_tokens = 1000, .prefix_hit_tokens_by_domain = half_hit_dp1}) == 0);

    // 3) HBM 高水位优先于前缀亲和：即便 DP 1 命中 100%（甚至传超过 prompt 的值也能安全截断），95% 显存仍溢出到 DP 0。
    const std::vector<DomainLoad> high_hbm_dp1{
        make_domain(0, 5, 3000, 60, 100, 500.0),
        make_domain(1, 1, 500, 5, 100, 500.0),
    };
    const std::array<std::size_t, 2> full_hit_dp1{0, 2000};
    CHECK(prefill_lb.select_domain(high_hbm_dp1, {.prompt_tokens = 1000, .prefix_hit_tokens_by_domain = full_hit_dp1}) == 0);

    // 4) 角色差异：同一中等负载快照下（DP 1 稍忙但命中 80% 前缀），Prefill 选亲和域 DP 1，Decode 更看重均衡选 DP 0。
    const std::vector<DomainLoad> moderate_skew{
        make_domain(0, 1, 500, 80, 100, 200.0),
        make_domain(1, 4, 2000, 50, 100, 600.0),
    };
    const RouteRequest req{.prompt_tokens = 1000, .prefix_hit_tokens_by_domain = hit_dp1};
    CHECK(prefill_lb.select_domain(moderate_skew, req) == 1);
    CHECK(decode_lb.select_domain(moderate_skew, req) == 0);
}

void select_domains_batch_virtual_load_prevents_thundering_herd() {
    DpLoadBalancer lb(InstanceRole::Prefill, DpBalancePolicy::LeastLoaded);
    // DP 0 起始较轻（1 req / 100 tok），DP 1 稍重（2 req / 200 tok）；同批 4 条请求必须均匀打散而非全挤向 DP 0。
    const std::vector<DomainLoad> domains{
        make_domain(0, 1, 100, 50, 100, 200.0),
        make_domain(1, 2, 200, 50, 100, 200.0),
    };
    const std::vector<RouteRequest> batch(4, {.prompt_tokens = 100, .estimated_new_pages = 2});
    CHECK(lb.select_domains(domains, batch) == (std::vector<std::size_t>{0, 1, 0, 1}));

    // 虚拟 HBM 扣减联动高水位：DP 0 剩 15/100 页（85% < 90%），R1 亲和落 DP 0 扣 6 页后跨过 90% 红线，
    // 同批 R2 即便同样 100% 命中 DP 0 也会立刻溢出到 DP 1！
    DpLoadBalancer aff_lb(InstanceRole::Prefill, DpBalancePolicy::PrefixAffinity);
    const std::vector<DomainLoad> near_watermark{
        make_domain(0, 1, 100, 15, 100, 200.0),
        make_domain(1, 1, 100, 50, 100, 200.0),
    };
    const std::array<std::size_t, 2> full_hit_dp0{512, 0};
    const std::vector<RouteRequest> hbm_batch{
        {.prompt_tokens = 512, .estimated_new_pages = 6, .prefix_hit_tokens_by_domain = full_hit_dp0},
        {.prompt_tokens = 512, .estimated_new_pages = 6, .prefix_hit_tokens_by_domain = full_hit_dp0},
    };
    CHECK(aff_lb.select_domains(near_watermark, hbm_batch) == (std::vector<std::size_t>{0, 1}));
}

}  // namespace

int main() {
    rejects_empty_domains_and_invalid_config();
    round_robin_rotates_regardless_of_load();
    least_loaded_avoids_busy_slow_and_high_watermark_domains();
    prefix_affinity_prefill_vs_decode_and_overload_spillover();
    select_domains_batch_virtual_load_prevents_thundering_herd();
    return 0;
}
