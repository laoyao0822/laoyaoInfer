#pragma once

#include "config/groups/scheduler_args.h"
#include "config/instance_role.h"
#include "monitor/load_snapshot.h"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace laoyao::infer {

// 单条待路由请求的只读特征（仅传递路由决策所需信号，不耦合 Request / KVManager）。
struct RouteRequest {
    std::size_t prompt_tokens = 0;
    std::size_t estimated_new_pages = 0;
    // 下标与传入 domains 对应，记录各域 HBM 上已缓存的连续前缀 token 数；留空表示无命中信息。
    std::span<const std::size_t> prefix_hit_tokens_by_domain = {};
};

// 多 DP 域负载均衡参数（带清晰生产默认值，构造期 fail-fast 校验合法性）。
struct DpBalanceConfig {
    double hbm_high_watermark = 0.90;
    double prefill_prefix_weight = 0.50;
    double decode_prefix_weight = 0.15;

    bool operator==(const DpBalanceConfig&) const = default;
};

// 单共享域多 DP 实例的新请求路由均衡器（零依赖 InstanceMonitor 与 KVManager）：
// - 消费控制线程零锁传入的 span<const DomainLoad>；
// - 支持 RoundRobin / LeastLoaded / PrefixAffinity 三种策略，区分 Prefill 与 Decode 权重；
// - 批量接口 select_domains() 通过虚拟负载投影避免同步突发流量惊群。
class DpLoadBalancer {
public:
    explicit DpLoadBalancer(InstanceRole role = InstanceRole::Prefill,
                            DpBalancePolicy policy = DpBalancePolicy::PrefixAffinity, DpBalanceConfig config = {});

    [[nodiscard]] std::size_t select_domain(std::span<const DomainLoad> domains, const RouteRequest& request = {});
    [[nodiscard]] std::vector<std::size_t> select_domains(std::span<const DomainLoad> domains,
                                                          std::span<const RouteRequest> requests,
                                                          std::span<const std::size_t> remaining_slots = {});

    [[nodiscard]] InstanceRole role() const noexcept { return role_; }
    [[nodiscard]] DpBalancePolicy policy() const noexcept { return policy_; }
    [[nodiscard]] const DpBalanceConfig& config() const noexcept { return config_; }

private:
    std::optional<std::size_t> pick_index(std::span<const DomainLoad> domains, const RouteRequest& request,
                                          std::span<const std::size_t> remaining_slots = {});

    InstanceRole role_;
    DpBalancePolicy policy_;
    DpBalanceConfig config_;
    std::size_t rr_cursor_ = 0;
};

}  // namespace laoyao::infer
