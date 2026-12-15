#pragma once

#include "config/groups/scheduler_args.h"
#include "config/instance_role.h"
#include "kv_manager/types/physical_page.h"
#include "monitor/load_snapshot.h"
#include "scheduler/routing/domain_placement.h"
#include "scheduler/routing/dp_load_balancer.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

class ActiveRequest;
class KVManager;

// Waiting 请求经路由后的落点与可选只读前缀命中（未放行时由 Scheduler 按 newly_bound 回滚 unbind）。
struct RoutedWaiting {
    const ActiveRequest* request = nullptr;
    std::size_t domain_id = 0;
    std::size_t matched_tokens = 0;
    bool newly_bound = false;
};

// 组合 DpLoadBalancer 与 DomainPlacement，向 Scheduler 提供单一路由入口：
// 负责 Waiting 请求批量路由与粘性绑定、退场解绑及按域查询目标 HBM 池。
class DpRouter {
public:
    DpRouter(InstanceRole role, DpBalancePolicy policy, std::size_t dp_size = 1,
             std::span<const PoolMeta> pool_metas = {});
    DpRouter(const DpRouter&) = delete;
    DpRouter& operator=(const DpRouter&) = delete;

    // 多 DP 时校验 domain_loads 长度与 dp_size 一致，不匹配直接 fail-fast。
    void validate_loads(std::span<const DomainLoad> domain_loads) const;

    // 按到达顺序稳定路由队首最多 max_candidates 条 Waiting 请求（多 DP 先按池探测前缀并批量防惊群选域）；
    // domain_remaining 非空时按各域剩余槽位硬限流，满域跳过、全满留 Waiting 排队；
    // probe_matched=true 时额外做 Prefill 视角的只读前缀探测（不加 pin、不污染 LRU）并填充 matched_tokens。
    [[nodiscard]] std::vector<RoutedWaiting> route_waiting(
        std::vector<const ActiveRequest*> waiting, std::span<const DomainLoad> domain_loads,
        const KVManager& kv_manager, std::size_t max_candidates = std::numeric_limits<std::size_t>::max(),
        bool probe_matched = false, std::span<const std::size_t> domain_remaining = {});

    void unbind(const std::string& request_id) { placement_.unbind(request_id); }
    [[nodiscard]] std::size_t dp_size() const noexcept { return placement_.dp_size(); }
    [[nodiscard]] std::optional<std::size_t> domain_of(const std::string& request_id) const {
        return placement_.domain_of(request_id);
    }
    // 单 DP 返回空 span（兼容无池单测），多 DP 返回该域全部 DeviceHBM 池。
    [[nodiscard]] std::span<const PoolId> target_pools(std::size_t domain_id) const {
        return placement_.dp_size() > 1 ? placement_.hbm_pools(domain_id) : std::span<const PoolId>{};
    }
    // 入场前缀匹配允许的池集合（单 DP 留空允许本实例全部池；多 DP 为本域 HBM ∪ 配对共享 DRAM）。
    [[nodiscard]] std::span<const PoolId> allowed_pools(std::size_t domain_id) const {
        return placement_.dp_size() > 1 ? placement_.allowed_pools(domain_id) : std::span<const PoolId>{};
    }

private:
    DpLoadBalancer balancer_;
    DomainPlacement placement_;
};

}  // namespace laoyao::infer
