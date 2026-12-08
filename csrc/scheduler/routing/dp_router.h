#pragma once

#include "config/groups/scheduler_args.h"
#include "config/instance_role.h"
#include "kv_manager/types/kv_exchange.h"
#include "kv_manager/types/physical_page.h"
#include "monitor/load_snapshot.h"
#include "scheduler/routing/domain_placement.h"
#include "scheduler/routing/dp_load_balancer.h"

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

class ActiveRequest;
class KVManager;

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

    // 按到达顺序稳定路由尚未绑定的 Waiting 请求（多 DP 先按池探测前缀并批量防惊群选域），
    // 绑定落点后直接返回带目标池过滤的 kv::Request 列表。
    [[nodiscard]] std::vector<kv::Request> route_waiting(std::vector<const ActiveRequest*> waiting,
                                                         std::span<const DomainLoad> domain_loads,
                                                         const KVManager& kv_manager);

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
