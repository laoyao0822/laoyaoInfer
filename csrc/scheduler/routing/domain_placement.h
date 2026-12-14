#pragma once

#include "kv_manager/types/physical_page.h"

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace laoyao::infer {

// 维护活跃请求到 DP 计算域的粘性绑定，并预计算各 DP 域的 DeviceHBM 池清单（供按域前缀探测与 KV 分配 O(1) 复用）。
class DomainPlacement {
public:
    explicit DomainPlacement(std::size_t dp_size = 1, std::span<const PoolMeta> pool_metas = {});
    DomainPlacement(const DomainPlacement&) = delete;
    DomainPlacement& operator=(const DomainPlacement&) = delete;

    void bind(const std::string& request_id, std::size_t domain_id);
    void unbind(const std::string& request_id);
    [[nodiscard]] std::optional<std::size_t> domain_of(const std::string& request_id) const;

    [[nodiscard]] std::size_t dp_size() const noexcept { return hbm_pools_.size(); }
    [[nodiscard]] std::size_t bound_count() const noexcept { return by_request_.size(); }
    [[nodiscard]] std::span<const PoolId> hbm_pools(std::size_t domain_id) const;
    // 返回该 DP 域入场前缀匹配允许的池集合（本域 DeviceHBM ∪ 配对共享 HostDRAM；未开 L2 时等同 hbm_pools）。
    [[nodiscard]] std::span<const PoolId> allowed_pools(std::size_t domain_id) const;
    [[nodiscard]] std::span<const std::span<const PoolId>> all_hbm_pools() const noexcept { return hbm_pool_views_; }
    [[nodiscard]] std::span<const std::span<const PoolId>> all_allowed_pools() const noexcept {
        return allowed_pool_views_;
    }
    [[nodiscard]] bool has_l2_pools() const noexcept { return has_l2_pools_; }

private:
    std::vector<std::vector<PoolId>> hbm_pools_;
    std::vector<std::vector<PoolId>> allowed_pools_;
    std::vector<std::span<const PoolId>> hbm_pool_views_;
    std::vector<std::span<const PoolId>> allowed_pool_views_;
    bool has_l2_pools_ = false;
    std::unordered_map<std::string, std::size_t> by_request_;
};

}  // namespace laoyao::infer
