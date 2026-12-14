#include "scheduler/routing/domain_placement.h"

#include <algorithm>
#include <stdexcept>

namespace laoyao::infer {

DomainPlacement::DomainPlacement(std::size_t dp_size, std::span<const PoolMeta> pool_metas)
    : hbm_pools_(dp_size), allowed_pools_(dp_size) {
    if (dp_size == 0) throw std::invalid_argument("DomainPlacement dp_size must be positive");

    for (std::size_t p = 0; p < pool_metas.size(); ++p) {
        const auto& meta = pool_metas[p];
        if (!meta.is_primary()) continue;
        if (meta.domain_count == 0 || meta.domain_id >= dp_size || meta.domain_id + meta.domain_count > dp_size) {
            throw std::out_of_range("primary pool domain range exceeds dp_size");
        }
        for (std::size_t dp = meta.domain_id; dp < meta.domain_id + meta.domain_count; ++dp) {
            hbm_pools_[dp].push_back(p);
            allowed_pools_[dp].push_back(p);
            if (const auto dram = meta.demote_pool;
                dram && std::ranges::find(allowed_pools_[dp], *dram) == allowed_pools_[dp].end()) {
                allowed_pools_[dp].push_back(*dram);
            }
        }
    }

    if (dp_size > 1 && !pool_metas.empty()) {
        for (std::size_t dp = 0; dp < dp_size; ++dp) {
            if (hbm_pools_[dp].empty()) {
                throw std::invalid_argument("multi-DP domain has no primary pool configured");
            }
        }
    }

    hbm_pool_views_.reserve(dp_size);
    allowed_pool_views_.reserve(dp_size);
    for (std::size_t dp = 0; dp < dp_size; ++dp) {
        hbm_pool_views_.emplace_back(hbm_pools_[dp]);
        allowed_pool_views_.emplace_back(allowed_pools_[dp]);
        if (allowed_pools_[dp].size() > hbm_pools_[dp].size()) has_l2_pools_ = true;
    }
}

void DomainPlacement::bind(const std::string& request_id, std::size_t domain_id) {
    if (domain_id >= hbm_pools_.size()) throw std::out_of_range("DomainPlacement domain_id out of range");
    if (!by_request_.emplace(request_id, domain_id).second) {
        throw std::logic_error("request already bound to a DP domain: " + request_id);
    }
}

void DomainPlacement::unbind(const std::string& request_id) { by_request_.erase(request_id); }

std::optional<std::size_t> DomainPlacement::domain_of(const std::string& request_id) const {
    const auto it = by_request_.find(request_id);
    return it == by_request_.end() ? std::nullopt : std::optional<std::size_t>{it->second};
}

std::span<const PoolId> DomainPlacement::hbm_pools(std::size_t domain_id) const {
    if (domain_id >= hbm_pools_.size()) throw std::out_of_range("DomainPlacement domain_id out of range");
    return hbm_pools_[domain_id];
}

std::span<const PoolId> DomainPlacement::allowed_pools(std::size_t domain_id) const {
    if (domain_id >= allowed_pools_.size()) throw std::out_of_range("DomainPlacement domain_id out of range");
    return allowed_pools_[domain_id];
}

}  // namespace laoyao::infer
