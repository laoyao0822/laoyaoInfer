#include "scheduler/routing/dp_load_balancer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace laoyao::infer {
namespace {

constexpr double kTieEpsilon = 1e-9;

struct RoleWeights {
    double tokens;
    double requests;
    double hbm;
    double ema;
};

RoleWeights role_weights(InstanceRole role) {
    if (role == InstanceRole::Prefill) return {0.45, 0.15, 0.25, 0.15};
    if (role == InstanceRole::Hybrid) return {0.35, 0.20, 0.30, 0.15};
    return {0.30, 0.20, 0.30, 0.20};
}

std::size_t clamped_prefix_hit(const RouteRequest& request, std::size_t idx) {
    if (idx >= request.prefix_hit_tokens_by_domain.size()) return 0;
    return std::min(request.prefix_hit_tokens_by_domain[idx], request.prompt_tokens);
}

void validate_config(const DpBalanceConfig& cfg) {
    if (!std::isfinite(cfg.hbm_high_watermark) || cfg.hbm_high_watermark <= 0.0 || cfg.hbm_high_watermark > 1.0) {
        throw std::invalid_argument("DpBalanceConfig hbm_high_watermark must be in (0, 1]");
    }
    if (!std::isfinite(cfg.prefill_prefix_weight) || cfg.prefill_prefix_weight < 0.0 ||
        cfg.prefill_prefix_weight > 1.0) {
        throw std::invalid_argument("DpBalanceConfig prefill_prefix_weight must be in [0, 1]");
    }
    if (!std::isfinite(cfg.decode_prefix_weight) || cfg.decode_prefix_weight < 0.0 ||
        cfg.decode_prefix_weight > 1.0) {
        throw std::invalid_argument("DpBalanceConfig decode_prefix_weight must be in [0, 1]");
    }
}

}  // namespace

DpLoadBalancer::DpLoadBalancer(InstanceRole role, DpBalancePolicy policy, DpBalanceConfig config)
    : role_(role), policy_(policy), config_(config) {
    validate_config(config_);
}

std::size_t DpLoadBalancer::select_domain(std::span<const DomainLoad> domains, const RouteRequest& request) {
    if (domains.empty()) throw std::invalid_argument("DpLoadBalancer requires at least one domain");
    if (domains.size() == 1) return domains[0].domain_id;
    return domains[*pick_index(domains, request)].domain_id;
}

std::vector<std::size_t> DpLoadBalancer::select_domains(std::span<const DomainLoad> domains,
                                                        std::span<const RouteRequest> requests,
                                                        std::span<const std::size_t> remaining_slots) {
    if (domains.empty()) throw std::invalid_argument("DpLoadBalancer requires at least one domain");
    if (!remaining_slots.empty() && remaining_slots.size() != domains.size()) {
        throw std::invalid_argument("DpLoadBalancer remaining_slots size must match domains size");
    }
    std::vector<std::size_t> result;
    result.reserve(requests.size());
    if (requests.empty()) return result;
    if (domains.size() == 1) {
        const auto count = remaining_slots.empty() ? requests.size() : std::min(requests.size(), remaining_slots[0]);
        result.assign(count, domains[0].domain_id);
        return result;
    }

    std::vector<std::size_t> rem(remaining_slots.begin(), remaining_slots.end());
    if (policy_ == DpBalancePolicy::RoundRobin) {
        for (const auto& req : requests) {
            const auto idx = pick_index(domains, req, rem);
            if (!idx) break;
            result.push_back(domains[*idx].domain_id);
            if (!rem.empty()) --rem[*idx];
        }
        return result;
    }

    // 批量路由在局部副本上实时叠加虚拟负载，避免同步多条请求基于旧快照扎堆同一域。
    std::vector<DomainLoad> working(domains.begin(), domains.end());
    for (const auto& req : requests) {
        const auto idx = pick_index(working, req, rem);
        if (!idx) break;
        result.push_back(working[*idx].domain_id);
        if (!rem.empty()) --rem[*idx];
        const auto hit = clamped_prefix_hit(req, *idx);
        const auto delta_tokens =
            role_ == InstanceRole::Decode ? (req.prompt_tokens + 1) : (req.prompt_tokens - hit);
        working[*idx].active_requests += 1;
        working[*idx].active_tokens += delta_tokens;
        working[*idx].hbm_free_pages = working[*idx].hbm_free_pages > req.estimated_new_pages
                                           ? working[*idx].hbm_free_pages - req.estimated_new_pages
                                           : 0;
    }
    return result;
}

std::optional<std::size_t> DpLoadBalancer::pick_index(std::span<const DomainLoad> domains, const RouteRequest& request,
                                                      std::span<const std::size_t> remaining_slots) {
    const auto n = domains.size();
    const auto start = rr_cursor_ % n;
    auto eligible = [&](std::size_t i) -> bool { return remaining_slots.empty() || remaining_slots[i] > 0; };
    if (policy_ == DpBalancePolicy::RoundRobin) {
        for (std::size_t offset = 0; offset < n; ++offset) {
            const auto i = (start + offset) % n;
            if (!eligible(i)) continue;
            rr_cursor_ = (i + 1) % n;
            return i;
        }
        return std::nullopt;
    }

    // 第 1 遍：统计尚有空位且未触达 HBM 高水位的候选域与组内归一化最大值（零堆分配）。
    std::size_t eligible_count = 0;
    std::size_t low_count = 0;
    std::size_t max_tokens = 0;
    std::size_t max_reqs = 0;
    double max_ema = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!eligible(i)) continue;
        ++eligible_count;
        const auto& d = domains[i];
        if (d.hbm_used_ratio() >= config_.hbm_high_watermark) continue;
        ++low_count;
        max_tokens = std::max(max_tokens, d.active_tokens);
        max_reqs = std::max(max_reqs, d.active_requests);
        max_ema = std::max(max_ema, d.ema_step_latency_us);
    }
    if (eligible_count == 0) return std::nullopt;

    // 全部可用域均已触达高水位时，从可用域中选剩余空闲页最多者（平手按轮询起扫打破）。
    if (low_count == 0) {
        std::size_t best = 0;
        bool has_best = false;
        for (std::size_t offset = 0; offset < n; ++offset) {
            const auto i = (start + offset) % n;
            if (!eligible(i)) continue;
            if (!has_best || domains[i].hbm_free_pages > domains[best].hbm_free_pages) {
                best = i;
                has_best = true;
            }
        }
        rr_cursor_ = (best + 1) % n;
        return best;
    }

    const auto w = role_weights(role_);
    const double w_prefix = policy_ == DpBalancePolicy::PrefixAffinity
                                ? (role_ == InstanceRole::Decode ? config_.decode_prefix_weight
                                                                 : config_.prefill_prefix_weight)
                                : 0.0;

    std::size_t best = 0;
    double best_cost = 0.0;
    bool has_best = false;
    for (std::size_t offset = 0; offset < n; ++offset) {
        const auto i = (start + offset) % n;
        if (!eligible(i)) continue;
        const auto& d = domains[i];
        if (d.hbm_used_ratio() >= config_.hbm_high_watermark) continue;

        const double norm_tokens = max_tokens > 0 ? static_cast<double>(d.active_tokens) / static_cast<double>(max_tokens) : 0.0;
        const double norm_reqs = max_reqs > 0 ? static_cast<double>(d.active_requests) / static_cast<double>(max_reqs) : 0.0;
        const double norm_hbm = d.hbm_used_ratio();
        const double norm_ema = max_ema > 0.0 ? d.ema_step_latency_us / max_ema : 0.0;
        const double load_score = w.tokens * norm_tokens + w.requests * norm_reqs + w.hbm * norm_hbm + w.ema * norm_ema;

        double uncached_ratio = 0.0;
        if (w_prefix > 0.0 && request.prompt_tokens > 0) {
            const auto hit = clamped_prefix_hit(request, i);
            uncached_ratio = static_cast<double>(request.prompt_tokens - hit) / static_cast<double>(request.prompt_tokens);
        }
        const double cost = (1.0 - w_prefix) * load_score + w_prefix * uncached_ratio;
        if (!has_best || cost + kTieEpsilon < best_cost) {
            best = i;
            best_cost = cost;
            has_best = true;
        }
    }

    rr_cursor_ = (best + 1) % n;
    return best;
}

}  // namespace laoyao::infer
