#include "scheduler/routing/dp_router.h"

#include "kv_manager/kv_manager.h"
#include "scheduler/request/active_request/active_request.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace laoyao::infer {

DpRouter::DpRouter(InstanceRole role, DpBalancePolicy policy, std::size_t dp_size, std::span<const PoolMeta> pool_metas)
    : balancer_(role, policy), placement_(dp_size, pool_metas) {}

void DpRouter::validate_loads(std::span<const DomainLoad> domain_loads) const {
    if (placement_.dp_size() > 1 && domain_loads.size() != placement_.dp_size()) {
        throw std::invalid_argument("multi-DP Scheduler::step requires domain_loads matching dp_size");
    }
}

std::vector<RoutedWaiting> DpRouter::route_waiting(std::vector<const ActiveRequest*> waiting,
                                                   std::span<const DomainLoad> domain_loads,
                                                   const KVManager& kv_manager, std::size_t max_candidates,
                                                   bool probe_matched) {
    if (waiting.empty() || max_candidates == 0) return {};

    std::ranges::sort(waiting, [](const ActiveRequest* a, const ActiveRequest* b) {
        if (a->input().received_at != b->input().received_at) return a->input().received_at < b->input().received_at;
        return a->input().request_id < b->input().request_id;
    });
    if (waiting.size() > max_candidates) waiting.resize(max_candidates);

    auto probe_domain = [&](const GatewayRequest& input, std::size_t dp) -> std::size_t {
        if (!probe_matched) return 0;
        const std::array<std::span<const PoolId>, 1> sets{allowed_pools(dp)};
        const auto mm_spans = extract_multimodal_spans(input.multimodal_items);
        return kv_manager.prefix_hits_by_pools(input.prompt_token_ids, sets, /*for_prefill=*/true, mm_spans)[0];
    };

    std::vector<std::size_t> unbound_indices;
    unbound_indices.reserve(waiting.size());
    for (std::size_t i = 0; i < waiting.size(); ++i) {
        if (!placement_.domain_of(waiting[i]->input().request_id)) unbound_indices.push_back(i);
    }

    std::vector<RoutedWaiting> out(waiting.size());
    for (std::size_t i = 0; i < waiting.size(); ++i) out[i].request = waiting[i];

    if (!unbound_indices.empty()) {
        if (placement_.dp_size() == 1) {
            for (const auto idx : unbound_indices) {
                const auto* req = waiting[idx];
                placement_.bind(req->input().request_id, 0);
                out[idx] = {req, 0, probe_domain(req->input(), 0), true};
            }
        } else {
            const auto page_size = kv_manager.page_size();
            const auto pool_views = placement_.all_hbm_pools();
            const auto allowed_views = placement_.all_allowed_pools();
            const bool has_l2 = placement_.has_l2_pools();
            std::vector<std::vector<std::size_t>> hit_storage;
            hit_storage.reserve(unbound_indices.size());
            std::vector<RouteRequest> route_reqs;
            route_reqs.reserve(unbound_indices.size());
            for (const auto idx : unbound_indices) {
                const auto& in = waiting[idx]->input();
                const auto& prompt = in.prompt_token_ids;
                const auto mm_spans = extract_multimodal_spans(in.multimodal_items);
                auto hits = kv_manager.prefix_hits_by_pools(prompt, pool_views, probe_matched, mm_spans);
                // 优先偏好热主池命中；若全部域主池命中为 0 且配置了 L2（如 HiSparse 下 KDA/SWA 降级到 L2），再按 allowed_pools 感知本域主池+L2 亲和。
                if (has_l2 && std::ranges::all_of(hits, [](std::size_t h) { return h == 0; })) {
                    hits = kv_manager.prefix_hits_by_pools(prompt, allowed_views, probe_matched, mm_spans);
                }
                hit_storage.push_back(std::move(hits));
                route_reqs.push_back({
                    .prompt_tokens = prompt.size(),
                    .estimated_new_pages = (prompt.size() + page_size - 1) / page_size,
                    .prefix_hit_tokens_by_domain = hit_storage.back(),
                });
            }
            const auto chosen = balancer_.select_domains(domain_loads, route_reqs);
            for (std::size_t k = 0; k < unbound_indices.size(); ++k) {
                const auto idx = unbound_indices[k];
                const auto* req = waiting[idx];
                const auto dp = chosen[k];
                placement_.bind(req->input().request_id, dp);
                const auto matched =
                    !probe_matched ? std::size_t{0}
                                   : (placement_.allowed_pools(dp).size() > placement_.hbm_pools(dp).size()
                                          ? probe_domain(req->input(), dp)
                                          : hit_storage[k][dp]);
                out[idx] = {req, dp, matched, true};
            }
        }
    }

    for (std::size_t i = 0; i < waiting.size(); ++i) {
        if (out[i].newly_bound) continue;
        const auto* req = waiting[i];
        const auto dp = *placement_.domain_of(req->input().request_id);
        out[i] = {req, dp, probe_domain(req->input(), dp), false};
    }
    return out;
}

}  // namespace laoyao::infer
