#include "scheduler/routing/dp_router.h"

#include "kv_manager/kv_manager.h"
#include "scheduler/request/active_request/active_request.h"

#include <algorithm>
#include <stdexcept>

namespace laoyao::infer {

DpRouter::DpRouter(InstanceRole role, DpBalancePolicy policy, std::size_t dp_size, std::span<const PoolMeta> pool_metas)
    : balancer_(role, policy), placement_(dp_size, pool_metas) {}

void DpRouter::validate_loads(std::span<const DomainLoad> domain_loads) const {
    if (placement_.dp_size() > 1 && domain_loads.size() != placement_.dp_size()) {
        throw std::invalid_argument("multi-DP Scheduler::step requires domain_loads matching dp_size");
    }
}

std::vector<kv::Request> DpRouter::route_waiting(std::vector<const ActiveRequest*> waiting,
                                                 std::span<const DomainLoad> domain_loads,
                                                 const KVManager& kv_manager) {
    if (waiting.empty()) return {};

    std::ranges::sort(waiting, [](const ActiveRequest* a, const ActiveRequest* b) {
        if (a->input().received_at != b->input().received_at) return a->input().received_at < b->input().received_at;
        return a->input().request_id < b->input().request_id;
    });

    std::vector<const ActiveRequest*> unbound;
    for (const auto* req : waiting) {
        if (!placement_.domain_of(req->input().request_id)) unbound.push_back(req);
    }

    if (!unbound.empty()) {
        if (placement_.dp_size() == 1) {
            for (const auto* req : unbound) placement_.bind(req->input().request_id, 0);
        } else {
            const auto page_size = kv_manager.page_size();
            const auto pool_views = placement_.all_hbm_pools();
            std::vector<std::vector<std::size_t>> hit_storage;
            hit_storage.reserve(unbound.size());
            std::vector<RouteRequest> route_reqs;
            route_reqs.reserve(unbound.size());
            for (const auto* req : unbound) {
                const auto& prompt = req->input().prompt_token_ids;
                hit_storage.push_back(kv_manager.prefix_hits_by_pools(prompt, pool_views));
                route_reqs.push_back({
                    .prompt_tokens = prompt.size(),
                    .estimated_new_pages = (prompt.size() + page_size - 1) / page_size,
                    .prefix_hit_tokens_by_domain = hit_storage.back(),
                });
            }
            const auto chosen = balancer_.select_domains(domain_loads, route_reqs);
            for (std::size_t i = 0; i < unbound.size(); ++i) {
                placement_.bind(unbound[i]->input().request_id, chosen[i]);
            }
        }
    }

    std::vector<kv::Request> kv_requests;
    kv_requests.reserve(waiting.size());
    for (const auto* req : waiting) {
        const auto& id = req->input().request_id;
        kv_requests.push_back({id, req->input().prompt_token_ids, {}, allowed_pools(*placement_.domain_of(id))});
    }
    return kv_requests;
}

}  // namespace laoyao::infer
