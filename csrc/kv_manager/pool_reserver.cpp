#include "kv_manager/pool_reserver.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace laoyao::infer {

void PoolReserver::acquire_pages(std::span<const PhysicalPage> pages) {
    if (!has_pools()) return;
    for (const auto& page : pages) allocator_.acquire(page.pool_id, {&page.page_id, 1});
}

void PoolReserver::release_pages(std::span<const PhysicalPage> pages) {
    if (!has_pools()) return;
    for (const auto& page : pages) allocator_.release(page.pool_id, {&page.page_id, 1});
}

SlotPages PoolReserver::acquire_slot(std::span<const PoolId> pools, ReservationId reservation) {
    SlotPages slot;
    slot.reserve(pools.size());
    for (const PoolId pool : pools) {
        const auto pages = allocator_.acquire(pool, reservation, 1);
        slot.push_back({pool, pages.front()});
    }
    return slot;
}

std::vector<SlotPages> PoolReserver::acquire_slots(std::span<const PoolId> pools, ReservationId reservation,
                                                   std::size_t count) {
    std::vector<SlotPages> allocated(count);
    for (auto& slot : allocated) slot.reserve(pools.size());
    for (const PoolId pool : pools) {
        const auto pages = allocator_.acquire(pool, reservation, count);
        for (std::size_t i = 0; i < count; ++i) allocated[i].push_back({pool, pages[i]});
    }
    return allocated;
}

std::span<const PoolId> PoolReserver::slot_pools(std::size_t group_id, std::span<const PoolId> group_pools,
                                                 std::size_t logical_idx) const {
    if (!pool_map_.is_striped(group_id) || group_pools.size() <= 1) return group_pools;
    return group_pools.subspan(logical_idx % group_pools.size(), 1);
}

std::vector<std::vector<PoolId>> PoolReserver::resolve_target_pools(std::span<const PoolId> target_pools,
                                                                    std::span<const std::size_t> needed) const {
    const auto group_count = needed.size();
    std::vector<std::vector<PoolId>> per_group(group_count);

    if (target_pools.empty()) {
        for (std::size_t g = 0; g < group_count; ++g) {
            if (needed[g] == 0) continue;
            const auto defaults = pool_map_.alloc_pools_of(g);
            if (defaults.empty()) throw std::logic_error("cache group has no DeviceHBM pool configured");
            const auto& meta0 = allocator_.meta(defaults.front());
            if (std::ranges::any_of(defaults, [this, &meta0](PoolId p) {
                    const auto& m = allocator_.meta(p);
                    return m.domain_id != meta0.domain_id || m.domain_count != meta0.domain_count;
                })) {
                throw std::invalid_argument("target_pools is required when cache group spans multiple HBM domains");
            }
            per_group[g].assign(defaults.begin(), defaults.end());
        }
        return per_group;
    }

    std::unordered_set<PoolId> requested;
    requested.reserve(target_pools.size());
    for (const PoolId pool : target_pools) {
        if (pool >= allocator_.pool_count()) throw std::out_of_range("target_pool out of range");
        if (!requested.insert(pool).second) throw std::invalid_argument("duplicate pool in target_pools");
    }

    for (std::size_t g = 0; g < group_count; ++g) {
        if (needed[g] == 0) continue;
        for (const PoolId pool : pool_map_.pools_of(g)) {
            if (requested.contains(pool)) per_group[g].push_back(pool);
        }
        if (per_group[g].empty()) {
            throw std::invalid_argument("target_pools does not cover cache group " + std::to_string(g));
        }
    }
    return per_group;
}

bool PoolReserver::can_evict_shortfalls(std::span<const std::size_t> counts) const {
    for (PoolId pool = 0; pool < counts.size(); ++pool) {
        const auto cap = allocator_.capacity(pool);
        if (counts[pool] <= cap.available()) continue;
        if (counts[pool] > cap.total - cap.reserved) return false;
        if (std::ranges::none_of(pool_map_.groups_of(pool), [this, pool](std::size_t g) {
                return prefixes_.evictable_count(g, pool) > 0;
            })) {
            return false;
        }
    }
    return true;
}

std::size_t PoolReserver::evict(PoolId pool, std::size_t target_pages) {
    const auto groups = pool_map_.groups_of(pool);
    if (target_pages == 0) return 0;
    const auto initial_free = allocator_.capacity(pool).free;
    while (allocator_.capacity(pool).free - initial_free < target_pages) {
        bool progress = false;
        for (const auto group_id : groups) {
            auto evicted = prefixes_.evict(group_id, 1, pool);
            if (evicted.empty()) continue;
            progress = true;
            for (const auto& resource : evicted) release_pages(resource.pages);
            if (allocator_.capacity(pool).free - initial_free >= target_pages) break;
        }
        if (!progress) break;
    }
    return allocator_.capacity(pool).free - initial_free;
}

std::optional<ReservationId> PoolReserver::try_reserve(std::span<const std::size_t> counts) {
    if (auto reservation = allocator_.try_reserve(counts)) return reservation;
    if (!can_evict_shortfalls(counts)) return std::nullopt;
    for (PoolId pool = 0; pool < counts.size(); ++pool) {
        const auto cap = allocator_.capacity(pool);
        const auto available = cap.available();
        if (counts[pool] > available && evict(pool, counts[pool] - available) < counts[pool] - available) {
            return std::nullopt;
        }
    }
    return allocator_.try_reserve(counts);
}

}  // namespace laoyao::infer
