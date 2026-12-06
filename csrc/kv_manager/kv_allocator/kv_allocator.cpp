#include "kv_manager/kv_allocator/kv_allocator.h"

#include <algorithm>
#include <stdexcept>

namespace laoyao::infer {
namespace {

bool exhausted(std::span<const std::size_t> remaining) {
    return std::ranges::all_of(remaining, [](std::size_t count) { return count == 0; });
}

void validate_pool_metas(std::size_t pool_count, std::span<const PoolMeta> metas) {
    if (metas.size() != pool_count) throw std::invalid_argument("pool_metas count must match pool_sizes count");
    for (PoolId pool = 0; pool < pool_count; ++pool) {
        const auto& meta = metas[pool];
        if (!meta.demote_pool) continue;
        const PoolId dst = *meta.demote_pool;
        if (dst >= pool_count) throw std::out_of_range("demote_pool out of range");
        if (dst == pool) throw std::invalid_argument("demote_pool cannot reference itself");
        if (meta.tier != PoolTier::DeviceHBM || metas[dst].tier != PoolTier::HostDRAM) {
            throw std::invalid_argument("demote_pool must map DeviceHBM pool to HostDRAM pool");
        }
    }
}

}  // namespace

KVAllocator::KVAllocator(std::span<const std::size_t> pool_sizes, std::span<const PoolMeta> pool_metas) {
    pools_.reserve(pool_sizes.size());
    for (auto size : pool_sizes) pools_.push_back({detail::GPUAllocator(size)});
    if (pool_metas.empty()) {
        metas_.assign(pool_sizes.size(), PoolMeta{});
    } else {
        validate_pool_metas(pool_sizes.size(), pool_metas);
        metas_.assign(pool_metas.begin(), pool_metas.end());
    }
}

std::vector<PoolId> KVAllocator::pools_of_tier(PoolTier target_tier) const {
    std::vector<PoolId> result;
    for (PoolId pool = 0; pool < metas_.size(); ++pool) {
        if (metas_[pool].tier == target_tier) result.push_back(pool);
    }
    return result;
}

PoolCapacity KVAllocator::capacity(PoolId pool) const {
    const auto& storage = pools_.at(pool);
    return {storage.pages.total(), storage.pages.free_count(), storage.reserved};
}

std::vector<PoolCapacity> KVAllocator::capacities() const {
    std::vector<PoolCapacity> result;
    result.reserve(pools_.size());
    for (PoolId pool = 0; pool < pools_.size(); ++pool) result.push_back(capacity(pool));
    return result;
}

std::optional<ReservationId> KVAllocator::try_reserve(std::span<const std::size_t> counts) {
    if (counts.size() != pools_.size()) throw std::invalid_argument("expected one KV count per pool");
    for (PoolId pool = 0; pool < counts.size(); ++pool) {
        const auto available = capacity(pool);
        if (counts[pool] > available.available()) return std::nullopt;
    }

    const auto id = next_reservation_++;
    if (exhausted(counts)) return id;
    reservations_.try_emplace(id, counts.begin(), counts.end());
    for (PoolId pool = 0; pool < counts.size(); ++pool) pools_[pool].reserved += counts[pool];
    return id;
}

void KVAllocator::cancel(ReservationId reservation) {
    auto it = reservations_.find(reservation);
    if (it == reservations_.end()) return;
    for (PoolId pool = 0; pool < pools_.size(); ++pool) pools_[pool].reserved -= it->second[pool];
    reservations_.erase(it);
}

std::vector<PageId> KVAllocator::acquire(PoolId pool, ReservationId reservation, std::size_t count) {
    auto& storage = pools_.at(pool);
    if (count == 0) return {};
    auto it = reservations_.find(reservation);
    if (it == reservations_.end() || count > it->second[pool]) {
        throw std::invalid_argument("KV allocation exceeds the remaining reservation");
    }

    auto pages = storage.pages.allocate(count);
    it->second[pool] -= count;
    storage.reserved -= count;
    if (exhausted(it->second)) reservations_.erase(it);
    return pages;
}

void KVAllocator::acquire(PoolId pool, std::span<const PageId> pages) { pools_.at(pool).pages.acquire(pages); }

void KVAllocator::release(PoolId pool, std::span<const PageId> pages) { pools_.at(pool).pages.release(pages); }

}  // namespace laoyao::infer
