#include "kv_manager/kv_allocator/kv_allocator.h"

#include <algorithm>
#include <stdexcept>

namespace laoyao::infer {
namespace {

bool exhausted(std::span<const std::size_t> remaining) {
    return std::ranges::all_of(remaining, [](std::size_t count) { return count == 0; });
}

}  // namespace

KVAllocator::KVAllocator(std::span<const std::size_t> pool_sizes) {
    pools_.reserve(pool_sizes.size());
    for (auto size : pool_sizes) pools_.push_back({detail::GPUAllocator(size)});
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
        if (counts[pool] > available.free - available.reserved) return std::nullopt;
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
