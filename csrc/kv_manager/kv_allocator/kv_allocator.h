#pragma once

#include "kv_manager/kv_allocator/gpu_allocator.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace laoyao::infer {

using ReservationId = std::uint64_t;

// 每个共享域实例的控制线程独占一份。池号由启动时传入的容量顺序确定，支持多级（HBM / 共享 DRAM）与多域池。
class KVAllocator {
public:
    explicit KVAllocator(std::span<const std::size_t> pool_sizes, std::span<const PoolMeta> pool_metas = {});
    KVAllocator(const KVAllocator&) = delete;
    KVAllocator& operator=(const KVAllocator&) = delete;

    [[nodiscard]] std::size_t pool_count() const { return pools_.size(); }
    [[nodiscard]] const PoolMeta& meta(PoolId pool) const { return metas_.at(pool); }
    [[nodiscard]] std::span<const PoolMeta> metas() const { return metas_; }
    [[nodiscard]] PoolTier tier(PoolId pool) const { return metas_.at(pool).tier; }
    [[nodiscard]] std::optional<PoolId> demote_pool(PoolId pool) const { return metas_.at(pool).demote_pool; }
    [[nodiscard]] std::vector<PoolId> pools_of_tier(PoolTier target_tier) const;

    [[nodiscard]] PoolCapacity capacity(PoolId pool) const;
    // 按 PoolId 返回各池的容量快照，可直接预留的数量为 free - reserved。
    [[nodiscard]] std::vector<PoolCapacity> capacities() const;
    // counts 每池一项。所有池都有余量才登记预留，容量不足返回空。
    [[nodiscard]] std::optional<ReservationId> try_reserve(std::span<const std::size_t> counts);
    // 撤销这笔预留尚未领取的部分。
    void cancel(ReservationId reservation);
    // 在指定池分次领用预留，每个返回的页号已有一份引用。
    [[nodiscard]] std::vector<PageId> acquire(PoolId pool, ReservationId reservation, std::size_t count);
    // 为同一池中已持有的每页增加一份引用。
    void acquire(PoolId pool, std::span<const PageId> pages);
    // 归还每页的一份引用，供最后一个使用者释放物理页。
    void release(PoolId pool, std::span<const PageId> pages);

private:
    struct Pool {
        detail::GPUAllocator pages;
        std::size_t reserved = 0;
    };

    std::vector<Pool> pools_;
    std::vector<PoolMeta> metas_;
    std::unordered_map<ReservationId, std::vector<std::size_t>> reservations_;
    ReservationId next_reservation_ = 1;
};

}  // namespace laoyao::infer
