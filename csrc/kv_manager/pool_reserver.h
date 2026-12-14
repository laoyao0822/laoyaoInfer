#pragma once

#include "kv_manager/components/slot_types.h"
#include "kv_manager/kv_allocator/kv_allocator.h"
#include "kv_manager/kv_layout.h"
#include "kv_manager/prefix_manager/prefix_manager.h"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace laoyao::infer {

// KVManager 内部协作者：统一封装多池目标解析、淘汰兜底原子预留与物理页批量增减引用，供 KVManager 与 TieredMigrator 共用。
class PoolReserver {
public:
    PoolReserver(KVAllocator& allocator, PrefixManager& prefixes, const detail::KVPoolMap& pool_map) noexcept
        : allocator_(allocator), prefixes_(prefixes), pool_map_(pool_map) {}
    PoolReserver(const PoolReserver&) = delete;
    PoolReserver& operator=(const PoolReserver&) = delete;

    [[nodiscard]] bool has_pools() const noexcept { return !pool_map_.empty(); }
    [[nodiscard]] bool is_striped(std::size_t group_id) const { return pool_map_.is_striped(group_id); }
    [[nodiscard]] bool is_host_primary(std::size_t group_id) const { return pool_map_.is_host_primary(group_id); }
    // 条带组按 logical_idx % N 返回单池切片，常规组返回组内全部池。
    [[nodiscard]] std::span<const PoolId> slot_pools(std::size_t group_id, std::span<const PoolId> group_pools,
                                                     std::size_t logical_idx) const;
    [[nodiscard]] std::vector<std::vector<PoolId>> resolve_target_pools(std::span<const PoolId> target_pools,
                                                                        std::span<const std::size_t> needed) const;
    // 先快路径预留；余量不足时预检各缺口池可达性，再按池精准淘汰兜底并重试预留。
    [[nodiscard]] std::optional<ReservationId> try_reserve(std::span<const std::size_t> counts);
    void acquire_pages(std::span<const PhysicalPage> pages);
    void release_pages(std::span<const PhysicalPage> pages);
    // 按 pools 顺序从已预留额度中领取 1 个或 count 个完整逻辑槽对应的物理页列表。
    [[nodiscard]] SlotPages acquire_slot(std::span<const PoolId> pools, ReservationId reservation);
    [[nodiscard]] std::vector<SlotPages> acquire_slots(std::span<const PoolId> pools, ReservationId reservation,
                                                       std::size_t count);

private:
    [[nodiscard]] bool can_evict_shortfalls(std::span<const std::size_t> counts) const;
    std::size_t evict(PoolId pool, std::size_t target_pages);

    KVAllocator& allocator_;
    PrefixManager& prefixes_;
    const detail::KVPoolMap& pool_map_;
};

}  // namespace laoyao::infer
