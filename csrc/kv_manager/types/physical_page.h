#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace laoyao::infer {

using PoolId = std::size_t;
using PageId = std::uint64_t;

// 物理池存储层级：L1 为设备 HBM，L2 为同共享域整机共享 Host Pinned DRAM。
enum class PoolTier : std::uint8_t {
    DeviceHBM = 0,
    HostDRAM = 1,
};

// 单个物理池的静态元信息（存储层级、所属域、可选降级目标池及 TP 共享标记）。
struct PoolMeta {
    PoolTier tier = PoolTier::DeviceHBM;
    std::size_t domain_id = 0;
    std::optional<PoolId> demote_pool = std::nullopt;
    bool tp_shared = false;

    bool operator==(const PoolMeta&) const = default;
};

// 单个物理池的只读容量快照。
struct PoolCapacity {
    std::size_t total = 0;
    std::size_t free = 0;
    std::size_t reserved = 0;

    [[nodiscard]] std::size_t available() const { return free > reserved ? free - reserved : 0; }
    [[nodiscard]] std::size_t used() const { return total > available() ? total - available() : 0; }
    [[nodiscard]] double used_ratio() const {
        return total == 0 ? 0.0 : static_cast<double>(used()) / static_cast<double>(total);
    }

    bool operator==(const PoolCapacity&) const = default;
};

// 池号在实例内唯一，页号在该池内唯一。
struct PhysicalPage {
    PoolId pool_id;
    PageId page_id;
    bool operator==(const PhysicalPage&) const = default;
};

}  // namespace laoyao::infer
