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

// 单个物理池的静态元信息（存储层级、连续覆盖 DP 域区间、可选降级目标池、TP 共享标记及分片度）。
struct PoolMeta {
    PoolTier tier = PoolTier::DeviceHBM;
    std::size_t domain_id = 0;
    std::optional<PoolId> demote_pool = std::nullopt;
    bool tp_shared = false;
    std::size_t domain_count = 1;
    std::size_t shard_size = 0;  // 0 表示默认 tp_size；跨 DP 共享池（如 KDA-TP）等于其分片并行度。
    bool is_host_primary = false;  // true 时该 HostDRAM 池为缓存组主存储层（如 HiSparse），非 L2 降级池。

    [[nodiscard]] bool is_primary() const noexcept { return tier == PoolTier::DeviceHBM || is_host_primary; }

    [[nodiscard]] bool covers_domain(std::size_t dp) const noexcept {
        return dp >= domain_id && dp < domain_id + domain_count;
    }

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
