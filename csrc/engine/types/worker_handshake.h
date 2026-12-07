#pragma once

#include "kv_manager/components/cache_group.h"
#include "kv_manager/types/physical_page.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace laoyao::infer {

enum class CacheGroupKind { Full, Swa, LinearState };

// Worker 上报的单个缓存组规格，用于启动期汇总构造实例级 CacheGroup。
struct CacheGroupSpec {
    CacheGroupKind kind = CacheGroupKind::Full;
    std::size_t window_tokens = 0;        // Swa 必填（单位：token）。
    std::size_t checkpoint_interval = 0;  // LinearState (KDA) 必填（单位：token）。

    [[nodiscard]] CacheGroup to_cache_group() const {
        switch (kind) {
        case CacheGroupKind::Full:
            return CacheGroup::full();
        case CacheGroupKind::Swa:
            return CacheGroup::swa(window_tokens);
        case CacheGroupKind::LinearState:
            return CacheGroup::kda(checkpoint_interval);
        }
        throw std::invalid_argument("unhandled CacheGroupKind");
    }

    bool operator==(const CacheGroupSpec&) const = default;
};

// Worker 上报的单个本地池（L1 DeviceHBM 或 L2 共享 HostDRAM）容量及其服务的本地缓存组下标。
struct LocalPoolSpec {
    PoolId local_pool_id = 0;
    std::size_t available_blocks = 0;
    std::vector<std::size_t> group_indices = {};
    PoolTier tier = PoolTier::DeviceHBM;
    bool tp_shared = false;

    bool operator==(const LocalPoolSpec&) const = default;
};

// 单个 rank Worker 启动加载权重并探测显存后的握手汇报。
struct WorkerSpec {
    std::size_t rank = 0;
    std::size_t page_size = 0;
    std::vector<CacheGroupSpec> groups = {};
    std::vector<LocalPoolSpec> pools = {};

    bool operator==(const WorkerSpec&) const = default;
};

// Engine 跨 rank 对齐后下发给单个 Worker 的本地池分配指令（区分 HBM 与共享 DRAM）。
struct LocalPoolAllocation {
    PoolId local_pool_id = 0;
    std::size_t num_blocks = 0;
    PoolTier tier = PoolTier::DeviceHBM;

    bool operator==(const LocalPoolAllocation&) const = default;
};

struct KVInitPlan {
    std::size_t rank = 0;
    std::string cache_namespace;
    std::size_t page_size = 0;
    std::vector<LocalPoolAllocation> pools = {};

    bool operator==(const KVInitPlan&) const = default;
};

}  // namespace laoyao::infer
