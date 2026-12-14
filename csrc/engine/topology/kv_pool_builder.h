#pragma once

#include "engine/types/worker_handshake.h"
#include "engine/topology/parallel_topology.h"
#include "kv_manager/kv_layout.h"

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

// 某个 rank 上一个本地缓存组与实例级 KVManager 全局池/组的绑定关系。
struct RankGroupBinding {
    std::size_t global_group_id = 0;
    PoolId global_pool_id = 0;
    std::size_t local_group_id = 0;
    PoolId local_pool_id = 0;
    CacheGroupKind kind = CacheGroupKind::Full;
    PoolTier tier = PoolTier::DeviceHBM;
    bool striped = false;
    bool is_primary = true;  // true 表示主分配池（DeviceHBM 或 HiSparse HostDRAM 主池）；false 表示 L2 降级池。

    bool operator==(const RankGroupBinding&) const = default;
};

// 按 rank 索引的池绑定表，供 KvDeltaPlanner 与搬运规划器将全局池号翻译为各 rank 本地池号。
struct PoolBindingTable {
    std::vector<std::vector<RankGroupBinding>> by_rank;  // rank -> 该 rank 参与的全部本地组绑定（含 HBM 与共享 DRAM）。

    // 反查指定 rank 上与 global_pool_id 对应的本地池号（覆盖 HBM 与共享 DRAM）。
    [[nodiscard]] std::optional<PoolId> find_local_pool(std::size_t rank, PoolId global_pool_id) const {
        if (rank >= by_rank.size()) return std::nullopt;
        for (const auto& binding : by_rank[rank]) {
            if (binding.global_pool_id == global_pool_id) return binding.local_pool_id;
        }
        return std::nullopt;
    }
};

// 启动期显存池构建产物：一份静态池布局给 KVManager，N 份 KVInitPlan 与共享内存段描述给各 Worker，绑定表给规划器。
struct BuiltKVPools {
    KVLayout kv_layout;
    std::vector<KVInitPlan> worker_plans;
    PoolBindingTable bindings;
    std::vector<SharedRegionSpec> shared_regions;
    std::vector<CacheGroupSpec> group_specs;
};

// 启动期一次性显存池构建器：汇总全卡显存与组规格，按并行拓扑对齐并构建静态物理显存池与绑定表。
class KVPoolBuilder {
public:
    [[nodiscard]] static BuiltKVPools build(const ParallelTopology& topology, std::string cache_namespace,
                                            std::span<const WorkerSpec> specs);
};

}  // namespace laoyao::infer
