#pragma once

#include "kv_manager/components/cache_group.h"
#include "kv_manager/types/physical_page.h"

#include <cstddef>
#include <cstdint>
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
    std::size_t bytes_per_block = 0;  // 单逻辑块总字节数（0 表示仅控制面逻辑池，不创建物理共享内存）。
    std::size_t shard_size = 0;       // 0 表示默认 tp_size；大于 tp_size 时同组 rank 合并为单一跨 DP 共享池。

    bool operator==(const LocalPoolSpec&) const = default;
};

// 单个 rank Worker 启动加载权重并探测显存后的握手汇报。
struct WorkerSpec {
    std::size_t rank = 0;
    std::size_t page_size = 0;
    std::vector<CacheGroupSpec> groups = {};
    std::vector<LocalPoolSpec> pools = {};
    std::int32_t numa_node = -1;  // GPU 本地 PCI NUMA 节点（<0 表示不强制 NUMA 绑定）。

    bool operator==(const WorkerSpec&) const = default;
};

// Engine 跨 rank 规划出的单个跨进程共享内存段描述（纯逻辑规格，由 IpcWorkerChannel 分配真实 memfd）。
struct SharedRegionSpec {
    std::size_t region_id = 0;
    std::size_t num_bytes = 0;
    std::int32_t numa_node = -1;

    bool operator==(const SharedRegionSpec&) const = default;
};

// Engine 跨 rank 对齐后下发给单个 Worker 的本地池分配指令（区分 HBM 与共享 DRAM）。
struct LocalPoolAllocation {
    PoolId local_pool_id = 0;
    std::size_t num_blocks = 0;
    PoolTier tier = PoolTier::DeviceHBM;
    std::size_t bytes_per_block = 0;  // 对齐后的单逻辑块总字节数（0 表示不创建共享内存）。
    std::int32_t shm_fd_index = -1;   // >= 0 时指向随 InitKV 经 SCM_RIGHTS 附带的第 k 个 memfd。

    bool operator==(const LocalPoolAllocation&) const = default;
};

struct KVInitPlan {
    std::size_t rank = 0;
    std::string cache_namespace;
    std::size_t page_size = 0;
    std::vector<LocalPoolAllocation> pools = {};
    // 进程内元数据（不走 wire）：按 shm_fd_index 顺序映射至 BuiltKVPools::shared_regions 中的 region_id。
    std::vector<std::size_t> shm_region_ids = {};

    bool operator==(const KVInitPlan&) const = default;
};

// Worker 在 InitKV 分配完物理池并完成跨实例传输注册后，通过 InitAck 回报的单池 Layer-First 几何与地址。
struct RegisteredPoolInfo {
    PoolId local_pool_id = 0;
    PoolTier tier = PoolTier::DeviceHBM;
    std::uint64_t base_addr = 0;
    std::size_t num_layers = 0;
    std::size_t page_bytes_per_layer = 0;
    std::size_t page_offset = 0;         // HBM 及 HostDRAM 主池 = 1（0 号 padding 槽）；L2 HostDRAM = 0。
    std::size_t layer_stride_bytes = 0;  // (num_blocks + page_offset) * page_bytes_per_layer。
    std::uint32_t device_id = 0;
    std::uint32_t rkey = 0;

    bool operator==(const RegisteredPoolInfo&) const = default;
};

// 单个 rank Worker 在 InitAck 中附带的跨实例传输注册元数据（C++ 侧不透明透传，零 NIXL/UCX 依赖）。
struct WorkerTransferMeta {
    std::string agent_name;
    std::string agent_metadata;  // 不透明二进制 blob（如 NIXL get_agent_metadata()）。
    std::vector<RegisteredPoolInfo> pools = {};

    bool operator==(const WorkerTransferMeta&) const = default;
};

}  // namespace laoyao::infer
