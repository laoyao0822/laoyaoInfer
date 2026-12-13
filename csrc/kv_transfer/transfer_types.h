#pragma once

#include "engine/topology/kv_pool_builder.h"
#include "engine/topology/parallel_topology.h"
#include "engine/types/worker_handshake.h"
#include "kv_manager/components/slot_types.h"
#include "kv_manager/kv_layout.h"
#include "kv_manager/kv_manager.h"
#include "scheduler/request/request_io/gateway_request.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

// 物理数据面传输方向（与控制面 Pull 握手解耦）。
enum class TransferDirection {
    RdmaRead,   // 目标端 Worker 主动从源端内存读取（如 NIXL）。
    RdmaWrite,  // 目标端附带预留页地址，由源端 Worker 主动写入目标端（如 Mooncake）。
};

// 单个 rank 上单个物理 KV 池（HBM 或共享 HostDRAM）的 RDMA/传输注册元数据。
struct PoolRegionInfo {
    std::size_t rank = 0;
    std::size_t dp_rank = 0;
    std::size_t pp_rank = 0;
    std::size_t cp_rank = 0;
    std::size_t tp_rank = 0;
    std::size_t shard_rank = 0;  // 片内分片号（常规池=tp_rank，跨 DP 共享池=stage_idx % shard_size）。
    std::size_t shard_size = 0;  // 0 表示默认所属实例的 tp_size。
    PoolId global_pool_id = 0;
    PoolId local_pool_id = 0;
    PoolTier tier = PoolTier::DeviceHBM;
    bool tp_shared = false;
    std::size_t bytes_per_block = 0;
    std::size_t num_blocks = 0;
    // 可选 Layer-First 物理几何（num_layers == 0 表示扁平 Block-First 布局，兼容进程内 Mock）。
    std::size_t num_layers = 0;
    std::size_t page_bytes_per_layer = 0;
    std::size_t page_offset = 0;
    std::size_t layer_stride_bytes = 0;
    std::uint32_t device_id = 0;
    std::uint64_t base_addr = 0;
    std::uint32_t rkey = 0;
    std::string transport_endpoint;

    bool operator==(const PoolRegionInfo&) const = default;
};

// 单个传输 Agent 的不透明握手元数据（如 NIXL get_agent_metadata() 二进制 blob）。
struct AgentMetadata {
    std::string agent_name;
    std::string metadata;

    bool operator==(const AgentMetadata&) const = default;
};

// 实例级静态传输描述快照（通过 GetPeerInfo 首次建连交换并缓存，运行期不可变）。
struct PeerTransportInfo {
    std::string instance_id;
    std::string cache_namespace;
    std::size_t page_size = 0;
    std::size_t dp_size = 1;
    std::size_t tp_size = 1;
    std::size_t pp_size = 1;
    std::size_t cp_size = 1;
    TransferDirection preferred_direction = TransferDirection::RdmaRead;
    std::vector<CacheGroupSpec> groups;
    std::vector<PoolRegionInfo> pools;
    std::vector<AgentMetadata> agent_metadatas;

    bool operator==(const PeerTransportInfo&) const = default;
};

// 源端导出的单个槽位描述（满页或尾页/KDA 活槽共用同构结构）。
struct ExportSlot {
    std::size_t group_id = 0;
    std::size_t logical_idx = 0;
    std::size_t end_tokens = 0;  // 满页为 (logical_idx + 1) * page_size；尾槽/KDA 活槽为 valid_tokens。
    SlotPages pages;
};

// 源端导出的同构只读页描述（export_prefix 与 export_request 统一产出，拉取端不感知源角色）。
struct SourceDescriptor {
    std::string lease_id;
    std::size_t valid_tokens = 0;
    std::vector<ExportSlot> full_slots;
    std::vector<ExportSlot> tail_slots;
    std::vector<TokenId> handoff_tokens;
};

// 全局池页级拷贝意图（交由 TransferPlanner 翻译为按 rank 字节偏移的 RemoteCopyOp）。
struct PageCopyPair {
    PoolId src_global_pool_id = 0;
    PageId src_page_id = 0;
    PoolId dst_global_pool_id = 0;
    PageId dst_page_id = 0;
};

// 单条跨实例连续块拷贝指令（对应源/目标物理池内一段连续字节）。
struct RemoteCopyOp {
    TransferDirection direction = TransferDirection::RdmaRead;
    std::string src_endpoint;
    std::size_t src_rank = 0;
    PoolId src_local_pool_id = 0;
    PoolTier src_tier = PoolTier::DeviceHBM;
    std::uint32_t src_device_id = 0;
    std::uint64_t src_base_addr = 0;
    std::uint32_t src_rkey = 0;
    std::size_t src_offset = 0;

    std::string dst_endpoint;
    std::size_t dst_rank = 0;
    PoolId dst_local_pool_id = 0;
    PoolTier dst_tier = PoolTier::DeviceHBM;
    std::uint32_t dst_device_id = 0;
    std::uint64_t dst_base_addr = 0;
    std::uint32_t dst_rkey = 0;
    std::size_t dst_offset = 0;

    std::size_t num_bytes = 0;

    bool operator==(const RemoteCopyOp&) const = default;
};

// 底层传输后端单批次异步完成回执。
struct TransferBatchCompletion {
    std::uint64_t batch_id = 0;
    bool ok = true;
    std::string error;
};

// 根据启动期拓扑、KVManager、池绑定表、Worker 分配计划与可选 InitAck 注册元数据构造静态 PeerTransportInfo。
[[nodiscard]] PeerTransportInfo build_peer_transport_info(
    std::string instance_id, const ParallelTopology& topology, const KVManager& kv_manager,
    const PoolBindingTable& bindings, std::span<const KVInitPlan> worker_plans,
    std::span<const CacheGroupSpec> group_specs, std::string transport_endpoint,
    TransferDirection preferred_direction = TransferDirection::RdmaRead,
    std::span<const std::optional<WorkerTransferMeta>> worker_transfer_metas = {});

}  // namespace laoyao::infer
