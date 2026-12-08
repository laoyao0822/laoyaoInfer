#pragma once

#include "kv_transfer/transfer_types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace laoyao::infer {

// 跨实例 KV 数据面薄抽象：仅封装注册、异步批量拷贝（READ / WRITE）、完成轮询与反注册 4 个原语。
// Phase T1 对接进程内 MockTransport；Phase T2 可无侵入对接 Mooncake / NIXL Worker RDMA 后端。
class TransportBackend {
public:
    virtual ~TransportBackend() = default;

    // 绑定异步完成唤醒回调（通常连接到 InstanceRuntime 的 WakeupSignal::notify）。
    virtual void set_wakeup(std::function<void()> wakeup) = 0;

    // 注册本实例某个物理 KV 池的连续基址段（HBM 或共享 HostDRAM，启动期仅注册一次）。
    virtual void register_pool(const PoolRegionInfo& region, void* buffer_ptr, std::size_t num_bytes) = 0;

    // 反注册已登记的物理池内存段。
    virtual void unregister_pool(std::size_t rank, PoolId local_pool_id) = 0;

    // 可选：缓存对端 Agent 不透明握手元数据（如 NIXL get_agent_metadata() blob），供后端懒建连。
    virtual void register_peer_agents(std::span<const AgentMetadata>) {}

    // 异步提交一批跨实例块拷贝操作（支持 RDMA READ 与 RDMA WRITE），返回唯一 batch_id。
    [[nodiscard]] virtual std::uint64_t submit_batch(std::span<const RemoteCopyOp> ops) = 0;

    // 非阻塞弹出全部已完成的拷贝批次状态。
    [[nodiscard]] virtual std::vector<TransferBatchCompletion> poll_completed() = 0;
};

}  // namespace laoyao::infer
