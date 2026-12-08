#pragma once

#include "kv_transfer/transport_backend.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace laoyao::infer {

// 进程内共享虚拟网络织网：在多实例单进程测试中维护各实例注册的物理 KV 池内存视图，
// 使 InProcessMockTransport 能执行真实字节级 memcpy（同时覆盖 RDMA READ 与 RDMA WRITE）。
class MockTransportFabric {
public:
    struct RegisteredSlab {
        std::byte* ptr = nullptr;
        std::size_t num_bytes = 0;
    };

    void register_slab(const std::string& endpoint, std::size_t rank, PoolId local_pool_id, void* ptr,
                       std::size_t num_bytes);
    void unregister_slab(const std::string& endpoint, std::size_t rank, PoolId local_pool_id);
    [[nodiscard]] RegisteredSlab find_slab(const std::string& endpoint, std::size_t rank, PoolId local_pool_id) const;

private:
    using Key = std::tuple<std::string, std::size_t, PoolId>;
    mutable std::mutex mutex_;
    std::map<Key, RegisteredSlab> slabs_;
};

// Phase T1 进程内异步传输实现：在后台线程执行真实内存拷贝并触发 WakeupSignal，支持故障与延迟注入。
class InProcessMockTransport final : public TransportBackend {
public:
    InProcessMockTransport(std::shared_ptr<MockTransportFabric> fabric, std::string local_endpoint);
    ~InProcessMockTransport() override;
    InProcessMockTransport(const InProcessMockTransport&) = delete;
    InProcessMockTransport& operator=(const InProcessMockTransport&) = delete;

    void set_wakeup(std::function<void()> wakeup) override;
    void register_pool(const PoolRegionInfo& region, void* buffer_ptr, std::size_t num_bytes) override;
    void unregister_pool(std::size_t rank, PoolId local_pool_id) override;
    [[nodiscard]] std::uint64_t submit_batch(std::span<const RemoteCopyOp> ops) override;
    [[nodiscard]] std::vector<TransferBatchCompletion> poll_completed() override;

    // 测试辅助：注入后续 N 个批次失败、模拟传输延迟，以及读取累计执行的 READ/WRITE 批次数。
    void inject_failures(std::size_t count);
    void set_copy_delay(std::chrono::milliseconds delay);
    [[nodiscard]] std::size_t read_batches_executed() const { return read_batches_.load(); }
    [[nodiscard]] std::size_t write_batches_executed() const { return write_batches_.load(); }

private:
    struct PendingBatch {
        std::uint64_t batch_id = 0;
        std::vector<RemoteCopyOp> ops;
    };

    void worker_loop();
    TransferBatchCompletion execute_batch(const PendingBatch& batch);

    std::shared_ptr<MockTransportFabric> fabric_;
    std::string local_endpoint_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::function<void()> wakeup_;
    std::deque<PendingBatch> pending_;
    std::vector<TransferBatchCompletion> completed_;
    std::vector<std::pair<std::size_t, PoolId>> owned_slabs_;
    std::uint64_t next_batch_id_ = 1;
    std::size_t remaining_failures_ = 0;
    std::chrono::milliseconds copy_delay_{0};
    bool stopping_ = false;
    std::atomic<std::size_t> read_batches_{0};
    std::atomic<std::size_t> write_batches_{0};
    std::thread worker_;
};

}  // namespace laoyao::infer
