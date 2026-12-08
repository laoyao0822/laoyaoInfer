#include "kv_transfer/mock_transport.h"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace laoyao::infer {

void MockTransportFabric::register_slab(const std::string& endpoint, std::size_t rank, PoolId local_pool_id, void* ptr,
                                        std::size_t num_bytes) {
    if (!ptr || num_bytes == 0) throw std::invalid_argument("mock transport slab requires non-null ptr and positive size");
    std::lock_guard lock(mutex_);
    slabs_[Key{endpoint, rank, local_pool_id}] = {static_cast<std::byte*>(ptr), num_bytes};
}

void MockTransportFabric::unregister_slab(const std::string& endpoint, std::size_t rank, PoolId local_pool_id) {
    std::lock_guard lock(mutex_);
    slabs_.erase(Key{endpoint, rank, local_pool_id});
}

MockTransportFabric::RegisteredSlab MockTransportFabric::find_slab(const std::string& endpoint, std::size_t rank,
                                                                   PoolId local_pool_id) const {
    std::lock_guard lock(mutex_);
    const auto it = slabs_.find(Key{endpoint, rank, local_pool_id});
    return it == slabs_.end() ? RegisteredSlab{} : it->second;
}

InProcessMockTransport::InProcessMockTransport(std::shared_ptr<MockTransportFabric> fabric, std::string local_endpoint)
    : fabric_(std::move(fabric)),
      local_endpoint_(std::move(local_endpoint)),
      worker_(&InProcessMockTransport::worker_loop, this) {
    if (!fabric_) throw std::invalid_argument("InProcessMockTransport requires non-null MockTransportFabric");
}

InProcessMockTransport::~InProcessMockTransport() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    for (const auto& [rank, local_pool] : owned_slabs_) {
        fabric_->unregister_slab(local_endpoint_, rank, local_pool);
    }
}

void InProcessMockTransport::set_wakeup(std::function<void()> wakeup) {
    std::lock_guard lock(mutex_);
    wakeup_ = std::move(wakeup);
}

void InProcessMockTransport::register_pool(const PoolRegionInfo& region, void* buffer_ptr, std::size_t num_bytes) {
    const std::string& ep = region.transport_endpoint.empty() ? local_endpoint_ : region.transport_endpoint;
    fabric_->register_slab(ep, region.rank, region.local_pool_id, buffer_ptr, num_bytes);
    std::lock_guard lock(mutex_);
    owned_slabs_.emplace_back(region.rank, region.local_pool_id);
}

void InProcessMockTransport::unregister_pool(std::size_t rank, PoolId local_pool_id) {
    fabric_->unregister_slab(local_endpoint_, rank, local_pool_id);
}

std::uint64_t InProcessMockTransport::submit_batch(std::span<const RemoteCopyOp> ops) {
    std::uint64_t id = 0;
    {
        std::lock_guard lock(mutex_);
        id = next_batch_id_++;
        pending_.push_back(PendingBatch{id, {ops.begin(), ops.end()}});
    }
    cv_.notify_one();
    return id;
}

std::vector<TransferBatchCompletion> InProcessMockTransport::poll_completed() {
    std::lock_guard lock(mutex_);
    return std::exchange(completed_, {});
}

void InProcessMockTransport::inject_failures(std::size_t count) {
    std::lock_guard lock(mutex_);
    remaining_failures_ = count;
}

void InProcessMockTransport::set_copy_delay(std::chrono::milliseconds delay) {
    std::lock_guard lock(mutex_);
    copy_delay_ = delay;
}

TransferBatchCompletion InProcessMockTransport::execute_batch(const PendingBatch& batch) {
    std::chrono::milliseconds delay{0};
    bool force_fail = false;
    {
        std::lock_guard lock(mutex_);
        delay = copy_delay_;
        if (remaining_failures_ > 0) {
            --remaining_failures_;
            force_fail = true;
        }
    }
    if (delay.count() > 0) std::this_thread::sleep_for(delay);
    if (force_fail) return {batch.batch_id, false, "injected transport failure"};

    if (!batch.ops.empty()) {
        if (batch.ops.front().direction == TransferDirection::RdmaWrite) {
            write_batches_.fetch_add(1, std::memory_order_relaxed);
        } else {
            read_batches_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    for (const auto& op : batch.ops) {
        const auto src = fabric_->find_slab(op.src_endpoint, op.src_rank, op.src_local_pool_id);
        const auto dst = fabric_->find_slab(op.dst_endpoint, op.dst_rank, op.dst_local_pool_id);
        if (!src.ptr || !dst.ptr) {
            return {batch.batch_id, false, "unregistered mock transport slab"};
        }
        if (op.src_offset + op.num_bytes > src.num_bytes || op.dst_offset + op.num_bytes > dst.num_bytes) {
            return {batch.batch_id, false, "mock transport copy range out of bounds"};
        }
        if (op.num_bytes > 0) {
            std::memcpy(dst.ptr + op.dst_offset, src.ptr + op.src_offset, op.num_bytes);
        }
    }
    return {batch.batch_id, true, {}};
}

void InProcessMockTransport::worker_loop() {
    while (true) {
        PendingBatch batch;
        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [this] { return stopping_ || !pending_.empty(); });
            if (stopping_ && pending_.empty()) return;
            batch = std::move(pending_.front());
            pending_.pop_front();
        }
        auto result = execute_batch(batch);
        std::function<void()> wake;
        {
            std::lock_guard lock(mutex_);
            completed_.push_back(std::move(result));
            wake = wakeup_;
        }
        if (wake) wake();
    }
}

}  // namespace laoyao::infer
