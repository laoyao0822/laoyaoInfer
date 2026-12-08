#pragma once

#include "kv_transfer/transport_backend.h"

#include <cstdint>
#include <functional>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace laoyao::infer {

// 基于每 rank 独立 POSIX Unix socket（LAOYAO_TRANSFER_FD）的异步传输后端：
// C++ 控制面零 NIXL/UCX 依赖，仅下发 LoadPeerAgent（按需懒发一次）与 SubmitTransferBatch，
// 由各 Python Worker 的后台传输线程独立执行真实 RDMA READ / WRITE，完全脱离 model.forward()。
class IpcTransportBackend final : public TransportBackend {
public:
    explicit IpcTransportBackend(std::vector<int> rank_fds);
    ~IpcTransportBackend() override;
    IpcTransportBackend(const IpcTransportBackend&) = delete;
    IpcTransportBackend& operator=(const IpcTransportBackend&) = delete;

    void set_wakeup(std::function<void()> wakeup) override;
    void register_pool(const PoolRegionInfo&, void*, std::size_t) override {}
    void unregister_pool(std::size_t, PoolId) override {}
    void register_peer_agents(std::span<const AgentMetadata> agents) override;
    [[nodiscard]] std::uint64_t submit_batch(std::span<const RemoteCopyOp> ops) override;
    [[nodiscard]] std::vector<TransferBatchCompletion> poll_completed() override;

private:
    struct ParentBatch {
        std::size_t remaining = 0;
        bool ok = true;
        std::string error;
    };

    void reader_loop();
    void complete_sub_batch(std::uint64_t sub_id, bool ok, std::string error);
    void fail_rank_batches(std::size_t rank, const std::string& reason);
    void shutdown();

    std::vector<int> rank_fds_;
    int stop_pipe_[2] = {-1, -1};
    mutable std::mutex mutex_;
    std::function<void()> wakeup_;
    std::unordered_map<std::string, std::string> peer_agents_;
    std::vector<std::set<std::string>> loaded_agents_by_rank_;
    std::uint64_t next_batch_id_ = 1;
    std::uint64_t next_sub_id_ = 1;
    std::unordered_map<std::uint64_t, ParentBatch> parent_batches_;
    std::unordered_map<std::uint64_t, std::pair<std::uint64_t, std::size_t>> sub_to_parent_;  // sub_id -> (batch_id, rank)
    std::vector<TransferBatchCompletion> completed_;
    bool shutdown_ = false;
    std::thread reader_thread_;
};

}  // namespace laoyao::infer
