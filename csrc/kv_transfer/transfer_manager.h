#pragma once

#include "kv_manager/kv_lease/pending_kv.h"
#include "kv_manager/kv_lease/prefix_pin.h"
#include "kv_manager/kv_manager.h"
#include "kv_transfer/kv_transfer_client.h"
#include "kv_transfer/transfer_planner.h"
#include "kv_transfer/transfer_types.h"
#include "kv_transfer/transport_backend.h"
#include "kv_transfer_service.grpc.pb.h"
#include "scheduler/kv_transfer_coordinator.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace laoyao::infer {

struct TransferManagerConfig {
    std::string advertise_address;  // 本实例对外 gRPC 地址（写入 P->D HandoffMeta）。
    TransferDirection direction = TransferDirection::RdmaRead;
    std::chrono::milliseconds export_ttl{30000};
    std::chrono::milliseconds rpc_timeout{5000};
    std::size_t rpc_threads = 2;
};

// 跨实例统一对称 Pull KV 传输管理器：
// 1. 实现 KVTransferCoordinator，与 Engine 平级挂在 InstanceRuntime 中，由控制线程每轮 drive() 统一驱动；
// 2. 同时承担 Exporter（PrefixPin / PromptLast 冻结导出 + TTL 回收）与 Puller（两步确认 + PendingKV 去重 + StagingPages）；
// 3. 对外暴露极简 3-RPC gRPC KVTransferService，直接复用实例现有 RequestServer 端口。
class TransferManager final : public KVTransferCoordinator {
public:
    TransferManager(KVManager& kv_manager, PeerTransportInfo local_info, std::shared_ptr<TransportBackend> transport,
                    std::function<void()> wakeup, TransferManagerConfig config = {});
    ~TransferManager() override;
    TransferManager(const TransferManager&) = delete;
    TransferManager& operator=(const TransferManager&) = delete;

    // 绑定对外广播地址（如 RequestServer 绑定 0 端口拿到真实端口后更新；已有显式配置时不覆盖）。
    void set_advertise_address_if_empty(std::string address);

    // 供 RequestServer::add_service() 挂载到实例共享 gRPC 服务端口上。
    [[nodiscard]] grpc::Service* grpc_service();

    // 在 RequestServer::stop() 之前调用：立即拒绝等待中的入站 RPC promise，防停机死锁。
    void begin_shutdown();

    // KVTransferCoordinator 接口（全部在控制线程调用）。
    bool drive() override;
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> next_deadline() const override;
    [[nodiscard]] HandoffMeta export_request(const std::string& request_id,
                                             std::span<const TokenId> handoff_tokens) override;
    void cancel_export(const std::string& request_id) override;
    void submit_pull(const std::string& request_id, const RemoteKVHint& hint,
                     std::span<const TokenId> prompt_token_ids, std::span<const PoolId> allowed_pools,
                     std::span<const PoolId> target_pools,
                     std::span<const MultimodalSpan> mm_spans = {}) override;
    void cancel_pull(const std::string& request_id) override;
    [[nodiscard]] std::vector<PullOutcome> take_pull_outcomes() override;
    [[nodiscard]] std::vector<ExportRelease> take_released_exports() override;

    // 只读观测辅助（供单测与诊断使用）。
    [[nodiscard]] std::size_t active_export_count() const;
    [[nodiscard]] std::size_t active_pull_count() const { return pulls_by_id_.size(); }
    [[nodiscard]] const PeerTransportInfo& local_info() const { return local_info_; }

private:
    class GrpcServiceImpl;

    struct ExportEntry {
        SourceDescriptor descriptor;
        bool is_request_export = false;
        std::string request_id;
        std::chrono::steady_clock::time_point expires_at;
        std::size_t in_flight_writes = 0;
        bool release_pending = false;
    };

    struct InboundPrefixRequest {
        std::vector<BlockHash> hashes;
        std::size_t min_tokens = 0;
        std::shared_ptr<std::promise<std::optional<SourceDescriptor>>> promise;
    };

    struct InboundWriteRequest {
        std::string lease_id;
        std::vector<RemoteCopyOp> ops;
        std::vector<AgentMetadata> peer_agents;
        std::shared_ptr<std::promise<TransferBatchCompletion>> promise;
    };

    struct ActiveWriteBatch {
        std::string lease_id;
        std::shared_ptr<std::promise<TransferBatchCompletion>> promise;
    };

    struct PullJob {
        enum class Phase { Acquiring, Copying, WaitingPending };

        std::uint64_t job_id = 0;
        std::string request_id;
        RemoteKVHint hint;
        std::vector<TokenId> prompt_tokens;
        std::vector<MultimodalSpan> mm_spans;
        std::vector<PoolId> allowed_pools;
        std::vector<PoolId> target_pools;
        Phase phase = Phase::Acquiring;
        bool cancelled = false;
        bool unsettled = false;
        bool source_released = false;
        SourceDescriptor descriptor;
        std::shared_ptr<const PendingKV> pending;
    };

    struct AcquireDoneEvent {
        std::uint64_t job_id = 0;
        KVTransferClient::AcquireResult result;
    };

    struct WriteDoneEvent {
        std::uint64_t job_id = 0;
        KVTransferClient::WriteResult result;
    };

    using PullEvent = std::variant<AcquireDoneEvent, WriteDoneEvent>;

    // 供 GrpcServiceImpl 在 gRPC 线程调用的内部入口。
    std::optional<SourceDescriptor> lookup_export_fast(const std::string& export_id);
    std::optional<SourceDescriptor> acquire_prefix_blocking(std::vector<BlockHash> hashes, std::size_t min_tokens = 0);
    TransferBatchCompletion trigger_write_blocking(const std::string& lease_id, std::vector<RemoteCopyOp> ops,
                                                   std::vector<AgentMetadata> peer_agents);
    void enqueue_release(std::string lease_id);

    // 控制线程驱动子步骤。
    bool process_inbound_prefix();
    bool process_inbound_writes();
    bool poll_transport();
    bool process_pull_events();
    bool process_releases_and_ttl();
    bool advance_waiting_pulls();

    void on_acquire_done(PullJob& job, KVTransferClient::AcquireResult&& res);
    void on_copy_done(PullJob& job, bool ok);
    void finalize_ready_job(PullJob& job);
    void abort_pending(PullJob& job);
    void fail_job(PullJob& job);
    void push_pull_event(PullEvent event);
    void release_export_locked_free(const std::string& lease_id);
    void post_rpc_task(std::function<void()> task);
    void schedule_remote_release(const std::string& peer_address, const std::string& lease_id);
    void rpc_worker_loop();

    KVManager& kv_manager_;
    PeerTransportInfo local_info_;
    std::shared_ptr<TransportBackend> transport_;
    std::function<void()> wakeup_;
    TransferManagerConfig config_;
    KVTransferClient client_;
    std::unique_ptr<GrpcServiceImpl> grpc_service_;

    // 导出表：export_mutex_ 同时保护 exports_by_id_ 与 advertise_address_（供 gRPC 热路径读）。
    mutable std::mutex export_mutex_;
    std::string advertise_address_;
    std::unordered_map<std::string, ExportEntry> exports_by_id_;

    // 仅控制线程访问的导出辅助索引。
    std::unordered_map<std::string, std::shared_ptr<const PrefixPin>> prefix_pins_;
    std::unordered_map<std::string, std::string> request_to_export_;
    std::uint64_t next_export_seq_ = 1;
    std::vector<ExportRelease> released_exports_;

    // 入站队列（gRPC 线程 / 出站 RPC 线程写 -> 控制线程 drive() 读）。
    std::mutex inbound_mutex_;
    bool stopping_ = false;
    std::deque<InboundPrefixRequest> inbound_prefix_;
    std::deque<InboundWriteRequest> inbound_writes_;
    std::deque<std::string> inbound_releases_;
    std::deque<PullEvent> inbound_pull_events_;

    // 仅控制线程访问的在途批次与拉取任务状态。
    std::unordered_map<std::uint64_t, ActiveWriteBatch> active_write_batches_;
    std::unordered_map<std::uint64_t, std::uint64_t> read_batch_to_job_;
    std::unordered_map<std::uint64_t, PullJob> pulls_by_id_;
    std::unordered_map<std::string, std::uint64_t> request_to_pull_;
    std::uint64_t next_job_id_ = 1;
    std::vector<PullOutcome> pull_outcomes_;

    // 轻量出站 RPC 线程池（保证控制线程绝不被远端 RPC 阻塞，且双向拉取零死锁）。
    std::mutex rpc_mutex_;
    std::condition_variable rpc_cv_;
    bool rpc_stopping_ = false;
    std::deque<std::function<void()>> rpc_tasks_;
    std::vector<std::thread> rpc_workers_;
};

}  // namespace laoyao::infer
