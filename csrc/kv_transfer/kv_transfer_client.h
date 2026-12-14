#pragma once

#include "kv_manager/prefix_manager/block_hash.h"
#include "kv_transfer/transfer_types.h"
#include "kv_transfer_service.grpc.pb.h"

#include <chrono>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>

namespace laoyao::infer {

// 面向对端 KVTransferService 的轻量 gRPC 客户端池：按对端地址复用 Channel/Stub 并缓存静态 PeerTransportInfo。
class KVTransferClient {
public:
    explicit KVTransferClient(std::chrono::milliseconds rpc_timeout = std::chrono::milliseconds{5000});

    struct AcquireResult {
        bool rpc_ok = false;
        bool found = false;
        std::string error;
        PeerTransportInfo peer_info;
        SourceDescriptor descriptor;
    };

    struct WriteResult {
        bool ok = false;
        std::string error;
    };

    // 首次访问对端时通过 GetPeerInfo 缓存静态拓扑，随后按 export_id 拉取源端只读描述。
    [[nodiscard]] AcquireResult acquire_export(const std::string& peer_address, const std::string& export_id);

    // 首次访问对端时缓存拓扑，随后按链式 BlockHash[] 查询并在源端命中严格大于 min_tokens 时加 PrefixPin。
    [[nodiscard]] AcquireResult acquire_prefix(const std::string& peer_address, const std::string& cache_namespace,
                                               std::size_t page_size, std::span<const BlockHash> hashes,
                                               std::size_t min_tokens = 0);

    // 物理 RDMA WRITE 模式：触发源端执行批量写入（附带目标端 agent 元数据供源端懒建连）并就地释放租约。
    [[nodiscard]] WriteResult trigger_write(const std::string& peer_address, const std::string& lease_id,
                                            std::span<const RemoteCopyOp> ops,
                                            std::span<const AgentMetadata> peer_agents = {});

    // 释放源端导出租约（PrefixPin 或 PromptLast RequestKV）。
    bool release_source(const std::string& peer_address, const std::string& lease_id);

private:
    struct PeerEntry {
        std::shared_ptr<transfer::v1::KVTransferService::Stub> stub;
        bool has_info = false;
        PeerTransportInfo info;
    };

    static std::shared_ptr<transfer::v1::KVTransferService::Stub> ensure_stub(PeerEntry& entry,
                                                                              const std::string& peer_address);
    std::shared_ptr<transfer::v1::KVTransferService::Stub> get_stub(const std::string& peer_address);
    bool ensure_peer_info(const std::string& peer_address, PeerTransportInfo& out, std::string& err);
    AcquireResult acquire_source(const std::string& peer_address, const transfer::v1::AcquireSourceRequest& req,
                                 const char* label);

    std::chrono::milliseconds rpc_timeout_;
    std::mutex mutex_;
    std::unordered_map<std::string, PeerEntry> peers_;
};

}  // namespace laoyao::infer
