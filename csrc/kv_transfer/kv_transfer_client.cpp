#include "kv_transfer/kv_transfer_client.h"

#include "kv_transfer/wire_convert.h"

#include <grpcpp/client_context.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>

namespace laoyao::infer {

KVTransferClient::KVTransferClient(std::chrono::milliseconds rpc_timeout) : rpc_timeout_(rpc_timeout) {}

std::shared_ptr<transfer::v1::KVTransferService::Stub> KVTransferClient::ensure_stub(
    PeerEntry& entry, const std::string& peer_address) {
    if (!entry.stub) {
        auto channel = grpc::CreateChannel(peer_address, grpc::InsecureChannelCredentials());
        entry.stub = transfer::v1::KVTransferService::NewStub(channel);
    }
    return entry.stub;
}

std::shared_ptr<transfer::v1::KVTransferService::Stub> KVTransferClient::get_stub(const std::string& peer_address) {
    std::lock_guard lock(mutex_);
    return ensure_stub(peers_[peer_address], peer_address);
}

bool KVTransferClient::ensure_peer_info(const std::string& peer_address, PeerTransportInfo& out, std::string& err) {
    std::shared_ptr<transfer::v1::KVTransferService::Stub> stub;
    {
        std::lock_guard lock(mutex_);
        auto& entry = peers_[peer_address];
        if (entry.has_info) {
            out = entry.info;
            return true;
        }
        stub = ensure_stub(entry, peer_address);
    }

    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + rpc_timeout_);
    transfer::v1::GetPeerInfoRequest req;
    transfer::v1::PeerTransportInfoProto resp;
    const auto status = stub->GetPeerInfo(&ctx, req, &resp);
    if (!status.ok()) {
        err = "GetPeerInfo failed: " + status.error_message();
        return false;
    }

    auto info = detail::from_proto(resp);
    {
        std::lock_guard lock(mutex_);
        auto& entry = peers_[peer_address];
        entry.info = info;
        entry.has_info = true;
    }
    out = std::move(info);
    return true;
}

KVTransferClient::AcquireResult KVTransferClient::acquire_source(const std::string& peer_address,
                                                                 const transfer::v1::AcquireSourceRequest& req,
                                                                 const char* label) {
    AcquireResult res;
    if (!ensure_peer_info(peer_address, res.peer_info, res.error)) return res;

    auto stub = get_stub(peer_address);
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + rpc_timeout_);
    transfer::v1::AcquireSourceResponse resp;
    const auto status = stub->AcquireSource(&ctx, req, &resp);
    if (!status.ok()) {
        res.error = std::string(label) + " failed: " + status.error_message();
        return res;
    }
    res.rpc_ok = true;
    res.found = resp.found();
    if (res.found) res.descriptor = detail::from_proto(resp.source());
    return res;
}

KVTransferClient::AcquireResult KVTransferClient::acquire_export(const std::string& peer_address,
                                                                 const std::string& export_id) {
    transfer::v1::AcquireSourceRequest req;
    req.set_export_id(export_id);
    return acquire_source(peer_address, req, "AcquireSource(export_id)");
}

KVTransferClient::AcquireResult KVTransferClient::acquire_prefix(const std::string& peer_address,
                                                                 const std::string& cache_namespace,
                                                                 std::size_t page_size,
                                                                 std::span<const BlockHash> hashes,
                                                                 std::size_t min_tokens) {
    transfer::v1::AcquireSourceRequest req;
    auto* pq = req.mutable_prefix();
    pq->set_cache_namespace(cache_namespace);
    pq->set_page_size(page_size);
    pq->set_min_tokens(min_tokens);
    for (const auto& h : hashes) {
        pq->add_block_hashes(reinterpret_cast<const char*>(h.data()), h.size());
    }
    return acquire_source(peer_address, req, "AcquireSource(prefix)");
}

KVTransferClient::WriteResult KVTransferClient::trigger_write(const std::string& peer_address,
                                                              const std::string& lease_id,
                                                              std::span<const RemoteCopyOp> ops,
                                                              std::span<const AgentMetadata> peer_agents) {
    auto stub = get_stub(peer_address);
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + rpc_timeout_);
    transfer::v1::AcquireSourceRequest req;
    auto* wt = req.mutable_write_trigger();
    wt->set_lease_id(lease_id);
    for (const auto& op : ops) *wt->add_ops() = detail::to_proto(op);
    for (const auto& pa : peer_agents) {
        auto* msg = wt->add_peer_agents();
        msg->set_agent_name(pa.agent_name);
        msg->set_metadata(pa.metadata);
    }
    transfer::v1::AcquireSourceResponse resp;
    const auto status = stub->AcquireSource(&ctx, req, &resp);
    if (!status.ok()) return {false, "AcquireSource(write_trigger) failed: " + status.error_message()};
    if (!resp.write_ok()) return {false, resp.error().empty() ? "remote RDMA write failed" : resp.error()};
    return {true, {}};
}

bool KVTransferClient::release_source(const std::string& peer_address, const std::string& lease_id) {
    auto stub = get_stub(peer_address);
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + rpc_timeout_);
    transfer::v1::ReleaseSourceRequest req;
    req.set_lease_id(lease_id);
    transfer::v1::ReleaseSourceResponse resp;
    const auto status = stub->ReleaseSource(&ctx, req, &resp);
    return status.ok() && resp.released();
}

}  // namespace laoyao::infer
