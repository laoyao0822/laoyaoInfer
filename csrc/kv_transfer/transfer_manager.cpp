#include "kv_transfer/transfer_manager.h"

#include "kv_transfer/wire_convert.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace laoyao::infer {
namespace {

using StageCoord = std::pair<std::size_t, std::size_t>;  // (pp_rank, cp_rank)

StageCoord pool_stage_coord(const PeerTransportInfo& info, PoolId global_pool_id) {
    bool found = false;
    StageCoord best{0, 0};
    for (const auto& r : info.pools) {
        if (r.global_pool_id != global_pool_id) continue;
        const StageCoord cur{r.pp_rank, r.cp_rank};
        if (!found || cur < best) {
            best = cur;
            found = true;
        }
    }
    if (!found) throw std::invalid_argument("pool_id missing in PeerTransportInfo");
    return best;
}

void append_slot_pairs(const PeerTransportInfo& src_info, const PeerTransportInfo& dst_info,
                       std::span<const PhysicalPage> src_pages, std::span<const PhysicalPage> dst_pages,
                       std::vector<PageCopyPair>& out) {
    if (src_pages.size() != dst_pages.size() || src_pages.empty()) {
        throw std::invalid_argument("source and destination SlotPages size mismatch");
    }
    if (src_pages.size() == 1) {
        out.push_back({src_pages[0].pool_id, src_pages[0].page_id, dst_pages[0].pool_id, dst_pages[0].page_id});
        return;
    }
    std::map<StageCoord, PhysicalPage> src_by_stage;
    for (const auto& p : src_pages) src_by_stage.emplace(pool_stage_coord(src_info, p.pool_id), p);
    for (const auto& dst_p : dst_pages) {
        const auto coord = pool_stage_coord(dst_info, dst_p.pool_id);
        const auto it = src_by_stage.find(coord);
        if (it == src_by_stage.end()) {
            throw std::invalid_argument("missing matching (pp, cp) source page for multi-pool slot");
        }
        out.push_back({it->second.pool_id, it->second.page_id, dst_p.pool_id, dst_p.page_id});
    }
}

}  // namespace

class TransferManager::GrpcServiceImpl final : public transfer::v1::KVTransferService::Service {
public:
    explicit GrpcServiceImpl(TransferManager& owner) : owner_(owner) {}

    grpc::Status GetPeerInfo(grpc::ServerContext*, const transfer::v1::GetPeerInfoRequest*,
                             transfer::v1::PeerTransportInfoProto* response) override {
        *response = detail::to_proto(owner_.local_info());
        return grpc::Status::OK;
    }

    grpc::Status AcquireSource(grpc::ServerContext*, const transfer::v1::AcquireSourceRequest* request,
                               transfer::v1::AcquireSourceResponse* response) override {
        namespace wire = transfer::v1;
        switch (request->target_case()) {
        case wire::AcquireSourceRequest::kExportId: {
            if (request->export_id().empty()) {
                return {grpc::StatusCode::INVALID_ARGUMENT, "export_id must not be empty"};
            }
            if (auto desc = owner_.lookup_export_fast(request->export_id())) {
                response->set_found(true);
                *response->mutable_source() = detail::to_proto(*desc);
            } else {
                response->set_found(false);
            }
            return grpc::Status::OK;
        }
        case wire::AcquireSourceRequest::kPrefix: {
            const auto& pq = request->prefix();
            if (pq.cache_namespace() != owner_.local_info().cache_namespace ||
                pq.page_size() != owner_.local_info().page_size) {
                return {grpc::StatusCode::INVALID_ARGUMENT, "incompatible cache_namespace or page_size"};
            }
            std::vector<BlockHash> hashes;
            hashes.reserve(static_cast<std::size_t>(pq.block_hashes_size()));
            for (const auto& raw : pq.block_hashes()) {
                if (raw.size() != sizeof(BlockHash)) {
                    return {grpc::StatusCode::INVALID_ARGUMENT, "invalid BlockHash length"};
                }
                BlockHash h{};
                std::memcpy(h.data(), raw.data(), sizeof(BlockHash));
                hashes.push_back(h);
            }
            if (auto desc = owner_.acquire_prefix_blocking(std::move(hashes), static_cast<std::size_t>(pq.min_tokens()))) {
                response->set_found(true);
                *response->mutable_source() = detail::to_proto(*desc);
            } else {
                response->set_found(false);
            }
            return grpc::Status::OK;
        }
        case wire::AcquireSourceRequest::kWriteTrigger: {
            const auto& wt = request->write_trigger();
            if (wt.lease_id().empty()) {
                return {grpc::StatusCode::INVALID_ARGUMENT, "write_trigger requires lease_id"};
            }
            std::vector<RemoteCopyOp> ops;
            ops.reserve(static_cast<std::size_t>(wt.ops_size()));
            for (const auto& op : wt.ops()) ops.push_back(detail::from_proto(op));
            std::vector<AgentMetadata> peer_agents;
            peer_agents.reserve(static_cast<std::size_t>(wt.peer_agents_size()));
            for (const auto& pa : wt.peer_agents()) peer_agents.push_back({pa.agent_name(), pa.metadata()});
            const auto res = owner_.trigger_write_blocking(wt.lease_id(), std::move(ops), std::move(peer_agents));
            response->set_write_ok(res.ok);
            if (!res.ok) response->set_error(res.error);
            return grpc::Status::OK;
        }
        case wire::AcquireSourceRequest::TARGET_NOT_SET:
            return {grpc::StatusCode::INVALID_ARGUMENT, "AcquireSourceRequest target is required"};
        }
        return {grpc::StatusCode::INTERNAL, "unhandled AcquireSourceRequest target"};
    }

    grpc::Status ReleaseSource(grpc::ServerContext*, const transfer::v1::ReleaseSourceRequest* request,
                               transfer::v1::ReleaseSourceResponse* response) override {
        if (request->lease_id().empty()) {
            return {grpc::StatusCode::INVALID_ARGUMENT, "lease_id must not be empty"};
        }
        owner_.enqueue_release(request->lease_id());
        response->set_released(true);
        return grpc::Status::OK;
    }

private:
    TransferManager& owner_;
};

TransferManager::TransferManager(KVManager& kv_manager, PeerTransportInfo local_info,
                                 std::shared_ptr<TransportBackend> transport, std::function<void()> wakeup,
                                 TransferManagerConfig config)
    : kv_manager_(kv_manager),
      local_info_(std::move(local_info)),
      transport_(std::move(transport)),
      wakeup_(std::move(wakeup)),
      config_(std::move(config)),
      client_(config_.rpc_timeout),
      grpc_service_(std::make_unique<GrpcServiceImpl>(*this)),
      advertise_address_(config_.advertise_address) {
    if (!transport_) throw std::invalid_argument("TransferManager requires non-null TransportBackend");
    if (local_info_.page_size != kv_manager_.page_size() ||
        local_info_.cache_namespace != kv_manager_.cache_namespace()) {
        throw std::invalid_argument("PeerTransportInfo does not match KVManager page_size/cache_namespace");
    }
    transport_->set_wakeup([this] {
        if (wakeup_) wakeup_();
    });
    const auto num_threads = std::max<std::size_t>(1, config_.rpc_threads);
    rpc_workers_.reserve(num_threads);
    for (std::size_t i = 0; i < num_threads; ++i) {
        rpc_workers_.emplace_back(&TransferManager::rpc_worker_loop, this);
    }
}

TransferManager::~TransferManager() {
    begin_shutdown();
    {
        std::lock_guard lock(rpc_mutex_);
        rpc_stopping_ = true;
    }
    rpc_cv_.notify_all();
    for (auto& t : rpc_workers_) {
        if (t.joinable()) t.join();
    }
    // 确保所有暂存页与 PrefixPin 在 TransferManager 析构时安全清空。
    pulls_by_id_.clear();
    prefix_pins_.clear();
}

void TransferManager::set_advertise_address_if_empty(std::string address) {
    std::lock_guard lock(export_mutex_);
    if (advertise_address_.empty()) advertise_address_ = std::move(address);
}

grpc::Service* TransferManager::grpc_service() { return grpc_service_.get(); }

void TransferManager::begin_shutdown() {
    std::deque<InboundPrefixRequest> prefixes;
    std::deque<InboundWriteRequest> writes;
    {
        std::lock_guard lock(inbound_mutex_);
        if (stopping_) return;
        stopping_ = true;
        prefixes.swap(inbound_prefix_);
        writes.swap(inbound_writes_);
    }
    for (auto& req : prefixes) req.promise->set_value(std::nullopt);
    for (auto& req : writes) req.promise->set_value({0, false, "TransferManager shutting down"});
    for (auto& [batch_id, active] : active_write_batches_) {
        active.promise->set_value({batch_id, false, "TransferManager shutting down"});
    }
    active_write_batches_.clear();
}

std::size_t TransferManager::active_export_count() const {
    std::lock_guard lock(export_mutex_);
    return exports_by_id_.size();
}

std::optional<std::chrono::steady_clock::time_point> TransferManager::next_deadline() const {
    std::lock_guard lock(export_mutex_);
    if (exports_by_id_.empty()) return std::nullopt;
    auto earliest = exports_by_id_.begin()->second.expires_at;
    for (const auto& [_, entry] : exports_by_id_) {
        if (entry.expires_at < earliest) earliest = entry.expires_at;
    }
    return earliest;
}

HandoffMeta TransferManager::export_request(const std::string& request_id, std::span<const TokenId> handoff_tokens) {
    const auto* kv = kv_manager_.find_request(request_id);
    if (!kv) throw std::logic_error("export_request: request_id not found in KVManager: " + request_id);

    const auto page_size = kv->page_size();
    const auto valid_tokens = kv->confirmed_tokens;
    const auto full_page_count = valid_tokens / page_size;
    const bool has_partial_tail = (valid_tokens % page_size) != 0;
    const auto groups = kv_manager_.groups();

    SourceDescriptor desc;
    desc.lease_id = "req-" + local_info_.instance_id + "-" + std::to_string(next_export_seq_++);
    desc.valid_tokens = valid_tokens;
    desc.handoff_tokens.assign(handoff_tokens.begin(), handoff_tokens.end());

    for (std::size_t g = 0; g < groups.size(); ++g) {
        const auto& gkv = kv->groups[g];
        if (groups[g].publishes_working_slot()) {
            const auto base = gkv.slot_base();
            const auto end = base + gkv.slot_count();
            for (std::size_t idx = base; idx < end; ++idx) {
                const auto pages = gkv.slot(idx);
                if (pages.empty()) continue;
                SlotPages copy(pages.begin(), pages.end());
                if (idx < full_page_count) {
                    desc.full_slots.push_back({g, idx, (idx + 1) * page_size, std::move(copy)});
                } else if (has_partial_tail && idx == full_page_count) {
                    desc.tail_slots.push_back({g, idx, valid_tokens, std::move(copy)});
                }
            }
        } else {
            const auto working = gkv.slot(0);
            if (!working.empty()) {
                desc.tail_slots.push_back({g, 0, valid_tokens, SlotPages(working.begin(), working.end())});
            }
        }
    }

    const auto lease_id = desc.lease_id;
    std::string addr;
    {
        std::lock_guard lock(export_mutex_);
        addr = advertise_address_;
        exports_by_id_.emplace(lease_id, ExportEntry{
                                             .descriptor = std::move(desc),
                                             .is_request_export = true,
                                             .request_id = request_id,
                                             .expires_at = std::chrono::steady_clock::now() + config_.export_ttl,
                                         });
    }
    request_to_export_[request_id] = lease_id;
    return HandoffMeta{.source_address = std::move(addr), .export_id = lease_id};
}

void TransferManager::cancel_export(const std::string& request_id) {
    const auto it = request_to_export_.find(request_id);
    if (it == request_to_export_.end()) return;
    const auto lease_id = it->second;
    request_to_export_.erase(it);
    std::lock_guard lock(export_mutex_);
    exports_by_id_.erase(lease_id);
}

void TransferManager::submit_pull(const std::string& request_id, const RemoteKVHint& hint,
                                  std::span<const TokenId> prompt_token_ids, std::span<const PoolId> allowed_pools,
                                  std::span<const PoolId> target_pools, std::span<const MultimodalSpan> mm_spans) {
    if (request_to_pull_.contains(request_id)) return;
    if (hint.source_address.empty()) {
        throw std::invalid_argument("RemoteKVHint requires non-empty source_address");
    }
    if (hint.mode == RemoteKVHint::Mode::RequestHandoff && hint.export_id.empty()) {
        throw std::invalid_argument("RequestHandoff RemoteKVHint requires non-empty export_id");
    }

    const auto job_id = next_job_id_++;
    PullJob job;
    job.job_id = job_id;
    job.request_id = request_id;
    job.hint = hint;
    job.prompt_tokens.assign(prompt_token_ids.begin(), prompt_token_ids.end());
    job.mm_spans.assign(mm_spans.begin(), mm_spans.end());
    job.allowed_pools.assign(allowed_pools.begin(), allowed_pools.end());
    job.target_pools.assign(target_pools.begin(), target_pools.end());
    job.phase = PullJob::Phase::Acquiring;

    std::vector<BlockHash> hashes;
    std::size_t min_match_tokens = 0;
    if (hint.mode == RemoteKVHint::Mode::PrefixPull) {
        // 按 prefill_match_limit 截断到全部缓存组可复用的最大对齐边界（含 KDA checkpoint_interval 与保留末 token 约束）；
        // 无可复用边界或本地已覆盖到该上限时直接零 RPC 短路并唤醒控制线程进入本地 Prefill。
        const auto max_pull_tokens = kv_manager_.prefill_match_limit(prompt_token_ids.size());
        const std::array<std::span<const PoolId>, 1> pool_sets{allowed_pools};
        const auto local_matched =
            max_pull_tokens == 0
                ? std::size_t{0}
                : kv_manager_.prefix_hits_by_pools(prompt_token_ids, pool_sets, /*for_prefill=*/true, mm_spans)[0];
        if (local_matched >= max_pull_tokens) {
            pull_outcomes_.push_back({request_id, true, false, local_matched, {}});
            if (wakeup_) wakeup_();
            return;
        }
        min_match_tokens = local_matched;
        hashes = kv_manager_.block_hashes(prompt_token_ids.first(max_pull_tokens), mm_spans);
    }

    request_to_pull_.emplace(request_id, job_id);
    pulls_by_id_.emplace(job_id, std::move(job));

    const std::string peer = hint.source_address;
    const std::string export_id = hint.export_id;
    const auto mode = hint.mode;
    const std::string ns = local_info_.cache_namespace;
    const std::size_t page_size = local_info_.page_size;

    post_rpc_task([this, job_id, peer, export_id, mode, ns, page_size, min_match_tokens,
                   hashes = std::move(hashes)]() mutable {
        auto result = mode == RemoteKVHint::Mode::RequestHandoff
                          ? client_.acquire_export(peer, export_id)
                          : client_.acquire_prefix(peer, ns, page_size, hashes, min_match_tokens);
        push_pull_event(AcquireDoneEvent{job_id, std::move(result)});
    });
}

void TransferManager::abort_pending(PullJob& job) {
    if (!job.pending) return;
    std::vector<KVManager::Completion> aborts;
    for (std::size_t i = 0; i < job.pending->size(); ++i) {
        if (job.pending->produces(i) && (*job.pending)[i].state == PendingKV::State::Pending) {
            aborts.push_back(KVManager::Completion::fail(job.pending, i));
        }
    }
    if (!aborts.empty()) (void)kv_manager_.exchange({}, aborts);
}

void TransferManager::cancel_pull(const std::string& request_id) {
    const auto rit = request_to_pull_.find(request_id);
    if (rit == request_to_pull_.end()) return;
    const auto job_id = rit->second;
    request_to_pull_.erase(rit);

    const auto jit = pulls_by_id_.find(job_id);
    if (jit == pulls_by_id_.end()) return;
    auto& job = jit->second;
    job.cancelled = true;
    // 显式提交失败 Completion 立刻级联通知下游搭便车请求；
    // 若数据面仍在拷贝，继续持有 job.pending 至拷贝彻底结束再在控制线程析构退页，防 RDMA WRITE 越界覆盖。
    abort_pending(job);
    if (job.phase == PullJob::Phase::WaitingPending) {
        pulls_by_id_.erase(jit);
    }
}

std::vector<PullOutcome> TransferManager::take_pull_outcomes() { return std::exchange(pull_outcomes_, {}); }

std::vector<ExportRelease> TransferManager::take_released_exports() { return std::exchange(released_exports_, {}); }

std::optional<SourceDescriptor> TransferManager::lookup_export_fast(const std::string& export_id) {
    std::lock_guard lock(export_mutex_);
    const auto it = exports_by_id_.find(export_id);
    if (it == exports_by_id_.end() || it->second.release_pending) return std::nullopt;
    if (std::chrono::steady_clock::now() >= it->second.expires_at) return std::nullopt;
    return it->second.descriptor;
}

std::optional<SourceDescriptor> TransferManager::acquire_prefix_blocking(std::vector<BlockHash> hashes,
                                                                         std::size_t min_tokens) {
    auto promise = std::make_shared<std::promise<std::optional<SourceDescriptor>>>();
    auto future = promise->get_future();
    {
        std::lock_guard lock(inbound_mutex_);
        if (stopping_) return std::nullopt;
        inbound_prefix_.push_back({std::move(hashes), min_tokens, std::move(promise)});
    }
    if (wakeup_) wakeup_();
    return future.get();
}

TransferBatchCompletion TransferManager::trigger_write_blocking(const std::string& lease_id,
                                                                std::vector<RemoteCopyOp> ops,
                                                                std::vector<AgentMetadata> peer_agents) {
    {
        std::lock_guard lock(export_mutex_);
        const auto it = exports_by_id_.find(lease_id);
        if (it == exports_by_id_.end() || it->second.release_pending) {
            return {0, false, "export lease not found or already releasing"};
        }
        ++it->second.in_flight_writes;
    }
    auto promise = std::make_shared<std::promise<TransferBatchCompletion>>();
    auto future = promise->get_future();
    {
        std::lock_guard lock(inbound_mutex_);
        if (stopping_) {
            std::lock_guard elock(export_mutex_);
            if (auto it = exports_by_id_.find(lease_id); it != exports_by_id_.end() && it->second.in_flight_writes > 0) {
                --it->second.in_flight_writes;
            }
            return {0, false, "TransferManager shutting down"};
        }
        inbound_writes_.push_back({lease_id, std::move(ops), std::move(peer_agents), std::move(promise)});
    }
    if (wakeup_) wakeup_();
    return future.get();
}

void TransferManager::enqueue_release(std::string lease_id) {
    {
        std::lock_guard lock(inbound_mutex_);
        if (stopping_) return;
        inbound_releases_.push_back(std::move(lease_id));
    }
    if (wakeup_) wakeup_();
}

bool TransferManager::drive() {
    bool progressed = false;
    progressed |= process_inbound_prefix();
    progressed |= process_inbound_writes();
    progressed |= poll_transport();
    progressed |= process_pull_events();
    progressed |= process_releases_and_ttl();
    progressed |= advance_waiting_pulls();
    return progressed;
}

bool TransferManager::process_inbound_prefix() {
    std::deque<InboundPrefixRequest> batch;
    {
        std::lock_guard lock(inbound_mutex_);
        batch.swap(inbound_prefix_);
    }
    if (batch.empty()) return false;

    const auto page_size = kv_manager_.page_size();
    for (auto& req : batch) {
        const kv::Request pin_req{.page_hashes = req.hashes, .min_match_tokens = req.min_tokens};
        auto grant = kv_manager_.exchange({&pin_req, 1}).grants.front();
        if (grant.matched_tokens == 0 || !grant.pin) {
            req.promise->set_value(std::nullopt);
            continue;
        }
        SourceDescriptor desc;
        desc.lease_id = "pfx-" + local_info_.instance_id + "-" + std::to_string(next_export_seq_++);
        desc.valid_tokens = grant.matched_tokens;
        desc.full_slots.reserve(grant.pin->size());
        for (std::size_t i = 0; i < grant.pin->size(); ++i) {
            const auto& res = (*grant.pin)[i];
            const auto logical_idx = res.end / page_size - 1;
            desc.full_slots.push_back({res.group_id, logical_idx, res.end, res.pages});
        }

        const auto lease_id = desc.lease_id;
        prefix_pins_.emplace(lease_id, std::move(grant.pin));
        {
            std::lock_guard lock(export_mutex_);
            exports_by_id_.emplace(lease_id, ExportEntry{
                                                 .descriptor = desc,
                                                 .is_request_export = false,
                                                 .expires_at = std::chrono::steady_clock::now() + config_.export_ttl,
                                             });
        }
        req.promise->set_value(std::move(desc));
    }
    return true;
}

bool TransferManager::process_inbound_writes() {
    std::deque<InboundWriteRequest> batch;
    {
        std::lock_guard lock(inbound_mutex_);
        batch.swap(inbound_writes_);
    }
    if (batch.empty()) return false;

    for (auto& req : batch) {
        if (!req.peer_agents.empty()) transport_->register_peer_agents(req.peer_agents);
        const auto batch_id = transport_->submit_batch(req.ops);
        active_write_batches_.emplace(batch_id, ActiveWriteBatch{std::move(req.lease_id), std::move(req.promise)});
    }
    return true;
}

bool TransferManager::poll_transport() {
    auto done = transport_->poll_completed();
    if (done.empty()) return false;

    for (auto& item : done) {
        if (auto wit = active_write_batches_.find(item.batch_id); wit != active_write_batches_.end()) {
            const auto lease_id = wit->second.lease_id;
            auto promise = std::move(wit->second.promise);
            active_write_batches_.erase(wit);

            bool should_release_now = false;
            {
                std::lock_guard lock(export_mutex_);
                if (auto eit = exports_by_id_.find(lease_id); eit != exports_by_id_.end()) {
                    if (eit->second.in_flight_writes > 0) --eit->second.in_flight_writes;
                    // RDMA WRITE 写完即在源端就地释放租约（省去一次 ReleaseSource RTT）。
                    if (item.ok || eit->second.release_pending) {
                        eit->second.release_pending = true;
                        should_release_now = (eit->second.in_flight_writes == 0);
                    }
                }
            }
            if (should_release_now) release_export_locked_free(lease_id);
            promise->set_value(std::move(item));
            continue;
        }

        if (auto rit = read_batch_to_job_.find(item.batch_id); rit != read_batch_to_job_.end()) {
            const auto job_id = rit->second;
            read_batch_to_job_.erase(rit);
            if (auto jit = pulls_by_id_.find(job_id); jit != pulls_by_id_.end()) {
                on_copy_done(jit->second, item.ok);
            }
        }
    }
    return true;
}

bool TransferManager::process_pull_events() {
    std::deque<PullEvent> events;
    {
        std::lock_guard lock(inbound_mutex_);
        events.swap(inbound_pull_events_);
    }
    if (events.empty()) return false;

    for (auto& ev : events) {
        if (auto* acq = std::get_if<AcquireDoneEvent>(&ev)) {
            if (auto jit = pulls_by_id_.find(acq->job_id); jit != pulls_by_id_.end()) {
                on_acquire_done(jit->second, std::move(acq->result));
            }
        } else if (auto* wr = std::get_if<WriteDoneEvent>(&ev)) {
            if (auto jit = pulls_by_id_.find(wr->job_id); jit != pulls_by_id_.end()) {
                on_copy_done(jit->second, wr->result.ok);
            }
        }
    }
    return true;
}

void TransferManager::release_export_locked_free(const std::string& lease_id) {
    bool is_request = false;
    std::string req_id;
    {
        std::lock_guard lock(export_mutex_);
        const auto it = exports_by_id_.find(lease_id);
        if (it == exports_by_id_.end()) return;
        if (it->second.in_flight_writes > 0) {
            it->second.release_pending = true;
            return;
        }
        is_request = it->second.is_request_export;
        req_id = std::move(it->second.request_id);
        exports_by_id_.erase(it);
    }
    if (is_request) {
        request_to_export_.erase(req_id);
        released_exports_.push_back({std::move(req_id)});
    } else {
        prefix_pins_.erase(lease_id);
    }
}

bool TransferManager::process_releases_and_ttl() {
    std::deque<std::string> releases;
    {
        std::lock_guard lock(inbound_mutex_);
        releases.swap(inbound_releases_);
    }
    bool progressed = false;
    for (const auto& lease_id : releases) {
        release_export_locked_free(lease_id);
        progressed = true;
    }

    const auto now = std::chrono::steady_clock::now();
    std::vector<std::string> expired;
    {
        std::lock_guard lock(export_mutex_);
        for (const auto& [id, entry] : exports_by_id_) {
            if ((entry.release_pending || now >= entry.expires_at) && entry.in_flight_writes == 0) {
                expired.push_back(id);
            }
        }
    }
    for (const auto& id : expired) {
        release_export_locked_free(id);
        progressed = true;
    }
    return progressed;
}

void TransferManager::on_acquire_done(PullJob& job, KVTransferClient::AcquireResult&& res) {
    const auto job_id = job.job_id;
    const bool is_handoff = job.hint.mode == RemoteKVHint::Mode::RequestHandoff;

    if (job.cancelled) {
        if (res.rpc_ok && res.found && !res.descriptor.lease_id.empty()) {
            schedule_remote_release(job.hint.source_address, res.descriptor.lease_id);
        }
        pulls_by_id_.erase(job_id);
        return;
    }

    if (!res.rpc_ok || !res.found) {
        if (!is_handoff && res.rpc_ok && !res.found) {
            // 源端前缀已淘汰/未命中：平滑回退本地 Prefill（ready_tokens = 0）。
            request_to_pull_.erase(job.request_id);
            pull_outcomes_.push_back({job.request_id, true, false, 0, {}});
            pulls_by_id_.erase(job_id);
            return;
        }
        fail_job(job);
        return;
    }

    job.descriptor = std::move(res.descriptor);
    // 按 (group_id, logical_idx) 排序满页，确保发布顺序严格先父后子。
    std::ranges::sort(job.descriptor.full_slots, [](const ExportSlot& a, const ExportSlot& b) {
        return std::tie(a.group_id, a.logical_idx) < std::tie(b.group_id, b.logical_idx);
    });

    try {
        TransferPlanner::validate_compatible(res.peer_info, local_info_);
    } catch (...) {
        fail_job(job);
        return;
    }
    if (!res.peer_info.agent_metadatas.empty()) {
        transport_->register_peer_agents(res.peer_info.agent_metadatas);
    }

    const auto groups = kv_manager_.groups();
    const auto full_count = job.descriptor.full_slots.size();
    const auto total_targets = full_count + job.descriptor.tail_slots.size();

    // 统一构造 PendingKV::Target 列表：满页（publish=true，全局去重）+ 尾页/KDA 活槽（publish=false，请求独占）。
    std::vector<std::vector<std::size_t>> after_storage(total_targets);
    std::vector<PendingKV::Target> targets;
    targets.reserve(total_targets);
    for (std::size_t i = 0; i < full_count; ++i) {
        const auto& slot = job.descriptor.full_slots[i];
        if (slot.group_id >= groups.size() || slot.end_tokens > job.prompt_tokens.size()) {
            fail_job(job);
            return;
        }
        if (i > 0 && groups[slot.group_id].protects_parent()) {
            const auto& prev = job.descriptor.full_slots[i - 1];
            if (prev.group_id == slot.group_id && prev.logical_idx + 1 == slot.logical_idx) {
                after_storage[i].push_back(i - 1);
            }
        }
        targets.push_back({slot.group_id, slot.end_tokens, after_storage[i], /*publish=*/true});
    }
    if (!is_handoff && !job.descriptor.tail_slots.empty()) {
        fail_job(job);
        return;
    }
    for (std::size_t t = 0; t < job.descriptor.tail_slots.size(); ++t) {
        const auto& tail = job.descriptor.tail_slots[t];
        if (tail.group_id >= groups.size() || tail.end_tokens == 0 || tail.end_tokens > job.prompt_tokens.size()) {
            fail_job(job);
            return;
        }
        targets.push_back({tail.group_id, tail.end_tokens, {}, /*publish=*/false});
    }

    // 经 KVManager::exchange 一步完成：PendingKV 并发去重 + 为 produces==true 段原子预留托管目标页；
    // PrefixPull 走无状态回填（request_id 留空），不创建临时 RequestKV、不重复计前缀命中、绝不绕过 prefill_match_limit。
    const kv::Request kv_req{
        .request_id = is_handoff ? job.request_id : std::string{},
        .token_ids = job.prompt_tokens,
        .targets = targets,
        .allowed_pools = job.allowed_pools,
        .allocate_targets = true,
        .target_pools = job.target_pools,
        .mm_spans = job.mm_spans,
    };
    auto batch = kv_manager_.exchange({&kv_req, 1});
    job.pending = batch.grants.front().pending;
    if (!targets.empty() && !job.pending) {
        // 物理池预留失败（OOM）：无副作用直接失败。
        fail_job(job);
        return;
    }

    bool has_produced = false;
    if (job.pending) {
        for (std::size_t i = 0; i < job.pending->size(); ++i) {
            if (job.pending->produces(i)) {
                has_produced = true;
                break;
            }
        }
    }

    // 零拷贝分支（全部段已在本地或搭便车等待）：立刻释放冗余源端租约。
    if (!has_produced) {
        if (!job.descriptor.lease_id.empty()) {
            schedule_remote_release(job.hint.source_address, job.descriptor.lease_id);
            job.source_released = true;
        }
        job.unsettled = false;
        job.phase = PullJob::Phase::WaitingPending;
        return;
    }

    std::vector<RemoteCopyOp> ops;
    try {
        std::vector<PageCopyPair> pairs;
        pairs.reserve(job.pending->size());
        for (std::size_t i = 0; i < job.pending->size(); ++i) {
            if (!job.pending->produces(i)) continue;
            const auto& src_pages =
                i < full_count ? job.descriptor.full_slots[i].pages : job.descriptor.tail_slots[i - full_count].pages;
            append_slot_pairs(res.peer_info, local_info_, src_pages, job.pending->dst_pages(i), pairs);
        }
        ops = TransferPlanner::plan(res.peer_info, local_info_, pairs, config_.direction);
    } catch (...) {
        fail_job(job);
        return;
    }

    job.unsettled = true;
    job.phase = PullJob::Phase::Copying;

    if (config_.direction == TransferDirection::RdmaRead) {
        read_batch_to_job_.emplace(transport_->submit_batch(ops), job_id);
    } else {
        const std::string peer = job.hint.source_address;
        const std::string lease_id = job.descriptor.lease_id;
        auto local_agents = local_info_.agent_metadatas;
        post_rpc_task([this, job_id, peer, lease_id, ops = std::move(ops),
                       local_agents = std::move(local_agents)]() mutable {
            push_pull_event(WriteDoneEvent{job_id, client_.trigger_write(peer, lease_id, ops, local_agents)});
        });
    }
}

void TransferManager::on_copy_done(PullJob& job, bool ok) {
    const auto job_id = job.job_id;
    const bool need_explicit_release =
        !job.source_released && !job.descriptor.lease_id.empty() &&
        (config_.direction == TransferDirection::RdmaRead || !ok);
    if (need_explicit_release) {
        schedule_remote_release(job.hint.source_address, job.descriptor.lease_id);
        job.source_released = true;
    } else if (config_.direction == TransferDirection::RdmaWrite && ok) {
        // RDMA WRITE 成功时源端已就地释放租约。
        job.source_released = true;
    }

    if (job.cancelled) {
        // 拷贝结束后在控制线程安全销毁 PendingKV 托管目标页，避免 RDMA WRITE 越界覆盖。
        pulls_by_id_.erase(job_id);
        return;
    }
    if (!ok) {
        fail_job(job);
        return;
    }

    job.phase = PullJob::Phase::WaitingPending;
}

bool TransferManager::advance_waiting_pulls() {
    bool any_progressed = false;
    bool round_progressed = true;
    while (round_progressed) {
        round_progressed = false;
        std::vector<std::uint64_t> waiting_ids;
        for (const auto& [id, job] : pulls_by_id_) {
            if (job.phase == PullJob::Phase::WaitingPending) waiting_ids.push_back(id);
        }

        for (const auto id : waiting_ids) {
            auto jit = pulls_by_id_.find(id);
            if (jit == pulls_by_id_.end()) continue;
            auto& job = jit->second;

            bool any_failed = false;
            bool non_produced_ready = true;
            if (job.pending) {
                for (std::size_t i = 0; i < job.pending->size(); ++i) {
                    const auto state = (*job.pending)[i].state;
                    if (state == PendingKV::State::Failed) {
                        any_failed = true;
                        break;
                    }
                    if (!job.pending->produces(i) && state != PendingKV::State::Ready) {
                        non_produced_ready = false;
                    }
                }
            }

            if (any_failed) {
                fail_job(job);
                round_progressed = true;
                any_progressed = true;
                continue;
            }
            if (!non_produced_ready) continue;

            // 所有前置非本请求生产的段均已就绪：按父子序批量结算本请求的 PendingKV::Completion（满页发布 + 尾槽安装）。
            if (job.unsettled && job.pending) {
                std::vector<KVManager::Completion> completions;
                completions.reserve(job.pending->size());
                for (std::size_t i = 0; i < job.pending->size(); ++i) {
                    if (job.pending->produces(i)) completions.push_back(KVManager::Completion::succeed(job.pending, i));
                }
                if (!completions.empty()) (void)kv_manager_.exchange({}, completions);
                job.unsettled = false;
            }

            finalize_ready_job(job);
            round_progressed = true;
            any_progressed = true;
        }
    }
    return any_progressed;
}

void TransferManager::finalize_ready_job(PullJob& job) {
    const auto job_id = job.job_id;
    const bool is_handoff = job.hint.mode == RemoteKVHint::Mode::RequestHandoff;

    if (is_handoff) {
        // 触发 sync_pending_ready + match_and_pin 绑定满页并归还 RequestKV 侧旧 PendingKV 租约。
        const kv::Request finish_req{.request_id = job.request_id,
                                     .token_ids = job.prompt_tokens,
                                     .allowed_pools = job.allowed_pools,
                                     .mm_spans = job.mm_spans};
        (void)kv_manager_.exchange({&finish_req, 1});
    }

    request_to_pull_.erase(job.request_id);
    pull_outcomes_.push_back(PullOutcome{
        .request_id = job.request_id,
        .succeeded = true,
        .is_handoff = is_handoff,
        .ready_tokens = is_handoff ? job.prompt_tokens.size() : job.descriptor.valid_tokens,
        .handoff_tokens = std::move(job.descriptor.handoff_tokens),
    });
    // 擦除 PullJob 时销毁最后一份 job.pending，由 ~PendingKV() 自动归还托管目标页的暂存引用。
    pulls_by_id_.erase(job_id);
}

void TransferManager::fail_job(PullJob& job) {
    const auto job_id = job.job_id;
    const bool is_handoff = job.hint.mode == RemoteKVHint::Mode::RequestHandoff;
    if (!job.source_released && !job.descriptor.lease_id.empty()) {
        schedule_remote_release(job.hint.source_address, job.descriptor.lease_id);
        job.source_released = true;
    }
    // 显式提交失败 Completion 级联关闭下游搭便车段；随后清理可能创建的 RequestKV 并擦除 job 释放托管页。
    abort_pending(job);
    if (is_handoff) (void)kv_manager_.exchange({}, {}, {&job.request_id, 1});

    request_to_pull_.erase(job.request_id);
    pull_outcomes_.push_back(PullOutcome{
        .request_id = job.request_id,
        .succeeded = false,
        .is_handoff = is_handoff,
        .ready_tokens = 0,
        .handoff_tokens = {},
    });
    pulls_by_id_.erase(job_id);
}

void TransferManager::push_pull_event(PullEvent event) {
    {
        std::lock_guard lock(inbound_mutex_);
        if (stopping_) return;
        inbound_pull_events_.push_back(std::move(event));
    }
    if (wakeup_) wakeup_();
}

void TransferManager::post_rpc_task(std::function<void()> task) {
    {
        std::lock_guard lock(rpc_mutex_);
        if (rpc_stopping_) return;
        rpc_tasks_.push_back(std::move(task));
    }
    rpc_cv_.notify_one();
}

void TransferManager::schedule_remote_release(const std::string& peer_address, const std::string& lease_id) {
    post_rpc_task([this, peer_address, lease_id] { (void)client_.release_source(peer_address, lease_id); });
}

void TransferManager::rpc_worker_loop() {
    while (true) {
        std::function<void()> task;
        {
            std::unique_lock lock(rpc_mutex_);
            rpc_cv_.wait(lock, [this] { return rpc_stopping_ || !rpc_tasks_.empty(); });
            if (rpc_stopping_ && rpc_tasks_.empty()) return;
            task = std::move(rpc_tasks_.front());
            rpc_tasks_.pop_front();
        }
        task();
    }
}

}  // namespace laoyao::infer
