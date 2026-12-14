#include "../scheduler/check.h"
#include "engine/worker_channel/in_process_worker_channel.h"
#include "engine/worker_channel/ipc_socket.h"
#include "engine/worker_channel/wire_codec.h"
#include "kv_transfer/fake_transfer_coordinator.h"
#include "kv_transfer/ipc_transport_backend.h"
#include "kv_transfer/mock_transport.h"
#include "kv_transfer/transfer_planner.h"

#include <sys/socket.h>
#include <unistd.h>
#include "request_service.grpc.pb.h"
#include "runtime/instance_runtime.h"

#include <grpcpp/client_context.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace laoyao::infer;
using namespace std::chrono_literals;

namespace {

namespace wire = v1;

template <class Pred>
bool wait_until(Pred&& pred, std::chrono::milliseconds timeout = 4000ms) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return pred();
}

// 确定性字节填充（用于端到端逐字节验证跨实例 KV 数据完整性）。
std::vector<std::byte> make_pattern(std::uint8_t tag, std::size_t bytes) {
    std::vector<std::byte> buf(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        buf[i] = static_cast<std::byte>((tag * 37u + i * 13u) & 0xFFu);
    }
    return buf;
}

// 单个带真实内存页池与 InProcessWorkerChannel 的测试节点容器。
struct MockNode {
    std::size_t page_size = 4;
    std::size_t block_bytes = 64;
    std::shared_ptr<InProcessMockTransport> transport;
    std::unique_ptr<InstanceRuntime> runtime;
    std::thread loop;
    int port = 0;
    std::string address;

    // 模拟各本地池物理字节缓冲区：local_pool_id -> contiguous slab
    std::unordered_map<PoolId, std::vector<std::byte>> slabs;
    // 追踪各请求已同步到 Worker 侧的本地块表（用于读写字节级校验）。
    std::mutex worker_mutex;
    std::unordered_map<std::string, std::vector<PageId>> full_pages;
    std::unordered_map<std::string, PageId> kda_slot;
    std::unordered_map<std::string, PageId> kda_restore;
    std::unordered_map<std::string, std::vector<std::size_t>> compute_begins;
    std::atomic<bool> data_mismatch{false};

    ~MockNode() { stop(); }

    void stop() {
        if (runtime) runtime->stop();
        if (loop.joinable()) loop.join();
    }

    std::byte* block_ptr(PoolId local_pool, PageId page_id) {
        return slabs.at(local_pool).data() + page_id * block_bytes;
    }
};

std::unique_ptr<MockNode> start_node(std::string id, InstanceRole role,
                                     std::shared_ptr<MockTransportFabric> fabric, TransferDirection direction,
                                     bool with_kda, std::chrono::milliseconds ttl = 30000ms,
                                     std::size_t kda_interval = 256, std::size_t chunk_size = 64) {
    auto node = std::make_unique<MockNode>();
    node->page_size = 4;
    node->block_bytes = 64;

    std::vector<CacheGroupSpec> groups{{.kind = CacheGroupKind::Full}};
    std::vector<LocalPoolSpec> pools{{0, 32, {0}, PoolTier::DeviceHBM, false, node->block_bytes}};
    if (with_kda) {
        groups.push_back({.kind = CacheGroupKind::LinearState, .checkpoint_interval = kda_interval});
        pools.push_back({1, 16, {1}, PoolTier::DeviceHBM, false, node->block_bytes});
    }
    std::vector<WorkerSpec> specs{{0, node->page_size, groups, pools}};

    auto channel = std::make_unique<InProcessWorkerChannel>(specs);
    auto* raw_channel = channel.get();
    auto* raw_node = node.get();

    raw_channel->set_dispatch_handler([raw_channel, raw_node, role](std::span<const ExecutionPlan> plans) {
        for (const auto& plan : plans) {
            if (plan.kind == ExecutionKind::Cleanup) {
                std::lock_guard lock(raw_node->worker_mutex);
                for (const auto& rid : plan.finished_request_ids) {
                    raw_node->full_pages.erase(rid);
                    raw_node->kda_slot.erase(rid);
                    raw_node->kda_restore.erase(rid);
                }
                continue;
            }
            if (plan.new_requests.empty() && plan.cached_requests.empty()) continue;

            auto handle_item = [&](const std::string& req_id, std::size_t begin, std::size_t end, bool sample,
                                   bool is_new, std::span<const GroupSlotDelta> slots, WorkerOutput& out) {
                std::lock_guard lock(raw_node->worker_mutex);
                raw_node->compute_begins[req_id].push_back(begin);
                std::optional<std::pair<std::size_t, PageId>> kda_export;
                // 应用增量块表。
                for (const auto& delta : slots) {
                    if (const auto* full = std::get_if<FullSlotDelta>(&delta.payload)) {
                        auto& pages = raw_node->full_pages[req_id];
                        pages.insert(pages.end(), full->appended_pages.begin(), full->appended_pages.end());
                    } else if (const auto* lin = std::get_if<LinearStateDelta>(&delta.payload)) {
                        if (lin->working_slot) raw_node->kda_slot[req_id] = *lin->working_slot;
                        if (lin->restore_from) raw_node->kda_restore[req_id] = *lin->restore_from;
                        if (lin->clear_restore_from) raw_node->kda_restore.erase(req_id);
                        if (lin->checkpoint_pos > 0 && lin->checkpoint_slot) {
                            kda_export = {lin->checkpoint_pos, *lin->checkpoint_slot};
                        }
                    }
                }

                // Prefill：若有前缀命中（begin > 0），先逐字节校验前序已拉取/复用页（Full 与 KDA restore_from）；再写新页与 KDA 快照。
                if (role == InstanceRole::Prefill) {
                    const auto& pages = raw_node->full_pages[req_id];
                    const auto first_page = begin / raw_node->page_size;
                    for (std::size_t p = 0; p < first_page && p < pages.size(); ++p) {
                        const auto expected = make_pattern(static_cast<std::uint8_t>(10 + p), raw_node->block_bytes);
                        if (std::memcmp(raw_node->block_ptr(0, pages[p]), expected.data(), raw_node->block_bytes) !=
                            0) {
                            raw_node->data_mismatch.store(true);
                        }
                    }
                    if (is_new && begin > 0) {
                        if (auto rit = raw_node->kda_restore.find(req_id); rit != raw_node->kda_restore.end()) {
                            const auto expected =
                                make_pattern(static_cast<std::uint8_t>(150 + begin / raw_node->page_size),
                                             raw_node->block_bytes);
                            if (std::memcmp(raw_node->block_ptr(1, rit->second), expected.data(),
                                            raw_node->block_bytes) != 0) {
                                raw_node->data_mismatch.store(true);
                            }
                        }
                    }
                    const auto last_page = (end - 1) / raw_node->page_size;
                    for (std::size_t p = first_page; p <= last_page && p < pages.size(); ++p) {
                        const auto pat = make_pattern(static_cast<std::uint8_t>(10 + p), raw_node->block_bytes);
                        std::memcpy(raw_node->block_ptr(0, pages[p]), pat.data(), raw_node->block_bytes);
                    }
                    if (auto kit = raw_node->kda_slot.find(req_id); kit != raw_node->kda_slot.end()) {
                        const auto pat = make_pattern(99, raw_node->block_bytes);
                        std::memcpy(raw_node->block_ptr(1, kit->second), pat.data(), raw_node->block_bytes);
                    }
                    if (kda_export) {
                        const auto pat = make_pattern(
                            static_cast<std::uint8_t>(150 + kda_export->first / raw_node->page_size),
                            raw_node->block_bytes);
                        std::memcpy(raw_node->block_ptr(1, kda_export->second), pat.data(), raw_node->block_bytes);
                    }
                } else {
                    // Decode：首步校验从 P 拉来的全部 prompt 页（覆盖 [0, begin)，含未满尾页）与 KDA 活槽字节完全一致；
                    // 每步解码将当前写入页写入确定性图案（供 D->P 多轮回传校验）。
                    const auto& pages = raw_node->full_pages[req_id];
                    if (is_new) {
                        const auto prompt_pages = (begin + raw_node->page_size - 1) / raw_node->page_size;
                        for (std::size_t p = 0; p < prompt_pages && p < pages.size(); ++p) {
                            const auto expected = make_pattern(static_cast<std::uint8_t>(10 + p), raw_node->block_bytes);
                            if (std::memcmp(raw_node->block_ptr(0, pages[p]), expected.data(), raw_node->block_bytes) !=
                                0) {
                                raw_node->data_mismatch.store(true);
                            }
                        }
                        if (auto kit = raw_node->kda_slot.find(req_id); kit != raw_node->kda_slot.end()) {
                            const auto expected = make_pattern(99, raw_node->block_bytes);
                            if (std::memcmp(raw_node->block_ptr(1, kit->second), expected.data(),
                                            raw_node->block_bytes) != 0) {
                                raw_node->data_mismatch.store(true);
                            }
                        }
                    }
                    const auto cur_page = (end - 1) / raw_node->page_size;
                    if (cur_page < pages.size()) {
                        const auto pat = make_pattern(static_cast<std::uint8_t>(10 + cur_page), raw_node->block_bytes);
                        std::memcpy(raw_node->block_ptr(0, pages[cur_page]), pat.data(), raw_node->block_bytes);
                    }
                }

                std::vector<TokenId> tokens;
                if (sample) tokens.push_back(static_cast<TokenId>(1000 + end));
                out.items.push_back(WorkerItemOutput{req_id, end, std::move(tokens), false});
            };

            WorkerOutput out;
            out.step_id = plan.step_id;
            out.rank = plan.rank;
            for (const auto& req : plan.new_requests) {
                handle_item(req.request_id, req.begin, req.end, req.sample, true, req.slots, out);
            }
            for (const auto& req : plan.cached_requests) {
                handle_item(req.request_id, req.begin, req.end, req.sample, false, req.slot_deltas, out);
            }
            raw_channel->push_output(std::move(out));
        }
    });

    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.role = role;
    args.scheduler.max_batch_size = 8;
    args.scheduler.max_batch_tokens = std::max<std::size_t>(64, chunk_size);
    args.scheduler.chunked_prefill_size = chunk_size;
    args.kv_manager.kda_checkpoint_interval = kda_interval;

    node->transport = std::make_shared<InProcessMockTransport>(std::move(fabric), id);
    node->runtime = std::make_unique<InstanceRuntime>(args, std::move(channel), "test-ns");
    TransferManagerConfig cfg;
    cfg.direction = direction;
    cfg.export_ttl = ttl;
    node->runtime->enable_kv_transfer(id, node->transport, cfg, id);

    CHECK(node->runtime->start(&node->port));
    node->address = "127.0.0.1:" + std::to_string(node->port);

    // 为本实例全部本地物理池分配内存并向 TransportBackend 注册。
    for (const auto& region : node->runtime->transfer_manager()->local_info().pools) {
        auto& slab = node->slabs[region.local_pool_id];
        slab.assign(region.num_blocks * region.bytes_per_block, std::byte{0});
        node->transport->register_pool(region, slab.data(), slab.size());
    }

    node->loop = std::thread([r = node->runtime.get()] { r->run(); });
    return node;
}

struct RpcOutcome {
    std::vector<TokenId> tokens;
    bool handoff_complete = false;
    std::string handoff_source;
    std::string handoff_export_id;
    std::optional<wire::FinishReason> finish_reason;
    bool grpc_ok = false;
};

RpcOutcome run_grpc_request(const std::string& addr, const std::string& req_id, std::span<const TokenId> prompt,
                            std::size_t max_new_tokens, wire::Stage stage,
                            std::optional<RemoteKVHint> hint = std::nullopt) {
    auto ch = grpc::CreateChannel(addr, grpc::InsecureChannelCredentials());
    auto stub = wire::RequestService::NewStub(ch);
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + 5s);
    auto stream = stub->Run(&ctx);

    wire::RequestCommand cmd;
    auto* sub = cmd.mutable_submit();
    sub->set_request_id(req_id);
    for (const auto t : prompt) sub->add_prompt_token_ids(t);
    sub->set_max_new_tokens(max_new_tokens);
    sub->set_entry_stage(stage);
    if (hint) {
        auto* rk = sub->mutable_remote_kv();
        rk->set_source_address(hint->source_address);
        rk->set_export_id(hint->export_id);
        rk->set_mode(hint->mode == RemoteKVHint::Mode::RequestHandoff ? wire::RemoteKVHint::MODE_REQUEST_HANDOFF
                                                                      : wire::RemoteKVHint::MODE_PREFIX_PULL);
    }
    CHECK(stream->Write(cmd));
    CHECK(stream->WritesDone());

    RpcOutcome out;
    wire::RequestEvent ev;
    while (stream->Read(&ev)) {
        for (const auto t : ev.new_token_ids()) out.tokens.push_back(t);
        if (ev.has_handoff_complete()) {
            out.handoff_complete = true;
            out.handoff_source = ev.handoff_complete().source_address();
            out.handoff_export_id = ev.handoff_complete().export_id();
        } else if (ev.has_finish_reason()) {
            out.finish_reason = ev.finish_reason();
        }
    }
    out.grpc_ok = stream->Finish().ok();
    return out;
}

// 1. 验证 KVManager::exchange() 统一托管 PendingKV 目标页（含 publish=false 尾槽、OOM 原子性、RAII 退页）及无状态 page_hashes 锁前缀。
void test_kv_manager_unified_exchange_pending_kv() {
    KVLayout layout{
        .page_size = 4,
        .cache_namespace = "unit-ns",
        .groups = {CacheGroup::full()},
        .pool_sizes = {6},
        .group_pools = {{0}},
        .pool_metas = {{.tier = PoolTier::DeviceHBM, .domain_id = 0}},
    };
    KVManager kv(std::move(layout));
    CHECK(kv.capacities()[0].free == 6);

    const std::vector<TokenId> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::vector<PendingKV::Target> targets{{0, 4}, {0, 8}, {0, 10, {}, /*publish=*/false}};

    // 1) 开启 allocate_targets 申请 3 页，不结算直接释放请求与租约 -> RAII 全量退还。
    {
        const kv::Request req{.request_id = "r-abort", .token_ids = prompt, .targets = targets, .allocate_targets = true};
        auto grant = kv.exchange({&req, 1}).grants[0];
        CHECK(grant.pending && grant.pending->size() == 3);
        CHECK(grant.pending->dst_pages(0).size() == 1 && grant.pending->dst_pages(2).size() == 1);
        CHECK(grant.pending->publishes(0) && !grant.pending->publishes(2));
        CHECK(kv.capacities()[0].free == 3);
        grant = {};
        const std::string rel = "r-abort";
        (void)kv.exchange({}, {}, {&rel, 1});
    }
    CHECK(kv.capacities()[0].free == 6);

    // 2) 正常结算 2 满页 + 1 尾页：满页发布进 PrefixManager，尾页挂入 RequestKV；释放租约后引用精确无泄漏。
    {
        const kv::Request req{.request_id = "r-ok", .token_ids = prompt, .targets = targets, .allocate_targets = true};
        auto lease = kv.exchange({&req, 1}).grants[0].pending;
        CHECK(lease && kv.capacities()[0].free == 3);
        const std::vector<KVManager::Completion> comps{
            KVManager::Completion::succeed(lease, 0),
            KVManager::Completion::succeed(lease, 1),
            KVManager::Completion::succeed(lease, 2),
        };
        const auto res = kv.exchange({}, comps);
        CHECK(res.accepted[0] && res.accepted[1] && res.accepted[2]);
        // 清理 RequestKV 侧旧 pending 与局部 lease 后：2 满页在 PrefixManager + RequestKV，1 尾页在 RequestKV，共占 3 页。
        const kv::Request sync_req{.request_id = "r-ok", .token_ids = prompt};
        (void)kv.exchange({&sync_req, 1});
        lease.reset();
        CHECK(kv.capacities()[0].free == 3);
        CHECK(kv.find_request("r-ok")->confirmed_tokens == 10);
        CHECK(kv.find_request("r-ok")->groups[0].slot_count() == 3);
    }
    // 退出请求 r-ok：未发布尾页立即归还（free = 4），2 满页仍留在 PrefixManager。
    const std::string rel = "r-ok";
    (void)kv.exchange({}, {}, {&rel, 1});
    CHECK(kv.capacities()[0].free == 4);

    // 3) 通过 exchange(page_hashes) 做无状态只读锁前缀（零重算哈希、不污染 requests_），并阻止淘汰。
    const auto hashes = kv.block_hashes(prompt);
    CHECK(hashes.size() == 2);
    {
        const kv::Request pin_req{.page_hashes = hashes};
        auto grant = kv.exchange({&pin_req, 1}).grants[0];
        CHECK(grant.matched_tokens == 8 && grant.pin && grant.pin->size() == 2);
        CHECK(kv.find_request("") == nullptr);
        // 已被 pin，尝试申请 5 页（需淘汰这 2 页）应 OOM 返回空 pending 且零副作用。
        const std::vector<TokenId> other(20, 42);
        const std::vector<PendingKV::Target> need5{{0, 4}, {0, 8}, {0, 12}, {0, 16}, {0, 20}};
        const kv::Request oom_req{.request_id = "oom", .token_ids = other, .targets = need5, .allocate_targets = true};
        CHECK(kv.exchange({&oom_req, 1}).grants[0].pending == nullptr);
        CHECK(kv.capacities()[0].free == 4);
    }
    // PrefixPin 析构后恢复可淘汰：申请 6 页通过淘汰全部成功，退出后完整归还全部 6 页。
    {
        const std::vector<TokenId> other(24, 99);
        const std::vector<PendingKV::Target> need6{{0, 4}, {0, 8}, {0, 12}, {0, 16}, {0, 20}, {0, 24}};
        const kv::Request all_req{.request_id = "all6", .token_ids = other, .targets = need6, .allocate_targets = true};
        auto lease = kv.exchange({&all_req, 1}).grants[0].pending;
        CHECK(lease && kv.capacities()[0].free == 0);
        lease.reset();
        const std::string rel_all = "all6";
        (void)kv.exchange({}, {}, {&rel_all, 1});
    }
    CHECK(kv.capacities()[0].free == 6);

    // 4) 混传 request_id 与 page_hashes 必须 fail-fast。
    bool threw = false;
    try {
        const kv::Request bad{.request_id = "mix", .page_hashes = hashes};
        (void)kv.exchange({&bad, 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

// 2. 验证 TransferPlanner：同构 TP、tp_shared 异构 TP 与非法组合 fail-fast。
void test_transfer_planner_topologies_and_fail_fast() {
    auto make_info = [](std::size_t tp_size, bool tp_shared, std::size_t page_size = 16,
                        std::string ns = "ns", std::size_t block_bytes = 1024) {
        PeerTransportInfo info;
        info.instance_id = "inst-tp" + std::to_string(tp_size);
        info.cache_namespace = std::move(ns);
        info.page_size = page_size;
        info.tp_size = tp_size;
        info.groups = {{.kind = CacheGroupKind::Full}};
        for (std::size_t tp = 0; tp < tp_size; ++tp) {
            info.pools.push_back(PoolRegionInfo{
                .rank = tp,
                .tp_rank = tp,
                .global_pool_id = 0,
                .local_pool_id = 0,
                .tier = PoolTier::DeviceHBM,
                .tp_shared = tp_shared,
                .bytes_per_block = block_bytes,
                .num_blocks = 16,
                .transport_endpoint = info.instance_id,
            });
        }
        return info;
    };

    const PageCopyPair pairs[1] = {{0, 3, 0, 7}};

    // 同构 TP=2（非共享 GQA/KDA）：rank 0->0、1->1。
    {
        const auto ops = TransferPlanner::plan(make_info(2, false), make_info(2, false), pairs,
                                               TransferDirection::RdmaRead);
        CHECK(ops.size() == 2);
        CHECK(ops[0].src_rank == 0 && ops[0].dst_rank == 0 && ops[0].src_offset == 3 * 1024 &&
              ops[0].dst_offset == 7 * 1024 && ops[0].num_bytes == 1024);
        CHECK(ops[1].src_rank == 1 && ops[1].dst_rank == 1);
    }

    // 异构 TP=4 -> TP=2（tp_shared == true，如 MLA）：按 dst_tp % src_tp 均衡映射到源 rank 0, 1。
    {
        const auto ops = TransferPlanner::plan(make_info(4, true), make_info(2, true), pairs,
                                               TransferDirection::RdmaWrite);
        CHECK(ops.size() == 2);
        CHECK(ops[0].direction == TransferDirection::RdmaWrite && ops[0].src_rank == 0 && ops[0].dst_rank == 0);
        CHECK(ops[1].direction == TransferDirection::RdmaWrite && ops[1].src_rank == 1 && ops[1].dst_rank == 1);
    }

    // 异构 TP=4 -> TP=2 但 tp_shared == false：必须 fail-fast 抛异常。
    {
        bool threw = false;
        try {
            (void)TransferPlanner::plan(make_info(4, false), make_info(2, false), pairs, TransferDirection::RdmaRead);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 异构 P(TP=4) -> D(DP=4, TP=1, kda_tp=4)：非 tp_shared 但同 shard_size=4，按 shard_rank 0..3 1-to-1 并行直传。
    {
        PeerTransportInfo dst_kda;
        dst_kda.instance_id = "d-dp4-kda4";
        dst_kda.cache_namespace = "ns";
        dst_kda.page_size = 16;
        dst_kda.dp_size = 4;
        dst_kda.tp_size = 1;
        dst_kda.groups = {{.kind = CacheGroupKind::Full}};
        for (std::size_t r = 0; r < 4; ++r) {
            dst_kda.pools.push_back(PoolRegionInfo{
                .rank = r,
                .dp_rank = r,
                .tp_rank = 0,
                .shard_rank = r,
                .shard_size = 4,
                .global_pool_id = 0,
                .local_pool_id = 0,
                .tier = PoolTier::DeviceHBM,
                .tp_shared = false,
                .bytes_per_block = 1024,
                .num_blocks = 16,
                .transport_endpoint = "d-r" + std::to_string(r),
            });
        }
        const auto ops = TransferPlanner::plan(make_info(4, false), dst_kda, pairs, TransferDirection::RdmaRead);
        CHECK(ops.size() == 4);
        for (std::size_t r = 0; r < 4; ++r) {
            CHECK(ops[r].src_rank == r && ops[r].dst_rank == r && ops[r].src_offset == 3 * 1024 &&
                  ops[r].dst_offset == 7 * 1024 && ops[r].num_bytes == 1024);
        }
        // 分片数不匹配（P TP=2 vs D kda_tp=4）必须 fail-fast。
        bool threw_mismatch = false;
        try {
            (void)TransferPlanner::plan(make_info(2, false), dst_kda, pairs, TransferDirection::RdmaRead);
        } catch (const std::invalid_argument&) {
            threw_mismatch = true;
        }
        CHECK(threw_mismatch);
    }

    // HiSparse 异构层级传输：P(TP=2, DeviceHBM, tp_shared=true) <-> D(TP=2, HostDRAM, tp_shared=true)
    // 共享 HostDRAM 经 shard_rank=0 自动去重为单写（P->D 1 op），且 D->P 可扇出至对端全 TP HBM（2 ops）。
    {
        PeerTransportInfo dst_dram;
        dst_dram.instance_id = "d-his-tp2";
        dst_dram.cache_namespace = "ns";
        dst_dram.page_size = 16;
        dst_dram.tp_size = 2;
        dst_dram.groups = {{.kind = CacheGroupKind::Full}};
        for (std::size_t tp = 0; tp < 2; ++tp) {
            dst_dram.pools.push_back(PoolRegionInfo{
                .rank = tp,
                .tp_rank = tp,
                .shard_rank = 0,
                .shard_size = 2,
                .global_pool_id = 0,
                .local_pool_id = 0,
                .tier = PoolTier::HostDRAM,
                .tp_shared = true,
                .bytes_per_block = 1024,
                .num_blocks = 16,
                .transport_endpoint = "d-r" + std::to_string(tp),
            });
        }
        const auto p_hbm = make_info(2, true);
        const auto p2d = TransferPlanner::plan(p_hbm, dst_dram, pairs, TransferDirection::RdmaRead);
        CHECK(p2d.size() == 1);
        CHECK(p2d[0].src_tier == PoolTier::DeviceHBM && p2d[0].dst_tier == PoolTier::HostDRAM);
        CHECK(p2d[0].src_rank == 0 && p2d[0].dst_rank == 0);
        const auto d2p = TransferPlanner::plan(dst_dram, p_hbm, pairs, TransferDirection::RdmaRead);
        CHECK(d2p.size() == 2);
        CHECK(d2p[0].src_tier == PoolTier::HostDRAM && d2p[0].dst_tier == PoolTier::DeviceHBM &&
              d2p[0].src_rank == 0 && d2p[0].dst_rank == 0);
        CHECK(d2p[1].src_tier == PoolTier::HostDRAM && d2p[1].dst_tier == PoolTier::DeviceHBM &&
              d2p[1].src_rank == 0 && d2p[1].dst_rank == 1);
    }

    // 命名空间 / page_size 不匹配：必须 fail-fast 抛异常。
    {
        bool threw_ns = false;
        try {
            (void)TransferPlanner::plan(make_info(1, false, 16, "ns-a"), make_info(1, false, 16, "ns-b"), pairs,
                                        TransferDirection::RdmaRead);
        } catch (const std::invalid_argument&) {
            threw_ns = true;
        }
        CHECK(threw_ns);

        bool threw_ps = false;
        try {
            (void)TransferPlanner::plan(make_info(1, false, 16), make_info(1, false, 32), pairs,
                                        TransferDirection::RdmaRead);
        } catch (const std::invalid_argument&) {
            threw_ps = true;
        }
        CHECK(threw_ps);
    }
}

// 3. 端到端 P->D（含未满尾页 + KDA 活槽 + handoff_tokens + PromptLast 保页/释放），分别验证 RDMA READ 与 RDMA WRITE。
void test_e2e_pd_handoff(TransferDirection direction) {
    auto fabric = std::make_shared<MockTransportFabric>();
    auto p = start_node("prefill-0", InstanceRole::Prefill, fabric, direction, /*with_kda=*/true);
    auto d = start_node("decode-0", InstanceRole::Decode, fabric, direction, /*with_kda=*/true);

    // 10 tokens / page_size=4 => 2 满页 + 2-token 尾页 + 1 个 KDA 活工作槽。
    const std::vector<TokenId> prompt{11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
    const auto p_res = run_grpc_request(p->address, "req-pd", prompt, /*max_new_tokens=*/4, wire::STAGE_PREFILL);
    CHECK(p_res.grpc_ok);
    CHECK(p_res.handoff_complete);
    CHECK(p_res.tokens.size() == 1 && p_res.tokens[0] == 1010);  // P 末块采样首 token
    CHECK(p_res.handoff_source == p->address && !p_res.handoff_export_id.empty());

    // PromptLast 两阶段验证：已发 HandoffComplete，但 P 仍保页且计算负载为 0。
    CHECK(p->runtime->transfer_manager()->active_export_count() == 1);
    CHECK(p->runtime->scheduler().active_request_count() == 1);
    CHECK(p->runtime->scheduler().load().domain_activity[0].first == 0);

    // Gateway 将请求路由到 D（携带 RemoteKVHint::RequestHandoff）。
    const RemoteKVHint hint{p_res.handoff_source, p_res.handoff_export_id, RemoteKVHint::Mode::RequestHandoff};
    const auto d_res =
        run_grpc_request(d->address, "req-pd", prompt, /*max_new_tokens=*/4, wire::STAGE_DECODE, hint);
    CHECK(d_res.grpc_ok);
    CHECK(d_res.finish_reason == wire::FINISH_LENGTH);
    // P 已采样 1 个 token，D 经 begin_decode(handoff_tokens) 恢复历史，仅继续生成剩余 3 个 token（不重复发首 token）。
    CHECK(d_res.tokens.size() == 3);
    CHECK(d_res.tokens[0] == 1011 && d_res.tokens[1] == 1012 && d_res.tokens[2] == 1013);
    // 逐字节数据完整性校验（2 满页 + 1 尾页 + KDA 活槽全部匹配）。
    CHECK(!d->data_mismatch.load());

    // 验证物理传输方向确实按配置在目标端（READ）或源端（WRITE）执行。
    if (direction == TransferDirection::RdmaRead) {
        CHECK(d->transport->read_batches_executed() == 1);
        CHECK(p->transport->write_batches_executed() == 0);
    } else {
        CHECK(p->transport->write_batches_executed() == 1);
        CHECK(d->transport->read_batches_executed() == 0);
    }

    // 验证 P 已收到 ReleaseSource（或 WRITE 写完自动释放）并退出 PromptLast、归还独占尾页与 KDA 活槽。
    CHECK(wait_until([&] {
        return p->runtime->transfer_manager()->active_export_count() == 0 &&
               p->runtime->scheduler().active_request_count() == 0;
    }));
    // Full 满页 2 页仍保留在 P 的 PrefixManager 中，尾页与 KDA 槽已全部释放回自由池。
    CHECK(p->runtime->kv_manager()->capacities()[0].free == 32 - 2);
    CHECK(p->runtime->kv_manager()->capacities()[1].free == 16);
}

// 4. 验证 PromptLast TTL 自动回收 + P->D 拉取失败 fail-fast（零页泄漏）。
void test_e2e_pd_ttl_reclaim_and_fail_fast() {
    auto fabric = std::make_shared<MockTransportFabric>();
    auto p = start_node("prefill-ttl", InstanceRole::Prefill, fabric, TransferDirection::RdmaRead, /*with_kda=*/true,
                        /*ttl=*/80ms);
    auto d = start_node("decode-fail", InstanceRole::Decode, fabric, TransferDirection::RdmaRead, /*with_kda=*/true);

    const std::vector<TokenId> prompt{1, 2, 3, 4, 5, 6};
    const auto p_res = run_grpc_request(p->address, "req-ttl", prompt, 4, wire::STAGE_PREFILL);
    CHECK(p_res.grpc_ok && p_res.handoff_complete);
    CHECK(p->runtime->transfer_manager()->active_export_count() == 1);

    // D 不来拉取：P 的控制循环应通过 wait_until 定时醒来自动清理过期导出并退出 PromptLast。
    CHECK(wait_until([&] {
        return p->runtime->transfer_manager()->active_export_count() == 0 &&
               p->runtime->scheduler().active_request_count() == 0;
    }, 1500ms));
    CHECK(p->runtime->kv_manager()->capacities()[1].free == 16);

    // D 使用已过期的 export_id 拉取：P->D 必须直接 fail-fast 返回 FINISH_ERROR，且不泄漏 D 侧任何物理页。
    const auto d_free0_before = d->runtime->kv_manager()->capacities()[0].free;
    const auto d_free1_before = d->runtime->kv_manager()->capacities()[1].free;
    const RemoteKVHint bad_hint{p->address, p_res.handoff_export_id, RemoteKVHint::Mode::RequestHandoff};
    const auto d_res = run_grpc_request(d->address, "req-bad", prompt, 4, wire::STAGE_DECODE, bad_hint);
    CHECK(d_res.grpc_ok && d_res.finish_reason == wire::FINISH_ERROR);
    CHECK(wait_until([&] { return d->runtime->scheduler().active_request_count() == 0; }));
    CHECK(d->runtime->kv_manager()->capacities()[0].free == d_free0_before);
    CHECK(d->runtime->kv_manager()->capacities()[1].free == d_free1_before);
}

// 5. 验证 P1->P2 并发 PendingKV 去重 + 源未命中/故障回退本地 Prefill + D->P 多轮回传。
void test_e2e_p2p_dedup_fallback_and_d2p_return() {
    auto fabric = std::make_shared<MockTransportFabric>();
    auto p1 = start_node("p1", InstanceRole::Prefill, fabric, TransferDirection::RdmaRead, /*with_kda=*/false);
    auto p2 = start_node("p2", InstanceRole::Prefill, fabric, TransferDirection::RdmaRead, /*with_kda=*/false);
    auto d1 = start_node("d1", InstanceRole::Decode, fabric, TransferDirection::RdmaRead, /*with_kda=*/false);

    // 预热 P1：Prefill 12 tokens（3 满页发布进 P1 PrefixManager，并放行让 P1 立即收尾）。
    const std::vector<TokenId> shared_prefix{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const auto warm = run_grpc_request(p1->address, "warm-1", shared_prefix, /*max_new_tokens=*/1, wire::STAGE_PREFILL);
    CHECK(warm.grpc_ok && warm.finish_reason == wire::FINISH_LENGTH);
    CHECK(wait_until([&] { return p1->runtime->scheduler().active_request_count() == 0; }));
    CHECK(p1->runtime->kv_manager()->capacities()[0].free == 32 - 3);

    // 并发提交两条同前缀请求到 P2（注入轻微传输延迟确保两条请求在途重叠，验证 PendingKV 去重仅发 1 次 RDMA READ）。
    p2->transport->set_copy_delay(25ms);
    const std::vector<TokenId> q_a{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 50, 51};
    const std::vector<TokenId> q_b{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 60, 61};
    const RemoteKVHint p1_hint{p1->address, "", RemoteKVHint::Mode::PrefixPull};

    RpcOutcome out_a, out_b;
    std::thread ta([&] { out_a = run_grpc_request(p2->address, "p2-a", q_a, 1, wire::STAGE_PREFILL, p1_hint); });
    std::thread tb([&] { out_b = run_grpc_request(p2->address, "p2-b", q_b, 1, wire::STAGE_PREFILL, p1_hint); });
    ta.join();
    tb.join();
    p2->transport->set_copy_delay(0ms);

    CHECK(out_a.grpc_ok && out_a.finish_reason == wire::FINISH_LENGTH);
    CHECK(out_b.grpc_ok && out_b.finish_reason == wire::FINISH_LENGTH);
    // 两条同前缀请求经 PendingKV 去重：P2 仅发起 1 次 RDMA READ 批次！
    CHECK(p2->transport->read_batches_executed() == 1);
    // 两条请求在 P2 上均直接从 token 12 续算尾段，跳过前 12 tokens Prefill。
    {
        std::lock_guard lock(p2->worker_mutex);
        CHECK(p2->compute_begins["p2-a"].size() == 1 && p2->compute_begins["p2-a"][0] == 12);
        CHECK(p2->compute_begins["p2-b"].size() == 1 && p2->compute_begins["p2-b"][0] == 12);
    }
    // P1 侧源 PrefixPin 已全部释放。
    CHECK(wait_until([&] { return p1->runtime->transfer_manager()->active_export_count() == 0; }));

    // 校验 P2 拉取的 3 个满页真实字节与 P1 写入的图案完全一致。
    CHECK(!p2->data_mismatch.load());

    // 验证 P1 未命中前缀（如已淘汰）以及传输故障时，P2 均无缝回退本地从 token 0 重算 Prefill。
    const std::vector<TokenId> cold_prompt{70, 71, 72, 73, 74, 75, 76, 77};
    const auto cold_out = run_grpc_request(p2->address, "p2-cold", cold_prompt, 1, wire::STAGE_PREFILL, p1_hint);
    CHECK(cold_out.grpc_ok && cold_out.finish_reason == wire::FINISH_LENGTH);
    {
        std::lock_guard lock(p2->worker_mutex);
        CHECK(p2->compute_begins["p2-cold"].size() == 1 && p2->compute_begins["p2-cold"][0] == 0);
    }

    // 注入 P2 传输失败：拉取 P1 新预热前缀失败时应回退本地重算且不泄漏暂存页。
    const std::vector<TokenId> fail_prefix{81, 82, 83, 84, 85, 86, 87, 88};
    CHECK(run_grpc_request(p1->address, "warm-fail", fail_prefix, 1, wire::STAGE_PREFILL).finish_reason ==
          wire::FINISH_LENGTH);
    p2->transport->inject_failures(1);
    const auto fb_out = run_grpc_request(p2->address, "p2-fb", fail_prefix, 1, wire::STAGE_PREFILL, p1_hint);
    CHECK(fb_out.grpc_ok && fb_out.finish_reason == wire::FINISH_LENGTH);
    {
        std::lock_guard lock(p2->worker_mutex);
        CHECK(p2->compute_begins["p2-fb"].size() == 1 && p2->compute_begins["p2-fb"][0] == 0);
    }
    CHECK(wait_until([&] { return p1->runtime->transfer_manager()->active_export_count() == 0; }));

    // 验证 D->P 多轮回传：先从 P1 交接给 D1 解码跨出新满页（12 -> 16 tokens），再由 P2 按 BlockHash[] 从 D1 拉回 16 tokens 前缀！
    const auto h1 = run_grpc_request(p1->address, "turn-1", shared_prefix, /*max_new_tokens=*/5, wire::STAGE_PREFILL);
    CHECK(h1.grpc_ok && h1.handoff_complete && h1.tokens.size() == 1);
    const RemoteKVHint pd_hint{h1.handoff_source, h1.handoff_export_id, RemoteKVHint::Mode::RequestHandoff};
    const auto d1_out = run_grpc_request(d1->address, "turn-1", shared_prefix, /*max_new_tokens=*/5, wire::STAGE_DECODE,
                                         pd_hint);
    CHECK(d1_out.grpc_ok && d1_out.finish_reason == wire::FINISH_LENGTH && d1_out.tokens.size() == 4);
    CHECK(!d1->data_mismatch.load());

    // 构造多轮续问 prompt = shared_prefix (12) + P1 首 token (1) + D1 前 3 个解码 token (3) + 新用户输入 (2) = 18 tokens。
    std::vector<TokenId> turn2_prompt = shared_prefix;
    turn2_prompt.push_back(h1.tokens[0]);
    turn2_prompt.push_back(d1_out.tokens[0]);
    turn2_prompt.push_back(d1_out.tokens[1]);
    turn2_prompt.push_back(d1_out.tokens[2]);
    turn2_prompt.push_back(801);
    turn2_prompt.push_back(802);

    // P2 从 D1 拉取前 16 tokens（含 D1 解码新发布的第 4 页！），直接从 token 16 开始 Prefill 新输入并逐字节校验。
    const RemoteKVHint d1_hint{d1->address, "", RemoteKVHint::Mode::PrefixPull};
    const auto t2_out = run_grpc_request(p2->address, "turn-2", turn2_prompt, 1, wire::STAGE_PREFILL, d1_hint);
    CHECK(t2_out.grpc_ok && t2_out.finish_reason == wire::FINISH_LENGTH);
    CHECK(!p2->data_mismatch.load());
    {
        std::lock_guard lock(p2->worker_mutex);
        CHECK(p2->compute_begins["turn-2"].size() == 1 && p2->compute_begins["turn-2"][0] == 16);
    }
    CHECK(wait_until([&] { return d1->runtime->transfer_manager()->active_export_count() == 0; }));
}

// 7. 验证 TransferPlanner Layer-First 展开（不同 num_blocks/page_offset，含 HBM<->DRAM）与连续页合并。
void test_transfer_planner_layer_first_and_coalescing() {
    const auto make_info = [](std::string id, PoolTier tier, std::size_t num_blocks, std::size_t page_offset,
                              std::uint64_t base_addr, std::uint32_t dev_id) {
        constexpr std::size_t kLayers = 2;
        constexpr std::size_t kPageBytesPerLayer = 512;
        PeerTransportInfo info;
        info.instance_id = id;
        info.cache_namespace = "lf-ns";
        info.page_size = 16;
        info.groups = {{CacheGroupKind::Full}};
        info.pools.push_back(PoolRegionInfo{
            .rank = 0,
            .global_pool_id = 0,
            .local_pool_id = 0,
            .tier = tier,
            .bytes_per_block = kLayers * kPageBytesPerLayer,
            .num_blocks = num_blocks,
            .num_layers = kLayers,
            .page_bytes_per_layer = kPageBytesPerLayer,
            .page_offset = page_offset,
            .layer_stride_bytes = (num_blocks + page_offset) * kPageBytesPerLayer,
            .device_id = dev_id,
            .base_addr = base_addr,
            .transport_endpoint = id + "-r0",
        });
        return info;
    };

    // 源端 HBM (page_offset=1, num_blocks=10)，目标端 DRAM (page_offset=0, num_blocks=20)。
    const auto src = make_info("p0", PoolTier::DeviceHBM, 10, 1, 0x1000000ULL, 0);
    const auto dst = make_info("d0", PoolTier::HostDRAM, 20, 0, 0x2000000ULL, 0);

    // 页 (2->5) 与 (3->6) 连续，页 (7->9) 不连续：2 层展开为 6 个切片，合并后每层 2 个切片共 4 个 op。
    const std::vector<PageCopyPair> pairs{{0, 2, 0, 5}, {0, 3, 0, 6}, {0, 7, 0, 9}};
    const auto ops = TransferPlanner::plan(src, dst, pairs, TransferDirection::RdmaRead);
    CHECK(ops.size() == 4);

    // Layer 0 连续段: src=(2+1)*512=1536, dst=(5+0)*512=2560, len=1024; 离散段: src=(7+1)*512=4096, dst=9*512=4608, len=512
    // Layer 1 stride: src=11*512=5632, dst=20*512=10240
    CHECK(ops[0].src_offset == 3 * 512 && ops[0].dst_offset == 5 * 512 && ops[0].num_bytes == 1024);
    CHECK(ops[0].src_tier == PoolTier::DeviceHBM && ops[0].dst_tier == PoolTier::HostDRAM);
    CHECK(ops[1].src_offset == 8 * 512 && ops[1].dst_offset == 9 * 512 && ops[1].num_bytes == 512);
    CHECK(ops[2].src_offset == 11 * 512 + 3 * 512 && ops[2].dst_offset == 20 * 512 + 5 * 512 &&
          ops[2].num_bytes == 1024);
    CHECK(ops[3].src_offset == 11 * 512 + 8 * 512 && ops[3].dst_offset == 20 * 512 + 9 * 512 &&
          ops[3].num_bytes == 512);

    // 不兼容 num_layers 必须 fail fast。
    auto bad_dst = dst;
    bad_dst.pools[0].num_layers = 4;
    bool threw = false;
    try {
        (void)TransferPlanner::plan(src, bad_dst, pairs, TransferDirection::RdmaRead);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

// 8. 验证 IpcTransportBackend 经 socketpair 异步下发 LoadPeerAgent + SubmitTransferBatch 并收口 TransferBatchAck。
void test_ipc_transport_backend_round_trip() {
    int fds[2]{-1, -1};
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

    std::atomic<bool> woke{false};
    std::atomic<bool> worker_ok{false};
    const std::string peer_meta("\x01\x00\xffmeta", 7);

    std::thread mock_worker([fd = fds[1], &peer_meta, &worker_ok] {
        namespace ipc_wire = laoyao::infer::wire;
        bool saw_load = false;
        bool saw_batch = false;
        bool saw_shutdown = false;
        while (true) {
            ipc_wire::MsgType type{};
            std::vector<std::uint8_t> body;
            if (ipc::recv_frame(fd, -1, std::nullopt, type, body) != ipc::RecvStatus::Ok) break;
            if (type == ipc_wire::MsgType::LoadPeerAgent) {
                const auto msg = ipc_wire::decode_load_peer_agent(body);
                if (msg.agent_name == "p0-r0" && msg.agent_metadata == peer_meta) saw_load = true;
            } else if (type == ipc_wire::MsgType::SubmitTransferBatch) {
                const auto msg = ipc_wire::decode_transfer_batch(body);
                if (!msg.is_write && msg.remote_agent == "p0-r0" && msg.ops.size() == 1 &&
                    msg.ops[0] == (ipc_wire::TransferSliceOp{0x2000100ULL, 0x1000200ULL, 512, 1, 0, PoolTier::DeviceHBM,
                                                             PoolTier::HostDRAM})) {
                    saw_batch = true;
                }
                (void)ipc::send_all(fd, ipc_wire::encode_transfer_batch_ack({msg.sub_batch_id, true, ""}));
            } else if (type == ipc_wire::MsgType::Shutdown) {
                saw_shutdown = true;
                break;
            }
        }
        ::close(fd);
        worker_ok.store(saw_load && saw_batch && saw_shutdown);
    });

    {
        IpcTransportBackend backend({fds[0]});
        backend.set_wakeup([&] { woke.store(true); });
        const AgentMetadata meta{"p0-r0", peer_meta};
        backend.register_peer_agents({&meta, 1});

        const RemoteCopyOp op{
            .direction = TransferDirection::RdmaRead,
            .src_endpoint = "p0-r0",
            .src_rank = 0,
            .src_tier = PoolTier::HostDRAM,
            .src_device_id = 0,
            .src_base_addr = 0x1000000ULL,
            .src_offset = 0x200ULL,
            .dst_endpoint = "d0-r0",
            .dst_rank = 0,
            .dst_tier = PoolTier::DeviceHBM,
            .dst_device_id = 1,
            .dst_base_addr = 0x2000000ULL,
            .dst_offset = 0x100ULL,
            .num_bytes = 512,
        };
        const auto bid = backend.submit_batch({&op, 1});
        CHECK(wait_until([&] { return woke.load(); }));
        const auto done = backend.poll_completed();
        CHECK(done.size() == 1 && done[0].batch_id == bid && done[0].ok);
    }
    mock_worker.join();
    CHECK(worker_ok.load());
}

// 9. 验证异构 PCP (DP=1, CP=4) -> Decode (DP=4, CP=1) TransferPlanner：MLA 4路并行、KDA 4->4 1:1、Draft SWA 仅读 cp_rank=0。
void test_transfer_planner_hetero_cp_to_dp() {
    constexpr std::size_t kN = 4;
    const std::vector<CacheGroupSpec> groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 16},
        {.kind = CacheGroupKind::Swa, .window_tokens = 32},
    };
    auto make_specs = [&](std::size_t n) {
        std::vector<WorkerSpec> specs;
        for (std::size_t r = 0; r < n; ++r) {
            specs.push_back(WorkerSpec{
                .rank = r,
                .page_size = 16,
                .groups = groups,
                .pools = {
                    {0, 64, {0}, PoolTier::DeviceHBM, true, 4096, 1},
                    {1, 32, {1}, PoolTier::DeviceHBM, false, 8192, kN},
                    {2, 32, {2}, PoolTier::DeviceHBM, false, 2048, 1},
                },
            });
        }
        return specs;
    };

    const ParallelTopology p_topo({.tp_size = 1, .pp_size = 1, .cp_size = kN, .dp_size = 1, .ep_size = kN});
    const auto p_built = KVPoolBuilder::build(p_topo, "k31p", make_specs(kN));
    KVManager p_kv(p_built.kv_layout);
    const auto p_info = build_peer_transport_info("p-cp4", p_topo, p_kv, p_built.bindings, p_built.worker_plans,
                                                  p_built.group_specs, "p-cp4", TransferDirection::RdmaRead);

    const ParallelTopology d_topo({.tp_size = 1, .pp_size = 1, .cp_size = 1, .dp_size = kN, .ep_size = kN});
    const auto d_built = KVPoolBuilder::build(d_topo, "k31p", make_specs(kN));
    KVManager d_kv(d_built.kv_layout);
    const auto d_info = build_peer_transport_info("d-dp4", d_topo, d_kv, d_built.bindings, d_built.worker_plans,
                                                  d_built.group_specs, "d-dp4", TransferDirection::RdmaRead);

    // 1) MLA Full：8 页条带散落在 P 的 4 个 CP 池，全部搬向 D 的 dp=2 (rank 2)。
    const PoolId d_mla_pool_dp2 = d_built.kv_layout.group_pools[0][2];
    std::vector<PageCopyPair> mla_pairs;
    for (std::size_t idx = 0; idx < 8; ++idx) {
        mla_pairs.push_back({p_built.kv_layout.group_pools[0][idx % kN], idx / kN, d_mla_pool_dp2, idx});
    }
    const auto mla_ops = TransferPlanner::plan(p_info, d_info, mla_pairs, TransferDirection::RdmaRead);
    CHECK(mla_ops.size() == 8);
    std::array<std::size_t, kN> by_src_rank{};
    for (const auto& op : mla_ops) {
        CHECK(op.dst_rank == 2 && op.num_bytes == 4096);
        ++by_src_rank.at(op.src_rank);
    }
    for (std::size_t r = 0; r < kN; ++r) CHECK(by_src_rank[r] == 2);

    // 2) KDA LinearState：shard_size=4，P rank 0..3 -> D rank 0..3 精确 1:1。
    const PageCopyPair kda_pair[1] = {{p_built.kv_layout.group_pools[1][0], 5, d_built.kv_layout.group_pools[1][0], 9}};
    const auto kda_ops = TransferPlanner::plan(p_info, d_info, kda_pair, TransferDirection::RdmaRead);
    CHECK(kda_ops.size() == kN);
    for (std::size_t r = 0; r < kN; ++r) {
        CHECK(kda_ops[r].src_rank == r && kda_ops[r].dst_rank == r && kda_ops[r].num_bytes == 8192);
    }

    // 3) Draft SWA：P 全 4 CP 合并单池但仅 cp_rank=0 有效，仅从 P rank 0 读取到 D rank 2（不重复 4 份）。
    const PoolId p_swa_pool = p_built.kv_layout.group_pools[2][0];
    const PoolId d_swa_pool_dp2 = d_built.kv_layout.group_pools[2][2];
    const PageCopyPair swa_pairs[2] = {{p_swa_pool, 0, d_swa_pool_dp2, 10}, {p_swa_pool, 1, d_swa_pool_dp2, 11}};
    const auto swa_ops = TransferPlanner::plan(p_info, d_info, swa_pairs, TransferDirection::RdmaRead);
    // 2 个连续页会被 coalescing 合并成 1 条 4096B op，且 src_rank 必为 0。
    CHECK(swa_ops.size() == 1 && swa_ops[0].src_rank == 0 && swa_ops[0].dst_rank == 2 && swa_ops[0].num_bytes == 4096);

    // 4) 反向 CP=1 -> CP=4 对称放行（MLA 1->4 条带扇出、KDA 4->4 1:1、SWA 1->1 直达 P rank 0）；非法 CP=2 -> CP=4 仍 fail-fast。
    std::vector<PageCopyPair> rev_mla_pairs;
    for (std::size_t idx = 0; idx < 8; ++idx) {
        rev_mla_pairs.push_back({d_mla_pool_dp2, idx, p_built.kv_layout.group_pools[0][idx % kN], idx / kN});
    }
    const auto rev_mla_ops = TransferPlanner::plan(d_info, p_info, rev_mla_pairs, TransferDirection::RdmaRead);
    CHECK(rev_mla_ops.size() == 8);
    for (std::size_t idx = 0; idx < 8; ++idx) {
        CHECK(rev_mla_ops[idx].src_rank == 2 && rev_mla_ops[idx].dst_rank == idx / 2 &&
              rev_mla_ops[idx].num_bytes == 4096);
    }
    const PageCopyPair rev_kda[1] = {{d_built.kv_layout.group_pools[1][0], 9, p_built.kv_layout.group_pools[1][0], 5}};
    const auto rev_kda_ops = TransferPlanner::plan(d_info, p_info, rev_kda, TransferDirection::RdmaRead);
    CHECK(rev_kda_ops.size() == kN);
    for (std::size_t r = 0; r < kN; ++r) CHECK(rev_kda_ops[r].src_rank == r && rev_kda_ops[r].dst_rank == r);

    const PageCopyPair rev_swa[2] = {{d_swa_pool_dp2, 10, p_swa_pool, 0}, {d_swa_pool_dp2, 11, p_swa_pool, 1}};
    const auto rev_swa_ops = TransferPlanner::plan(d_info, p_info, rev_swa, TransferDirection::RdmaRead);
    CHECK(rev_swa_ops.size() == 1 && rev_swa_ops[0].src_rank == 2 && rev_swa_ops[0].dst_rank == 0 &&
          rev_swa_ops[0].num_bytes == 4096);

    PeerTransportInfo cp2_info = p_info;
    cp2_info.cp_size = 2;
    bool threw = false;
    try {
        TransferPlanner::validate_compatible(cp2_info, p_info);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

void test_transfer_planner_hetero_pcp_to_hisparse_dp() {
    // P(CP=4, HBM MLA+Idx+KDA+SWA) <-> D(DP=4, HiSparse HostDRAM-primary MLA + HBM Idx + KDA HBM/L2 + SWA HBM/L2):
    // 验证正向 P->D 与反向 D(含 L2 HostDRAM KDA/SWA)->P(条带 HBM) 均精准直传、零 rank-0 汇聚。
    constexpr std::size_t kN = 4;
    const std::vector<CacheGroupSpec> groups{
        {.kind = CacheGroupKind::Full},                                    // G0: MLA_KV
        {.kind = CacheGroupKind::Full},                                    // G1: INDEXER_K
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 16},  // G2: KDA
        {.kind = CacheGroupKind::Swa, .window_tokens = 32},                // G3: SWA
    };
    std::vector<WorkerSpec> p_specs, d_specs;
    for (std::size_t r = 0; r < kN; ++r) {
        p_specs.push_back(WorkerSpec{
            .rank = r,
            .page_size = 16,
            .groups = groups,
            .pools = {
                {0, 64, {0}, PoolTier::DeviceHBM, true, 9216, 1},
                {1, 64, {1}, PoolTier::DeviceHBM, true, 1088, 1},
                {2, 32, {2}, PoolTier::DeviceHBM, false, 8192, kN},
                {3, 32, {3}, PoolTier::DeviceHBM, false, 2048, 1},
            },
        });
        d_specs.push_back(WorkerSpec{
            .rank = r,
            .page_size = 16,
            .groups = groups,
            .pools = {
                {0, 256, {0}, PoolTier::HostDRAM, true, 9216, 1},
                {1, 256, {1}, PoolTier::DeviceHBM, true, 1088, 1},
                {2, 32, {2}, PoolTier::DeviceHBM, false, 8192, kN},
                {3, 32, {3}, PoolTier::DeviceHBM, false, 2048, 1},
                {6, 64, {2}, PoolTier::HostDRAM, false, 8192, kN},   // KDA L2 HostDRAM (sharded 4x)
                {7, 128, {3}, PoolTier::HostDRAM, false, 2048, 1},   // SWA L2 HostDRAM (shared)
            },
            .numa_node = static_cast<std::int32_t>(r / 2),
        });
    }

    const ParallelTopology p_topo({.tp_size = 1, .pp_size = 1, .cp_size = kN, .dp_size = 1, .ep_size = kN});
    const auto p_built = KVPoolBuilder::build(p_topo, "k31p-hs", p_specs);
    KVManager p_kv(p_built.kv_layout);
    const auto p_info = build_peer_transport_info("p-cp4", p_topo, p_kv, p_built.bindings, p_built.worker_plans,
                                                  p_built.group_specs, "p-cp4", TransferDirection::RdmaRead);

    const ParallelTopology d_topo({.tp_size = 1, .pp_size = 1, .cp_size = 1, .dp_size = kN, .ep_size = kN});
    const auto d_built = KVPoolBuilder::build(d_topo, "k31p-hs", d_specs);
    KVManager d_kv(d_built.kv_layout);
    const auto d_info = build_peer_transport_info("d-hs4", d_topo, d_kv, d_built.bindings, d_built.worker_plans,
                                                  d_built.group_specs, "d-hs4", TransferDirection::RdmaRead);

    // 1) 正向 P(CP=4) -> D(DP=4 HiSparse dp=3)
    const PoolId d_mla_dp3 = d_built.kv_layout.group_pools[0][3];
    const PoolId d_idx_dp3 = d_built.kv_layout.group_pools[1][3];
    std::vector<PageCopyPair> pairs;
    for (std::size_t idx = 0; idx < 8; ++idx) {
        pairs.push_back({p_built.kv_layout.group_pools[0][idx % kN], idx / kN, d_mla_dp3, idx});
        pairs.push_back({p_built.kv_layout.group_pools[1][idx % kN], idx / kN, d_idx_dp3, idx});
    }
    const auto ops = TransferPlanner::plan(p_info, d_info, pairs, TransferDirection::RdmaRead);
    CHECK(ops.size() == 16);
    std::size_t dram_ops = 0;
    std::size_t vram_ops = 0;
    for (const auto& op : ops) {
        // 目标端必须精准落在 dp=3 自身 rank 3，绝不退化到 rank 0！
        CHECK(op.dst_rank == 3);
        CHECK(op.src_tier == PoolTier::DeviceHBM);
        if (op.dst_tier == PoolTier::HostDRAM) {
            CHECK(op.num_bytes == 9216);
            ++dram_ops;
        } else {
            CHECK(op.dst_tier == PoolTier::DeviceHBM && op.num_bytes == 1088);
            ++vram_ops;
        }
    }
    CHECK(dram_ops == 8 && vram_ops == 8);

    // 2) 反向 D(DP=4 HiSparse dp=3 + KDA/SWA L2 HostDRAM) -> P(CP=4 striped HBM)
    const PoolId d_kda_l2 = *d_built.kv_layout.pool_metas[d_built.kv_layout.group_pools[2][0]].demote_pool;
    const PoolId d_swa_l2 = *d_built.kv_layout.pool_metas[d_built.kv_layout.group_pools[3][3]].demote_pool;
    std::vector<PageCopyPair> rev_pairs;
    for (std::size_t idx = 0; idx < 8; ++idx) {
        rev_pairs.push_back({d_mla_dp3, idx, p_built.kv_layout.group_pools[0][idx % kN], idx / kN});
        rev_pairs.push_back({d_idx_dp3, idx, p_built.kv_layout.group_pools[1][idx % kN], idx / kN});
    }
    rev_pairs.push_back({d_kda_l2, 7, p_built.kv_layout.group_pools[2][0], 3});
    rev_pairs.push_back({d_swa_l2, 10, p_built.kv_layout.group_pools[3][0], 0});
    rev_pairs.push_back({d_swa_l2, 11, p_built.kv_layout.group_pools[3][0], 1});

    const auto rev_ops = TransferPlanner::plan(d_info, p_info, rev_pairs, TransferDirection::RdmaRead);
    CHECK(rev_ops.size() == 21);  // MLA 8 + Idx 8 + KDA L2 4 + SWA L2 1(coalesced)
    std::size_t mla_cnt = 0, idx_cnt = 0, kda_cnt = 0, swa_cnt = 0;
    for (const auto& op : rev_ops) {
        CHECK(op.dst_tier == PoolTier::DeviceHBM);
        if (op.num_bytes == 9216) {
            CHECK(op.src_rank == 3 && op.src_tier == PoolTier::HostDRAM);
            ++mla_cnt;
        } else if (op.num_bytes == 1088) {
            CHECK(op.src_rank == 3 && op.src_tier == PoolTier::DeviceHBM);
            ++idx_cnt;
        } else if (op.num_bytes == 8192) {
            CHECK(op.src_tier == PoolTier::HostDRAM && op.src_rank == op.dst_rank);
            ++kda_cnt;
        } else {
            CHECK(op.num_bytes == 4096 && op.src_tier == PoolTier::HostDRAM && op.src_rank == 0 && op.dst_rank == 0);
            ++swa_cnt;
        }
    }
    CHECK(mla_cnt == 8 && idx_cnt == 8 && kda_cnt == kN && swa_cnt == 1);
}

// 11. 验证 FakeTransferCoordinator：Fake Prefill（Decode 跳过 P、SWA 仅尾窗、OOM 背压、零前缀污染）与 Fake Decode（Prefill 导出即释放）。
void test_fake_transfer_coordinator_prefill_decode_backpressure_and_no_prefix_pollution() {
    // (a) Fake Prefill：role=decode，page_size=4，Full(6 页) + SWA(window=4, extra=2, 8 页) + KDA(interval=8, 4 槽)。
    KVManager d_kv({
        .page_size = 4,
        .cache_namespace = "fake-decode-ns",
        .groups = {CacheGroup::full(), CacheGroup::swa(4, /*extra_query_tokens=*/2),
                   CacheGroup::kda(8, DecodeSnapshotMode::LatestOnly, 4, true)},
        .pool_sizes = {6, 8, 4},
        .group_pools = {{0}, {1}, {2}},
    });
    int d_wakes = 0;
    FakeTransferCoordinator d_fake(d_kv, [&] { ++d_wakes; });
    RequestIO d_io;
    SchedulerArgs d_args{.max_batch_size = 2, .max_batch_tokens = 16, .chunked_prefill_size = 16, .max_in_flight_steps = 1};
    Scheduler d_sched(d_io, d_args, InstanceRole::Decode, &d_kv, nullptr, 1, false, &d_fake, 0);

    // 16-token 长 prompt（4 Full 页），无需 remote_kv；同时提交 R1、R2、R3（max_batch_size=2 限流 R3 留在 Waiting，R2 触发池满背压留在 pending_pulls_）。
    std::vector<TokenId> p16(16);
    for (std::size_t i = 0; i < 16; ++i) p16[i] = static_cast<TokenId>(10 + i);
    CHECK(d_io.try_submit(GatewayRequest{.request_id = "R1",
                                         .prompt_token_ids = p16,
                                         .max_new_tokens = 5,
                                         .eos_token_ids = {99},
                                         .received_at = std::chrono::steady_clock::time_point{0ms}}));
    CHECK(d_io.try_submit(GatewayRequest{.request_id = "R2",
                                         .prompt_token_ids = p16,
                                         .max_new_tokens = 2,
                                         .eos_token_ids = {99},
                                         .received_at = std::chrono::steady_clock::time_point{1ms}}));
    CHECK(d_io.try_submit(GatewayRequest{.request_id = "R3",
                                         .prompt_token_ids = p16,
                                         .max_new_tokens = 1,
                                         .eos_token_ids = {99},
                                         .received_at = std::chrono::steady_clock::time_point{2ms}}));

    // 第 1 轮：Scheduler 按 max_batch_size=2 仅送入 R1/R2（R3 留 Waiting）；R1 立即放行，R2 因 Full 池余量不足（剩 2 < 4）留在 pending_pulls_。
    CHECK(!d_sched.step().has_value());
    CHECK(d_wakes > 0 && d_fake.pending_pull_count() == 1 && !d_sched.domain_of("R3").has_value());
    const auto* r1_kv = d_kv.find_request("R1");
    CHECK(r1_kv && r1_kv->confirmed_tokens == 16);
    CHECK(r1_kv->groups[0].slot_count() == 4);
    // SWA window=4 @ confirmed=16 -> required_pages=1 -> 仅分尾部第 3 页（而非全量 4 页），首步 Decode 再补 extra 尾槽！
    CHECK(r1_kv->groups[1].slot_base() == 3 && r1_kv->groups[1].slot_count() == 1);
    CHECK(r1_kv->groups[2].slot_count() == 1);
    // publish=false 假前缀绝不污染 PrefixManager。
    CHECK(d_kv.search(std::array{KVManager::Request{"probe", p16}})[0].ready_tokens == 0);

    // 第 2 轮：R1 正式进入 Decode（从 16 生成全部 5 个 token，无吞首 token），推进跨过页 4 (confirmed=20) 验证 SWA 裁剪且前缀仍 0 命中。
    std::vector<TokenId> r1_out;
    for (std::size_t i = 0; i < 5; ++i) {
        const auto plan = d_sched.step();
        CHECK(plan && plan->kind == StepKind::Decode && plan->items.size() == 1 && plan->items[0].request_id == "R1");
        CHECK(plan->items[0].begin == 16 + i && plan->items[0].end == 17 + i);
        if (i == 0) CHECK(plan->new_requests.size() == 1 && !plan->new_requests[0].initial_decode_token.has_value());
        const auto tok = static_cast<TokenId>(30 + i);
        d_sched.apply_result({plan->step_id, {{"R1", 17 + i, {tok}, false}}});
        for (const auto& out : d_io.take_outputs()) {
            r1_out.insert(r1_out.end(), out.new_token_ids.begin(), out.new_token_ids.end());
        }
    }
    CHECK(r1_out.size() == 5);
    CHECK(r1_kv->groups[1].slot_base() == 4);  // confirmed=20 触发 SWA 裁剪页 3
    CHECK(d_kv.search(std::array{KVManager::Request{"probe2", p16}})[0].ready_tokens == 0);

    // R1 退场先归还全部页，随后同轮按空出的 batch 槽位送入 R3 并立刻放行队首 R2（R3 因余量 2<4 留在 pending_pulls_）。
    CHECK(!d_sched.step().has_value());
    CHECK(d_kv.find_request("R1") == nullptr);
    CHECK(d_sched.domain_of("R3").has_value() && d_fake.pending_pull_count() == 1);
    for (std::size_t i = 0; i < 2; ++i) {
        const auto plan = d_sched.step();
        CHECK(plan && plan->kind == StepKind::Decode && plan->items.size() == 1 && plan->items[0].request_id == "R2");
        d_sched.apply_result({plan->step_id, {{"R2", 17 + i, {static_cast<TokenId>(50 + i)}, false}}});
    }
    // R2 退场后 drive() 放行最后一条 R3，完成后全部物理池 100% 归还。
    CHECK(!d_sched.step().has_value());
    CHECK(d_kv.find_request("R2") == nullptr);
    CHECK(d_fake.drive() && d_fake.pending_pull_count() == 0);
    {
        const auto plan = d_sched.step();
        CHECK(plan && plan->kind == StepKind::Decode && plan->items.size() == 1 && plan->items[0].request_id == "R3");
        d_sched.apply_result({plan->step_id, {{"R3", 17, {60}, false}}});
    }
    CHECK(!d_sched.step().has_value());
    CHECK(d_kv.find_request("R3") == nullptr);
    const auto final_caps = d_kv.capacities(/*include_reclaimable=*/true);
    CHECK(final_caps[0].free == 6 && final_caps[1].free == 8 && final_caps[2].free == 4);

    // (b) Fake Decode：role=prefill，Prefill 完成后立刻导出 fake HandoffMeta 并在下一轮立刻退出 PromptLast 释放 KV。
    KVManager p_kv({
        .page_size = 4,
        .cache_namespace = "fake-prefill-ns",
        .groups = {CacheGroup::full()},
        .pool_sizes = {4},
        .group_pools = {{0}},
    });
    int p_wakes = 0;
    FakeTransferCoordinator p_fake(p_kv, [&] { ++p_wakes; });
    RequestIO p_io;
    Scheduler p_sched(p_io, d_args, InstanceRole::Prefill, &p_kv, nullptr, 1, false, &p_fake, 0);
    CHECK(p_io.try_submit(GatewayRequest{.request_id = "P1",
                                         .prompt_token_ids = {1, 2, 3, 4},
                                         .max_new_tokens = 4,
                                         .received_at = std::chrono::steady_clock::time_point{0ms}}));
    const auto p_plan = p_sched.step();
    CHECK(p_plan && p_plan->kind == StepKind::Prefill);
    p_sched.apply_result({p_plan->step_id, {{"P1", 4, {10}, false}}});
    (void)p_io.take_outputs();

    // 第 1 次空轮：进入 PromptLast 导出合成 HandoffMeta 并登记立即释放。
    CHECK(!p_sched.step().has_value());
    const auto handoff_outs = p_io.take_outputs();
    CHECK(handoff_outs.size() == 1 && handoff_outs[0].handoff_complete && handoff_outs[0].handoff_meta &&
          handoff_outs[0].handoff_meta->source_address == "fake" && p_wakes > 0);
    // 第 2 次空轮：消费 released_exports_，立即退出 PromptLast 并释放 RequestKV（满页保留于前缀树、可回收容量满额）。
    CHECK(!p_sched.step().has_value());
    CHECK(p_kv.find_request("P1") == nullptr && p_kv.capacities(/*include_reclaimable=*/true)[0].free == 4);
}

// 12. 验证 Hybrid（Full + KDA）P->P：prefill_match_limit 精确边界、无状态回填零泄漏、零 RPC 短路、min_tokens 跳过与增量补拉。
void test_e2e_p2p_hybrid_kda_exact_align_min_tokens_and_zero_leak() {
    auto fabric = std::make_shared<MockTransportFabric>();
    auto p1 = start_node("hp1", InstanceRole::Prefill, fabric, TransferDirection::RdmaRead, true, 30000ms, 16, 16);
    auto p2 = start_node("hp2", InstanceRole::Prefill, fabric, TransferDirection::RdmaRead, true, 30000ms, 16, 16);
    auto p3 = start_node("hp3", InstanceRole::Prefill, fabric, TransferDirection::RdmaRead, true, 30000ms, 16, 16);

    auto make_seq = [](std::size_t n, TokenId base = 1) {
        std::vector<TokenId> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = base + static_cast<TokenId>(i);
        return v;
    };
    auto run_and_check = [](MockNode& n, const std::string& id, std::span<const TokenId> tok,
                            std::optional<RemoteKVHint> hint, std::vector<std::size_t> expected_begins) {
        const auto r = run_grpc_request(n.address, id, tok, 1, wire::STAGE_PREFILL, std::move(hint));
        CHECK(r.grpc_ok && r.finish_reason == wire::FINISH_LENGTH && !n.data_mismatch.load());
        std::lock_guard lock(n.worker_mutex);
        CHECK(n.compute_begins[id] == expected_begins);
    };

    const RemoteKVHint p1_hint{p1->address, "", RemoteKVHint::Mode::PrefixPull};
    const RemoteKVHint dead_hint{"127.0.0.1:1", "", RemoteKVHint::Mode::PrefixPull};

    // (a) 预热 P1（40 tok，导出 KDA@16 / KDA@32）-> P2 拉取 42-tok（命中 32，无 RequestKV 泄漏）。
    run_and_check(*p1, "w1", make_seq(40, 10), std::nullopt, {0, 16, 32});
    CHECK(wait_until([&] { return p1->runtime->scheduler().active_request_count() == 0; }));
    auto q42 = make_seq(40, 10);
    q42.insert(q42.end(), {501, 502});
    run_and_check(*p2, "p2-42", q42, p1_hint, {32});
    CHECK(p2->transport->read_batches_executed() == 1);
    CHECK(wait_until([&] {
        return p1->runtime->transfer_manager()->active_export_count() == 0 &&
               p2->runtime->scheduler().active_request_count() == 0;
    }));
    CHECK(p2->runtime->kv_manager()->find_request("p2-42") == nullptr);

    // (b) Bug 1：精确 KDA 对齐的 32-tok prompt -> prefill_match_limit(32)=16，只拉 KDA@16，不拉 KDA@32。
    run_and_check(*p3, "p3-32", make_seq(32, 10), p1_hint, {16});
    CHECK(p3->transport->read_batches_executed() == 1);
    CHECK(wait_until([&] { return p3->runtime->scheduler().active_request_count() == 0; }));
    CHECK(p3->runtime->kv_manager()->find_request("p3-32") == nullptr);

    // (c) Bug 2：本地满命中（dead_hint 证零 RPC）、远端 min_tokens 跳过（q52: 本地 32 == P1 32）、短 prompt 同步唤醒（q16）。
    const auto reads = p2->transport->read_batches_executed();
    run_and_check(*p2, "p2-full", q42, dead_hint, {32});
    auto q52 = q42;
    for (TokenId t = 700; t < 710; ++t) q52.push_back(t);
    run_and_check(*p2, "p2-min", q52, p1_hint, {32, 48});
    run_and_check(*p2, "p2-short", make_seq(16, 10), dead_hint, {0});
    CHECK(p2->transport->read_batches_executed() == reads);

    // (d) 增量补拉（P3 本地 16 -> 拉 P1 32）+ 失败回退本地重算零泄漏。
    const auto delta_seq = make_seq(40, 200);
    run_and_check(*p1, "w-delta", delta_seq, std::nullopt, {0, 16, 32});
    run_and_check(*p3, "p3-half", make_seq(20, 200), std::nullopt, {0, 16});
    const auto p3_reads = p3->transport->read_batches_executed();
    run_and_check(*p3, "p3-delta", delta_seq, p1_hint, {32});
    CHECK(p3->transport->read_batches_executed() == p3_reads + 1);

    const auto err_seq = make_seq(36, 400);
    run_and_check(*p1, "w-err", err_seq, std::nullopt, {0, 16, 32});
    p3->transport->inject_failures(1);
    run_and_check(*p3, "p3-err", err_seq, p1_hint, {0, 16, 32});
    CHECK(wait_until([&] {
        return p1->runtime->transfer_manager()->active_export_count() == 0 &&
               p3->runtime->scheduler().active_request_count() == 0;
    }));
    CHECK(p3->runtime->kv_manager()->find_request("p3-err") == nullptr);
    const auto caps = p3->runtime->kv_manager()->capacities(/*include_reclaimable=*/true);
    CHECK(caps[0].free == 32 && caps[1].free == 16);
}

}  // namespace

int main() {
    test_kv_manager_unified_exchange_pending_kv();
    test_transfer_planner_topologies_and_fail_fast();
    test_transfer_planner_layer_first_and_coalescing();
    test_transfer_planner_hetero_cp_to_dp();
    test_transfer_planner_hetero_pcp_to_hisparse_dp();
    test_ipc_transport_backend_round_trip();
    test_e2e_pd_handoff(TransferDirection::RdmaRead);
    test_e2e_pd_handoff(TransferDirection::RdmaWrite);
    test_e2e_pd_ttl_reclaim_and_fail_fast();
    test_e2e_p2p_dedup_fallback_and_d2p_return();
    test_e2e_p2p_hybrid_kda_exact_align_min_tokens_and_zero_leak();
    test_fake_transfer_coordinator_prefill_decode_backpressure_and_no_prefix_pollution();
    return 0;
}
