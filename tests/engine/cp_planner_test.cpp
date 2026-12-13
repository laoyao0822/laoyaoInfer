#include "../scheduler/check.h"
#include "engine/planner/cp_planner.h"
#include "engine/planner/ep_meta_planner.h"
#include "engine/planner/kv_delta_planner.h"
#include "engine/planner/kv_transfer_planner.h"
#include "engine/planner/step_plan_pipeline.h"
#include "engine/topology/kv_pool_builder.h"
#include "engine/worker_channel/wire_codec.h"
#include "kv_manager/kv_manager.h"
#include "monitor/instance_monitor.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace laoyao::infer;

namespace {

template <class Error, class Operation>
bool rejects(Operation operation) {
    try {
        operation();
    } catch (const Error&) {
        return true;
    }
    return false;
}

void verify_zigzag_partition(std::size_t cp_size, std::size_t begin, std::size_t end) {
    const ParallelTopology topo({.tp_size = 1, .pp_size = 1, .cp_size = cp_size, .dp_size = 1, .ep_size = cp_size});
    std::vector<std::unique_ptr<StepPlanner>> planners;
    planners.push_back(std::make_unique<CpPlanner>());
    planners.push_back(std::make_unique<EpMetaPlanner>());
    StepPlanPipeline pipeline(topo, std::move(planners));

    KVLayout layout{
        .page_size = 4,
        .cache_namespace = "cp-zz",
        .groups = {CacheGroup::full()},
        .pool_sizes = {64},
        .group_pools = {{0}},
        .pool_metas = {{.tier = PoolTier::DeviceHBM, .domain_id = 0}},
    };
    KVManager kv(std::move(layout));

    StepPlan plan{
        .step_id = 1,
        .kind = StepKind::Prefill,
        .items = {ScheduledItem{"r0", begin, end, true, {0}}},
    };
    const auto execs = pipeline.plan_step(plan, kv);
    CHECK(execs.size() == cp_size);

    const auto len = end - begin;
    const auto expected_padded = std::max<std::size_t>(1, (len + cp_size - 1) / cp_size);
    for (std::size_t cp = 0; cp < cp_size; ++cp) {
        const auto& ex = execs[cp];
        CHECK(ex.rank == cp);
        CHECK(ex.cp_meta.has_value());
        CHECK(ex.cp_meta->active_cp_size == cp_size);
        CHECK(ex.cp_meta->padded_local_tokens == expected_padded);
        CHECK(ex.ep_meta.has_value());
        CHECK(!ex.ep_meta->is_decode);
        CHECK(ex.ep_meta->padded_tokens == expected_padded);

        // 仅 cp_rank == 0 保留 sample=true（未挂载 KvDeltaPlanner 时默认落入 cached_requests）。
        CHECK(ex.cached_requests.size() == 1);
        CHECK(ex.cached_requests[0].sample == (cp == 0));
    }
}

void zigzag_balance_and_coverage() {
    for (const std::size_t cp : {std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
        for (const std::size_t len : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{5},
                                      std::size_t{7}, std::size_t{15}, std::size_t{16}, std::size_t{17},
                                      std::size_t{65}, std::size_t{256}}) {
            verify_zigzag_partition(cp, 0, len);
            verify_zigzag_partition(cp, 128, 128 + len);
        }
    }
}

void mixed_new_and_cached_segment_reordering_and_wire_codec() {
    constexpr std::size_t kCp = 4;
    const ParallelTopology topo({.tp_size = 1, .pp_size = 1, .cp_size = kCp, .dp_size = 1, .ep_size = kCp});
    const std::vector<CacheGroupSpec> groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 8},
        {.kind = CacheGroupKind::Swa, .window_tokens = 8},
    };
    std::vector<WorkerSpec> specs;
    for (std::size_t r = 0; r < kCp; ++r) {
        specs.push_back(WorkerSpec{
            .rank = r,
            .page_size = 4,
            .groups = groups,
            .pools = {
                {0, 16, {0}, PoolTier::DeviceHBM, true, 1024, 1},
                {1, 8, {1}, PoolTier::DeviceHBM, false, 512, kCp},
                {2, 16, {2}, PoolTier::DeviceHBM, false, 256, 1},
            },
        });
    }
    const auto built = KVPoolBuilder::build(topo, "pcp-mix", specs);
    KVManager kv(built.kv_layout);

    std::vector<std::unique_ptr<StepPlanner>> planners;
    planners.push_back(std::make_unique<CpPlanner>());
    planners.push_back(std::make_unique<KvDeltaPlanner>(built.bindings));
    planners.push_back(std::make_unique<EpMetaPlanner>());
    StepPlanPipeline pipeline(topo, std::move(planners));

    const std::vector<TokenId> p_a(16, 1);
    const std::vector<TokenId> p_b(32, 2);
    const std::vector<TokenId> p_c(12, 3);
    (void)kv.exchange(std::array{KVManager::Request{"A", p_a}, KVManager::Request{"B", p_b}});
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"A", 0, 16}, KVManager::StepRequest{"B", 0, 16}}).admitted == 2);

    StepPlan step1{
        .step_id = 1,
        .kind = StepKind::Prefill,
        .items = {{"A", 0, 16, true, {0}}, {"B", 0, 16, false, {0}}},
    };
    const auto exec1 = pipeline.plan_step(step1, kv);
    CHECK(exec1.size() == kCp);
    for (std::size_t cp = 0; cp < kCp; ++cp) {
        // Full 组 4 页（逻辑页 0..3）按 idx % 4 精确过滤：每 CP rank 仅收到归属本池的那 1 页。
        CHECK(exec1[cp].new_requests.size() == 2);
        const auto& slots_a = exec1[cp].new_requests[0].slots;
        CHECK(slots_a.size() == 3);
        const auto* full_a = std::get_if<FullSlotDelta>(&slots_a[0].payload);
        CHECK(full_a != nullptr && full_a->appended_pages.size() == 1);
        const auto* swa_a = std::get_if<SwaSlotDelta>(&slots_a[2].payload);
        CHECK(swa_a != nullptr && swa_a->appended_pages.size() == 4);
    }

    // Step 2：混合已缓存 B（[16, 32)，len=16）与新请求 C（[0, 12)，len=12），验证对齐 padded_local_tokens=(16+12)/4=7 与 wire_codec 往返。
    (void)kv.exchange(std::array{KVManager::Request{"C", p_c}});
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"B", 16, 32}, KVManager::StepRequest{"C", 0, 12}}).admitted == 2);
    StepPlan step2{
        .step_id = 2,
        .kind = StepKind::Prefill,
        .items = {{"B", 16, 32, true, {0}}, {"C", 0, 12, true, {0}}},
    };
    const auto exec2 = pipeline.plan_step(step2, kv);
    for (std::size_t cp = 0; cp < kCp; ++cp) {
        const auto& ex = exec2[cp];
        CHECK(ex.new_requests.size() == 1 && ex.new_requests[0].request_id == "C");
        CHECK(ex.cached_requests.size() == 1 && ex.cached_requests[0].request_id == "B");
        CHECK(ex.cp_meta.has_value());
        CHECK(ex.cp_meta->active_cp_size == kCp && ex.cp_meta->padded_local_tokens == 7);
        CHECK(ex.ep_meta.has_value() && ex.ep_meta->padded_tokens == 7 && !ex.ep_meta->is_decode);
        CHECK(ex.new_requests[0].sample == (cp == 0) && ex.cached_requests[0].sample == (cp == 0));

        // wire_codec 编解码往返一致。
        const auto frame = wire::encode_execution_plan(ex);
        const auto body = std::span<const std::uint8_t>(frame).subspan(5);
        const auto decoded = wire::decode_execution_plan(body);
        CHECK(decoded == ex);
    }

    // Decode 步进入 CpPlanner 必须 fail-fast。
    StepPlan bad_decode{
        .step_id = 3,
        .kind = StepKind::Decode,
        .items = {{"B", 32, 33, true, {0}}},
    };
    CHECK(rejects<std::logic_error>([&] { (void)pipeline.plan_step(bad_decode, kv); }));
}

void striped_capacity_transfer_planner_and_monitor() {
    constexpr std::size_t kCp = 4;
    const ParallelTopology topo({.tp_size = 1, .pp_size = 1, .cp_size = kCp, .dp_size = 1, .ep_size = kCp});
    const std::vector<CacheGroupSpec> groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 8},
        {.kind = CacheGroupKind::Swa, .window_tokens = 8},
    };
    std::vector<WorkerSpec> specs;
    for (std::size_t r = 0; r < kCp; ++r) {
        specs.push_back(WorkerSpec{
            .rank = r,
            .page_size = 4,
            .groups = groups,
            .pools = {
                {0, 4, {0}, PoolTier::DeviceHBM, true, 1024, 1},
                {1, 8, {1}, PoolTier::DeviceHBM, false, 512, kCp},
                {2, 16, {2}, PoolTier::DeviceHBM, false, 256, 1},
                {3, 32, {0}, PoolTier::HostDRAM, true, 1024, 1},
                {4, 16, {1}, PoolTier::HostDRAM, false, 512, kCp},
                {5, 16, {2}, PoolTier::HostDRAM, false, 256, 1},
            },
        });
    }
    auto built = KVPoolBuilder::build(topo, "pcp-l2", specs);
    // 校验共享内存段：MLA DRAM 1 份，KDA DRAM 4 份（shard 0..3），SWA DRAM 1 份 -> 共 6 份。
    CHECK(built.shared_regions.size() == 6);
    CHECK(built.kv_layout.group_striped == (std::vector<bool>{true, false, false}));

    // 配置高水位触发 Demote，验证 4× 容量、条带 Demote/Promote 定向路由与 InstanceMonitor 聚合容量。
    built.kv_layout.policy_factory = [] {
        return make_watermark_lru_policy({.hbm_high_watermark = 0.5, .hbm_low_watermark = 0.25, .max_demote_per_step = 8});
    };
    KVManager kv(built.kv_layout);

    // InstanceMonitor 对条带 MLA 4 池求和汇报 16 页聚合容量（非单池 4 页）。
    InstanceMonitor mon(1, true);
    const auto striped_groups = kv.striped_pool_groups();
    CHECK(striped_groups.size() == 1 && striped_groups[0].size() == kCp);
    mon.update_kv_load(kv.capacities(true), kv.pool_metas(), striped_groups);
    mon.publish();
    CHECK(mon.domains()[0].hbm_total_pages == 16 && mon.domains()[0].hbm_free_pages == 16);

    // 申请 12 页（48 tokens）的请求：每 CP 池仅占 3 页，超出单池 4 页容量仍可顺利准入！
    std::vector<TokenId> prompt(48);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<TokenId>(i + 1);
    (void)kv.exchange(std::array{KVManager::Request{"long", prompt}});
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"long", 0, 48}}).admitted == 1);
    const auto* r_long = kv.find_request("long");
    CHECK(r_long != nullptr && r_long->groups[0].slot_count() == 12);
    for (std::size_t idx = 0; idx < 12; ++idx) {
        const auto sp = r_long->groups[0].slot(idx);
        CHECK(sp.size() == 1 && sp[0].pool_id == striped_groups[0][idx % kCp]);
    }
    kv.confirm("long", prompt, true);
    const auto res = kv.exchange({}, {}, std::array<std::string, 1>{"long"}, {}, /*plan_watermark=*/true);
    CHECK(!res.migrations.empty());

    // KvTransferPlanner：验证条带 MLA Demote 仅下发给归属 CP rank，KDA 下发全 4 rank，SWA 仅下发给 cp_rank=0。
    KvTransferPlanner tp_planner(built.bindings);
    StepPlanDraft draft{
        .step_id = 10,
        .topology = &topo,
        .kv_manager = &kv,
        .migrations = res.migrations,
        .ranks = std::vector<RankPlanDraft>(kCp),
    };
    for (std::size_t r = 0; r < kCp; ++r) draft.ranks[r].rank = r;
    tp_planner.plan_step(draft);

    for (const auto& lease : res.migrations) {
        const auto mid = lease->migration_id();
        const auto src_pool = lease->src_pages()[0].pool_id;
        std::size_t dispatched_ranks = 0;
        std::size_t sole_rank = 999;
        for (std::size_t r = 0; r < kCp; ++r) {
            for (const auto& op : draft.ranks[r].transfers) {
                if (op.transfer_id == mid) {
                    ++dispatched_ranks;
                    sole_rank = r;
                }
            }
        }
        const auto g = lease->key().group_id;
        if (g == 0) {
            // MLA 条带页：仅归属 CP rank 搬运。
            CHECK(dispatched_ranks == 1);
            CHECK(built.bindings.find_local_pool(sole_rank, src_pool).has_value());
        } else if (g == 1) {
            // KDA 分片槽：全 4 CP rank 并行搬运各自头分片。
            CHECK(dispatched_ranks == kCp);
        } else if (g == 2) {
            // Draft SWA 共享页：仅 cp_rank == 0 搬运。
            CHECK(dispatched_ranks == 1 && sole_rank == 0);
        }
    }
}

}  // namespace

int main() {
    zigzag_balance_and_coverage();
    mixed_new_and_cached_segment_reordering_and_wire_codec();
    striped_capacity_transfer_planner_and_monitor();
    return 0;
}
