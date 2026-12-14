#include "../scheduler/check.h"
#include "engine/topology/kv_pool_builder.h"
#include "engine/topology/parallel_topology.h"
#include "kv_manager/kv_manager.h"

#include <array>
#include <cstdint>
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

void parallel_topology_coordinates_and_groups() {
    const ParallelTopology topo({.tp_size = 2, .pp_size = 2, .cp_size = 2, .dp_size = 1, .ep_size = 1});
    CHECK(topo.world_size() == 8 && topo.stage_group_count() == 4);
    CHECK(topo.output_rank() == 4);  // pp=1, cp=0, tp=0

    for (std::size_t r = 0; r < topo.world_size(); ++r) {
        const auto c = topo.coord_of(r);
        CHECK(topo.rank_of(c.pp_rank, c.cp_rank, c.tp_rank) == r);
        CHECK(topo.is_first_pp_rank(r) == (c.pp_rank == 0));
        CHECK(topo.is_last_pp_rank(r) == (c.pp_rank == 1));
    }
    CHECK(topo.tp_group_of(0) == (std::vector<std::size_t>{0, 1}));
    CHECK(topo.tp_group_of(5) == (std::vector<std::size_t>{4, 5}));

    CHECK(rejects<std::invalid_argument>([] { (void)ParallelTopology({.tp_size = 0}); }));
    CHECK(rejects<std::invalid_argument>([] { (void)ParallelTopology({.pp_size = 0}); }));
    CHECK(rejects<std::out_of_range>([&] { (void)topo.coord_of(8); }));
    CHECK(rejects<std::out_of_range>([&] { (void)topo.rank_of(2, 0, 0); }));
}

void pure_tp_shares_logical_pools_at_min_capacity() {
    const ParallelTopology topo({.tp_size = 4, .pp_size = 1});
    const std::vector<CacheGroupSpec> groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 8},
    };
    const std::array<std::size_t, 4> full_avail{100, 80, 90, 120};
    const std::array<std::size_t, 4> kda_avail{40, 50, 30, 60};
    std::vector<WorkerSpec> specs;
    for (std::size_t r = 0; r < 4; ++r) {
        specs.push_back({r, 16, groups, {{0, full_avail[r], {0}}, {1, kda_avail[r], {1}}}});
    }

    const auto built = KVPoolBuilder::build(topo, "k31p", specs);
    // 纯 TP 4 卡共用 2 个全局池（Full=80, KDA=30），不建 8 个重复池。
    CHECK(built.kv_layout.page_size == 16 && built.kv_layout.cache_namespace == "k31p");
    CHECK(built.kv_layout.groups.size() == 2);
    CHECK(built.kv_layout.pool_sizes == (std::vector<std::size_t>{80, 30}));
    CHECK(built.kv_layout.group_pools == (std::vector<std::vector<PoolId>>{{0}, {1}}));

    CHECK(built.worker_plans.size() == 4);
    for (std::size_t r = 0; r < 4; ++r) {
        CHECK(built.worker_plans[r].rank == r && built.worker_plans[r].page_size == 16);
        CHECK(built.worker_plans[r].pools == (std::vector<LocalPoolAllocation>{{0, 80}, {1, 30}}));
        CHECK(built.bindings.by_rank[r].size() == 2);
        CHECK(built.bindings.by_rank[r][0] == (RankGroupBinding{0, 0, 0, 0, CacheGroupKind::Full}));
        CHECK(built.bindings.by_rank[r][1] == (RankGroupBinding{1, 1, 1, 1, CacheGroupKind::LinearState}));
    }

    KVManager kv(built.kv_layout);
    CHECK(kv.capacities().size() == 2 && kv.capacities()[0].total == 80 && kv.capacities()[1].total == 30);
}

void pp_with_heterogeneous_hybrid_groups_aligns_shared_groups() {
    const ParallelTopology topo({.tp_size = 2, .pp_size = 2});
    // Stage 0 (ranks 0,1): Full + SWA(8); Stage 1 (ranks 2,3): Full + KDA(8)。
    const std::vector<CacheGroupSpec> stage0_groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::Swa, .window_tokens = 8},
    };
    const std::vector<CacheGroupSpec> stage1_groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 8},
    };
    const std::vector<WorkerSpec> specs{
        {0, 4, stage0_groups, {{0, 100, {0}}, {1, 60, {1}}}},
        {1, 4, stage0_groups, {{0, 90, {0}}, {1, 70, {1}}}},
        {2, 4, stage1_groups, {{0, 70, {0}}, {1, 50, {1}}}},
        {3, 4, stage1_groups, {{0, 80, {0}}, {1, 40, {1}}}},
    };

    const auto built = KVPoolBuilder::build(topo, "pp-hybrid", specs);
    // 全局 3 组：Full(0), SWA(1), KDA(2)；全局 4 池：S0_Full(70), S0_SWA(60), S1_Full(70), S1_KDA(40)。
    CHECK(built.kv_layout.groups.size() == 3);
    CHECK(built.kv_layout.pool_sizes == (std::vector<std::size_t>{70, 60, 70, 40}));
    CHECK(built.kv_layout.group_pools == (std::vector<std::vector<PoolId>>{{0, 2}, {1}, {3}}));

    // Stage 0 Full 池从 90 对齐到与 Stage 1 一致的 70。
    CHECK(built.worker_plans[0].pools == (std::vector<LocalPoolAllocation>{{0, 70}, {1, 60}}));
    CHECK(built.worker_plans[1].pools == (std::vector<LocalPoolAllocation>{{0, 70}, {1, 60}}));
    CHECK(built.worker_plans[2].pools == (std::vector<LocalPoolAllocation>{{0, 70}, {1, 40}}));
    CHECK(built.worker_plans[3].pools == (std::vector<LocalPoolAllocation>{{0, 70}, {1, 40}}));

    // 校验各 rank 绑定映射指向本 stage 专属 global_pool_id。
    CHECK(built.bindings.by_rank[0][0] == (RankGroupBinding{0, 0, 0, 0, CacheGroupKind::Full}));
    CHECK(built.bindings.by_rank[0][1] == (RankGroupBinding{1, 1, 1, 1, CacheGroupKind::Swa}));
    CHECK(built.bindings.by_rank[2][0] == (RankGroupBinding{0, 2, 0, 0, CacheGroupKind::Full}));
    CHECK(built.bindings.by_rank[2][1] == (RankGroupBinding{2, 3, 1, 1, CacheGroupKind::LinearState}));

    KVManager kv(built.kv_layout);
    const std::array<std::int32_t, 8> prompt{1, 2, 3, 4, 5, 6, 7, 8};
    (void)kv.exchange(std::array{KVManager::Request{"req", prompt}});
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"req", 0, 8}}).admitted == 1);
    // Full 跨 Stage0(池0) 与 Stage1(池2) 各领 2 页，SWA(池1) 领 2 页，KDA(池3) 领 1 槽。
    const auto caps = kv.capacities();
    CHECK(caps[0].free == 68 && caps[1].free == 58 && caps[2].free == 68 && caps[3].free == 39);
}

void builder_rejects_invalid_specs() {
    const ParallelTopology tp2({.tp_size = 2});
    const std::vector<CacheGroupSpec> full{{.kind = CacheGroupKind::Full}};

    // 缺失 rank / 重复 rank。
    CHECK(rejects<std::invalid_argument>([&] {
        (void)KVPoolBuilder::build(tp2, "ns", std::array{WorkerSpec{0, 4, full, {{0, 10, {0}}}}});
    }));
    CHECK(rejects<std::invalid_argument>([&] {
        (void)KVPoolBuilder::build(
            tp2, "ns", std::array{WorkerSpec{0, 4, full, {{0, 10, {0}}}}, WorkerSpec{0, 4, full, {{0, 10, {0}}}}});
    }));
    // page_size 不一致。
    CHECK(rejects<std::invalid_argument>([&] {
        (void)KVPoolBuilder::build(
            tp2, "ns", std::array{WorkerSpec{0, 4, full, {{0, 10, {0}}}}, WorkerSpec{1, 8, full, {{0, 10, {0}}}}});
    }));
    // TP 对等节点组结构不一致。
    CHECK(rejects<std::invalid_argument>([&] {
        (void)KVPoolBuilder::build(
            tp2, "ns",
            std::array{WorkerSpec{0, 4, full, {{0, 10, {0}}}},
                       WorkerSpec{1, 4, {{.kind = CacheGroupKind::Swa, .window_tokens = 4}}, {{0, 10, {0}}}}});
    }));
    // 空闲块数为 0 或存在未归属任何池的组。
    CHECK(rejects<std::invalid_argument>([&] {
        (void)KVPoolBuilder::build(
            tp2, "ns", std::array{WorkerSpec{0, 4, full, {{0, 0, {0}}}}, WorkerSpec{1, 4, full, {{0, 10, {0}}}}});
    }));
    CHECK(rejects<std::invalid_argument>([&] {
        const std::vector<CacheGroupSpec> two{{.kind = CacheGroupKind::Full},
                                              {.kind = CacheGroupKind::Swa, .window_tokens = 4}};
        (void)KVPoolBuilder::build(
            tp2, "ns", std::array{WorkerSpec{0, 4, two, {{0, 10, {0}}}}, WorkerSpec{1, 4, two, {{0, 10, {0}}}}});
    }));
    // 仅含 HostDRAM 主池（HiSparse）可合法构建并标记 is_host_primary；共享 DRAM tp_shared 冲突须拦截。
    {
        const auto dram_primary = KVPoolBuilder::build(
            tp2, "ns",
            std::array{WorkerSpec{0, 4, full, {{0, 10, {0}, PoolTier::HostDRAM, true, 4096}}},
                       WorkerSpec{1, 4, full, {{0, 10, {0}, PoolTier::HostDRAM, true, 4096}}}});
        CHECK(dram_primary.kv_layout.pool_metas.size() == 1);
        CHECK(dram_primary.kv_layout.pool_metas[0].tier == PoolTier::HostDRAM);
        CHECK(dram_primary.kv_layout.pool_metas[0].is_host_primary);
        CHECK(dram_primary.shared_regions.size() == 1);
        CHECK(dram_primary.shared_regions[0].num_bytes == (10 + 1) * 4096);
    }
    const ParallelTopology dp2({.dp_size = 2});
    CHECK(rejects<std::invalid_argument>([&] {
        (void)KVPoolBuilder::build(
            dp2, "ns",
            std::array{
                WorkerSpec{0, 4, full, {{0, 10, {0}, PoolTier::DeviceHBM}, {1, 64, {0}, PoolTier::HostDRAM, true}}},
                WorkerSpec{1, 4, full, {{0, 10, {0}, PoolTier::DeviceHBM}, {1, 64, {0}, PoolTier::HostDRAM, false}}},
            });
    }));
}

void multi_dp_topology_and_shared_dram_pool_builder() {
    const ParallelTopology topo8({.tp_size = 2, .pp_size = 2, .cp_size = 1, .dp_size = 2, .ep_size = 2});
    CHECK(topo8.world_size() == 8 && topo8.dp_size() == 2 && topo8.ranks_per_dp() == 4);
    CHECK(topo8.output_ranks() == (std::vector<std::size_t>{2, 6}));
    CHECK(topo8.is_output_rank(2) && topo8.is_output_rank(6) && !topo8.is_output_rank(0) && !topo8.is_output_rank(7));
    CHECK(topo8.ranks_of_dp(0) == (std::vector<std::size_t>{0, 1, 2, 3}));
    CHECK(topo8.ranks_of_dp(1) == (std::vector<std::size_t>{4, 5, 6, 7}));
    CHECK(topo8.tp_group_of(6) == (std::vector<std::size_t>{6, 7}));
    for (std::size_t r = 0; r < topo8.world_size(); ++r) {
        const auto c = topo8.coord_of(r);
        CHECK(topo8.rank_of(c.dp_rank, c.pp_rank, c.cp_rank, c.tp_rank) == r);
    }

    // DP=2 × TP=2 + 整机共享 HostDRAM：各 DP 独立 HBM 池，整机共用 1 个 HostDRAM（不被 HBM 压小）且自动绑定 demote_pool。
    const ParallelTopology topo4({.tp_size = 2, .pp_size = 1, .cp_size = 1, .dp_size = 2});
    const std::vector<CacheGroupSpec> full{{.kind = CacheGroupKind::Full}};
    const std::vector<WorkerSpec> specs{
        {0, 4, full, {{0, 20, {0}, PoolTier::DeviceHBM}, {1, 128, {0}, PoolTier::HostDRAM, true}}},
        {1, 4, full, {{0, 16, {0}, PoolTier::DeviceHBM}, {1, 128, {0}, PoolTier::HostDRAM, true}}},
        {2, 4, full, {{0, 24, {0}, PoolTier::DeviceHBM}, {1, 100, {0}, PoolTier::HostDRAM, true}}},
        {3, 4, full, {{0, 18, {0}, PoolTier::DeviceHBM}, {1, 120, {0}, PoolTier::HostDRAM, true}}},
    };

    const auto built = KVPoolBuilder::build(topo4, "dp2-dram", specs);
    // 全局 3 池：pool 0 = DP0 HBM(16), pool 1 = Shared DRAM(100), pool 2 = DP1 HBM(18)。
    CHECK(built.kv_layout.pool_sizes == (std::vector<std::size_t>{16, 100, 18}));
    CHECK(built.kv_layout.group_pools == (std::vector<std::vector<PoolId>>{{0, 1, 2}}));
    CHECK(built.kv_layout.pool_metas.size() == 3);
    CHECK(built.kv_layout.pool_metas[0] ==
          (PoolMeta{.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = PoolId{1}, .tp_shared = false, .domain_count = 1, .shard_size = 2}));
    CHECK(built.kv_layout.pool_metas[1] ==
          (PoolMeta{.tier = PoolTier::HostDRAM, .domain_id = 0, .demote_pool = std::nullopt, .tp_shared = true, .domain_count = 2, .shard_size = 2}));
    CHECK(built.kv_layout.pool_metas[2] ==
          (PoolMeta{.tier = PoolTier::DeviceHBM, .domain_id = 1, .demote_pool = PoolId{1}, .tp_shared = false, .domain_count = 1, .shard_size = 2}));

    // 各 Worker 的 KVInitPlan 收到各自 DP HBM 容量 + 整机共享 DRAM(100)。
    CHECK(built.worker_plans[0].pools ==
          (std::vector<LocalPoolAllocation>{{0, 16, PoolTier::DeviceHBM}, {1, 100, PoolTier::HostDRAM}}));
    CHECK(built.worker_plans[2].pools ==
          (std::vector<LocalPoolAllocation>{{0, 18, PoolTier::DeviceHBM}, {1, 100, PoolTier::HostDRAM}}));
    CHECK(built.bindings.find_local_pool(0, 0) == PoolId{0});
    CHECK(built.bindings.find_local_pool(0, 1) == PoolId{1});
    CHECK(!built.bindings.find_local_pool(0, 2).has_value());
    CHECK(built.bindings.find_local_pool(2, 2) == PoolId{0});
    CHECK(built.bindings.find_local_pool(2, 1) == PoolId{1});

    // 交给 KVManager 校验按目标池分配（DP0 -> pool 0, DP1 -> pool 2），DRAM(pool 1) 保持 100 空闲。
    KVManager kv(built.kv_layout);
    const std::array<std::int32_t, 4> p1{1, 2, 3, 4};
    const std::array<std::int32_t, 4> p2{5, 6, 7, 8};
    (void)kv.exchange(std::array{KVManager::Request{"A", p1}, KVManager::Request{"B", p2}});
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"A", 0, 4}}, std::array<PoolId, 1>{0}).admitted == 1);
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"B", 0, 4}}, std::array<PoolId, 1>{2}).admitted == 1);
    const auto caps = kv.capacities();
    CHECK(caps[0].free == 15 && caps[1].free == 100 && caps[2].free == 17);
}

void shared_dram_region_planning_tp_shared_and_sharded() {
    const ParallelTopology topo4({.tp_size = 2, .pp_size = 1, .cp_size = 1, .dp_size = 2});
    const std::vector<CacheGroupSpec> full{{.kind = CacheGroupKind::Full}};
    constexpr std::size_t kBlockBytes = 4096;

    // 1. tp_shared=true (如 MLA)：全机 4 rank 共享唯一 1 个 SharedRegionSpec。
    {
        const std::vector<WorkerSpec> specs{
            {0, 4, full, {{0, 16, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 64, {0}, PoolTier::HostDRAM, true, kBlockBytes}}},
            {1, 4, full, {{0, 16, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 64, {0}, PoolTier::HostDRAM, true, kBlockBytes}}},
            {2, 4, full, {{0, 20, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 48, {0}, PoolTier::HostDRAM, true, kBlockBytes}}},
            {3, 4, full, {{0, 20, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 48, {0}, PoolTier::HostDRAM, true, kBlockBytes}}},
        };
        const auto built = KVPoolBuilder::build(topo4, "shm-shared", specs);
        CHECK(built.shared_regions == (std::vector<SharedRegionSpec>{{0, 48 * kBlockBytes}}));
        for (std::size_t r = 0; r < 4; ++r) {
            CHECK(built.worker_plans[r].shm_region_ids == (std::vector<std::size_t>{0}));
            CHECK(built.worker_plans[r].pools[0].shm_fd_index == -1);
            CHECK(built.worker_plans[r].pools[0].bytes_per_block == kBlockBytes);
            CHECK(built.worker_plans[r].pools[1].shm_fd_index == 0);
            CHECK(built.worker_plans[r].pools[1].bytes_per_block == kBlockBytes);
            CHECK(built.worker_plans[r].pools[1].num_blocks == 48);
        }
    }

    // 2. tp_shared=false (如 GQA)：按 tp_rank 规划 tp_size=2 个 SharedRegionSpec，跨 DP 同分片共享 (0<->2, 1<->3)。
    {
        const std::vector<WorkerSpec> specs{
            {0, 4, full, {{0, 16, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 32, {0}, PoolTier::HostDRAM, false, kBlockBytes}}},
            {1, 4, full, {{0, 16, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 32, {0}, PoolTier::HostDRAM, false, kBlockBytes}}},
            {2, 4, full, {{0, 20, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 32, {0}, PoolTier::HostDRAM, false, kBlockBytes}}},
            {3, 4, full, {{0, 20, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 32, {0}, PoolTier::HostDRAM, false, kBlockBytes}}},
        };
        const auto built = KVPoolBuilder::build(topo4, "shm-sharded", specs);
        CHECK(built.shared_regions == (std::vector<SharedRegionSpec>{{0, 32 * kBlockBytes}, {1, 32 * kBlockBytes}}));
        CHECK(built.worker_plans[0].shm_region_ids == (std::vector<std::size_t>{0}));
        CHECK(built.worker_plans[2].shm_region_ids == (std::vector<std::size_t>{0}));
        CHECK(built.worker_plans[1].shm_region_ids == (std::vector<std::size_t>{1}));
        CHECK(built.worker_plans[3].shm_region_ids == (std::vector<std::size_t>{1}));
    }

    // 3. 共享 DRAM 的 bytes_per_block 跨 DP 或跨 TP 不一致时必须 fail-fast 报错。
    CHECK(rejects<std::invalid_argument>([&] {
        const std::vector<WorkerSpec> bad{
            {0, 4, full, {{0, 16, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 32, {0}, PoolTier::HostDRAM, true, kBlockBytes}}},
            {1, 4, full, {{0, 16, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 32, {0}, PoolTier::HostDRAM, true, kBlockBytes}}},
            {2, 4, full, {{0, 20, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 32, {0}, PoolTier::HostDRAM, true, kBlockBytes * 2}}},
            {3, 4, full, {{0, 20, {0}, PoolTier::DeviceHBM, false, kBlockBytes}, {1, 32, {0}, PoolTier::HostDRAM, true, kBlockBytes * 2}}},
        };
        (void)KVPoolBuilder::build(topo4, "shm-bad", bad);
    }));
}

void cross_dp_shard_size_global_pool_and_prefix_reuse() {
    // DP=4, TP=1, EP=4, kda_tp_size=4：组 0 (KDA, shard_size=4) 合并为 1 个全局 HBM 池 + 4 份 HostDRAM 分片，
    // 组 1 (MLA, shard_size=1, tp_shared=true) 保持每 DP 独立 HBM 池 + 1 份全局 HostDRAM。
    const ParallelTopology topo({.tp_size = 1, .pp_size = 1, .cp_size = 1, .dp_size = 4, .ep_size = 4, .kda_tp_size = 4});
    const std::vector<CacheGroupSpec> groups{
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 4},
        {.kind = CacheGroupKind::Full},
    };
    constexpr std::size_t kKdaBytes = 8192;
    constexpr std::size_t kMlaBytes = 4096;
    std::vector<WorkerSpec> specs;
    for (std::size_t r = 0; r < 4; ++r) {
        specs.push_back(WorkerSpec{
            .rank = r,
            .page_size = 4,
            .groups = groups,
            .pools = {
                {0, 32 + r, {0}, PoolTier::DeviceHBM, false, kKdaBytes, 4},
                {1, 64 + r, {1}, PoolTier::DeviceHBM, false, kMlaBytes, 1},
                {2, 128, {0}, PoolTier::HostDRAM, false, kKdaBytes, 4},
                {3, 256, {1}, PoolTier::HostDRAM, true, kMlaBytes, 1},
            },
        });
    }
    const auto built = KVPoolBuilder::build(topo, "kda-global", specs);
    // 组 0 (KDA) 仅 1 个全局 HBM 池 (size=min(32..35)=32, domain_id=0, domain_count=4) + 1 个共享 DRAM 池 (128)。
    CHECK(built.kv_layout.group_pools[0].size() == 2);
    const PoolId kda_hbm = built.kv_layout.group_pools[0][0];
    const PoolId kda_dram = built.kv_layout.group_pools[0][1];
    CHECK(built.kv_layout.pool_sizes[kda_hbm] == 32);
    CHECK(built.kv_layout.pool_metas[kda_hbm] ==
          (PoolMeta{.tier = PoolTier::DeviceHBM, .domain_id = 0, .demote_pool = kda_dram, .tp_shared = false, .domain_count = 4, .shard_size = 4}));
    // 全 4 张卡均绑定到同一 kda_hbm，且 KDA DRAM 按 shard_rank 0..3 建 4 个独立 memfd + MLA DRAM 1 个共享 memfd = 共 5 个。
    for (std::size_t r = 0; r < 4; ++r) {
        CHECK(built.bindings.find_local_pool(r, kda_hbm) == PoolId{0});
        CHECK(built.worker_plans[r].pools[0].num_blocks == 32);
    }
    CHECK(built.shared_regions.size() == 5);

    // 子组模式（kda_tp_size=2 in DP=4）：合并为 2 个全局 KDA 池，分别覆盖 [0,2) 与 [2,4)，并验证组内跨 DP 前缀快照共享。
    std::vector<WorkerSpec> sub_specs;
    for (std::size_t r = 0; r < 4; ++r) {
        sub_specs.push_back(WorkerSpec{
            .rank = r,
            .page_size = 4,
            .groups = {{.kind = CacheGroupKind::LinearState, .checkpoint_interval = 4}},
            .pools = {{0, 20 + r, {0}, PoolTier::DeviceHBM, false, kKdaBytes, 2}},
        });
    }
    const ParallelTopology sub_topo({.tp_size = 1, .dp_size = 4, .ep_size = 4, .kda_tp_size = 2});
    const auto sub_built = KVPoolBuilder::build(sub_topo, "kda-sub2", sub_specs);
    CHECK(sub_built.kv_layout.pool_sizes == (std::vector<std::size_t>{20, 22}));
    CHECK(sub_built.kv_layout.pool_metas[0].domain_id == 0 && sub_built.kv_layout.pool_metas[0].domain_count == 2);
    CHECK(sub_built.kv_layout.pool_metas[1].domain_id == 2 && sub_built.kv_layout.pool_metas[1].domain_count == 2);

    // 跨 DP 共享池前缀快照复用：DP0 在 pool 0 写入快照后，同组 DP1 直接命中，异组 DP2 不命中。
    KVManager kda_kv(sub_built.kv_layout);
    const std::array<std::int32_t, 8> tok{10, 11, 12, 13, 14, 15, 16, 17};
    const std::array<PoolId, 1> grp0{0};
    const std::array<PoolId, 1> grp1{1};
    (void)kda_kv.exchange(std::array{KVManager::Request{"req-dp0", tok, {}, grp0}});
    CHECK(kda_kv.prepare(std::array{KVManager::StepRequest{"req-dp0", 0, 8}}, grp0).admitted == 1);
    kda_kv.confirm("req-dp0", tok, true);
    (void)kda_kv.exchange({}, {}, std::array<std::string, 1>{"req-dp0"});
    const auto hits = kda_kv.prefix_hits_by_pools(tok, std::array<std::span<const PoolId>, 2>{grp0, grp1});
    CHECK(hits == (std::vector<std::size_t>{8, 0}));
    // DP1 与 DP0 并发命中同一快照槽：两者获得共享只读 restore_from + 互异独占 working_slot。
    (void)kda_kv.exchange(std::array{
        KVManager::Request{"req-a", tok, {}, grp0},
        KVManager::Request{"req-b", tok, {}, grp0},
    });
    CHECK(kda_kv.prepare(std::array{KVManager::StepRequest{"req-a", 4, 8}, KVManager::StepRequest{"req-b", 4, 8}}, grp0)
              .admitted == 2);
    const auto* r_a = kda_kv.find_request("req-a");
    const auto* r_b = kda_kv.find_request("req-b");
    CHECK(r_a != nullptr && r_b != nullptr);
    CHECK(!r_a->groups[0].restore_from().empty() && !r_b->groups[0].restore_from().empty() &&
          r_a->groups[0].restore_from()[0] == r_b->groups[0].restore_from()[0]);
    CHECK(r_a->groups[0].slot(0)[0].page_id != r_b->groups[0].slot(0)[0].page_id);
}

void pcp_striped_full_kda_and_swa_layout() {
    const ParallelTopology topo({.tp_size = 1, .pp_size = 1, .cp_size = 8, .dp_size = 1, .ep_size = 8});
    CHECK(topo.world_size() == 8 && topo.resolved_kda_tp_size() == 8 && topo.lockstep_group_size() == 8);
    CHECK(topo.ep_group_of(0) == (std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7}));
    CHECK(topo.ep_group_of(5) == (std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7}));

    const std::vector<CacheGroupSpec> groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 16},
        {.kind = CacheGroupKind::Swa, .window_tokens = 32},
    };
    std::vector<WorkerSpec> specs;
    for (std::size_t r = 0; r < 8; ++r) {
        specs.push_back(WorkerSpec{
            .rank = r,
            .page_size = 16,
            .groups = groups,
            .pools = {
                {0, 100 + r, {0}, PoolTier::DeviceHBM, true, 4096, 1},
                {1, 64 + r, {1}, PoolTier::DeviceHBM, false, 8192, 8},
                {2, 32 + r, {2}, PoolTier::DeviceHBM, false, 2048, 1},
            },
        });
    }
    const auto built = KVPoolBuilder::build(topo, "pcp-k31p", specs);
    // Group 0 (Full) 8 个有序条带 HBM 池，Group 1 (KDA) 1 个全局池 (shard_size=8)，Group 2 (SWA) 1 个共享池。
    CHECK(built.kv_layout.group_striped == (std::vector<bool>{true, false, false}));
    CHECK(built.kv_layout.group_pools[0].size() == 8);
    CHECK(built.kv_layout.group_pools[1].size() == 1);
    CHECK(built.kv_layout.group_pools[2].size() == 1);
    CHECK(built.kv_layout.pool_sizes.size() == 10);
    for (const PoolId p : built.kv_layout.group_pools[0]) CHECK(built.kv_layout.pool_sizes[p] == 100);
    const PoolId kda_p = built.kv_layout.group_pools[1][0];
    const PoolId swa_p = built.kv_layout.group_pools[2][0];
    CHECK(built.kv_layout.pool_sizes[kda_p] == 64 && built.kv_layout.pool_metas[kda_p].shard_size == 8);
    CHECK(built.kv_layout.pool_sizes[swa_p] == 32 && built.kv_layout.pool_metas[swa_p].shard_size == 1);

    for (std::size_t cp = 0; cp < 8; ++cp) {
        CHECK(built.bindings.by_rank[cp].size() == 3);
        CHECK(built.bindings.by_rank[cp][0].striped);
        CHECK(built.bindings.by_rank[cp][0].global_pool_id == built.kv_layout.group_pools[0][cp]);
        CHECK(!built.bindings.by_rank[cp][1].striped && built.bindings.by_rank[cp][1].global_pool_id == kda_p);
        CHECK(!built.bindings.by_rank[cp][2].striped && built.bindings.by_rank[cp][2].global_pool_id == swa_p);
    }

    // 分块 Prefill [0, 80) -> [80, 160) 发布 80 与 160 两处 KDA 快照，验证单页（5 页条带）与全长前缀命中。
    KVManager kv(built.kv_layout);
    std::vector<std::int32_t> tok(160);
    for (std::size_t i = 0; i < tok.size(); ++i) tok[i] = static_cast<std::int32_t>(i + 1);
    (void)kv.exchange(std::array{KVManager::Request{"r1", tok}});
    CHECK(kv.prepare(std::array{KVManager::StepRequest{.request_id = "r1", .begin = 0, .end = 80, .is_prefill = true}})
              .admitted == 1);
    kv.confirm("r1", std::span<const std::int32_t>(tok).first(80), false);
    CHECK(
        kv.prepare(std::array{KVManager::StepRequest{.request_id = "r1", .begin = 80, .end = 160, .is_prefill = true}})
            .admitted == 1);
    kv.confirm("r1", tok, true);
    (void)kv.exchange({}, {}, std::array<std::string, 1>{"r1"});
    // 新请求前 80 tokens（5 页条带分布在 cp 0..4）应精确命中 80 tokens；前 160 tokens 命中 160 tokens。
    std::vector<std::int32_t> q80(tok.begin(), tok.begin() + 80);
    q80.push_back(99999);
    CHECK(kv.exchange(std::array{KVManager::Request{"r2", q80}}).grants[0].matched_tokens == 80);
    std::vector<std::int32_t> q160(tok.begin(), tok.end());
    q160.push_back(88888);
    CHECK(kv.exchange(std::array{KVManager::Request{"r3", q160}}).grants[0].matched_tokens == 160);
}

// 9. 验证 HiSparse HostDRAM 主池按 DP 域私有 NUMA 建池、page_offset=1 共享段尺寸、is_primary 绑定及零升迁前缀复用。
void hisparse_host_primary_per_dp_numa_and_prefix_reuse() {
    const ParallelTopology topo({.tp_size = 1, .pp_size = 1, .dp_size = 2, .ep_size = 2, .kda_tp_size = 2});
    const std::vector<CacheGroupSpec> groups{
        {.kind = CacheGroupKind::Full},                             // G0: MLA_KV (HostDRAM primary)
        {.kind = CacheGroupKind::Full},                             // G1: INDEXER_K (DeviceHBM)
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 16},  // G2: KDA (global HBM)
        {.kind = CacheGroupKind::Swa, .window_tokens = 32},         // G3: DSpark SWA (DeviceHBM)
    };
    const std::size_t kMlaBpb = 36864;
    const std::size_t kIdxBpb = 4352;
    const std::vector<WorkerSpec> specs{
        WorkerSpec{
            .rank = 0,
            .page_size = 16,
            .groups = groups,
            .pools = {
                {0, 200, {0}, PoolTier::HostDRAM, true, kMlaBpb, 1},
                {1, 180, {1}, PoolTier::DeviceHBM, true, kIdxBpb, 1},
                {2, 64, {2}, PoolTier::DeviceHBM, false, 8192, 2},
                {3, 32, {3}, PoolTier::DeviceHBM, false, 2048, 1},
            },
            .numa_node = 0,
        },
        WorkerSpec{
            .rank = 1,
            .page_size = 16,
            .groups = groups,
            .pools = {
                {0, 220, {0}, PoolTier::HostDRAM, true, kMlaBpb, 1},
                {1, 180, {1}, PoolTier::DeviceHBM, true, kIdxBpb, 1},
                {2, 64, {2}, PoolTier::DeviceHBM, false, 8192, 2},
                {3, 32, {3}, PoolTier::DeviceHBM, false, 2048, 1},
            },
            .numa_node = 1,
        },
    };

    const auto built = KVPoolBuilder::build(topo, "hisparse-dp2", specs);
    // G0 (MLA_KV HostDRAM 主池) 按 DP 拆分为 2 个域私有 HostDRAM 池，不合并为整机单共享池！
    CHECK(built.kv_layout.group_pools[0].size() == 2);
    const PoolId mla_dp0 = built.kv_layout.group_pools[0][0];
    const PoolId mla_dp1 = built.kv_layout.group_pools[0][1];
    CHECK(mla_dp0 != mla_dp1);
    CHECK(built.kv_layout.pool_metas[mla_dp0].tier == PoolTier::HostDRAM);
    CHECK(built.kv_layout.pool_metas[mla_dp0].domain_id == 0 && built.kv_layout.pool_metas[mla_dp0].domain_count == 1);
    CHECK(built.kv_layout.pool_metas[mla_dp1].domain_id == 1 && built.kv_layout.pool_metas[mla_dp1].domain_count == 1);
    CHECK(built.kv_layout.pool_sizes[mla_dp0] == 200 && built.kv_layout.pool_sizes[mla_dp1] == 220);

    // 共享内存段为每 DP 独立，携带对应 GPU NUMA 节点，且按 (num_blocks + 1) * bytes_per_block 预留 0 号 sink！
    CHECK(built.shared_regions.size() == 2);
    CHECK(built.shared_regions[0].num_bytes == (200 + 1) * kMlaBpb && built.shared_regions[0].numa_node == 0);
    CHECK(built.shared_regions[1].num_bytes == (220 + 1) * kMlaBpb && built.shared_regions[1].numa_node == 1);

    // 绑定标记 is_primary == true，使 KvDeltaPlanner 向 Worker 下发 HostDRAM PageId 增量。
    CHECK(built.bindings.by_rank[0][0].tier == PoolTier::HostDRAM && built.bindings.by_rank[0][0].is_primary);
    CHECK(built.bindings.by_rank[1][0].tier == PoolTier::HostDRAM && built.bindings.by_rank[1][0].is_primary);

    // KVManager 分配、前缀命中与零升迁端到端验证。
    KVManager kv(built.kv_layout);
    const std::vector<PoolId> dp1_targets{mla_dp1, built.kv_layout.group_pools[1][1],
                                          built.kv_layout.group_pools[2][0], built.kv_layout.group_pools[3][1]};
    std::vector<std::int32_t> tok(32);
    for (std::size_t i = 0; i < tok.size(); ++i) tok[i] = static_cast<std::int32_t>(i + 1);
    (void)kv.exchange(std::array{KVManager::Request{.request_id = "r1", .token_ids = tok, .allowed_pools = dp1_targets}});
    std::vector<std::shared_ptr<const MigrationLease>> migs;
    CHECK(kv.prepare(std::array{KVManager::StepRequest{.request_id = "r1", .begin = 0, .end = 32, .is_prefill = true}},
                     dp1_targets, &migs)
              .admitted == 1);
    CHECK(migs.empty());
    kv.confirm("r1", tok, true);
    (void)kv.exchange({}, {}, std::array<std::string, 1>{"r1"});
    CHECK(kv.exchange(std::array{KVManager::Request{.request_id = "r2", .token_ids = tok, .allowed_pools = dp1_targets}})
              .grants[0]
              .matched_tokens == 32);
    CHECK(kv.prepare(std::array{KVManager::StepRequest{.request_id = "r2", .begin = 32, .end = 33, .is_prefill = false}},
                     dp1_targets, &migs)
              .admitted == 1);
    CHECK(migs.empty());
}

}  // namespace

int main() {
    parallel_topology_coordinates_and_groups();
    pure_tp_shares_logical_pools_at_min_capacity();
    pp_with_heterogeneous_hybrid_groups_aligns_shared_groups();
    builder_rejects_invalid_specs();
    multi_dp_topology_and_shared_dram_pool_builder();
    shared_dram_region_planning_tp_shared_and_sharded();
    cross_dp_shard_size_global_pool_and_prefix_reuse();
    pcp_striped_full_kda_and_swa_layout();
    hisparse_host_primary_per_dp_numa_and_prefix_reuse();
    return 0;
}
