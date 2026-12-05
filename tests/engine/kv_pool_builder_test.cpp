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
    CHECK(kv.prepare("req", 8));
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
}

}  // namespace

int main() {
    parallel_topology_coordinates_and_groups();
    pure_tp_shares_logical_pools_at_min_capacity();
    pp_with_heterogeneous_hybrid_groups_aligns_shared_groups();
    builder_rejects_invalid_specs();
    return 0;
}
