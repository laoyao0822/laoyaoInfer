#include "../scheduler/check.h"
#include "engine/block_table/block_table_diff.h"
#include "engine/topology/kv_pool_builder.h"
#include "kv_manager/kv_manager.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <variant>
#include <vector>

using namespace laoyao::infer;

namespace {

// 验证 TP=2 下 Full + SWA + KDA 的首次全量、续步增量（含 SWA 裁剪与 KDA 初态释放）、零增量步及擦除重入。
void tp_incremental_full_swa_kda_deltas_and_erase() {
    const ParallelTopology topo({.tp_size = 2, .pp_size = 1});
    const std::vector<CacheGroupSpec> groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::Swa, .window_tokens = 4},
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 4},
    };
    const std::vector<WorkerSpec> specs{
        {0, 4, groups, {{0, 12, {0}}, {1, 12, {1}}, {2, 8, {2}}}},
        {1, 4, groups, {{0, 12, {0}}, {1, 12, {1}}, {2, 8, {2}}}},
    };
    const auto built = KVPoolBuilder::build(topo, "hybrid-tp", specs);
    KVManager kv(built.kv_layout);
    BlockTableDiff diff(built.bindings);

    // 预热前缀 [1, 2, 3, 4]：通过 exchange + Completion 发布全部 3 组（含 KDA 位置 4 的只读快照）。
    const std::vector<std::int32_t> prefix{1, 2, 3, 4};
    const std::array<PendingKV::Target, 3> seed_targets{{{0, 4, {}}, {1, 4, {}}, {2, 4, {}}}};
    const auto seed_batch = kv.exchange(std::array{KVManager::Request{"seed", prefix, seed_targets}});
    CHECK(kv.prepare("seed", 4));
    const auto* seed_kv = kv.find_request("seed");
    const auto full_p0 = seed_kv->groups[0].slot(0)[0];
    const auto swa_p0 = seed_kv->groups[1].slot(0)[0];
    const auto kda_snap = seed_kv->groups[2].slot(0)[0];
    const std::array<KVManager::Completion, 3> comps{{
        {seed_batch.grants[0].pending, 0, {full_p0}},
        {seed_batch.grants[0].pending, 1, {swa_p0}},
        {seed_batch.grants[0].pending, 2, {kda_snap}},
    }};
    (void)kv.exchange({}, comps, std::array<std::string, 1>{"seed"});

    // 请求 A 命中前缀 4，新算 [4, 8)。
    const std::vector<std::int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const auto admit = kv.exchange(std::array{KVManager::Request{"A", prompt}});
    CHECK(admit.grants[0].matched_tokens == 4 && kv.prepare("A", 8));
    const auto* a_kv = kv.find_request("A");

    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(!diff.is_tracked(r, "A"));
        const auto deltas = diff.diff(r, "A", *a_kv);
        CHECK(diff.is_tracked(r, "A") && diff.tracked_request_count(r) == 1);
        CHECK(deltas.size() == 3);

        // Full 首次全量 2 页。
        CHECK(deltas[0].local_group_id == 0 && deltas[0].local_pool_id == 0);
        const auto& full_d = std::get<FullSlotDelta>(deltas[0].payload);
        CHECK(full_d.appended_pages == (std::vector<PageId>{full_p0.page_id, a_kv->groups[0].slot(1)[0].page_id}));

        // SWA 首次全量 2 页 (slot_base = 0)。
        CHECK(deltas[1].local_group_id == 1 && deltas[1].local_pool_id == 1);
        const auto& swa_d = std::get<SwaSlotDelta>(deltas[1].payload);
        CHECK(swa_d.slot_base == 0 && swa_d.appended_pages.size() == 2);

        // KDA 首次分配独占工作槽 + 绑定只读快照。
        CHECK(deltas[2].local_group_id == 2 && deltas[2].local_pool_id == 2);
        const auto& kda_d = std::get<LinearStateDelta>(deltas[2].payload);
        CHECK(kda_d.working_slot == a_kv->groups[2].slot(0)[0].page_id &&
              kda_d.restore_from == kda_snap.page_id && !kda_d.clear_restore_from);
    }

    // 确认 [0, 8)：SWA 裁剪页 0 (slot_base 0 -> 1)，KDA 释放只读快照 restore_from。
    kv.confirm("A", std::span(prompt).first(8));
    CHECK(kv.prepare("A", 10));
    for (std::size_t r = 0; r < 2; ++r) {
        const auto deltas = diff.diff(r, "A", *a_kv);
        CHECK(deltas.size() == 3);

        const auto& full_d = std::get<FullSlotDelta>(deltas[0].payload);
        CHECK(full_d.appended_pages == (std::vector<PageId>{a_kv->groups[0].slot(2)[0].page_id}));

        const auto& swa_d = std::get<SwaSlotDelta>(deltas[1].payload);
        CHECK(swa_d.slot_base == 1 && swa_d.appended_pages == (std::vector<PageId>{a_kv->groups[1].slot(2)[0].page_id}));

        const auto& kda_d = std::get<LinearStateDelta>(deltas[2].payload);
        CHECK(!kda_d.working_slot && !kda_d.restore_from && kda_d.clear_restore_from);
    }

    // 留在同一尾页内推进（[10, 11) 仍在页 2）：0 块表增量！
    kv.confirm("A", prompt);
    CHECK(kv.prepare("A", 11));
    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(diff.diff(r, "A", *a_kv).empty());
    }

    // 擦除游标后，同名请求再次 diff 重新走首次全量。
    const std::array<std::string, 1> finished{"A"};
    diff.erase(finished);
    for (std::size_t r = 0; r < 2; ++r) {
        CHECK(!diff.is_tracked(r, "A") && diff.tracked_request_count(r) == 0);
        const auto fresh = diff.diff(r, "A", *a_kv);
        CHECK(fresh.size() == 3);
        CHECK(std::get<FullSlotDelta>(fresh[0].payload).appended_pages.size() == 3);
    }
}

// 验证 PP=2 × TP=2 下各 stage 只提取本 stage 绑定的本地池与本地组页号。
void pp_extracts_only_stage_local_pools() {
    const ParallelTopology topo({.tp_size = 2, .pp_size = 2});
    const std::vector<CacheGroupSpec> stage0_groups{{.kind = CacheGroupKind::Full}};
    const std::vector<CacheGroupSpec> stage1_groups{
        {.kind = CacheGroupKind::Full},
        {.kind = CacheGroupKind::LinearState, .checkpoint_interval = 4},
    };
    const std::vector<WorkerSpec> specs{
        {0, 4, stage0_groups, {{0, 10, {0}}}},
        {1, 4, stage0_groups, {{0, 10, {0}}}},
        {2, 4, stage1_groups, {{0, 10, {0}}, {1, 6, {1}}}},
        {3, 4, stage1_groups, {{0, 10, {0}}, {1, 6, {1}}}},
    };
    const auto built = KVPoolBuilder::build(topo, "pp-diff", specs);
    KVManager kv(built.kv_layout);
    BlockTableDiff diff(built.bindings);

    const std::vector<std::int32_t> prompt{11, 12, 13, 14};
    (void)kv.exchange(std::array{KVManager::Request{"R1", prompt}});
    CHECK(kv.prepare("R1", 4));
    const auto* r1_kv = kv.find_request("R1");

    // Stage 0 (ranks 0,1): 仅拿到 Full (global_pool=0 -> local_pool=0)。
    for (std::size_t r : {0, 1}) {
        const auto deltas = diff.diff(r, "R1", *r1_kv);
        CHECK(deltas.size() == 1 && deltas[0].local_group_id == 0 && deltas[0].local_pool_id == 0);
        CHECK(std::get<FullSlotDelta>(deltas[0].payload).appended_pages ==
              (std::vector<PageId>{r1_kv->groups[0].slot(0)[0].page_id}));
    }
    // Stage 1 (ranks 2,3): 拿到 Full (global_pool=1 -> local_pool=0) + KDA (global_pool=2 -> local_pool=1)。
    for (std::size_t r : {2, 3}) {
        const auto deltas = diff.diff(r, "R1", *r1_kv);
        CHECK(deltas.size() == 2);
        CHECK(deltas[0].local_group_id == 0 && deltas[0].local_pool_id == 0 &&
              std::get<FullSlotDelta>(deltas[0].payload).appended_pages ==
                  (std::vector<PageId>{r1_kv->groups[0].slot(0)[1].page_id}));
        CHECK(deltas[1].local_group_id == 1 && deltas[1].local_pool_id == 1 &&
              std::get<LinearStateDelta>(deltas[1].payload).working_slot == r1_kv->groups[1].slot(0)[0].page_id);
    }

    // 越界 rank 应抛 std::out_of_range。
    bool threw = false;
    try {
        (void)diff.diff(4, "R1", *r1_kv);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace

int main() {
    tp_incremental_full_swa_kda_deltas_and_erase();
    pp_extracts_only_stage_local_pools();
    return 0;
}
