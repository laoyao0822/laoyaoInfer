#include "../scheduler/check.h"
#include "kv_manager/request_kv.h"

#include <array>
#include <stdexcept>
#include <vector>

using namespace laoyao::infer;

namespace {

SlotPages make_slot(PoolId pool, PageId page) { return {{pool, page}}; }

void full_group_prefix_tail_delta_and_release() {
    auto group = CacheGroup::full().make_request_kv();
    constexpr std::size_t page_size = 4;

    // 非整页或空物理页直接忽略。
    CHECK(!group.apply_prefix(0, make_slot(0, 1), page_size).retained);
    CHECK(!group.apply_prefix(3, make_slot(0, 1), page_size).retained);
    CHECK(!group.apply_prefix(4, {}, page_size).retained);

    // 乱序/稀疏前缀绑定：先页 2 再页 0，页 1 留空洞。
    const SlotPages p2{{0, 20}, {1, 21}};
    const SlotPages p0{{0, 10}, {1, 11}};
    CHECK(group.apply_prefix(12, p2, page_size) == PrefixApplyResult{.retained = true});
    CHECK(group.apply_prefix(4, p0, page_size) == PrefixApplyResult{.retained = true});
    // 重复绑定同一槽幂等忽略，不覆盖原物理页。
    CHECK(!group.apply_prefix(4, make_slot(0, 99), page_size).retained);
    CHECK(group.slot_base() == 0 && group.slot_count() == 3);
    CHECK(std::ranges::equal(group.slot(0), p0));
    CHECK(group.slot(1).empty());
    CHECK(std::ranges::equal(group.slot(2), p2));

    // target = 14 需 4 页（含尾页 3），当前缺页 1 和页 3。
    CHECK(group.missing_slots(0, 14, page_size) == 2);

    // 数量不匹配或含空物理页时抛异常且不破坏原账本。
    std::vector<SlotPages> wrong_count{make_slot(0, 30)};
    try {
        group.fill_missing(0, 14, page_size, wrong_count);
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    std::vector<SlotPages> with_empty{make_slot(0, 30), {}};
    try {
        group.fill_missing(0, 14, page_size, with_empty);
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    CHECK(group.slot_count() == 3 && group.slot(1).empty());

    const SlotPages p1{{0, 30}, {1, 31}};
    const SlotPages p3{{0, 40}, {1, 41}};
    std::vector<SlotPages> alloc{p1, p3};
    group.fill_missing(0, 14, page_size, alloc);
    CHECK(group.slot_count() == 4);
    CHECK(std::ranges::equal(group.slot(1), p1));
    CHECK(std::ranges::equal(group.slot(3), p3));
    // 在同一尾页内推进到 16 不缺页；Full 组永不裁剪。
    CHECK(group.missing_slots(14, 16, page_size) == 0);
    CHECK(group.trim(16, page_size).empty());

    const auto delta = group.take_delta();
    CHECK(!delta.trimmed_before && delta.restore_from.empty());
    CHECK(delta.added == (std::vector<SlotBinding>{{2, p2}, {0, p0}, {1, p1}, {3, p3}}));
    CHECK(group.take_delta().empty());

    const auto released = group.take_all_pages();
    CHECK(released.size() == 8);
    CHECK(group.slot_count() == 0 && group.take_all_pages().empty());
}

void swa_group_window_prefix_pipeline_trim_and_late_drop() {
    constexpr std::size_t page_size = 4;

    // 1. 高偏移乱序前缀命中（window = 8，命中 [8, 16) 即页 2、3）。
    auto swa = CacheGroup::swa(8).make_request_kv();
    const SlotPages p2 = make_slot(0, 2);
    const SlotPages p3 = make_slot(0, 3);
    CHECK(swa.apply_prefix(16, p3, page_size).retained);
    CHECK(swa.apply_prefix(12, p2, page_size).retained);
    CHECK(swa.slot_base() == 2 && swa.slot_count() == 2);
    CHECK(std::ranges::equal(swa.slot(2), p2) && std::ranges::equal(swa.slot(3), p3));

    // 确认到 16：窗口下界推进到 2，不弹出页 2、3，增量带 trimmed_before = 2。
    CHECK(swa.trim(16, page_size).empty());
    const auto d0 = swa.take_delta();
    CHECK(d0.trimmed_before == std::optional<std::size_t>{2});
    CHECK(d0.added == (std::vector<SlotBinding>{{3, p3}, {2, p2}}));

    // 迟到的过期前缀（页 1 < trimmed_before = 2）直接忽略，不复活旧页。
    CHECK(!swa.apply_prefix(8, make_slot(0, 1), page_size).retained);
    CHECK(swa.slot(1).empty() && swa.slot_base() == 2);

    // 流水线两步并发：第 1 步扩到 20（页 4），未确认前第 2 步扩到 21（页 5），页 2 仍保活。
    CHECK(swa.missing_slots(16, 20, page_size) == 1);
    std::vector<SlotPages> alloc4{make_slot(0, 4)};
    swa.fill_missing(16, 20, page_size, alloc4);
    CHECK(swa.missing_slots(16, 21, page_size) == 1);
    std::vector<SlotPages> alloc5{make_slot(0, 5)};
    swa.fill_missing(16, 21, page_size, alloc5);
    CHECK(swa.slot_base() == 2 && swa.slot_count() == 4);
    CHECK(!swa.take_delta().trimmed_before);

    // 第 1 步确认到 20 后，页 2 滑出窗口 [12, 20) 被裁剪归还。
    const auto freed = swa.trim(20, page_size);
    CHECK(freed == p2);
    CHECK(swa.slot_base() == 3 && swa.slot_count() == 3 && swa.slot(2).empty());
    const auto d_trim = swa.take_delta();
    CHECK(d_trim.added.empty() && d_trim.trimmed_before == std::optional<std::size_t>{3});

    // 2. 非整页窗口（window = 6）与裁剪同步过滤未发送增量。
    auto swa_unaligned = CacheGroup::swa(6).make_request_kv();
    std::vector<SlotPages> init{make_slot(0, 10), make_slot(0, 11), make_slot(0, 12)};
    swa_unaligned.fill_missing(0, 10, page_size, init);
    CHECK(swa_unaligned.trim(8, page_size).empty());  // (8 - 6) / 4 = 0，尚不能裁剪页 0。
    // 未调用 take_delta 前就确认到 10，(10 - 6) / 4 = 1 弹出页 0，同时从待发增量中剔除页 0。
    CHECK(swa_unaligned.trim(10, page_size) == make_slot(0, 10));
    const auto filtered = swa_unaligned.take_delta();
    CHECK(filtered.trimmed_before == std::optional<std::size_t>{1});
    CHECK(filtered.added == (std::vector<SlotBinding>{{1, make_slot(0, 11)}, {2, make_slot(0, 12)}}));

    // 3. 大跨度跳窗清空全部旧页后继续分配。
    CHECK(swa_unaligned.trim(40, page_size) == (SlotPages{{0, 11}, {0, 12}}));
    CHECK(swa_unaligned.slot_count() == 0 && swa_unaligned.slot_base() == 8);
    CHECK(swa_unaligned.missing_slots(40, 42, page_size) == 3);  // 页 8、9、10。
    std::vector<SlotPages> jumped{make_slot(0, 80), make_slot(0, 81), make_slot(0, 82)};
    swa_unaligned.fill_missing(40, 42, page_size, jumped);
    CHECK(swa_unaligned.slot_base() == 8 && swa_unaligned.slot_count() == 3);
    CHECK(swa_unaligned.take_all_pages() == (SlotPages{{0, 80}, {0, 81}, {0, 82}}));
    CHECK(swa_unaligned.slot_count() == 0);
}

void linear_state_group_zero_copy_restore_replace_and_trim() {
    constexpr std::size_t page_size = 4;

    // 1. 冷启动：无论序列多长，只需 1 份可写槽。
    auto cold = CacheGroup::kda(8).make_request_kv();
    CHECK(cold.missing_slots(0, 0, page_size) == 0);
    CHECK(cold.missing_slots(0, 1, page_size) == 1);
    std::vector<SlotPages> work_alloc{make_slot(2, 1)};
    cold.fill_missing(0, 1, page_size, work_alloc);
    CHECK(cold.missing_slots(0, 10000, page_size) == 0);
    CHECK(cold.slot_count() == 1 && std::ranges::equal(cold.slot(0), make_slot(2, 1)));
    CHECK(cold.slot(1).empty() && cold.restore_from().empty());

    // 2. 命中只读快照：不占可写槽，支持刷新更长前缀并归还旧快照。
    auto kda = CacheGroup::kda(8).make_request_kv();
    const SlotPages snap8 = make_slot(2, 8);
    const SlotPages snap16 = make_slot(2, 16);
    CHECK(kda.apply_prefix(8, snap8, page_size) == PrefixApplyResult{.retained = true});
    CHECK(!kda.apply_prefix(8, snap8, page_size).retained);               // 相同快照幂等。
    CHECK(!kda.apply_prefix(4, make_slot(2, 4), page_size).retained);     // 更旧快照忽略。
    CHECK(kda.apply_prefix(16, snap16, page_size) == (PrefixApplyResult{.retained = true, .replaced = snap8}));
    CHECK(std::ranges::equal(kda.restore_from(), snap16));
    // 可写工作槽仍缺 1 份，供首步直接以 restore_from 为初态输入并写出到可写槽。
    CHECK(kda.missing_slots(16, 18, page_size) == 1);
    const SlotPages writable = make_slot(2, 99);
    std::vector<SlotPages> writable_alloc{writable};
    kda.fill_missing(16, 18, page_size, writable_alloc);

    const auto d0 = kda.take_delta();
    CHECK(d0.added == (std::vector<SlotBinding>{{0, writable}}));
    CHECK(d0.restore_from == snap16 && !d0.trimmed_before);
    CHECK(kda.take_delta().empty());

    // 确认进度仍在快照位置（16）时不提前释放 restore_from；跨过（17）后归还。
    CHECK(kda.trim(16, page_size).empty());
    CHECK(std::ranges::equal(kda.restore_from(), snap16));
    CHECK(kda.trim(17, page_size) == snap16);
    CHECK(kda.restore_from().empty() && std::ranges::equal(kda.slot(0), writable));
    // 迟到的旧快照（<= 已确认进度 17）必须被拦截，不得覆盖已推进的状态；更新的快照（20 > 17）可正常接收。
    CHECK(!kda.apply_prefix(8, snap8, page_size).retained);
    CHECK(!kda.apply_prefix(16, snap16, page_size).retained);
    CHECK(kda.restore_from().empty());
    const SlotPages snap20 = make_slot(2, 20);
    CHECK(kda.apply_prefix(20, snap20, page_size).retained);
    CHECK(std::ranges::equal(kda.restore_from(), snap20));

    // 冷启动已确认到 8 后，同样拒绝 <= 8 的回环快照。
    CHECK(cold.trim(8, page_size).empty());
    CHECK(!cold.apply_prefix(8, snap8, page_size).retained);

    // 3. 未下发前就被 trim 清掉的 restore_from 不得出现在后续增量中；退出时一并交出未消费快照。
    auto kda_release = CacheGroup::kda(8).make_request_kv();
    CHECK(kda_release.apply_prefix(8, snap8, page_size).retained);
    CHECK(kda_release.trim(9, page_size) == snap8);
    CHECK(kda_release.take_delta().empty());

    auto kda_unconsumed = CacheGroup::kda(8).make_request_kv();
    CHECK(kda_unconsumed.apply_prefix(8, snap8, page_size).retained);
    std::vector<SlotPages> w2{writable};
    kda_unconsumed.fill_missing(8, 10, page_size, w2);
    CHECK(kda_unconsumed.take_all_pages() == (SlotPages{{2, 99}, {2, 8}}));
    CHECK(kda_unconsumed.slot_count() == 0 && kda_unconsumed.restore_from().empty() &&
          kda_unconsumed.take_all_pages().empty());
}

void hybrid_request_kv_end_to_end_ledger() {
    constexpr std::size_t page_size = 4;
    const std::array layout{CacheGroup::full(), CacheGroup::swa(8), CacheGroup::kda(8)};
    RequestKV req(BlockHashChain(page_size, "hybrid"), layout);
    CHECK(req.page_size() == page_size && req.groups.size() == 3 && req.confirmed_tokens == 0);

    // 命中 [0, 8)：Full 绑页 0/1，SWA 绑页 0/1，KDA 记录快照 @8。
    const SlotPages f0{{0, 1}, {1, 1}};
    const SlotPages f1{{0, 2}, {1, 2}};
    CHECK(req.groups[0].apply_prefix(4, f0, page_size).retained);
    CHECK(req.groups[0].apply_prefix(8, f1, page_size).retained);
    CHECK(req.groups[1].apply_prefix(4, make_slot(2, 1), page_size).retained);
    CHECK(req.groups[1].apply_prefix(8, make_slot(2, 2), page_size).retained);
    CHECK(req.groups[2].apply_prefix(8, make_slot(3, 1), page_size).retained);
    req.confirmed_tokens = 8;

    // Prefill 尾段到 target = 10：Full/SWA 各缺尾页 2，KDA 缺 1 份可写槽。
    CHECK(req.groups[0].missing_slots(req.confirmed_tokens, 10, page_size) == 1);
    CHECK(req.groups[1].missing_slots(req.confirmed_tokens, 10, page_size) == 1);
    CHECK(req.groups[2].missing_slots(req.confirmed_tokens, 10, page_size) == 1);
    std::vector<SlotPages> f_alloc{{{0, 3}, {1, 3}}};
    std::vector<SlotPages> s_alloc{make_slot(2, 3)};
    std::vector<SlotPages> k_alloc{make_slot(3, 2)};
    req.groups[0].fill_missing(req.confirmed_tokens, 10, page_size, f_alloc);
    req.groups[1].fill_missing(req.confirmed_tokens, 10, page_size, s_alloc);
    req.groups[2].fill_missing(req.confirmed_tokens, 10, page_size, k_alloc);

    const auto step1_deltas = req.take_deltas();
    CHECK(step1_deltas.size() == 3);
    CHECK(step1_deltas[0].added.size() == 3 && step1_deltas[1].added.size() == 3);
    CHECK(step1_deltas[2].added == (std::vector<SlotBinding>{{0, make_slot(3, 2)}}));
    CHECK(step1_deltas[2].restore_from == make_slot(3, 1));

    // 确认到 10：KDA 释放只读初态，SWA 窗口 [2, 10) 仍保留页 0。
    req.confirmed_tokens = 10;
    CHECK(req.groups[0].trim(req.confirmed_tokens, page_size).empty());
    CHECK(req.groups[1].trim(req.confirmed_tokens, page_size).empty());
    CHECK(req.groups[2].trim(req.confirmed_tokens, page_size) == make_slot(3, 1));

    // Decode 到 12（仍在页 2 内）：全组 0 缺口、全组空增量。
    for (const auto& g : req.groups) CHECK(g.missing_slots(req.confirmed_tokens, 12, page_size) == 0);
    for (const auto& d : req.take_deltas()) CHECK(d.empty());

    // 确认到 12：SWA 裁剪页 0。
    req.confirmed_tokens = 12;
    CHECK(req.groups[1].trim(req.confirmed_tokens, page_size) == make_slot(2, 1));
    const auto trim_deltas = req.take_deltas();
    CHECK(trim_deltas[0].empty() && trim_deltas[2].empty());
    CHECK(trim_deltas[1].trimmed_before == std::optional<std::size_t>{1} && trim_deltas[1].added.empty());

    // 退出清场：Full 3 页（6 分片） + SWA 2 页 + KDA 1 槽 = 9 物理页。
    const auto all_pages = req.take_all_pages();
    CHECK(all_pages.size() == 9);
    CHECK(req.take_all_pages().empty());
}

}  // namespace

int main() {
    full_group_prefix_tail_delta_and_release();
    swa_group_window_prefix_pipeline_trim_and_late_drop();
    linear_state_group_zero_copy_restore_replace_and_trim();
    hybrid_request_kv_end_to_end_ledger();
    return 0;
}
