#include "kv_manager/components/cache_group.h"

#include <type_traits>

namespace laoyao::infer {

PrefixApplyResult GroupKV::apply_prefix(std::size_t end, std::span<const PhysicalPage> pages, std::size_t page_size) {
    return std::visit([&](auto& state) { return state.apply_prefix(end, pages, page_size); }, state_);
}

std::vector<std::size_t> GroupKV::missing_slot_indices(std::size_t confirmed_tokens, std::size_t target_tokens,
                                                       std::size_t page_size) const {
    return std::visit(
        [&](const auto& state) { return state.missing_slot_indices(confirmed_tokens, target_tokens, page_size); },
        state_);
}

std::size_t GroupKV::missing_slots(std::size_t confirmed_tokens, std::size_t target_tokens,
                                   std::size_t page_size) const {
    return std::visit([&](const auto& state) { return state.missing_slots(confirmed_tokens, target_tokens, page_size); },
                      state_);
}

void GroupKV::fill_missing(std::size_t confirmed_tokens, std::size_t target_tokens, std::size_t page_size,
                           std::span<SlotPages> allocated) {
    std::visit([&](auto& state) { state.fill_missing(confirmed_tokens, target_tokens, page_size, allocated); }, state_);
}

SlotPages GroupKV::trim(std::size_t confirmed_tokens, std::size_t page_size) {
    return std::visit([&](auto& state) { return state.trim(confirmed_tokens, page_size); }, state_);
}

SlotPages GroupKV::take_all_pages() {
    return std::visit([](auto& state) { return state.take_all_pages(); }, state_);
}

std::size_t GroupKV::slot_base() const {
    return std::visit([](const auto& state) { return state.slot_base(); }, state_);
}

std::size_t GroupKV::slot_count() const {
    return std::visit([](const auto& state) { return state.slot_count(); }, state_);
}

std::span<const PhysicalPage> GroupKV::slot(std::size_t logical_idx) const {
    return std::visit([logical_idx](const auto& state) { return state.slot(logical_idx); }, state_);
}

std::span<const PhysicalPage> GroupKV::restore_from() const {
    return std::visit([](const auto& state) { return state.restore_from(); }, state_);
}

std::size_t GroupKV::restore_end() const {
    return std::visit([](const auto& state) { return state.restore_end(); }, state_);
}

SlotPages GroupKV::replace_slot(std::size_t logical_idx, SlotPages new_pages) {
    return std::visit([logical_idx, &new_pages](auto& state) {
        return state.replace_slot(logical_idx, std::move(new_pages));
    }, state_);
}

SlotPages GroupKV::install_slot(std::size_t logical_idx, SlotPages new_pages) {
    return std::visit([logical_idx, &new_pages](auto& state) {
        return state.install_slot(logical_idx, std::move(new_pages));
    }, state_);
}

SlotPages GroupKV::replace_restore_from(SlotPages new_pages) {
    return std::visit([&new_pages](auto& state) { return state.replace_restore_from(std::move(new_pages)); }, state_);
}

StepExtraPlan GroupKV::plan_step_extra(std::size_t begin, std::size_t end, std::size_t page_size,
                                       bool is_prefill) const {
    return std::visit([begin, end, page_size, is_prefill](const auto& state) {
        return state.plan_step_extra(begin, end, page_size, is_prefill);
    }, state_);
}

void GroupKV::commit_step_extra(std::size_t begin, std::size_t end, const StepExtraPlan& plan, SlotPages allocated) {
    std::visit([begin, end, &plan, &allocated](auto& state) {
        state.commit_step_extra(begin, end, plan, std::move(allocated));
    }, state_);
}

StepExport GroupKV::step_export(std::size_t begin, std::size_t end) const {
    return std::visit([begin, end](const auto& state) { return state.step_export(begin, end); }, state_);
}

std::vector<ConfirmedSnapshot> GroupKV::take_confirmed_snapshots(std::size_t prev_confirmed,
                                                                 std::size_t confirmed_tokens, std::size_t page_size,
                                                                 bool is_terminal) {
    return std::visit([prev_confirmed, confirmed_tokens, page_size, is_terminal](auto& state) {
        return state.take_confirmed_snapshots(prev_confirmed, confirmed_tokens, page_size, is_terminal);
    }, state_);
}

std::size_t GroupKV::decode_prepared_until(std::size_t confirmed_tokens, std::size_t page_size) const {
    return std::visit([confirmed_tokens, page_size](const auto& state) {
        return state.decode_prepared_until(confirmed_tokens, page_size);
    }, state_);
}

std::size_t GroupKV::decode_confirm_at(std::size_t confirmed_tokens, std::size_t page_size) const {
    return std::visit([confirmed_tokens, page_size](const auto& state) {
        return state.decode_confirm_at(confirmed_tokens, page_size);
    }, state_);
}

bool GroupKV::has_pending_step_export() const {
    return std::visit([](const auto& state) { return state.has_pending_step_export(); }, state_);
}

// 创建要求整个历史前缀连续就绪的缓存组。
CacheGroup CacheGroup::full() { return CacheGroup{detail::FullGroup{}}; }

// 按窗口长度创建 SWA 组。
CacheGroup CacheGroup::swa(std::size_t window_tokens, std::size_t extra_query_tokens) {
    return CacheGroup{detail::SwaGroup{window_tokens, extra_query_tokens}};
}

// KDA 使用固定间隔的线性状态快照。
CacheGroup CacheGroup::kda(std::size_t checkpoint_interval, DecodeSnapshotMode decode_mode, std::size_t export_align,
                           bool use_mtp_decode) {
    return CacheGroup{detail::LinearStateGroup{checkpoint_interval, decode_mode, export_align, use_mtp_decode}};
}

void CacheGroup::configure_runtime(std::size_t checkpoint_interval, DecodeSnapshotMode decode_mode,
                                   std::size_t export_align, std::size_t page_size,
                                   std::size_t swa_extra_query_tokens, bool use_mtp_decode) {
    std::visit(
        [=](auto& rule) {
            rule.configure_runtime(checkpoint_interval, decode_mode, export_align, page_size, swa_extra_query_tokens,
                                   use_mtp_decode);
        },
        rule_);
}

// 由本组的规则判断能否发布到指定页末。
bool CacheGroup::can_publish(std::size_t end) const {
    return std::visit([end](const auto& rule) { return rule.can_publish(end); }, rule_);
}

// 由本组的规则计算恢复当前页末所需的连续槽位数。
std::size_t CacheGroup::required_pages(std::size_t prefix_pages, std::size_t page_size) const {
    return std::visit([prefix_pages, page_size](const auto& rule) {
        return rule.required_pages(prefix_pages, page_size);
    }, rule_);
}

// 由本组的规则判断槽位当前是否具备淘汰资格。
bool CacheGroup::can_evict(std::size_t pins, std::size_t children) const {
    return std::visit([pins, children](const auto& rule) { return rule.can_evict(pins, children); }, rule_);
}

// 按组类型创建单条请求的槽位账本。
GroupKV CacheGroup::make_request_kv() const {
    return std::visit(
        [](const auto& rule) -> GroupKV {
            using T = std::decay_t<decltype(rule)>;
            if constexpr (std::is_same_v<T, detail::FullGroup>) {
                return GroupKV{detail::FullRequestKV{}};
            } else if constexpr (std::is_same_v<T, detail::SwaGroup>) {
                return GroupKV{detail::SwaRequestKV{rule.window_tokens(), rule.extra_query_tokens()}};
            } else {
                static_assert(std::is_same_v<T, detail::LinearStateGroup>);
                return GroupKV{detail::LinearStateRequestKV{rule.checkpoint_interval(), rule.decode_snapshot_mode(),
                                                            rule.export_align(), rule.use_mtp_decode()}};
            }
        },
        rule_);
}

}  // namespace laoyao::infer
