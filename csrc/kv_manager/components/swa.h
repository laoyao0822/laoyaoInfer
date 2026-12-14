#pragma once

#include "kv_manager/components/slot_types.h"

#include <algorithm>
#include <cstddef>
#include <deque>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace laoyao::infer::detail {

class SwaGroup {
public:
    // 窗口长度按 token 计；extra_query_tokens 仅用于备槽上界前瞻（如 MTP Draft query scratch 槽）。
    explicit SwaGroup(std::size_t window_tokens, std::size_t extra_query_tokens = 0)
        : window_tokens_(window_tokens), extra_query_tokens_(extra_query_tokens) {
        if (window_tokens == 0) throw std::invalid_argument("SWA window must be positive");
    }

    static constexpr bool needs_full_prefix = false;
    static constexpr bool protects_parent = false;
    static constexpr bool publishes_working_slot = true;

    std::size_t window_tokens() const { return window_tokens_; }
    std::size_t extra_query_tokens() const { return extra_query_tokens_; }

    // SWA KV 可在每个完整页末发布。
    bool can_publish(std::size_t) const { return true; }
    std::size_t publish_interval(std::size_t page_size) const { return page_size; }
    // 窗口向上取整到页，短前缀只需覆盖已有的页。
    std::size_t required_pages(std::size_t prefix_pages, std::size_t page_size) const {
        const auto window_pages = 1 + (window_tokens_ - 1) / page_size;
        return std::min(prefix_pages, window_pages);
    }
    // SWA 页只受 pin 保护，不受后续子页约束。
    bool can_evict(std::size_t pins, std::size_t) const { return pins == 0; }
    void configure_runtime(std::size_t, DecodeSnapshotMode, std::size_t, std::size_t, std::size_t swa_extra_query_tokens,
                           bool) {
        extra_query_tokens_ = swa_extra_query_tokens;
    }

private:
    std::size_t window_tokens_;
    std::size_t extra_query_tokens_ = 0;
};

// SWA 组在单条请求上的滑动窗口块表，按全局逻辑页号索引并在确认后裁剪过期旧页。
class SwaRequestKV {
public:
    explicit SwaRequestKV(std::size_t window_tokens, std::size_t extra_query_tokens = 0)
        : window_tokens_(window_tokens), extra_query_tokens_(extra_query_tokens) {}

    // 绑定命中的窗口内前缀页，已过窗或已存在的槽位忽略。
    PrefixApplyResult apply_prefix(std::size_t end, std::span<const PhysicalPage> pages, std::size_t page_size) {
        if (end == 0 || end % page_size != 0 || pages.empty()) return {};
        const auto idx = end / page_size - 1;
        if (idx < trimmed_before_) return {};
        if (pages_.empty()) {
            base_page_ = idx;
            pages_.emplace_back(pages.begin(), pages.end());
        } else if (idx < base_page_) {
            pages_.insert(pages_.begin(), base_page_ - idx, SlotPages{});
            base_page_ = idx;
            pages_[0].assign(pages.begin(), pages.end());
        } else {
            const auto offset = idx - base_page_;
            if (offset < pages_.size() && !pages_[offset].empty()) return {};
            if (offset >= pages_.size()) pages_.resize(offset + 1);
            pages_[offset].assign(pages.begin(), pages.end());
        }
        return {.retained = true};
    }

    // 统计从已确认窗口起点到 target_tokens (+ extra_query_tokens_) 仍缺失的逻辑页号列表。
    std::vector<std::size_t> missing_slot_indices(std::size_t confirmed_tokens, std::size_t target_tokens,
                                                  std::size_t page_size) const {
        if (target_tokens == 0) return {};
        const auto first = window_start(confirmed_tokens, page_size);
        const auto end = pages_for_tokens(target_tokens + extra_query_tokens_, page_size);
        std::vector<std::size_t> missing;
        for (std::size_t idx = first; idx < end; ++idx) {
            if (slot(idx).empty()) missing.push_back(idx);
        }
        return missing;
    }

    // 统计从已确认窗口起点到 target_tokens (+ extra_query_tokens_) 仍缺失的逻辑页数。
    std::size_t missing_slots(std::size_t confirmed_tokens, std::size_t target_tokens, std::size_t page_size) const {
        return missing_slot_indices(confirmed_tokens, target_tokens, page_size).size();
    }

    // 将新分配的物理页按逻辑页号顺序填入当前窗口内的空槽。
    void fill_missing(std::size_t confirmed_tokens, std::size_t target_tokens, std::size_t page_size,
                      std::span<SlotPages> allocated) {
        if (allocated.size() != missing_slots(confirmed_tokens, target_tokens, page_size)) {
            throw std::invalid_argument("allocated slot count does not match SWA missing slots");
        }
        if (std::ranges::any_of(allocated, [](const auto& slot) { return slot.empty(); })) {
            throw std::invalid_argument("allocated slot pages cannot be empty");
        }
        if (allocated.empty()) return;
        const auto first = window_start(confirmed_tokens, page_size);
        const auto end = pages_for_tokens(target_tokens + extra_query_tokens_, page_size);
        if (pages_.empty()) {
            base_page_ = first;
            pages_.resize(end - first);
        } else {
            if (first < base_page_) {
                pages_.insert(pages_.begin(), base_page_ - first, SlotPages{});
                base_page_ = first;
            }
            if (end > base_page_ + pages_.size()) pages_.resize(end - base_page_);
        }
        std::size_t next = 0;
        for (std::size_t idx = first; idx < end; ++idx) {
            auto& entry = pages_[idx - base_page_];
            if (!entry.empty()) continue;
            entry = std::move(allocated[next++]);
        }
    }

    // 裁剪已滑出确认窗口的旧页并返回待释放物理页。
    SlotPages trim(std::size_t confirmed_tokens, std::size_t page_size) {
        const auto next_floor = first_live_page(confirmed_tokens, page_size);
        if (next_floor <= trimmed_before_) return {};
        trimmed_before_ = next_floor;
        SlotPages freed;
        while (!pages_.empty() && base_page_ < trimmed_before_) {
            const auto& front = pages_.front();
            freed.insert(freed.end(), front.begin(), front.end());
            pages_.pop_front();
            ++base_page_;
        }
        if (pages_.empty()) base_page_ = trimmed_before_;
        return freed;
    }

    // 交出并清空当前窗口内全部存活物理页。
    SlotPages take_all_pages() {
        SlotPages out;
        for (const auto& entry : pages_) out.insert(out.end(), entry.begin(), entry.end());
        pages_.clear();
        base_page_ = trimmed_before_;
        return out;
    }

    std::size_t slot_base() const { return base_page_; }
    std::size_t slot_count() const { return pages_.size(); }
    std::span<const PhysicalPage> slot(std::size_t logical_idx) const {
        if (logical_idx < base_page_ || logical_idx - base_page_ >= pages_.size()) return {};
        return pages_[logical_idx - base_page_];
    }
    std::span<const PhysicalPage> restore_from() const { return {}; }
    std::size_t restore_end() const { return 0; }
    SlotPages replace_slot(std::size_t logical_idx, SlotPages new_pages) {
        if (logical_idx < base_page_ || logical_idx - base_page_ >= pages_.size() ||
            pages_[logical_idx - base_page_].empty() || new_pages.empty()) {
            throw std::out_of_range("SwaRequestKV replace_slot index out of range or empty");
        }
        return std::exchange(pages_[logical_idx - base_page_], std::move(new_pages));
    }
    // 安装远端交接槽位（按需扩展窗口范围），返回被替换的旧物理页列表。
    SlotPages install_slot(std::size_t logical_idx, SlotPages new_pages) {
        if (new_pages.empty()) throw std::invalid_argument("SwaRequestKV install_slot requires non-empty pages");
        if (pages_.empty()) {
            base_page_ = logical_idx;
            pages_.push_back(std::move(new_pages));
            return {};
        }
        if (logical_idx < base_page_) {
            pages_.insert(pages_.begin(), base_page_ - logical_idx, SlotPages{});
            base_page_ = logical_idx;
        } else if (logical_idx - base_page_ >= pages_.size()) {
            pages_.resize(logical_idx - base_page_ + 1);
        }
        return std::exchange(pages_[logical_idx - base_page_], std::move(new_pages));
    }
    SlotPages replace_restore_from(SlotPages) { throw std::logic_error("SwaRequestKV has no restore_from slot"); }
    StepExtraPlan plan_step_extra(std::size_t, std::size_t, std::size_t, bool) const { return {}; }
    void commit_step_extra(std::size_t, std::size_t, const StepExtraPlan&, SlotPages) {}
    StepExport step_export(std::size_t, std::size_t) const { return {}; }
    std::vector<ConfirmedSnapshot> take_confirmed_snapshots(std::size_t prev_confirmed, std::size_t confirmed_tokens,
                                                            std::size_t page_size, bool) {
        std::vector<ConfirmedSnapshot> ready;
        for (std::size_t idx = prev_confirmed / page_size; idx < confirmed_tokens / page_size; ++idx) {
            if (const auto s = slot(idx); !s.empty()) {
                ready.push_back({(idx + 1) * page_size, SlotPages(s.begin(), s.end()), false, false});
            }
        }
        return ready;
    }
    std::size_t decode_prepared_until(std::size_t, std::size_t page_size) const {
        if (pages_.empty() || pages_.back().empty()) return 0;
        const auto covered = (base_page_ + pages_.size()) * page_size;
        return covered > extra_query_tokens_ ? covered - extra_query_tokens_ : 0;
    }
    std::size_t decode_confirm_at(std::size_t confirmed_tokens, std::size_t page_size) const {
        const auto next_publish = (confirmed_tokens / page_size + 1) * page_size;
        const auto next_trim = window_tokens_ + (trimmed_before_ + 1) * page_size;
        return std::min(next_publish, next_trim);
    }
    bool has_pending_step_export() const { return false; }

private:
    std::size_t first_live_page(std::size_t confirmed_tokens, std::size_t page_size) const {
        return confirmed_tokens > window_tokens_ ? (confirmed_tokens - window_tokens_) / page_size : 0;
    }
    std::size_t window_start(std::size_t confirmed_tokens, std::size_t page_size) const {
        return std::max(trimmed_before_, first_live_page(confirmed_tokens, page_size));
    }

    std::size_t window_tokens_;
    std::size_t extra_query_tokens_ = 0;
    std::size_t base_page_ = 0;
    std::size_t trimmed_before_ = 0;
    std::deque<SlotPages> pages_;
};

}  // namespace laoyao::infer::detail
