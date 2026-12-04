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
    // 窗口长度按 token 计。
    explicit SwaGroup(std::size_t window_tokens) : window_tokens_(window_tokens) {
        if (window_tokens == 0) throw std::invalid_argument("SWA window must be positive");
    }

    static constexpr bool needs_full_prefix = false;
    static constexpr bool protects_parent = false;

    std::size_t window_tokens() const { return window_tokens_; }

    // SWA KV 可在每个完整页末发布。
    bool can_publish(std::size_t) const { return true; }
    // 窗口向上取整到页，短前缀只需覆盖已有的页。
    std::size_t required_pages(std::size_t prefix_pages, std::size_t page_size) const {
        const auto window_pages = 1 + (window_tokens_ - 1) / page_size;
        return std::min(prefix_pages, window_pages);
    }
    // SWA 页只受 pin 保护，不受后续子页约束。
    bool can_evict(std::size_t pins, std::size_t) const { return pins == 0; }

private:
    std::size_t window_tokens_;
};

// SWA 组在单条请求上的滑动窗口块表，按全局逻辑页号索引并在确认后裁剪过期旧页。
class SwaRequestKV {
public:
    explicit SwaRequestKV(std::size_t window_tokens) : window_tokens_(window_tokens) {}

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
        deltas_.push_back({idx, pages_[idx - base_page_]});
        return {.retained = true};
    }

    // 统计从已确认窗口起点到 target_tokens 仍缺失的逻辑页数。
    std::size_t missing_slots(std::size_t confirmed_tokens, std::size_t target_tokens, std::size_t page_size) const {
        const auto first = window_start(confirmed_tokens, page_size);
        const auto end = pages_for_tokens(target_tokens, page_size);
        std::size_t missing = 0;
        for (std::size_t idx = first; idx < end; ++idx) {
            if (slot(idx).empty()) ++missing;
        }
        return missing;
    }

    // 将新分配的物理页按逻辑页号顺序填入当前窗口内的空槽并记录增量。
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
        const auto end = pages_for_tokens(target_tokens, page_size);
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
            deltas_.push_back({idx, entry});
        }
    }

    // 裁剪已滑出确认窗口的旧页并返回待释放物理页，同时过滤未发送的过期增量。
    SlotPages trim(std::size_t confirmed_tokens, std::size_t page_size) {
        const auto next_floor = first_live_page(confirmed_tokens, page_size);
        if (next_floor <= trimmed_before_) return {};
        trimmed_before_ = next_floor;
        trim_dirty_ = true;
        SlotPages freed;
        while (!pages_.empty() && base_page_ < trimmed_before_) {
            const auto& front = pages_.front();
            freed.insert(freed.end(), front.begin(), front.end());
            pages_.pop_front();
            ++base_page_;
        }
        if (pages_.empty()) base_page_ = trimmed_before_;
        std::erase_if(deltas_, [this](const SlotBinding& binding) { return binding.slot_index < trimmed_before_; });
        return freed;
    }

    // 取出并清空新增块表项及窗口裁剪推进标记。
    GroupDelta take_delta() {
        GroupDelta out{.added = std::move(deltas_)};
        deltas_.clear();
        if (trim_dirty_) {
            out.trimmed_before = trimmed_before_;
            trim_dirty_ = false;
        }
        return out;
    }

    // 交出并清空当前窗口内全部存活物理页。
    SlotPages take_all_pages() {
        SlotPages out;
        for (const auto& entry : pages_) out.insert(out.end(), entry.begin(), entry.end());
        pages_.clear();
        deltas_.clear();
        trim_dirty_ = false;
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

private:
    std::size_t first_live_page(std::size_t confirmed_tokens, std::size_t page_size) const {
        return confirmed_tokens > window_tokens_ ? (confirmed_tokens - window_tokens_) / page_size : 0;
    }
    std::size_t window_start(std::size_t confirmed_tokens, std::size_t page_size) const {
        return std::max(trimmed_before_, first_live_page(confirmed_tokens, page_size));
    }

    std::size_t window_tokens_;
    std::size_t base_page_ = 0;
    std::size_t trimmed_before_ = 0;
    std::deque<SlotPages> pages_;
    std::vector<SlotBinding> deltas_;
    bool trim_dirty_ = false;
};

}  // namespace laoyao::infer::detail
