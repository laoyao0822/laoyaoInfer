#pragma once

#include "kv_manager/components/slot_types.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace laoyao::infer::detail {

struct FullGroup {
    static constexpr bool needs_full_prefix = true;
    static constexpr bool protects_parent = true;
    static constexpr bool publishes_working_slot = true;

    // Full KV 可在每个完整页末发布。
    bool can_publish(std::size_t) const { return true; }
    std::size_t publish_interval(std::size_t page_size) const { return page_size; }
    // 恢复当前前缀需要从起点到此处的全部历史页。
    std::size_t required_pages(std::size_t prefix_pages, std::size_t) const { return prefix_pages; }
    // Full 页仅在未被 pin 且没有在缓存子页时具备淘汰资格。
    bool can_evict(std::size_t pins, std::size_t children) const { return pins == 0 && children == 0; }
    void configure_runtime(std::size_t, DecodeSnapshotMode, std::size_t, std::size_t, std::size_t, bool) {}
};

// Full Attention 组在单条请求上的逻辑块表。
class FullRequestKV {
public:
    // 绑定命中的不可变前缀页，已存在该槽时幂等忽略。
    PrefixApplyResult apply_prefix(std::size_t end, std::span<const PhysicalPage> pages, std::size_t page_size) {
        if (end == 0 || end % page_size != 0 || pages.empty()) return {};
        const auto idx = end / page_size - 1;
        if (idx < pages_.size() && !pages_[idx].empty()) return {};
        if (idx >= pages_.size()) pages_.resize(idx + 1);
        pages_[idx].assign(pages.begin(), pages.end());
        return {.retained = true};
    }

    // 统计覆盖 [0, target_tokens) 仍缺失的逻辑页号列表。
    std::vector<std::size_t> missing_slot_indices(std::size_t, std::size_t target_tokens, std::size_t page_size) const {
        const auto target_pages = pages_for_tokens(target_tokens, page_size);
        std::vector<std::size_t> missing;
        for (std::size_t i = 0; i < target_pages; ++i) {
            if (i >= pages_.size() || pages_[i].empty()) missing.push_back(i);
        }
        return missing;
    }

    // 统计覆盖 [0, target_tokens) 仍缺失的逻辑页数。
    std::size_t missing_slots(std::size_t confirmed_tokens, std::size_t target_tokens, std::size_t page_size) const {
        return missing_slot_indices(confirmed_tokens, target_tokens, page_size).size();
    }

    // 将新分配的物理页按逻辑页号顺序填入空槽。
    void fill_missing(std::size_t confirmed_tokens, std::size_t target_tokens, std::size_t page_size,
                      std::span<SlotPages> allocated) {
        if (allocated.size() != missing_slots(confirmed_tokens, target_tokens, page_size)) {
            throw std::invalid_argument("allocated slot count does not match Full missing slots");
        }
        if (std::ranges::any_of(allocated, [](const auto& slot) { return slot.empty(); })) {
            throw std::invalid_argument("allocated slot pages cannot be empty");
        }
        if (allocated.empty()) return;
        const auto target_pages = pages_for_tokens(target_tokens, page_size);
        if (pages_.size() < target_pages) pages_.resize(target_pages);
        std::size_t next = 0;
        for (std::size_t i = 0; i < target_pages; ++i) {
            if (!pages_[i].empty()) continue;
            pages_[i] = std::move(allocated[next++]);
        }
    }

    // Full Attention 保留全部历史页，请求结束前不裁剪。
    SlotPages trim(std::size_t, std::size_t) { return {}; }

    // 交出并清空本组持有的全部物理页。
    SlotPages take_all_pages() {
        SlotPages out;
        for (const auto& slot : pages_) out.insert(out.end(), slot.begin(), slot.end());
        pages_.clear();
        return out;
    }

    std::size_t slot_base() const { return 0; }
    std::size_t slot_count() const { return pages_.size(); }
    std::span<const PhysicalPage> slot(std::size_t logical_idx) const {
        return logical_idx < pages_.size() ? std::span<const PhysicalPage>(pages_[logical_idx])
                                           : std::span<const PhysicalPage>{};
    }
    std::span<const PhysicalPage> restore_from() const { return {}; }
    std::size_t restore_end() const { return 0; }
    SlotPages replace_slot(std::size_t logical_idx, SlotPages new_pages) {
        if (logical_idx >= pages_.size() || pages_[logical_idx].empty() || new_pages.empty()) {
            throw std::out_of_range("FullRequestKV replace_slot index out of range or empty");
        }
        return std::exchange(pages_[logical_idx], std::move(new_pages));
    }
    // 安装远端交接槽位（允许扩展逻辑页表），返回被替换的旧物理页列表。
    SlotPages install_slot(std::size_t logical_idx, SlotPages new_pages) {
        if (new_pages.empty()) throw std::invalid_argument("FullRequestKV install_slot requires non-empty pages");
        if (logical_idx >= pages_.size()) pages_.resize(logical_idx + 1);
        return std::exchange(pages_[logical_idx], std::move(new_pages));
    }
    SlotPages replace_restore_from(SlotPages) { throw std::logic_error("FullRequestKV has no restore_from slot"); }
    StepExtraPlan plan_step_extra(std::size_t, std::size_t, std::size_t, bool) const { return {}; }
    void commit_step_extra(std::size_t, std::size_t, const StepExtraPlan&, SlotPages) {}
    StepExport step_export(std::size_t, std::size_t) const { return {}; }
    std::vector<ConfirmedSnapshot> take_confirmed_snapshots(std::size_t prev_confirmed, std::size_t confirmed_tokens,
                                                            std::size_t page_size, bool) {
        std::vector<ConfirmedSnapshot> ready;
        for (std::size_t idx = prev_confirmed / page_size; idx < confirmed_tokens / page_size; ++idx) {
            if (idx < pages_.size() && !pages_[idx].empty()) {
                ready.push_back({(idx + 1) * page_size, pages_[idx], false, false});
            }
        }
        return ready;
    }
    std::size_t decode_prepared_until(std::size_t, std::size_t page_size) const {
        if (pages_.empty() || pages_.back().empty()) return 0;
        return pages_.size() * page_size;
    }
    std::size_t decode_confirm_at(std::size_t confirmed_tokens, std::size_t page_size) const {
        return (confirmed_tokens / page_size + 1) * page_size;
    }
    bool has_pending_step_export() const { return false; }

private:
    std::vector<SlotPages> pages_;
};

}  // namespace laoyao::infer::detail
