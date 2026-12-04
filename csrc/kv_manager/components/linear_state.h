#pragma once

#include "kv_manager/components/slot_types.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>

namespace laoyao::infer::detail {

class LinearStateGroup {
public:
    // 状态快照按固定 token 间隔保存，当前用于 KDA。
    explicit LinearStateGroup(std::size_t checkpoint_interval) : checkpoint_interval_(checkpoint_interval) {
        if (checkpoint_interval == 0) throw std::invalid_argument("KDA checkpoint interval must be positive");
    }

    static constexpr bool needs_full_prefix = false;
    static constexpr bool protects_parent = false;

    // 页末还要对齐快照间隔，才能发布该位置的状态。
    bool can_publish(std::size_t end) const { return end % checkpoint_interval_ == 0; }
    // 从快照续算只需该位置的一份状态。
    std::size_t required_pages(std::size_t, std::size_t) const { return 1; }
    // 状态快照相互独立，未被 pin 即可淘汰。
    bool can_evict(std::size_t pins, std::size_t) const { return pins == 0; }

private:
    std::size_t checkpoint_interval_;
};

// 线性状态组（如 KDA）在单条请求上的状态槽：持有一份可写工作槽及可选的只读前缀初态输入源。
// 首步命中快照时，执行侧直接以 restore_from 为初态输入、结果直接写入 slot_，无需额外拷贝；后续步原地更新 slot_。
class LinearStateRequestKV {
public:
    // 记录只读前缀快照作为首步初态输入源；忽略不超过已确认进度的旧快照，更新到更长前缀时返回旧快照供归还引用。
    PrefixApplyResult apply_prefix(std::size_t end, std::span<const PhysicalPage> pages, std::size_t page_size) {
        if (end == 0 || end % page_size != 0 || pages.empty()) return {};
        if (end <= confirmed_end_ || end < restore_end_) return {};
        if (end == restore_end_ && std::ranges::equal(restore_from_, pages)) return {};
        SlotPages replaced = std::move(restore_from_);
        restore_from_.assign(pages.begin(), pages.end());
        restore_end_ = end;
        restore_dirty_ = true;
        return {.retained = true, .replaced = std::move(replaced)};
    }

    // 无论序列多长，运行期仅需 1 份可写工作槽。
    std::size_t missing_slots(std::size_t, std::size_t target_tokens, std::size_t) const {
        return (target_tokens > 0 && slot_.empty()) ? 1 : 0;
    }

    // 写入刚分配的可写工作槽。
    void fill_missing(std::size_t confirmed_tokens, std::size_t target_tokens, std::size_t page_size,
                      std::span<SlotPages> allocated) {
        if (allocated.size() != missing_slots(confirmed_tokens, target_tokens, page_size)) {
            throw std::invalid_argument("allocated slot count does not match LinearState missing slots");
        }
        if (allocated.empty()) return;
        if (allocated[0].empty()) throw std::invalid_argument("allocated slot pages cannot be empty");
        slot_ = std::move(allocated[0]);
        slot_dirty_ = true;
    }

    // 推进已确认进度；严格跨过快照位置后，首步已读完只读初态，归还 restore_from_ 物理引用。
    SlotPages trim(std::size_t confirmed_tokens, std::size_t) {
        confirmed_end_ = std::max(confirmed_end_, confirmed_tokens);
        if (restore_from_.empty() || confirmed_end_ <= restore_end_) return {};
        SlotPages freed = std::move(restore_from_);
        restore_from_.clear();
        restore_end_ = 0;
        restore_dirty_ = false;
        return freed;
    }

    // 仅在工作槽或初态源新绑定时输出增量，后续原地更新步返回空增量。
    GroupDelta take_delta() {
        GroupDelta out;
        if (slot_dirty_ && !slot_.empty()) {
            out.added.push_back({0, slot_});
            slot_dirty_ = false;
        }
        if (restore_dirty_ && !restore_from_.empty()) {
            out.restore_from = restore_from_;
            restore_dirty_ = false;
        }
        return out;
    }

    // 交出可写工作槽及尚未释放的只读初态源并清空自身。
    SlotPages take_all_pages() {
        SlotPages out = std::move(slot_);
        out.insert(out.end(), restore_from_.begin(), restore_from_.end());
        slot_.clear();
        restore_from_.clear();
        restore_end_ = 0;
        slot_dirty_ = false;
        restore_dirty_ = false;
        return out;
    }

    std::size_t slot_base() const { return 0; }
    std::size_t slot_count() const { return slot_.empty() ? 0 : 1; }
    std::span<const PhysicalPage> slot(std::size_t logical_idx) const {
        return logical_idx == 0 ? std::span<const PhysicalPage>(slot_) : std::span<const PhysicalPage>{};
    }
    std::span<const PhysicalPage> restore_from() const { return restore_from_; }

private:
    SlotPages slot_;
    SlotPages restore_from_;
    std::size_t restore_end_ = 0;
    std::size_t confirmed_end_ = 0;
    bool slot_dirty_ = false;
    bool restore_dirty_ = false;
};

}  // namespace laoyao::infer::detail
