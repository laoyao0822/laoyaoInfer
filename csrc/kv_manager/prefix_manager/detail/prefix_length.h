#pragma once

#include "kv_manager/prefix_manager/components/cache_group.h"

#include <span>
#include <vector>

namespace laoyao::infer::detail {

// 沿一条哈希链逐页计算各缓存组都能恢复到的最远位置。只记录长度。
class PrefixLength {
public:
    // 为一条新链初始化每组的连续页计数。
    PrefixLength(std::span<const CacheGroup> groups, std::size_t page_size)
        : groups_(groups), page_size_(page_size), consecutive_(groups.size()) {}

    // present(g) 表示当前页的组 g 可用。Full 缺页后，此链的命中长度已确定。
    template<class Present>
    bool append(Present present) {
        if (full_gap_) return false;
        ++pages_;
        bool recoverable = true;
        for (std::size_t g = 0; g < groups_.size(); ++g) {
            const auto& group = groups_[g];
            const bool available = present(g);
            if (!available && group.needs_full_prefix()) {
                full_gap_ = true;
                return false;
            }
            // SWA 缺页后可以重新攒满窗口，KDA 可以命中后续快照。
            auto& consecutive = consecutive_[g];
            consecutive = available ? consecutive + 1 : 0;
            if (consecutive < group.required_pages(pages_, page_size_)) recoverable = false;
        }
        if (recoverable) matched_pages_ = pages_;
        return true;
    }

    // 返回最近一次所有组都可恢复的页末，单位为页。
    std::size_t matched_pages() const { return matched_pages_; }

private:
    std::span<const CacheGroup> groups_;
    std::size_t page_size_;
    std::vector<std::size_t> consecutive_;
    std::size_t pages_ = 0;
    std::size_t matched_pages_ = 0;
    bool full_gap_ = false;
};

}  // namespace laoyao::infer::detail
