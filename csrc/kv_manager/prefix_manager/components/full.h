#pragma once

#include <cstddef>

namespace laoyao::infer::detail {

struct FullGroup {
    static constexpr bool needs_full_prefix = true;

    // Full KV 可在每个完整页末发布。
    bool can_publish(std::size_t) const { return true; }
    // 恢复当前前缀需要从起点到此处的全部历史页。
    std::size_t required_pages(std::size_t prefix_pages, std::size_t) const { return prefix_pages; }
};

}  // namespace laoyao::infer::detail
