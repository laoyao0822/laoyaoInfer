#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace laoyao::infer::detail {

class SwaGroup {
public:
    // 窗口长度按 token 计。
    explicit SwaGroup(std::size_t window_tokens) : window_tokens_(window_tokens) {
        if (window_tokens == 0) throw std::invalid_argument("SWA window must be positive");
    }

    static constexpr bool needs_full_prefix = false;
    static constexpr bool protects_parent = false;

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

}  // namespace laoyao::infer::detail
