#include "kv_manager/kv_allocator/gpu_allocator.h"

#include <numeric>
#include <stdexcept>

namespace laoyao::infer::detail {

GPUAllocator::GPUAllocator(std::size_t capacity) : free_pages_(capacity), references_(capacity) {
    std::iota(free_pages_.rbegin(), free_pages_.rend(), PageId{0});
}

std::vector<PageId> GPUAllocator::allocate(std::size_t count) {
    std::vector<PageId> pages;
    pages.reserve(count);
    while (pages.size() < count) {
        const auto page = free_pages_.back();
        free_pages_.pop_back();
        references_[page] = 1;
        pages.push_back(page);
    }
    return pages;
}

void GPUAllocator::acquire(std::span<const PageId> pages) {
    for (auto page : pages) {
        if (!is_held(page)) throw std::invalid_argument("KV page is not held");
    }
    for (auto page : pages) ++references_[page];
}

void GPUAllocator::release(std::span<const PageId> pages) {
    const auto previous_free = free_pages_.size();
    for (std::size_t i = 0; i < pages.size(); ++i) {
        const auto page = pages[i];
        if (!is_held(page)) {
            // 同一页可按持有份数多次归还。若超额，撤回本批已处理的引用和空闲页。
            for (auto prior : pages.first(i)) ++references_[prior];
            free_pages_.resize(previous_free);
            throw std::invalid_argument("KV page is not held");
        }
        if (--references_[page] == 0) free_pages_.push_back(page);
    }
}

}  // namespace laoyao::infer::detail
