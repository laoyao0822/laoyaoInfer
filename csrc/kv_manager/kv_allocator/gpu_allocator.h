#pragma once

#include "kv_manager/types/physical_page.h"

#include <cstddef>
#include <span>
#include <vector>

namespace laoyao::infer::detail {

// 单个设备池的页号和引用数，由 KVAllocator 在控制线程操作。
class GPUAllocator {
public:
    explicit GPUAllocator(std::size_t capacity);

    std::size_t total() const { return references_.size(); }
    std::size_t free_count() const { return free_pages_.size(); }

    // 数量已经由预留保证，领到的每页自带一份引用。
    [[nodiscard]] std::vector<PageId> allocate(std::size_t count);
    void acquire(std::span<const PageId> pages);
    void release(std::span<const PageId> pages);

private:
    bool is_held(PageId page) const { return page < references_.size() && references_[page] != 0; }

    std::vector<PageId> free_pages_;
    std::vector<std::size_t> references_;
};

}  // namespace laoyao::infer::detail
