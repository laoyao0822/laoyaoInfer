#pragma once

#include "kv_manager/types/physical_page.h"
#include "kv_manager/prefix_manager/block_hash.h"

#include <compare>
#include <cstddef>
#include <vector>

namespace laoyao::infer {

struct PrefixKey {
    BlockHash hash;
    std::size_t group_id;
    // 按页哈希和缓存组比较资源键。
    auto operator<=>(const PrefixKey&) const = default;
};

struct PrefixResource {
    std::size_t group_id;
    std::size_t end;  // 从序列起点计数的页末位置。
    std::vector<PhysicalPage> pages{};  // 物理页位置列表，一个槽位可跨池、跨 rank。
    // 比较槽位及其登记的完整资源。
    bool operator==(const PrefixResource&) const = default;
};

}  // namespace laoyao::infer
