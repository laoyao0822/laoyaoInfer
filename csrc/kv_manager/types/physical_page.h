#pragma once

#include <cstddef>
#include <cstdint>

namespace laoyao::infer {

using PoolId = std::size_t;
using PageId = std::uint64_t;

// 池号在实例内唯一，页号在该池内唯一。
struct PhysicalPage {
    PoolId pool_id;
    PageId page_id;
    bool operator==(const PhysicalPage&) const = default;
};

}  // namespace laoyao::infer
