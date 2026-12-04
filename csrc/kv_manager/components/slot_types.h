#pragma once

#include "kv_manager/types/physical_page.h"

#include <cstddef>
#include <vector>

namespace laoyao::infer {

using SlotPages = std::vector<PhysicalPage>;

// 应用已就绪前缀资源的结果，告知 KVManager 需要增减的请求侧物理引用。
struct PrefixApplyResult {
    bool retained = false;  // 本次传入的 pages 已被本组接管，需增加请求侧物理引用。
    SlotPages replaced;     // 若替换了尚未消费的旧快照，需归还旧快照的物理引用。
    bool operator==(const PrefixApplyResult&) const = default;
};

namespace detail {

// 计算覆盖指定 token 数所需的逻辑页数（向上取整，包含未满尾页）。
constexpr std::size_t pages_for_tokens(std::size_t tokens, std::size_t page_size) {
    return tokens == 0 ? 0 : 1 + (tokens - 1) / page_size;
}

}  // namespace detail
}  // namespace laoyao::infer
