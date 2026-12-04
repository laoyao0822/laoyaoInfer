#pragma once

#include "kv_manager/types/physical_page.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace laoyao::infer {

using SlotPages = std::vector<PhysicalPage>;

// 逻辑槽位与物理页分片的绑定记录。Full/SWA 按全局逻辑页号编号，KDA 槽 0 为可写工作槽。
struct SlotBinding {
    std::size_t slot_index = 0;
    SlotPages pages;
    bool operator==(const SlotBinding&) const = default;
};

// 单个缓存组自上次下发以来的增量变更，供 Engine 打包进 StepPlan。
struct GroupDelta {
    std::vector<SlotBinding> added;
    std::optional<std::size_t> trimmed_before;  // SWA 窗口裁剪后推进的有效起始逻辑页号。
    SlotPages restore_from;  // KDA 首步从前缀快照直接读取的只读初态源，写入可写槽无需额外拷贝。

    bool empty() const { return added.empty() && !trimmed_before && restore_from.empty(); }
    bool operator==(const GroupDelta&) const = default;
};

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
