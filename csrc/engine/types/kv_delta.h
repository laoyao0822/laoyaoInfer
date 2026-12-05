#pragma once

#include "kv_manager/types/physical_page.h"

#include <cstddef>
#include <optional>
#include <variant>
#include <vector>

namespace laoyao::infer {

// Full Attention 块表增量：仅追加新物理页号，无窗口裁剪与初态快照概念。
struct FullSlotDelta {
    std::vector<PageId> appended_pages = {};

    bool operator==(const FullSlotDelta&) const = default;
};

// SWA 滑窗块表增量：同步当前存活窗口起点逻辑页号与新增物理页号。
struct SwaSlotDelta {
    std::size_t slot_base = 0;
    std::vector<PageId> appended_pages = {};

    bool operator==(const SwaSlotDelta&) const = default;
};

// KDA（Linear State）状态槽变更：单份独占可写工作槽及只读前缀初态快照的绑定或清除。
struct LinearStateDelta {
    std::optional<PageId> working_slot = {};
    std::optional<PageId> restore_from = {};
    bool clear_restore_from = false;

    bool operator==(const LinearStateDelta&) const = default;
};

using SlotDeltaPayload = std::variant<FullSlotDelta, SwaSlotDelta, LinearStateDelta>;

// 单条请求在某个 rank 的单个本地缓存组上的类型安全 KV 增量。
struct GroupSlotDelta {
    std::size_t local_group_id = 0;
    PoolId local_pool_id = 0;
    SlotDeltaPayload payload = FullSlotDelta{};

    bool operator==(const GroupSlotDelta&) const = default;
};

}  // namespace laoyao::infer
