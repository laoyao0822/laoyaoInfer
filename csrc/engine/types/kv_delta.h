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

// KDA（Linear State）状态槽变更：单份独占可写工作槽、只读前缀初态快照的绑定/清除，及可选快照导出指令。
struct LinearStateDelta {
    std::optional<PageId> working_slot = {};
    std::optional<PageId> restore_from = {};
    bool clear_restore_from = false;
    std::size_t checkpoint_pos = 0;              // 0 表示本步无导出变更；>0 为目标快照的绝对 token 终点（Prefill / MTP Decode 共用）。
    std::optional<PageId> checkpoint_slot = {};  // 与 checkpoint_pos 配对的只读快照目标物理槽。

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
