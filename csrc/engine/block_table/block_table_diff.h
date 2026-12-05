#pragma once

#include "engine/types/kv_delta.h"
#include "engine/topology/kv_pool_builder.h"

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace laoyao::infer {

struct RequestKV;

// 维护各 rank 上已同步的块表游标，仅负责将权威 RequestKV 转换为单个 rank 的 KV 增量。
class BlockTableDiff {
public:
    explicit BlockTableDiff(PoolBindingTable bindings);

    // 针对指定 rank 和请求计算本次 KV 增量并推进游标：首次见到返回全量初始槽位，后续仅返回发生变化的组。
    [[nodiscard]] std::vector<GroupSlotDelta> diff(std::size_t rank, const std::string& request_id,
                                                   const RequestKV& kv);
    // 清除已退场请求在全部 rank 上的同步游标。
    void erase(std::span<const std::string> finished_ids);

    [[nodiscard]] bool is_tracked(std::size_t rank, const std::string& request_id) const;
    [[nodiscard]] std::size_t tracked_request_count(std::size_t rank) const;

private:
    struct GroupCursor {
        std::size_t synced_base = 0;
        std::size_t synced_end = 0;
        std::optional<PageId> synced_restore_from;
    };

    static std::optional<GroupSlotDelta> diff_group(const RankGroupBinding& binding, const GroupKV& group_kv,
                                                    GroupCursor& cursor, bool is_new);

    PoolBindingTable bindings_;
    // rank -> (request_id -> 按 bindings_.by_rank[rank] 下标对齐的同步游标)。
    std::vector<std::unordered_map<std::string, std::vector<GroupCursor>>> cursors_;
};

}  // namespace laoyao::infer
