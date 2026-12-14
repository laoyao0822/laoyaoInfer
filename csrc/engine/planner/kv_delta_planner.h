#pragma once

#include "engine/planner/step_planner.h"
#include "engine/topology/kv_pool_builder.h"
#include "engine/types/kv_delta.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace laoyao::infer {

struct RequestKV;

// 按 rank 维护块表同步游标的 KV 增量规划器：仅负责将权威 RequestKV 转为各参与 rank 的类型安全 KV 增量。
class KvDeltaPlanner final : public StepPlanner {
public:
    explicit KvDeltaPlanner(PoolBindingTable bindings);

    // StepPlanner 接口：为草稿中本步实际参与的 (rank, request) 填充首次全量或续步增量。
    void plan_step(StepPlanDraft& draft) override;
    // StepPlanner 接口：清除已退场请求在全部 rank 上的同步游标。
    void on_finish(std::span<const std::string> finished_ids) override;

    // 针对指定 rank 和请求计算本次 KV 增量并推进游标：首次见到返回全量初始槽位，后续仅返回发生变化的组。
    [[nodiscard]] std::vector<GroupSlotDelta> diff(std::size_t rank, const std::string& request_id,
                                                   const RequestKV& kv, std::size_t step_begin = 0,
                                                   std::size_t step_end = 0);
    // 清除已退场请求在全部 rank 上的同步游标。
    void erase(std::span<const std::string> finished_ids);

    [[nodiscard]] bool is_tracked(std::size_t rank, const std::string& request_id) const;
    [[nodiscard]] std::size_t tracked_request_count(std::size_t rank) const;

private:
    struct GroupCursor {
        std::size_t synced_base = 0;
        std::size_t synced_end = 0;
        std::optional<PageId> synced_working;
        std::optional<PageId> synced_restore_from;
        std::size_t synced_ckpt_pos = 0;
    };

    struct RequestCursor {
        std::uint64_t synced_version = 0;
        bool needs_step_check = false;
        std::vector<GroupCursor> groups;
    };

    static std::optional<GroupSlotDelta> diff_group(const RankGroupBinding& binding, const GroupKV& group_kv,
                                                    GroupCursor& cursor, bool is_new, std::size_t step_begin,
                                                    std::size_t step_end);

    PoolBindingTable bindings_;
    // rank -> (request_id -> 请求级版本号与按 bindings_.by_rank[rank] 下标对齐的同步游标)。
    std::vector<std::unordered_map<std::string, RequestCursor>> cursors_;
};

}  // namespace laoyao::infer
