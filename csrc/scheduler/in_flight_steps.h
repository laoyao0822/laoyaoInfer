#pragma once

#include "scheduler/plan/step_plan.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace laoyao::infer {

// 按提交顺序追踪在途异步 StepPlan，维护流水线续排起点、释放门禁与收尾丢弃状态。
class InFlightSteps {
public:
    // 登记一份新提交的 StepPlan，校验递增 step_id 且区间与已有在途步衔接。
    void submit(StepPlan plan);
    // 按 FIFO 顺序核对并消费队首计算步回包，过滤掉处于收尾丢弃态的条目，仅返回有效结果。
    [[nodiscard]] StepResult complete(StepResult result);
    // 按 transfer_id 从跨步在途租约挂表弹出已收齐的搬运租约（校验未知/重复 transfer_id）。
    [[nodiscard]] std::vector<std::pair<std::shared_ptr<const MigrationLease>, bool>> take_completed_migrations(
        std::span<const TransferResult> results);
    // 将仍有在途步的请求标记为收尾丢弃（例如第 N 步已结束，第 N+1 步回包自动过滤）。
    void mark_draining(const std::string& request_id);

    [[nodiscard]] std::size_t step_count() const { return pending_.size(); }
    [[nodiscard]] std::size_t in_flight_migration_count() const { return pending_migrations_.size(); }
    [[nodiscard]] bool has_in_flight(const std::string& request_id) const;
    [[nodiscard]] bool is_draining(const std::string& request_id) const;
    // 返回下一次流水线排程起点：Prefill 取已提交最远终点，Decode 取有界上界 confirmed + count * decode_step_tokens。
    [[nodiscard]] std::size_t submitted_end(const std::string& request_id, std::size_t confirmed_kv_tokens,
                                            std::size_t decode_step_tokens = 1) const;

private:
    struct RequestTracking {
        std::size_t count = 0;
        std::size_t submitted_end = 0;
        bool is_decode = false;
        bool draining = false;
    };

    std::deque<StepPlan> pending_;
    std::unordered_map<std::string, RequestTracking> by_request_;
    std::unordered_map<std::uint64_t, std::shared_ptr<const MigrationLease>> pending_migrations_;
    std::optional<std::uint64_t> last_submitted_step_;
};

}  // namespace laoyao::infer
