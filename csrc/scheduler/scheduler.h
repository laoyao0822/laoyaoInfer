#pragma once

#include "config/groups/scheduler_args.h"
#include "config/instance_role.h"
#include "monitor/observer/scheduler_observer.h"
#include "scheduler/batching/scheduling_policy.h"
#include "scheduler/in_flight_steps.h"
#include "scheduler/plan/step_plan.h"
#include "scheduler/request/active_request/active_request_table.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace laoyao::infer {

class KVManager;
class RequestIO;

class Scheduler {
public:
    explicit Scheduler(RequestIO& request_io, SchedulerArgs args = {}, InstanceRole role = InstanceRole::Prefill,
                       KVManager* kv_manager = nullptr, SchedulerObserver* observer = nullptr);
    // 执行一轮调度：取件、收尾释放、前缀准入，并在未满在途上限时选批备齐 KV 产出逻辑 StepPlan。
    [[nodiscard]] std::optional<StepPlan> step();
    // 按提交顺序消费 Engine 回报的 StepResult，更新请求进度、KV 缓存并交付增量输出。
    void apply_result(StepResult result);
    [[nodiscard]] std::vector<BatchItem> select_batch(std::span<const Candidate> candidates, BatchBudget budget) const;
    // 取走并清空尚未随 StepPlan 发出的已退场请求 ID（按字典序排列），供空轮通知 Engine 清理。
    [[nodiscard]] std::vector<std::string> take_finished_request_ids();

    [[nodiscard]] std::size_t active_request_count() const { return active_requests_.size(); }
    [[nodiscard]] std::size_t in_flight_step_count() const { return in_flight_.step_count(); }
    [[nodiscard]] std::uint64_t step_count() const { return next_step_id_; }
    [[nodiscard]] SchedulerLoad load() const;

private:
    void take_inbound(std::uint64_t step_id);
    void retire_and_admit();
    std::optional<StepPlan> build_step_plan(std::uint64_t step_id);
    void confirm_kv(const ActiveRequest& request, std::size_t confirmed_end);

    RequestIO& request_io_;
    SchedulerArgs args_;
    InstanceRole role_;
    KVManager* kv_manager_;
    SchedulerObserver* observer_ = nullptr;
    SchedulingPolicy policy_;
    ActiveRequestTable active_requests_;
    InFlightSteps in_flight_;
    std::unordered_set<std::string> dispatched_requests_;
    std::vector<std::string> pending_finished_;
    std::uint64_t next_step_id_ = 0;
};

}  // namespace laoyao::infer
