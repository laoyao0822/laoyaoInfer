#pragma once

#include "config/groups/scheduler_args.h"
#include "config/instance_role.h"
#include "monitor/load_snapshot.h"
#include "monitor/observer/scheduler_observer.h"
#include "scheduler/batching/scheduling_policy.h"
#include "scheduler/in_flight_steps.h"
#include "scheduler/kv_transfer_coordinator.h"
#include "scheduler/plan/step_plan.h"
#include "scheduler/request/active_request/active_request_table.h"
#include "scheduler/routing/dp_router.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace laoyao::infer {

class KVManager;
class RequestIO;

class Scheduler {
public:
    explicit Scheduler(RequestIO& request_io, SchedulerArgs args = {}, InstanceRole role = InstanceRole::Prefill,
                       KVManager* kv_manager = nullptr, SchedulerObserver* observer = nullptr,
                       std::size_t dp_size = 1, bool enable_watermark = false,
                       KVTransferCoordinator* transfer = nullptr, std::size_t num_speculative_tokens = 0,
                       std::size_t max_domain_active_requests = 0);
    void set_transfer_coordinator(KVTransferCoordinator* transfer) { transfer_ = transfer; }
    // 执行一轮调度：取件、收尾释放、多 DP 路由准入与前缀匹配，并在未满在途上限时分域选批备齐 KV 产出全局 StepPlan。
    // dp_size > 1 时必须传入与 dp_size 等长的实时 DomainLoad 快照（通常来自 InstanceMonitor::domains()）。
    [[nodiscard]] std::optional<StepPlan> step(std::span<const DomainLoad> domain_loads = {});
    // 按提交顺序消费 Engine 回报的 StepResult，更新请求进度、KV 缓存并交付增量输出。
    void apply_result(StepResult result);
    [[nodiscard]] std::vector<BatchItem> select_batch(std::span<const Candidate> candidates, BatchBudget budget) const;
    // 取走并清空尚未随 StepPlan 发出的已退场请求 ID（按字典序排列），供空轮通知 Engine 清理。
    [[nodiscard]] std::vector<std::string> take_finished_request_ids();

    [[nodiscard]] std::size_t active_request_count() const { return active_requests_.size(); }
    [[nodiscard]] std::size_t in_flight_step_count() const { return in_flight_.step_count(); }
    [[nodiscard]] std::size_t in_flight_migration_count() const { return in_flight_.in_flight_migration_count(); }
    [[nodiscard]] std::uint64_t step_count() const { return next_step_id_; }
    [[nodiscard]] std::size_t dp_size() const { return router_.dp_size(); }
    [[nodiscard]] std::optional<std::size_t> domain_of(const std::string& request_id) const {
        return router_.domain_of(request_id);
    }
    [[nodiscard]] SchedulerLoad load() const;

private:
    void take_inbound(std::uint64_t step_id);
    std::vector<std::shared_ptr<const MigrationLease>> retire_and_admit(std::span<const DomainLoad> domain_loads,
                                                                        bool allow_watermark);
    std::optional<StepPlan> build_step_plan(std::uint64_t step_id, std::span<const DomainLoad> domain_loads,
                                            std::vector<std::shared_ptr<const MigrationLease>> migrations);
    void admit_domain_batches(StepKind kind, std::span<const std::vector<Candidate>> by_domain, StepPlan& plan,
                              std::vector<std::shared_ptr<const MigrationLease>>& promotions,
                              std::unordered_map<std::string, std::size_t>& admitted_waiting_ready);
    void commit_plan_requests(StepPlan& plan, const std::unordered_map<std::string, std::size_t>& admitted_waiting_ready);
    void settle_migrations(std::span<const TransferResult> results);
    void confirm_kv(const ActiveRequest& request, std::size_t confirmed_end, bool is_terminal);
    void refresh_decode_watermark(const std::string& request_id);
    [[nodiscard]] std::vector<std::size_t> domain_remaining_slots() const;

    struct DecodeKvWatermark {
        std::size_t prepared_until = 0;
        std::size_t confirm_at = 0;
    };

    RequestIO& request_io_;
    SchedulerArgs args_;
    InstanceRole role_;
    KVManager* kv_manager_;
    SchedulerObserver* observer_ = nullptr;
    KVTransferCoordinator* transfer_ = nullptr;
    SchedulingPolicy policy_;
    DpRouter router_;
    ActiveRequestTable active_requests_;
    InFlightSteps in_flight_;
    bool enable_watermark_ = false;
    std::size_t decode_step_tokens_ = 1;
    std::size_t domain_cap_ = 1;
    std::unordered_map<std::string, DecodeKvWatermark> decode_watermarks_;
    std::unordered_set<std::string> dispatched_requests_;
    std::unordered_set<std::string> exported_handoffs_;
    std::unordered_set<std::string> pulling_requests_;
    std::unordered_set<std::string> pull_done_fallback_;
    std::unordered_map<std::string, std::vector<TokenId>> pending_handoff_tokens_;
    std::vector<std::string> pending_finished_;
    std::uint64_t next_step_id_ = 0;
};

}  // namespace laoyao::infer
