#pragma once

#include "kv_manager/types/physical_page.h"
#include "monitor/load_snapshot.h"
#include "monitor/metrics_snapshot.h"
#include "monitor/observer/engine_observer.h"
#include "monitor/observer/kv_observer.h"
#include "monitor/observer/scheduler_observer.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace laoyao::infer {

// 单共享域实例的纯内存运行态观测器（单写多读、全系统唯一累计账本）：
// - 实现全部核心模块 Observer，在控制线程同步接收事件回调，无锁直写 working_；
// - 步末由 InstanceRuntime 同步瞬时热负载后调 publish() 原子发布不可变 shared_ptr 快照；
// - 内部热路径（LoadBalancer）零锁直读 domains()；外部旁路线程（MonitorHttpServer）无撕裂读快照。
class InstanceMonitor final : public SchedulerObserver, public KVObserver, public EngineObserver {
public:
    explicit InstanceMonitor(std::size_t dp_size = 1, bool enable_metrics = true);
    InstanceMonitor(const InstanceMonitor&) = delete;
    InstanceMonitor& operator=(const InstanceMonitor&) = delete;

    // 线程安全实时更新/读取健康标记（供 Worker 崩溃回调与停机摘流立即通知 /health）。
    void set_healthy(bool healthy) noexcept { healthy_.store(healthy, std::memory_order_release); }
    [[nodiscard]] bool healthy() const noexcept { return healthy_.load(std::memory_order_acquire); }
    [[nodiscard]] bool metrics_enabled() const noexcept { return enable_metrics_; }
    [[nodiscard]] std::size_t dp_size() const noexcept { return working_load_.domains.size(); }

    // 以下写方法与 Observer 回调均仅在控制线程调用：无锁更新 working_，再由 publish() 对外发布。
    void update_scheduler_load(const SchedulerLoad& load);
    void update_kv_load(std::span<const PoolCapacity> capacities, std::span<const PoolMeta> pool_metas,
                        std::span<const std::vector<PoolId>> striped_groups = {});
    void update_engine_load(bool healthy, std::size_t in_flight_steps);
    void publish();

    // SchedulerObserver
    void on_request_admitted(std::size_t prompt_tokens) override;
    void on_tokens_generated(std::size_t count) override;
    void on_request_finished() override;
    void on_request_cancelled() override;
    void on_request_failed() override;

    // KVObserver
    void on_prefix_hit(std::size_t hit_tokens) override;
    void on_watermark_demote(std::size_t pages) override;
    void on_watermark_drop(std::size_t pages) override;
    void on_dram_promote(std::size_t pages) override;

    // EngineObserver
    void on_step_completed(std::span<const std::size_t> dp_domains, std::uint64_t step_latency_us,
                           std::size_t mtp_accepted_tokens) override;
    void on_dummy_steps(std::size_t count) override;

    // 仅控制线程调用：零锁零拷贝读取当前各 DP 域客观负载，供内部 LoadBalancer 直接选域。
    [[nodiscard]] std::span<const DomainLoad> domains() const noexcept { return working_load_.domains; }

    // 任意外部线程安全调用：拷贝不可变快照指针后立即释放短锁，绝不阻塞控制线程。
    [[nodiscard]] std::shared_ptr<const InstanceLoadSnapshot> load_snapshot() const;
    // enable_metrics == false 时返回空指针。
    [[nodiscard]] std::shared_ptr<const InstanceMetricsSnapshot> metrics_snapshot() const;

private:
    bool enable_metrics_ = true;
    std::atomic<bool> healthy_{true};
    std::uint64_t next_version_ = 1;

    InstanceLoadSnapshot working_load_{};
    InstanceMetricsSnapshot working_metrics_{};
    std::vector<bool> domain_has_latency_;

    mutable std::mutex publish_mutex_;
    std::shared_ptr<const InstanceLoadSnapshot> published_load_;
    std::shared_ptr<const InstanceMetricsSnapshot> published_metrics_;
};

}  // namespace laoyao::infer
