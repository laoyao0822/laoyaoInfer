#pragma once

#include <cstdint>

namespace laoyao::infer {

// 整实例可观测累积计数器快照（供旁路 Prometheus / 日志低频导出，按 MonitorArgs::enable_metrics 开关）。
struct InstanceMetricsSnapshot {
    std::uint64_t version = 0;
    std::uint64_t timestamp_us = 0;

    // Scheduler 侧累积统计
    std::uint64_t requests_admitted_total = 0;
    std::uint64_t requests_finished_total = 0;
    std::uint64_t requests_cancelled_total = 0;
    std::uint64_t requests_failed_total = 0;
    std::uint64_t prompt_tokens_total = 0;
    std::uint64_t generated_tokens_total = 0;

    // KVManager 侧累积统计
    std::uint64_t prefix_hit_tokens_total = 0;
    std::uint64_t watermark_demote_pages_total = 0;
    std::uint64_t watermark_drop_pages_total = 0;
    std::uint64_t dram_promote_pages_total = 0;

    // Engine 侧累积统计
    std::uint64_t executed_steps_total = 0;
    std::uint64_t dummy_steps_total = 0;
    std::uint64_t mtp_accepted_tokens_total = 0;
    std::uint64_t last_step_latency_us = 0;

    bool operator==(const InstanceMetricsSnapshot&) const = default;
};

}  // namespace laoyao::infer
