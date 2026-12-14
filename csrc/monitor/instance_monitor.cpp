#include "monitor/instance_monitor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace laoyao::infer {
namespace {

std::uint64_t now_us() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

}  // namespace

InstanceMonitor::InstanceMonitor(std::size_t dp_size, bool enable_metrics)
    : enable_metrics_(enable_metrics), domain_has_latency_(dp_size, false) {
    if (dp_size == 0) throw std::invalid_argument("InstanceMonitor dp_size must be positive");
    working_load_.domains.resize(dp_size);
    for (std::size_t dp = 0; dp < dp_size; ++dp) working_load_.domains[dp].domain_id = dp;
    publish();
}

void InstanceMonitor::update_scheduler_load(const SchedulerLoad& load) {
    working_load_.waiting_requests = load.waiting_requests;
    working_load_.active_requests = load.active_requests;
    const auto n = std::min(working_load_.domains.size(), load.domain_activity.size());
    for (std::size_t dp = 0; dp < n; ++dp) {
        working_load_.domains[dp].active_requests = load.domain_activity[dp].first;
        working_load_.domains[dp].active_tokens = load.domain_activity[dp].second;
    }
}

void InstanceMonitor::update_kv_load(std::span<const PoolCapacity> capacities, std::span<const PoolMeta> pool_metas,
                                     std::span<const std::vector<PoolId>> striped_groups) {
    const auto dp_count = working_load_.domains.size();
    for (auto& d : working_load_.domains) {
        d.hbm_free_pages = 0;
        d.hbm_total_pages = 0;
    }
    std::size_t dram_free = 0;
    std::size_t dram_total = 0;

    auto consider_domain = [&](std::size_t dp, std::size_t avail, std::size_t total) {
        auto& dom = working_load_.domains[dp];
        // 同一 DP 域若含多个 HBM 池（如 KDA 槽池 + MLA 页池），按最高使用率选真实瓶颈池；
        // 使用率相同时优先容量更大的池，避免空闲期小槽池数量掩盖页池容量。
        const double cand_used = total == 0 ? 0.0 : 1.0 - static_cast<double>(avail) / static_cast<double>(total);
        const double cur_used = dom.hbm_used_ratio();
        constexpr double kEps = 1e-12;
        if (dom.hbm_total_pages == 0 || cand_used > cur_used + kEps ||
            (std::abs(cand_used - cur_used) <= kEps && total > dom.hbm_total_pages)) {
            dom.hbm_free_pages = avail;
            dom.hbm_total_pages = total;
        }
    };

    const auto pool_count = std::min(capacities.size(), pool_metas.size());
    std::vector<bool> in_striped(pool_count, false);
    for (const auto& group : striped_groups) {
        std::vector<std::size_t> dom_avail(dp_count, 0);
        std::vector<std::size_t> dom_total(dp_count, 0);
        for (const PoolId p : group) {
            if (p >= pool_count) continue;
            const auto& meta = pool_metas[p];
            if (meta.tier != PoolTier::DeviceHBM || meta.domain_id >= dp_count) continue;
            in_striped[p] = true;
            const auto dp_end = std::min(dp_count, meta.domain_id + std::max<std::size_t>(1, meta.domain_count));
            for (std::size_t dp = meta.domain_id; dp < dp_end; ++dp) {
                dom_avail[dp] += capacities[p].available();
                dom_total[dp] += capacities[p].total;
            }
        }
        for (std::size_t dp = 0; dp < dp_count; ++dp) {
            if (dom_total[dp] > 0) consider_domain(dp, dom_avail[dp], dom_total[dp]);
        }
    }

    for (std::size_t p = 0; p < pool_count; ++p) {
        if (in_striped[p]) continue;
        const auto& cap = capacities[p];
        const auto& meta = pool_metas[p];
        const auto avail = cap.available();
        if (meta.tier == PoolTier::HostDRAM) {
            dram_free += avail;
            dram_total += cap.total;
        }
        if (!meta.is_primary()) continue;
        if (meta.domain_id >= dp_count) continue;
        const auto dp_end = std::min(dp_count, meta.domain_id + std::max<std::size_t>(1, meta.domain_count));
        for (std::size_t dp = meta.domain_id; dp < dp_end; ++dp) {
            consider_domain(dp, avail, cap.total);
        }
    }
    working_load_.dram_free_pages = dram_free;
    working_load_.dram_total_pages = dram_total;
}

void InstanceMonitor::update_engine_load(bool healthy, std::size_t in_flight_steps) {
    if (!healthy) set_healthy(false);
    working_load_.in_flight_steps = in_flight_steps;
}

void InstanceMonitor::on_request_admitted(std::size_t prompt_tokens) {
    if (!enable_metrics_) return;
    ++working_metrics_.requests_admitted_total;
    working_metrics_.prompt_tokens_total += prompt_tokens;
}

void InstanceMonitor::on_tokens_generated(std::size_t count) {
    if (!enable_metrics_) return;
    working_metrics_.generated_tokens_total += count;
}

void InstanceMonitor::on_request_finished() {
    if (!enable_metrics_) return;
    ++working_metrics_.requests_finished_total;
}

void InstanceMonitor::on_request_cancelled() {
    if (!enable_metrics_) return;
    ++working_metrics_.requests_cancelled_total;
}

void InstanceMonitor::on_request_failed() {
    if (!enable_metrics_) return;
    ++working_metrics_.requests_failed_total;
}

void InstanceMonitor::on_prefix_hit(std::size_t hit_tokens) {
    if (!enable_metrics_) return;
    working_metrics_.prefix_hit_tokens_total += hit_tokens;
}

void InstanceMonitor::on_watermark_demote(std::size_t pages) {
    if (!enable_metrics_) return;
    working_metrics_.watermark_demote_pages_total += pages;
}

void InstanceMonitor::on_watermark_drop(std::size_t pages) {
    if (!enable_metrics_) return;
    working_metrics_.watermark_drop_pages_total += pages;
}

void InstanceMonitor::on_dram_promote(std::size_t pages) {
    if (!enable_metrics_) return;
    working_metrics_.dram_promote_pages_total += pages;
}

void InstanceMonitor::on_step_completed(std::span<const std::size_t> dp_domains, std::uint64_t step_latency_us,
                                        std::size_t mtp_accepted_tokens) {
    constexpr double kEmaAlpha = 0.2;
    const auto sample = static_cast<double>(step_latency_us);
    for (const auto dp : dp_domains) {
        if (dp >= working_load_.domains.size()) continue;
        auto& ema = working_load_.domains[dp].ema_step_latency_us;
        if (!domain_has_latency_[dp]) {
            ema = sample;
            domain_has_latency_[dp] = true;
        } else {
            ema = kEmaAlpha * sample + (1.0 - kEmaAlpha) * ema;
        }
    }
    if (enable_metrics_) {
        ++working_metrics_.executed_steps_total;
        working_metrics_.mtp_accepted_tokens_total += mtp_accepted_tokens;
        working_metrics_.last_step_latency_us = step_latency_us;
    }
}

void InstanceMonitor::on_dummy_steps(std::size_t count) {
    if (!enable_metrics_) return;
    working_metrics_.dummy_steps_total += count;
}

void InstanceMonitor::publish() {
    const auto ver = next_version_++;
    const auto ts = now_us();
    working_load_.version = ver;
    working_load_.timestamp_us = ts;
    working_load_.healthy = healthy();
    auto next_load = std::make_shared<const InstanceLoadSnapshot>(working_load_);

    std::shared_ptr<const InstanceMetricsSnapshot> next_metrics;
    if (enable_metrics_) {
        working_metrics_.version = ver;
        working_metrics_.timestamp_us = ts;
        next_metrics = std::make_shared<const InstanceMetricsSnapshot>(working_metrics_);
    }

    std::lock_guard lock(publish_mutex_);
    published_load_ = std::move(next_load);
    if (enable_metrics_) published_metrics_ = std::move(next_metrics);
}

std::shared_ptr<const InstanceLoadSnapshot> InstanceMonitor::load_snapshot() const {
    std::lock_guard lock(publish_mutex_);
    return published_load_;
}

std::shared_ptr<const InstanceMetricsSnapshot> InstanceMonitor::metrics_snapshot() const {
    std::lock_guard lock(publish_mutex_);
    return published_metrics_;
}

}  // namespace laoyao::infer
