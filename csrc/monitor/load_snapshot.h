#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace laoyao::infer {

// 单个 DP 域的客观负载快照（内部 LoadBalancer 与外部 laoyaoGateway / Prometheus 共用）。
struct DomainLoad {
    std::size_t domain_id = 0;
    std::size_t active_requests = 0;
    std::size_t active_tokens = 0;
    std::size_t hbm_free_pages = 0;
    std::size_t hbm_total_pages = 0;
    double ema_step_latency_us = 0.0;

    [[nodiscard]] double hbm_used_ratio() const {
        if (hbm_total_pages == 0) return 0.0;
        const auto used = hbm_total_pages > hbm_free_pages ? hbm_total_pages - hbm_free_pages : 0;
        return static_cast<double>(used) / static_cast<double>(hbm_total_pages);
    }

    bool operator==(const DomainLoad&) const = default;
};

// 整实例热负载只读快照（永远常开，供外部 laoyaoGateway 集群路由与健康探针拉取）。
struct InstanceLoadSnapshot {
    std::uint64_t version = 0;
    std::uint64_t timestamp_us = 0;
    bool healthy = true;
    std::size_t waiting_requests = 0;
    std::size_t active_requests = 0;
    std::size_t in_flight_steps = 0;
    std::size_t dram_free_pages = 0;
    std::size_t dram_total_pages = 0;
    std::vector<DomainLoad> domains = {};

    [[nodiscard]] double dram_used_ratio() const {
        if (dram_total_pages == 0) return 0.0;
        const auto used = dram_total_pages > dram_free_pages ? dram_total_pages - dram_free_pages : 0;
        return static_cast<double>(used) / static_cast<double>(dram_total_pages);
    }

    bool operator==(const InstanceLoadSnapshot&) const = default;
};

}  // namespace laoyao::infer
