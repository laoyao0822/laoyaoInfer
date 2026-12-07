#pragma once

#include <cstddef>
#include <utility>
#include <vector>

namespace laoyao::infer {

// Scheduler 向 Monitor 提供的瞬时热负载（常开，不含历史累计计数）。
struct SchedulerLoad {
    std::size_t waiting_requests = 0;
    std::size_t active_requests = 0;
    // 下标为 domain_id，每项为 {active_requests, active_tokens}。
    std::vector<std::pair<std::size_t, std::size_t>> domain_activity = {};

    bool operator==(const SchedulerLoad&) const = default;
};

// Scheduler 可观测事件接口（纯头文件、零外部依赖；单测或关闭指标时传 nullptr）。
class SchedulerObserver {
public:
    virtual ~SchedulerObserver() = default;
    virtual void on_request_admitted(std::size_t prompt_tokens) = 0;
    virtual void on_tokens_generated(std::size_t count) = 0;
    virtual void on_request_finished() = 0;
    virtual void on_request_cancelled() = 0;
    virtual void on_request_failed() = 0;
};

}  // namespace laoyao::infer
