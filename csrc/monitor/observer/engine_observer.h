#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace laoyao::infer {

// Engine 可观测事件接口（纯头文件、零外部依赖；单测不关心监控时传 nullptr）。
class EngineObserver {
public:
    virtual ~EngineObserver() = default;
    // 每步完成规整后由控制线程回调：同步更新各参与 DP 域的平滑步耗时（热负载）与执行/MTP 累计计数。
    virtual void on_step_completed(std::span<const std::size_t> dp_domains, std::uint64_t step_latency_us,
                                   std::size_t mtp_accepted_tokens) = 0;
    virtual void on_dummy_steps(std::size_t count) = 0;
};

}  // namespace laoyao::infer
