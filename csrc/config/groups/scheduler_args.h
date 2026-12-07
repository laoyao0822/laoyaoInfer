#pragma once

#include <cstddef>
#include <stdexcept>

namespace laoyao::infer {

class Options;

enum class SchedulePolicyKind { Fcfs };
enum class DpBalancePolicy { PrefixAffinity, LeastLoaded, RoundRobin };

struct SchedulerArgs {
    SchedulePolicyKind schedule_policy = SchedulePolicyKind::Fcfs;
    DpBalancePolicy dp_balance_policy = DpBalancePolicy::PrefixAffinity;
    std::size_t max_batch_size = 128;
    std::size_t max_batch_tokens = 16384;
    std::size_t chunked_prefill_size = 16384;
    std::size_t max_in_flight_steps = 2;
};

// 校验调度预算与流水线深度均为正数，配置解析与调度器构造共用。
inline void validate_scheduler_args(const SchedulerArgs& args) {
    if (args.max_batch_size == 0 || args.max_batch_tokens == 0 || args.chunked_prefill_size == 0 ||
        args.max_in_flight_steps == 0) {
        throw std::invalid_argument("scheduler budget and pipeline depth must be positive");
    }
}

void register_scheduler_args(Options& options, SchedulerArgs& args);

}  // namespace laoyao::infer
