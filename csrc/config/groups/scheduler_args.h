#pragma once

namespace laoyao::infer {

class Options;

enum class SchedulePolicyKind { Fcfs, FcfsMaxBatch };

struct SchedulerArgs {
    SchedulePolicyKind schedule_policy = SchedulePolicyKind::Fcfs;
};

void register_scheduler_args(Options& options, SchedulerArgs& args);

}  // namespace laoyao::infer
