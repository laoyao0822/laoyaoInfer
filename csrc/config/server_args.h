#pragma once

#include "config/groups/monitor_args.h"
#include "config/groups/parallel_args.h"
#include "config/groups/scheduler_args.h"
#include "config/instance_role.h"

#include <string>

namespace laoyao::infer {

struct ServerArgs {
    std::string listen_address = "127.0.0.1:50051";
    InstanceRole role = InstanceRole::Prefill;
    SchedulerArgs scheduler;
    ParallelArgs parallel;
    MonitorArgs monitor;

    [[nodiscard]] static ServerArgs parse(int argc, const char* const argv[]);
};

}  // namespace laoyao::infer
