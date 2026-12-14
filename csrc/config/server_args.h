#pragma once

#include "config/groups/engine_args.h"
#include "config/groups/kv_manager_args.h"
#include "config/groups/kv_transfer_args.h"
#include "config/groups/monitor_args.h"
#include "config/groups/parallel_args.h"
#include "config/groups/scheduler_args.h"
#include "config/instance_role.h"

#include <stdexcept>
#include <string>

namespace laoyao::infer {

struct ServerArgs {
    std::string listen_address = "127.0.0.1:50051";
    InstanceRole role = InstanceRole::Prefill;
    SchedulerArgs scheduler;
    ParallelArgs parallel;
    MonitorArgs monitor;
    EngineArgs engine;
    KVManagerArgs kv_manager;
    KVTransferArgs kv_transfer;

    [[nodiscard]] static ServerArgs parse(int argc, const char* const argv[]);
};

inline void validate_runtime_topology(const ServerArgs& args) {
    validate_parallel_args(args.parallel);
    if (args.parallel.dp_size > 1 && args.parallel.lockstep_group_size() <= 1) {
        throw std::invalid_argument("multi-DP requires ep_size > 1 or cross-DP kda_tp_size > tp_size");
    }
    if (args.parallel.cp_size > 1) {
        if (args.role != InstanceRole::Prefill) {
            throw std::invalid_argument("parallel.cp_size > 1 requires role=prefill");
        }
        if (args.parallel.tp_size != 1 || args.parallel.pp_size != 1) {
            throw std::invalid_argument("parallel.cp_size > 1 requires tp_size == 1 and pp_size == 1");
        }
        if (args.parallel.cp_size > 8) {
            throw std::invalid_argument("single-node PCP requires cp_size <= 8");
        }
        if (args.engine.enable_cuda_graph) {
            throw std::invalid_argument("parallel.cp_size > 1 cannot be combined with enable_cuda_graph");
        }
    }
    if (args.engine.enable_hisparse) {
        if (args.role == InstanceRole::Prefill) {
            throw std::invalid_argument("engine.enable_hisparse requires role=decode or role=hybrid");
        }
        if (args.parallel.cp_size > 1) {
            throw std::invalid_argument("engine.enable_hisparse cannot be combined with parallel.cp_size > 1");
        }
        if (args.parallel.pp_size > 1) {
            throw std::invalid_argument("engine.enable_hisparse requires parallel.pp_size == 1");
        }
    }
    if (args.kv_transfer.backend == "fake" && args.role == InstanceRole::Hybrid) {
        throw std::invalid_argument("kv_transfer.backend='fake' requires role=prefill or role=decode");
    }
}

}  // namespace laoyao::infer
