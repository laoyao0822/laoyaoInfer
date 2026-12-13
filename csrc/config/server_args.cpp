#include "config/server_args.h"
#include "config/options.h"

#include <stdexcept>

namespace YAML {

template <>
struct convert<laoyao::infer::InstanceRole> {
    static bool decode(const Node& node, laoyao::infer::InstanceRole& value) {
        using Role = laoyao::infer::InstanceRole;
        if (!node.IsScalar()) return false;
        if (node.Scalar() == "prefill") {
            value = Role::Prefill;
        } else if (node.Scalar() == "decode") {
            value = Role::Decode;
        } else if (node.Scalar() == "hybrid") {
            value = Role::Hybrid;
        } else {
            return false;
        }
        return true;
    }
};

}  // namespace YAML

namespace laoyao::infer {

ServerArgs ServerArgs::parse(int argc, const char* const argv[]) {
    ServerArgs args;
    Options options;
    // 旧 YAML 的 request_io.listen 也写入同一个实例字段。
    options.add_arg("listen", args.listen_address, {"request_io"});
    options.add_arg("role", args.role);
    register_scheduler_args(options, args.scheduler);
    register_parallel_args(options, args.parallel);
    register_monitor_args(options, args.monitor);
    register_engine_args(options, args.engine);
    register_kv_manager_args(options, args.kv_manager);
    register_kv_transfer_args(options, args.kv_transfer);
    options.parse(argc, argv);
    if (args.listen_address.empty()) {
        throw std::invalid_argument("listen must not be empty");
    }
    validate_scheduler_args(args.scheduler);
    validate_parallel_args(args.parallel);
    validate_cuda_graph_args(args.engine, args.scheduler.max_batch_size);
    validate_kv_manager_args(args.kv_manager);
    validate_kv_transfer_args(args.kv_transfer);
    if (args.scheduler.max_batch_tokens < 1 + args.engine.num_speculative_tokens) {
        throw std::invalid_argument("scheduler.max_batch_tokens must be >= 1 + engine.num_speculative_tokens");
    }
    if (args.parallel.dp_size > 1 && args.parallel.lockstep_group_size() <= 1) {
        throw std::invalid_argument("multi-DP requires ep_size > 1 or cross-DP kda_tp_size > tp_size");
    }
    return args;
}

}  // namespace laoyao::infer
