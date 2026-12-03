#include "config/groups/scheduler_args.h"
#include "config/options.h"

namespace YAML {

template <>
struct convert<laoyao::infer::SchedulePolicyKind> {
    static bool decode(const Node& node, laoyao::infer::SchedulePolicyKind& value) {
        using Kind = laoyao::infer::SchedulePolicyKind;
        if (!node.IsScalar()) return false;
        if (node.Scalar() == "fcfs") {
            value = Kind::Fcfs;
        } else if (node.Scalar() == "fcfs-maxbatch") {
            value = Kind::FcfsMaxBatch;
        } else {
            return false;
        }
        return true;
    }
};

}  // namespace YAML

namespace laoyao::infer {

void register_scheduler_args(Options& options, SchedulerArgs& args) {
    options.add_arg("scheduler", "schedule_policy", args.schedule_policy);
}

}  // namespace laoyao::infer
