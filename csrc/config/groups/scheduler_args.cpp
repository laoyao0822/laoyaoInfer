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
        } else {
            return false;
        }
        return true;
    }
};

template <>
struct convert<laoyao::infer::DpBalancePolicy> {
    static bool decode(const Node& node, laoyao::infer::DpBalancePolicy& value) {
        using Policy = laoyao::infer::DpBalancePolicy;
        if (!node.IsScalar()) return false;
        const auto& s = node.Scalar();
        if (s == "prefix_affinity") value = Policy::PrefixAffinity;
        else if (s == "least_loaded") value = Policy::LeastLoaded;
        else if (s == "round_robin") value = Policy::RoundRobin;
        else return false;
        return true;
    }
};

}  // namespace YAML

namespace laoyao::infer {

void register_scheduler_args(Options& options, SchedulerArgs& args) {
    options.add_arg("scheduler", "schedule_policy", args.schedule_policy);
    options.add_arg("scheduler", "dp_balance_policy", args.dp_balance_policy);
    options.add_arg("scheduler", "max_batch_size", args.max_batch_size);
    options.add_arg("scheduler", "max_batch_tokens", args.max_batch_tokens);
    options.add_arg("scheduler", "chunked_prefill_size", args.chunked_prefill_size);
    options.add_arg("scheduler", "max_in_flight_steps", args.max_in_flight_steps);
}

}  // namespace laoyao::infer
