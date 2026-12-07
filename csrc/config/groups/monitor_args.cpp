#include "config/groups/monitor_args.h"
#include "config/options.h"

namespace laoyao::infer {

void register_monitor_args(Options& options, MonitorArgs& args) {
    options.add_arg("monitor", "monitor_address", args.monitor_address);
    options.add_arg("monitor", "enable_metrics", args.enable_metrics);
}

}  // namespace laoyao::infer
