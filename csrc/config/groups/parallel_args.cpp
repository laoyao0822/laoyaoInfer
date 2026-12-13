#include "config/groups/parallel_args.h"
#include "config/options.h"

namespace laoyao::infer {

void register_parallel_args(Options& options, ParallelArgs& args) {
    options.add_arg("parallel", "tp_size", args.tp_size);
    options.add_arg("parallel", "pp_size", args.pp_size);
    options.add_arg("parallel", "cp_size", args.cp_size);
    options.add_arg("parallel", "dp_size", args.dp_size);
    options.add_arg("parallel", "ep_size", args.ep_size);
    options.add_arg("parallel", "kda_tp_size", args.kda_tp_size);
}

}  // namespace laoyao::infer
