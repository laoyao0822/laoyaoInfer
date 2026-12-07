#include "config/groups/kv_manager_args.h"
#include "config/options.h"

namespace laoyao::infer {

void register_kv_manager_args(Options& options, KVManagerArgs& args) {
    options.add_arg("kv_manager", "enable_watermark", args.enable_watermark);
    options.add_arg("kv_manager", "hbm_high_watermark", args.hbm_high_watermark);
    options.add_arg("kv_manager", "hbm_low_watermark", args.hbm_low_watermark);
    options.add_arg("kv_manager", "dram_high_watermark", args.dram_high_watermark);
    options.add_arg("kv_manager", "dram_low_watermark", args.dram_low_watermark);
    options.add_arg("kv_manager", "max_demote_per_step", args.max_demote_per_step);
    options.add_arg("kv_manager", "max_drop_per_step", args.max_drop_per_step);
}

}  // namespace laoyao::infer
