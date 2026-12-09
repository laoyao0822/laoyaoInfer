#include "config/groups/kv_manager_args.h"
#include "config/options.h"

namespace YAML {

template <>
struct convert<laoyao::infer::DecodeSnapshotMode> {
    static bool decode(const Node& node, laoyao::infer::DecodeSnapshotMode& value) {
        using Mode = laoyao::infer::DecodeSnapshotMode;
        if (!node.IsScalar()) return false;
        const auto& s = node.Scalar();
        if (s == "latest_only") value = Mode::LatestOnly;
        else if (s == "periodic") value = Mode::Periodic;
        else if (s == "off") value = Mode::Off;
        else return false;
        return true;
    }
};

}  // namespace YAML

namespace laoyao::infer {

void register_kv_manager_args(Options& options, KVManagerArgs& args) {
    options.add_arg("kv_manager", "enable_watermark", args.enable_watermark);
    options.add_arg("kv_manager", "hbm_high_watermark", args.hbm_high_watermark);
    options.add_arg("kv_manager", "hbm_low_watermark", args.hbm_low_watermark);
    options.add_arg("kv_manager", "dram_high_watermark", args.dram_high_watermark);
    options.add_arg("kv_manager", "dram_low_watermark", args.dram_low_watermark);
    options.add_arg("kv_manager", "max_demote_per_step", args.max_demote_per_step);
    options.add_arg("kv_manager", "max_drop_per_step", args.max_drop_per_step);
    options.add_arg("kv_manager", "kda_checkpoint_interval", args.kda_checkpoint_interval);
    options.add_arg("kv_manager", "kda_decode_snapshot_mode", args.kda_decode_snapshot_mode);
}

}  // namespace laoyao::infer
