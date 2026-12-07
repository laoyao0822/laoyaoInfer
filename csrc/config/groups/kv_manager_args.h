#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace laoyao::infer {

class Options;

// KVManager 分级水位驱逐配置：默认关闭以保持无 DRAM 场景零副作用，开启后为 KVLayout 装配 WatermarkLruPolicy。
struct KVManagerArgs {
    bool enable_watermark = false;
    double hbm_high_watermark = 0.85;
    double hbm_low_watermark = 0.75;
    double dram_high_watermark = 0.90;
    double dram_low_watermark = 0.80;
    std::size_t max_demote_per_step = 32;
    std::size_t max_drop_per_step = 64;

    bool operator==(const KVManagerArgs&) const = default;
};

inline void validate_kv_manager_args(const KVManagerArgs& args) {
    auto valid_pair = [](double low, double high) {
        return std::isfinite(low) && std::isfinite(high) && low >= 0.0 && low <= high && high <= 1.0;
    };
    if (!valid_pair(args.hbm_low_watermark, args.hbm_high_watermark) ||
        !valid_pair(args.dram_low_watermark, args.dram_high_watermark)) {
        throw std::invalid_argument("kv_manager watermarks must satisfy 0 <= low <= high <= 1");
    }
    if (args.max_demote_per_step == 0 || args.max_drop_per_step == 0) {
        throw std::invalid_argument("kv_manager watermark step limits must be positive");
    }
}

void register_kv_manager_args(Options& options, KVManagerArgs& args);

}  // namespace laoyao::infer
