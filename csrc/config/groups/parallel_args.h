#pragma once

#include <cstddef>
#include <stdexcept>

namespace laoyao::infer {

class Options;

// 多模块共享的并行拓扑配置。
struct ParallelArgs {
    std::size_t tp_size = 1;
    std::size_t pp_size = 1;
    std::size_t cp_size = 1;
    std::size_t dp_size = 1;
    std::size_t ep_size = 1;
    std::size_t kda_tp_size = 0;  // 0 表示自动取 max(tp_size, cp_size*tp_size, ep_size)；显式设置时控制 KDA 头分片并行度。

    [[nodiscard]] std::size_t resolved_kda_tp_size() const noexcept {
        if (kda_tp_size > 0) return kda_tp_size;
        const auto cp_tp = cp_size * tp_size;
        const auto base = ep_size > tp_size ? ep_size : tp_size;
        return cp_tp > base ? cp_tp : base;
    }

    [[nodiscard]] std::size_t lockstep_group_size() const noexcept {
        const auto kda = resolved_kda_tp_size();
        const auto cross_dp_kda = kda > tp_size ? kda : std::size_t{1};
        return ep_size > cross_dp_kda ? ep_size : cross_dp_kda;
    }

    bool operator==(const ParallelArgs&) const = default;
};

// 校验各项并行度均为正数，配置解析与拓扑构造共用。
inline void validate_parallel_args(const ParallelArgs& args) {
    if (args.tp_size == 0 || args.pp_size == 0 || args.cp_size == 0 || args.dp_size == 0 || args.ep_size == 0) {
        throw std::invalid_argument("parallelism degrees must be positive");
    }
    const auto stage_ranks = args.dp_size * args.cp_size * args.tp_size;
    if (args.ep_size > 1 && (stage_ranks % args.ep_size != 0 || args.ep_size % args.tp_size != 0)) {
        throw std::invalid_argument("ep_size must divide dp_size * cp_size * tp_size and be divisible by tp_size");
    }
    const auto kda_tp = args.resolved_kda_tp_size();
    if (kda_tp < args.tp_size || kda_tp % args.tp_size != 0 || stage_ranks % kda_tp != 0) {
        throw std::invalid_argument("kda_tp_size must be divisible by tp_size and divide dp_size * cp_size * tp_size");
    }
    if (kda_tp > args.tp_size) {
        if (kda_tp > 8 || (kda_tp % 2) != 0) {
            throw std::invalid_argument("cross-DP/CP kda_tp_size must be in {2, 4, 6, 8}");
        }
        if (args.ep_size > 1 && (args.ep_size % kda_tp != 0) && (kda_tp % args.ep_size != 0)) {
            throw std::invalid_argument("kda_tp_size and ep_size must be mutually divisible");
        }
    }
}

void register_parallel_args(Options& options, ParallelArgs& args);

}  // namespace laoyao::infer
