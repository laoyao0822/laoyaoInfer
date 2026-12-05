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

    bool operator==(const ParallelArgs&) const = default;
};

// 校验各项并行度均为正数，配置解析与拓扑构造共用。
inline void validate_parallel_args(const ParallelArgs& args) {
    if (args.tp_size == 0 || args.pp_size == 0 || args.cp_size == 0 || args.dp_size == 0 || args.ep_size == 0) {
        throw std::invalid_argument("parallelism degrees must be positive");
    }
}

void register_parallel_args(Options& options, ParallelArgs& args);

}  // namespace laoyao::infer
