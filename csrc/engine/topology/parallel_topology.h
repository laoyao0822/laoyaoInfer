#pragma once

#include "config/groups/parallel_args.h"

#include <cstddef>
#include <vector>

namespace laoyao::infer {

struct RankCoord {
    std::size_t pp_rank = 0;
    std::size_t cp_rank = 0;
    std::size_t tp_rank = 0;

    bool operator==(const RankCoord&) const = default;
};

// 单个 DP 推理实例内的并行拓扑映射（按 pp -> cp -> tp 展开 rank 编号）。
class ParallelTopology {
public:
    explicit ParallelTopology(ParallelArgs args = {});

    [[nodiscard]] const ParallelArgs& args() const { return args_; }
    [[nodiscard]] std::size_t world_size() const { return world_size_; }
    [[nodiscard]] std::size_t stage_group_count() const { return args_.pp_size * args_.cp_size; }
    [[nodiscard]] std::size_t rank_of(std::size_t pp_rank, std::size_t cp_rank, std::size_t tp_rank) const;
    [[nodiscard]] RankCoord coord_of(std::size_t rank) const;

    // 热路径唯一回包 rank：末 PP stage、CP=0、TP=0。
    [[nodiscard]] std::size_t output_rank() const { return rank_of(args_.pp_size - 1, 0, 0); }
    [[nodiscard]] bool is_first_pp_rank(std::size_t rank) const { return coord_of(rank).pp_rank == 0; }
    [[nodiscard]] bool is_last_pp_rank(std::size_t rank) const { return coord_of(rank).pp_rank + 1 == args_.pp_size; }
    // 返回与指定 rank 同属一个 (pp, cp) 的全部 TP rank（按 tp_rank 递增）。
    [[nodiscard]] std::vector<std::size_t> tp_group_of(std::size_t rank) const;

private:
    ParallelArgs args_;
    std::size_t world_size_ = 1;
};

}  // namespace laoyao::infer
