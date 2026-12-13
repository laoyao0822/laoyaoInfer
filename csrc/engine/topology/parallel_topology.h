#pragma once

#include "config/groups/parallel_args.h"

#include <cstddef>
#include <vector>

namespace laoyao::infer {

struct RankCoord {
    std::size_t dp_rank = 0;
    std::size_t pp_rank = 0;
    std::size_t cp_rank = 0;
    std::size_t tp_rank = 0;

    bool operator==(const RankCoord&) const = default;
};

// 单个共享域推理实例内的全局并行拓扑映射（按 dp -> pp -> cp -> tp 展开 rank 编号）。
class ParallelTopology {
public:
    explicit ParallelTopology(ParallelArgs args = {});

    [[nodiscard]] const ParallelArgs& args() const { return args_; }
    [[nodiscard]] std::size_t world_size() const { return world_size_; }
    [[nodiscard]] std::size_t dp_size() const { return args_.dp_size; }
    [[nodiscard]] std::size_t resolved_kda_tp_size() const noexcept { return args_.resolved_kda_tp_size(); }
    [[nodiscard]] std::size_t lockstep_group_size() const noexcept { return args_.lockstep_group_size(); }
    [[nodiscard]] std::size_t ranks_per_dp() const { return args_.pp_size * args_.cp_size * args_.tp_size; }
    [[nodiscard]] std::size_t stage_group_count() const { return args_.dp_size * args_.pp_size * args_.cp_size; }
    [[nodiscard]] std::size_t rank_of(std::size_t dp_rank, std::size_t pp_rank, std::size_t cp_rank,
                                      std::size_t tp_rank) const;
    [[nodiscard]] std::size_t rank_of(std::size_t pp_rank, std::size_t cp_rank, std::size_t tp_rank) const {
        return rank_of(0, pp_rank, cp_rank, tp_rank);
    }
    [[nodiscard]] RankCoord coord_of(std::size_t rank) const;

    // 指定 DP 域的热路径唯一回包 rank：末 PP stage、CP=0、TP=0。
    [[nodiscard]] std::size_t output_rank(std::size_t dp_rank = 0) const {
        return rank_of(dp_rank, args_.pp_size - 1, 0, 0);
    }
    // 返回全部 DP 域的回包 rank 列表（按 dp_rank 递增）。
    [[nodiscard]] std::vector<std::size_t> output_ranks() const;
    [[nodiscard]] bool is_output_rank(std::size_t rank) const;
    [[nodiscard]] bool is_first_pp_rank(std::size_t rank) const { return coord_of(rank).pp_rank == 0; }
    [[nodiscard]] bool is_last_pp_rank(std::size_t rank) const { return coord_of(rank).pp_rank + 1 == args_.pp_size; }
    // 返回指定 DP 域包含的全部 rank（按 pp -> cp -> tp 递增）。
    [[nodiscard]] std::vector<std::size_t> ranks_of_dp(std::size_t dp_rank) const;
    // 返回与指定 rank 同属一个 (dp, pp, cp) 的全部 TP rank（按 tp_rank 递增）。
    [[nodiscard]] std::vector<std::size_t> tp_group_of(std::size_t rank) const;
    // 返回与指定 rank 同属一个 pp 阶段内跨 (dp, cp, tp) EP 组的全部 rank（ep_size == 1 时仅含 rank 本身）。
    [[nodiscard]] std::vector<std::size_t> ep_group_of(std::size_t rank) const;

private:
    ParallelArgs args_;
    std::size_t world_size_ = 1;
};

}  // namespace laoyao::infer
