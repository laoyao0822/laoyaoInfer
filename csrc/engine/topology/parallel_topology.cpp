#include "engine/topology/parallel_topology.h"

#include <stdexcept>

namespace laoyao::infer {

ParallelTopology::ParallelTopology(ParallelArgs args) : args_(args) {
    validate_parallel_args(args_);
    if (args_.ep_size > 1) {
        const auto stage_ranks = args_.dp_size * args_.tp_size;
        if (stage_ranks % args_.ep_size != 0 || args_.ep_size % args_.tp_size != 0) {
            throw std::invalid_argument(
                "ep_size must divide dp_size * tp_size and be divisible by tp_size");
        }
    }
    world_size_ = args_.dp_size * args_.pp_size * args_.cp_size * args_.tp_size;
}

std::size_t ParallelTopology::rank_of(std::size_t dp_rank, std::size_t pp_rank, std::size_t cp_rank,
                                      std::size_t tp_rank) const {
    if (dp_rank >= args_.dp_size || pp_rank >= args_.pp_size || cp_rank >= args_.cp_size || tp_rank >= args_.tp_size) {
        throw std::out_of_range("parallel rank coordinate out of range");
    }
    return ((dp_rank * args_.pp_size + pp_rank) * args_.cp_size + cp_rank) * args_.tp_size + tp_rank;
}

RankCoord ParallelTopology::coord_of(std::size_t rank) const {
    if (rank >= world_size_) throw std::out_of_range("rank out of range");
    const auto tp = rank % args_.tp_size;
    const auto rem_cp = rank / args_.tp_size;
    const auto cp = rem_cp % args_.cp_size;
    const auto rem_pp = rem_cp / args_.cp_size;
    const auto pp = rem_pp % args_.pp_size;
    const auto dp = rem_pp / args_.pp_size;
    return {dp, pp, cp, tp};
}

std::vector<std::size_t> ParallelTopology::output_ranks() const {
    std::vector<std::size_t> ranks;
    ranks.reserve(args_.dp_size);
    for (std::size_t dp = 0; dp < args_.dp_size; ++dp) ranks.push_back(output_rank(dp));
    return ranks;
}

bool ParallelTopology::is_output_rank(std::size_t rank) const {
    const auto c = coord_of(rank);
    return c.pp_rank + 1 == args_.pp_size && c.cp_rank == 0 && c.tp_rank == 0;
}

std::vector<std::size_t> ParallelTopology::ranks_of_dp(std::size_t dp_rank) const {
    if (dp_rank >= args_.dp_size) throw std::out_of_range("dp_rank out of range");
    const auto per_dp = ranks_per_dp();
    const auto base = dp_rank * per_dp;
    std::vector<std::size_t> ranks;
    ranks.reserve(per_dp);
    for (std::size_t i = 0; i < per_dp; ++i) ranks.push_back(base + i);
    return ranks;
}

std::vector<std::size_t> ParallelTopology::tp_group_of(std::size_t rank) const {
    const auto coord = coord_of(rank);
    std::vector<std::size_t> group;
    group.reserve(args_.tp_size);
    for (std::size_t tp = 0; tp < args_.tp_size; ++tp) {
        group.push_back(rank_of(coord.dp_rank, coord.pp_rank, coord.cp_rank, tp));
    }
    return group;
}

std::vector<std::size_t> ParallelTopology::ep_group_of(std::size_t rank) const {
    const auto coord = coord_of(rank);
    if (args_.ep_size == 1) return {rank};
    const auto stage_idx = coord.dp_rank * args_.tp_size + coord.tp_rank;
    const auto base = (stage_idx / args_.ep_size) * args_.ep_size;
    std::vector<std::size_t> group;
    group.reserve(args_.ep_size);
    for (std::size_t i = 0; i < args_.ep_size; ++i) {
        const auto idx = base + i;
        group.push_back(rank_of(idx / args_.tp_size, coord.pp_rank, coord.cp_rank, idx % args_.tp_size));
    }
    return group;
}

}  // namespace laoyao::infer
