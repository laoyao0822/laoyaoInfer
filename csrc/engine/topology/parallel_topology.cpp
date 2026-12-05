#include "engine/topology/parallel_topology.h"

#include <stdexcept>

namespace laoyao::infer {

ParallelTopology::ParallelTopology(ParallelArgs args) : args_(args) {
    validate_parallel_args(args_);
    world_size_ = args_.pp_size * args_.cp_size * args_.tp_size;
}

std::size_t ParallelTopology::rank_of(std::size_t pp_rank, std::size_t cp_rank, std::size_t tp_rank) const {
    if (pp_rank >= args_.pp_size || cp_rank >= args_.cp_size || tp_rank >= args_.tp_size) {
        throw std::out_of_range("parallel rank coordinate out of range");
    }
    return (pp_rank * args_.cp_size + cp_rank) * args_.tp_size + tp_rank;
}

RankCoord ParallelTopology::coord_of(std::size_t rank) const {
    if (rank >= world_size_) throw std::out_of_range("rank out of range");
    const auto tp = rank % args_.tp_size;
    const auto stage_cp = rank / args_.tp_size;
    return {stage_cp / args_.cp_size, stage_cp % args_.cp_size, tp};
}

std::vector<std::size_t> ParallelTopology::tp_group_of(std::size_t rank) const {
    const auto coord = coord_of(rank);
    std::vector<std::size_t> group;
    group.reserve(args_.tp_size);
    for (std::size_t tp = 0; tp < args_.tp_size; ++tp) {
        group.push_back(rank_of(coord.pp_rank, coord.cp_rank, tp));
    }
    return group;
}

}  // namespace laoyao::infer
