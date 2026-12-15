#include "engine/planner/cuda_graph_planner.h"

#include "engine/topology/parallel_topology.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace laoyao::infer {

std::vector<std::size_t> default_decode_capture_sizes(std::size_t max_bs) {
    if (max_bs == 0) throw std::invalid_argument("max_bs must be positive");

    std::vector<std::size_t> sizes;
    for (const std::size_t seed : std::array<std::size_t, 5>{1, 2, 4, 8, 12}) {
        if (seed <= max_bs) sizes.push_back(seed);
    }
    for (std::size_t bs = 16; bs <= std::min<std::size_t>(max_bs, 256); bs += 8) sizes.push_back(bs);
    for (std::size_t bs = 272; bs <= std::min<std::size_t>(max_bs, 512); bs += 16) sizes.push_back(bs);
    for (std::size_t bs = 544; bs <= max_bs; bs += 32) sizes.push_back(bs);
    if (sizes.back() != max_bs) sizes.push_back(max_bs);
    return sizes;
}

std::vector<std::size_t> resolve_decode_capture_sizes(const EngineArgs& engine, std::size_t max_batch_size) {
    validate_cuda_graph_args(engine, max_batch_size);
    if (!engine.cuda_graph_capture_sizes.empty()) return engine.cuda_graph_capture_sizes;
    const std::size_t effective_max_bs = engine.cuda_graph_max_bs > 0 ? engine.cuda_graph_max_bs : max_batch_size;
    return default_decode_capture_sizes(effective_max_bs);
}

CudaGraphPlanner::CudaGraphPlanner(CudaGraphPlannerConfig config) : config_(std::move(config)) {
    if (config_.decode_capture_sizes.empty()) {
        throw std::invalid_argument("CudaGraphPlanner requires non-empty decode_capture_sizes");
    }
    if (config_.decode_tokens_per_req == 0) {
        throw std::invalid_argument("CudaGraphPlanner requires positive decode_tokens_per_req");
    }
    std::size_t prev = 0;
    for (const std::size_t s : config_.decode_capture_sizes) {
        if (s == 0 || s <= prev) {
            throw std::invalid_argument("decode_capture_sizes must be strictly increasing positive integers");
        }
        prev = s;
    }
}

GraphStepMeta CudaGraphPlanner::decide_group(std::span<RankPlanDraft* const> group) const {
    std::size_t max_reqs = 0;
    for (const auto* rank_draft : group) {
        if (rank_draft->kind == ExecutionKind::Dummy) continue;
        if (rank_draft->kind != ExecutionKind::Decode) {
            return GraphStepMeta{.mode = GraphMode::Eager, .padded_tokens = 0, .padded_bs = 0};
        }
        if (rank_draft->requests.empty()) {
            throw std::logic_error("CudaGraphPlanner: Decode rank plan must contain at least one request");
        }
        for (const auto& req : rank_draft->requests) {
            if (req.end <= req.begin || (req.end - req.begin) > config_.decode_tokens_per_req) {
                throw std::logic_error(
                    "CudaGraphPlanner: decode request token span exceeds decode_tokens_per_req");
            }
        }
        max_reqs = std::max(max_reqs, rank_draft->requests.size());
    }

    const std::size_t target_bs = std::max<std::size_t>(1, max_reqs);
    const auto it = std::ranges::lower_bound(config_.decode_capture_sizes, target_bs);
    if (it == config_.decode_capture_sizes.end()) {
        throw std::logic_error("CudaGraphPlanner: decode batch size " + std::to_string(target_bs) +
                               " exceeds max captured size " + std::to_string(config_.decode_capture_sizes.back()));
    }
    return GraphStepMeta{
        .mode = GraphMode::Full,
        .padded_tokens = (*it) * config_.decode_tokens_per_req,
        .padded_bs = *it,
    };
}

void CudaGraphPlanner::plan_step(StepPlanDraft& draft) {
    if (!draft.topology) throw std::invalid_argument("StepPlanDraft requires non-null ParallelTopology");
    const auto& topo = *draft.topology;
    const bool ep_lockstep = topo.lockstep_group_size() > 1;
    const std::size_t num_groups = ep_lockstep ? 1 : topo.dp_size();

    std::vector<std::vector<RankPlanDraft*>> groups(num_groups);
    for (auto& rank_draft : draft.ranks) {
        if (!rank_draft.emit || rank_draft.kind == ExecutionKind::Cleanup) continue;
        const std::size_t gid = ep_lockstep ? 0 : topo.coord_of(rank_draft.rank).dp_rank;
        groups[gid].push_back(&rank_draft);
    }

    for (auto& group : groups) {
        if (group.empty()) continue;
        const auto meta = decide_group(group);
        for (auto* rank_draft : group) rank_draft->graph_meta = meta;
    }
}

}  // namespace laoyao::infer
