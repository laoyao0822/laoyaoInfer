#include "engine/planner/ep_meta_planner.h"

#include "engine/topology/parallel_topology.h"

#include <algorithm>
#include <stdexcept>

namespace laoyao::infer {

EpMetaPlanner::EpMetaPlanner(std::size_t decode_tokens_per_req) : decode_tokens_per_req_(decode_tokens_per_req) {
    if (decode_tokens_per_req_ == 0) throw std::invalid_argument("EpMetaPlanner requires positive decode_tokens_per_req");
}

void EpMetaPlanner::plan_step(StepPlanDraft& draft) {
    if (!draft.topology) throw std::invalid_argument("StepPlanDraft requires non-null ParallelTopology");
    const auto& topo = *draft.topology;
    const auto& pargs = topo.args();
    const auto group_size = topo.lockstep_group_size();
    if (group_size <= 1) return;

    const auto stage_ranks = pargs.dp_size * pargs.tp_size;
    for (std::size_t pp = 0; pp < pargs.pp_size; ++pp) {
        for (std::size_t cp = 0; cp < pargs.cp_size; ++cp) {
            for (std::size_t base = 0; base < stage_ranks; base += group_size) {
                bool all_decode = true;
                for (std::size_t i = 0; i < group_size; ++i) {
                    const auto idx = base + i;
                    const auto r = topo.rank_of(idx / pargs.tp_size, pp, cp, idx % pargs.tp_size);
                    const auto& rd = draft.ranks[r];
                    if (!rd.emit || rd.kind == ExecutionKind::Cleanup || rd.kind == ExecutionKind::Dummy) continue;
                    if (rd.kind != ExecutionKind::Decode) all_decode = false;
                }
                std::size_t max_chunk = 0;
                for (std::size_t i = 0; i < group_size; ++i) {
                    const auto idx = base + i;
                    const auto r = topo.rank_of(idx / pargs.tp_size, pp, cp, idx % pargs.tp_size);
                    const auto& rd = draft.ranks[r];
                    if (!rd.emit || rd.kind == ExecutionKind::Cleanup) continue;
                    std::size_t local_tokens = 0;
                    if (rd.graph_meta && rd.graph_meta->mode == GraphMode::Full) {
                        local_tokens = rd.graph_meta->padded_tokens;
                    } else if (rd.kind == ExecutionKind::Dummy) {
                        local_tokens = all_decode ? decode_tokens_per_req_ : std::size_t{1};
                    } else if (rd.kind == ExecutionKind::Decode) {
                        local_tokens = rd.requests.size() * decode_tokens_per_req_;
                    } else {
                        for (const auto& req : rd.requests) local_tokens += (req.end - req.begin);
                    }
                    max_chunk = std::max(max_chunk, (local_tokens + pargs.tp_size - 1) / pargs.tp_size);
                }
                if (max_chunk == 0) continue;
                for (std::size_t i = 0; i < group_size; ++i) {
                    const auto idx = base + i;
                    const auto r = topo.rank_of(idx / pargs.tp_size, pp, cp, idx % pargs.tp_size);
                    auto& rd = draft.ranks[r];
                    if (rd.emit && rd.kind != ExecutionKind::Cleanup) {
                        rd.ep_meta = EpStepMeta{.padded_tokens = max_chunk, .is_decode = all_decode};
                    }
                }
            }
        }
    }
}

}  // namespace laoyao::infer
