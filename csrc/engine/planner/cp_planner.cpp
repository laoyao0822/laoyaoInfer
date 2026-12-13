#include "engine/planner/cp_planner.h"

#include "engine/topology/parallel_topology.h"

#include <algorithm>
#include <stdexcept>

namespace laoyao::infer {
namespace {

// 计算长度 len 的区间按 2*cp_size 块 Zigzag（DualChunkSwap）镜像切分后，分配给 cp_rank 的本地 token 数。
std::size_t zigzag_local_tokens(std::size_t len, std::size_t cp_rank, std::size_t cp_size) {
    if (len == 0) return 0;
    const auto num_chunks = 2 * cp_size;
    const auto q = len / num_chunks;
    const auto rem = len % num_chunks;
    const auto c0 = cp_rank;
    const auto c1 = num_chunks - 1 - cp_rank;
    return (q + (c0 < rem ? 1 : 0)) + (q + (c1 < rem ? 1 : 0));
}

}  // namespace

void CpPlanner::plan_step(StepPlanDraft& draft) {
    if (!draft.topology) throw std::invalid_argument("StepPlanDraft requires non-null ParallelTopology");
    const auto& topo = *draft.topology;
    const auto& pargs = topo.args();
    if (pargs.cp_size <= 1) return;

    for (std::size_t dp = 0; dp < pargs.dp_size; ++dp) {
        for (std::size_t pp = 0; pp < pargs.pp_size; ++pp) {
            std::size_t max_local = 0;
            bool any_prefill = false;
            for (std::size_t cp = 0; cp < pargs.cp_size; ++cp) {
                const auto& rd = draft.ranks[topo.rank_of(dp, pp, cp, 0)];
                if (!rd.emit || rd.kind == ExecutionKind::Cleanup || rd.kind == ExecutionKind::Dummy) continue;
                if (rd.kind != ExecutionKind::Prefill) {
                    throw std::logic_error("CpPlanner only supports Prefill execution steps");
                }
                any_prefill = true;
                std::size_t local_tokens = 0;
                for (const auto& req : rd.requests) {
                    if (req.end > req.begin) {
                        local_tokens += zigzag_local_tokens(req.end - req.begin, cp, pargs.cp_size);
                    }
                }
                max_local = std::max(max_local, local_tokens);
            }
            if (!any_prefill) continue;
            const CpStepMeta cp_meta{
                .active_cp_size = pargs.cp_size,
                .padded_local_tokens = std::max<std::size_t>(1, max_local),
            };
            for (std::size_t cp = 0; cp < pargs.cp_size; ++cp) {
                for (std::size_t tp = 0; tp < pargs.tp_size; ++tp) {
                    auto& rd = draft.ranks[topo.rank_of(dp, pp, cp, tp)];
                    if (!rd.emit || rd.kind != ExecutionKind::Prefill) continue;
                    if (cp != 0) {
                        for (auto& req : rd.requests) req.sample = false;
                    }
                    rd.cp_meta = cp_meta;
                }
            }
        }
    }
}

}  // namespace laoyao::infer
