"""GPU token sampler with TP broadcast sync."""

from __future__ import annotations

import torch
import torch.nn as nn

from laoyao_infer.distributed.parallel_state import get_parallel_state


class GreedySampler(nn.Module):
    """Greedy argmax sampler syncing sampled token IDs across TP peers on GPU."""

    def forward(self, logits: torch.Tensor, output_rank: int) -> torch.Tensor:
        ps = get_parallel_state()
        if ps.tp_size == 1:
            return torch.argmax(logits, dim=-1).to(torch.int32)
        if ps.rank == output_rank:
            tokens = torch.argmax(logits, dim=-1).to(torch.int32)
        else:
            tokens = torch.empty((logits.shape[0],), dtype=torch.int32, device=logits.device)
        return ps.tp_broadcast(tokens, src_global_rank=output_rank)
