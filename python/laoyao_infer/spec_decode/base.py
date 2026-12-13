"""Algorithm-agnostic Speculator interface and verification result contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Sequence

import torch

from laoyao_infer.attention.base import AttentionBackend

if TYPE_CHECKING:
    from laoyao_infer.worker.forward_context import StepBatch
    from laoyao_infer.worker.request_slots import RequestSlots


@dataclass
class VerifyResult:
    """GPU outputs of one uniform Q = 1 + K speculative verification step."""

    accepted_tokens: torch.Tensor  # int32 [B, Q], -1 beyond commit_len - 1
    commit_lens: torch.Tensor      # int32 [B], 1 <= commit_len <= Q
    bonus_tokens: torch.Tensor     # int32 [B], last emitted token per request
    confirmed_ends: torch.Tensor   # int32 [B], updated gpu_seq_len after commit


class Speculator(ABC):
    """Plugin interface decoupling ModelRunner from specific draft algorithms (e.g. DSpark)."""

    @property
    @abstractmethod
    def num_speculative_tokens(self) -> int:
        ...

    @property
    def verify_tokens_per_req(self) -> int:
        return 1 + self.num_speculative_tokens

    @property
    def aux_hidden_layer_ids(self) -> tuple[int, ...]:
        """1-indexed Target layer IDs whose post-layer hidden states are tapped."""
        return ()

    @property
    def aux_hidden_size(self) -> int:
        return 0

    @abstractmethod
    def attention_backends(self) -> list[AttentionBackend]:
        """Draft-owned AttentionBackends registered into KVPoolStore and KVTransfer."""

    def profile_workspace_bytes(self, max_reqs: int, max_cg_bs: int) -> int:
        del max_reqs, max_cg_bs
        return 0

    def init_post_kv(self, max_reqs: int, max_model_len: int, page_size: int) -> None:
        del max_reqs, max_model_len, page_size

    def capture_cuda_graphs(self, capture_sizes: Sequence[int], graph_pool: Any) -> None:
        del capture_sizes, graph_pool

    def sync_before_target_step(self) -> None:
        """Ensure any side-stream state commits are visible to the main stream."""

    def on_dummy_decode_step(self) -> None:
        """Lockstep participation on Dummy ranks after a Decode target verify step (e.g. cross-DP KDA commit)."""

    def select_prefill_context_indices(
        self,
        batch: StepBatch,
        slots: RequestSlots,
    ) -> Optional[torch.Tensor]:
        """Optional subset of global prefill token indices needing draft context-KV (`None` = all tokens)."""
        del batch, slots
        return None

    @abstractmethod
    def on_prefill_step(
        self,
        batch: StepBatch,
        hidden_states: torch.Tensor,
        aux_hidden: Optional[torch.Tensor],
        sampled_req_slots: list[int],
        sampled_tokens: Optional[torch.Tensor],
        slots: RequestSlots,
        *,
        selected_indices: Optional[torch.Tensor] = None,
    ) -> None:
        """Update draft context state after a Prefill chunk and optionally draft for finished prompts."""

    @abstractmethod
    def prepare_verify_batch(
        self,
        req_slots_cpu: list[int],
        seq_lens_upper_cpu: list[int],
        slots: RequestSlots,
    ) -> StepBatch:
        """Assemble uniform Q = 1 + K Target Verify inputs from GPU-resident request state."""

    @abstractmethod
    def verify_and_draft(
        self,
        batch: StepBatch,
        hidden_states: torch.Tensor,
        aux_hidden: Optional[torch.Tensor],
        slots: RequestSlots,
        *,
        graph_bs: Optional[int],
        output_rank: int,
    ) -> VerifyResult:
        """Run rejection sampling, commit Target states, and generate next-step draft tokens."""

    def free_requests(self, freed_slots: list[int]) -> None:
        del freed_slots

    def close(self) -> None:
        pass
