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
    seq_len_before: torch.Tensor   # int32 [B], gpu_seq_len prior to commit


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

    def supports_unified_cuda_graph(self) -> bool:
        """True when Verify + State Commit + Draft can be captured inside the unified Decode CUDA Graph."""
        return False

    def prepare_graph_verify_batch(
        self,
        bs: int,
        cg_req_slots: torch.Tensor,
        cg_input_ids: torch.Tensor,
        cg_positions: torch.Tensor,
        cg_seq_lens: torch.Tensor,
        cg_slot_valid_mask: torch.Tensor,
        cg_is_padding: torch.Tensor,
        slots: RequestSlots,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Populate static Target Verify buffers on GPU inside CUDA Graph and return `(active, base_len, max_sl)`."""
        raise NotImplementedError(f"{type(self).__name__} does not implement unified CUDA Graph verify prep")

    def run_graph_verify_and_draft(
        self,
        bs: int,
        cg_req_slots: torch.Tensor,
        active: torch.Tensor,
        base_len: torch.Tensor,
        max_sl: torch.Tensor,
        hidden_states: torch.Tensor,
        aux_hidden: Optional[torch.Tensor],
        slots: RequestSlots,
        packed_out: torch.Tensor,
        *,
        output_rank: int,
        hisparse_executors: Sequence[Any] = (),
        all_greedy: bool = False,
    ) -> None:
        """Execute Verify + Reject + async KDA/HiSparse forks + Draft inside the unified Decode CUDA Graph."""
        raise NotImplementedError(f"{type(self).__name__} does not implement unified CUDA Graph verify+draft")

    def sync_before_target_step(self) -> None:
        """Ensure any side-stream state commits are visible to the main stream."""

    @property
    def side_stream_done_event(self) -> Optional[torch.cuda.Event]:
        """Latest recorded GPU event for pending async side-stream state commits, if any."""
        return None

    def on_dummy_decode_step(self) -> None:
        """Lockstep participation on Dummy ranks after a Decode target verify step (e.g. cross-DP KDA commit)."""

    def select_prefill_context_indices_cpu(
        self,
        batch: StepBatch,
        slots: RequestSlots,
    ) -> Optional[torch.Tensor]:
        """Optional CPU int64 subset of global prefill token indices needing draft context-KV (`None` = all)."""
        del batch, slots
        return None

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
        output_rank: int,
    ) -> VerifyResult:
        """Run rejection sampling, commit Target states, and generate next-step draft tokens."""

    def free_requests(self, freed_slots: list[int]) -> None:
        del freed_slots

    def close(self) -> None:
        pass
