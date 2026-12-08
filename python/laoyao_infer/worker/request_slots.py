"""Stable request slot table with GPU-resident last_sampled_token for zero-H2D Decode."""

from __future__ import annotations

from typing import Optional, Sequence

import torch


class RequestSlots:
    """Maps string request_id -> stable integer slot 1..max_reqs (slot 0 reserved as padding sink)."""

    def __init__(self, max_reqs: int, device: torch.device) -> None:
        if max_reqs <= 0:
            raise ValueError("max_reqs must be positive")
        self.max_reqs = max_reqs
        self.device = device
        # Free-list 降序存放，pop() 优先复用低号槽位；0 号槽永久保留作 Dummy / Padding。
        self._free_slots: list[int] = list(range(max_reqs, 0, -1))
        self._id_to_slot: dict[str, int] = {}
        self._prompts: list[list[int]] = [[] for _ in range(max_reqs + 1)]
        self._prompt_lens: list[int] = [0] * (max_reqs + 1)
        self.last_sampled_token = torch.zeros((max_reqs + 1,), dtype=torch.int32, device=device)

    @property
    def active_count(self) -> int:
        return len(self._id_to_slot)

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: Sequence[int],
        initial_decode_token: Optional[int] = None,
    ) -> int:
        if request_id in self._id_to_slot:
            raise ValueError(f"duplicate active request_id: {request_id}")
        if not self._free_slots:
            raise RuntimeError(f"RequestSlots capacity exceeded (max_reqs={self.max_reqs})")
        slot = self._free_slots.pop()
        self._id_to_slot[request_id] = slot
        prompt = list(prompt_token_ids)
        self._prompts[slot] = prompt
        self._prompt_lens[slot] = len(prompt)
        # PD 分离 Decode 实例首步显式注入 Prefill 采样出的首 token；本地 Prefill 请求兜底取末位 prompt token。
        if initial_decode_token is not None:
            init_tok = int(initial_decode_token)
        else:
            init_tok = int(prompt[-1]) if prompt else 0
        self.last_sampled_token[slot] = init_tok
        return slot

    def get_slot(self, request_id: str) -> int:
        slot = self._id_to_slot.get(request_id)
        if slot is None:
            raise KeyError(f"cached request_id not tracked in RequestSlots: {request_id}")
        return slot

    def free_requests(self, finished_request_ids: Sequence[str]) -> list[int]:
        freed: list[int] = []
        for req_id in finished_request_ids:
            slot = self._id_to_slot.pop(req_id, None)
            if slot is None:
                continue
            self._prompts[slot] = []
            self._prompt_lens[slot] = 0
            self._free_slots.append(slot)
            freed.append(slot)
        if freed:
            idx = torch.tensor(freed, dtype=torch.long, device=self.device)
            self.last_sampled_token.index_fill_(0, idx, 0)
        return freed

    def prompt_len(self, slot: int) -> int:
        return self._prompt_lens[slot]

    def get_prompt_slice(self, slot: int, begin: int, end: int) -> list[int]:
        return self._prompts[slot][begin:end]

    def update_sampled_tokens(self, req_slots: Sequence[int], sampled_tokens: torch.Tensor) -> None:
        if not req_slots:
            return
        idx = torch.tensor(req_slots, dtype=torch.long, device=self.device)
        self.last_sampled_token.index_copy_(0, idx, sampled_tokens.to(dtype=torch.int32, device=self.device))
