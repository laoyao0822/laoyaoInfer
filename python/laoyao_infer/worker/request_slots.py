"""Stable request slot table with GPU-resident last_sampled_token and sampling state."""

from __future__ import annotations

import math
import secrets
from typing import Optional, Sequence

import torch

from laoyao_infer.ipc.wire_codec import SamplingParams
from laoyao_infer.layers.sampler import SamplingMetadata


def _validate_sampling_params(sp: SamplingParams) -> None:
    if not math.isfinite(sp.temperature) or sp.temperature < 0.0:
        raise ValueError(f"sampling.temperature must be finite and >= 0, got {sp.temperature}")
    if not math.isfinite(sp.top_p) or not (0.0 < sp.top_p <= 1.0):
        raise ValueError(f"sampling.top_p must be finite and in (0, 1], got {sp.top_p}")
    if sp.top_k < 0:
        raise ValueError(f"sampling.top_k must be >= 0, got {sp.top_k}")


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

        # 每槽 GPU 采样参数缓冲与轻量 CPU 标量镜像（支持零同步四档 AOT 分发）。
        self._temperatures = torch.zeros((max_reqs + 1,), dtype=torch.float32, device=device)
        self._top_p = torch.ones((max_reqs + 1,), dtype=torch.float32, device=device)
        self._top_k = torch.zeros((max_reqs + 1,), dtype=torch.int32, device=device)
        self._seeds = torch.zeros((max_reqs + 1,), dtype=torch.int64, device=device)
        self._eff_temp_cpu: list[float] = [0.0] * (max_reqs + 1)
        self._top_p_cpu: list[float] = [1.0] * (max_reqs + 1)
        self._top_k_cpu: list[int] = [0] * (max_reqs + 1)

    @property
    def active_count(self) -> int:
        return len(self._id_to_slot)

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: Sequence[int],
        initial_decode_token: Optional[int] = None,
        sampling: Optional[SamplingParams] = None,
    ) -> int:
        if request_id in self._id_to_slot:
            raise ValueError(f"duplicate active request_id: {request_id}")
        if not self._free_slots:
            raise RuntimeError(f"RequestSlots capacity exceeded (max_reqs={self.max_reqs})")
        sp = sampling if sampling is not None else SamplingParams()
        _validate_sampling_params(sp)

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

        # top_k == 1 数学等价于 Greedy，归一到 eff_temp = 0.0 让混批仍可命中单遍快路径。
        eff_temp = 0.0 if (sp.temperature == 0.0 or sp.top_k == 1) else float(sp.temperature)
        eff_top_p = float(sp.top_p)
        eff_top_k = 0 if eff_temp == 0.0 else int(sp.top_k)
        seed = int(sp.seed) if sp.seed is not None else secrets.randbits(63)

        self._eff_temp_cpu[slot] = eff_temp
        self._top_p_cpu[slot] = eff_top_p
        self._top_k_cpu[slot] = eff_top_k
        self._temperatures[slot] = eff_temp
        self._top_p[slot] = eff_top_p
        self._top_k[slot] = eff_top_k
        self._seeds[slot] = seed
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
            self._eff_temp_cpu[slot] = 0.0
            self._top_p_cpu[slot] = 1.0
            self._top_k_cpu[slot] = 0
            self._free_slots.append(slot)
            freed.append(slot)
        if freed:
            idx = torch.tensor(freed, dtype=torch.long, device=self.device)
            self.last_sampled_token.index_fill_(0, idx, 0)
            self._temperatures.index_fill_(0, idx, 0.0)
            self._top_p.index_fill_(0, idx, 1.0)
            self._top_k.index_fill_(0, idx, 0)
            self._seeds.index_fill_(0, idx, 0)
        return freed

    def prompt_len(self, slot: int) -> int:
        return self._prompt_lens[slot]

    def get_prompt_slice(self, slot: int, begin: int, end: int) -> list[int]:
        return self._prompts[slot][begin:end]

    def sampling_metadata(
        self,
        sampled_req_slots: Sequence[int],
        sampled_positions: Sequence[int],
    ) -> SamplingMetadata:
        all_greedy = True
        any_top_p = False
        any_top_k = False
        for slot in sampled_req_slots:
            if self._eff_temp_cpu[slot] > 0.0:
                all_greedy = False
                if self._top_k_cpu[slot] > 0:
                    any_top_k = True
                if self._top_p_cpu[slot] < 1.0:
                    any_top_p = True
        if all_greedy:
            return SamplingMetadata(all_greedy=True)

        idx = torch.tensor(sampled_req_slots, dtype=torch.long, device=self.device)
        temps = self._temperatures.index_select(0, idx)
        seeds = self._seeds.index_select(0, idx)
        positions = torch.tensor(sampled_positions, dtype=torch.int32, device=self.device)
        top_p = self._top_p.index_select(0, idx) if (any_top_p or any_top_k) else None
        top_k = self._top_k.index_select(0, idx) if any_top_k else None
        return SamplingMetadata(
            all_greedy=False,
            any_top_p=any_top_p,
            any_top_k=any_top_k,
            temperatures=temps,
            top_p=top_p,
            top_k=top_k,
            seeds=seeds,
            positions=positions,
        )

    def update_sampled_tokens(self, req_slots: Sequence[int], sampled_tokens: torch.Tensor) -> None:
        if not req_slots:
            return
        idx = torch.tensor(req_slots, dtype=torch.long, device=self.device)
        self.last_sampled_token.index_copy_(0, idx, sampled_tokens.to(dtype=torch.int32, device=self.device))
