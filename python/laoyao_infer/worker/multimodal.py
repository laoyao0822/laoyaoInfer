"""Worker-side multimodal embedding cache, PCP-parallel vision encoding, and inputs_embeds splicing."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

import torch
import torch.distributed as dist

from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.distributed.pcp_layout import PcpStepLayout, zigzag_segment
from laoyao_infer.ipc.wire_codec import CachedRequestExec, NewRequestExec
from laoyao_infer.models.kimi_k3_vision import KimiK3VisionTower
from laoyao_infer.multimodal.payload import PrecomputedEmbedsPayload, VisionPatchesPayload, decode_payload
from laoyao_infer.worker.forward_context import StepBatch

_DEFAULT_EMBED_CACHE_BYTES = 512 * 1024 * 1024  # 512 MiB (~35 high-res 1024-token BF16 images)


@dataclass
class _CacheEntry:
    tensor: torch.Tensor
    nbytes: int
    pin_count: int = 0


class MultimodalEmbedCache:
    """GPU LRU cache of projected vision embeddings keyed by 32-byte `mm_hash`, with active-request pinning."""

    def __init__(self, max_bytes: int = _DEFAULT_EMBED_CACHE_BYTES) -> None:
        if max_bytes <= 0:
            raise ValueError(f"MultimodalEmbedCache max_bytes must be positive, got {max_bytes}")
        self.max_bytes = int(max_bytes)
        self._entries: OrderedDict[bytes, _CacheEntry] = OrderedDict()
        self._used_bytes = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, mm_hash: bytes) -> bool:
        return mm_hash in self._entries

    def get(self, mm_hash: bytes) -> Optional[torch.Tensor]:
        entry = self._entries.get(mm_hash)
        if entry is None:
            return None
        self._entries.move_to_end(mm_hash)
        return entry.tensor

    def put(self, mm_hash: bytes, embed: torch.Tensor, *, pin: bool = False) -> torch.Tensor:
        existing = self._entries.get(mm_hash)
        if existing is not None:
            if pin:
                existing.pin_count += 1
            self._entries.move_to_end(mm_hash)
            return existing.tensor
        nbytes = int(embed.numel() * embed.element_size())
        self._entries[mm_hash] = _CacheEntry(tensor=embed, nbytes=nbytes, pin_count=1 if pin else 0)
        self._used_bytes += nbytes
        self._evict()
        return embed

    def pin(self, mm_hash: bytes) -> None:
        entry = self._entries.get(mm_hash)
        if entry is None:
            raise KeyError("cannot pin uncached mm_hash")
        entry.pin_count += 1
        self._entries.move_to_end(mm_hash)

    def unpin(self, mm_hash: bytes) -> None:
        entry = self._entries.get(mm_hash)
        if entry is None or entry.pin_count <= 0:
            raise RuntimeError("unbalanced unpin on MultimodalEmbedCache")
        entry.pin_count -= 1
        self._evict()

    def _evict(self) -> None:
        if self._used_bytes <= self.max_bytes:
            return
        for key in list(self._entries.keys()):
            if self._used_bytes <= self.max_bytes:
                break
            entry = self._entries[key]
            if entry.pin_count > 0:
                continue
            self._used_bytes -= entry.nbytes
            del self._entries[key]

    def clear(self) -> None:
        self._entries.clear()
        self._used_bytes = 0


@dataclass
class _TrackedSpan:
    mm_hash: bytes
    offset: int
    length: int
    payload: Optional[bytes]
    pinned: bool = False


class MultimodalRuntime:
    """Manages per-request multimodal spans, GPU embedding cache, PCP-parallel vision encode, and splice."""

    def __init__(
        self,
        vision_tower: Optional[KimiK3VisionTower],
        *,
        media_placeholder_token_id: Optional[int],
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
        cache_max_bytes: int = _DEFAULT_EMBED_CACHE_BYTES,
    ) -> None:
        self.vision_tower = vision_tower
        self.media_placeholder_token_id = media_placeholder_token_id
        self.hidden_size = int(hidden_size)
        self.dtype = dtype
        self.device = device
        self.cache = MultimodalEmbedCache(max_bytes=cache_max_bytes)
        self._slot_spans: dict[int, list[_TrackedSpan]] = {}

    @property
    def has_active_requests(self) -> bool:
        return bool(self._slot_spans)

    def register_request(self, slot: int, req: NewRequestExec) -> None:
        if not req.multimodal_items:
            return
        if self.vision_tower is None:
            raise ValueError(
                f"request {req.request_id} carries multimodal_items, but this worker has no vision encoder loaded"
            )
        if self.media_placeholder_token_id is None:
            raise ValueError("vision model missing media_placeholder_token_id")

        prompt = req.prompt_token_ids
        prompt_len = len(prompt)
        pad_id = self.media_placeholder_token_id
        tracked: list[_TrackedSpan] = []
        prev_end = 0
        for mm in req.multimodal_items:
            if len(mm.mm_hash) != 32:
                raise ValueError(f"request {req.request_id} multimodal mm_hash must be 32 bytes, got {len(mm.mm_hash)}")
            if mm.length <= 0 or mm.offset < prev_end or mm.offset + mm.length > prompt_len:
                raise ValueError(
                    f"request {req.request_id} invalid multimodal span [{mm.offset}, {mm.offset + mm.length}) "
                    f"for prompt_len={prompt_len}"
                )
            prev_end = mm.offset + mm.length
            if any(prompt[pos] != pad_id for pos in range(mm.offset, mm.offset + mm.length)):
                raise ValueError(
                    f"request {req.request_id} multimodal span [{mm.offset}, {mm.offset + mm.length}) "
                    f"contains non-placeholder token (expected {pad_id})"
                )
            if mm.mm_hash in self.cache:
                self.cache.pin(mm.mm_hash)
                tracked.append(_TrackedSpan(mm.mm_hash, mm.offset, mm.length, payload=None, pinned=True))
            else:
                if not mm.payload:
                    raise ValueError(f"request {req.request_id} uncached multimodal item has empty payload")
                tracked.append(_TrackedSpan(mm.mm_hash, mm.offset, mm.length, payload=mm.payload, pinned=False))

        self._slot_spans[slot] = tracked

    def free_slots(self, slots: Sequence[int]) -> None:
        if not self._slot_spans:
            return
        for slot in slots:
            spans = self._slot_spans.pop(slot, None)
            if not spans:
                continue
            for sp in spans:
                if sp.pinned:
                    self.cache.unpin(sp.mm_hash)
                    sp.pinned = False

    def clear(self) -> None:
        self._slot_spans.clear()
        self.cache.clear()

    def _encode_missing(self, jobs: list[tuple[bytes, int, bytes]]) -> None:
        assert self.vision_tower is not None
        vision_jobs: list[tuple[bytes, int, VisionPatchesPayload]] = []

        for mm_hash, expected_len, raw_payload in jobs:
            decoded = decode_payload(raw_payload)
            if isinstance(decoded, PrecomputedEmbedsPayload):
                if decoded.embeds.shape != (expected_len, self.hidden_size):
                    raise ValueError(
                        f"precomputed multimodal embeds shape {tuple(decoded.embeds.shape)} "
                        f"!= expected {(expected_len, self.hidden_size)}"
                    )
                embed_gpu = decoded.embeds.to(device=self.device, dtype=self.dtype)
                self.cache.put(mm_hash, embed_gpu, pin=True)
            else:
                assert isinstance(decoded, VisionPatchesPayload)
                if decoded.patch_size != self.vision_tower.patch_size:
                    raise ValueError(
                        f"vision payload patch_size {decoded.patch_size} != model patch_size {self.vision_tower.patch_size}"
                    )
                derived_tokens = self.vision_tower.expected_output_tokens(decoded.grid_thw)
                if derived_tokens != expected_len:
                    raise ValueError(
                        f"vision grid_thw {decoded.grid_thw} produces {derived_tokens} tokens, "
                        f"expected span length {expected_len}"
                    )
                vision_jobs.append((mm_hash, expected_len, decoded))

        if not vision_jobs:
            return

        ps = get_parallel_state()
        if ps.cp_size > 1:
            assert ps.cp_group is not None
            my_indices = [i for i in range(len(vision_jobs)) if (i % ps.cp_size) == ps.cp_rank]
            local_results: dict[int, torch.Tensor] = {}
            if my_indices:
                my_pixels = [vision_jobs[i][2].pixel_values for i in my_indices]
                my_grids = [vision_jobs[i][2].grid_thw for i in my_indices]
                pix_gpu = (
                    my_pixels[0] if len(my_pixels) == 1 else torch.cat(my_pixels, dim=0)
                ).to(device=self.device, dtype=self.dtype)
                encoded_list = self.vision_tower(pix_gpu, my_grids)
                for idx, feat in zip(my_indices, encoded_list):
                    local_results[idx] = feat.contiguous()

            for idx, (mm_hash, expected_len, _) in enumerate(vision_jobs):
                owner_global_rank = ps.cp_ranks[idx % ps.cp_size]
                if idx in local_results:
                    buf = local_results[idx]
                else:
                    buf = torch.empty((expected_len, self.hidden_size), dtype=self.dtype, device=self.device)
                dist.broadcast(buf, src=owner_global_rank, group=ps.cp_group)
                self.cache.put(mm_hash, buf, pin=True)
            return

        all_pixels = [p.pixel_values for _, _, p in vision_jobs]
        all_grids = [p.grid_thw for _, _, p in vision_jobs]
        pix_gpu = (all_pixels[0] if len(all_pixels) == 1 else torch.cat(all_pixels, dim=0)).to(
            device=self.device, dtype=self.dtype
        )
        encoded_list = self.vision_tower(pix_gpu, all_grids)
        for (mm_hash, _, _), feat in zip(vision_jobs, encoded_list):
            self.cache.put(mm_hash, feat.contiguous(), pin=True)

    def build_inputs_embeds(
        self,
        items: Sequence[tuple[Union[NewRequestExec, CachedRequestExec], int]],
        exec_batch: StepBatch,
        embed_tokens_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        pcp_layout: Optional[PcpStepLayout] = None,
    ) -> Optional[torch.Tensor]:
        """Build `inputs_embeds` for `exec_batch` when any active request has multimodal overlaps; else None."""
        if not self._slot_spans:
            return None

        # 1. 基于全请求逻辑区间 [req.begin, req.end) 收集重叠跨度（所有 CP rank 完全一致，确保集合通信锁步）。
        active_spans: list[_TrackedSpan] = []
        missing_jobs: list[tuple[bytes, int, bytes]] = []
        seen_missing: set[bytes] = set()

        for req, slot in items:
            spans = self._slot_spans.get(slot)
            if not spans:
                continue
            for sp in spans:
                if sp.offset < req.end and sp.offset + sp.length > req.begin:
                    active_spans.append(sp)
                    if sp.mm_hash not in self.cache and sp.mm_hash not in seen_missing:
                        if sp.payload is None:
                            raise RuntimeError("uncached multimodal span missing payload")
                        seen_missing.add(sp.mm_hash)
                        missing_jobs.append((sp.mm_hash, sp.length, sp.payload))

        if not active_spans:
            return None

        # 2. 编码本步缺失图像（带临时 pin 防同批超限淘汰），转交请求槽位 pin 并释放原始 payload。
        if missing_jobs:
            self._encode_missing(missing_jobs)
        for sp in active_spans:
            if not sp.pinned:
                self.cache.pin(sp.mm_hash)
                sp.pinned = True
                sp.payload = None
        for mm_hash, _, _ in missing_jobs:
            self.cache.unpin(mm_hash)

        # 3. 仅在本地 exec_batch（PCP 下为 1/CP 长度）上做文本 embedding 并按段原地替换，绝不分配全局张量。
        inputs_embeds = embed_tokens_fn(exec_batch.input_ids)
        local_segments: list[tuple[int, int, int, int]] = []  # (row_base, seg_begin, seg_end, slot)
        row_cursor = 0
        if pcp_layout is None:
            for req, slot in items:
                q_len = req.end - req.begin
                local_segments.append((row_cursor, req.begin, req.end, slot))
                row_cursor += q_len
        else:
            cp_rank = pcp_layout.cp_rank
            cp_size = pcp_layout.cp_size
            for req, slot in items:
                seg = zigzag_segment(req.begin, req.end, cp_rank, cp_size)
                for sb, se in ((seg.seg0_begin, seg.seg0_end), (seg.seg1_begin, seg.seg1_end)):
                    if se > sb:
                        local_segments.append((row_cursor, sb, se, slot))
                        row_cursor += se - sb

        for row_base, seg_begin, seg_end, slot in local_segments:
            spans = self._slot_spans.get(slot)
            if not spans:
                continue
            for sp in spans:
                ov_lo = max(seg_begin, sp.offset)
                ov_hi = min(seg_end, sp.offset + sp.length)
                if ov_lo >= ov_hi:
                    continue
                embed = self.cache.get(sp.mm_hash)
                if embed is None:
                    raise RuntimeError("pinned multimodal embedding missing from cache")
                dst_lo = row_base + (ov_lo - seg_begin)
                src_lo = ov_lo - sp.offset
                count = ov_hi - ov_lo
                inputs_embeds[dst_lo : dst_lo + count].copy_(embed[src_lo : src_lo + count])

        return inputs_embeds
