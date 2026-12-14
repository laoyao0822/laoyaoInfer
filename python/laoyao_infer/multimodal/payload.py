"""Self-describing binary codec for MultimodalItem.payload shared by preprocessors and workers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import hashlib
import struct
from typing import Union

import numpy as np
import torch


class PayloadKind(IntEnum):
    KIMI_K3_VISION_PATCHES = 1
    PRECOMPUTED_EMBEDS = 2


class DtypeCode(IntEnum):
    BF16 = 1
    FP32 = 2
    FP16 = 3


_TORCH_TO_CODE: dict[torch.dtype, DtypeCode] = {
    torch.bfloat16: DtypeCode.BF16,
    torch.float32: DtypeCode.FP32,
    torch.float16: DtypeCode.FP16,
}

_CODE_TO_TORCH: dict[DtypeCode, torch.dtype] = {v: k for k, v in _TORCH_TO_CODE.items()}

_PATCH_HDR = struct.Struct("<BiiiBH")  # 16 bytes: kind, t, h, w, dtype_code, patch_size
_EMBED_HDR = struct.Struct("<BBHII")   # 12 bytes: kind, dtype_code, reserved, rows, hidden


@dataclass(frozen=True, slots=True)
class VisionPatchesPayload:
    grid_thw: tuple[int, int, int]
    patch_size: int
    pixel_values: torch.Tensor  # CPU contiguous [t*h*w, 3, patch_size, patch_size]


@dataclass(frozen=True, slots=True)
class PrecomputedEmbedsPayload:
    embeds: torch.Tensor  # CPU contiguous [rows, hidden]


DecodedPayload = Union[VisionPatchesPayload, PrecomputedEmbedsPayload]


def compute_mm_hash(payload: bytes) -> bytes:
    """Compute canonical 32-byte SHA-256 content fingerprint for a multimodal payload."""
    if not payload:
        raise ValueError("multimodal payload must not be empty when computing mm_hash")
    return hashlib.sha256(payload).digest()


def _tensor_to_bytes(tensor: torch.Tensor) -> tuple[DtypeCode, bytes]:
    code = _TORCH_TO_CODE.get(tensor.dtype)
    if code is None:
        raise ValueError(f"unsupported multimodal payload dtype: {tensor.dtype}")
    cpu = tensor.detach().cpu().contiguous()
    if cpu.dtype == torch.bfloat16:
        raw = cpu.view(torch.uint16).numpy().tobytes()
    else:
        raw = cpu.numpy().tobytes()
    return code, raw


def _bytes_to_tensor(raw: memoryview, dtype_code: int, shape: tuple[int, ...]) -> torch.Tensor:
    try:
        dtype = _CODE_TO_TORCH[DtypeCode(dtype_code)]
    except (ValueError, KeyError) as exc:
        raise ValueError(f"unsupported multimodal payload dtype_code: {dtype_code}") from exc

    elem_bytes = 4 if dtype == torch.float32 else 2
    expected_elems = 1
    for dim in shape:
        expected_elems *= dim
    expected_bytes = expected_elems * elem_bytes
    if len(raw) != expected_bytes:
        raise ValueError(f"multimodal payload byte length mismatch: expected {expected_bytes}, got {len(raw)}")

    if dtype == torch.bfloat16:
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
    np_dtype = np.float32 if dtype == torch.float32 else np.float16
    arr = np.frombuffer(raw, dtype=np_dtype).copy()
    return torch.from_numpy(arr).reshape(shape)


def encode_kimi_k3_patches(
    pixel_values: torch.Tensor,
    grid_thw: tuple[int, int, int],
) -> bytes:
    """Serialize normalized Kimi K3.1 Pro vision patches `[t*h*w, 3, P, P]` to opaque payload bytes."""
    t, h, w = (int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2]))
    if t <= 0 or h <= 0 or w <= 0:
        raise ValueError(f"grid_thw dims must be positive, got {(t, h, w)}")
    if pixel_values.ndim != 4 or pixel_values.shape[1] != 3 or pixel_values.shape[2] != pixel_values.shape[3]:
        raise ValueError(f"expected pixel_values [N, 3, P, P], got {tuple(pixel_values.shape)}")
    if pixel_values.shape[0] != t * h * w:
        raise ValueError(f"pixel_values rows {pixel_values.shape[0]} != t*h*w {t * h * w}")
    patch_size = int(pixel_values.shape[2])
    code, raw = _tensor_to_bytes(pixel_values)
    return _PATCH_HDR.pack(int(PayloadKind.KIMI_K3_VISION_PATCHES), t, h, w, int(code), patch_size) + raw


def encode_precomputed_embeds(embeds: torch.Tensor) -> bytes:
    """Serialize pre-projected vision embeddings `[rows, hidden]` (EPD-ready payload_kind=2)."""
    if embeds.ndim != 2 or embeds.shape[0] <= 0 or embeds.shape[1] <= 0:
        raise ValueError(f"expected 2D non-empty embeds [rows, hidden], got {tuple(embeds.shape)}")
    code, raw = _tensor_to_bytes(embeds)
    return _EMBED_HDR.pack(int(PayloadKind.PRECOMPUTED_EMBEDS), int(code), 0, int(embeds.shape[0]), int(embeds.shape[1])) + raw


def decode_payload(payload: bytes | memoryview) -> DecodedPayload:
    """Decode opaque multimodal payload bytes into typed CPU tensors."""
    mv = memoryview(payload)
    if len(mv) < 1:
        raise ValueError("empty multimodal payload")
    try:
        kind = PayloadKind(mv[0])
    except ValueError as exc:
        raise ValueError(f"unsupported multimodal payload_kind: {mv[0]}") from exc

    if kind == PayloadKind.KIMI_K3_VISION_PATCHES:
        if len(mv) < _PATCH_HDR.size:
            raise ValueError("truncated KimiK3VisionPatches payload header")
        _, t, h, w, dtype_code, patch_size = _PATCH_HDR.unpack_from(mv, 0)
        if t <= 0 or h <= 0 or w <= 0 or patch_size <= 0:
            raise ValueError(f"invalid KimiK3VisionPatches header: thw={(t, h, w)}, patch_size={patch_size}")
        pixels = _bytes_to_tensor(mv[_PATCH_HDR.size :], dtype_code, (t * h * w, 3, patch_size, patch_size))
        return VisionPatchesPayload(grid_thw=(t, h, w), patch_size=patch_size, pixel_values=pixels)

    if len(mv) < _EMBED_HDR.size:
        raise ValueError("truncated PrecomputedEmbeds payload header")
    _, dtype_code, reserved, rows, hidden = _EMBED_HDR.unpack_from(mv, 0)
    if reserved != 0 or rows <= 0 or hidden <= 0:
        raise ValueError(f"invalid PrecomputedEmbeds header: reserved={reserved}, shape={(rows, hidden)}")
    embeds = _bytes_to_tensor(mv[_EMBED_HDR.size :], dtype_code, (rows, hidden))
    return PrecomputedEmbedsPayload(embeds=embeds)
