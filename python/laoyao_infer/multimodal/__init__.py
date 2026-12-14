"""Multimodal payload codec and preprocessing utilities."""

from laoyao_infer.multimodal.payload import (
    DtypeCode,
    PayloadKind,
    PrecomputedEmbedsPayload,
    VisionPatchesPayload,
    compute_mm_hash,
    decode_payload,
    encode_kimi_k3_patches,
    encode_precomputed_embeds,
)

__all__ = [
    "DtypeCode",
    "PayloadKind",
    "PrecomputedEmbedsPayload",
    "VisionPatchesPayload",
    "compute_mm_hash",
    "decode_payload",
    "encode_kimi_k3_patches",
    "encode_precomputed_embeds",
]
