"""Focused unit tests for multimodal payload codec, processor, cache, runtime, and MoonViT3d parity."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable
from unittest.mock import patch

import laoyao_ops
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from laoyao_infer.distributed.pcp_layout import PcpStepLayout, zigzag_segment
from laoyao_infer.ipc.wire_codec import CachedRequestExec, MultimodalItem, NewRequestExec
from laoyao_infer.models.kimi_k3_vision import KimiK3VisionTower, _1d_sincos_pos_embed
from laoyao_infer.multimodal.kimi_k3_processor import KimiK3VisionProcessor, navit_resize_image
from laoyao_infer.multimodal.payload import (
    PrecomputedEmbedsPayload,
    VisionPatchesPayload,
    compute_mm_hash,
    decode_payload,
    encode_kimi_k3_patches,
    encode_precomputed_embeds,
)
from laoyao_infer.worker.forward_context import StepBatch
from laoyao_infer.worker.multimodal import MultimodalEmbedCache, MultimodalRuntime


def _assert_raises(exc_type: type[BaseException], fn: Callable[[], object], match: str = "") -> None:
    try:
        fn()
    except exc_type as exc:
        if match and match not in str(exc):
            raise AssertionError(f"expected error containing {match!r}, got {str(exc)!r}") from exc
        return
    raise AssertionError(f"expected {exc_type.__name__} to be raised")


def test_payload_codec_roundtrip_and_fail_fast() -> None:
    pixels = torch.randn((16, 3, 14, 14), dtype=torch.bfloat16)
    raw = encode_kimi_k3_patches(pixels, (1, 4, 4))
    dec = decode_payload(raw)
    assert isinstance(dec, VisionPatchesPayload)
    assert dec.grid_thw == (1, 4, 4)
    assert dec.patch_size == 14
    assert torch.equal(dec.pixel_values, pixels)
    assert len(compute_mm_hash(raw)) == 32
    assert compute_mm_hash(raw) == compute_mm_hash(raw)

    embeds = torch.randn((8, 64), dtype=torch.float32)
    raw_e = encode_precomputed_embeds(embeds)
    dec_e = decode_payload(raw_e)
    assert isinstance(dec_e, PrecomputedEmbedsPayload)
    assert torch.equal(dec_e.embeds, embeds)

    _assert_raises(ValueError, lambda: decode_payload(b""))
    _assert_raises(ValueError, lambda: decode_payload(b"\x7f" + raw[1:]))
    _assert_raises(ValueError, lambda: decode_payload(raw[:-4]))


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + (ord(ch) % 50) for ch in text]


def test_kimi_k3_processor_resize_and_prompt_expansion() -> None:
    rc = navit_resize_image(
        100,
        50,
        patch_size=14,
        merge_kernel_size=2,
        in_patch_limit=65536,
        patch_limit_on_one_side=512,
    )
    assert rc["new_width"] == 100 and rc["new_height"] == 50
    assert (rc["new_width"] + rc["pad_width"]) % 28 == 0
    assert (rc["new_height"] + rc["pad_height"]) % 28 == 0
    assert rc["num_tokens"] == ((100 + rc["pad_width"]) // 28) * ((50 + rc["pad_height"]) // 28)

    proc = KimiK3VisionProcessor()
    rgba = Image.fromarray(np.full((56, 84, 4), [200, 100, 50, 128], dtype=np.uint8), mode="RGBA")
    rgb = Image.fromarray(np.full((28, 28, 3), [10, 20, 30], dtype=np.uint8), mode="RGB")
    tok = _FakeTokenizer()
    tokens, items = proc.prepare_prompt(
        "A<|kimi_image_placeholder|>B<|kimi_image_placeholder|>C",
        [rgba, rgb],
        tok,
    )
    assert len(items) == 2
    assert items[0].length == 6  # (56/28) * (84/28)
    assert items[1].length == 1  # (28/28) * (28/28)
    assert items[0].mm_hash != items[1].mm_hash
    for item in items:
        assert all(t == proc.media_placeholder_token_id for t in tokens[item.offset : item.offset + item.length])
        dec = decode_payload(item.payload)
        assert isinstance(dec, VisionPatchesPayload)
        _, h, w = dec.grid_thw
        assert (h // 2) * (w // 2) == item.length


def test_embed_cache_lru_and_pinning() -> None:
    cache = MultimodalEmbedCache(max_bytes=16)  # holds two 4-element bf16 tensors (8 bytes each)
    h1, h2, h3 = b"\x01" * 32, b"\x02" * 32, b"\x03" * 32
    t1 = torch.ones((4,), dtype=torch.bfloat16)
    t2 = torch.full((4,), 2.0, dtype=torch.bfloat16)
    t3 = torch.full((4,), 3.0, dtype=torch.bfloat16)

    cache.put(h1, t1, pin=True)
    cache.put(h2, t2, pin=False)
    cache.put(h3, t3, pin=False)
    # h1 is pinned so h2 must be evicted instead of h1.
    assert h1 in cache and h3 in cache and h2 not in cache
    assert cache.used_bytes == 16

    cache.unpin(h1)
    h4 = b"\x04" * 32
    cache.put(h4, torch.zeros((4,), dtype=torch.bfloat16), pin=False)
    assert h1 not in cache and h3 in cache and h4 in cache


class _CountingVisionTower:
    patch_size = 14

    def __init__(self, hidden: int) -> None:
        self.hidden = hidden
        self.calls = 0

    def expected_output_tokens(self, grid_thw: tuple[int, int, int]) -> int:
        _, h, w = grid_thw
        return (h // 2) * (w // 2)

    def __call__(self, pixel_values: torch.Tensor, grid_thws: list[tuple[int, int, int]]) -> list[torch.Tensor]:
        self.calls += 1
        out: list[torch.Tensor] = []
        cursor = 0
        for t, h, w in grid_thws:
            n_patches = t * h * w
            n_tok = (h // 2) * (w // 2)
            val = float(pixel_values[cursor : cursor + n_patches].float().mean().item())
            base = torch.arange(n_tok, dtype=pixel_values.dtype, device=pixel_values.device).unsqueeze(1)
            out.append((base + val).expand(n_tok, self.hidden).contiguous())
            cursor += n_patches
        return out


def _make_batch(tokens: list[int], positions: list[int]) -> StepBatch:
    t = len(tokens)
    return StepBatch(
        input_ids=torch.tensor(tokens, dtype=torch.long),
        positions=torch.tensor(positions, dtype=torch.int32),
        req_slots=torch.tensor([1], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, t], dtype=torch.int32),
        seq_lens=torch.tensor([positions[-1] + 1 if positions else 0], dtype=torch.int32),
        logits_indices=torch.empty((0,), dtype=torch.long),
        q_lens_cpu=[t],
        seq_lens_cpu=[positions[-1] + 1 if positions else 0],
        req_slots_cpu=[1],
        is_decode=False,
    )


def test_multimodal_runtime_chunked_cache_pcp_and_fail_fast() -> None:
    hidden = 8
    pad_id = 163605
    tower = _CountingVisionTower(hidden)
    rt = MultimodalRuntime(
        tower,  # type: ignore[arg-type]
        media_placeholder_token_id=pad_id,
        hidden_size=hidden,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        cache_max_bytes=64,  # intentionally tiny to verify batch temporary pin safety
    )
    pix = torch.full((16, 3, 14, 14), 1.5, dtype=torch.bfloat16)  # grid (1, 4, 4) -> 4 tokens
    payload = encode_kimi_k3_patches(pix, (1, 4, 4))
    mm_hash = compute_mm_hash(payload)

    # Prompt len 10, image spans [4, 8), split across Chunk 1 [0, 6) and Chunk 2 [6, 10).
    prompt = [1, 2, 3, 4, pad_id, pad_id, pad_id, pad_id, 9, 10]
    new_req = NewRequestExec(
        request_id="r1",
        prompt_token_ids=prompt,
        begin=0,
        end=6,
        multimodal_items=[MultimodalItem(mm_hash=mm_hash, offset=4, length=4, payload=payload)],
    )
    rt.register_request(1, new_req)

    def embed_fn(ids: torch.Tensor) -> torch.Tensor:
        return ids.to(torch.bfloat16).unsqueeze(1).expand(-1, hidden).clone()

    # Chunk 1 [0, 6): encodes once, replaces rows [4, 6) with image rows [0, 2).
    emb1 = rt.build_inputs_embeds([(new_req, 1)], _make_batch(prompt[:6], list(range(6))), embed_fn)
    assert emb1 is not None and tower.calls == 1
    assert torch.equal(emb1[0], torch.full((hidden,), 1.0, dtype=torch.bfloat16))
    assert torch.equal(emb1[4], torch.full((hidden,), 1.5, dtype=torch.bfloat16))
    assert torch.equal(emb1[5], torch.full((hidden,), 2.5, dtype=torch.bfloat16))

    # Chunk 2 [6, 10): hits pinned cache (0 new vision calls), replaces rows [0, 2) with image rows [2, 4).
    cached_req = CachedRequestExec(request_id="r1", begin=6, end=10)
    emb2 = rt.build_inputs_embeds([(cached_req, 1)], _make_batch(prompt[6:], list(range(6, 10))), embed_fn)
    assert emb2 is not None and tower.calls == 1
    assert torch.equal(emb2[0], torch.full((hidden,), 3.5, dtype=torch.bfloat16))
    assert torch.equal(emb2[1], torch.full((hidden,), 4.5, dtype=torch.bfloat16))
    assert torch.equal(emb2[2], torch.full((hidden,), 9.0, dtype=torch.bfloat16))

    # PCP Zigzag local splice (cp_size=2): verify rank 0 & rank 1 reassemble identically to global.
    full_req = CachedRequestExec(request_id="r1", begin=0, end=10)
    global_emb = rt.build_inputs_embeds([(full_req, 1)], _make_batch(prompt, list(range(10))), embed_fn)
    assert global_emb is not None and tower.calls == 1
    for cp_rank in (0, 1):
        seg = zigzag_segment(0, 10, cp_rank, 2)
        local_pos = list(range(seg.seg0_begin, seg.seg0_end)) + list(range(seg.seg1_begin, seg.seg1_end))
        local_ids = [prompt[p] for p in local_pos]
        layout = PcpStepLayout(
            cp_rank=cp_rank,
            cp_size=2,
            padded_local_tokens=len(local_pos),
            local_valid_tokens=len(local_pos),
            total_global_tokens=10,
            local_is_padding=torch.zeros((len(local_pos),), dtype=torch.bool),
            local_positions=torch.tensor(local_pos, dtype=torch.int32),
            local_q_token_to_seq=torch.zeros((len(local_pos),), dtype=torch.int32),
            restore_idx=torch.empty((0,), dtype=torch.int64),
            scatter_dst_idx=torch.empty((0,), dtype=torch.int32),
        )
        local_emb = rt.build_inputs_embeds(
            [(full_req, 1)], _make_batch(local_ids, local_pos), embed_fn, pcp_layout=layout
        )
        assert local_emb is not None
        expected = global_emb[torch.tensor(local_pos, dtype=torch.long)]
        assert torch.equal(local_emb, expected)

    rt.free_slots([1])
    assert not rt.has_active_requests

    # Fail-fast checks: pure-text model and bad placeholder token.
    text_only_rt = MultimodalRuntime(
        None, media_placeholder_token_id=None, hidden_size=hidden, dtype=torch.bfloat16, device=torch.device("cpu")
    )
    _assert_raises(ValueError, lambda: text_only_rt.register_request(1, new_req), match="no vision encoder")

    bad_prompt_req = NewRequestExec(
        request_id="r-bad",
        prompt_token_ids=[1] * 10,
        begin=0,
        end=10,
        multimodal_items=[MultimodalItem(mm_hash=mm_hash, offset=4, length=4, payload=payload)],
    )
    _assert_raises(ValueError, lambda: rt.register_request(2, bad_prompt_req), match="non-placeholder")


def _reference_moonvit_forward(
    weights: dict[str, torch.Tensor],
    pixel_values: torch.Tensor,
    grid_thws: list[tuple[int, int, int]],
    num_heads: int,
    qkv_hidden: int,
    proj_eps: float,
) -> list[torch.Tensor]:
    """Pure FP32 reference matching vLLM/HF MoonViT3d (complex 2D RoPE + Conv2d + nn.RMSNorm + PatchMergerV2)."""
    head_dim = qkv_hidden // num_heads
    x = F.conv2d(pixel_values.float(), weights["vision_tower.patch_embed.proj.weight"].float(), stride=(14, 14))
    x = x.reshape(pixel_values.shape[0], -1)

    pos_w = weights["vision_tower.patch_embed.pos_emb.weight"].float()
    max_t = max(t for t, _, _ in grid_thws)
    time_w = _1d_sincos_pos_embed(pos_w.shape[-1], max(4, max_t)).to(device=x.device)
    pos_parts = []
    for t, h, w in grid_thws:
        p2 = (
            F.interpolate(pos_w.permute(2, 0, 1).unsqueeze(0), size=(h, w), mode="bilinear")
            .squeeze(0)
            .permute(1, 2, 0)
            .reshape(h * w, -1)
        )
        p3 = p2 if t == 1 else (p2.unsqueeze(0).repeat(t, 1, 1) + time_w[:t]).reshape(-1, pos_w.shape[-1])
        pos_parts.append(p3)
    x = x + torch.cat(pos_parts, dim=0)

    # Complex 2D RoPE matching Rope2DPosEmbRepeated.
    max_h = max(h for _, h, _ in grid_thws)
    max_w = max(w for _, _, w in grid_thws)
    n = max_h * max_w
    flat = torch.arange(n, device=x.device, dtype=torch.float32)
    x_pos = flat % max_w
    y_pos = flat // max_w
    dim_range = torch.arange(0, head_dim, 4, device=x.device, dtype=torch.float32)[: head_dim // 4]
    freqs = 1.0 / (10000.0 ** (dim_range / head_dim))
    x_cis = torch.polar(torch.ones((n, head_dim // 4), device=x.device), torch.outer(x_pos, freqs))
    y_cis = torch.polar(torch.ones((n, head_dim // 4), device=x.device), torch.outer(y_pos, freqs))
    table = torch.cat([x_cis.unsqueeze(-1), y_cis.unsqueeze(-1)], dim=-1).reshape(max_h, max_w, -1)
    freqs_cis = torch.cat([table[:h, :w].reshape(-1, head_dim // 2).repeat(t, 1) for t, h, w in grid_thws], dim=0)

    eps_vit = float(torch.finfo(torch.float32).eps)
    lengths = [t * h * w for t, h, w in grid_thws]
    num_layers = sum(1 for k in weights if k.endswith(".norm0.weight"))
    for i in range(num_layers):
        p = f"vision_tower.encoder.blocks.{i}"
        h0 = F.rms_norm(x, (x.shape[-1],), weights[f"{p}.norm0.weight"].float(), eps=eps_vit)
        qkv = F.linear(h0, weights[f"{p}.wqkv.weight"].float()).view(x.shape[0], 3, num_heads, head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q_c = torch.view_as_complex(q.reshape(*q.shape[:-1], -1, 2)) * freqs_cis.unsqueeze(1)
        k_c = torch.view_as_complex(k.reshape(*k.shape[:-1], -1, 2)) * freqs_cis.unsqueeze(1)
        q = torch.view_as_real(q_c).flatten(-2)
        k = torch.view_as_real(k_c).flatten(-2)

        outs = []
        off = 0
        for L in lengths:
            o = F.scaled_dot_product_attention(
                q[off : off + L].transpose(0, 1).unsqueeze(0),
                k[off : off + L].transpose(0, 1).unsqueeze(0),
                v[off : off + L].transpose(0, 1).unsqueeze(0),
                is_causal=False,
            )
            outs.append(o.squeeze(0).transpose(0, 1).reshape(L, qkv_hidden))
            off += L
        x = x + F.linear(torch.cat(outs, dim=0), weights[f"{p}.wo.weight"].float())
        h1 = F.rms_norm(x, (x.shape[-1],), weights[f"{p}.norm1.weight"].float(), eps=eps_vit)
        mlp = F.linear(
            F.gelu(F.linear(h1, weights[f"{p}.mlp.fc0.weight"].float()), approximate="tanh"),
            weights[f"{p}.mlp.fc1.weight"].float(),
        )
        x = x + mlp

    x = F.rms_norm(x, (x.shape[-1],), weights["vision_tower.encoder.final_layernorm.weight"].float(), eps=eps_vit)
    results = []
    for seq, (t, h, w) in zip(x.split(lengths, dim=0), grid_thws):
        nh, nw = h // 2, w // 2
        v = seq.view(t, nh, 2, nw, 2, -1)
        v = v.mean(dim=0) if t > 1 else v.squeeze(0)
        merged = v.permute(0, 2, 1, 3, 4).reshape(nh * nw, -1)
        proj = F.linear(
            F.gelu(F.linear(merged, weights["mm_projector.proj.0.weight"].float())),
            weights["mm_projector.proj.2.weight"].float(),
        )
        proj = F.rms_norm(proj, (proj.shape[-1],), weights["mm_projector.post_norm.weight"].float(), eps=proj_eps)
        results.append(proj)
    return results


def test_kimi_k3_vision_tower_numerical_parity_gpu() -> None:
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda", 0)
    gen = torch.Generator(device="cpu").manual_seed(42)

    vcfg = {
        "vt_hidden_size": 128,
        "vt_num_hidden_layers": 2,
        "vt_num_attention_heads": 4,
        "qkv_hidden_size": 256,  # head_dim=64, deliberately != vt_hidden_size like K3.1 Pro (1536 vs 1024)
        "vt_intermediate_size": 256,
        "patch_size": 14,
        "init_pos_emb_height": 8,
        "init_pos_emb_width": 8,
        "init_pos_emb_time": 4,
        "pos_emb_interpolation_mode": "bilinear",
        "pos_emb_type": "divided_fixed",
        "merge_kernel_size": [2, 2],
        "merge_type": "sd2_tpool",
        "mm_projector_type": "patchmergerv2",
        "norm_type": "rmsnorm",
        "mlp_type": "mlp2",
        "attn_bias": False,
        "linear_bias": False,
        "patch_embed_proj_bias": False,
        "projector_hidden_act": "gelu",
        "projector_ln_eps": 1e-5,
        "text_hidden_size": 384,
    }
    tower = KimiK3VisionTower(vcfg, torch.bfloat16, device).eval()

    def rw(shape: tuple[int, ...], scale: float = 0.05) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    weights: dict[str, torch.Tensor] = {
        "vision_tower.patch_embed.proj.weight": rw((128, 3, 14, 14), 0.05),
        "vision_tower.patch_embed.pos_emb.weight": rw((8, 8, 128), 0.05),
        "vision_tower.encoder.final_layernorm.weight": torch.ones((128,), dtype=torch.bfloat16) + rw((128,), 0.05),
        "mm_projector.proj.0.weight": rw((512, 512), 0.05),
        "mm_projector.proj.2.weight": rw((384, 512), 0.05),
        "mm_projector.post_norm.weight": torch.ones((384,), dtype=torch.bfloat16) + rw((384,), 0.05),
    }
    for i in range(2):
        p = f"vision_tower.encoder.blocks.{i}"
        weights[f"{p}.norm0.weight"] = torch.ones((128,), dtype=torch.bfloat16) + rw((128,), 0.05)
        weights[f"{p}.norm1.weight"] = torch.ones((128,), dtype=torch.bfloat16) + rw((128,), 0.05)
        weights[f"{p}.wqkv.weight"] = rw((768, 128), 0.05)
        weights[f"{p}.wo.weight"] = rw((128, 256), 0.05)
        weights[f"{p}.mlp.fc0.weight"] = rw((256, 128), 0.05)
        weights[f"{p}.mlp.fc1.weight"] = rw((128, 256), 0.05)

    for k, v in weights.items():
        tower.load_weight(k, v)
    tower.verify_loaded()

    gpu_weights = {k: v.to(device) for k, v in weights.items()}

    # Test both image-only (2D vision_patch_merge) and mixed image+video (3D temporal mean-pool + counts).
    for label, grid_thws in (
        ("images", [(1, 4, 6), (1, 6, 4)]),
        ("image+video", [(1, 4, 6), (3, 6, 4)]),
    ):
        total_patches = sum(t * h * w for t, h, w in grid_thws)
        pix = torch.randn((total_patches, 3, 14, 14), generator=gen, dtype=torch.bfloat16).to(device)
        with (
            patch("laoyao_ops.varlen_mha_fwd", wraps=laoyao_ops.varlen_mha_fwd) as mha_spy,
            patch("laoyao_ops.fused_add_rmsnorm", wraps=laoyao_ops.fused_add_rmsnorm) as norm_spy,
            patch("laoyao_ops.gelu", wraps=laoyao_ops.gelu) as gelu_spy,
            patch("laoyao_ops.vision_patch_merge", wraps=laoyao_ops.vision_patch_merge) as merge_spy,
        ):
            actual = tower(pix, grid_thws)
            assert mha_spy.call_count == 2
            assert norm_spy.call_count == 4
            assert gelu_spy.call_count == 3
            assert merge_spy.call_count == 1
        ref = _reference_moonvit_forward(gpu_weights, pix, grid_thws, num_heads=4, qkv_hidden=256, proj_eps=1e-5)

        assert len(actual) == len(grid_thws)
        for out_a, out_r in zip(actual, ref):
            assert out_a.shape == out_r.shape
            cos = F.cosine_similarity(out_a.float().flatten(), out_r.float().flatten(), dim=0).item()
            max_diff = (out_a.float() - out_r.float()).abs().max().item()
            assert cos > 0.9999, f"{label} cosine similarity too low: {cos}"
            assert max_diff < 0.03, f"{label} max_diff too high: {max_diff}"
        print(f"MoonViT3d ({label}) laoyaoOps parity OK: cos={cos:.6f}, max_diff={max_diff:.5f}")


def main() -> None:
    tests = [
        test_payload_codec_roundtrip_and_fail_fast,
        test_kimi_k3_processor_resize_and_prompt_expansion,
        test_embed_cache_lru_and_pinning,
        test_multimodal_runtime_chunked_cache_pcp_and_fail_fast,
        test_kimi_k3_vision_tower_numerical_parity_gpu,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")


if __name__ == "__main__":
    main()
