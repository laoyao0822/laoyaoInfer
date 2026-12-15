"""Kimi K3.1 Pro vision encoder (`MoonViT3d` + `PatchMergerV2`) backed by laoyaoOps SM103 AOT kernels.

Matches the 168 BF16 weights (`vision_tower.*` and `mm_projector.*`, ~0.84 GiB) in
`/mnt/beegfs/models/Kimi-K3.1-Pro` using SM103 AOT `rotary_embedding` (2D RoPE),
`varlen_mha_fwd`, `rmsnorm` / `fused_add_rmsnorm` (H=1024 specialized), in-place `gelu`,
and fused `vision_patch_merge` (`sd2_tpool` spatial gather-concat + temporal mean-pool).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import laoyao_ops
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from laoyao_infer.layers.norm import RMSNorm

_VIT_RMS_EPS = float(torch.finfo(torch.float32).eps)


def _1d_sincos_pos_embed(embed_dim: int, t_size: int) -> torch.Tensor:
    if embed_dim % 2 != 0:
        raise ValueError(f"embed_dim must be even, got {embed_dim}")
    omega = np.arange(embed_dim // 2, dtype=np.float32) / (embed_dim / 2.0)
    omega = 1.0 / (10000.0**omega)
    pos = np.arange(t_size, dtype=np.float32)
    out = np.einsum("m,d->md", pos, omega)
    emb = np.concatenate([np.sin(out), np.cos(out)], axis=1)
    return torch.from_numpy(emb).float().unsqueeze(1)


class _LinearWeight(nn.Module):
    """Lightweight replicated no-bias linear weight matching safetensors shape `[out, in]`."""

    def __init__(self, in_features: int, out_features: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), dtype=dtype, device=device),
            requires_grad=False,
        )

    def load_weight(self, tensor: torch.Tensor) -> None:
        if tensor.shape != self.weight.shape:
            raise ValueError(f"linear weight shape mismatch: expected {tuple(self.weight.shape)}, got {tuple(tensor.shape)}")
        self.weight.data.copy_(tensor.to(dtype=self.weight.dtype, device=self.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class _MoonVision3dPatchEmbed(nn.Module):
    def __init__(
        self,
        out_dim: int,
        patch_size: int,
        pos_emb_height: int,
        pos_emb_width: int,
        pos_emb_time: int,
        interpolation_mode: str,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.pos_emb_height = pos_emb_height
        self.pos_emb_width = pos_emb_width
        self.pos_emb_time = pos_emb_time
        self.interpolation_mode = interpolation_mode

        self.proj_weight = nn.Parameter(
            torch.empty((out_dim, 3, patch_size, patch_size), dtype=dtype, device=device),
            requires_grad=False,
        )
        self.pos_emb_weight = nn.Parameter(
            torch.empty((pos_emb_height, pos_emb_width, out_dim), dtype=dtype, device=device),
            requires_grad=False,
        )
        self._pos_emb_nchw: Optional[torch.Tensor] = None
        self.register_buffer(
            "time_weight",
            _1d_sincos_pos_embed(out_dim, pos_emb_time).to(device=device),
            persistent=False,
        )

    def load_proj_weight(self, tensor: torch.Tensor) -> None:
        if tensor.shape != self.proj_weight.shape:
            raise ValueError(
                f"patch_embed.proj.weight shape mismatch: expected {tuple(self.proj_weight.shape)}, got {tuple(tensor.shape)}"
            )
        self.proj_weight.data.copy_(tensor.to(dtype=self.proj_weight.dtype, device=self.proj_weight.device))

    def load_pos_emb_weight(self, tensor: torch.Tensor) -> None:
        if tensor.shape != self.pos_emb_weight.shape:
            raise ValueError(
                f"patch_embed.pos_emb.weight shape mismatch: expected {tuple(self.pos_emb_weight.shape)}, got {tuple(tensor.shape)}"
            )
        self.pos_emb_weight.data.copy_(tensor.to(dtype=self.pos_emb_weight.dtype, device=self.pos_emb_weight.device))
        self._pos_emb_nchw = self.pos_emb_weight.permute(2, 0, 1).unsqueeze(0).contiguous()

    def _get_pos_embeds(self, grid_thws: Sequence[tuple[int, int, int]]) -> torch.Tensor:
        out_parts: list[torch.Tensor] = []
        base_hw = (self.pos_emb_height, self.pos_emb_width)
        interp_cache: dict[tuple[int, int], torch.Tensor] = {}
        for t, h, w in grid_thws:
            if t > self.pos_emb_time:
                raise ValueError(f"grid time {t} exceeds init_pos_emb_time {self.pos_emb_time}")
            if (h, w) == base_hw:
                pos_2d = self.pos_emb_weight.flatten(end_dim=1)
            else:
                pos_2d = interp_cache.get((h, w))
                if pos_2d is None:
                    nchw = (
                        self._pos_emb_nchw
                        if self._pos_emb_nchw is not None
                        else self.pos_emb_weight.permute(2, 0, 1).unsqueeze(0).contiguous()
                    )
                    pos_2d = (
                        F.interpolate(nchw, size=(h, w), mode=self.interpolation_mode)
                        .squeeze(0)
                        .permute(1, 2, 0)
                        .reshape(h * w, self.out_dim)
                    )
                    interp_cache[(h, w)] = pos_2d
            if t == 1:
                pos_3d = pos_2d
            else:
                pos_3d = (pos_2d.unsqueeze(0).repeat(t, 1, 1) + self.time_weight[:t].to(pos_2d.dtype)).reshape(-1, self.out_dim)
            out_parts.append(pos_3d)
        return out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=0)

    def forward(self, pixel_values: torch.Tensor, grid_thws: Sequence[tuple[int, int, int]]) -> torch.Tensor:
        x = F.linear(
            pixel_values.to(dtype=self.proj_weight.dtype).reshape(pixel_values.shape[0], -1),
            self.proj_weight.reshape(self.out_dim, -1),
        )
        return x + self._get_pos_embeds(grid_thws)


class _Rope2DCache(nn.Module):
    """Exact 2D RoPE frequency table builder producing `[T, head_dim]` FP32 cos/sin for `laoyao_ops.rotary_embedding`."""

    def __init__(self, head_dim: int, max_side: int, theta_base: float, device: torch.device) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"2D RoPE head_dim must be divisible by 4, got {head_dim}")
        self.head_dim = head_dim
        self.max_side = max_side
        dim_range = torch.arange(0, head_dim, 4, device=device, dtype=torch.float32)[: head_dim // 4]
        inv_freq = 1.0 / (theta_base ** (dim_range / head_dim))
        coords = torch.arange(max_side, device=device, dtype=torch.float32)
        angles = torch.outer(coords, inv_freq)  # [max_side, head_dim // 4]
        self.register_buffer("cos_1d", angles.cos(), persistent=False)
        self.register_buffer("sin_1d", angles.sin(), persistent=False)

    def build_cos_sin(self, grid_thws: Sequence[tuple[int, int, int]]) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        half = self.head_dim // 2
        qtr = self.head_dim // 4
        for t, h, w in grid_thws:
            if not (1 <= h <= self.max_side and 1 <= w <= self.max_side):
                raise ValueError(f"grid {(t, h, w)} exceeds 2D RoPE max_side={self.max_side}")
            cos_x = self.cos_1d[:w].unsqueeze(0).expand(h, w, qtr)
            cos_y = self.cos_1d[:h].unsqueeze(1).expand(h, w, qtr)
            sin_x = self.sin_1d[:w].unsqueeze(0).expand(h, w, qtr)
            sin_y = self.sin_1d[:h].unsqueeze(1).expand(h, w, qtr)
            # Matches Rope2DPosEmbRepeated: interleaved [x_0, y_0, x_1, y_1, ...]
            cos_2d = torch.stack((cos_x, cos_y), dim=-1).reshape(h * w, half)
            sin_2d = torch.stack((sin_x, sin_y), dim=-1).reshape(h * w, half)
            cs = torch.cat((cos_2d, sin_2d), dim=-1)
            if t > 1:
                cs = cs.repeat(t, 1)
            parts.append(cs)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def _build_tpool_merge_indices(
    grid_thws: Sequence[tuple[int, int, int]],
    merge_kernel_size: tuple[int, int],
) -> tuple[np.ndarray, Optional[np.ndarray], list[int]]:
    """Build packed int32 gather indices (+ optional frame counts) for `laoyao_ops.vision_patch_merge`."""
    kh, kw = merge_kernel_size
    s = kh * kw
    token_counts = [(h // kh) * (w // kw) for _, h, w in grid_thws]
    max_t = max(t for t, _, _ in grid_thws)
    idx_parts: list[np.ndarray] = []
    offset = 0
    if max_t == 1:
        for _, h, w in grid_thws:
            nh, nw = h // kh, w // kw
            grid = np.arange(h * w, dtype=np.int32).reshape(nh, kh, nw, kw)
            idx_parts.append(grid.transpose(0, 2, 1, 3).reshape(nh * nw, s) + offset)
            offset += h * w
        idx = idx_parts[0] if len(idx_parts) == 1 else np.concatenate(idx_parts, axis=0)
        return np.ascontiguousarray(idx), None, token_counts

    cnt_parts: list[np.ndarray] = []
    for t, h, w in grid_thws:
        nh, nw = h // kh, w // kw
        grid = np.arange(t * h * w, dtype=np.int32).reshape(t, nh, kh, nw, kw)
        grid = grid.transpose(1, 3, 2, 4, 0).reshape(nh * nw, s, t) + offset
        if t < max_t:
            grid = np.concatenate((grid, np.zeros((nh * nw, s, max_t - t), dtype=np.int32)), axis=2)
        idx_parts.append(grid)
        cnt_parts.append(np.full((nh * nw,), t, dtype=np.int32))
        offset += t * h * w
    idx = idx_parts[0] if len(idx_parts) == 1 else np.concatenate(idx_parts, axis=0)
    cnt = cnt_parts[0] if len(cnt_parts) == 1 else np.concatenate(cnt_parts, axis=0)
    return np.ascontiguousarray(idx), np.ascontiguousarray(cnt), token_counts


class _MoonViTEncoderBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        qkv_hidden_size: int,
        mlp_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv_hidden_size = qkv_hidden_size
        self.head_dim = qkv_hidden_size // num_heads
        self.scale = self.head_dim**-0.5

        self.norm0 = RMSNorm(hidden_dim, _VIT_RMS_EPS, dtype, device)
        self.norm1 = RMSNorm(hidden_dim, _VIT_RMS_EPS, dtype, device)
        self.wqkv = _LinearWeight(hidden_dim, 3 * qkv_hidden_size, dtype, device)
        self.wo = _LinearWeight(qkv_hidden_size, hidden_dim, dtype, device)
        self.fc0 = _LinearWeight(hidden_dim, mlp_dim, dtype, device)
        self.fc1 = _LinearWeight(mlp_dim, hidden_dim, dtype, device)

    def attention(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
    ) -> torch.Tensor:
        total_tokens = x.shape[0]
        xqkv = self.wqkv(x).view(total_tokens, 3, self.num_heads, self.head_dim)
        q, k, v = xqkv[:, 0], xqkv[:, 1], xqkv[:, 2]
        laoyao_ops.rotary_embedding(positions, q, k, cos_sin, is_neox_style=False)
        attn_out = laoyao_ops.varlen_mha_fwd(
            q,
            k,
            v,
            cu_seqlens,
            max_seqlen_q=max_seqlen,
            sm_scale=self.scale,
            is_causal=False,
        )
        return self.wo(attn_out.reshape(total_tokens, self.qkv_hidden_size))

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fc0(x)
        laoyao_ops.gelu(y, approximate="tanh", out=y)
        return self.fc1(y)


class KimiK3VisionTower(nn.Module):
    """Complete `MoonViT3d + sd2_tpool + PatchMergerV2` visual encoder for Kimi K3.1 Pro."""

    def __init__(self, vision_config: dict[str, Any], dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.vision_config = vision_config
        self.dtype = dtype
        self.device = device

        if vision_config.get("merge_type", "sd2_tpool") != "sd2_tpool":
            raise ValueError(f"unsupported vision merge_type: {vision_config.get('merge_type')!r}")
        if vision_config.get("pos_emb_type", "divided_fixed") != "divided_fixed":
            raise ValueError(f"unsupported vision pos_emb_type: {vision_config.get('pos_emb_type')!r}")
        if vision_config.get("mm_projector_type", "patchmergerv2") != "patchmergerv2":
            raise ValueError(f"unsupported mm_projector_type: {vision_config.get('mm_projector_type')!r}")
        if vision_config.get("norm_type", "rmsnorm") != "rmsnorm":
            raise ValueError(f"unsupported vision norm_type: {vision_config.get('norm_type')!r}")
        if vision_config.get("mlp_type", "mlp2") != "mlp2":
            raise ValueError(f"unsupported vision mlp_type: {vision_config.get('mlp_type')!r}")
        if vision_config.get("attn_bias", False) or vision_config.get("linear_bias", False) or vision_config.get("patch_embed_proj_bias", False):
            raise ValueError("KimiK3VisionTower expects bias-free vision weights")

        self.hidden_size = int(vision_config["vt_hidden_size"])
        self.num_layers = int(vision_config["vt_num_hidden_layers"])
        self.num_heads = int(vision_config["vt_num_attention_heads"])
        self.qkv_hidden_size = int(vision_config.get("qkv_hidden_size", self.hidden_size))
        self.intermediate_size = int(vision_config["vt_intermediate_size"])
        self.patch_size = int(vision_config["patch_size"])
        mk = vision_config["merge_kernel_size"]
        self.merge_kernel_size = (int(mk[0]), int(mk[1]))
        self.text_hidden_size = int(vision_config["text_hidden_size"])
        self.projector_ln_eps = float(vision_config.get("projector_ln_eps", 1e-5))
        self.projector_act = str(vision_config.get("projector_hidden_act", "gelu"))
        if self.projector_act not in ("gelu", "gelu_pytorch_tanh"):
            raise ValueError(f"unsupported projector_hidden_act: {self.projector_act!r}")
        if dtype != torch.bfloat16:
            raise ValueError(f"KimiK3VisionTower requires torch.bfloat16 for SM103 AOT kernels, got {dtype}")
        if self.num_layers <= 0 or (self.hidden_size % 8) != 0 or (self.text_hidden_size % 8) != 0:
            raise ValueError(
                f"KimiK3VisionTower requires num_layers > 0 and 8-aligned hidden/text dims, "
                f"got layers={self.num_layers}, hidden={self.hidden_size}, text_hidden={self.text_hidden_size}"
            )
        if (self.qkv_hidden_size % self.num_heads) != 0 or (self.qkv_hidden_size // self.num_heads) not in (64, 128):
            raise ValueError(
                f"KimiK3VisionTower requires head_dim in {{64, 128}} for varlen_mha_fwd, "
                f"got qkv_hidden_size={self.qkv_hidden_size}, num_heads={self.num_heads}"
            )

        self.patch_embed = _MoonVision3dPatchEmbed(
            out_dim=self.hidden_size,
            patch_size=self.patch_size,
            pos_emb_height=int(vision_config["init_pos_emb_height"]),
            pos_emb_width=int(vision_config["init_pos_emb_width"]),
            pos_emb_time=int(vision_config.get("init_pos_emb_time", 4)),
            interpolation_mode=str(vision_config.get("pos_emb_interpolation_mode", "bilinear")),
            dtype=dtype,
            device=device,
        )
        self.rope_2d = _Rope2DCache(
            head_dim=self.qkv_hidden_size // self.num_heads,
            max_side=512,
            theta_base=10000.0,
            device=device,
        )
        self.blocks = nn.ModuleList(
            [
                _MoonViTEncoderBlock(
                    hidden_dim=self.hidden_size,
                    num_heads=self.num_heads,
                    qkv_hidden_size=self.qkv_hidden_size,
                    mlp_dim=self.intermediate_size,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_layernorm = RMSNorm(self.hidden_size, _VIT_RMS_EPS, dtype, device)

        merged_dim = self.hidden_size * self.merge_kernel_size[0] * self.merge_kernel_size[1]
        self.proj_0 = _LinearWeight(merged_dim, merged_dim, dtype, device)
        self.proj_2 = _LinearWeight(merged_dim, self.text_hidden_size, dtype, device)
        self.post_norm = RMSNorm(self.text_hidden_size, self.projector_ln_eps, dtype, device)

        self._loaded_keys: set[str] = set()
        self._expected_weight_count = 2 + self.num_layers * 6 + 1 + 3

    def load_weight(self, raw_name: str, tensor: torch.Tensor) -> None:
        if raw_name == "vision_tower.patch_embed.proj.weight":
            self.patch_embed.load_proj_weight(tensor)
        elif raw_name == "vision_tower.patch_embed.pos_emb.weight":
            self.patch_embed.load_pos_emb_weight(tensor)
        elif raw_name == "vision_tower.encoder.final_layernorm.weight":
            self.final_layernorm.load_weight(tensor)
        elif raw_name == "mm_projector.proj.0.weight":
            self.proj_0.load_weight(tensor)
        elif raw_name == "mm_projector.proj.2.weight":
            self.proj_2.load_weight(tensor)
        elif raw_name == "mm_projector.post_norm.weight":
            self.post_norm.load_weight(tensor)
        elif raw_name.startswith("vision_tower.encoder.blocks."):
            parts = raw_name.split(".")
            block_idx = int(parts[3])
            suffix = ".".join(parts[4:])
            block = self.blocks[block_idx]
            assert isinstance(block, _MoonViTEncoderBlock)
            if suffix == "norm0.weight":
                block.norm0.load_weight(tensor)
            elif suffix == "norm1.weight":
                block.norm1.load_weight(tensor)
            elif suffix == "wqkv.weight":
                block.wqkv.load_weight(tensor)
            elif suffix == "wo.weight":
                block.wo.load_weight(tensor)
            elif suffix == "mlp.fc0.weight":
                block.fc0.load_weight(tensor)
            elif suffix == "mlp.fc1.weight":
                block.fc1.load_weight(tensor)
            else:
                raise ValueError(f"unexpected vision encoder block weight key: {raw_name}")
        else:
            raise ValueError(f"unexpected vision weight key: {raw_name}")
        self._loaded_keys.add(raw_name)

    def verify_loaded(self) -> None:
        if len(self._loaded_keys) != self._expected_weight_count:
            raise ValueError(
                f"incomplete vision weights loaded: got {len(self._loaded_keys)}, expected {self._expected_weight_count}"
            )

    def expected_output_tokens(self, grid_thw: tuple[int, int, int]) -> int:
        t, h, w = grid_thw
        kh, kw = self.merge_kernel_size
        if t <= 0 or h <= 0 or w <= 0 or (h % kh) != 0 or (w % kw) != 0:
            raise ValueError(f"invalid vision grid_thw {grid_thw} for merge_kernel_size={self.merge_kernel_size}")
        return (h // kh) * (w // kw)

    def _merge_and_project(
        self,
        hidden: torch.Tensor,
        grid_thws: Sequence[tuple[int, int, int]],
    ) -> list[torch.Tensor]:
        idx_np, cnt_np, token_counts = _build_tpool_merge_indices(grid_thws, self.merge_kernel_size)
        merge_idx = torch.from_numpy(idx_np).to(device=hidden.device, non_blocking=True)
        counts = None if cnt_np is None else torch.from_numpy(cnt_np).to(device=hidden.device, non_blocking=True)
        batched = laoyao_ops.vision_patch_merge(hidden, merge_idx, counts)
        approx = "tanh" if self.projector_act == "gelu_pytorch_tanh" else "none"
        p0 = self.proj_0(batched)
        laoyao_ops.gelu(p0, approximate=approx, out=p0)
        proj = self.proj_2(p0)
        laoyao_ops.rmsnorm(proj, self.post_norm.weight, self.projector_ln_eps, out=proj)
        if len(token_counts) == 1:
            return [proj]
        return list(proj.split(token_counts, dim=0))

    @torch.inference_mode()
    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thws: Sequence[tuple[int, int, int]],
    ) -> list[torch.Tensor]:
        if not grid_thws:
            return []
        lengths = [t * h * w for t, h, w in grid_thws]
        total_patches = sum(lengths)
        if pixel_values.shape[0] != total_patches:
            raise ValueError(f"pixel_values rows {pixel_values.shape[0]} != sum(t*h*w) {total_patches}")

        hidden = self.patch_embed(pixel_values, grid_thws)
        cos_sin = self.rope_2d.build_cos_sin(grid_thws)
        positions = torch.arange(total_patches, dtype=torch.int32, device=hidden.device)
        cu_list = [0]
        for length in lengths:
            cu_list.append(cu_list[-1] + length)
        cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=hidden.device)
        max_seqlen = max(lengths)

        residual = hidden
        first_block = self.blocks[0]
        assert isinstance(first_block, _MoonViTEncoderBlock)
        h = laoyao_ops.rmsnorm(residual, first_block.norm0.weight, _VIT_RMS_EPS)
        num_blocks = len(self.blocks)
        for idx, block in enumerate(self.blocks):
            assert isinstance(block, _MoonViTEncoderBlock)
            attn_out = block.attention(h, cu_seqlens, max_seqlen, positions, cos_sin)
            h, residual = laoyao_ops.fused_add_rmsnorm(
                attn_out, residual, block.norm1.weight, _VIT_RMS_EPS, out=attn_out
            )
            mlp_out = block.mlp(h)
            next_norm = self.blocks[idx + 1].norm0 if idx + 1 < num_blocks else self.final_layernorm
            h, residual = laoyao_ops.fused_add_rmsnorm(
                mlp_out, residual, next_norm.weight, _VIT_RMS_EPS, out=mlp_out
            )
        return self._merge_and_project(h, grid_thws)
