"""Standalone Kimi K3.1 Pro vision preprocessor for Gateway / client / verification scripts.

Matches the official `Kimi-K3.1-Pro` checkpoint (`kimi_k3_vision_processing.py` & `media_utils.py`):
NaViT dynamic resize, chessboard transparent background compositing, normalization, 14x14 patchify,
`<|media_begin|>image WxH<|media_content|><|media_pad|>...<|media_end|>` prompt expansion, and
`MultimodalItem` construction with 32-byte SHA-256 `mm_hash`.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import functools
import io
import json
import math
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np
from PIL import Image
import torch

from laoyao_infer.ipc.wire_codec import MultimodalItem
from laoyao_infer.multimodal.payload import compute_mm_hash, encode_kimi_k3_patches


@dataclass(frozen=True, slots=True)
class TransparentBgConfig:
    pattern: Literal["white", "black", "gray", "chessboard"] = "chessboard"
    chessboard_square_size: int = 8
    chessboard_square_on_top_left: bool = True
    chessboard_white_value: int = 255
    chessboard_gray_value: int = 180


@dataclass(frozen=True, slots=True)
class PreparedImage:
    orig_width: int
    orig_height: int
    num_tokens: int
    grid_thw: tuple[int, int, int]
    mm_hash: bytes
    payload: bytes


@functools.lru_cache(maxsize=64)
def _chessboard_bg(
    height: int,
    width: int,
    square_size: int,
    square_on_top_left: bool,
    white_value: int,
    gray_value: int,
) -> np.ndarray:
    bg = np.full((height, width, 3), white_value, dtype=np.uint8)
    for y in range(0, height, square_size):
        for x in range(0, width, square_size):
            if (y // square_size + x // square_size) % 2 == (1 if square_on_top_left else 0):
                bg[y : y + square_size, x : x + square_size] = gray_value
    return bg


def fill_transparent_bg(image: Image.Image, cfg: Optional[TransparentBgConfig]) -> Image.Image:
    if cfg is None:
        return image.convert("RGB")
    if image.mode == "RGB":
        return image
    if "A" not in image.getbands() and "transparency" not in image.info:
        return image.convert("RGB")

    rgba = np.array(image.convert("RGBA"))
    height, width = rgba.shape[:2]
    if cfg.pattern == "white":
        bg = np.full((height, width, 3), 255, dtype=np.uint8)
    elif cfg.pattern == "black":
        bg = np.zeros((height, width, 3), dtype=np.uint8)
    elif cfg.pattern == "gray":
        bg = np.full((height, width, 3), 128, dtype=np.uint8)
    elif cfg.pattern == "chessboard":
        bg = _chessboard_bg(
            height,
            width,
            cfg.chessboard_square_size,
            cfg.chessboard_square_on_top_left,
            cfg.chessboard_white_value,
            cfg.chessboard_gray_value,
        )
    else:
        raise ValueError(f"unsupported transparent background pattern: {cfg.pattern!r}")

    alpha = (rgba[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    composited = (alpha * rgba[:, :, :3] + (1.0 - alpha) * bg).astype(np.uint8)
    return Image.fromarray(composited)


def load_pil_image(data: Image.Image | str | Path | bytes) -> Image.Image:
    if isinstance(data, Image.Image):
        return data
    if isinstance(data, Path):
        return Image.open(data)
    if isinstance(data, str):
        if data.startswith("data:"):
            return Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[1])))
        return Image.open(data)
    if isinstance(data, bytes):
        return Image.open(io.BytesIO(data))
    raise ValueError(f"unsupported image input type: {type(data).__name__}")


def navit_resize_image(
    width: int,
    height: int,
    *,
    patch_size: int,
    merge_kernel_size: int,
    in_patch_limit: int,
    patch_limit_on_one_side: int,
    fixed_output_tokens: Optional[int] = None,
) -> dict[str, int]:
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {(width, height)}")
    s1 = math.sqrt(in_patch_limit / (max(1.0, width // patch_size) * max(1.0, height // patch_size)))
    s2 = patch_limit_on_one_side * patch_size / width
    s3 = patch_limit_on_one_side * patch_size / height
    scale = min(1.0, s1, s2, s3)
    new_w = min(max(1, int(width * scale)), patch_limit_on_one_side * patch_size)
    new_h = min(max(1, int(height * scale)), patch_limit_on_one_side * patch_size)

    factor = merge_kernel_size * patch_size
    pad_height = (factor - new_h % factor) % factor
    pad_width = (factor - new_w % factor) % factor

    if fixed_output_tokens is not None:
        num_tokens = int(fixed_output_tokens)
    else:
        token_height = (new_h + pad_height) // factor
        token_width = (new_w + pad_width) // factor
        if token_height * merge_kernel_size > patch_limit_on_one_side:
            raise ValueError(
                f"token_height {token_height} * merge_kernel_size {merge_kernel_size} > {patch_limit_on_one_side}"
            )
        if token_width * merge_kernel_size > patch_limit_on_one_side:
            raise ValueError(
                f"token_width {token_width} * merge_kernel_size {merge_kernel_size} > {patch_limit_on_one_side}"
            )
        num_tokens = token_height * token_width
    return {
        "num_tokens": num_tokens,
        "new_width": new_w,
        "new_height": new_h,
        "pad_width": pad_width,
        "pad_height": pad_height,
    }


def navit_patchify(pixel_values: np.ndarray, patch_size: int) -> tuple[np.ndarray, tuple[int, int, int]]:
    t, h, w, c = pixel_values.shape
    if c != 3:
        raise ValueError(f"expected 3 channels, got {c}")
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(f"padded image {(h, w)} not divisible by patch_size={patch_size}")
    nh, nw = h // patch_size, w // patch_size
    patches = pixel_values.reshape(t, nh, patch_size, nw, patch_size, c)
    patches = patches.transpose(0, 1, 3, 5, 2, 4).reshape(-1, c, patch_size, patch_size)
    return np.ascontiguousarray(patches), (t, nh, nw)


class KimiK3VisionProcessor:
    """Preprocesses images and expands Kimi K3.1 Pro prompts into `(prompt_token_ids, multimodal_items)`."""

    DEFAULT_MEDIA_PROC_CFG: dict[str, Any] = {
        "in_patch_limit": 65536,
        "patch_size": 14,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "merge_kernel_size": 2,
        "fixed_output_tokens": None,
        "patch_limit_on_one_side": 512,
        "transparent_bg_config": {
            "pattern": "chessboard",
            "chessboard_square_size": 8,
            "chessboard_square_on_top_left": True,
            "chessboard_white_value": 255,
            "chessboard_gray_value": 180,
        },
        "transparent_bg_fill_stage": "after_resize",
    }

    def __init__(
        self,
        media_proc_cfg: Optional[dict[str, Any]] = None,
        *,
        image_placeholder: str = "<|kimi_image_placeholder|>",
        media_placeholder_token_id: int = 163605,
        payload_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        cfg = dict(self.DEFAULT_MEDIA_PROC_CFG)
        if media_proc_cfg:
            cfg.update(media_proc_cfg)
        self.media_proc_cfg = cfg
        self.patch_size = int(cfg["patch_size"])
        self.merge_kernel_size = int(cfg["merge_kernel_size"])
        self.in_patch_limit = int(cfg["in_patch_limit"])
        self.patch_limit_on_one_side = int(cfg["patch_limit_on_one_side"])
        self.fixed_output_tokens = cfg.get("fixed_output_tokens")
        self.image_mean = np.array(cfg["image_mean"], dtype=np.float32)
        self.image_std_inv = 1.0 / np.array(cfg["image_std"], dtype=np.float32)
        bg_raw = cfg.get("transparent_bg_config")
        self.transparent_bg_config = (
            bg_raw if isinstance(bg_raw, TransparentBgConfig) else (TransparentBgConfig(**bg_raw) if bg_raw else None)
        )
        self.transparent_bg_fill_stage = str(cfg.get("transparent_bg_fill_stage", "after_resize"))
        self.image_placeholder = image_placeholder
        self.media_placeholder_token_id = int(media_placeholder_token_id)
        self.payload_dtype = payload_dtype

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        payload_dtype: torch.dtype = torch.bfloat16,
    ) -> KimiK3VisionProcessor:
        root = Path(model_path)
        cfg_path = root / "config.json"
        proc_path = root / "preprocessor_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"config.json not found in {model_path}")
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        media_proc_cfg = None
        if proc_path.exists():
            media_proc_cfg = json.loads(proc_path.read_text(encoding="utf-8")).get("media_proc_cfg")
        return cls(
            media_proc_cfg=media_proc_cfg,
            image_placeholder=str(raw_cfg.get("image_placeholder", "<|kimi_image_placeholder|>")),
            media_placeholder_token_id=int(raw_cfg.get("media_placeholder_token_id", 163605)),
            payload_dtype=payload_dtype,
        )

    def preprocess_image(self, image_input: Image.Image | str | Path | bytes) -> PreparedImage:
        image = load_pil_image(image_input)
        if self.transparent_bg_fill_stage == "before_resize":
            image = fill_transparent_bg(image, self.transparent_bg_config)
        orig_w, orig_h = image.size
        rc = navit_resize_image(
            orig_w,
            orig_h,
            patch_size=self.patch_size,
            merge_kernel_size=self.merge_kernel_size,
            in_patch_limit=self.in_patch_limit,
            patch_limit_on_one_side=self.patch_limit_on_one_side,
            fixed_output_tokens=self.fixed_output_tokens,
        )
        resized = image.resize((rc["new_width"], rc["new_height"]), resample=Image.Resampling.BICUBIC)
        if self.transparent_bg_fill_stage == "after_resize":
            resized = fill_transparent_bg(resized, self.transparent_bg_config)
        image_np = np.asarray(resized)
        if image_np.ndim != 3 or image_np.shape[2] != 3:
            raise ValueError(f"expected RGB image array [H, W, 3], got shape {image_np.shape}")
        padded = np.pad(
            image_np,
            ((0, rc["pad_height"]), (0, rc["pad_width"]), (0, 0)),
            mode="constant",
            constant_values=0,
        )
        pixels = (padded.astype(np.float32) / 255.0 - self.image_mean) * self.image_std_inv
        patches_np, grid_thw = navit_patchify(np.expand_dims(pixels, axis=0), self.patch_size)
        patches_t = torch.from_numpy(patches_np).to(dtype=self.payload_dtype)
        payload = encode_kimi_k3_patches(patches_t, grid_thw)
        mm_hash = compute_mm_hash(payload)
        return PreparedImage(
            orig_width=orig_w,
            orig_height=orig_h,
            num_tokens=rc["num_tokens"],
            grid_thw=grid_thw,
            mm_hash=mm_hash,
            payload=payload,
        )

    def _encode_no_special(self, tokenizer: Any, text: str) -> list[int]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return [int(x) for x in ids]

    def prepare_prompt(
        self,
        text: str,
        images: Sequence[Image.Image | str | Path | bytes],
        tokenizer: Any,
        *,
        include_payload: bool = True,
    ) -> tuple[list[int], list[MultimodalItem]]:
        """Expand `<|kimi_image_placeholder|>` occurrences into token IDs and `MultimodalItem`s."""
        parts = text.split(self.image_placeholder)
        if len(parts) - 1 != len(images):
            raise ValueError(
                f"placeholder count ({len(parts) - 1}) != image count ({len(images)}) for {self.image_placeholder!r}"
            )
        token_ids: list[int] = []
        mm_items: list[MultimodalItem] = []
        pad_id = self.media_placeholder_token_id

        for idx, img_in in enumerate(images):
            if parts[idx]:
                token_ids.extend(self._encode_no_special(tokenizer, parts[idx]))
            prep = self.preprocess_image(img_in)
            header = f"<|media_begin|>image {prep.orig_width}x{prep.orig_height}<|media_content|>"
            token_ids.extend(self._encode_no_special(tokenizer, header))
            offset = len(token_ids)
            token_ids.extend([pad_id] * prep.num_tokens)
            token_ids.extend(self._encode_no_special(tokenizer, "<|media_end|>"))
            mm_items.append(
                MultimodalItem(
                    mm_hash=prep.mm_hash,
                    offset=offset,
                    length=prep.num_tokens,
                    payload=prep.payload if include_payload else b"",
                )
            )
        if parts[-1]:
            token_ids.extend(self._encode_no_special(tokenizer, parts[-1]))
        return token_ids, mm_items

    def prepare_chat_messages(
        self,
        messages: Sequence[dict[str, Any]],
        tokenizer: Any,
        *,
        add_generation_prompt: bool = True,
        include_payload: bool = True,
        **template_kwargs: Any,
    ) -> tuple[list[int], list[MultimodalItem]]:
        """Render Kimi K3 chat messages (OpenAI-style content parts with `image`/`image_url`) to tokens + items."""
        raw_images: list[Image.Image | str | Path | bytes] = []
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "image":
                    raw_images.append(part["image"])
                elif ptype == "image_url":
                    img_val = part["image_url"]
                    raw_images.append(img_val["url"] if isinstance(img_val, dict) else img_val)

        prepared = [self.preprocess_image(img) for img in raw_images]
        # Pass a single-pad image_prompt to Kimi tokenizer's apply_chat_template, then expand each
        # `<|media_pad|>` token id into `num_tokens` pads while recording exact `(offset, length)`.
        image_prompts = [
            f"<|media_begin|>image {p.orig_width}x{p.orig_height}<|media_content|><|media_pad|><|media_end|>"
            for p in prepared
        ]
        rendered = tokenizer.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            image_prompts=image_prompts,
            **template_kwargs,
        )
        base_ids = [int(x) for x in (rendered["input_ids"] if isinstance(rendered, dict) else rendered)]
        pad_id = self.media_placeholder_token_id

        token_ids: list[int] = []
        mm_items: list[MultimodalItem] = []
        img_idx = 0
        for tid in base_ids:
            if tid == pad_id:
                if img_idx >= len(prepared):
                    raise ValueError("rendered chat template contains more <|media_pad|> tokens than images")
                prep = prepared[img_idx]
                img_idx += 1
                offset = len(token_ids)
                token_ids.extend([pad_id] * prep.num_tokens)
                mm_items.append(
                    MultimodalItem(
                        mm_hash=prep.mm_hash,
                        offset=offset,
                        length=prep.num_tokens,
                        payload=prep.payload if include_payload else b"",
                    )
                )
            else:
                token_ids.append(tid)
        if img_idx != len(prepared):
            raise ValueError(f"rendered chat template consumed {img_idx} images, expected {len(prepared)}")
        return token_ids, mm_items
