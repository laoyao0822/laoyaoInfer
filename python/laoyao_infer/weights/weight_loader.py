"""Streaming safetensors weight loader and TP sharding helpers (WeightManager)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from safetensors import safe_open
import torch


def iter_safetensors_weights(model_path: str | Path) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream (tensor_name, cpu_tensor) pairs from single or sharded safetensors checkpoints."""
    root = Path(model_path)
    index_file = root / "model.safetensors.index.json"
    if index_file.exists():
        index = json.loads(index_file.read_text(encoding="utf-8"))
        shard_files = [root / name for name in sorted(set(index["weight_map"].values()))]
    else:
        shard_files = sorted(root.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"no .safetensors files found in {root}")

    for shard in shard_files:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for name in f.keys():
                yield name, f.get_tensor(name)


def copy_sharded_weight(
    param: torch.Tensor,
    loaded: torch.Tensor,
    shard_dim: int | None,
    tp_rank: int,
    tp_size: int,
) -> None:
    """Copy a full or TP-sharded tensor into `param` in-place."""
    if shard_dim is None or tp_size == 1:
        if param.shape != loaded.shape:
            raise ValueError(f"weight shape mismatch: expected {tuple(param.shape)}, got {tuple(loaded.shape)}")
        param.data.copy_(loaded.to(dtype=param.dtype, device=param.device))
        return

    full_size = loaded.shape[shard_dim]
    if full_size % tp_size != 0:
        raise ValueError(f"dimension {shard_dim} ({full_size}) not divisible by tp_size ({tp_size})")
    shard_size = full_size // tp_size
    start = tp_rank * shard_size
    sliced = loaded.narrow(shard_dim, start, shard_size)
    if param.shape != sliced.shape:
        raise ValueError(f"sharded shape mismatch: expected {tuple(param.shape)}, got {tuple(sliced.shape)}")
    param.data.copy_(sliced.to(dtype=param.dtype, device=param.device))
