"""Speculative decoding (MTP) framework and Kimi-K3.1 DSpark plugin."""

from laoyao_infer.spec_decode.base import Speculator, VerifyResult
from laoyao_infer.spec_decode.config import DSparkConfig, create_speculator, load_dspark_config

__all__ = [
    "DSparkConfig",
    "Speculator",
    "VerifyResult",
    "create_speculator",
    "load_dspark_config",
]
