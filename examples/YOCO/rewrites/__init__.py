"""Surgical in-memory model rewrites for YOCO multi-GPU training."""

from examples.YOCO.rewrites.model_rewrites import (
    RewriteConfig,
    YOCOCausalLMTaskWrapper,
    YOCOCompileWrapper,
    apply_yoco_rewrites,
)

__all__ = [
    "RewriteConfig",
    "YOCOCausalLMTaskWrapper",
    "YOCOCompileWrapper",
    "apply_yoco_rewrites",
]
