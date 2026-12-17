"""YOCO ("You Only Cache Once") model adaptation and multi-GPU training package for nnScaler."""

from examples.YOCO.modeling_yoco import (
    YOCOConfig,
    YOCOForCausalLM,
    YOCOModel,
)

__all__ = [
    "YOCOConfig",
    "YOCOForCausalLM",
    "YOCOModel",
]
