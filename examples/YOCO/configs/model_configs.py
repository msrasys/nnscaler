"""Official YOCO presets (verified against TrainVerify_Lean_dev) and micro presets."""

from __future__ import annotations

from typing import Any

import torch

from examples.YOCO.modeling_yoco import YOCOConfig, YOCOForCausalLM


YOCO_PRESETS: dict[str, dict[str, Any]] = {
    # Fast CPU parity & multi-rank CP verification presets (< 2s on CPU)
    "micro-yoco-dense": {
        "vocab_size": 512,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_self_layers": 2,
        "num_attention_heads": 4,
        "num_cross_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 32,
        "sliding_window": 8,
        "qk_norm": True,
        "headwise_glu": False,
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    },
    "micro-yoco-3b": {
        "vocab_size": 512,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_self_layers": 2,
        "num_attention_heads": 4,
        "num_cross_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 32,
        "sliding_window": 8,
        "qk_norm": True,
        "headwise_glu": True,
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    },
    "micro-yoco-moe": {
        "vocab_size": 512,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_self_layers": 2,
        "num_attention_heads": 4,
        "num_cross_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 32,
        "sliding_window": 8,
        "qk_norm": False,
        "headwise_glu": False,
        "swiglu_limit": 10.0,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "use_shared_expert_gate": True,
        "router_norm_eps": 1e-6,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    },
    # Official Dense YOCO models from TrainVerify_Lean_dev/yoco/*
    "yoco-1.3b": {
        "vocab_size": 154880,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 28,
        "num_self_layers": 14,
        "num_attention_heads": 16,
        "num_cross_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "sliding_window": 512,
        "qk_norm": True,
        "headwise_glu": False,
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    },
    "yoco-2b": {
        "vocab_size": 154880,
        "hidden_size": 2560,
        "intermediate_size": 7680,
        "num_hidden_layers": 20,
        "num_self_layers": 10,
        "num_attention_heads": 20,
        "num_cross_attention_heads": 40,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "sliding_window": 512,
        "qk_norm": True,
        "headwise_glu": False,
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    },
    "yoco-3b": {
        "vocab_size": 154880,
        "hidden_size": 3072,
        "intermediate_size": 9216,
        "num_hidden_layers": 20,
        "num_self_layers": 10,
        "num_attention_heads": 24,
        "num_cross_attention_heads": 48,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "sliding_window": 512,
        "qk_norm": True,
        "headwise_glu": True,
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    },
    "yoco-8b": {
        "vocab_size": 154880,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 36,
        "num_self_layers": 18,
        "num_attention_heads": 32,
        "num_cross_attention_heads": 64,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "sliding_window": 512,
        "qk_norm": True,
        "headwise_glu": False,
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    },
    # Official Sparse MoE YOCO models from TrainVerify_Lean_dev/yoco/*
    "yoco-moe-a0.4b": {
        "vocab_size": 154880,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 24,
        "num_self_layers": 12,
        "num_attention_heads": 16,
        "num_cross_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "sliding_window": 512,
        "qk_norm": False,
        "headwise_glu": False,
        "swiglu_limit": 10.0,
        "num_experts": 64,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "use_shared_expert_gate": True,
        "router_norm_eps": 1e-6,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    },
    "yoco-moe-a2b": {
        "vocab_size": 154880,
        "hidden_size": 2560,
        "intermediate_size": 7680,
        "num_hidden_layers": 20,
        "num_self_layers": 10,
        "num_attention_heads": 20,
        "num_cross_attention_heads": 20,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "sliding_window": 512,
        "qk_norm": False,
        "headwise_glu": False,
        "swiglu_limit": 10.0,
        "num_experts": 64,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1024,
        "shared_expert_intermediate_size": 1024,
        "use_shared_expert_gate": True,
        "router_norm_eps": 1e-6,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    },
}


def build_config(preset: str = "micro-yoco-dense", **overrides: Any) -> YOCOConfig:
    if preset not in YOCO_PRESETS:
        raise ValueError(f"Unknown YOCO preset {preset!r}. Available: {sorted(YOCO_PRESETS)}")
    spec = dict(YOCO_PRESETS[preset])
    spec.update(overrides)
    return YOCOConfig(**spec)


def build_model(
    preset: str = "micro-yoco-dense",
    *,
    weightless: bool = False,
    dtype: torch.dtype = torch.float32,
    seed: int = 20260401,
    **overrides: Any,
) -> YOCOForCausalLM:
    config = build_config(preset, **overrides)
    if weightless:
        with torch.device("meta"):
            model = YOCOForCausalLM(config)
        return model.to(dtype=dtype)
    torch.manual_seed(seed)
    model = YOCOForCausalLM(config)
    return model.to(dtype=dtype)


get_preset_config = build_config
build_yoco_model = build_model


def build_dummy_samples(
    config: YOCOConfig,
    *,
    batch_size: int = 2,
    seq_len: int = 32,
    packed_varlen: bool = True,
    seed: int = 1234,
) -> dict[str, torch.Tensor]:
    """Build deterministic training samples for YOCO compilation and parity tests.

    When ``packed_varlen=True`` (default, required for Context Parallelism along the
    packed token axis `dim=0`), returns 1D packed `input_ids`, `position_ids`,
    next-token shifted `labels` (with `-100` at each sequence end), `cu_seqlens`
    (`int32 [batch_size + 1]`), and `valid_token_count` (`float32 [1]`).
    Each document length `seq_len` must be divisible by `2 * cp_size` for zigzag CP.
    """
    gen = torch.Generator().manual_seed(seed)
    raw_ids = torch.randint(0, min(config.vocab_size, 256), (batch_size, seq_len), generator=gen)
    raw_labels = raw_ids.clone()
    raw_labels[:, -1] = -100

    if not packed_varlen:
        valid = (raw_labels[:, 1:] != -100).sum(dim=1, keepdim=True).float()
        return {
            "input_ids": raw_ids,
            "labels": raw_labels,
            "valid_token_count": valid,
        }

    # Shift targets per document BEFORE packing so packed length stays exact batch_size * seq_len
    shifted_targets = torch.full_like(raw_ids, -100)
    shifted_targets[:, :-1] = raw_ids[:, 1:]
    shifted_targets[0, -2] = -100  # exercise ignore_index masking beyond boundary token

    position_ids = (
        torch.arange(seq_len, dtype=torch.long)
        .unsqueeze(0)
        .expand(batch_size, seq_len)
        .reshape(-1)
    )
    cu_seqlens = torch.arange(
        0,
        (batch_size + 1) * seq_len,
        step=seq_len,
        dtype=torch.int32,
    )
    flat_labels = shifted_targets.reshape(-1)
    valid_token_count = (flat_labels != -100).sum().float().view(1)
    return {
        "input_ids": raw_ids.reshape(-1),
        "position_ids": position_ids,
        "cu_seqlens": cu_seqlens,
        "labels": flat_labels,
        "valid_token_count": valid_token_count,
    }
