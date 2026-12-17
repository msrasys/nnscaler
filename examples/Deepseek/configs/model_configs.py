# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Model configuration presets, zero-GPU `meta` model builder, and dummy sample factory for DeepSeek.

Covers:
  - Fast CPU golden-parity & unit-test presets:
    `micro-v2-lite`, `micro-v2`, `micro-v3`, `micro-v32`
  - Official HuggingFace frontier presets:
    `deepseek-v2-lite` (15.7B-A2.4B, 27L, 64E),
    `deepseek-v2`      (236B-A21B,   60L, 160E),
    `deepseek-v3`      (671B-A37B,   61L, 256E),
    `deepseek-r1`      (671B-A37B,   61L, 256E),
    `deepseek-v3.2`    (671B-A37B + DSA Sparse Indexer, 61L, 256E)
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import (
    DeepseekV2Config,
    DeepseekV2ForCausalLM,
    DeepseekV3Config,
    DeepseekV3ForCausalLM,
    DeepseekV32Config,
    DeepseekV32ForCausalLM,
    DeepseekV4Config,
    DeepseekV4ForCausalLM,
)

from examples.Deepseek.modeling_deepseek_v41 import (
    DeepseekV41FlashConfig,
    DeepseekV41FlashForCausalLM,
)
from examples.Deepseek.rewrites.model_rewrites import (
    DeepseekCausalLMTaskWrapper,
    RewriteConfig,
    apply_deepseek_rewrites,
)


def _v2_preset(
    *,
    vocab_size: int,
    hidden_size: int,
    intermediate_size: int,
    moe_intermediate_size: int,
    num_hidden_layers: int,
    num_attention_heads: int,
    first_k_dense_replace: int,
    kv_lora_rank: int,
    q_lora_rank: int | None,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    n_routed_experts: int,
    n_shared_experts: int,
    num_experts_per_tok: int,
    n_group: int,
    topk_group: int,
    topk_method: str,
    routed_scaling_factor: float,
) -> dict[str, Any]:
    return {
        "model_type": "deepseek_v2",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "moe_intermediate_size": moe_intermediate_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_attention_heads,
        "first_k_dense_replace": first_k_dense_replace,
        "kv_lora_rank": kv_lora_rank,
        "q_lora_rank": q_lora_rank,
        "qk_nope_head_dim": qk_nope_head_dim,
        "qk_rope_head_dim": qk_rope_head_dim,
        "v_head_dim": v_head_dim,
        "n_routed_experts": n_routed_experts,
        "n_shared_experts": n_shared_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "n_group": n_group,
        "topk_group": topk_group,
        "topk_method": topk_method,
        "routed_scaling_factor": routed_scaling_factor,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "mlp_bias": False,
        "_attn_implementation": "sdpa",
    }


def _v3_preset(
    *,
    model_type: str = "deepseek_v3",
    vocab_size: int = 129280,
    hidden_size: int = 7168,
    intermediate_size: int = 18432,
    moe_intermediate_size: int = 2048,
    num_hidden_layers: int = 61,
    num_attention_heads: int = 128,
    first_k_dense_replace: int = 3,
    kv_lora_rank: int = 512,
    q_lora_rank: int = 1536,
    qk_nope_head_dim: int = 128,
    qk_rope_head_dim: int = 64,
    v_head_dim: int = 128,
    n_routed_experts: int = 256,
    n_shared_experts: int = 1,
    num_experts_per_tok: int = 8,
    n_group: int = 8,
    topk_group: int = 4,
    routed_scaling_factor: float = 2.5,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": model_type,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "moe_intermediate_size": moe_intermediate_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_attention_heads,
        "first_k_dense_replace": first_k_dense_replace,
        "kv_lora_rank": kv_lora_rank,
        "q_lora_rank": q_lora_rank,
        "qk_nope_head_dim": qk_nope_head_dim,
        "qk_rope_head_dim": qk_rope_head_dim,
        "v_head_dim": v_head_dim,
        "n_routed_experts": n_routed_experts,
        "n_shared_experts": n_shared_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "n_group": n_group,
        "topk_group": topk_group,
        "norm_topk_prob": True,
        "routed_scaling_factor": routed_scaling_factor,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "_attn_implementation": "sdpa",
    }
    if extra:
        cfg.update(extra)
    return cfg


def _v4_preset(
    *,
    vocab_size: int = 129280,
    hidden_size: int = 4096,
    moe_intermediate_size: int = 2048,
    num_hidden_layers: int = 43,
    num_attention_heads: int = 64,
    head_dim: int = 512,
    q_lora_rank: int = 1024,
    o_groups: int = 8,
    o_lora_rank: int = 1024,
    n_routed_experts: int = 256,
    n_shared_experts: int = 1,
    num_experts_per_tok: int = 6,
    routed_scaling_factor: float = 1.5,
    swiglu_limit: float = 10.0,
    sliding_window: int = 128,
    hc_mult: int = 4,
    hc_sinkhorn_iters: int = 20,
    index_n_heads: int = 64,
    index_head_dim: int = 128,
    index_topk: int = 512,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "deepseek_v4",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "moe_intermediate_size": moe_intermediate_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": 1,
        "head_dim": head_dim,
        "q_lora_rank": q_lora_rank,
        "o_groups": o_groups,
        "o_lora_rank": o_lora_rank,
        "n_routed_experts": n_routed_experts,
        "n_shared_experts": n_shared_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "scoring_func": "sqrtsoftplus",
        "norm_topk_prob": True,
        "routed_scaling_factor": routed_scaling_factor,
        "swiglu_limit": swiglu_limit,
        "sliding_window": sliding_window,
        "hc_mult": hc_mult,
        "hc_sinkhorn_iters": hc_sinkhorn_iters,
        "hc_eps": 1e-6,
        "index_n_heads": index_n_heads,
        "index_head_dim": index_head_dim,
        "index_topk": index_topk,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "mlp_bias": False,
        "_attn_implementation": "eager",
    }
    if extra:
        cfg.update(extra)
    return cfg


MODEL_PRESETS: dict[str, dict[str, Any]] = {
    # --- Fast CPU Micro Presets ---
    "micro-v2-lite": _v2_preset(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        first_k_dense_replace=1,
        kv_lora_rank=24,
        q_lora_rank=None,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        topk_method="greedy",
        routed_scaling_factor=1.0,
    ),
    "micro-v2": _v2_preset(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        first_k_dense_replace=1,
        kv_lora_rank=24,
        q_lora_rank=48,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        topk_method="group_limited_greedy",
        routed_scaling_factor=2.0,
    ),
    "micro-v3": _v3_preset(
        model_type="deepseek_v3",
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=8,
        first_k_dense_replace=1,
        kv_lora_rank=24,
        q_lora_rank=48,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=2.5,
    ),
    "micro-v32": _v3_preset(
        model_type="deepseek_v32",
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=8,
        first_k_dense_replace=1,
        kv_lora_rank=24,
        q_lora_rank=48,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=2.5,
        extra={
            "index_n_heads": 4,
            "index_head_dim": 16,
            "index_topk": 8,
            "mlp_bias": False,
        },
    ),
    "micro-v4": _v4_preset(
        vocab_size=256,
        hidden_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=8,
        head_dim=32,
        q_lora_rank=32,
        o_groups=4,
        o_lora_rank=16,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        routed_scaling_factor=1.5,
        swiglu_limit=7.0,
        sliding_window=8,
        hc_mult=4,
        hc_sinkhorn_iters=5,
        index_n_heads=4,
        index_head_dim=16,
        index_topk=4,
        extra={
            "partial_rotary_factor": 0.5,
            "layer_types": [
                "sliding_attention",
                "heavily_compressed_attention",
                "compressed_sparse_attention",
                "compressed_sparse_attention",
            ],
            "mlp_layer_types": ["hash_moe", "hash_moe", "moe", "moe"],
            "compress_rates": {
                "compressed_sparse_attention": 2,
                "heavily_compressed_attention": 4,
            },
        },
    ),
    # --- Official HuggingFace Frontier Presets ---
    "deepseek-v2-lite": _v2_preset(
        vocab_size=102400,
        hidden_size=2048,
        intermediate_size=10944,
        moe_intermediate_size=1408,
        num_hidden_layers=27,
        num_attention_heads=16,
        first_k_dense_replace=1,
        kv_lora_rank=512,
        q_lora_rank=None,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        n_routed_experts=64,
        n_shared_experts=2,
        num_experts_per_tok=6,
        n_group=1,
        topk_group=1,
        topk_method="greedy",
        routed_scaling_factor=1.0,
    ),
    "deepseek-v2": _v2_preset(
        vocab_size=102400,
        hidden_size=5120,
        intermediate_size=12288,
        moe_intermediate_size=1536,
        num_hidden_layers=60,
        num_attention_heads=128,
        first_k_dense_replace=1,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        n_routed_experts=160,
        n_shared_experts=2,
        num_experts_per_tok=6,
        n_group=8,
        topk_group=3,
        topk_method="group_limited_greedy",
        routed_scaling_factor=16.0,
    ),
    "deepseek-v3": _v3_preset(model_type="deepseek_v3"),
    "deepseek-r1": _v3_preset(model_type="deepseek_v3"),
    "deepseek-v3.2": _v3_preset(
        model_type="deepseek_v32",
        extra={
            "index_n_heads": 64,
            "index_head_dim": 128,
            "index_topk": 2048,
            "mlp_bias": False,
        },
    ),
    # DeepSeek-V4-Flash (284B-A16B, 43L, 256E, mHC + HCA/CSA + SinkAttn + Hash/TopK MoE)
    "deepseek-v4-flash": _v4_preset(),
    # DeepSeek-V4-Pro (1.6T-A45B, 61L, 384E, 128H, o_groups=16, mHC + HCA/CSA + SinkAttn + Hash/TopK MoE)
    "deepseek-v4-pro": _v4_preset(
        hidden_size=7168,
        moe_intermediate_size=3072,
        num_hidden_layers=61,
        num_attention_heads=128,
        head_dim=512,
        q_lora_rank=1536,
        o_groups=16,
        o_lora_rank=1024,
        n_routed_experts=384,
        n_shared_experts=1,
        num_experts_per_tok=6,
        routed_scaling_factor=2.5,
        swiglu_limit=10.0,
        sliding_window=128,
        index_n_heads=64,
        index_head_dim=128,
        index_topk=1024,
    ),
    # Micro DeepSeek-V4.1-Flash (6L: Engram @ L1/L4 + Shared-KV @ L1/L3 + Candidate CSA2 @ L3->L5 + Single-Pass mHC)
    "micro-v41-flash": {
        "model_type": "deepseek_v41_flash",
        "vocab_size": 256,
        "hidden_size": 64,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "head_dim": 32,
        "qk_rope_head_dim": 16,
        "q_lora_rank": 32,
        "o_groups": 4,
        "o_lora_rank": 16,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "sliding_window": 8,
        "compress_ratios": [0, 2, 1, 1],
        "kv_source_layer_ids": [1, 2],
        "index_source_layer_ids": [1, 2, 3],
        "candidate_source_layer_id": 2,
        "candidate_topk_blocks": 2,
        "candidate_block_size": 2,
        "index_n_heads": 4,
        "index_head_dim": 16,
        "index_topk": 4,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 10,
        "hc_eps": 1e-4,
        "engram_vocab_size": 128,
        "engram_max_ngram_size": 3,
        "engram_n_heads": 2,
        "engram_head_dim": 16,
        "engram_layer_ids": [1, 3],
        "engram_pad_id": 0,
        "engram_row_align": 16,
        "vision_enabled": False,
        "image_token_id": -1,
    },
    # Micro Multimodal DeepSeek-V4.1-Flash-VL (ViT + Spatial-Unfold Aligner + `bias_vl` + `engram_mask`)
    "micro-v41-flash-vl": {
        "model_type": "deepseek_v41_flash",
        "vocab_size": 256,
        "hidden_size": 64,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "head_dim": 32,
        "qk_rope_head_dim": 16,
        "q_lora_rank": 32,
        "o_groups": 4,
        "o_lora_rank": 16,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "sliding_window": 8,
        "compress_ratios": [0, 2, 1, 1],
        "kv_source_layer_ids": [1, 2],
        "index_source_layer_ids": [1, 2, 3],
        "candidate_source_layer_id": 2,
        "candidate_topk_blocks": 2,
        "candidate_block_size": 2,
        "index_n_heads": 4,
        "index_head_dim": 16,
        "index_topk": 4,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 10,
        "hc_eps": 1e-4,
        "engram_vocab_size": 128,
        "engram_max_ngram_size": 3,
        "engram_n_heads": 2,
        "engram_head_dim": 16,
        "engram_layer_ids": [1, 3],
        "engram_pad_id": 0,
        "engram_row_align": 16,
        "vision_enabled": True,
        "vision_hidden_size": 64,
        "vision_intermediate_size": 128,
        "vision_num_layers": 2,
        "vision_num_heads": 4,
        "vision_patch_size": 4,
        "vision_downsample_ratio": 2,
        "vision_image_size": 16,
        "image_token_id": 200,
    },
    # Official DeepSeek-V4.1-Flash (748.5B total: 551.9B 384E backbone + 196.6B Engram conditional memory)
    "deepseek-v4.1-flash": {
        "model_type": "deepseek_v41_flash",
        "vocab_size": 129280,
        "hidden_size": 5120,
        "moe_intermediate_size": 2304,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 1280,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "n_routed_experts": 384,
        "n_shared_experts": 1,
        "num_experts_per_tok": 6,
        "scoring_func": "sqrtsoftplus",
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "sliding_window": 128,
        "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        "candidate_source_layer_id": 20,
        "candidate_topk_blocks": 2048,
        "candidate_block_size": 8,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_vocab_size": 16000000,
        "engram_max_ngram_size": 4,
        "engram_n_heads": 8,
        "engram_head_dim": 256,
        "engram_layer_ids": [1, 14],
        "engram_pad_id": 2,
        "engram_row_align": 64,
        "vision_enabled": False,
        "image_token_id": -1,
    },
    # Official Multimodal DeepSeek-V4.1-Flash-VL (749.0B: 748.5B + 32L ViT + Spatial Aligner + VL Router)
    "deepseek-v4.1-flash-vl": {
        "model_type": "deepseek_v41_flash",
        "vocab_size": 129280,
        "hidden_size": 5120,
        "moe_intermediate_size": 2304,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 1280,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "n_routed_experts": 384,
        "n_shared_experts": 1,
        "num_experts_per_tok": 6,
        "scoring_func": "sqrtsoftplus",
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "sliding_window": 128,
        "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        "candidate_source_layer_id": 20,
        "candidate_topk_blocks": 2048,
        "candidate_block_size": 8,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_vocab_size": 16000000,
        "engram_max_ngram_size": 4,
        "engram_n_heads": 8,
        "engram_head_dim": 256,
        "engram_layer_ids": [1, 14],
        "engram_pad_id": 2,
        "engram_row_align": 64,
        "vision_enabled": True,
        "vision_hidden_size": 1024,
        "vision_intermediate_size": 2816,
        "vision_num_layers": 32,
        "vision_num_heads": 16,
        "vision_patch_size": 14,
        "vision_downsample_ratio": 3,
        "vision_image_size": 84,
        "image_token_id": 129264,
    },
}


def list_model_presets() -> list[str]:
    return sorted(MODEL_PRESETS.keys())


def load_model_config_dict(preset_or_path: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(preset_or_path, dict):
        return copy.deepcopy(preset_or_path)
    key = str(preset_or_path)
    if key in MODEL_PRESETS:
        return copy.deepcopy(MODEL_PRESETS[key])
    path = Path(key)
    if path.is_file():
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    raise ValueError(f"Unknown DeepSeek preset or missing config file: {preset_or_path!r}")


def instantiate_hf_config(cfg_dict: dict[str, Any]):
    raw = copy.deepcopy(cfg_dict)
    model_type = str(raw.get("model_type", "deepseek_v3"))
    raw.setdefault("_attn_implementation", "eager" if model_type == "deepseek_v4" else "sdpa")
    if model_type == "deepseek_v2":
        return DeepseekV2Config(**raw)
    if model_type == "deepseek_v3":
        return DeepseekV3Config(**raw)
    if model_type == "deepseek_v32":
        return DeepseekV32Config(**raw)
    if model_type == "deepseek_v4":
        return DeepseekV4Config(**raw)
    if model_type == "deepseek_v41_flash":
        raw.pop("vision_image_size", None)
        return DeepseekV41FlashConfig(**raw)
    raise ValueError(f"Unsupported DeepSeek model_type: {model_type!r}")


def _resolve_model_cls(model_type: str):
    if model_type == "deepseek_v2":
        return DeepseekV2ForCausalLM
    if model_type == "deepseek_v3":
        return DeepseekV3ForCausalLM
    if model_type == "deepseek_v32":
        return DeepseekV32ForCausalLM
    if model_type == "deepseek_v4":
        return DeepseekV4ForCausalLM
    if model_type == "deepseek_v41_flash":
        return DeepseekV41FlashForCausalLM
    raise ValueError(f"Unsupported DeepSeek model_type: {model_type!r}")


def populate_deterministic_hash_tables(model: nn.Module) -> None:
    """Populate fresh zero-initialized `HashRouter.tid2eid` buffers deterministically.

    HuggingFace `DeepseekV4PreTrainedModel._init_weights` leaves `tid2eid` zero-filled when
    building from config (`real values come from the checkpoint`). Deterministic distinct
    expert slots ensure fresh `from_config` runs exercise all routed experts and router grads
    while leaving loaded checkpoint buffers untouched.
    """
    with torch.no_grad():
        for mod in model.modules():
            tid2eid = getattr(mod, "tid2eid", None)
            if not isinstance(tid2eid, torch.Tensor) or tid2eid.is_meta:
                continue
            if int(tid2eid.abs().sum().item()) != 0:
                continue
            vocab_size, top_k = tid2eid.shape
            num_experts = int(getattr(mod, "num_experts", max(top_k, 1)))
            stride = max(1, num_experts // max(top_k, 1))
            tok_ids = torch.arange(vocab_size, device=tid2eid.device, dtype=torch.long).unsqueeze(1)
            slot_ids = torch.arange(top_k, device=tid2eid.device, dtype=torch.long).unsqueeze(0)
            tid2eid.copy_((tok_ids * 131 + slot_ids * stride) % num_experts)


def _materialize_non_persistent_rope_buffers(model: nn.Module) -> None:
    """Ensure small non-persistent RoPE `inv_freq` / `e_score_correction_bias` buffers exist cleanly.

    Wait: keep all parameters and buffers on `meta` when `weightless=True` so `nnScaler` meta
    tracing treats the whole module uniformly (`param_init_strategy='shard'`).
    """
    return


def build_deepseek_model(
    preset_or_path: str | Path | dict[str, Any],
    *,
    rewrite_cfg: RewriteConfig | None = None,
    weightless: bool = True,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[DeepseekCausalLMTaskWrapper, dict[str, Any]]:
    """Build a patched `DeepseekCausalLMTaskWrapper` on `meta` (0 RAM, 0 GPUs) or CPU."""
    cfg_dict = load_model_config_dict(preset_or_path)
    hf_cfg = instantiate_hf_config(cfg_dict)
    model_cls = _resolve_model_cls(hf_cfg.model_type)
    rw = rewrite_cfg or RewriteConfig()

    if weightless:
        orig_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with torch.device("meta"):
                hf_model = model_cls(hf_cfg)
        finally:
            torch.set_default_dtype(orig_dtype)
    else:
        hf_model = model_cls(hf_cfg).to(dtype=dtype, device="cpu")
        populate_deterministic_hash_tables(hf_model)

    hf_model.train()
    patch_counts = apply_deepseek_rewrites(hf_model, rw)
    wrapper = DeepseekCausalLMTaskWrapper(hf_model, sum_ce_loss=rw.sum_ce_loss)
    wrapper.train()

    first_k_dense = int(getattr(hf_cfg, "first_k_dense_replace", 0))
    meta_info = {
        "model_class": model_cls.__name__,
        "model_type": hf_cfg.model_type,
        "weightless_meta": weightless,
        "dtype": str(dtype),
        "num_hidden_layers": int(hf_cfg.num_hidden_layers),
        "first_k_dense_replace": first_k_dense,
        "num_moe_layers": max(0, int(hf_cfg.num_hidden_layers) - first_k_dense),
        "n_routed_experts": int(hf_cfg.n_routed_experts),
        "num_attention_heads": int(hf_cfg.num_attention_heads),
        "patch_counts": patch_counts,
        "rewrite_config": rw.to_dict(),
    }
    return wrapper, meta_info


def build_dummy_samples(
    preset_or_cfg: str | Path | dict[str, Any],
    *,
    batch_size: int = 2,
    seq_len: int = 64,
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    cfg_dict = load_model_config_dict(preset_or_cfg)
    vocab_size = int(cfg_dict.get("vocab_size", 129280))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(2025)

    input_ids = torch.randint(0, min(vocab_size, 1024), (batch_size, seq_len), generator=gen, dtype=torch.long)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    labels = torch.randint(0, min(vocab_size, 1024), (batch_size, seq_len), generator=gen, dtype=torch.long)
    valid_count = torch.full((batch_size, 1), float(seq_len - 1), dtype=torch.float32)

    sample_dict: dict[str, torch.Tensor] = {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "labels": labels.to(device),
        "valid_token_count": valid_count.to(device),
    }

    if bool(cfg_dict.get("vision_enabled", False)):
        img_size = int(cfg_dict.get("vision_image_size", 32))
        patch_size = int(cfg_dict.get("vision_patch_size", 16))
        downsample = int(cfg_dict.get("vision_downsample_ratio", 2))
        gh = max(1, (img_size // patch_size) // downsample)
        gw = max(1, (img_size // patch_size) // downsample)
        n_vis_per_img = gh * gw
        if seq_len >= n_vis_per_img + 4:
            pixel_values = torch.randn(
                (batch_size, 3, img_size, img_size),
                generator=gen,
                dtype=torch.float32,
            ).to(dtype)
            token_types = torch.full((batch_size, seq_len), -1, dtype=torch.long)
            # Layout per batch item: [BOS, IMG_START(1), row0 IMAGE(0)..., NEWLINE(3), ..., IMG_END(2), text...]
            cursor = 1
            token_types[:, cursor] = 1  # IMAGE_START
            cursor += 1
            placed = 0
            for row_idx in range(gh):
                for _ in range(gw):
                    if cursor < seq_len - 2 and placed < n_vis_per_img:
                        token_types[:, cursor] = 0  # IMAGE
                        img_tok_id = int(cfg_dict.get("image_token_id", 2))
                        if 0 <= img_tok_id < vocab_size:
                            input_ids[:, cursor] = img_tok_id
                        cursor += 1
                        placed += 1
                if row_idx < gh - 1 and cursor < seq_len - 2:
                    token_types[:, cursor] = 3  # IMAGE_NEWLINE
                    cursor += 1
            if cursor < seq_len - 1:
                token_types[:, cursor] = 2  # IMAGE_END
            sample_dict["input_ids"] = input_ids.to(device)
            sample_dict["pixel_values"] = pixel_values.to(device)
            sample_dict["token_types"] = token_types.to(device)

    return sample_dict
