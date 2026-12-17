# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Model configuration presets and weightless (`meta`) builders for Kimi models."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
from transformers import KimiLinearConfig, KimiLinearForCausalLM
from transformers.models.deepseek_v3 import DeepseekV3Config, DeepseekV3ForCausalLM
from transformers.models.kimi_k25 import Kimi_K25Config, Kimi_K25ForConditionalGeneration

from ..modeling_kimi_k3 import (
    KimiK3Config,
    KimiK3ForCausalLM,
    KimiK3ForConditionalGeneration,
    KimiK3TextConfig,
    KimiK3VisionConfig,
)


def list_presets() -> list[str]:
    return [
        "micro-kimi-linear",
        "kimi-linear-48b",
        "micro-kimi-k2",
        "kimi-k2",
        "micro-kimi-k25",
        "kimi-k2.5",
        "kimi-k2.6",
        "kimi-k2.7-code",
        "micro-kimi-k3",
        "micro-kimi-k3-vl",
        "kimi-k3",
        "micro-kimi-k31-pro",
        "kimi-k3.1-pro",
    ]


def build_kimi_config(
    preset: str,
    *,
    num_layers_override: int | None = None,
) -> Any:
    key = preset.lower().strip()
    if key == "micro-kimi-linear":
        n_layers = num_layers_override or 4
        layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(n_layers)]
        mlp_types = ["dense" if i == 0 else "sparse" for i in range(n_layers)]
        return KimiLinearConfig(
            vocab_size=512,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=128,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_shared_experts=1,
            kv_lora_rank=32,
            q_lora_rank=None,
            qk_rope_head_dim=16,
            v_head_dim=32,
            qk_nope_head_dim=32,
            num_expert_group=2,
            topk_group=1,
            num_experts_per_tok=2,
            num_experts=8,
            linear_head_dim=16,
            linear_num_heads=4,
            linear_conv_kernel_dim=4,
            layer_types=layer_types,
            mlp_layer_types=mlp_types,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            use_cache=False,
        )

    if key == "kimi-linear-48b":
        n_layers = num_layers_override or 27
        layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(n_layers)]
        mlp_types = ["dense" if i == 0 else "sparse" for i in range(n_layers)]
        return KimiLinearConfig(
            num_hidden_layers=n_layers,
            layer_types=layer_types,
            mlp_layer_types=mlp_types,
            use_cache=False,
        )

    if key == "micro-kimi-k2":
        n_layers = num_layers_override or 3
        return DeepseekV3Config(
            vocab_size=512,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=128,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_shared_experts=1,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_group=1,
            topk_group=1,
            norm_topk_prob=True,
            routed_scaling_factor=2.827,
            first_k_dense_replace=1,
            kv_lora_rank=32,
            q_lora_rank=48,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": 50000.0,
                "factor": 32.0,
                "beta_fast": 1.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 4096,
            },
            use_cache=False,
        )

    if key == "kimi-k2":
        n_layers = num_layers_override or 61
        return DeepseekV3Config(
            vocab_size=163840,
            hidden_size=7168,
            intermediate_size=18432,
            moe_intermediate_size=2048,
            num_hidden_layers=n_layers,
            num_attention_heads=64,
            num_key_value_heads=64,
            n_shared_experts=1,
            n_routed_experts=384,
            num_experts_per_tok=8,
            n_group=1,
            topk_group=1,
            norm_topk_prob=True,
            routed_scaling_factor=2.827,
            first_k_dense_replace=1,
            kv_lora_rank=512,
            q_lora_rank=1536,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            rms_norm_eps=1e-6,
            max_position_embeddings=131072,
            bos_token_id=163584,
            eos_token_id=163585,
            tie_word_embeddings=False,
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": 50000.0,
                "factor": 32.0,
                "beta_fast": 1.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 4096,
            },
            use_cache=False,
        )

    if key == "micro-kimi-k25":
        n_layers = num_layers_override or 2
        return Kimi_K25Config(
            text_config=DeepseekV3Config(
                vocab_size=512,
                hidden_size=128,
                intermediate_size=256,
                moe_intermediate_size=128,
                num_hidden_layers=n_layers,
                num_attention_heads=4,
                num_key_value_heads=4,
                n_shared_experts=1,
                n_routed_experts=8,
                num_experts_per_tok=2,
                n_group=2,
                topk_group=1,
                first_k_dense_replace=1,
                kv_lora_rank=32,
                q_lora_rank=48,
                qk_nope_head_dim=16,
                qk_rope_head_dim=16,
                v_head_dim=16,
                use_cache=False,
            ),
            vision_config={
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "patch_size": 14,
                "merge_kernel_size": [2, 2],
                "pos_emb_height": 8,
                "pos_emb_width": 8,
                "pos_emb_time": 2,
            },
            projection_hidden_size=64,
            use_cache=False,
        )

    if key == "kimi-k2.5":
        n_layers = num_layers_override or 61
        return Kimi_K25Config(
            text_config=DeepseekV3Config(
                vocab_size=163840,
                hidden_size=7168,
                intermediate_size=18432,
                moe_intermediate_size=2048,
                num_hidden_layers=n_layers,
                num_attention_heads=64,
                num_key_value_heads=64,
                n_shared_experts=1,
                n_routed_experts=384,
                num_experts_per_tok=8,
                n_group=8,
                topk_group=4,
                first_k_dense_replace=1,
                kv_lora_rank=512,
                q_lora_rank=1536,
                qk_nope_head_dim=128,
                qk_rope_head_dim=64,
                v_head_dim=128,
                use_cache=False,
            ),
            vision_config={
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "patch_size": 14,
                "merge_kernel_size": [2, 2],
                "pos_emb_height": 64,
                "pos_emb_width": 64,
                "pos_emb_time": 4,
            },
            use_cache=False,
        )

    if key in ("kimi-k2.6", "kimi-k2.7-code"):
        n_layers = num_layers_override or 61
        return Kimi_K25Config(
            text_config=DeepseekV3Config(
                vocab_size=163840,
                hidden_size=7168,
                intermediate_size=18432,
                moe_intermediate_size=2048,
                num_hidden_layers=n_layers,
                num_attention_heads=64,
                num_key_value_heads=64,
                n_shared_experts=1,
                n_routed_experts=384,
                num_experts_per_tok=8,
                n_group=1,
                topk_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=2.827,
                first_k_dense_replace=1,
                kv_lora_rank=512,
                q_lora_rank=1536,
                qk_nope_head_dim=128,
                qk_rope_head_dim=64,
                v_head_dim=128,
                rms_norm_eps=1e-5,
                max_position_embeddings=262144,
                bos_token_id=163584,
                eos_token_id=163585,
                tie_word_embeddings=False,
                rope_parameters={
                    "rope_type": "yarn",
                    "rope_theta": 50000.0,
                    "factor": 64.0,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                    "mscale": 1.0,
                    "mscale_all_dim": 1.0,
                    "original_max_position_embeddings": 4096,
                },
                use_cache=False,
            ),
            vision_config={
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "patch_size": 14,
                "merge_kernel_size": [2, 2],
                "pos_emb_height": 64,
                "pos_emb_width": 64,
                "pos_emb_time": 4,
            },
            use_cache=False,
        )

    if key in ("micro-kimi-k3", "micro-kimi-k31-pro", "micro-kimi-k3-vl"):
        n_layers = num_layers_override or 6
        full_attn = [i for i in range(1, n_layers + 1) if i % 3 == 0]
        kda_layers = [i for i in range(1, n_layers + 1) if i not in full_attn]
        dsa_cfg = (
            {
                "dsa_layers": full_attn,
                "index_num_heads": 4,
                "index_head_dim": 16,
                "index_rope_dim": 0,
                "index_topk": 8,
                "index_skip_topk_offset": 1,
            }
            if key == "micro-kimi-k31-pro"
            else None
        )
        text_cfg = KimiK3TextConfig(
            vocab_size=512,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=4,
            hidden_act="situ",
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            q_lora_rank=48,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            mla_use_nope=True,
            mla_use_output_gate=True,
            linear_attn_config={
                "full_attn_layers": full_attn,
                "kda_layers": kda_layers,
                "num_heads": 4,
                "head_dim": 16,
                "short_conv_kernel_size": 4,
                "use_full_rank_gate": True,
                "gate_lower_bound": -5.0,
            },
            moe_intermediate_size=64,
            routed_expert_hidden_size=64,
            latent_moe_use_norm=True,
            num_experts=8,
            num_experts_per_token=2,
            num_expert_group=1,
            topk_group=1,
            num_shared_experts=2,
            first_k_dense_replace=1,
            attn_res_block_size=2,
            dsa_config=dsa_cfg,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            use_cache=False,
        )
        if key != "micro-kimi-k3-vl":
            return text_cfg
        return KimiK3Config(
            text_config=text_cfg,
            vision_config=KimiK3VisionConfig(
                hidden_size=64,
                qkv_hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                patch_size=14,
                init_pos_emb_height=8,
                init_pos_emb_width=8,
                init_pos_emb_time=2,
                merge_kernel_size=[2, 2],
                rope_max_height=32,
                rope_max_width=32,
            ),
            media_placeholder_token_id=500,
            use_cache=False,
        )

    if key in ("kimi-k3", "kimi-k3.1-pro"):
        n_layers = num_layers_override or 93
        full_attn = [i for i in range(1, n_layers + 1) if i % 4 == 0 or i == n_layers]
        kda_layers = [i for i in range(1, n_layers + 1) if i not in full_attn]
        dsa_cfg = (
            {
                "dsa_layers": full_attn,
                "index_num_heads": 32,
                "index_head_dim": 128,
                "index_rope_dim": 0,
                "index_topk": 2048,
                "index_skip_topk_offset": 1,
            }
            if key == "kimi-k3.1-pro"
            else None
        )
        return KimiK3Config(
            text_config=KimiK3TextConfig(
                vocab_size=163840,
                hidden_size=7168,
                intermediate_size=33792,
                num_hidden_layers=n_layers,
                num_attention_heads=96,
                num_key_value_heads=96,
                hidden_act="situ",
                activation_situ_beta=4.0,
                activation_situ_linear_beta=25.0,
                rms_norm_eps=1e-5,
                max_position_embeddings=262144,
                q_lora_rank=1536,
                kv_lora_rank=512,
                qk_nope_head_dim=128,
                qk_rope_head_dim=64,
                v_head_dim=128,
                mla_use_nope=True,
                mla_use_output_gate=True,
                linear_attn_config={
                    "full_attn_layers": full_attn,
                    "kda_layers": kda_layers,
                    "num_heads": 96,
                    "head_dim": 128,
                    "short_conv_kernel_size": 4,
                    "use_full_rank_gate": True,
                    "gate_lower_bound": -5.0,
                },
                moe_intermediate_size=3072,
                routed_expert_hidden_size=3584,
                latent_moe_use_norm=True,
                num_experts=896,
                num_experts_per_token=16,
                num_expert_group=1,
                topk_group=1,
                num_shared_experts=2,
                first_k_dense_replace=1,
                attn_res_block_size=12,
                dsa_config=dsa_cfg,
                use_cache=False,
            ),
            vision_config=KimiK3VisionConfig(
                hidden_size=1024,
                qkv_hidden_size=1536,
                intermediate_size=4096,
                num_hidden_layers=27,
                num_attention_heads=12,
                patch_size=14,
                init_pos_emb_height=64,
                init_pos_emb_width=64,
                init_pos_emb_time=4,
                merge_kernel_size=[2, 2],
            ),
            media_placeholder_token_id=163605,
            use_cache=False,
        )

    raise ValueError(f"Unknown Kimi preset: {preset!r}. Expected one of {list_presets()}")


def build_kimi_model(
    preset: str,
    *,
    weightless: bool = True,
    dtype: torch.dtype = torch.float32,
    num_layers_override: int | None = None,
) -> nn.Module:
    cfg = build_kimi_config(preset, num_layers_override=num_layers_override)
    if isinstance(cfg, KimiLinearConfig):
        cls: type[nn.Module] = KimiLinearForCausalLM
    elif isinstance(cfg, DeepseekV3Config):
        cls = DeepseekV3ForCausalLM
    elif isinstance(cfg, Kimi_K25Config):
        cls = Kimi_K25ForConditionalGeneration
    elif isinstance(cfg, KimiK3TextConfig):
        cls = KimiK3ForCausalLM
    elif isinstance(cfg, KimiK3Config):
        cls = KimiK3ForConditionalGeneration
    else:
        raise TypeError(f"Unsupported config type: {type(cfg)}")

    ctx = torch.device("meta") if weightless else nullcontext()
    with ctx:
        model = cls(cfg)
    if not weightless:
        model = model.to(dtype=dtype)
    return model


def build_kimi_sample(
    preset: str,
    *,
    batch_size: int = 2,
    seq_len: int = 32,
    multimodal: bool = False,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    cfg = build_kimi_config(preset)
    vocab_size = (
        cfg.text_config.vocab_size
        if isinstance(cfg, (Kimi_K25Config, KimiK3Config))
        else cfg.vocab_size
    )
    placeholder_id = (
        cfg.image_token_id
        if isinstance(cfg, (Kimi_K25Config, KimiK3Config))
        else None
    )
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    if placeholder_id is not None and placeholder_id < vocab_size:
        input_ids = torch.where(input_ids == placeholder_id, 0, input_ids)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    labels = input_ids.clone()
    valid_token_count = torch.full((batch_size, 1), seq_len - 1, dtype=torch.long)
    sample: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "valid_token_count": valid_token_count,
    }
    if multimodal and isinstance(cfg, (Kimi_K25Config, KimiK3Config)):
        vcfg = cfg.vision_config
        kh, kw = vcfg.merge_kernel_size
        t, h, w = 1, 4, 4
        n_merged = (h // kh) * (w // kw)
        total_patches = batch_size * t * h * w
        pixel_values = torch.randn((total_patches, 3, vcfg.patch_size, vcfg.patch_size), dtype=dtype)
        image_grid_thw = torch.tensor([[t, h, w]] * batch_size, dtype=torch.long)
        for b in range(batch_size):
            input_ids[b, :n_merged] = cfg.image_token_id
            labels[b, :n_merged] = -100
        valid_token_count = (labels[:, 1:] != -100).sum(dim=1, keepdim=True)
        sample["input_ids"] = input_ids
        sample["labels"] = labels
        sample["valid_token_count"] = valid_token_count
        sample["pixel_values"] = pixel_values
        sample["image_grid_thw"] = image_grid_thw
    return sample
