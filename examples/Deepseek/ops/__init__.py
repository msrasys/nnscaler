# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Custom nnScaler operators for DeepSeek MLA, V3.2 DSA, V4 HCA/CSA/SinkAttn, and Sparse MoE."""

from examples.Deepseek.ops.mla_ops import (
    deepseek_mla_concat_kv,
    deepseek_v32_dsa_index_mask,
    register_mla_ops,
)
from examples.Deepseek.ops.moe_ops import (
    deepseek_grouped_linear,
    deepseek_moe_grouped_gemm,
    deepseek_moe_permute,
    deepseek_moe_unpermute,
    deepseek_v2_moe_route,
    deepseek_v3_moe_route,
    deepseek_v4_hash_route,
    deepseek_v4_topk_route,
    register_moe_ops,
)
from examples.Deepseek.ops.v4_ops import (
    apply_v4_interleaved_rope,
    deepseek_v4_csa_block_bias,
    deepseek_v4_grouped_linear,
    deepseek_v4_hca_block_bias,
    deepseek_v4_sink_attn,
    deepseek_v4_sinkhorn,
    register_v4_ops,
)
from examples.Deepseek.ops.v41_ops import (
    deepseek_engram_lookup,
    deepseek_engram_ngram_hash,
    deepseek_v41_csa2_block_bias,
    deepseek_v41_csa2_candidate_index,
    deepseek_v41_csa2_candidate_source,
    deepseek_v41_embed_scatter,
    deepseek_v41_hc_split_sinkhorn,
    deepseek_v41_index_k,
    deepseek_v41_signed_sqrt_gate,
    deepseek_v41_sliding_mask,
    deepseek_v41_topk_route,
    deepseek_v41_topk_route_vl,
    register_v41_ops,
)


def register_all_deepseek_ops() -> dict[str, str]:
    status: dict[str, str] = {}
    status.update(register_mla_ops())
    status.update(register_moe_ops())
    status.update(register_v4_ops())
    status.update(register_v41_ops())
    return status


__all__ = [
    "apply_v4_interleaved_rope",
    "deepseek_mla_concat_kv",
    "deepseek_v32_dsa_index_mask",
    "deepseek_v4_sink_attn",
    "deepseek_v4_grouped_linear",
    "deepseek_v4_hca_block_bias",
    "deepseek_v4_csa_block_bias",
    "deepseek_v2_moe_route",
    "deepseek_v3_moe_route",
    "deepseek_v4_topk_route",
    "deepseek_v4_hash_route",
    "deepseek_moe_grouped_gemm",
    "deepseek_moe_permute",
    "deepseek_grouped_linear",
    "deepseek_moe_unpermute",
    "register_mla_ops",
    "register_moe_ops",
    "register_v4_ops",
    "register_all_deepseek_ops",
]
