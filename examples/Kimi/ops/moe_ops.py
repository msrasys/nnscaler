# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Custom nnScaler operators for Kimi-Linear and Kimi-K2.5 Sparse MoE.

Supports both:
  - Mode A (`expand_moe_ops=False`, default): `kimi_moe_route` + fused `kimi_moe_grouped_gemm`
    with `TransformRule` for Expert Parallelism (`EP`).
  - Mode B (`expand_moe_ops=True`, opt-in): `kimi_moe_permute` -> `kimi_grouped_linear`
    (EP + ETP) -> `kimi_moe_unpermute`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from nnscaler.graph.function.dimops import DimopSplit, TransformRule
from nnscaler.graph.parser.register import CustomizedOps, register_op
from nnscaler.ir.cten import IRObject

try:
    from grouped_gemm.ops import gmm as _cutlass_gmm
except Exception:  # pragma: no cover - optional CUTLASS package
    _cutlass_gmm = None


def _unwrap_int(val: Any) -> int:
    return int(val.value) if isinstance(val, IRObject) else int(val)


def _apply_act_and_mul(
    gate: torch.Tensor,
    up: torch.Tensor,
    hidden_act: str,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
) -> torch.Tensor:
    if hidden_act == "situ":
        orig_dtype = gate.dtype
        gf = gate.float()
        uf = up.float()
        situ_a = situ_beta * torch.tanh(gf / situ_beta) * torch.sigmoid(gf)
        if situ_linear_beta > 0.0:
            uf = situ_linear_beta * torch.tanh(uf / situ_linear_beta)
        return (situ_a * uf).to(orig_dtype)
    if hidden_act == "silu":
        return F.silu(gate) * up
    if hidden_act == "gelu":
        return F.gelu(gate) * up
    raise ValueError(f"Unsupported MoE hidden_act: {hidden_act}")


def kimi_moe_route(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int = 8,
    n_group: int = 8,
    topk_group: int = 4,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 2.5,
    scoring_func: str = "sigmoid",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Kimi-Linear / Kimi-K2.x / Kimi-K3 sigmoid/softmax + optional group-limited top-k router."""
    num_experts = router_weight.shape[0]
    hidden_dim = router_weight.shape[1]
    flat = hidden_states.view(-1, hidden_dim)
    router_logits = F.linear(flat.type(torch.float32), router_weight.type(torch.float32))
    if scoring_func == "sigmoid":
        scores = router_logits.sigmoid()
    elif scoring_func == "softmax":
        scores = router_logits.softmax(dim=-1)
    else:
        raise ValueError(f"Unsupported MoE scoring_func: {scoring_func!r}")
    scores_for_choice = scores + e_score_correction_bias.unsqueeze(0)
    if n_group > 1 and n_group > topk_group:
        group_scores = (
            scores_for_choice.view(-1, n_group, num_experts // n_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, n_group, num_experts // n_group)
            .reshape(-1, num_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
    topk_indices = torch.topk(scores_for_choice, k=top_k, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_indices)
    if top_k > 1 and norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weights = topk_weights * routed_scaling_factor
    return topk_indices, topk_weights


def kimi_moe_route_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int = 8,
    n_group: int = 8,
    topk_group: int = 4,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 2.5,
    scoring_func: str = "sigmoid",
) -> tuple[torch.Tensor, torch.Tensor]:
    t = hidden_states.numel() // hidden_states.shape[-1]
    num_experts = router_weight.shape[0]
    if hidden_states.is_meta:
        idx = torch.empty((t, top_k), dtype=torch.int64, device=hidden_states.device)
    else:
        idx = (torch.arange(t * top_k, dtype=torch.int64, device=hidden_states.device) % num_experts).view(t, top_k)
    return (
        idx,
        torch.empty(
            (t, top_k), dtype=torch.float32, device=hidden_states.device,
            requires_grad=torch.is_grad_enabled() and (hidden_states.requires_grad or router_weight.requires_grad),
        ),
    )


def kimi_moe_route_anno(*args: Any, **kwargs: Any) -> str:
    if len(args) < 3:
        raise ValueError(f"kimi_moe_route expects 3 tensor inputs, got {len(args)}")
    top_k = _unwrap_int(args[3] if len(args) >= 4 else kwargs.get("top_k", 8))
    return f"t h^, E^ h^, E^ -> t {top_k}^, t {top_k}^"


def kimi_moe_grouped_gemm(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    hidden_act: str = "silu",
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    local_expert_start: int = 0,
    local_expert_end: int = -1,
    _total_experts: int = -1,
) -> torch.Tensor:
    """Fused 3D routed MoE experts matching `KimiLinearExperts` / `DeepseekV3Experts` / `KimiK3Experts`."""
    num_local_experts = gate_up_proj.shape[0]
    if local_expert_end < 0:
        local_expert_end = local_expert_start + num_local_experts

    anchor = sum(
        tensor[:0].sum().to(hidden_states.dtype)
        for tensor in (hidden_states, topk_weights, gate_up_proj, down_proj)
    )
    if hidden_states.shape[0] == 0 or topk_indices.numel() == 0:
        return hidden_states.new_zeros(hidden_states.shape) + anchor

    if (
        hidden_states.is_cuda
        and _cutlass_gmm is not None
        and hidden_states.dtype == gate_up_proj.dtype == down_proj.dtype == torch.bfloat16
    ):
        local_mask = (topk_indices >= local_expert_start) & (topk_indices < local_expert_end)
        if not local_mask.any():
            return hidden_states.new_zeros(hidden_states.shape) + anchor
        token_idx, slot_idx = torch.where(local_mask)
        local_expert_ids = topk_indices[token_idx, slot_idx] - local_expert_start
        order = torch.argsort(local_expert_ids, stable=True)
        sorted_tokens = token_idx[order]
        sorted_probs = topk_weights[token_idx[order], slot_idx[order]].unsqueeze(-1)
        sorted_experts = local_expert_ids[order]
        permuted_x = hidden_states.index_select(0, sorted_tokens)
        counts = torch.bincount(sorted_experts, minlength=num_local_experts).cpu().to(torch.long)

        gate_up = _cutlass_gmm(permuted_x, gate_up_proj, counts, trans_b=True)
        gate, up = gate_up.chunk(2, dim=-1)
        inter = _apply_act_and_mul(
            gate, up, hidden_act, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta
        )
        expert_out = _cutlass_gmm(inter, down_proj, counts, trans_b=True)
        weighted = (expert_out * sorted_probs).to(hidden_states.dtype)
        out = hidden_states.new_zeros(hidden_states.shape)
        return out.index_add(0, sorted_tokens, weighted)

    final_hidden_states = hidden_states.new_zeros(hidden_states.shape) + anchor
    num_global_experts = max(local_expert_end, int(topk_indices.max().item()) + 1)
    expert_mask = F.one_hot(topk_indices.long(), num_classes=num_global_experts).permute(2, 1, 0)

    for local_idx in range(num_local_experts):
        global_idx = local_expert_start + local_idx
        top_x, token_idx = torch.where(expert_mask[global_idx])
        if token_idx.numel() == 0:
            continue
        current_state = hidden_states[token_idx]
        gate_up = F.linear(current_state, gate_up_proj[local_idx])
        gate, up = gate_up.chunk(2, dim=-1)
        current_hidden = _apply_act_and_mul(
            gate, up, hidden_act, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta
        )
        current_hidden = F.linear(current_hidden, down_proj[local_idx])
        current_hidden = current_hidden * topk_weights[token_idx, top_x, None]
        final_hidden_states = final_hidden_states.index_add(
            0, token_idx, current_hidden.to(final_hidden_states.dtype)
        )
    return final_hidden_states


def kimi_moe_grouped_gemm_fake(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    hidden_act: str = "silu",
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    local_expert_start: int = 0,
    local_expert_end: int = -1,
    _total_experts: int = -1,
) -> torch.Tensor:
    return torch.empty_like(
        hidden_states,
        requires_grad=torch.is_grad_enabled() and any(
            tensor.requires_grad for tensor in (hidden_states, topk_weights, gate_up_proj, down_proj)
        ),
    )


def kimi_moe_grouped_gemm_anno(*args: Any, **kwargs: Any) -> str:
    if len(args) < 5:
        raise ValueError(f"kimi_moe_grouped_gemm expects 5 tensor inputs, got {len(args)}")
    return "t h^, t k^, t k^, E+ m^ h^, E+ h^ n^ -> t h^"


def build_fused_ep_transform_rule() -> TransformRule:
    itransform = [
        DimopSplit.R(),
        DimopSplit.R(),
        DimopSplit.R(),
        DimopSplit.D(0),
        DimopSplit.D(0),
    ]
    otransform = [DimopSplit.V()]

    def modifier(kwargs: dict[str, Any], idx: int, dim: int, num: int, pos: int) -> dict[str, Any]:
        new_kwargs = dict(kwargs)
        orig_start = _unwrap_int(new_kwargs.get("local_expert_start", 0))
        orig_end = _unwrap_int(new_kwargs.get("local_expert_end", -1))
        total_local = orig_end - orig_start if orig_end > orig_start else _unwrap_int(new_kwargs.get("_total_experts", -1))
        if total_local > 0:
            per = total_local // num
            new_kwargs["local_expert_start"] = orig_start + pos * per
            new_kwargs["local_expert_end"] = orig_start + (pos + 1) * per
        return new_kwargs

    return TransformRule(itransform, otransform, modifier)


def kimi_moe_permute(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int = 8,
    local_expert_start: int = 0,
    local_expert_end: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if local_expert_end < 0:
        local_expert_end = num_experts
    num_local = local_expert_end - local_expert_start
    flat_idx = topk_indices.reshape(-1)
    mask = (flat_idx >= local_expert_start) & (flat_idx < local_expert_end)
    valid_pos = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    token_indices = valid_pos // topk_indices.shape[1]
    slot_indices = valid_pos % topk_indices.shape[1]
    local_experts = flat_idx[valid_pos] - local_expert_start
    order = torch.argsort(local_experts, stable=True)
    token_indices = token_indices[order]
    slot_indices = slot_indices[order]
    sorted_local_experts = local_experts[order]
    expert_counts = torch.bincount(sorted_local_experts, minlength=num_local)
    permuted = hidden_states.index_select(0, token_indices)
    return permuted, expert_counts, token_indices, slot_indices


def kimi_moe_permute_fake(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int = 8,
    local_expert_start: int = 0,
    local_expert_end: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if local_expert_end < 0:
        local_expert_end = num_experts
    num_local = local_expert_end - local_expert_start
    t, k = topk_indices.shape
    h = hidden_states.shape[-1]
    dev = hidden_states.device
    counts = torch.zeros((num_local,), dtype=torch.int64, device=dev)
    if not counts.is_meta and num_local > 0:
        counts[0] = t * k
    tok_idx = (
        torch.empty((t * k,), dtype=torch.int64, device=dev)
        if hidden_states.is_meta
        else (torch.arange(t * k, dtype=torch.int64, device=dev) // max(1, k))
    )
    slot_idx = (
        torch.empty((t * k,), dtype=torch.int64, device=dev)
        if hidden_states.is_meta
        else (torch.arange(t * k, dtype=torch.int64, device=dev) % max(1, k))
    )
    return (
        torch.empty(
            (t * k, h), dtype=hidden_states.dtype, device=dev,
            requires_grad=torch.is_grad_enabled() and hidden_states.requires_grad,
        ),
        counts,
        tok_idx,
        slot_idx,
    )


def kimi_moe_permute_anno(*args: Any, **kwargs: Any) -> str:
    if len(args) < 2:
        raise ValueError(f"kimi_moe_permute expects 2 tensor inputs, got {len(args)}")
    tk_len = args[0].shape[0] * args[1].shape[1]
    num_experts = _unwrap_int(kwargs.get("num_experts", 8))
    local_start = _unwrap_int(kwargs.get("local_expert_start", 0))
    local_end = _unwrap_int(kwargs.get("local_expert_end", -1))
    num_local = (num_experts - local_start) if local_end < 0 else (local_end - local_start)
    return f"t^ h^, t^ k^ -> {tk_len}^ h^, {num_local}^, {tk_len}^, {tk_len}^"


def kimi_grouped_linear(
    permuted_tokens: torch.Tensor,
    expert_counts: torch.Tensor,
    weight: torch.Tensor,
    local_expert_start: int = 0,
    local_expert_end: int = -1,
) -> torch.Tensor:
    num_local = weight.shape[0]
    if local_expert_end < 0:
        local_expert_end = local_expert_start + num_local
    counts = expert_counts.tolist()
    all_chunks = torch.split(permuted_tokens, counts, dim=0)
    out_features = weight.shape[1]
    anchor = permuted_tokens[:0].sum() + weight[:0].sum().to(permuted_tokens.dtype)
    outs = []
    for g_idx, c in enumerate(counts):
        if local_expert_start <= g_idx < local_expert_end:
            outs.append(F.linear(all_chunks[g_idx], weight[g_idx - local_expert_start]))
        else:
            outs.append(permuted_tokens.new_zeros((c, out_features)))
    if not outs:
        return permuted_tokens.new_zeros((0, out_features)) + anchor
    return torch.cat(outs, dim=0) + anchor


def kimi_grouped_linear_fake(
    permuted_tokens: torch.Tensor,
    expert_counts: torch.Tensor,
    weight: torch.Tensor,
    local_expert_start: int = 0,
    local_expert_end: int = -1,
) -> torch.Tensor:
    return permuted_tokens.new_empty(
        (permuted_tokens.shape[0], weight.shape[1]),
        requires_grad=torch.is_grad_enabled() and (permuted_tokens.requires_grad or weight.requires_grad),
    )


def kimi_grouped_linear_anno(*args: Any, **kwargs: Any) -> str:
    return "tk^ k+, g^, E+ m k+ -> tk^ m"


def build_grouped_linear_ep_rule() -> TransformRule:
    itransform = [DimopSplit.R(), DimopSplit.R(), DimopSplit.D(0)]
    otransform = [DimopSplit.V()]

    def modifier(kwargs: dict[str, Any], idx: int, dim: int, num: int, pos: int) -> dict[str, Any]:
        new_kwargs = dict(kwargs)
        orig_start = _unwrap_int(new_kwargs.get("local_expert_start", 0))
        orig_end = _unwrap_int(new_kwargs.get("local_expert_end", -1))
        total_local = orig_end - orig_start
        if total_local > 0:
            per = total_local // num
            new_kwargs["local_expert_start"] = orig_start + pos * per
            new_kwargs["local_expert_end"] = orig_start + (pos + 1) * per
        return new_kwargs

    return TransformRule(itransform, otransform, modifier)


def kimi_moe_unpermute(
    expert_outputs: torch.Tensor,
    topk_weights: torch.Tensor,
    token_indices: torch.Tensor,
    slot_indices: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    anchor = expert_outputs[:0].sum() + topk_weights[:0].sum().to(expert_outputs.dtype)
    out = expert_outputs.new_zeros((num_tokens, expert_outputs.shape[-1])) + anchor
    if token_indices.numel() == 0:
        return out
    weights = topk_weights[token_indices, slot_indices].unsqueeze(-1)
    weighted = expert_outputs * weights
    return out.index_add(0, token_indices, weighted.to(out.dtype))


def kimi_moe_unpermute_fake(
    expert_outputs: torch.Tensor,
    topk_weights: torch.Tensor,
    token_indices: torch.Tensor,
    slot_indices: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    return expert_outputs.new_empty(
        (num_tokens, expert_outputs.shape[-1]),
        requires_grad=torch.is_grad_enabled() and (expert_outputs.requires_grad or topk_weights.requires_grad),
    )


def kimi_moe_unpermute_anno(*args: Any, **kwargs: Any) -> str:
    return "tk^ h^, t^ k^, tk^, tk^ -> t^ h^"


def register_moe_ops() -> dict[str, str]:
    """Idempotently register all Kimi MoE operators."""
    status: dict[str, str] = {}
    specs = (
        (kimi_moe_route, kimi_moe_route_anno, kimi_moe_route_fake, None),
        (kimi_moe_grouped_gemm, kimi_moe_grouped_gemm_anno, kimi_moe_grouped_gemm_fake, (build_fused_ep_transform_rule(),)),
        (kimi_moe_permute, kimi_moe_permute_anno, kimi_moe_permute_fake, None),
        (kimi_grouped_linear, kimi_grouped_linear_anno, kimi_grouped_linear_fake, (build_grouped_linear_ep_rule(),)),
        (kimi_moe_unpermute, kimi_moe_unpermute_anno, kimi_moe_unpermute_fake, None),
    )
    for fn, anno, fake_fn, rules in specs:
        sig = f"{fn.__module__}.{fn.__qualname__}"
        if sig in CustomizedOps.kOpMap:
            status[sig] = "already_registered"
            continue
        if rules is not None:
            register_op(anno, fake_fn=fake_fn, transform_rules=rules)(fn)
        else:
            register_op(anno, fake_fn=fake_fn)(fn)
        status[sig] = "registered"
    return status
