"""Registered nnScaler custom ops for YOCO Sparse MoE (fused EP + decomposed ETP)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.activations import ACT2FN

from nnscaler.graph.function.dimops import DimopSplit, TransformRule
from nnscaler.graph.parser.register import register_op
from nnscaler.ir.cten import IRObject


def _unwrap_opt_int(val: object) -> int | None:
    if isinstance(val, IRObject):
        val = val.value
    if val is None:
        return None
    return int(val)


def _yoco_route_anno(
    hidden_states,
    router_weight,
    top_k: int = 8,
    norm_eps: float = 1e-6,
    routed_scaling_factor: float = 1.0,
    norm_topk_prob: bool = True,
) -> str:
    prefix = " ".join(f"d{i}" for i in range(len(hidden_states.shape) - 1))
    k_val = int(top_k)
    return f"{prefix} h^, E^ h^ -> {prefix} {k_val}, {prefix} {k_val}"


def _yoco_route_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    top_k: int = 8,
    norm_eps: float = 1e-6,
    routed_scaling_factor: float = 1.0,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = (*hidden_states.shape[:-1], int(top_k))
    needs_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad or router_weight.requires_grad
    )
    weights = torch.empty(
        out_shape,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
        requires_grad=needs_grad,
    )
    if hidden_states.is_meta:
        indices = torch.empty(out_shape, dtype=torch.int64, device=hidden_states.device)
    else:
        num_experts = max(int(router_weight.shape[0]), 1)
        numel = 1
        for dim in out_shape:
            numel *= dim
        indices = (
            torch.arange(numel, dtype=torch.int64, device=hidden_states.device) % num_experts
        ).reshape(out_shape)
    return weights, indices


@register_op(_yoco_route_anno, fake_fn=_yoco_route_fake)
def yoco_moe_route(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    top_k: int = 8,
    norm_eps: float = 1e-6,
    routed_scaling_factor: float = 1.0,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-row-normalized top-k softmax router (`norm_linear` + `topk_routing`)."""
    w_float = router_weight.float()
    w_norm = w_float / w_float.norm(dim=1, keepdim=True).clamp(min=float(norm_eps))
    logits = F.linear(hidden_states.float(), w_norm)
    scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
    topk_vals, topk_idx = torch.topk(scores, k=int(top_k), dim=-1)
    if norm_topk_prob:
        topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    routing_weights = topk_vals * float(routed_scaling_factor)
    return routing_weights.to(hidden_states.dtype), topk_idx.to(torch.int64)


def _build_ep_transform_rules() -> tuple[TransformRule, ...]:
    def modifier(kwargs: dict, idx: int, dim: int, num: int, pos: int) -> dict:
        updated = dict(kwargs)
        raw_start = _unwrap_opt_int(updated.get("local_expert_start", 0))
        base_start = 0 if raw_start is None else raw_start
        base_end = _unwrap_opt_int(updated.get("local_expert_end", None))
        if base_end is not None and base_start >= 0:
            total_local = base_end - base_start
            chunk = total_local // num
            updated["local_expert_start"] = base_start + pos * chunk
            updated["local_expert_end"] = base_start + (pos + 1) * chunk
        else:
            # Resolved dynamically from local gate_up_proj.shape[0] (`local_E * pos`)
            updated["local_expert_start"] = -1 - pos
            updated["local_expert_end"] = None
        return updated

    # Rule 0: sequence / batch parallel along dim 0 of token inputs
    seq_rule = TransformRule(
        [
            DimopSplit.D(0),
            DimopSplit.D(0),
            DimopSplit.D(0),
            DimopSplit.R(),
            DimopSplit.R(),
        ],
        [DimopSplit.D(0)],
        None,
    )
    # Rule 1: expert parallel along E+ (inputs 3 and 4, dim 0)
    ep_rule = TransformRule(
        [
            DimopSplit.R(),
            DimopSplit.R(),
            DimopSplit.R(),
            DimopSplit.D(0),
            DimopSplit.D(0),
        ],
        [DimopSplit.V()],
        modifier,
    )
    return (seq_rule, ep_rule)


def _yoco_grouped_gemm_anno(
    hidden_states,
    routing_weights,
    selected_experts,
    gate_up_proj,
    down_proj,
    local_expert_start: int = 0,
    local_expert_end: int | None = None,
    swiglu_limit: float | None = 10.0,
    hidden_act: str = "silu",
) -> str:
    prefix = " ".join(f"d{i}" for i in range(len(hidden_states.shape) - 1))
    return f"{prefix} h^, {prefix} k^, {prefix} k^, E+ twoi^ h^, E+ h^ i^ -> {prefix} h^"


def _yoco_grouped_gemm_fake(
    hidden_states: torch.Tensor,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    local_expert_start: int = 0,
    local_expert_end: int | None = None,
    swiglu_limit: float | None = 10.0,
    hidden_act: str = "silu",
) -> torch.Tensor:
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (hidden_states, routing_weights, gate_up_proj, down_proj)
    )
    return torch.empty(
        hidden_states.shape,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
        requires_grad=needs_grad,
    )


@register_op(
    _yoco_grouped_gemm_anno,
    fake_fn=_yoco_grouped_gemm_fake,
    transform_rules=_build_ep_transform_rules(),
)
def yoco_moe_grouped_gemm(
    hidden_states: torch.Tensor,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    local_expert_start: int = 0,
    local_expert_end: int | None = None,
    swiglu_limit: float | None = 10.0,
    hidden_act: str = "silu",
) -> torch.Tensor:
    """Fused routed clamped-SwiGLU MoE expert execution supporting both CP and EP."""
    orig_shape = hidden_states.shape
    hidden_dim = hidden_states.shape[-1]
    local_experts = gate_up_proj.shape[0]
    moe_inter = down_proj.shape[2]
    act_fn = ACT2FN[str(hidden_act)]

    if local_expert_start < 0:
        ep_pos = -1 - int(local_expert_start)
        expert_start = ep_pos * local_experts
        expert_end = expert_start + local_experts
    else:
        expert_start = int(local_expert_start)
        expert_end = (
            expert_start + local_experts if local_expert_end is None else int(local_expert_end)
        )

    x = hidden_states.reshape(-1, hidden_dim)
    weights = routing_weights.reshape(-1, routing_weights.shape[-1])
    indices = selected_experts.reshape(-1, selected_experts.shape[-1])

    out = torch.zeros_like(x)
    any_routed = False
    for local_idx, global_expert_id in enumerate(range(expert_start, expert_end)):
        token_idx, slot_idx = torch.where(indices == global_expert_id)
        if token_idx.numel() == 0:
            # Preserve zero-valued autograd edge on unrouted local expert weights
            out = out + (
                gate_up_proj[local_idx, :0].sum() + down_proj[local_idx, :0].sum()
            ).to(out.dtype)
            continue
        any_routed = True
        cur_x = x.index_select(0, token_idx)
        gate_up = F.linear(cur_x, gate_up_proj[local_idx])
        gate = gate_up[:, :moe_inter]
        up = gate_up[:, moe_inter:]
        if swiglu_limit is not None:
            limit = float(swiglu_limit)
            gate = torch.clamp(gate, max=limit)
            up = torch.clamp(up, min=-limit, max=limit)
        activated = act_fn(gate) * up
        expert_out = F.linear(activated, down_proj[local_idx])
        slot_w = weights[token_idx, slot_idx].unsqueeze(-1).to(expert_out.dtype)
        out.index_add_(0, token_idx, (expert_out * slot_w).to(out.dtype))

    if not any_routed:
        # Ensure hidden_states and routing_weights also retain zero-valued gradient edges
        out = out + (x[:0].sum() + weights[:0].sum()).to(out.dtype)

    return out.reshape(orig_shape)


# Optional decomposed MoE ops (`expand_moe_ops=True`) enabling Expert Tensor Parallelism (ETP)
def _expanded_gate_up_anno(
    hidden_states,
    selected_experts,
    gate_proj,
    up_proj,
    swiglu_limit: float | None = 10.0,
    hidden_act: str = "silu",
) -> str:
    prefix = " ".join(f"d{i}" for i in range(len(hidden_states.shape) - 1))
    return f"{prefix} h^, {prefix} k^, E^ i h^, E^ i h^ -> {prefix} k^ i"


def _expanded_gate_up_fake(
    hidden_states: torch.Tensor,
    selected_experts: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    swiglu_limit: float | None = 10.0,
    hidden_act: str = "silu",
) -> torch.Tensor:
    out_shape = (*hidden_states.shape[:-1], selected_experts.shape[-1], gate_proj.shape[1])
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (hidden_states, gate_proj, up_proj)
    )
    return torch.empty(
        out_shape,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
        requires_grad=needs_grad,
    )


@register_op(_expanded_gate_up_anno, fake_fn=_expanded_gate_up_fake)
def yoco_moe_expanded_gate_up(
    hidden_states: torch.Tensor,
    selected_experts: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    swiglu_limit: float | None = 10.0,
    hidden_act: str = "silu",
) -> torch.Tensor:
    """Decomposed ETP column-parallel gate/up + clamped SwiGLU."""
    orig_prefix = hidden_states.shape[:-1]
    hidden_dim = hidden_states.shape[-1]
    top_k = selected_experts.shape[-1]
    inter_dim = gate_proj.shape[1]
    act_fn = ACT2FN[str(hidden_act)]

    x = hidden_states.reshape(-1, hidden_dim)
    idx = selected_experts.reshape(-1, top_k)
    num_tokens = x.shape[0]
    activated = x.new_zeros((num_tokens, top_k, inter_dim))

    any_tok = num_tokens > 0
    for expert_id in range(gate_proj.shape[0]):
        tok_idx, slot_idx = torch.where(idx == expert_id)
        if tok_idx.numel() == 0:
            activated = activated + (
                gate_proj[expert_id, :0].sum() + up_proj[expert_id, :0].sum()
            ).to(activated.dtype)
            continue
        cur_x = x.index_select(0, tok_idx)
        gate = F.linear(cur_x, gate_proj[expert_id])
        up = F.linear(cur_x, up_proj[expert_id])
        if swiglu_limit is not None:
            limit = float(swiglu_limit)
            gate = torch.clamp(gate, max=limit)
            up = torch.clamp(up, min=-limit, max=limit)
        activated[tok_idx, slot_idx] = (act_fn(gate) * up).to(activated.dtype)

    if not any_tok:
        activated = activated + x[:0].sum().to(activated.dtype)
    return activated.reshape(*orig_prefix, top_k, inter_dim)


def _expanded_down_anno(
    activated,
    routing_weights,
    selected_experts,
    down_proj,
) -> str:
    prefix = " ".join(f"d{i}" for i in range(len(routing_weights.shape) - 1))
    return f"{prefix} k^ i+, {prefix} k^, {prefix} k^, E^ h^ i+ -> {prefix} h^"


def _expanded_down_fake(
    activated: torch.Tensor,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    down_proj: torch.Tensor,
) -> torch.Tensor:
    out_shape = (*routing_weights.shape[:-1], down_proj.shape[1])
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (activated, routing_weights, down_proj)
    )
    return torch.empty(
        out_shape,
        dtype=activated.dtype,
        device=activated.device,
        requires_grad=needs_grad,
    )


@register_op(_expanded_down_anno, fake_fn=_expanded_down_fake)
def yoco_moe_expanded_down(
    activated: torch.Tensor,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    down_proj: torch.Tensor,
) -> torch.Tensor:
    """Decomposed ETP row-parallel down_proj + top-k weighted combine."""
    orig_prefix = routing_weights.shape[:-1]
    top_k = routing_weights.shape[-1]
    inter_dim = activated.shape[-1]
    hidden_dim = down_proj.shape[1]

    act = activated.reshape(-1, top_k, inter_dim)
    weights = routing_weights.reshape(-1, top_k)
    idx = selected_experts.reshape(-1, top_k)
    out = act.new_zeros((act.shape[0], hidden_dim))

    for expert_id in range(down_proj.shape[0]):
        tok_idx, slot_idx = torch.where(idx == expert_id)
        if tok_idx.numel() == 0:
            out = out + down_proj[expert_id, :0].sum().to(out.dtype)
            continue
        cur_act = act[tok_idx, slot_idx]
        proj = F.linear(cur_act, down_proj[expert_id])
        weighted = proj * weights[tok_idx, slot_idx].unsqueeze(-1).to(proj.dtype)
        out.index_add_(0, tok_idx, weighted.to(out.dtype))

    if act.shape[0] == 0:
        out = out + (act[:0].sum() + weights[:0].sum()).to(out.dtype)
    return out.reshape(*orig_prefix, hidden_dim)
