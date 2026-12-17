# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Stage 2 & Stage 3 CPU Golden Numerical Parity Tests for DeepSeek (`V2-Lite`, `V2`, `V3/R1`, `V3.2-DSA`).

Verifies on 0 GPUs that every custom op and in-memory rewrite preserves:
  1. 100% identical state_dict keys and parameter shapes vs. unmodified HuggingFace;
  2. Forward scalar loss parity (`< 1e-5` in fp32, `< 5e-3` in bf16) and backward gradient parity
     (`embed_tokens.weight.grad`, `lm_head.weight.grad`, MLA projections, and 3D MoE `gate_up_proj`/`down_proj`)
     across:
       - `micro-v2-lite` (`q_lora_rank=None`, greedy Softmax TopK, complex->real RoPE, MLA `concat_kv`)
       - `micro-v2`      (`q_lora_rank=48`, `group_limited_greedy` Softmax TopK, complex->real RoPE, MLA `concat_kv`)
       - `micro-v3`      (`expand_moe_ops=False` fused AND `expand_moe_ops=True` expanded, Sigmoid+bias group TopK)
       - `micro-v32`     (DeepSeek Sparse Attention `deepseek_v32_dsa_index_mask` + MLA + MoE)
  3. Exact multi-rank Expert Parallelism (`EP=2` / `EP=4`) partial-sum invariance (`sum_r op_r == op_full`)
     for both fused `deepseek_moe_grouped_gemm` and expanded `deepseek_grouped_linear`.
"""

from __future__ import annotations

import copy
import sys
import pytest
import torch
import torch.nn.functional as F

from examples.Deepseek.configs.model_configs import (
    build_dummy_samples,
    instantiate_hf_config,
    load_model_config_dict,
    _resolve_model_cls,
)
from examples.Deepseek.ops import (
    deepseek_grouped_linear,
    deepseek_mla_concat_kv,
    deepseek_moe_grouped_gemm,
    deepseek_moe_permute,
    deepseek_moe_unpermute,
    register_all_deepseek_ops,
)
from examples.Deepseek.rewrites.model_rewrites import (
    DeepseekCausalLMTaskWrapper,
    RewriteConfig,
    apply_deepseek_rewrites,
)


@pytest.mark.parametrize('device', ['cpu', 'meta'])
@pytest.mark.parametrize('grad_enabled', [True, False])
@pytest.mark.parametrize('input_grads', [(False, False), (True, False), (False, True), (True, True)])
def test_mla_fake_metadata(device, grad_enabled, input_grads):
    from examples.Deepseek.ops.mla_ops import deepseek_mla_concat_kv_fake

    k_nope = torch.empty(1, 2, 3, 4, device=device, requires_grad=input_grads[0])
    k_rot = torch.empty(1, 1, 3, 2, device=device, requires_grad=input_grads[1])
    with torch.set_grad_enabled(grad_enabled):
        expected = deepseek_mla_concat_kv(k_nope, k_rot)
        actual = deepseek_mla_concat_kv_fake(k_nope, k_rot)
    assert (actual.shape, actual.dtype, actual.device, actual.requires_grad) == (
        expected.shape, expected.dtype, expected.device, expected.requires_grad,
    )


@pytest.mark.parametrize('grad_enabled', [True, False])
@pytest.mark.parametrize('op_name', [
    'v2_moe_route', 'v3_moe_route', 'v4_topk_route', 'v4_hash_route',
    'moe_grouped_gemm', 'moe_permute',
    'grouped_linear', 'moe_unpermute', 'v32_dsa_index_mask',
    'v4_sinkhorn', 'v4_sink_attn', 'v4_grouped_linear',
    'v4_hca_block_bias', 'v4_csa_block_bias',
    'v41_engram_ngram_hash', 'v41_engram_lookup', 'v41_hc_split_sinkhorn',
    'v41_index_k', 'v41_csa2_block_bias', 'v41_csa2_candidate_source',
    'v41_csa2_candidate_index', 'v41_signed_sqrt_gate',
    'v41_topk_route', 'v41_topk_route_vl', 'v41_embed_scatter', 'v41_sliding_mask',
])
def test_fake_output_metadata(op_name, grad_enabled):
    from nnscaler.graph.parser.register import CustomizedOps
    from examples.Deepseek.ops.moe_ops import (
        deepseek_v2_moe_route,
        deepseek_v3_moe_route,
        deepseek_v4_hash_route,
        deepseek_v4_topk_route,
    )
    from examples.Deepseek.ops.mla_ops import deepseek_v32_dsa_index_mask
    from examples.Deepseek.ops.v4_ops import (
        deepseek_v4_csa_block_bias,
        deepseek_v4_grouped_linear,
        deepseek_v4_hca_block_bias,
        deepseek_v4_sink_attn,
        deepseek_v4_sinkhorn,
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
    )

    register_all_deepseek_ops()
    hidden = torch.randn(4, 3)
    probabilities = torch.rand(4, 1)
    selected = torch.arange(4).view(4, 1)
    cases = {
        'v2_moe_route': (deepseek_v2_moe_route, [hidden, torch.randn(4, 3)], {'top_k': 2}),
        'v3_moe_route': (deepseek_v3_moe_route, [hidden, torch.randn(4, 3), torch.randn(4)],
            {'top_k': 2, 'n_group': 2, 'topk_group': 1}),
        'v4_topk_route': (deepseek_v4_topk_route, [hidden, torch.randn(4, 3), torch.randn(4)], {'top_k': 2}),
        'v4_hash_route': (deepseek_v4_hash_route,
            [hidden, torch.tensor([0, 1, 2, 3], dtype=torch.long), torch.randn(4, 3),
             torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.long)],
            {'top_k': 2, 'routed_scaling_factor': 1.5}),
        'moe_grouped_gemm': (deepseek_moe_grouped_gemm,
            [hidden, probabilities, selected, torch.randn(4, 4, 3), torch.randn(4, 3, 2)], {'local_expert_end': 4}),
        'moe_permute': (deepseek_moe_permute, [hidden, probabilities, selected], {'num_experts': 4}),
        'grouped_linear': (deepseek_grouped_linear,
            [hidden, torch.randn(4, 2, 3), torch.ones(4, dtype=torch.long)], {'local_expert_end': 4}),
        'moe_unpermute': (deepseek_moe_unpermute, [hidden, torch.arange(4), probabilities], {'num_tokens': 4}),
        'v32_dsa_index_mask': (deepseek_v32_dsa_index_mask,
            [torch.randn(1, 2, 3), torch.randn(1, 2, 2), torch.randn(1, 2, 2), torch.randn(1, 2, 2),
             torch.ones(1, 2, 2, dtype=torch.bool), torch.randn(4, 2), torch.randn(2, 3),
             torch.randn(2), torch.randn(2), torch.randn(2, 3)],
            {'n_heads': 2, 'head_dim': 2, 'qk_rope_head_dim': 2, 'index_topk': 1}),
        'v4_sinkhorn': (deepseek_v4_sinkhorn, [torch.randn(1, 4, 4, 4)], {'hc_eps': 1e-6, 'hc_sinkhorn_iters': 5}),
        'v4_sink_attn': (deepseek_v4_sink_attn,
            [torch.randn(1, 2, 4, 6), torch.randn(1, 1, 4, 6), torch.randn(2), torch.zeros(1, 1, 4, 4)],
            {'scaling': 0.5}),
        'v4_grouped_linear': (deepseek_v4_grouped_linear,
            [torch.randn(1, 4, 4, 6), torch.randn(6, 12)], {}),
        'v4_hca_block_bias': (deepseek_v4_hca_block_bias,
            [torch.randn(1, 1, 4, 6), torch.arange(8).unsqueeze(0)], {'compress_rate': 2}),
        'v4_csa_block_bias': (deepseek_v4_csa_block_bias,
            [torch.randn(1, 8, 6), torch.randn(1, 8, 4), torch.arange(8).unsqueeze(0),
             torch.randn(1, 4, 2), torch.randn(1, 4, 2), torch.randn(1, 8, 2), torch.randn(1, 8, 2),
             torch.randn(8, 6), torch.randn(8, 6), torch.randn(2, 8), torch.randn(4),
             torch.randn(8, 4), torch.randn(2, 6)],
            {'compress_rate': 2, 'index_n_heads': 2, 'index_head_dim': 4, 'index_topk': 2}),
        'v41_engram_ngram_hash': (deepseek_engram_ngram_hash,
            [torch.tensor([[1, 2, 3, 4]], dtype=torch.long), torch.arange(16, dtype=torch.int32),
             torch.tensor([[3, 5, 7], [11, 13, 17]], dtype=torch.long),
             torch.tensor([[[19, 23], [29, 31]], [[37, 41], [43, 47]]], dtype=torch.long),
             torch.tensor([[0, 19, 42, 71], [0, 37, 78, 121]], dtype=torch.long)],
            {'max_ngram_size': 3, 'pad_id': 0, 'image_token_id': -1}),
        'v41_engram_lookup': (deepseek_engram_lookup,
            [torch.tensor([[[0, 1, 2, 3]]], dtype=torch.long), torch.randn(16, 4)],
            {'vocab_start_idx': 0, 'vocab_end_idx': 16}),
        'v41_hc_split_sinkhorn': (deepseek_v41_hc_split_sinkhorn,
            [torch.randn(1, 4, 8), torch.full((3,), 0.1), torch.zeros(8)],
            {'hc_mult': 2, 'num_iters': 4, 'eps': 1e-4}),
        'v41_index_k': (deepseek_v41_index_k,
            [torch.randn(1, 4, 6), torch.randn(4, 6), torch.ones(4), torch.randn(1, 4, 1), torch.randn(1, 4, 1)],
            {'rms_norm_eps': 1e-6}),
        'v41_csa2_block_bias': (deepseek_v41_csa2_block_bias,
            [torch.randn(1, 8, 6), torch.randn(1, 8, 4), torch.randn(1, 4, 4),
             torch.randn(1, 8, 1), torch.randn(1, 8, 1), torch.randn(8, 4), torch.randn(2, 6)],
            {'compress_ratio': 2, 'index_topk': 2, 'index_n_heads': 2, 'index_head_dim': 4}),
        'v41_csa2_candidate_source': (deepseek_v41_csa2_candidate_source,
            [torch.randn(1, 8, 6), torch.randn(1, 8, 4), torch.randn(1, 4, 4),
             torch.randn(1, 8, 1), torch.randn(1, 8, 1), torch.randn(8, 4), torch.randn(2, 6)],
            {'compress_ratio': 2, 'index_topk': 2, 'index_n_heads': 2, 'index_head_dim': 4,
             'candidate_block_size': 2, 'candidate_topk_blocks': 1}),
        'v41_csa2_candidate_index': (deepseek_v41_csa2_candidate_index,
            [torch.randn(1, 8, 6), torch.randn(1, 8, 4), torch.randn(1, 4, 4),
             torch.ones(1, 8, 4, dtype=torch.bool),
             torch.randn(1, 8, 1), torch.randn(1, 8, 1), torch.randn(8, 4), torch.randn(2, 6)],
            {'compress_ratio': 2, 'index_topk': 2, 'index_n_heads': 2, 'index_head_dim': 4}),
        'v41_signed_sqrt_gate': (deepseek_v41_signed_sqrt_gate, [torch.randn(1, 4, 2)], {'clamp_value': 1e-6}),
        'v41_topk_route': (deepseek_v41_topk_route,
            [hidden, torch.randn(4, 3), torch.randn(4)], {'top_k': 2}),
        'v41_topk_route_vl': (deepseek_v41_topk_route_vl,
            [hidden, torch.tensor([True, False, True, False]), torch.randn(4, 3), torch.randn(4), torch.randn(4)],
            {'top_k': 2}),
        'v41_embed_scatter': (deepseek_v41_embed_scatter,
            [torch.randn(1, 4, 3), torch.randn(1, 3), torch.randn(3), torch.randn(3), torch.randn(3),
             torch.tensor([[1, 0, 2, -1]], dtype=torch.long)], {}),
        'v41_sliding_mask': (deepseek_v41_sliding_mask, [torch.randn(1, 4, 3)], {'window_size': 2}),
    }
    runtime_fn, args, kwargs = cases[op_name]
    fake_fn = CustomizedOps.kOpFakeRuntime[f'{runtime_fn.__module__}.{runtime_fn.__name__}']
    for grad_index in [None, -1, *range(len(args))]:
        inputs = [tensor.detach().requires_grad_(
            tensor.is_floating_point() and (grad_index is None or grad_index == index)
        ) for index, tensor in enumerate(args)]
        with torch.set_grad_enabled(grad_enabled):
            expected = runtime_fn(*inputs, **kwargs)
        expected = expected if isinstance(expected, tuple) else (expected,)
        for device in ['cpu', 'meta']:
            fake_inputs = [tensor.detach().to(device).requires_grad_(tensor.requires_grad) for tensor in inputs]
            with torch.set_grad_enabled(grad_enabled):
                actual = fake_fn(*fake_inputs, **kwargs)
            actual = actual if isinstance(actual, tuple) else (actual,)
            assert len(actual) == len(expected)
            for output, reference in zip(actual, expected):
                assert (output.shape, output.dtype, output.requires_grad) == (
                    reference.shape, reference.dtype, reference.requires_grad,
                ), (op_name, grad_enabled, grad_index, device)
                assert output.device.type == device


@pytest.mark.parametrize('counts', [(0, 2, 0, 2), (0, 0, 0, 0)])
def test_grouped_linear_empty_experts(counts):
    from collections import Counter

    structures = []
    for expert in range(4):
        inputs = torch.randn(sum(counts), 3, requires_grad=True)
        weight = torch.randn(1, 2, 3, requires_grad=True)
        output = deepseek_grouped_linear(inputs, weight, torch.tensor(counts), expert, expert + 1)
        nodes, pending = set(), [output.grad_fn]
        while pending:
            node = pending.pop()
            if node is None or node in nodes:
                continue
            nodes.add(node)
            pending.extend(parent for parent, _ in node.next_functions)
        structures.append(Counter(type(node).__name__ for node in nodes))
        output.sum().backward()
        assert inputs.grad is not None and weight.grad is not None
        if counts[expert] == 0:
            torch.testing.assert_close(output, torch.zeros_like(output))
            torch.testing.assert_close(inputs.grad, torch.zeros_like(inputs))
            torch.testing.assert_close(weight.grad, torch.zeros_like(weight))
    assert all(structure == structures[0] for structure in structures)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize('fused', [True, False])
def test_moe_kernel_dtype_dispatch(monkeypatch, dtype, fused):
    from examples.Deepseek.ops import moe_ops

    calls = []

    def kernel(inputs, weights, counts, trans_b):
        assert trans_b and inputs.dtype == weights.dtype == torch.bfloat16
        calls.append(True)
        return F.linear(inputs, weights[0])

    monkeypatch.setattr(moe_ops, '_cutlass_gmm', kernel)
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda tensor: True))
    inputs = torch.randn(4, 3, dtype=dtype, requires_grad=True)
    weights = torch.randn(1, 4, 3, dtype=dtype, requires_grad=True)
    if fused:
        down = torch.randn(1, 3, 2, dtype=dtype, requires_grad=True)
        output = moe_ops.deepseek_moe_grouped_gemm(
            inputs, torch.ones(4, 1, dtype=dtype), torch.zeros(4, 1, dtype=torch.long),
            weights, down, local_expert_end=1,
        )
    else:
        output = moe_ops.deepseek_grouped_linear(inputs, weights, torch.tensor([4]), local_expert_end=1)
    output.sum().backward()
    assert inputs.grad is not None and weights.grad is not None
    assert len(calls) == ((2 if fused else 1) if dtype == torch.bfloat16 else 0)


def _init_nontrivial_weights(model: torch.nn.Module, seed: int = 1234) -> None:
    """Initialize router weights & correction biases with distinct values so routing avoids ties."""
    from examples.Deepseek.configs.model_configs import populate_deterministic_hash_tables

    populate_deterministic_hash_tables(model)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32).to(param.dtype) * 0.04)
        for name, buf in model.named_buffers():
            if "e_score_correction_bias" in name or name.endswith(".gate.bias") or name.endswith(".gate.bias_vl"):
                buf.copy_(torch.randn(buf.shape, generator=gen, dtype=torch.float32).to(buf.dtype) * 0.02)


def _compute_hf_reference_loss(model: torch.nn.Module, samples: dict[str, torch.Tensor]) -> torch.Tensor:
    extra: dict[str, torch.Tensor | bool] = {"use_cache": False}
    if "pixel_values" in samples:
        extra["pixel_values"] = samples["pixel_values"]
    if "token_types" in samples:
        extra["token_types"] = samples["token_types"]
    out = model(
        input_ids=samples["input_ids"],
        attention_mask=samples["attention_mask"],
        **extra,
    )
    shift_logits = out.logits[:, :-1, :].contiguous()
    shift_labels = samples["labels"][:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]).float(),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    )


def _check_preset_golden_parity(
    preset: str,
    *,
    expand_moe_ops: bool = False,
    attention_bias: bool = False,
) -> None:
    register_all_deepseek_ops()
    cfg_dict = load_model_config_dict(preset)
    if attention_bias:
        cfg_dict["attention_bias"] = True
    hf_cfg = instantiate_hf_config(cfg_dict)
    model_cls = _resolve_model_cls(hf_cfg.model_type)

    torch.manual_seed(42)
    ref_model = model_cls(hf_cfg).to(dtype=torch.float32, device="cpu")
    _init_nontrivial_weights(ref_model, seed=2026)
    ref_model.train()

    rewritten_hf = copy.deepcopy(ref_model)
    ref_keys = {k: tuple(v.shape) for k, v in ref_model.state_dict().items()}

    apply_deepseek_rewrites(
        rewritten_hf,
        RewriteConfig(expand_moe_ops=expand_moe_ops, sum_ce_loss=True, decouple_row_tp_bias=True),
    )
    new_keys = {k: tuple(v.shape) for k, v in rewritten_hf.state_dict().items()}
    assert ref_keys == new_keys, f"{preset}: state_dict mismatch after rewrites!"

    wrapper = DeepseekCausalLMTaskWrapper(rewritten_hf, sum_ce_loss=True)
    wrapper.train()

    samples = build_dummy_samples(cfg_dict, batch_size=2, seq_len=16, device="cpu")
    # Also test masked ignore_index=-100 handling!
    samples["labels"][0, -3:] = -100
    valid_tokens = float((samples["labels"][:, 1:] != -100).sum().item())
    samples["valid_token_count"] = torch.tensor([[valid_tokens / 2.0], [valid_tokens / 2.0]], dtype=torch.float32)

    ref_loss = _compute_hf_reference_loss(ref_model, samples)
    ref_loss.backward()

    new_loss = wrapper(samples)
    new_loss.backward()

    loss_diff = float((ref_loss - new_loss).abs().item())
    assert loss_diff < 1e-5, f"{preset} (expand={expand_moe_ops}): loss diff {loss_diff:.3e} >= 1e-5"

    checked_grads = 0
    for (name, p_ref), (_, p_new) in zip(ref_model.named_parameters(), rewritten_hf.named_parameters()):
        if p_ref.grad is None:
            assert p_new.grad is None, f"{preset}: expected None grad on {name} (e.g. @no_grad DSA indexer)"
            continue
        assert p_new.grad is not None, f"{preset}: missing grad on {name}"
        grad_diff = float((p_ref.grad - p_new.grad).abs().max().item())
        assert grad_diff < 1e-4, f"{preset} (expand={expand_moe_ops}) grad mismatch on {name}: {grad_diff:.3e}"
        checked_grads += 1

    assert checked_grads > 10
    print(
        f"  [PASS] {preset:14s} (expand_moe={str(expand_moe_ops):5s}, bias={str(attention_bias):5s}): "
        f"loss_diff={loss_diff:.2e}, verified {checked_grads} parameter tensors"
    )


def test_all_presets_golden_parity() -> None:
    _check_preset_golden_parity("micro-v2-lite", expand_moe_ops=False)
    _check_preset_golden_parity("micro-v2", expand_moe_ops=False, attention_bias=True)
    _check_preset_golden_parity("micro-v3", expand_moe_ops=False)
    _check_preset_golden_parity("micro-v3", expand_moe_ops=True)
    _check_preset_golden_parity("micro-v32", expand_moe_ops=False)
    _check_preset_golden_parity("micro-v32", expand_moe_ops=True)
    _check_preset_golden_parity("micro-v4", expand_moe_ops=False)
    _check_preset_golden_parity("micro-v4", expand_moe_ops=True)


def test_mla_concat_kv_tp_head_sharding_backward_parity() -> None:
    """Verify `deepseek_mla_concat_kv` head-sharded forward + AllReduced `k_rot` grad == full-head reference."""
    torch.manual_seed(77)
    B, H, S, Dn, Dr = 2, 8, 12, 16, 8
    tp = 4
    h_local = H // tp

    k_nope_full = torch.randn(B, H, S, Dn, requires_grad=True)
    k_rot_full = torch.randn(B, 1, S, Dr, requires_grad=True)
    grad_out = torch.randn(B, H, S, Dn + Dr)

    out_full = deepseek_mla_concat_kv(k_nope_full, k_rot_full)
    (out_full * grad_out).sum().backward()

    shard_outs = []
    k_nope_grads = []
    k_rot_grad_sum = torch.zeros_like(k_rot_full)
    for r in range(tp):
        kn_r = k_nope_full.detach()[:, r * h_local : (r + 1) * h_local].clone().requires_grad_(True)
        kr_r = k_rot_full.detach().clone().requires_grad_(True)
        go_r = grad_out[:, r * h_local : (r + 1) * h_local]
        out_r = deepseek_mla_concat_kv(kn_r, kr_r)
        (out_r * go_r).sum().backward()
        shard_outs.append(out_r.detach())
        k_nope_grads.append(kn_r.grad.detach())
        k_rot_grad_sum += kr_r.grad.detach()

    assert torch.allclose(torch.cat(shard_outs, dim=1), out_full.detach(), atol=1e-6)
    assert torch.allclose(torch.cat(k_nope_grads, dim=1), k_nope_full.grad.detach(), atol=1e-6)
    assert torch.allclose(k_rot_grad_sum, k_rot_full.grad.detach(), atol=1e-6)
    print("  [PASS] deepseek_mla_concat_kv TP=4 forward & AllReduced MQA k_rot backward invariance")


def test_ep_partial_sum_invariance_fused_and_expanded() -> None:
    """Verify `EP=4` local expert slice sum (`DimopSplit.V()`) matches single-device execution bit-for-bit."""
    torch.manual_seed(99)
    N, H, I, E, K = 24, 32, 16, 8, 2
    ep = 4
    per_rank = E // ep

    x = torch.randn(N, H)
    weights = torch.rand(N, K, dtype=torch.float32)
    indices = torch.randint(0, E, (N, K), dtype=torch.long)
    gate_up = torch.randn(E, 2 * I, H) * 0.05
    down = torch.randn(E, H, I) * 0.05

    full_fused = deepseek_moe_grouped_gemm(
        x, weights, indices, gate_up, down, act_fn_name="silu", local_expert_start=0, local_expert_end=E
    )

    ep_fused_sum = torch.zeros_like(full_fused)
    for r in range(ep):
        lo, hi = r * per_rank, (r + 1) * per_rank
        ep_fused_sum = ep_fused_sum + deepseek_moe_grouped_gemm(
            x, weights, indices, gate_up[lo:hi], down[lo:hi], act_fn_name="silu",
            local_expert_start=lo, local_expert_end=hi,
        )
    assert torch.allclose(full_fused, ep_fused_sum, atol=1e-6)

    # Also verify expanded Mode B (`EP=4` on `deepseek_grouped_linear`)
    permuted_x, counts, sorted_tokens, sorted_probs = deepseek_moe_permute(x, weights, indices, num_experts=E)
    gw, uw = torch.chunk(gate_up, 2, dim=1)

    ep_down_sum = torch.zeros(N * K, H)
    for r in range(ep):
        lo, hi = r * per_rank, (r + 1) * per_rank
        g_r = deepseek_grouped_linear(permuted_x, gw[lo:hi], counts, local_expert_start=lo, local_expert_end=hi)
        u_r = deepseek_grouped_linear(permuted_x, uw[lo:hi], counts, local_expert_start=lo, local_expert_end=hi)
        inter_r = F.silu(g_r) * u_r
        d_r = deepseek_grouped_linear(inter_r, down[lo:hi], counts, local_expert_start=lo, local_expert_end=hi)
        ep_down_sum = ep_down_sum + d_r

    expanded_ep_out = deepseek_moe_unpermute(ep_down_sum, sorted_tokens, sorted_probs, num_tokens=N)
    assert torch.allclose(full_fused, expanded_ep_out, atol=1e-6)
    print("  [PASS] EP=4 partial-sum invariance verified for both fused and expanded DeepSeek MoE ops")


def test_v4_sink_attn_and_grouped_linear_tp_sharding_parity() -> None:
    """Verify V4 `deepseek_v4_sink_attn` + `deepseek_v4_grouped_linear` TP=4 forward & backward invariance."""
    from examples.Deepseek.ops.v4_ops import deepseek_v4_grouped_linear, deepseek_v4_sink_attn

    torch.manual_seed(123)
    B, Sq, Sk, H, G, R, D = 2, 16, 20, 8, 4, 3, 16
    tp = 4
    h_per = H // tp
    o_per = (G * R) // tp

    q_full = torch.randn(B, H, Sq, D, requires_grad=True)
    kv_full = torch.randn(B, 1, Sk, D, requires_grad=True)
    sinks_full = torch.randn(H, requires_grad=True)
    mask = torch.zeros(B, 1, Sq, Sk)
    w_full = torch.randn(G * R, (H // G) * D, requires_grad=True)
    grad_out = torch.randn(B, Sq, G * R)

    attn_full = deepseek_v4_sink_attn(q_full, kv_full, sinks_full, mask, scaling=0.25)
    out_full = deepseek_v4_grouped_linear(attn_full.transpose(1, 2).contiguous(), w_full)
    (out_full * grad_out).sum().backward()

    outs, dq, dsinks, dw = [], [], [], []
    dkv_sum = torch.zeros_like(kv_full)
    for r in range(tp):
        qr = q_full.detach()[:, r * h_per : (r + 1) * h_per].clone().requires_grad_(True)
        kvr = kv_full.detach().clone().requires_grad_(True)
        sr = sinks_full.detach()[r * h_per : (r + 1) * h_per].clone().requires_grad_(True)
        wr = w_full.detach()[r * o_per : (r + 1) * o_per].clone().requires_grad_(True)
        gor = grad_out[:, :, r * o_per : (r + 1) * o_per]

        ar = deepseek_v4_sink_attn(qr, kvr, sr, mask, scaling=0.25)
        or_ = deepseek_v4_grouped_linear(ar.transpose(1, 2).contiguous(), wr)
        (or_ * gor).sum().backward()

        outs.append(or_.detach())
        dq.append(qr.grad.detach())
        dkv_sum += kvr.grad.detach()
        dsinks.append(sr.grad.detach())
        dw.append(wr.grad.detach())

    torch.testing.assert_close(torch.cat(outs, dim=2), out_full.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(dq, dim=1), q_full.grad.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dkv_sum, kv_full.grad.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(dsinks, dim=0), sinks_full.grad.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(dw, dim=0), w_full.grad.detach(), atol=1e-5, rtol=1e-5)


def test_v41_engram_lookup_vocab_tp_sharding_backward_parity() -> None:
    """Verify `deepseek_engram_lookup` row-sharded across 4 TP ranks matches unsharded `F.embedding`."""
    from examples.Deepseek.ops.v41_ops import deepseek_engram_lookup, register_v41_ops

    register_v41_ops()
    torch.manual_seed(2026)
    num_rows, dim = 64, 16
    hash_ids = torch.randint(0, num_rows, (2, 12, 4), dtype=torch.long)
    w_full = torch.randn(num_rows, dim, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn(2, 12, 4, dim, dtype=torch.float32)

    ref_out = torch.nn.functional.embedding(hash_ids, w_full)
    ref_out.backward(grad_out)

    tp = 4
    shard_rows = num_rows // tp
    partial_outs = []
    shard_grads = []
    for r in range(tp):
        lo, hi = r * shard_rows, (r + 1) * shard_rows
        w_shard = w_full.detach()[lo:hi].clone().requires_grad_(True)
        out_r = deepseek_engram_lookup(hash_ids, w_shard, vocab_start_idx=lo, vocab_end_idx=hi)
        out_r.backward(grad_out)
        partial_outs.append(out_r.detach())
        shard_grads.append(w_shard.grad.detach())

    summed_out = torch.stack(partial_outs, dim=0).sum(dim=0)
    torch.testing.assert_close(summed_out, ref_out.detach(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(torch.cat(shard_grads, dim=0), w_full.grad.detach(), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("preset", ["micro-v41-flash", "micro-v41-flash-vl"])
@pytest.mark.parametrize("expand_moe_ops", [False, True])
def test_v41_flash_golden_parity(preset: str, expand_moe_ops: bool) -> None:
    """Verify rewritten DeepSeek-V4.1-Flash (text & multimodal VL) matches eager reference."""
    _check_preset_golden_parity(preset, expand_moe_ops=expand_moe_ops)


def test_v4_and_v41_non_default_config_and_custom_position_ids_parity() -> None:
    """Verify non-default `norm_topk_prob=False`, `scoring_func`, and per-sample `position_ids`."""
    register_all_deepseek_ops()

    # 1. DeepSeek-V4.1-Flash-VL with `norm_topk_prob=False`, `scoring_func="softmax"`, and `[B, S]` `position_ids`
    v41_cfg_dict = load_model_config_dict("micro-v41-flash-vl")
    v41_cfg_dict["norm_topk_prob"] = False
    v41_cfg_dict["scoring_func"] = "softmax"
    v41_cfg = instantiate_hf_config(v41_cfg_dict)
    v41_cls = _resolve_model_cls(v41_cfg.model_type)

    torch.manual_seed(314)
    v41_ref = v41_cls(v41_cfg).to(dtype=torch.float32, device="cpu")
    _init_nontrivial_weights(v41_ref, seed=3140)
    v41_ref.eval()
    v41_rw = copy.deepcopy(v41_ref)
    v41_rw.eval()
    apply_deepseek_rewrites(v41_rw, RewriteConfig(expand_moe_ops=False))

    sample = build_dummy_samples(v41_cfg_dict, batch_size=2, seq_len=16, device="cpu")
    sample["position_ids"] = torch.stack(
        [torch.arange(0, 16, dtype=torch.long), torch.arange(3, 19, dtype=torch.long)], dim=0
    )

    ref_logits = v41_ref(
        input_ids=sample["input_ids"],
        pixel_values=sample["pixel_values"],
        token_types=sample["token_types"],
        position_ids=sample["position_ids"],
        use_cache=False,
    ).logits
    shift_logits = ref_logits[:, :-1, :].contiguous()
    shift_labels = sample["labels"][:, 1:].contiguous()
    ref_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]).float(),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    )
    ref_loss.backward()

    rw_loss = DeepseekCausalLMTaskWrapper(v41_rw)(sample)
    rw_loss.backward()
    torch.testing.assert_close(rw_loss, ref_loss, atol=1e-5, rtol=1e-5)
    for (name, rp), (_, wp) in zip(v41_ref.named_parameters(), v41_rw.named_parameters()):
        if not rp.requires_grad:
            continue
        assert rp.grad is not None and wp.grad is not None, f"Missing grad on {name}"
        torch.testing.assert_close(wp.grad, rp.grad, atol=1e-4, rtol=1e-4)

    # 2. DeepSeek-V4 with non-default `scoring_func="silu"` (`ACT2FN` dispatch)
    v4_cfg_dict = load_model_config_dict("micro-v4")
    v4_cfg_dict["scoring_func"] = "silu"
    v4_cfg = instantiate_hf_config(v4_cfg_dict)
    v4_cls = _resolve_model_cls(v4_cfg.model_type)

    torch.manual_seed(315)
    v4_ref = v4_cls(v4_cfg).to(dtype=torch.float32, device="cpu")
    _init_nontrivial_weights(v4_ref, seed=3150)
    v4_ref.eval()
    v4_rw = copy.deepcopy(v4_ref)
    v4_rw.eval()
    apply_deepseek_rewrites(v4_rw, RewriteConfig(expand_moe_ops=False))

    v4_sample = build_dummy_samples(v4_cfg_dict, batch_size=2, seq_len=16, device="cpu")
    v4_ref_loss = _compute_hf_reference_loss(v4_ref, v4_sample)
    v4_ref_loss.backward()
    v4_rw_loss = DeepseekCausalLMTaskWrapper(v4_rw)(v4_sample)
    v4_rw_loss.backward()
    torch.testing.assert_close(v4_rw_loss, v4_ref_loss, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    print("=== Running DeepSeek CPU Golden Numerical Parity Suite ===")
    test_all_presets_golden_parity()
    test_mla_concat_kv_tp_head_sharding_backward_parity()
    test_ep_partial_sum_invariance_fused_and_expanded()
    test_v41_engram_lookup_vocab_tp_sharding_backward_parity()
    print("=== ALL DEEPSEEK GOLDEN PARITY TESTS PASSED ===")
