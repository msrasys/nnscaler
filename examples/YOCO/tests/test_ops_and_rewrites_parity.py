#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""CPU numerical parity and fake_fn metadata tests for YOCO ops and rewrites."""

from __future__ import annotations

import copy
import pytest
import torch

from examples.YOCO.configs.model_configs import build_dummy_samples, build_model
from examples.YOCO.ops.moe_ops import (
    _expanded_down_fake,
    _expanded_gate_up_fake,
    _yoco_grouped_gemm_fake,
    _yoco_route_fake,
    yoco_moe_expanded_down,
    yoco_moe_expanded_gate_up,
    yoco_moe_grouped_gemm,
    yoco_moe_route,
)
from examples.YOCO.rewrites.model_rewrites import (
    RewriteConfig,
    YOCOCausalLMTaskWrapper,
    apply_yoco_rewrites,
)
from nnscaler.customized_ops.ring_attention.maybe_shuffle import _maybe_shuffle_fake
from nnscaler.customized_ops.ring_attention.sliding_window_attn import (
    _sliding_window_attn_fake,
)
from nnscaler.customized_ops.ring_attention.zigzag_allgather_attn_varlen import (
    _zigzag_allgather_attn_fake,
)


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("grad_enabled", [True, False])
@pytest.mark.parametrize("active_idx", [None, 0, 1, 2])
def test_yoco_moe_fake_fn_metadata_matrix(device: str, grad_enabled: bool, active_idx: int | None):
    E, H, I, T, K = 4, 32, 16, 12, 2

    def _mk(shape, idx):
        req = (active_idx == idx)
        if device == "meta":
            t = torch.empty(shape, dtype=torch.float32, device="meta")
        else:
            t = torch.randn(shape, dtype=torch.float32, device="cpu")
        return t.requires_grad_(req)

    x = _mk((T, H), 0)
    w_router = _mk((E, H), 1)
    w_gu = _mk((E, 2 * I, H), 1)
    w_gate = _mk((E, I, H), 1)
    w_up = _mk((E, I, H), 2)
    w_down = _mk((E, H, I), 2)

    with torch.set_grad_enabled(grad_enabled):
        fake_w, fake_idx = _yoco_route_fake(x, w_router, K, 1e-6)
        expect_route_grad = grad_enabled and (x.requires_grad or w_router.requires_grad)
        assert fake_w.shape == (T, K)
        assert fake_idx.shape == (T, K)
        assert fake_w.requires_grad is expect_route_grad
        assert fake_idx.requires_grad is False
        assert fake_idx.dtype == torch.int64
        if device == "cpu":
            ref_w, ref_idx = yoco_moe_route(x, w_router, K, 1e-6)
            assert fake_w.requires_grad == ref_w.requires_grad
            assert fake_idx.requires_grad == ref_idx.requires_grad
            assert int(fake_idx.min().item()) >= 0 and int(fake_idx.max().item()) < E

        rw = _mk((T, K), 3) if active_idx is None else torch.ones(
            (T, K), dtype=torch.float32, device=device, requires_grad=False
        )
        fake_out = _yoco_grouped_gemm_fake(x, rw, fake_idx, w_gu, w_down, 0, E, 10.0)
        expect_gemm_grad = grad_enabled and any(
            t.requires_grad for t in (x, rw, w_gu, w_down)
        )
        assert fake_out.shape == (T, H)
        assert fake_out.requires_grad is expect_gemm_grad
        if device == "cpu":
            ref_out = yoco_moe_grouped_gemm(x, rw, fake_idx, w_gu, w_down, 0, E, 10.0)
            assert fake_out.requires_grad == ref_out.requires_grad

        fake_inter = _expanded_gate_up_fake(x, fake_idx, w_gate, w_up, 10.0)
        assert fake_inter.shape == (T, K, I)
        assert fake_inter.requires_grad is (
            grad_enabled and (x.requires_grad or w_gate.requires_grad or w_up.requires_grad)
        )

        fake_down = _expanded_down_fake(fake_inter, rw, fake_idx, w_down)
        assert fake_down.shape == (T, H)
        assert fake_down.requires_grad is (
            grad_enabled and (fake_inter.requires_grad or rw.requires_grad or w_down.requires_grad)
        )


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("grad_enabled", [True, False])
@pytest.mark.parametrize("active_idx", [None, 0, 1, 2])
def test_ring_and_zigzag_cp_fake_fn_metadata(device: str, grad_enabled: bool, active_idx: int | None):
    S, Hq, Hkv, D = 16, 4, 2, 16

    def _mk(shape, idx):
        t = torch.empty(shape, dtype=torch.float32, device=device)
        return t.requires_grad_(active_idx == idx)

    q = _mk((S, Hq, D), 0)
    k = _mk((S, Hkv, D), 1)
    v = _mk((S, Hkv, D), 2)
    cu = torch.tensor([0, S], dtype=torch.int32, device="cpu")
    if device == "meta":
        cu = cu.to("meta")

    with torch.set_grad_enabled(grad_enabled):
        expect_attn_grad = grad_enabled and any(t.requires_grad for t in (q, k, v))
        swa_out = _sliding_window_attn_fake(q, k, v, cu, cu, None, window_size=(4, 0), causal=True)
        assert swa_out.shape == q.shape
        assert swa_out.requires_grad is expect_attn_grad

        zz_out = _zigzag_allgather_attn_fake(
            q, k, v, cu, cu, None, causal=True, cp_sharded_kv=True
        )
        assert zz_out.shape == q.shape
        assert zz_out.requires_grad is expect_attn_grad

        shuf = _maybe_shuffle_fake(q, cu)
        assert shuf.shape == q.shape and shuf.requires_grad is (grad_enabled and q.requires_grad)


def test_yoco_moe_split_equivalence_ep_cp_etp_and_zero_token_grads():
    torch.manual_seed(42)
    E, H, I, T, K = 8, 32, 24, 16, 2
    x = torch.randn(T, H, requires_grad=True)
    w_router = torch.randn(E, H, requires_grad=True)
    w_gu = torch.randn(E, 2 * I, H, requires_grad=True)
    w_down = torch.randn(E, H, I, requires_grad=True)
    grad_out = torch.randn(T, H)

    rw_full, idx_full = yoco_moe_route(x, w_router, K, 1e-6)
    out_full = yoco_moe_grouped_gemm(x, rw_full, idx_full, w_gu, w_down, 0, E, 10.0)
    out_full.backward(grad_out)
    gx_ref = x.grad.detach().clone()
    gr_ref = w_router.grad.detach().clone()
    ggu_ref = w_gu.grad.detach().clone()
    gd_ref = w_down.grad.detach().clone()

    # 1. EP=2 split equivalence
    x_ep = x.detach().clone().requires_grad_(True)
    wr_ep = w_router.detach().clone().requires_grad_(True)
    wgu_0 = w_gu.detach()[:4].clone().requires_grad_(True)
    wgu_1 = w_gu.detach()[4:].clone().requires_grad_(True)
    wd_0 = w_down.detach()[:4].clone().requires_grad_(True)
    wd_1 = w_down.detach()[4:].clone().requires_grad_(True)
    rw_ep, idx_ep = yoco_moe_route(x_ep, wr_ep, K, 1e-6)
    out_ep = (
        yoco_moe_grouped_gemm(x_ep, rw_ep, idx_ep, wgu_0, wd_0, 0, 4, 10.0)
        + yoco_moe_grouped_gemm(x_ep, rw_ep, idx_ep, wgu_1, wd_1, 4, 8, 10.0)
    )
    out_ep.backward(grad_out)
    torch.testing.assert_close(out_ep, out_full, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_ep.grad, gx_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wr_ep.grad, gr_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat([wgu_0.grad, wgu_1.grad], dim=0), ggu_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat([wd_0.grad, wd_1.grad], dim=0), gd_ref, rtol=1e-5, atol=1e-5)

    # 2. CP=2 sequence split equivalence
    x0 = x.detach()[:8].clone().requires_grad_(True)
    x1 = x.detach()[8:].clone().requires_grad_(True)
    wr_cp = w_router.detach().clone().requires_grad_(True)
    wgu_cp = w_gu.detach().clone().requires_grad_(True)
    wd_cp = w_down.detach().clone().requires_grad_(True)
    rw0, idx0 = yoco_moe_route(x0, wr_cp, K, 1e-6)
    rw1, idx1 = yoco_moe_route(x1, wr_cp, K, 1e-6)
    out_cp = torch.cat(
        [
            yoco_moe_grouped_gemm(x0, rw0, idx0, wgu_cp, wd_cp, 0, E, 10.0),
            yoco_moe_grouped_gemm(x1, rw1, idx1, wgu_cp, wd_cp, 0, E, 10.0),
        ],
        dim=0,
    )
    out_cp.backward(grad_out)
    torch.testing.assert_close(out_cp, out_full, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat([x0.grad, x1.grad], dim=0), gx_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wr_cp.grad, gr_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wgu_cp.grad, ggu_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wd_cp.grad, gd_ref, rtol=1e-5, atol=1e-5)

    # 3. ETP=2 expanded MoE split equivalence
    x_etp = x.detach().clone().requires_grad_(True)
    wr_etp = w_router.detach().clone().requires_grad_(True)
    half_i = I // 2
    gate_all, up_all = w_gu.detach().chunk(2, dim=1)
    wg_0 = gate_all[:, :half_i, :].clone().requires_grad_(True)
    wg_1 = gate_all[:, half_i:, :].clone().requires_grad_(True)
    wu_0 = up_all[:, :half_i, :].clone().requires_grad_(True)
    wu_1 = up_all[:, half_i:, :].clone().requires_grad_(True)
    wd_s0 = w_down.detach()[:, :, :half_i].clone().requires_grad_(True)
    wd_s1 = w_down.detach()[:, :, half_i:].clone().requires_grad_(True)
    rw_etp, idx_etp = yoco_moe_route(x_etp, wr_etp, K, 1e-6)
    inter0 = yoco_moe_expanded_gate_up(x_etp, idx_etp, wg_0, wu_0, 10.0)
    inter1 = yoco_moe_expanded_gate_up(x_etp, idx_etp, wg_1, wu_1, 10.0)
    out_etp = (
        yoco_moe_expanded_down(inter0, rw_etp, idx_etp, wd_s0)
        + yoco_moe_expanded_down(inter1, rw_etp, idx_etp, wd_s1)
    )
    out_etp.backward(grad_out)
    torch.testing.assert_close(out_etp, out_full, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x_etp.grad, gx_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(wr_etp.grad, gr_ref, rtol=1e-4, atol=1e-4)
    g_gate_merged = torch.cat([wg_0.grad, wg_1.grad], dim=1)
    g_up_merged = torch.cat([wu_0.grad, wu_1.grad], dim=1)
    torch.testing.assert_close(
        torch.cat([g_gate_merged, g_up_merged], dim=1), ggu_ref, rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(torch.cat([wd_s0.grad, wd_s1.grad], dim=2), gd_ref, rtol=1e-4, atol=1e-4)

    # 4. Zero-routed-token EP rank preserves non-None zero gradients on all inputs & weights
    x_z = torch.randn(6, H, requires_grad=True)
    rw_z = torch.full((6, K), 0.5, requires_grad=True)
    idx_z = torch.zeros((6, K), dtype=torch.int64)  # all routed to expert 0; experts 4..7 get 0 tokens
    wgu_z = torch.randn(4, 2 * I, H, requires_grad=True)
    wd_z = torch.randn(4, H, I, requires_grad=True)
    out_z = yoco_moe_grouped_gemm(x_z, rw_z, idx_z, wgu_z, wd_z, 4, 8, 10.0)
    out_z.sum().backward()
    for name, param in (("x", x_z), ("rw", rw_z), ("w_gu", wgu_z), ("w_down", wd_z)):
        assert param.grad is not None, f"Missing grad for {name} on zero-routed EP shard"
        assert torch.count_nonzero(param.grad).item() == 0


@pytest.mark.parametrize("preset", ["micro-yoco-dense", "micro-yoco-3b", "micro-yoco-moe"])
@pytest.mark.parametrize("packed_varlen", [True, False])
@pytest.mark.parametrize("expand_moe_ops", [False, True])
def test_yoco_eager_vs_rewritten_golden_parity(
    preset: str, packed_varlen: bool, expand_moe_ops: bool
):
    if expand_moe_ops and preset != "micro-yoco-moe":
        pytest.skip("expand_moe_ops only differs on MoE presets")

    golden_raw = build_model(preset, weightless=False, dtype=torch.float32, seed=20260405)
    rewritten_raw = copy.deepcopy(golden_raw)
    apply_yoco_rewrites(
        rewritten_raw,
        RewriteConfig(
            use_context_parallel=False,
            cp_size=None,
            expand_moe_ops=expand_moe_ops,
            sum_ce_loss=True,
        ),
    )

    golden = YOCOCausalLMTaskWrapper(golden_raw, sum_ce_loss=False)
    rewritten = YOCOCausalLMTaskWrapper(rewritten_raw, sum_ce_loss=True)

    samples = build_dummy_samples(
        golden_raw.config,
        batch_size=2,
        seq_len=32,
        packed_varlen=packed_varlen,
        seed=99,
    )
    golden_loss = golden(samples)
    golden_loss.backward()

    rewritten_loss = rewritten(samples)
    rewritten_loss.backward()

    torch.testing.assert_close(rewritten_loss, golden_loss, rtol=1e-5, atol=1e-5)

    golden_params = dict(golden.named_parameters())
    rewritten_params = dict(rewritten.named_parameters())
    for name, param in rewritten_params.items():
        if name.endswith(".experts.gate_proj"):
            up_name = name[:-len("gate_proj")] + "up_proj"
            gu_name = name[:-len("gate_proj")] + "gate_up_proj"
            ref_grad = golden_params[gu_name].grad
            assert param.grad is not None and rewritten_params[up_name].grad is not None
            merged = torch.cat([param.grad, rewritten_params[up_name].grad], dim=1)
            torch.testing.assert_close(merged, ref_grad, rtol=1e-4, atol=1e-5, msg=gu_name)
            continue
        if name.endswith(".experts.up_proj"):
            continue
        ref_grad = golden_params[name].grad
        assert (param.grad is None) == (ref_grad is None), name
        if ref_grad is not None:
            torch.testing.assert_close(param.grad, ref_grad, rtol=1e-4, atol=1e-5, msg=name)


@pytest.mark.parametrize("expand_moe_ops", [False, True])
def test_yoco_nondefault_config_fidelity(expand_moe_ops: bool):
    """Verify non-default config knobs propagate cleanly with zero hardcoded assumptions."""
    from examples.YOCO.modeling_yoco import YOCOConfig, YOCOForCausalLM

    cfg = YOCOConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_self_layers=1,
        num_attention_heads=4,
        num_cross_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=7,
        qk_norm=False,
        headwise_glu=True,
        hidden_act="gelu_pytorch_tanh",
        swiglu_limit=None,
        rms_norm_eps=1e-5,
        rope_theta=50000.0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=48,
        use_shared_expert_gate=False,
        norm_topk_prob=False,
        router_norm_eps=1e-4,
        routed_scaling_factor=2.25,
        tie_word_embeddings=True,
    )
    torch.manual_seed(2026)
    golden_raw = YOCOForCausalLM(cfg)
    rewritten_raw = copy.deepcopy(golden_raw)
    apply_yoco_rewrites(
        rewritten_raw,
        RewriteConfig(
            use_context_parallel=False,
            cp_size=None,
            expand_moe_ops=expand_moe_ops,
            sum_ce_loss=True,
        ),
    )

    golden = YOCOCausalLMTaskWrapper(golden_raw, sum_ce_loss=False)
    rewritten = YOCOCausalLMTaskWrapper(rewritten_raw, sum_ce_loss=True)
    samples = build_dummy_samples(cfg, batch_size=2, seq_len=16, packed_varlen=True, seed=17)

    loss_ref = golden(samples)
    loss_ref.backward()
    loss_new = rewritten(samples)
    loss_new.backward()

    torch.testing.assert_close(loss_new, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        rewritten_raw.model.embed_tokens.weight.grad,
        golden_raw.model.embed_tokens.weight.grad,
        rtol=1e-4,
        atol=1e-5,
    )

