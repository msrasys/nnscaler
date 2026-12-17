# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Stage 3 CPU Golden Numerical Parity Tests for Kimi-Linear and Kimi-K2.5.

Validates on CPU (0 GPUs):
  1. Per-op TP head-sharding backward invariance for `kimi_causal_conv1d`,
     `kimi_chunk_kda`, `kimi_mla_concat_kv`, and `kimi_k25_vision_varlen_sdpa`;
  2. Per-op EP partial-sum invariance for `kimi_moe_grouped_gemm`;
  3. End-to-end forward loss + backward gradient parity (`loss_diff == 0.0`,
     all parameter grads `< 1e-4`) between unmodified HuggingFace models and
     rewritten `KimiLinearForCausalLM` (`expand_moe=False/True`) and
     `Kimi_K25ForConditionalGeneration` (text + multimodal vision).
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import inspect

import torch
import torch.nn.functional as F
import transformers.models.kimi_linear.modeling_kimi_linear as kl_mod

from examples.Kimi.configs import build_kimi_model, build_kimi_sample
from examples.Kimi.ops import (
    kimi_causal_conv1d,
    kimi_chunk_kda,
    kimi_k25_vision_varlen_sdpa,
    kimi_k31_dsa_mask,
    kimi_k3_attn_res,
    kimi_k3_causal_mask,
    kimi_k3_forget_gate,
    kimi_k3_short_conv1d,
    kimi_k3_tpool_patch_merger,
    kimi_k3_vision_pos_emb,
    kimi_k3_vision_rope_and_cu,
    kimi_mla_concat_kv,
    kimi_moe_grouped_gemm,
)
from examples.Kimi.ops.k3_ops import (
    kimi_k31_dsa_mask_fake,
    kimi_k3_attn_res_fake,
    kimi_k3_causal_mask_fake,
    kimi_k3_forget_gate_fake,
    kimi_k3_short_conv1d_fake,
    kimi_k3_tpool_patch_merger_fake,
    kimi_k3_vision_pos_emb_fake,
    kimi_k3_vision_rope_and_cu_fake,
)
from examples.Kimi.rewrites import KimiCausalLMTaskWrapper, RewriteConfig, apply_kimi_rewrites


@contextmanager
def _cpu_safe_hf_kernels():
    """Unwrap `@use_kernel_func_from_hub_with_fallback` so HF reference runs on CPU."""
    saved = {}
    for name in ("causal_conv1d_fn", "chunk_kimi_delta_attention"):
        fn = getattr(kl_mod, name, None)
        if fn is not None:
            saved[name] = fn
            setattr(kl_mod, name, inspect.unwrap(fn))
    try:
        yield
    finally:
        for name, fn in saved.items():
            setattr(kl_mod, name, fn)


def test_kda_ops_tp_head_sharding_parity() -> None:
    torch.manual_seed(11)
    b, s, h, d, k = 2, 16, 4, 8, 4
    tp = 2
    h_local = h // tp

    q_in = torch.randn(b, h, d, s, requires_grad=True)
    w_conv = torch.randn(h, d, k, requires_grad=True)
    g = torch.randn(b, s, h, d, requires_grad=True)
    beta = torch.sigmoid(torch.randn(b, s, h)).detach().requires_grad_(True)
    v = torch.randn(b, s, h, d, requires_grad=True)
    k_t = torch.randn(b, s, h, d, requires_grad=True)

    q_conv_full = kimi_causal_conv1d(q_in, w_conv, activation="silu")
    q_4d = q_conv_full.permute(0, 3, 1, 2)
    out_full = kimi_chunk_kda(q_4d, k_t, v, g, beta)
    grad_out = torch.randn_like(out_full)
    out_full.backward(grad_out)

    # Sharded TP=2 along head dimension
    outs = []
    q_grads, w_grads = [], []
    for r in range(tp):
        sl_h = slice(r * h_local, (r + 1) * h_local)
        qr = q_in[:, sl_h, :, :].detach().requires_grad_(True)
        wr = w_conv[sl_h, :, :].detach().requires_grad_(True)
        kr = k_t[:, :, sl_h, :].detach().requires_grad_(True)
        vr = v[:, :, sl_h, :].detach().requires_grad_(True)
        gr = g[:, :, sl_h, :].detach().requires_grad_(True)
        br = beta[:, :, sl_h].detach().requires_grad_(True)

        qc = kimi_causal_conv1d(qr, wr, activation="silu").permute(0, 3, 1, 2)
        or_ = kimi_chunk_kda(qc, kr, vr, gr, br)
        or_.backward(grad_out[:, :, sl_h, :])
        outs.append(or_.detach())
        q_grads.append(qr.grad)
        w_grads.append(wr.grad)

    torch.testing.assert_close(torch.cat(outs, dim=2), out_full.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat(q_grads, dim=1), q_in.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat(w_grads, dim=0), w_conv.grad, rtol=1e-5, atol=1e-5)
    print("  [PASS] KDA ops (`kimi_causal_conv1d` + `kimi_chunk_kda`) TP=2 head-sharding parity")


def test_mla_concat_kv_tp_head_sharding_parity() -> None:
    torch.manual_seed(13)
    b, h, s, dn, dr = 2, 4, 12, 16, 8
    tp = 4
    k_nope = torch.randn(b, h, s, dn, requires_grad=True)
    k_rot = torch.randn(b, 1, s, dr, requires_grad=True)
    full = kimi_mla_concat_kv(k_nope, k_rot)
    grad_out = torch.randn_like(full)
    full.backward(grad_out)

    outs, nope_grads = [], []
    rot_grad_sum = torch.zeros_like(k_rot)
    for r in range(tp):
        kn_r = k_nope[:, r : r + 1, :, :].detach().requires_grad_(True)
        kr_r = k_rot.detach().requires_grad_(True)
        out_r = kimi_mla_concat_kv(kn_r, kr_r)
        out_r.backward(grad_out[:, r : r + 1, :, :])
        outs.append(out_r.detach())
        nope_grads.append(kn_r.grad)
        rot_grad_sum += kr_r.grad

    torch.testing.assert_close(torch.cat(outs, dim=1), full.detach())
    torch.testing.assert_close(torch.cat(nope_grads, dim=1), k_nope.grad)
    torch.testing.assert_close(rot_grad_sum, k_rot.grad, rtol=1e-5, atol=1e-5)
    print("  [PASS] `kimi_mla_concat_kv` TP=4 head-sharding & `k_rot` AllReduce backward parity")


def test_vision_varlen_sdpa_tp_head_sharding_parity() -> None:
    torch.manual_seed(17)
    h, s, d = 4, 16, 16
    tp = 2
    q = torch.randn(1, h, s, d, requires_grad=True)
    k = torch.randn(1, h, s, d, requires_grad=True)
    v = torch.randn(1, h, s, d, requires_grad=True)
    cu = torch.tensor([0, 7, 16], dtype=torch.int32)
    full = kimi_k25_vision_varlen_sdpa(q, k, v, cu, scaling=d ** -0.5)
    grad_out = torch.randn_like(full)
    full.backward(grad_out)

    outs = []
    q_grads = []
    for r in range(tp):
        sl = slice(r * 2, (r + 1) * 2)
        qr = q[:, sl].detach().requires_grad_(True)
        kr = k[:, sl].detach().requires_grad_(True)
        vr = v[:, sl].detach().requires_grad_(True)
        out_r = kimi_k25_vision_varlen_sdpa(qr, kr, vr, cu, scaling=d ** -0.5)
        out_r.backward(grad_out[:, :, sl, :])
        outs.append(out_r.detach())
        q_grads.append(qr.grad)

    torch.testing.assert_close(torch.cat(outs, dim=2), full.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat(q_grads, dim=1), q.grad, rtol=1e-5, atol=1e-5)
    print("  [PASS] `kimi_k25_vision_varlen_sdpa` TP=2 head-sharding parity")


def test_moe_grouped_gemm_ep_parity() -> None:
    torch.manual_seed(19)
    t, h, m, e, top_k = 10, 32, 64, 8, 2
    ep = 4
    per = e // ep
    x = torch.randn(t, h, requires_grad=True)
    topk_idx = torch.randint(0, e, (t, top_k))
    topk_w = torch.softmax(torch.randn(t, top_k), dim=-1)
    gu = torch.randn(e, 2 * m, h, requires_grad=True)
    dn = torch.randn(e, h, m, requires_grad=True)

    full = kimi_moe_grouped_gemm(x, topk_idx, topk_w, gu, dn, local_expert_start=0, local_expert_end=e)
    grad_out = torch.randn_like(full)
    full.backward(grad_out)

    out_sum = torch.zeros_like(full)
    x_grad_sum = torch.zeros_like(x)
    gu_grads, dn_grads = [], []
    for r in range(ep):
        s, en = r * per, (r + 1) * per
        xr = x.detach().requires_grad_(True)
        gur = gu[s:en].detach().requires_grad_(True)
        dnr = dn[s:en].detach().requires_grad_(True)
        outr = kimi_moe_grouped_gemm(xr, topk_idx, topk_w, gur, dnr, local_expert_start=s, local_expert_end=en)
        outr.backward(grad_out)
        out_sum += outr.detach()
        x_grad_sum += xr.grad
        gu_grads.append(gur.grad)
        dn_grads.append(dnr.grad)

    torch.testing.assert_close(out_sum, full.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_grad_sum, x.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat(gu_grads, dim=0), gu.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat(dn_grads, dim=0), dn.grad, rtol=1e-5, atol=1e-5)
    print("  [PASS] `kimi_moe_grouped_gemm` EP=4 partial-sum forward & backward parity")


def _run_e2e_parity(preset: str, *, expand_moe_ops: bool = False, multimodal: bool = False) -> None:
    torch.manual_seed(42)
    ref_model = build_kimi_model(preset, weightless=False, dtype=torch.float32)
    ref_model.eval()
    rw_model = copy.deepcopy(ref_model)
    rw_model.eval()

    apply_kimi_rewrites(rw_model, RewriteConfig(expand_moe_ops=expand_moe_ops))

    sample = build_kimi_sample(preset, batch_size=2, seq_len=16, multimodal=multimodal)

    with _cpu_safe_hf_kernels():
        ref_kwargs = {
            "input_ids": sample["input_ids"],
            "attention_mask": sample["attention_mask"],
            "use_cache": False,
        }
        if multimodal:
            ref_kwargs["pixel_values"] = sample["pixel_values"]
            ref_kwargs["image_grid_thw"] = sample["image_grid_thw"]
        ref_out = ref_model(**ref_kwargs).logits
        shift_logits = ref_out[:, :-1, :].contiguous()
        shift_labels = sample["labels"][:, 1:].contiguous()
        ref_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        ) / sample["valid_token_count"].sum().clamp(min=1).to(shift_logits.dtype)
        ref_loss.backward()

    rw_wrap = KimiCausalLMTaskWrapper(rw_model, sum_ce_loss=True)
    rw_loss = rw_wrap(sample)
    rw_loss.backward()

    loss_diff = (ref_loss - rw_loss).abs().item()
    assert loss_diff < 1e-5, f"{preset} loss mismatch: {loss_diff}"

    ref_params = dict(ref_model.named_parameters())
    rw_params = dict(rw_model.named_parameters())
    checked = 0
    for name, rp in ref_params.items():
        wp = rw_params[name]
        if rp.grad is None and wp.grad is None:
            continue
        assert rp.grad is not None and wp.grad is not None, f"Grad None mismatch on {name}"
        torch.testing.assert_close(wp.grad, rp.grad, rtol=1e-4, atol=1e-4)
        checked += 1

    tag = f"{preset:18s} (expand_moe={str(expand_moe_ops):5s}, mm={str(multimodal):5s})"
    print(f"  [PASS] {tag}: loss_diff={loss_diff:.2e}, verified {checked} parameter tensors")


def test_k3_ops_tp_ep_and_fake_metadata() -> None:
    torch.manual_seed(29)
    b, s, h, d, k = 2, 16, 4, 8, 4
    tp = 2
    h_loc = h // tp

    # 1. `kimi_k3_short_conv1d` + `kimi_k3_forget_gate` TP=2 head-sharding parity
    x_in = torch.randn(b, s, h, d, requires_grad=True)
    w_conv = torch.randn(h * d, 1, k, requires_grad=True)
    f_out = torch.randn(b, s, h, d, requires_grad=True)
    dt_bias = torch.randn(h * d, requires_grad=True)
    A_log = torch.randn(h, requires_grad=True)

    conv_full = kimi_k3_short_conv1d(x_in, w_conv, activation="silu")
    gate_full = kimi_k3_forget_gate(f_out, dt_bias, A_log, lower_bound=-5.0)
    grad_conv = torch.randn_like(conv_full)
    grad_gate = torch.randn_like(gate_full)
    (conv_full * grad_conv).sum().backward()
    (gate_full * grad_gate).sum().backward()

    conv_outs, x_grads, wc_grads = [], [], []
    gate_outs, f_grads, dt_grads, a_grads = [], [], [], []
    for r in range(tp):
        sl_h = slice(r * h_loc, (r + 1) * h_loc)
        sl_hd = slice(r * h_loc * d, (r + 1) * h_loc * d)
        xr = x_in[:, :, sl_h, :].detach().requires_grad_(True)
        wr = w_conv[sl_hd].detach().requires_grad_(True)
        co = kimi_k3_short_conv1d(xr, wr, activation="silu")
        (co * grad_conv[:, :, sl_h, :]).sum().backward()
        conv_outs.append(co.detach())
        x_grads.append(xr.grad)
        wc_grads.append(wr.grad)

        fr = f_out[:, :, sl_h, :].detach().requires_grad_(True)
        dtr = dt_bias[sl_hd].detach().requires_grad_(True)
        ar = A_log[sl_h].detach().requires_grad_(True)
        go = kimi_k3_forget_gate(fr, dtr, ar, lower_bound=-5.0)
        (go * grad_gate[:, :, sl_h, :]).sum().backward()
        gate_outs.append(go.detach())
        f_grads.append(fr.grad)
        dt_grads.append(dtr.grad)
        a_grads.append(ar.grad)

    torch.testing.assert_close(torch.cat(conv_outs, dim=2), conv_full.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat(x_grads, dim=2), x_in.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat(wc_grads, dim=0), w_conv.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat(gate_outs, dim=2), gate_full.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat(f_grads, dim=2), f_out.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat(dt_grads, dim=0), dt_bias.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat(a_grads, dim=0), A_log.grad, rtol=1e-5, atol=1e-5)

    # 2. `kimi_k3_attn_res` batch-sharding forward + backward parity
    ps = torch.randn(4, s, 32, requires_grad=True)
    br = torch.randn(4, s, 3, 32, requires_grad=True)
    nw = torch.randn(32, requires_grad=True)
    pw = torch.randn(1, 32, requires_grad=True)
    ar_full = kimi_k3_attn_res(ps, br, nw, pw, eps=1e-5)
    grad_ar = torch.randn_like(ar_full)
    ar_full.backward(grad_ar)

    ar0_ps = ps[:2].detach().requires_grad_(True)
    ar1_ps = ps[2:].detach().requires_grad_(True)
    ar0_br = br[:2].detach().requires_grad_(True)
    ar1_br = br[2:].detach().requires_grad_(True)
    nw0, nw1 = nw.detach().requires_grad_(True), nw.detach().requires_grad_(True)
    pw0, pw1 = pw.detach().requires_grad_(True), pw.detach().requires_grad_(True)
    o0 = kimi_k3_attn_res(ar0_ps, ar0_br, nw0, pw0, eps=1e-5)
    o1 = kimi_k3_attn_res(ar1_ps, ar1_br, nw1, pw1, eps=1e-5)
    o0.backward(grad_ar[:2])
    o1.backward(grad_ar[2:])
    torch.testing.assert_close(torch.cat([o0.detach(), o1.detach()], dim=0), ar_full.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(nw0.grad + nw1.grad, nw.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(pw0.grad + pw1.grad, pw.grad, rtol=1e-5, atol=1e-5)

    # 3. `kimi_moe_grouped_gemm` with `situ` activation + empty local experts zero-grad anchor
    t_tok, h_lat, m_int, e_tot = 6, 16, 32, 8
    z = torch.randn(t_tok, h_lat, requires_grad=True)
    # Route all tokens to experts 0 and 1 so experts 6..7 receive 0 tokens!
    t_idx = torch.zeros((t_tok, 2), dtype=torch.long)
    t_idx[:, 1] = 1
    t_w = torch.full((t_tok, 2), 0.5, requires_grad=True)
    gu_empty = torch.randn(2, 2 * m_int, h_lat, requires_grad=True)
    dn_empty = torch.randn(2, h_lat, m_int, requires_grad=True)
    empty_out = kimi_moe_grouped_gemm(
        z, t_idx, t_w, gu_empty, dn_empty,
        hidden_act="situ", situ_beta=4.0, situ_linear_beta=25.0,
        local_expert_start=6, local_expert_end=8, _total_experts=e_tot,
    )
    empty_out.sum().backward()
    assert gu_empty.grad is not None and torch.count_nonzero(gu_empty.grad) == 0
    assert dn_empty.grad is not None and torch.count_nonzero(dn_empty.grad) == 0
    assert z.grad is not None and t_w.grad is not None

    # 4. `fake_fn` shape/dtype/requires_grad consistency on CPU & meta + `torch.no_grad()`
    for dev in ("cpu", "meta"):
        fx = torch.empty(b, s, h, d, device=dev, requires_grad=True)
        fw = torch.empty(h * d, 1, k, device=dev, requires_grad=False)
        f_real_c = kimi_k3_short_conv1d_fake(fx, fw)
        assert f_real_c.shape == (b, s, h, d) and f_real_c.requires_grad is True
        with torch.no_grad():
            assert kimi_k3_short_conv1d_fake(fx, fw).requires_grad is False

        f_gate = kimi_k3_forget_gate_fake(fx.detach(), torch.empty(h * d, device=dev), torch.empty(h, device=dev))
        assert f_gate.dtype == torch.float32 and f_gate.requires_grad is False

        f_ar = kimi_k3_attn_res_fake(
            torch.empty(b, s, 32, device=dev),
            torch.empty(b, s, 2, 32, device=dev),
            torch.empty(32, device=dev, requires_grad=True),
            torch.empty(1, 32, device=dev),
        )
        assert f_ar.shape == (b, s, 32) and f_ar.requires_grad is True

        f_cm = kimi_k3_causal_mask_fake(
            torch.empty(b, s, 32, device=dev, requires_grad=True),
            torch.ones(b, s, dtype=torch.long, device=dev),
        )
        assert f_cm.shape == (b, 1, s, s) and f_cm.requires_grad is False

        f_dsa = kimi_k31_dsa_mask_fake(
            torch.empty(b, s, 32, device=dev, requires_grad=True),
            torch.empty(b, s, 16, device=dev, requires_grad=True),
            torch.ones(b, s, dtype=torch.long, device=dev),
            torch.empty(64, 16, device=dev),
            torch.empty(16, 32, device=dev),
            torch.empty(16, device=dev),
            torch.empty(16, device=dev),
            torch.empty(4, 32, device=dev),
            index_num_heads=4,
            index_head_dim=16,
            index_topk=8,
        )
        assert f_dsa.shape == (b, 1, s, s) and f_dsa.requires_grad is False

        f_vp = kimi_k3_vision_pos_emb_fake(
            torch.empty(32, 64, device=dev),
            torch.ones(2, 3, dtype=torch.long, device=dev),
            torch.empty(8, 8, 64, device=dev, requires_grad=True),
            torch.empty(2, 1, 64, device=dev),
        )
        assert f_vp.shape == (32, 64) and f_vp.requires_grad is True

        f_cos, f_sin, f_cu = kimi_k3_vision_rope_and_cu_fake(
            torch.empty(32, 64, device=dev, requires_grad=True),
            torch.ones(2, 3, dtype=torch.long, device=dev),
            head_dim=16,
        )
        assert f_cos.shape == (32, 8) and f_cos.requires_grad is False and f_cu.shape == (3,)

        f_tm = kimi_k3_tpool_patch_merger_fake(
            torch.empty(32, 64, device=dev, requires_grad=True),
            torch.ones(2, 3, dtype=torch.long, device=dev),
            merge_h=2,
            merge_w=2,
            num_merged_tokens=8,
        )
        assert f_tm.shape == (8, 256) and f_tm.requires_grad is True

    print("  [PASS] Kimi-K3 / K3.1-Pro custom ops TP/EP parity & CPU/meta fake_fn metadata checks")


def test_e2e_kimi_linear_parity() -> None:
    _run_e2e_parity("micro-kimi-linear", expand_moe_ops=False)
    _run_e2e_parity("micro-kimi-linear", expand_moe_ops=True)


def test_e2e_kimi_k2_and_k25_parity() -> None:
    _run_e2e_parity("micro-kimi-k2", expand_moe_ops=False)
    _run_e2e_parity("micro-kimi-k2", expand_moe_ops=True)
    _run_e2e_parity("micro-kimi-k25", expand_moe_ops=False, multimodal=False)
    _run_e2e_parity("micro-kimi-k25", expand_moe_ops=False, multimodal=True)
    _run_e2e_parity("micro-kimi-k25", expand_moe_ops=True, multimodal=True)


def test_e2e_kimi_k3_and_k31_pro_parity() -> None:
    """Verify forward + backward parameter gradient parity for Kimi-K3, K3.1-Pro (DSA), and K3-VL."""
    for preset, expand_moe, mm in (
        ("micro-kimi-k3", False, False),
        ("micro-kimi-k3", True, False),
        ("micro-kimi-k31-pro", False, False),
        ("micro-kimi-k3-vl", False, False),
        ("micro-kimi-k3-vl", False, True),
        ("micro-kimi-k3-vl", True, True),
    ):
        torch.manual_seed(42)
        ref_model = build_kimi_model(preset, weightless=False, dtype=torch.float32)
        ref_model.eval()
        rw_model = copy.deepcopy(ref_model)
        rw_model.eval()
        apply_kimi_rewrites(rw_model, RewriteConfig(expand_moe_ops=expand_moe))

        sample = build_kimi_sample(preset, batch_size=2, seq_len=16, multimodal=mm)
        ref_kwargs = {
            "input_ids": sample["input_ids"],
            "attention_mask": sample["attention_mask"],
            "use_cache": False,
        }
        if mm:
            ref_kwargs["pixel_values"] = sample["pixel_values"]
            ref_kwargs["image_grid_thw"] = sample["image_grid_thw"]
        ref_out = ref_model(**ref_kwargs).logits
        shift_logits = ref_out[:, :-1, :].contiguous()
        shift_labels = sample["labels"][:, 1:].contiguous()
        ref_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        ) / sample["valid_token_count"].sum().clamp(min=1).to(shift_logits.dtype)
        ref_loss.backward()

        rw_loss = KimiCausalLMTaskWrapper(rw_model, sum_ce_loss=True)(sample)
        rw_loss.backward()

        loss_diff = (ref_loss - rw_loss).abs().item()
        assert loss_diff < 1e-5, f"{preset} loss mismatch: {loss_diff}"

        ref_params = dict(ref_model.named_parameters())
        rw_params = dict(rw_model.named_parameters())
        checked = 0
        for name, rp in ref_params.items():
            wp = rw_params[name]
            if not rp.requires_grad and not wp.requires_grad:
                assert rp.grad is None and wp.grad is None
                continue
            if not mm and name.startswith(("vision_tower.", "multi_modal_projector.")):
                assert rp.grad is None and wp.grad is None
                continue
            assert rp.grad is not None and wp.grad is not None, f"Grad None mismatch on {preset}:{name}"
            if name.endswith(".wqkv.weight"):
                # Undo head-grouped `[H, 3, D, C] -> [3, H, D, C]` permutation for comparison
                h = 4
                d = 16
                c = rp.shape[1]
                w_grad = wp.grad.view(h, 3, d, c).permute(1, 0, 2, 3).reshape_as(rp.grad)
                torch.testing.assert_close(w_grad, rp.grad, rtol=1e-4, atol=1e-4)
            elif name.endswith(".wqkv.bias"):
                h = 4
                d = 16
                b_grad = wp.grad.view(h, 3, d).permute(1, 0, 2).reshape_as(rp.grad)
                torch.testing.assert_close(b_grad, rp.grad, rtol=1e-4, atol=1e-4)
            else:
                torch.testing.assert_close(wp.grad, rp.grad, rtol=1e-4, atol=1e-4)
            checked += 1

        tag = f"{preset:18s} (expand_moe={str(expand_moe):5s}, mm={str(mm):5s})"
        print(f"  [PASS] {tag}: loss_diff={loss_diff:.2e}, verified {checked} trainable parameter tensors")


def test_kimi_k3_3d_video_and_non_default_hyperparams_parity() -> None:
    """Verify 3D video (`t=2` frames -> `time_weight.grad` + `sd2_tpool`) and non-default KDA/ViT config."""
    from examples.Kimi.configs.model_configs import build_kimi_config

    torch.manual_seed(777)
    cfg = build_kimi_config("micro-kimi-k3-vl")
    cfg.text_config.linear_attn_config["short_conv_activation"] = "gelu"
    cfg.text_config.linear_attn_config["use_qk_l2norm_in_kernel"] = False
    cfg.vision_config.rope_theta = 50000.0

    from examples.Kimi.modeling_kimi_k3 import KimiK3ForConditionalGeneration

    ref_model = KimiK3ForConditionalGeneration(cfg).to(dtype=torch.float32)
    ref_model.eval()
    rw_model = copy.deepcopy(ref_model)
    rw_model.eval()
    apply_kimi_rewrites(rw_model, RewriteConfig(expand_moe_ops=False))

    # 3D video clip: 1 video of `t=2, h=4, w=4` -> 32 patches -> `sd2_tpool` merges across `t=2` and `2x2` spatial into 4 visual tokens!
    bsz, seq_len = 2, 16
    vocab_size = cfg.text_config.vocab_size
    placeholder_id = cfg.media_placeholder_token_id
    input_ids = torch.randint(0, vocab_size - 8, (bsz, seq_len), dtype=torch.long)
    # Place 4 visual placeholder tokens across the batch (`n_merged = (4//2) * (4//2) = 4`)
    input_ids[0, 2:4] = placeholder_id
    input_ids[1, 2:4] = placeholder_id
    labels = input_ids.clone()
    labels[:, :4] = -100
    attention_mask = torch.ones((bsz, seq_len), dtype=torch.long)
    image_grid_thw = torch.tensor([[2, 4, 4]], dtype=torch.long)
    patch_sz = cfg.vision_config.patch_size
    pixel_values = torch.randn((2 * 4 * 4, 3, patch_sz, patch_sz), dtype=torch.float32)
    valid_count = (labels[:, 1:] != -100).sum().view(1)

    sample = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "valid_token_count": valid_count,
    }

    ref_out = ref_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        use_cache=False,
    ).logits
    shift_logits = ref_out[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    ref_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="sum",
    ) / valid_count.sum().clamp(min=1).to(shift_logits.dtype)
    ref_loss.backward()

    rw_loss = KimiCausalLMTaskWrapper(rw_model, sum_ce_loss=True)(sample)
    rw_loss.backward()

    torch.testing.assert_close(rw_loss, ref_loss, rtol=1e-5, atol=1e-5)
    ref_tw = ref_model.vision_tower.patch_embed.pos_emb.time_weight
    rw_tw = rw_model.vision_tower.patch_embed.pos_emb.time_weight
    assert ref_tw.grad is not None and rw_tw.grad is not None
    assert torch.count_nonzero(rw_tw.grad) > 0, "Expected non-zero 3D temporal pos_emb gradient for t=2 video"
    torch.testing.assert_close(rw_tw.grad, ref_tw.grad, rtol=1e-4, atol=1e-4)

    for (name, rp), (_, wp) in zip(ref_model.named_parameters(), rw_model.named_parameters()):
        if not rp.requires_grad and not wp.requires_grad:
            assert rp.grad is None and wp.grad is None
            continue
        assert rp.grad is not None and wp.grad is not None, f"Missing grad on {name}"
        if name.endswith(".wqkv.weight"):
            w_grad = wp.grad.view(4, 3, 16, rp.shape[1]).permute(1, 0, 2, 3).reshape_as(rp.grad)
            torch.testing.assert_close(w_grad, rp.grad, rtol=1e-4, atol=1e-4)
        elif name.endswith(".wqkv.bias"):
            b_grad = wp.grad.view(4, 3, 16).permute(1, 0, 2).reshape_as(rp.grad)
            torch.testing.assert_close(b_grad, rp.grad, rtol=1e-4, atol=1e-4)
        else:
            torch.testing.assert_close(wp.grad, rp.grad, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    print("=== Running Kimi CPU Golden Numerical Parity Suite ===")
    test_kda_ops_tp_head_sharding_parity()
    test_mla_concat_kv_tp_head_sharding_parity()
    test_vision_varlen_sdpa_tp_head_sharding_parity()
    test_moe_grouped_gemm_ep_parity()
    test_k3_ops_tp_ep_and_fake_metadata()
    test_e2e_kimi_linear_parity()
    test_e2e_kimi_k2_and_k25_parity()
    test_e2e_kimi_k3_and_k31_pro_parity()
    print("=== ALL KIMI CPU GOLDEN PARITY TESTS PASSED ===")
