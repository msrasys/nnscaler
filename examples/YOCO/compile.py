"""Zero-GPU compilation & static verification CLI for YOCO multi-GPU training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch
from nnscaler.parallel import parallelize

from examples.YOCO.audit import (
    audit_codegen_dir,
    audit_post_pas,
    audit_pre_pas,
    dump_ir_text,
)
from examples.YOCO.configs import YOCO_PRESETS, build_dummy_samples, build_model
from examples.YOCO.policy import (
    StrategyConfig,
    build_compute_config,
    build_pas_policy,
    load_strategy_config,
)
from examples.YOCO.rewrites import (
    RewriteConfig,
    YOCOCausalLMTaskWrapper,
    apply_yoco_rewrites,
)


def compile_yoco(
    preset: str,
    strategy_or_path: str | Path | StrategyConfig,
    out_dir: str | Path,
    *,
    batch_size: int = 2,
    seq_len: int = 32,
    packed_varlen: bool = True,
    weightless: bool = True,
    dtype: torch.dtype | None = None,
    expand_moe_ops: bool | None = None,
    num_layers_override: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    strategy = (
        strategy_or_path
        if isinstance(strategy_or_path, StrategyConfig)
        else load_strategy_config(strategy_or_path)
    )

    eff_cp = strategy.mesh.effective_cp_size
    if packed_varlen and eff_cp > 1 and seq_len % (2 * eff_cp) != 0:
        raise ValueError(
            f"Zigzag Context Parallelism (cp_size={eff_cp}) requires each sequence length "
            f"seq_len={seq_len} to be divisible by 2 * cp_size = {2 * eff_cp}."
        )

    rw_cfg = RewriteConfig(
        use_context_parallel=strategy.rewrites.use_context_parallel,
        cp_size=eff_cp if strategy.rewrites.use_context_parallel else None,
        expand_moe_ops=(
            strategy.rewrites.expand_moe_ops
            if expand_moe_ops is None
            else bool(expand_moe_ops)
        ),
        sum_ce_loss=strategy.rewrites.sum_ce_loss,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    gen_dir = out_path / "04_generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    model_dtype = torch.float32 if dtype is None else dtype
    overrides: dict[str, Any] = {}
    if num_layers_override is not None:
        overrides["num_hidden_layers"] = int(num_layers_override)
        overrides["num_self_layers"] = int(num_layers_override) // 2

    raw_model = build_model(
        preset,
        weightless=weightless,
        dtype=model_dtype,
        **overrides,
    )
    rewrite_summary = apply_yoco_rewrites(raw_model, rw_cfg)
    wrapped = YOCOCausalLMTaskWrapper(raw_model, sum_ce_loss=rw_cfg.sum_ce_loss)
    samples = build_dummy_samples(
        raw_model.config,
        batch_size=batch_size,
        seq_len=seq_len,
        packed_varlen=packed_varlen,
    )

    compute_config = build_compute_config(
        strategy,
        trace_strategy="meta" if weightless else "cpu",
        weightless=weightless,
    )

    hook_sink: dict[str, Any] = {}

    def _pre_hook(graph: Any) -> None:
        dump_ir_text(graph, out_path / "02_ir_pre_pas.txt")
        pre = audit_pre_pas(graph)
        (out_path / "02_ir_audit.json").write_text(
            json.dumps(pre, indent=2), encoding="utf-8"
        )
        hook_sink["pre_audit"] = pre

    def _post_hook(graph: Any) -> None:
        dump_ir_text(graph, out_path / "03_ir_post_pas.txt")
        post = audit_post_pas(graph)
        (out_path / "03_adapters.json").write_text(
            json.dumps(post, indent=2), encoding="utf-8"
        )
        hook_sink["post_audit"] = post

    hook_sink["pre_pas_hook"] = _pre_hook
    hook_sink["post_pas_hook"] = _post_hook

    pas_fn = build_pas_policy(strategy, hook_sink=hook_sink)
    parallelize(
        wrapped,
        {"samples": samples},
        pas_fn,
        compute_config,
        gen_savedir=str(gen_dir),
        load_module=False,
        broadcast_strategy="none",
        reuse="override",
    )

    codegen_audit = audit_codegen_dir(gen_dir, expected_ranks=strategy.mesh.plan_ngpus)
    elapsed_s = round(time.perf_counter() - t0, 3)

    manifest = {
        "preset": preset,
        "strategy": strategy.to_dict(),
        "rewrite_summary": rewrite_summary,
        "elapsed_seconds": elapsed_s,
        "pre_pas_summary": hook_sink["pre_audit"]["summary"],
        "policy_report": hook_sink.get("policy_report", {}),
        "post_pas_summary": hook_sink["post_audit"]["summary"],
        "codegen_validation": codegen_audit,
    }
    (out_path / "01_compile_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile and audit YOCO multi-GPU strategies.")
    parser.add_argument(
        "--preset",
        default="yoco-1.3b",
        choices=sorted(YOCO_PRESETS),
        help="YOCO model preset name.",
    )
    parser.add_argument(
        "--strategy",
        default=str(Path(__file__).resolve().parent / "strategies" / "yoco_cp4.json"),
        help="Path to declarative JSON strategy config.",
    )
    parser.add_argument("--out-dir", required=True, help="Output artifact directory.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument(
        "--eager-weights",
        action="store_true",
        help="Compile with materialized CPU weights instead of weightless meta tensors.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = compile_yoco(
        args.preset,
        args.strategy,
        args.out_dir,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        weightless=not args.eager_weights,
    )
    print(json.dumps(manifest["pre_pas_summary"], indent=2))
    print(json.dumps(manifest["codegen_validation"], indent=2))


if __name__ == "__main__":
    main()
