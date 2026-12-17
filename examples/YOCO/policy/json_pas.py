"""JSON-configurable declarative parallelization compiler for YOCO.

Supports:
1. 1D & Pipeline strategies via `nnscaler.policies.fn`:
   - Context Parallelism (`cp_seq`, `CP=2/4/8`, `DP x CP`, `PP x CP`)
   - Tensor Parallelism (`tp_col`, `tp_row`, `head_parallel`, `vocab_parallel`)
   - Expert Parallelism (`expert_parallel`, `expert_tp_col`, `expert_tp_row`)
2. True 2D Intra-Stage Hybrid Parallelism (`cp_size > 1` and `tp_size > 1`):
   - `CP x TP` and `CP x EP` with contiguous inner CP subgroups
     (`dev_id = stage_base + tp_rank * cp_size + cp_rank`) so ring SWA,
     zigzag shuffle/unshuffle, and shared-KV zigzag allgather attention
     run within contiguous CP communicators while sharding heads/weights/experts
     orthogonally across `tp_rank`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Callable

from nnscaler.graph import IRGraph
from nnscaler.graph.function.dimops import IRDimops
from nnscaler.graph.schedule.predefined import PredefinedSched
from nnscaler.graph.segment import IRSegment
from nnscaler.ir.operator import IRDataOperation, IRFwOperation
from nnscaler.ir.tensor import IRFullTensor, IRSubTensor
from nnscaler.parallel import ComputeConfig, ParamInitStrategy
from nnscaler.policies import OpPartition, OpPlan, _replica, auto_multiref
from nnscaler.policies import fn as policies_fn

from examples.YOCO.rewrites.model_rewrites import RewriteConfig


class StrategyValidationError(ValueError):
    """Raised when a declarative JSON strategy violates mesh, stage, or divisibility invariants."""


@dataclass
class MeshSpec:
    plan_ngpus: int = 4
    runtime_ngpus: int | None = None
    pipeline_nstages: int = 1
    pipeline_size: int | None = None
    pipeline_nmicros: int = 1
    pipeline_scheduler: str = "1f1b"
    cp_size: int = 1
    zero_stage: int = 0
    zero_ngroups: int = 1

    @property
    def effective_pp_size(self) -> int:
        return self.pipeline_size if self.pipeline_size is not None else self.pipeline_nstages

    @property
    def stage_group_size(self) -> int:
        return self.plan_ngpus // self.effective_pp_size

    @property
    def effective_cp_size(self) -> int:
        if self.plan_ngpus == 1:
            return 1
        return min(int(self.cp_size), self.stage_group_size)

    @property
    def inner_tp_size(self) -> int:
        return self.stage_group_size // max(self.effective_cp_size, 1)

    @property
    def tp_size(self) -> int:
        # For 1D `policies.fn` (either pure CP or pure TP/EP), returns `stage_group_size`;
        # for 2D `CP x TP` / `CP x EP`, returns the non-CP `inner_tp_size`.
        if self.effective_cp_size > 1 and self.inner_tp_size > 1:
            return self.inner_tp_size
        return self.stage_group_size

    @property
    def is_hybrid_cp_tp(self) -> bool:
        return self.effective_cp_size > 1 and self.inner_tp_size > 1


@dataclass
class StageSplitSpec:
    layers: str
    stage_id: int
    domain: str = "language"

    def expand_indices(self) -> list[int]:
        sep = ".." if ".." in self.layers else ("-" if "-" in self.layers else None)
        if sep is None:
            return [int(self.layers.strip())]
        lo_s, hi_s = self.layers.split(sep, 1)
        lo, hi = int(lo_s.strip()), int(hi_s.strip())
        if hi < lo:
            raise StrategyValidationError(f"Invalid layer range {self.layers!r}")
        return list(range(lo, hi + 1))


@dataclass
class PartitionRuleSpec:
    name: str = ""
    fqn_regex: str | None = None
    op_regex: str | None = None
    param_regex: str | None = None
    partition: str | dict[str, int] | None = "auto"
    on_indivisible: str = "error"


@dataclass
class StrategyConfig:
    name: str = "yoco_cp4"
    description: str = ""
    mesh: MeshSpec = field(default_factory=MeshSpec)
    rewrites: RewriteConfig = field(default_factory=RewriteConfig)
    default_partition: str = "auto"
    recompute_modules: list[str] = field(default_factory=list)
    stage_splits: list[list[Any]] | list[StageSplitSpec] = field(default_factory=list)
    rules: list[PartitionRuleSpec] = field(default_factory=list)

    def validate_mesh(self) -> None:
        m = self.mesh
        if m.plan_ngpus < 1:
            raise StrategyValidationError(f"plan_ngpus must be >= 1, got {m.plan_ngpus}")
        pp = m.effective_pp_size
        if m.pipeline_nstages < 1 or pp < 1:
            raise StrategyValidationError(
                f"pipeline_nstages ({m.pipeline_nstages}) and pp_size ({pp}) must be >= 1"
            )
        if m.pipeline_nstages % pp != 0:
            raise StrategyValidationError(
                f"pipeline_nstages={m.pipeline_nstages} must be divisible by pp_size={pp}"
            )
        if m.plan_ngpus % pp != 0:
            raise StrategyValidationError(
                f"plan_ngpus={m.plan_ngpus} must be divisible by pp_size={pp}"
            )
        if m.cp_size < 1:
            raise StrategyValidationError(f"cp_size must be >= 1, got {m.cp_size}")
        if m.plan_ngpus > 1 and m.stage_group_size % m.effective_cp_size != 0:
            raise StrategyValidationError(
                f"stage_group_size={m.stage_group_size} must be divisible by cp_size={m.cp_size}"
            )
        if m.pipeline_nstages > 1 and m.pipeline_nmicros < 1:
            raise StrategyValidationError("pipeline_nmicros must be >= 1 when pipeline_nstages > 1")
        if m.runtime_ngpus is not None and m.runtime_ngpus % m.plan_ngpus != 0:
            raise StrategyValidationError(
                f"runtime_ngpus={m.runtime_ngpus} must be a multiple of plan_ngpus={m.plan_ngpus}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "mesh": {
                "plan_ngpus": self.mesh.plan_ngpus,
                "runtime_ngpus": self.mesh.runtime_ngpus or self.mesh.plan_ngpus,
                "pipeline_nstages": self.mesh.pipeline_nstages,
                "pipeline_size": self.mesh.effective_pp_size,
                "cp_size": self.mesh.effective_cp_size,
                "tp_size": self.mesh.tp_size,
                "pipeline_nmicros": self.mesh.pipeline_nmicros,
                "pipeline_scheduler": self.mesh.pipeline_scheduler,
                "zero_stage": self.mesh.zero_stage,
                "zero_ngroups": self.mesh.zero_ngroups,
            },
            "rewrites": self.rewrites.to_dict(),
            "default_partition": self.default_partition,
            "recompute_modules": list(self.recompute_modules),
            "stage_splits": [
                {"layers": s.layers, "stage_id": s.stage_id, "domain": s.domain}
                for s in self.stage_splits
            ],
            "rules": [
                {
                    "name": r.name,
                    "fqn_regex": r.fqn_regex,
                    "op_regex": r.op_regex,
                    "param_regex": r.param_regex,
                    "partition": r.partition,
                    "on_indivisible": r.on_indivisible,
                }
                for r in self.rules
            ],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StrategyConfig":
        mesh_raw = dict(raw.get("mesh", {}))
        mesh = MeshSpec(
            plan_ngpus=int(mesh_raw.get("plan_ngpus", 4)),
            runtime_ngpus=(
                int(mesh_raw["runtime_ngpus"])
                if mesh_raw.get("runtime_ngpus") is not None
                else None
            ),
            pipeline_nstages=int(mesh_raw.get("pipeline_nstages", 1)),
            pipeline_size=(
                int(mesh_raw["pipeline_size"])
                if mesh_raw.get("pipeline_size") is not None
                else None
            ),
            pipeline_nmicros=int(mesh_raw.get("pipeline_nmicros", 1)),
            pipeline_scheduler=str(mesh_raw.get("pipeline_scheduler", "1f1b")),
            cp_size=int(mesh_raw.get("cp_size", 1)),
            zero_stage=int(mesh_raw.get("zero_stage", 0)),
            zero_ngroups=int(mesh_raw.get("zero_ngroups", 1)),
        )
        rw_raw = dict(raw.get("rewrites") or {})
        rewrites = RewriteConfig(
            use_context_parallel=bool(rw_raw.get("use_context_parallel", True)),
            cp_size=int(rw_raw["cp_size"]) if rw_raw.get("cp_size") is not None else None,
            expand_moe_ops=bool(rw_raw.get("expand_moe_ops", False)),
            sum_ce_loss=bool(rw_raw.get("sum_ce_loss", True)),
        )
        stage_splits = [
            StageSplitSpec(
                layers=str(item["layers"]),
                stage_id=int(item["stage_id"]),
                domain=str(item.get("domain", "language")),
            )
            for item in raw.get("stage_splits", [])
        ]
        rules = [
            PartitionRuleSpec(
                name=str(item.get("name", f"rule_{idx}")),
                fqn_regex=item.get("fqn_regex"),
                op_regex=item.get("op_regex"),
                param_regex=item.get("param_regex"),
                partition=item.get("partition", "auto"),
                on_indivisible=str(item.get("on_indivisible", "error")),
            )
            for idx, item in enumerate(raw.get("rules", []))
        ]
        cfg = cls(
            name=str(raw.get("name", "yoco_strategy")),
            description=str(raw.get("description", "")),
            mesh=mesh,
            rewrites=rewrites,
            default_partition=str(raw.get("default_partition", "auto")),
            recompute_modules=[str(m) for m in raw.get("recompute_modules", [])],
            stage_splits=stage_splits,
            rules=rules,
        )
        cfg.validate_mesh()
        return cfg


def load_strategy_config(source: str | Path | dict[str, Any]) -> StrategyConfig:
    if isinstance(source, dict):
        return StrategyConfig.from_dict(source)
    path = Path(source)
    with path.open("r", encoding="utf-8") as fh:
        return StrategyConfig.from_dict(json.load(fh))


_LANG_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _node_fqn(node: IRFwOperation) -> str:
    return str(getattr(node, "fqn", "") or "")


def _node_sig(node: IRFwOperation) -> str:
    sig = str(getattr(node, "signature", "") or "")
    name = str(getattr(node, "name", "") or "")
    return f"{name}|{sig}"


def _node_param_names(node: IRFwOperation) -> list[str]:
    names: list[str] = []
    for inp in node.inputs():
        if isinstance(inp, IRSubTensor) and inp.is_param():
            names.append(str(getattr(inp.parent, "origin_name", None) or inp.name))
    return names


def _resolve_semantic_partition(
    node: IRFwOperation,
    spec: str | dict[str, int] | None,
    *,
    hybrid_cp_tp: bool = False,
) -> OpPartition | None | str:
    if spec is None or spec == "replicate":
        return None
    if spec == "auto":
        return "auto"
    if isinstance(spec, dict):
        return OpPartition(input=int(spec["input"]), dim=int(spec["dim"]))

    sig = str(getattr(node, "signature", "") or "")
    if spec in ("cp_seq", "seq_parallel", "data_parallel"):
        if hybrid_cp_tp:
            # In 2D `CP x TP`, inner CP automatically partitions the sequence axis;
            # a pure `cp_seq` rule means "replicate across outer TP, shard across inner CP".
            return None
        return OpPartition(input=0, dim=0)
    if spec in ("tp_col", "vocab_parallel"):
        return OpPartition(input=1, dim=0)
    if spec == "tp_row":
        return OpPartition(input=1, dim=1)
    if spec == "expert_parallel":
        if "yoco_moe_grouped_gemm" in sig:
            return OpPartition(input=3, dim=0)
        return OpPartition(input=1, dim=0)
    if spec == "expert_tp_col":
        if "yoco_moe_expanded_gate_up" in sig:
            return OpPartition(input=2, dim=1)
        return OpPartition(input=1, dim=0)
    if spec == "expert_tp_row":
        if "yoco_moe_expanded_down" in sig:
            return OpPartition(input=3, dim=2)
        return OpPartition(input=1, dim=1)
    if spec == "head_parallel":
        if any(
            tok in sig
            for tok in (
                "wrap_sliding_window_attn_func",
                "wrap_zigzag_allgather_attn_varlen_func",
                "wrap_ring_attn_varlen_func",
                "scaled_dot_product_attention",
            )
        ):
            return OpPartition(input=0, dim=1)
        return OpPartition(input=0, dim=1)

    raise StrategyValidationError(f"Unknown partition shorthand {spec!r}")


def _validate_partition_on_node(
    node: IRFwOperation,
    part: OpPartition | None | str,
    degree: int,
    rule_name: str,
    on_indivisible: str,
    warnings: list[dict[str, Any]],
) -> OpPartition | None | str:
    if part is None or part == "auto" or degree == 1:
        return None if degree == 1 and isinstance(part, OpPartition) else part

    if not isinstance(node, IRDimops):
        if on_indivisible == "fallback_replicate":
            warnings.append(
                {
                    "rule": rule_name,
                    "fqn": _node_fqn(node),
                    "reason": "non_dimops_fallback_replicate",
                }
            )
            return None
        raise StrategyValidationError(
            f"Rule {rule_name!r} requested {part} on non-IRDimops op {node} (fqn={_node_fqn(node)!r})"
        )

    assert isinstance(part, OpPartition)
    inputs = node.inputs()
    if part.input >= len(inputs) or not isinstance(inputs[part.input], IRSubTensor):
        if on_indivisible in ("fallback_replicate", "fallback_auto"):
            fallback_val: None | str = (
                None if on_indivisible == "fallback_replicate" else "auto"
            )
            warnings.append(
                {
                    "rule": rule_name,
                    "fqn": _node_fqn(node),
                    "signature": str(node.signature),
                    "requested": {"input": part.input, "dim": part.dim},
                    "fallback": on_indivisible,
                    "reason": f"input index {part.input} not a tensor for op {node.signature}",
                }
            )
            return fallback_val
        raise StrategyValidationError(
            f"Rule {rule_name!r}: input index {part.input} invalid for op {node.signature}"
        )

    in_tensor: IRSubTensor = inputs[part.input]
    if part.dim < 0 or part.dim >= len(in_tensor.shape):
        if on_indivisible in ("fallback_replicate", "fallback_auto"):
            fallback_val = None if on_indivisible == "fallback_replicate" else "auto"
            warnings.append(
                {
                    "rule": rule_name,
                    "fqn": _node_fqn(node),
                    "signature": str(node.signature),
                    "requested": {"input": part.input, "dim": part.dim},
                    "fallback": on_indivisible,
                    "reason": f"dim {part.dim} out of range for shape {tuple(in_tensor.shape)}",
                }
            )
            return fallback_val
        raise StrategyValidationError(
            f"Rule {rule_name!r}: dim {part.dim} out of range for shape {in_tensor.shape}"
        )

    dim_len = in_tensor.shape[part.dim]
    algo = node.algorithm("dim")
    axis_legal = bool(algo.satisfy(idx=part.input, dim=part.dim, num=1))
    divisible = bool(axis_legal and algo.satisfy(idx=part.input, dim=part.dim, num=degree))

    if axis_legal and divisible:
        return part

    tspace = node.transform_space()
    reason = (
        f"axis ({part.input}, {part.dim}) is locked/non-partitionable (anno={node.anno}, space={tspace})"
        if not axis_legal
        else f"tensor shape {tuple(in_tensor.shape)} dim {part.dim} (={dim_len}) not divisible by degree={degree}"
    )
    if on_indivisible in ("fallback_replicate", "fallback_auto"):
        fallback_val: None | str = None if on_indivisible == "fallback_replicate" else "auto"
        warnings.append(
            {
                "rule": rule_name,
                "fqn": _node_fqn(node),
                "signature": str(node.signature),
                "requested": {"input": part.input, "dim": part.dim},
                "fallback": on_indivisible,
                "reason": reason,
            }
        )
        return fallback_val

    raise StrategyValidationError(
        f"Rule {rule_name!r} failed on op {node.signature} (fqn={_node_fqn(node)!r}): {reason}."
    )


def _build_stage_lookup(strategy: StrategyConfig, num_fw_ops: int) -> dict[int, int]:
    lang_map: dict[int, int] = {}
    for split in strategy.stage_splits:
        for idx in split.expand_indices():
            lang_map[idx] = split.stage_id
    return lang_map


def _extract_recompute_unit_key(fqn: str, patterns: list[re.Pattern[str]]) -> str | None:
    for pat in patterns:
        m = pat.search(fqn)
        if m:
            return fqn[: m.end()].rstrip(".")
    return None


def compile_op_plans(
    graph: IRGraph,
    strategy: StrategyConfig,
) -> tuple[list[OpPlan], dict[str, Any]]:
    strategy.validate_mesh()
    hybrid_cp_tp = strategy.mesh.is_hybrid_cp_tp
    degree = strategy.mesh.tp_size
    nstages = strategy.mesh.pipeline_nstages

    fw_nodes = graph.select(ntype=IRFwOperation)
    lang_stage_map = _build_stage_lookup(strategy, len(fw_nodes))
    # Auto-clamp layer splits when compiling micro presets (e.g. 4 layers vs 28-layer split)
    observed_layers = sorted(
        {
            int(m.group(1))
            for n in fw_nodes
            for m in [_LANG_LAYER_RE.search(_node_fqn(n))]
            if m is not None
        }
    )
    if nstages > 1 and observed_layers and lang_stage_map:
        mapped_observed = {lang_stage_map[idx] for idx in observed_layers if idx in lang_stage_map}
        if len(mapped_observed) < nstages and len(observed_layers) >= nstages:
            lang_stage_map = {
                layer_idx: min(nstages - 1, (pos * nstages) // len(observed_layers))
                for pos, layer_idx in enumerate(observed_layers)
            }

    compiled_rules = [
        (
            rule,
            re.compile(rule.fqn_regex) if rule.fqn_regex else None,
            re.compile(rule.op_regex) if rule.op_regex else None,
            re.compile(rule.param_regex) if rule.param_regex else None,
        )
        for rule in strategy.rules
    ]
    recompute_pats = [re.compile(pat) for pat in strategy.recompute_modules]

    plans: list[OpPlan] = []
    warnings: list[dict[str, Any]] = []
    rule_hit_counts: dict[str, int] = {r.name: 0 for r in strategy.rules}
    partition_counts = {"sharded": 0, "auto": 0, "replicated": 0}

    auto_stage_pivots: set[IRFwOperation] = set()
    if nstages > 1 and not lang_stage_map and fw_nodes:
        step = max(1, len(fw_nodes) // nstages)
        for s_idx in range(1, nstages):
            pivot_pos = min(len(fw_nodes) - (nstages - s_idx), s_idx * step)
            auto_stage_pivots.add(fw_nodes[pivot_pos])

    cur_stage = 0
    cur_recompute_key: tuple[int, str] | None = None
    cur_recompute_id = -1
    next_recompute_id = 0

    for node in fw_nodes:
        fqn = _node_fqn(node)
        sig_str = _node_sig(node)
        pnames = _node_param_names(node)

        if node in auto_stage_pivots and cur_stage + 1 < nstages:
            cur_stage += 1
        else:
            m_lang = _LANG_LAYER_RE.search(fqn)
            if m_lang is not None and int(m_lang.group(1)) in lang_stage_map:
                target_stage = lang_stage_map[int(m_lang.group(1))]
                if target_stage > cur_stage:
                    if target_stage > cur_stage + 1:
                        raise StrategyValidationError(
                            f"Stage jump {cur_stage} -> {target_stage} at fqn={fqn!r}"
                        )
                    cur_stage = target_stage

        unit_prefix = _extract_recompute_unit_key(fqn, recompute_pats) if recompute_pats else None
        if unit_prefix is not None:
            rk = (cur_stage, unit_prefix)
            if rk != cur_recompute_key:
                cur_recompute_key = rk
                cur_recompute_id = next_recompute_id
                next_recompute_id += 1
            recompute_id = cur_recompute_id
        else:
            cur_recompute_key = None
            recompute_id = -1

        chosen_part: OpPartition | None | str = (
            "auto" if (strategy.default_partition == "auto" and degree > 1) else None
        )
        for rule, fqn_re, op_re, param_re in compiled_rules:
            if fqn_re is not None and not fqn_re.search(fqn):
                continue
            if op_re is not None and not op_re.search(sig_str):
                continue
            if param_re is not None and not any(param_re.search(pn) for pn in pnames):
                continue

            raw_part = _resolve_semantic_partition(
                node, rule.partition, hybrid_cp_tp=hybrid_cp_tp
            )
            chosen_part = _validate_partition_on_node(
                node, raw_part, degree, rule.name, rule.on_indivisible, warnings
            )
            rule_hit_counts[rule.name] += 1
            break

        if not isinstance(node, IRDimops):
            chosen_part = None

        if isinstance(chosen_part, OpPartition) or (
            hybrid_cp_tp and strategy.mesh.effective_cp_size > 1
        ):
            partition_counts["sharded"] += 1
        elif chosen_part == "auto":
            partition_counts["auto"] += 1
        else:
            partition_counts["replicated"] += 1

        plans.append(
            OpPlan(
                op=node,
                stage_id=cur_stage,
                recompute_id=recompute_id,
                partition=chosen_part,
            )
        )

    observed_stages = sorted({p.stage_id for p in plans}) if plans else [0]
    if len(observed_stages) != nstages:
        raise StrategyValidationError(
            f"Strategy declared pipeline_nstages={nstages}, but stage_splits produced {observed_stages}."
        )

    report = {
        "total_fw_ops": len(fw_nodes),
        "cp_size": strategy.mesh.effective_cp_size,
        "tp_size": degree,
        "hybrid_cp_tp": hybrid_cp_tp,
        "nstages": nstages,
        "recompute_groups": next_recompute_id,
        "partition_counts": partition_counts,
        "rule_hit_counts": rule_hit_counts,
        "warnings": warnings,
    }
    return plans, report


def _trace_sequence_tensor_axes(fw_nodes: list[IRFwOperation]) -> dict[IRFullTensor, int]:
    """Identify full tensors carrying the packed token axis `T` and their sequence dimension."""
    seq_axes: dict[IRFullTensor, int] = {}
    token_len: int | None = None

    for node in fw_nodes:
        sig = str(getattr(node, "signature", "") or "")
        if "embedding" in sig and node.inputs() and isinstance(node.input(0), IRSubTensor):
            inp0 = node.input(0)
            token_len = int(inp0.parent.shape[0])
            seq_axes[inp0.parent] = 0
            break

    if token_len is None or token_len <= 1:
        return seq_axes

    for node in fw_nodes:
        sig = str(getattr(node, "signature", "") or "")
        if "cross_entropy" in sig and len(node.inputs()) >= 2:
            if isinstance(node.input(1), IRSubTensor) and node.input(1).parent.shape[0] == token_len:
                seq_axes[node.input(1).parent] = 0
        for inp in node.inputs():
            if (
                isinstance(inp, IRSubTensor)
                and not inp.is_param()
                and len(inp.parent.shape) == 1
                and inp.parent.shape[0] == token_len
            ):
                seq_axes[inp.parent] = 0

    changed = True
    while changed:
        changed = False
        for node in fw_nodes:
            if node.name == "multiref":
                if node.inputs() and isinstance(node.input(0), IRSubTensor):
                    src = node.input(0).parent
                    if src in seq_axes:
                        for out in node.outputs():
                            if isinstance(out, IRSubTensor) and out.parent not in seq_axes:
                                seq_axes[out.parent] = seq_axes[src]
                                changed = True
                continue
            if not isinstance(node, IRDimops):
                continue
            seq_idents: set[str] = set()
            for idx, inp in enumerate(node.inputs()):
                if not isinstance(inp, IRSubTensor) or idx >= len(node.anno.inputs()):
                    continue
                if inp.parent in seq_axes:
                    s_dim = seq_axes[inp.parent]
                    if s_dim < node.anno.input(idx).ndims:
                        for ident in node.anno.input(idx)[s_dim].identifiers:
                            if not ident.isdigit() and ident not in ("*", "?", "/"):
                                seq_idents.add(ident)
            if not seq_idents:
                continue
            for out_idx, out in enumerate(node.outputs()):
                if not isinstance(out, IRSubTensor) or out_idx >= len(node.anno.outputs()):
                    continue
                if out.parent in seq_axes:
                    continue
                for d_out, dim_anno in enumerate(node.anno.output(out_idx).dims):
                    if (
                        seq_idents & set(dim_anno.identifiers)
                        and d_out < len(out.parent.shape)
                        and out.parent.shape[d_out] == token_len
                    ):
                        seq_axes[out.parent] = d_out
                        changed = True
                        break
    return seq_axes


def _apply_2d_cp_tp_policy(
    graph: IRGraph,
    cfg: ComputeConfig,
    strategy: StrategyConfig,
    plans: list[OpPlan],
) -> IRGraph:
    """Apply 2D `(outer=TP/EP, inner=CP)` partitioning per pipeline stage.

    Device rank mapping within each stage `s`:
        `dev_id = stage_base + tp_rank * cp_size + cp_rank`
    so every `tp_rank` owns a contiguous `cp_size` communicator `[0..cp_size-1] + offset`.
    """
    m = strategy.mesh
    cp_size = m.effective_cp_size
    tp_size = m.inner_tp_size
    pp_size = m.effective_pp_size
    stage_group_size = m.stage_group_size
    nstages = m.pipeline_nstages

    plan_by_op = {p.op: p for p in plans}
    recompute_groups: dict[int, list[IRFwOperation]] = {}
    for p in plans:
        if p.recompute_id is not None and p.recompute_id >= 0:
            recompute_groups.setdefault(p.recompute_id, []).append(p.op)
    for rec_ops in recompute_groups.values():
        if rec_ops:
            graph.recompute(rec_ops)

    if nstages > 1:
        stage_starts: list[IRFwOperation] = []
        seen_stage = -1
        for p in plans:
            if p.stage_id != seen_stage:
                stage_starts.append(p.op)
                seen_stage = p.stage_id
        graph.staging(stage_starts)

    auto_multiref(graph)
    all_fw = graph.select(ntype=IRFwOperation)
    seq_axes = _trace_sequence_tensor_axes(all_fw)
    tp_sharded_axes: dict[IRFullTensor, int] = {}

    for dl in graph.select(ntype=IRDataOperation):
        _replica(graph, dl, list(range(stage_group_size)))

    def _partition_segment_ops(ops: list[IRFwOperation], stage_devs: list[int]) -> None:
        for node in ops:
            if node.name == "multiref":
                if node.inputs() and isinstance(node.input(0), IRSubTensor):
                    src = node.input(0).parent
                    if src in tp_sharded_axes:
                        for out in node.outputs():
                            if isinstance(out, IRSubTensor):
                                tp_sharded_axes[out.parent] = tp_sharded_axes[src]
                continue
            p = plan_by_op.get(node)
            part = p.partition if p is not None else "auto"

            # Step 1: Outer TP / EP partition across `tp_size`
            tp_choice: tuple[int, int] | None = None
            if isinstance(part, OpPartition) and isinstance(node, IRDimops):
                tp_choice = (part.input, part.dim)
            elif part == "auto" and isinstance(node, IRDimops):
                algo = node.algorithm("dim")
                for idx, inp in enumerate(node.inputs()):
                    if not isinstance(inp, IRSubTensor):
                        continue
                    tp_dim = tp_sharded_axes.get(inp.parent)
                    if tp_dim is not None and algo.satisfy(idx=idx, dim=tp_dim, num=tp_size):
                        tp_choice = (idx, tp_dim)
                        break

            if tp_choice is not None and tp_size > 1:
                tp_nodes = graph.partition(
                    node,
                    node.algorithm("dim"),
                    idx=tp_choice[0],
                    dim=tp_choice[1],
                    num=tp_size,
                )
                for out_idx, full_out in enumerate(node.outputs()):
                    if not isinstance(full_out, IRSubTensor):
                        continue
                    sub_out = tp_nodes[0].output(out_idx)
                    if isinstance(sub_out, IRSubTensor):
                        for d_i, (s_len, f_len) in enumerate(
                            zip(sub_out.shape, full_out.parent.shape)
                        ):
                            if s_len != f_len and seq_axes.get(full_out.parent) != d_i:
                                tp_sharded_axes[full_out.parent] = d_i
                                break
            else:
                tp_nodes = graph.replicate(node, times=tp_size) if tp_size > 1 else [node]

            # Step 2: Inner CP partition across `cp_size` along the sequence axis
            for tp_rank, tp_node in enumerate(tp_nodes):
                cp_choice: tuple[int, int] | None = None
                if isinstance(tp_node, IRDimops) and cp_size > 1:
                    algo_cp = tp_node.algorithm("dim")
                    for idx, inp in enumerate(tp_node.inputs()):
                        if not isinstance(inp, IRSubTensor):
                            continue
                        s_dim = seq_axes.get(inp.parent)
                        if s_dim is not None and algo_cp.satisfy(
                            idx=idx, dim=s_dim, num=cp_size
                        ):
                            cp_choice = (idx, s_dim)
                            break
                if cp_choice is not None and cp_size > 1:
                    cp_nodes = graph.partition(
                        tp_node,
                        tp_node.algorithm("dim"),
                        idx=cp_choice[0],
                        dim=cp_choice[1],
                        num=cp_size,
                    )
                else:
                    cp_nodes = (
                        graph.replicate(tp_node, times=cp_size) if cp_size > 1 else [tp_node]
                    )

                for cp_rank, leaf_node in enumerate(cp_nodes):
                    dev = stage_devs[tp_rank * cp_size + cp_rank]
                    graph.assign(leaf_node, dev)

    if nstages > 1:
        segs = [seg for seg in graph.nodes() if isinstance(seg, IRSegment) and seg.isfw()]
        for stage_id, seg in enumerate(segs):
            phys_stage = stage_id % pp_size
            stage_base = phys_stage * stage_group_size
            stage_devs = list(range(stage_base, stage_base + stage_group_size))
            seg_ops = [n for n in seg.nodes() if isinstance(n, IRFwOperation)]
            _partition_segment_ops(seg_ops, stage_devs)
        if not cfg.inference_only:
            PredefinedSched.sched_1f1b(graph, m.pipeline_nmicros, len(segs))
    else:
        _partition_segment_ops(all_fw, list(range(stage_group_size)))

    return graph


def build_compute_config(
    strategy: StrategyConfig,
    *,
    inference_only: bool = False,
    trace_strategy: str = "meta",
    weightless: bool = True,
) -> ComputeConfig:
    strategy.validate_mesh()
    m = strategy.mesh
    pas_cfg: dict[str, Any] = {
        "pipeline_nstages": m.pipeline_nstages,
        "pipeline_size": m.effective_pp_size,
        "pipeline_nmicros": m.pipeline_nmicros,
        "pipeline_scheduler": m.pipeline_scheduler,
    }
    use_zero = 1 if m.zero_stage > 0 else 0
    return ComputeConfig(
        plan_ngpus=m.plan_ngpus,
        runtime_ngpus=m.runtime_ngpus or m.plan_ngpus,
        use_zero=use_zero,
        zero_ngroups=m.zero_ngroups,
        use_end2end=not inference_only,
        inference_only=inference_only,
        trace_strategy=trace_strategy,
        pas_config=pas_cfg,
        param_init_strategy=ParamInitStrategy.SHARD if weightless else ParamInitStrategy.FULL,
    )


def build_pas_policy(
    strategy: StrategyConfig,
    hook_sink: dict[str, Any] | None = None,
) -> Callable[[IRGraph, ComputeConfig], IRGraph]:
    def _pas(graph: IRGraph, cfg: ComputeConfig) -> IRGraph:
        if hook_sink is not None and "pre_pas_hook" in hook_sink:
            hook_sink["pre_pas_hook"](graph)

        plans, policy_report = compile_op_plans(graph, strategy)
        if hook_sink is not None:
            hook_sink["policy_report"] = policy_report

        if strategy.mesh.is_hybrid_cp_tp:
            dist_graph = _apply_2d_cp_tp_policy(graph, cfg, strategy, plans)
        else:
            dist_graph = policies_fn(graph, cfg, lambda _g, _c: plans)

        if hook_sink is not None and "post_pas_hook" in hook_sink:
            hook_sink["post_pas_hook"](dist_graph)
        return dist_graph

    return _pas
