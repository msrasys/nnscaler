"""Static pre-PAS, post-PAS, and AST codegen auditors for YOCO."""

from __future__ import annotations

import ast
import builtins
from collections import Counter
from pathlib import Path
from typing import Any

from nnscaler.ir.adapter import IRAdapter
from nnscaler.ir.cten import IRCell
from nnscaler.ir.operator import IRFwOperation
from nnscaler.ir.tensor import IRFullTensor, IRSubTensor


def _as_full_tensor(obj: Any) -> IRFullTensor | None:
    if isinstance(obj, IRFullTensor):
        return obj
    if isinstance(obj, IRSubTensor):
        return obj.parent
    return None


def _is_dynamic_tensor(tensor: Any) -> bool:
    ft = _as_full_tensor(tensor)
    return ft is not None and any(not isinstance(d, int) for d in ft.shape)


def _format_cell_line(cell: IRCell, idx: int) -> str:
    fqn = str(getattr(cell, "fqn", "") or "")
    if not fqn and getattr(cell, "module_stack", None):
        fqn = str(next(reversed(cell.module_stack)))
    anno = getattr(cell, "anno", "")
    in_shapes = [
        tuple(t.shape) if hasattr(t, "shape") else type(t).__name__ for t in cell.inputs()
    ]
    out_shapes = [
        tuple(t.shape) if hasattr(t, "shape") else type(t).__name__ for t in cell.outputs()
    ]
    return (
        f"[{idx:04d}] {type(cell).__name__:<14} sig={str(cell.signature):<52} "
        f"fqn={fqn or '-':<48} anno={str(anno)!r} in={in_shapes} -> out={out_shapes}"
    )


def dump_ir_text(graph: Any, out_path: str | Path) -> str:
    lines = [
        f"IRGraph: {getattr(graph, 'name', 'yoco')}",
        f"Total nodes: {len(graph.nodes())}",
        "=" * 100,
    ]
    for idx, node in enumerate(graph.nodes()):
        lines.append(_format_cell_line(node, idx))
    text = "\n".join(lines) + "\n"
    Path(out_path).write_text(text, encoding="utf-8")
    return text


def audit_pre_pas(graph: Any) -> dict[str, Any]:
    fw_ops = graph.select(ntype=IRFwOperation)
    op_counts: Counter[str] = Counter()
    opaque_fw_ops: list[dict[str, Any]] = []
    dynamic_tensors: list[dict[str, Any]] = []
    mean_ce_bottlenecks: list[dict[str, Any]] = []

    for node in fw_ops:
        sig = str(node.signature)
        op_counts[sig] += 1
        is_dimop = hasattr(node, "anno")
        direct_tensor_ins = [
            i for i in node.inputs() if isinstance(i, (IRFullTensor, IRSubTensor))
        ]
        nested_outputs = IRCell.get_objects_from_complex(list(node.outputs()))
        tensor_outs = [
            o for o in nested_outputs if isinstance(o, (IRFullTensor, IRSubTensor))
        ]
        has_diff_out = any(bool(getattr(o, "requires_grad", False)) for o in tensor_outs)
        is_sample_dict_unpack = (
            sig in ("operator.getitem", "_operator.getitem")
            and not direct_tensor_ins
            and not has_diff_out
        )
        if (
            not is_dimop
            and tensor_outs
            and node.name != "multiref"
            and not is_sample_dict_unpack
        ):
            opaque_fw_ops.append(
                {
                    "cid": node.cid,
                    "signature": sig,
                    "comment": str(node.comment),
                }
            )
        nested_io = IRCell.get_objects_from_complex(
            list(node.inputs()) + list(node.outputs())
        )
        for t in nested_io:
            if _is_dynamic_tensor(t):
                ft = _as_full_tensor(t)
                dynamic_tensors.append(
                    {
                        "cid": node.cid,
                        "signature": sig,
                        "shape": list(ft.shape) if ft is not None else [],
                    }
                )
        if "cross_entropy" in sig:
            anno_str = str(getattr(node, "anno", ""))
            if "N^ C^" in anno_str or node.kwargs.get("reduction", "mean") == "mean":
                mean_ce_bottlenecks.append(
                    {"cid": node.cid, "signature": sig, "anno": anno_str}
                )

    params = graph.attributes()
    total_param_elems = 0
    for p in params:
        ft = _as_full_tensor(p)
        if ft is not None:
            prod = 1
            for d in ft.shape:
                prod *= int(d)
            total_param_elems += prod

    summary = {
        "num_fw_ops": len(fw_ops),
        "num_opaque_fw_ops": len(opaque_fw_ops),
        "num_dynamic_tensors": len(dynamic_tensors),
        "num_mean_ce_bottlenecks": len(mean_ce_bottlenecks),
        "num_parameters": len(params),
        "total_parameter_elements": total_param_elems,
        "yoco_cp_ops": {
            "sliding_window_attn": sum(
                c for k, c in op_counts.items() if "wrap_sliding_window_attn_func" in k
            ),
            "zigzag_allgather_attn": sum(
                c
                for k, c
                in op_counts.items()
                if "wrap_zigzag_allgather_attn_varlen_func" in k
            ),
            "maybe_shuffle": sum(
                c for k, c in op_counts.items() if k.endswith("wrap_maybe_shuffle")
            ),
            "maybe_unshuffle": sum(
                c for k, c in op_counts.items() if k.endswith("wrap_maybe_unshuffle")
            ),
        },
        "audit_passed": (
            len(opaque_fw_ops) == 0
            and len(dynamic_tensors) == 0
            and len(mean_ce_bottlenecks) == 0
        ),
    }
    return {
        "summary": summary,
        "op_histogram": dict(op_counts.most_common()),
        "opaque_fw_ops": opaque_fw_ops,
        "dynamic_tensors": dynamic_tensors,
        "mean_ce_bottlenecks": mean_ce_bottlenecks,
    }


def audit_post_pas(graph: Any) -> dict[str, Any]:
    adapters = graph.select(ntype=IRAdapter)
    prim_counts: Counter[str] = Counter()
    adapter_entries: list[dict[str, Any]] = []
    fw_adapters = 0
    bw_adapters = 0
    for ad in adapters:
        if ad.isfw():
            fw_adapters += 1
        else:
            bw_adapters += 1
        prims = [type(p).__name__ for p in ad.prims]
        for p in prims:
            prim_counts[p] += 1
        adapter_entries.append(
            {
                "cid": ad.cid,
                "isfw": ad.isfw(),
                "device": list(ad.device),
                "prims": prims,
            }
        )
    segments = [s for s in graph.nodes() if type(s).__name__ == "IRSegment"]
    fw_segments = [s for s in segments if s.isfw()]
    return {
        "summary": {
            "num_fw_segments": len(fw_segments),
            "num_post_pas_fw_ops": len(graph.select(ntype=IRFwOperation)),
            "num_adapters_total": len(adapters),
            "num_fw_adapters": fw_adapters,
            "num_bw_adapters": bw_adapters,
            "primitive_counts": dict(prim_counts),
        },
        "adapters": adapter_entries,
    }


def _verify_step_ast(tree: ast.Module) -> dict[str, Any]:
    module_names = set(dir(builtins))
    for statement in tree.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            module_names.update(
                alias.asname or alias.name.split(".")[0] for alias in statement.names
            )
        elif isinstance(statement, (ast.FunctionDef, ast.ClassDef)):
            module_names.add(statement.name)
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            module_names.update(
                node.id
                for node in ast.walk(statement)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            )
    undefined_by_fn: dict[str, list[str]] = {}
    mismatched_bw: list[str] = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name not in ("_train_step", "_infer_step"):
            continue
        local_names = {arg.arg for arg in fn.args.args}
        local_names.update(
            node.id
            for node in ast.walk(fn)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        )
        referenced = {
            node.id
            for node in ast.walk(fn)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        missing = sorted(referenced - local_names - module_names)
        if missing:
            undefined_by_fn[fn.name] = missing
        if fn.name == "_train_step":
            for call in ast.walk(fn):
                if isinstance(call, ast.Call) and ast.unparse(call.func).endswith(
                    "executor.backward"
                ):
                    if len(call.args[2].elts) != len(call.args[3].elts):
                        mismatched_bw.append(ast.unparse(call))
    return {
        "undefined_names": undefined_by_fn,
        "mismatched_backward_calls": mismatched_bw,
    }


def audit_codegen_dir(gen_dir: str | Path, expected_ranks: int) -> dict[str, Any]:
    gen_path = Path(gen_dir)
    files = sorted(
        [p for p in gen_path.rglob("gencode*.py") if "_parallel_modules" in p.parts],
        key=lambda p: int(p.stem.replace("gencode", "")),
    )
    if not files:
        files = sorted(
            gen_path.rglob("gencode*.py"),
            key=lambda p: int(p.stem.replace("gencode", "")),
        )

    per_file: list[dict[str, Any]] = []
    total_collectives: Counter[str] = Counter()
    all_steps_clean = True

    for fp in files:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        step_check = _verify_step_ast(tree)
        if step_check["undefined_names"] or step_check["mismatched_backward_calls"]:
            all_steps_clean = False

        col_counts: Counter[str] = Counter()
        cp_ops: Counter[str] = Counter()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = ""
                if isinstance(fn, ast.Attribute):
                    parts = [fn.attr]
                    cur = fn.value
                    while isinstance(cur, ast.Attribute):
                        parts.append(cur.attr)
                        cur = cur.value
                    if isinstance(cur, ast.Name):
                        parts.append(cur.id)
                    name = ".".join(reversed(parts))
                elif isinstance(fn, ast.Name):
                    name = fn.id
                if any(
                    k in name
                    for k in (
                        "all_reduce",
                        "all_gather",
                        "reduce_scatter",
                        "allreduce",
                        "allgather",
                        "reducescatter",
                        "all_to_all",
                        "send",
                        "recv",
                        "chunk",
                    )
                ):
                    short = name.replace("nnscaler.runtime.adapter.", "")
                    col_counts[short] += 1
                    total_collectives[short] += 1
                if any(
                    k in name
                    for k in (
                        "wrap_sliding_window_attn_func",
                        "wrap_zigzag_allgather_attn_varlen_func",
                        "wrap_maybe_shuffle",
                        "wrap_maybe_unshuffle",
                    )
                ):
                    cp_ops[name.rsplit(".", 1)[-1]] += 1

        per_file.append(
            {
                "file": fp.name,
                "lines": len(src.splitlines()),
                "ast_body_statements": len(tree.body),
                "collectives": dict(col_counts),
                "cp_ops": dict(cp_ops),
                "step_ast_check": step_check,
            }
        )

    return {
        "expected_ranks": expected_ranks,
        "found_gencode_files": len(files),
        "all_ranks_present": len(files) == expected_ranks and all_steps_clean,
        "all_steps_ast_clean": all_steps_clean,
        "total_collective_calls_across_ranks": dict(total_collectives),
        "files": per_file,
    }
