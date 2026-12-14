#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""
Rules:
1. `dict`/`list`/`tuple`/`slice` are the only supported container types for IRTensor.
   `DictValues`/`DictItems` will be converted to tuple to make it compatible with our system.
   TODO: Set is incompatible with our system, but it is really rare to put tensors in a set.
   The problem to support set is that hash of IRObject is different with the hash of original value.
   So set functions (add/discard/etc) can have different behavior.
   `DictKeys` has the same problem, so we don't support it either.
2. IRObjects created in functions should be the outputs. Never create new IRObjects as function inputs/kwargs.
3. `iter` is not compatible with our system, and should be avoided.
   That's because the values in the iterator have been exausted in tracer
4. Never nest IRObject, i.e. put another IRObject in IRObject.value
   (the only exception is wrapped graph inputs in `parser.py`).
5. You can return concrete value in function only when there is no IRObjects in function args/kwargs.
6. When the tensor shape is unknown, you can annotate with `?`. In this case, the tensor will never be partitioned.
7. When a function returns multiple tensors, you should return them as tuple/list,
   and annotate them correctly.
8. When a function is annotated with no-output (the right side of `->` of annotation is empty),
   If you don't use its output in source code, this function will be removed in tracer
   But if you use its output in source code, KeyError will be trigger in parser.
   So it is a bad idea to annotate a function with no-output.
9. A function is also called to create the sub-ops of a partition (see `IRDimops.new`),
   with shards as inputs and the arguments rewritten for them.
   The dims of a shard share the tracks of the full tensor,
   so a track (including its `sym_expr`) describes the full dim, not a partitioned dim of the shard.
   Use `SymExpr.dim` and `_SymLen.of_dim` for the expression of an input dim,
   which take a partitioned dim as unknown.
   The outputs of a sub-op are replaced by the shards of the outputs,
   so the tracks set on its outputs are dropped,
   and only its annotation is kept, which must match the shapes of the shards.
10. Never return an input non-tensor `IRObject` as an op's output (e.g. in `IRPyFunc.outputs`).
    Unlike `IRTensor` outputs (which `parser.py` replaces with a fresh frame tensor while copying `dim_tracks`),
    a non-tensor `IRObject` output is kept as-is and renamed in place (`x.name = node.name`),
    so returning an input `IRObject` puts the same object/tid in both inputs and outputs and breaks SSA.
    Always create a new `IRObject`, passing `value_track=src.value_track` when the track should be preserved.
11. Difference between a number (e.g. `4`) and `?` on an output dim in `OpAnno`:
    - A number declares a constant dim (`deps = []`) unless the op explicitly attaches a track/deps
      via `_set_output_dim_tracks` or `creation_function_set_dim_tracks` (e.g. `Zeros`/`Eye`/`NewTensor`).
      Without an explicit track/deps, annotating a dynamic dim with its traced number turns it constant.
    - `?` marks the dim as unknown (never partitionable, `infer_shape` returns `None`),
      and `ValueTracker` automatically marks it dynamic depending on all dynamic inputs
      (unless the op already attached an explicit track/deps).
12. Only reuse an input's `ValueTrack` or `IRTensor` (whose `dim_tracks` `parser.py` copies to the output)
    when the runtime selection is fixed at trace time.
    If a dynamic argument decides which element or dim is selected (e.g. `Size` with a dynamic `dim`,
    or `GetItem` with a dynamic `index`), cut the track link:
    create a fresh derived `ValueTrack` / `_derived_object` for non-tensor outputs,
    and return `IRObject.missing` for tensor outputs so `parser.py` fills the frame tensor
    and `ValueTracker` marks it dynamic conservatively.
    For `IRDimops` decorated with `@_ignore_anno_if_dynamic`, the decorator rebuilds the op with `? -> ?`
    and drops any manually attached output tracks automatically.
"""

from typing import Any, Callable, List, Optional, Tuple, Dict, Union, Iterable
import functools
import inspect
import string
import copy
import torch
import operator
import numpy as np
import math
import logging
from collections.abc import Iterable

from nnscaler.ir.cten import IRTensor, IRObject, IR, ValueTrack, SymExpr
from nnscaler.ir.tensor import IRSubTensor, IRFullTensor
from nnscaler.graph.function.pyfunc import IRPyFunc
from nnscaler.ir.operator import IRFwOperation
from nnscaler.graph.function.dimops import DimopSplit, ShapeAnno, OpAnno, IRDimops, TransformRule
from nnscaler.graph.function.conv import IRPad, IRConv3D
from nnscaler.graph.function.anchor import IRGraphAnchor
from nnscaler.utils import first_or

_logger = logging.getLogger(__name__)


# If the type is IROject, then value should be type of int, Tuple[int], List[int]
# If the type is Tuple[IROject] or List[IRObject], then the value of each element should be type of int
_VariadicInt = Union[int, Tuple[int, ...], List[int], IRObject, Tuple[IRObject, ...], List[IRObject]]

def extract_variadic(v: _VariadicInt) -> Tuple[List[int], List[bool]]:
    if isinstance(v, int):
        if isinstance(v, bool):
            raise ValueError("Unsupported type: bool")
        return [v], [False]
    elif isinstance(v, IRObject):
        r = extract_variadic(v.value)
        return r[0], [True] * len(r[0]) # because all elements are from IRObject
    elif isinstance(v, (tuple, list)):
        r = [extract_variadic(e) for e in v]
        if any(len(x[0]) != 1 for x in r):
            raise ValueError("tuple/list can't be nested")
        return [x[0][0] for x in r], [x[1][0] for x in r]
    else:
        raise ValueError(f"Unsupported type: {type(v)}")


def is_list_or_tuple(v: Any) -> bool:
    return isinstance(v, (list, tuple)) or (
        isinstance(v, IRObject) and isinstance(v.value, (list, tuple))
    )


# TODO: this function should rewrite with pytree
def any_ir_object_satisfy(obj: Union[Any, IRObject], condition: Callable[[IRObject], bool]) -> bool:
    """
    recursive on obj.value / dict / list / tuple / slice with a function returned bool,
    if any IRObject hit the condition, return True, or return false.
    """
    if isinstance(obj, dict):
        return any(any_ir_object_satisfy(v, condition) for v in obj.values())
    elif isinstance(obj, (list, tuple)):
        return any(any_ir_object_satisfy(v, condition) for v in obj)
    elif isinstance(obj, slice):
        return any(any_ir_object_satisfy(v, condition) for v in (obj.start, obj.stop, obj.step))
    elif isinstance(obj, IRObject):
        if condition(obj):
            return True
        elif obj.value is not None:
            return any_ir_object_satisfy(obj.value, condition)
        else:
            return False
    else:
        return False


def ir_object_contains_dynamic(obj: IRObject):
    return any_ir_object_satisfy(obj, lambda a: not a.is_constant)


def _ignore_anno_if_dynamic(*param_names: str, freeze_only: bool = False):
    """Decorator: disable partitioning when any named dim/structure argument is dynamic.
    In operation implementations, you can safely ignore the case when param_names are dynamic,
    as the decorator will handle it by either freezing the annotation or replacing it with '? -> ?'.

    When `freeze_only` is False (default), replaces the annotation with `? -> ?`:
    for ops whose output shape depends on the traced argument (e.g. `torch.amax(x, dim=n)`),
    merely freezing dims (`a^ b^ c^ -> a^ c^`) would let `ValueTracker` equate output dims
    with the traced `dim`, so `?` is needed to track outputs conservatively as dynamic.
    When `freeze_only` is True (see `_freeze_anno_if_dynamic`), for shape-preserving single-input ops
    (e.g. `Flip`, `CumProd`, `Sort`, `CumMax`, `Softmax`, `LogSoftmax`, `CumSum`, `Roll`),
    replaces the annotation with all dims frozen (`a^ b^ c^ -> a^ b^ c^`),
    preventing partitioning while keeping the exact input-output dim equality.
    """
    def decorator(fn: Callable):
        sig = inspect.signature(fn)
        var_kw_name = first_or(
            (pname for pname, p in sig.parameters.items() if p.kind == inspect.Parameter.VAR_KEYWORD),
            None,
        )

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            var_kw = bound.arguments.get(var_kw_name, {}) if var_kw_name is not None else {}
            dyn_param = None
            for name in param_names:
                val = bound.arguments[name] if name in bound.arguments else var_kw.get(name)
                if _dynamic_arg_objects(val):
                    dyn_param = (name, val)
                    break
            op = fn(*args, **kwargs)
            if dyn_param is not None and isinstance(op, IRDimops) and not all(o.ignore for o in op.anno.outputs()):
                name, val = dyn_param
                _logger.warning(
                    f'{op.signature or fn.__name__} is not partitioned, '
                    f'as its argument deciding the dims is dynamic: {name}={val}'
                )
                if freeze_only:
                    assert len(op.inputs()) == 1 and isinstance(op.input(0), IRTensor)
                    edim = [s + '^' for s in ShapeAnno.create_shape_str(op.input(0).shape)]
                    anno = OpAnno.create_op_str([edim], [edim] * len(op.outputs()))
                else:
                    anno = OpAnno.create_op_str([['?']] * len(op.inputs()), [['?']] * len(op.outputs()))
                return IRDimops(
                    fn, op.name, op.signature, [anno], op.inputs(),
                    constant_foldable=op.constant_foldable,
                    data_dependent_shape=op.data_dependent_shape,
                    **op.kwargs,
                )
            return op

        return wrapper

    return decorator


def _freeze_anno_if_dynamic(*param_names: str):
    """Decorator for shape-preserving ops: freeze all dims (`a^ b^ -> a^ b^`) when a dim argument is dynamic."""
    return _ignore_anno_if_dynamic(*param_names, freeze_only=True)


def _plain_op(name: str, signature: str, inputs: List[Any], **kwargs) -> IRFwOperation:
    """Create a plain IRFwOperation (without dimops annotation, tracked conservatively)
    for arguments that the annotation does not cover.
    """
    return IRFwOperation(name, signature, inputs, 1, **kwargs)


def _set_output_dim_tracks(op: IRDimops, out_shape: List[int], tracks: Dict[int, Optional[ValueTrack]], idx: int = 0) -> IRDimops:
    """Attach explicit `ValueTrack`s to selected dims of `op`'s `idx`-th output tensor.

    Used when the annotation alone does not capture a dim's exact track or expression:
    - dynamic dims annotated as '?' (e.g. `NewTensor`, `Conv`, `Topk`, `Split`, `Unfold`),
    - dims directly bound to an `IRObject` size argument (e.g. `Eye`, `OneHot`, `_reshape_op`),
    - derived dims carrying a `sym_expr` (e.g. merged/split dims in `_reshape_op`).
    The tracks are placed on a placeholder `IRFullTensor` and merged onto the real frame tensor by the parser.
    Dims mapped to None or omitted are left to `ValueTracker` to infer from the annotation.
    """
    tracks = {dim: vt for dim, vt in tracks.items() if vt is not None}
    if tracks:
        output = IRFullTensor(tuple(out_shape))
        for dim, vt in tracks.items():
            output.set_dim_track(dim, vt)
        op.set_output(idx, output)
    return op


def Identity(tensor: IRObject, signature = None):
    signature = 'nnscaler.runtime.function.identity'
    if isinstance(tensor, IRTensor):
        eshape = ShapeAnno.create_shape_str(tensor.shape)
        anno = OpAnno.create_op_str([eshape], [eshape])
        return IRDimops(Identity, 'identity', signature, [anno], [tensor])
    else:
        return IRDimops(Identity, 'identity', signature, ['? -> ?'], [tensor])


def Ifexpr(cond: Any, true_value: Any, false_value: Any, signature = None) -> IRPyFunc:
    """nnscaler.runtime.function.ifexpr(cond, true_value, false_value).

    Mainly used for `self.training`, which is assumed fixed during a run;
    dynamic branching is not supported and all inputs are expected to take the same branch.
    Therefore:
    - When the selected branch is an IRTensor, pass it through directly:
      the parser replaces the output with a fresh frame tensor while preserving its dim_tracks.
    - Otherwise, unwrap the selected value into a non-constant IRObject (to prevent constant folding)
      without adding `cond` or the unselected branch to `deps`;
      if the selected value itself is a dynamic IRObject, preserve its value_track.
    """
    signature = 'nnscaler.runtime.function.ifexpr'
    cond_val = cond.value if isinstance(cond, IRObject) else cond
    result = true_value if cond_val else false_value
    if isinstance(result, IRTensor):
        out = result
    elif IR.contains_object(result, lambda o: isinstance(o, IRTensor)):
        # Container holding tensors: let parser fill the frame tensor(s) instead of nesting them in an IRObject.
        out = IRObject.missing
    elif isinstance(result, IRObject) and not result.is_constant:
        out = IRObject(name='ifexpr', value=_unwrap_value(result), is_constant=False, value_track=result.value_track)
    else:
        out = IRObject(name='ifexpr', value=_unwrap_value(result), is_constant=False)

    return IRPyFunc(signature, inputs=[cond, true_value, false_value], outputs=[out])


def FoldConstant(value: Any, signature = None):
    if any_ir_object_satisfy(value, lambda x: isinstance(x, IRTensor)):
        raise ValueError("FoldConstant doesn't support IRTensor")

    # always return a constant
    # no node will be created
    return IR.try_unwrap(value)


def MultiRef(tensor: IRTensor, times: int, signature = None):
    """
    nnscaler.runtime.function.multiref(itensor: torch.Tensor, times: int) -> Tuple[torch.Tensor]
    """
    signature = 'nnscaler.runtime.function.multiref'
    assert isinstance(tensor, IRTensor), "require all inputs to be IRSubTensor"
    times_val = _unwrap_value(times)
    assert isinstance(times_val, int), "require int for second input"
    anno = '* -> ' + ', '.join('*' for _ in range(times_val))
    node = IRDimops(MultiRef, 'multiref', signature, [anno], [tensor], times=times)
    return node


def Accum(*inputs, signature = None):
    """
    tensor = nnscaler.runtime.function.accum(tensors)
    """
    assert all(isinstance(t, IRTensor) for t in inputs)
    signature = 'nnscaler.runtime.function.accum'
    iannos = [ShapeAnno.create_shape_str(t.shape) for t in inputs]
    oannos = [copy.copy(iannos[0])]
    anno = OpAnno.create_op_str(iannos, oannos)
    return IRDimops(Cat, 'accum', signature, [anno], inputs)


def Dot(input, tensor, *, out=None, signature = None):
    """
    torch.dot(input, tensor, *, out=None) -> Tensor
    """
    assert out is None
    signature = 'torch.dot'
    annos = ['k+, k+ -> 1',]
    return IRDimops(Dot, 'dot', signature, annos, [input, tensor])


def Linear(input, weight, bias=None, signature = None):
    signature = 'torch.nn.functional.linear'
    assert isinstance(input, IRTensor) and isinstance(weight, IRTensor)
    if bias is None:
        annos = ['* k+, n k+ -> * n']
        return IRDimops(Linear, 'linear', signature, annos, [input, weight], bias=None)
    else:
        assert isinstance(bias, IRTensor)
        annos = ['* k^, n k^, n -> * n']
        return IRDimops(Linear, 'linear', signature, annos, [input, weight, bias])


def BatchLinear(input, mat2, *, out=None, signature = None):
    assert out is None
    annos = ['b m k+, b k+ n -> b m n']
    return IRDimops(BatchLinear, 'bmm', signature, annos, [input, mat2])


def BMMAdd(input, batch1, batch2, *, beta=1, alpha=1, out=None, signature = None):
    """
    torch.baddbmm(input, batch1, batch2, *, beta=1, alpha=1, out=None)
    """
    assert out is None
    in_dims = ['b', 'm', 'n']
    assert len(input.shape) == 3
    for i, size in enumerate(input.shape):
        if size == 1:
            in_dims[i] = '1'
    in_anno = ' '.join(in_dims)
    anno = f'{in_anno}, b m k^, b k^ n -> b m n'
    return IRDimops(BMMAdd, 'baddbmm', signature, [anno], [input, batch1, batch2], alpha=alpha, beta=beta)


def _parse_einsum_subscripts(spec: str) -> List[str]:
    tokens: List[str] = []
    i = 0
    s = spec.replace(' ', '')
    while i < len(s):
        if s[i:i+3] == '...':
            tokens.append('...')
            i += 3
        elif s[i].isalpha():
            tokens.append(s[i])
            i += 1
        else:
            raise ValueError(f"Unsupported einsum subscript character {s[i]!r} in {spec!r}")
    return tokens


def CubeEinSum(*operands, equation=None, signature = None):
    equation_val = _unwrap_value(equation)
    assert isinstance(equation_val, str)
    signature = 'nnscaler.runtime.function.einsum'
    has_arrow = '->' in equation_val
    if has_arrow:
        lhs_raw, rhs_raw = equation_val.split('->')
        assert ',' not in rhs_raw
    else:
        lhs_raw, rhs_raw = equation_val, None

    lhs_specs = lhs_raw.split(',')
    assert len(lhs_specs) == len(operands), (
        f"Einsum operand count mismatch: equation {equation_val!r} expects {len(lhs_specs)}, got {len(operands)}"
    )

    is_legacy_space_ident = (
        has_arrow
        and '...' not in equation_val
        and all(len(spec.split()) == len(op.shape) for spec, op in zip(lhs_specs, operands))
        and any(len(tok) > 1 for part in (lhs_raw, rhs_raw) for spec in part.split(',') for tok in spec.split())
    )
    if is_legacy_space_ident:
        in_tokens = [spec.split() for spec in lhs_specs]
        out_tokens = rhs_raw.split()
    else:
        in_tokens = [_parse_einsum_subscripts(spec) for spec in lhs_specs]
        if rhs_raw is None:
            from collections import Counter
            letter_counts = Counter(t for toks in in_tokens for t in toks if t != '...')
            has_ellipsis = any('...' in toks for toks in in_tokens)
            out_tokens = (['...'] if has_ellipsis else []) + sorted(ch for ch, cnt in letter_counts.items() if cnt == 1)
        else:
            out_tokens = _parse_einsum_subscripts(rhs_raw)

        if any('...' in toks for toks in in_tokens) or '...' in out_tokens:
            used_idents = {t for toks in in_tokens + [out_tokens] for t in toks if t != '...'}
            ell_ndims = [
                len(op.shape) - len([t for t in toks if t != '...']) if '...' in toks else 0
                for op, toks in zip(operands, in_tokens)
            ]
            if any(n < 0 for n in ell_ndims):
                raise ValueError(f"Einsum ellipsis rank mismatch for {equation_val!r} with operands {operands}")
            max_ell = max(ell_ndims, default=0)
            gen = (ident for ident in ShapeAnno.default_ident_iterator() if ident not in used_idents)
            ell_labels = [next(gen) for _ in range(max_ell)]

            ell_slots: List[Optional[Tuple[int, int]]] = []
            for toks, n_ell in zip(in_tokens, ell_ndims):
                if '...' in toks:
                    ell_slots.append((toks.index('...'), n_ell))
                else:
                    ell_slots.append(None)

            per_op_ell_annos: List[List[str]] = [[] for _ in operands]
            out_ell_anno: List[str] = []
            for d in range(max_ell):
                active = []
                for idx, slot in enumerate(ell_slots):
                    if slot is None:
                        continue
                    op_start, n_ell = slot
                    ofst = max_ell - n_ell
                    if d >= ofst:
                        op_dim = op_start + (d - ofst)
                        active.append((idx, op_dim, operands[idx].shape[op_dim], operands[idx].dim_tracks[op_dim]))
                base_lbl = ell_labels[d]
                non_ones = [ln for _, _, ln, _ in active if ln != 1]
                if non_ones and any(ln != non_ones[0] for ln in non_ones):
                    raise ValueError(f"Cannot broadcast einsum ellipsis dims in {equation_val!r}: {operands}")
                all_equal = len({ln for _, _, ln, _ in active}) <= 1
                dyn_entries = [(idx, op_dim, trk) for idx, op_dim, _, trk in active if not trk.is_constant]
                if all_equal and (not active or active[0][2] != 1 or not dyn_entries):
                    out_ell_anno.append(base_lbl)
                    for idx, _, _, _ in active:
                        per_op_ell_annos[idx].append(base_lbl)
                elif all_equal and active[0][2] == 1 and dyn_entries:
                    dyn_vids = {trk.value_id for _, _, trk in dyn_entries}
                    if len(dyn_vids) == 1:
                        out_ell_anno.append(base_lbl)
                        dyn_idx_set = {idx for idx, _, _ in dyn_entries}
                        for idx, _, _, _ in active:
                            per_op_ell_annos[idx].append(base_lbl if idx in dyn_idx_set else '1')
                    else:
                        out_ell_anno.append('?')
                        for idx, _, _, _ in active:
                            per_op_ell_annos[idx].append('1')
                else:
                    has_dyn_one = any(ln == 1 and not trk.is_constant for _, _, ln, trk in active)
                    b_lbl = base_lbl + '^' if has_dyn_one else base_lbl
                    out_ell_anno.append(b_lbl)
                    for idx, _, ln, _ in active:
                        per_op_ell_annos[idx].append('1' if ln == 1 else b_lbl)

            expanded_in: List[List[str]] = []
            for idx, toks in enumerate(in_tokens):
                if '...' in toks:
                    pos = toks.index('...')
                    expanded_in.append(toks[:pos] + per_op_ell_annos[idx] + toks[pos+1:])
                else:
                    expanded_in.append(toks)
            in_tokens = expanded_in
            if '...' in out_tokens:
                pos = out_tokens.index('...')
                out_tokens = out_tokens[:pos] + out_ell_anno + out_tokens[pos+1:]

    repeated_in_single_op = {
        tok.rstrip('^+')
        for toks in in_tokens
        for tok in toks
        if tok not in ('1', '?') and sum(1 for t in toks if t.rstrip('^+') == tok.rstrip('+^')) > 1
    }
    ident_occurrences: Dict[str, List[Tuple[int, int]]] = {}
    for op_idx, (op, toks) in enumerate(zip(operands, in_tokens)):
        if len(toks) == len(op.shape):
            for dim_idx, tok in enumerate(toks):
                base = tok.rstrip('^+')
                if base not in ('1', '?') and not base.isdecimal():
                    ident_occurrences.setdefault(base, []).append((op_idx, dim_idx))

    frozen_broadcast_idents = set(repeated_in_single_op)
    for base, occs in ident_occurrences.items():
        lengths = [operands[oi].shape[di] for oi, di in occs]
        if len(set(lengths)) > 1:
            non_ones = [ln for ln in lengths if ln != 1]
            if len(set(non_ones)) > 1:
                raise ValueError(f"Incompatible einsum dimension lengths for {base!r}: {lengths}")
            has_dyn_one = any(
                operands[oi].shape[di] == 1 and not operands[oi].dim_tracks[di].is_constant
                for oi, di in occs
            )
            if has_dyn_one:
                frozen_broadcast_idents.add(base)
            for oi, di in occs:
                if operands[oi].shape[di] == 1:
                    in_tokens[oi][di] = '1'

    out_base_idents = {t.rstrip('^+') for t in out_tokens}
    final_in_annos: List[List[str]] = []
    for toks in in_tokens:
        cur: List[str] = []
        for tok in toks:
            if tok in ('1', '?') or tok.endswith(('^', '+')) or tok.isdecimal():
                cur.append(tok)
            elif tok in frozen_broadcast_idents:
                cur.append(tok + '^')
            elif tok not in out_base_idents:
                cur.append(tok + '+')
            else:
                cur.append(tok)
        final_in_annos.append(cur)

    final_out_anno: List[str] = []
    for tok in out_tokens:
        base = tok.rstrip('^+')
        if base in frozen_broadcast_idents and not tok.endswith('^') and tok not in ('1', '?'):
            final_out_anno.append(base + '^')
        else:
            final_out_anno.append(tok)
    if not final_out_anno:
        final_out_anno = ['1']

    anno = OpAnno.create_op_str(final_in_annos, [final_out_anno])
    return IRDimops(CubeEinSum, 'einsum', signature, [anno], operands, equation=equation)


def EinSum(equation: str, *operands, signature = None):
    return CubeEinSum(*operands, equation=equation, signature=signature)


def _broadcast_prefix_dims(
    tensors: List[IRTensor],
    prefix_ndims: List[int],
    iterator: Iterable[str],
) -> Tuple[List[List[str]], List[str]]:
    """Annotate broadcasted leading batch dimensions across `tensors` using `iterator`."""
    max_ndim = max(prefix_ndims, default=0)
    if max_ndim == 0:
        return [[] for _ in tensors], []
    base_labels = [next(iterator) for _ in range(max_ndim)]
    ins_ofst = [max_ndim - nd for nd in prefix_ndims]
    ins_anno = [base_labels[-nd:] if nd > 0 else [] for nd in prefix_ndims]
    ins_shape = [[1] * ins_ofst[idx] + list(t.shape[:nd]) for idx, (t, nd) in enumerate(zip(tensors, prefix_ndims))]
    out_anno: List[str] = []
    for dim in range(max_ndim):
        dim_annos = [None if dim - ins_ofst[idx] < 0 else anno[dim - ins_ofst[idx]] for idx, anno in enumerate(ins_anno)]
        base_lbl = base_labels[dim]
        dyn_idxs = [
            idx for idx, anno in enumerate(dim_annos)
            if anno is not None and not tensors[idx].dim_tracks[dim - ins_ofst[idx]].is_constant
        ]
        dyn_vids = {tensors[idx].dim_tracks[dim - ins_ofst[idx]].value_id for idx in dyn_idxs}
        all_same = all(s[dim] == ins_shape[0][dim] for s in ins_shape)
        if all_same and ins_shape[0][dim] == 1 and dyn_idxs:
            for idx, anno in enumerate(dim_annos):
                if anno is not None and idx not in dyn_idxs:
                    ins_anno[idx][dim - ins_ofst[idx]] = '1'
            if len(dyn_vids) == 1:
                out_anno.append(base_lbl)
            else:
                for idx in dyn_idxs:
                    ins_anno[idx][dim - ins_ofst[idx]] = '1'
                out_anno.append('?')
        elif all_same:
            out_anno.append(base_lbl)
        else:
            not_one_shape = [s[dim] for s in ins_shape if s[dim] != 1]
            if len(not_one_shape) > 0 and not all(s == not_one_shape[0] for s in not_one_shape):
                raise ValueError(f"cannot broadcast batch dimensions for tensors: {tensors}")
            has_dyn_one = any(
                anno is not None and ins_shape[idx][dim] == 1
                and not tensors[idx].dim_tracks[dim - ins_ofst[idx]].is_constant
                for idx, anno in enumerate(dim_annos)
            )
            b_lbl = base_lbl + '^' if has_dyn_one else base_lbl
            out_anno.append(b_lbl)
            for idx, anno in enumerate(dim_annos):
                if anno is None:
                    continue
                if ins_shape[idx][dim] == 1:
                    ins_anno[idx][dim - ins_ofst[idx]] = '1'
                elif has_dyn_one:
                    ins_anno[idx][dim - ins_ofst[idx]] = b_lbl
    return ins_anno, out_anno


def Matmul(input, other, *, out=None, signature=None):
    """
    torch.matmul
    _operator.matmul
    """
    signature = 'torch.matmul'
    assert out is None
    if len(input.shape) >= 2 and len(other.shape) >= 2 and (len(input.shape) > 2 or len(other.shape) > 2):
        gener = ShapeAnno.default_ident_iterator()
        m_id, k_id, n_id = next(gener), next(gener), next(gener)
        (b_lhs, b_rhs), b_out = _broadcast_prefix_dims(
            [input, other], [len(input.shape) - 2, len(other.shape) - 2], gener
        )
        anno = OpAnno.create_op_str(
            [b_lhs + [m_id, f'{k_id}+'], b_rhs + [f'{k_id}+', n_id]],
            [b_out + [m_id, n_id]],
        )
        return IRDimops(Matmul, 'matmul', signature, [anno], [input, other])
    annos = [
        'k+, k+ -> 1',
        'm k+, k+ n -> m n',
        'k+, k+ n -> n',
        'm k+, k+ -> m',
        'k+, * k+ n -> * n',
        '* m k+, k+ -> * m',
        '* m k+, k+ n -> * m n',
        'm k+, * k+ n -> * m n',
        '* m k+, * k+ n -> * m n',
    ]
    return IRDimops(Matmul, 'matmul', signature, annos, [input, other])


# =============================================== creators ==========================================

def _get_creator_anno_rules(size: Tuple[int], partitionable: bool) -> str:
    """
    Create annotation and transformation rules for creator
    """
    if len(size) == 0:
        return ' -> 1', []
    eshape = [str(dimlen) + ('' if partitionable else '^') for dimlen in size]
    anno = OpAnno.create_op_str([], [eshape])
    rules = []
    if partitionable:
        for dim in range(len(size)):
            def creator_modifier(kwargs: Dict, idx, dim, num: int, subnode_idx: int) -> Dict:
                kwargs = dict(**kwargs)
                size = list(kwargs['size'])
                size[dim] = size[dim] // num
                kwargs['size'] = tuple(size)
                return kwargs
            rules.append(TransformRule([], [DimopSplit.D(dim)], creator_modifier))
    return anno, rules


def CubeArange(start: Union[int, IRObject], end: Union[int, IRObject], step: Union[int, IRObject],
               dtype=None, requires_grad=False, signature=None):
    dtype_val = _unwrap_value(dtype)
    if dtype_val is None:
        if any(isinstance(_unwrap_value(s), float) for s in (start, end, step)) or \
                any(s.dtype in [torch.float32, torch.float, torch.float64, torch.double, torch.float16, torch.bfloat16] for s in (start, end, step) if isinstance(s, IRTensor)):
            dtype = torch.get_default_dtype()
            dtype_val = dtype
        else:
            dtype = torch.int64
            dtype_val = dtype
    assert isinstance(dtype_val, torch.dtype), f"only supports torch.dtype but got {dtype}"
    signature = 'nnscaler.runtime.function.arange'
    kwargs = {'start': start, 'end': end, 'step': step,
              'dtype': dtype, 'requires_grad': requires_grad}
    start_val = start.value if isinstance(start, IRObject) else start
    end_val = end.value if isinstance(end, IRObject) else end
    step_val = step.value if isinstance(step, IRObject) else step
    size = (math.ceil((end_val-start_val)/step_val),)
    anno, rules = _get_creator_anno_rules(
        tuple(dim.value if isinstance(dim, IRObject) else dim for dim in size), False)

    # Output will be replaced in Parser,
    # Here we just pass the value tracks out
    output = IRFullTensor(size)
    if not isinstance(start, IRObject) and start == 0 \
        and not isinstance(step, IRObject) and step == 1 \
        and isinstance(end, IRObject):
        # a special case for arange(0, end), which is very common in practice
        # we can directly use end's value track
        output.dim_tracks = [end.value_track]
    else:
        output.dim_tracks = [ValueTrack.new([start, end, step])]
    ret = IRDimops(CubeArange, 'arange', signature, [anno], [], rules, **kwargs)
    ret.set_output(0, output)
    return ret


def Arange(*args, start=None, end=None, step=None, out=None, dtype=None, layout=None,
           device=None, requires_grad=False, signature=None):
    """
    torch.arange(start=0, end, step=1, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False) → Tensor
    """
    assert _unwrap_value(layout) in (None, torch.strided)
    if len(args) == 0:
        if end is None:
            # torch.arange() is invalid
            raise ValueError("torch.arange() requires end to be set")
        if start is None and step is not None:
            # torch.arange(end=end, step=step) is invalid
            raise ValueError("start should be set when step is provided")
        resolved_start, resolved_end, resolved_step = \
            (0 if start is None else start), end, (1 if step is None else step)
    elif len(args) == 1:
        if start is not None:
            # torch.arange(number, start=start) is invalid
            # torch.arange(number, start=start, end=end) is invalid
            # torch.arange(number, start=start, step=step) is invalid
            # torch.arange(number, start=start, end=end, step=step) is invalid
            raise ValueError("start should not be set when only one argument is provided")
        if end is None and step is not None:
            # torch.arange(number, step=step) is invalid
            raise ValueError("end should be set when step is provided")
        if end is None:
            # case 1: torch.arange(number)  # number is end
            resolved_start, resolved_end, resolved_step = 0, args[0], 1
        else:
            # case 2: torch.arange(number, end=end)  # number is start
            # or torch.arange(number, end=end, step=step)  # number is start
            resolved_start, resolved_end, resolved_step = args[0], end, (1 if step is None else step)
    elif len(args) == 2:
        if start is not None or end is not None:
            raise ValueError("start, end should not be set when two arguments are provided")
        resolved_start, resolved_end, resolved_step = args[0], args[1], (1 if step is None else step)
    elif len(args) == 3:
        resolved_start, resolved_end, resolved_step = args
        if start is not None or end is not None or step is not None:
            raise ValueError("start, end, step should not be set when three arguments are provided")
    else:
        raise ValueError(f'Invalid number {len(args)} of args in Arange.')
    return CubeArange(resolved_start, resolved_end, resolved_step, dtype, requires_grad=requires_grad)


def CubeLinspace(start: Union[int, IRObject], end: Union[int, IRObject], steps: Union[int, IRObject],
                 dtype=None, requires_grad=False, signature=None):
    dtype_val = _unwrap_value(dtype)
    if dtype_val is None:
        dtype = torch.get_default_dtype()
        dtype_val = dtype
    assert isinstance(dtype_val, torch.dtype), f"only supports torch.dtype but got {dtype}"
    signature = 'nnscaler.runtime.function.linspace'
    kwargs = {'start': start, 'end': end, 'steps': steps,
              'dtype': dtype, 'requires_grad': requires_grad}
    steps_val = steps.value if isinstance(steps, IRObject) else steps
    anno, rules = _get_creator_anno_rules((steps_val,), False)
    dimop = IRDimops(CubeLinspace, 'linspace', signature, [anno], [], rules, **kwargs)
    if isinstance(steps, IRObject):
        # the output length is `steps`, same as CubeArange with an IRObject end
        _set_output_dim_tracks(dimop, [steps_val], {0: steps.value_track})
    dimop.output(0).parent.dtype = dtype_val
    return dimop


def Linspace(start, end, steps, *, out=None, dtype=None,
             layout=None, device=None, requires_grad=False, signature=None):
    """
    torch.linspace(start, end, steps, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False) → Tensor
    """
    assert _unwrap_value(layout) in (None, torch.strided)
    return CubeLinspace(start, end, steps, dtype, requires_grad=requires_grad)


def creation_function_args_check(op_name, *, generator=None, dtype=None, layout=None, device=None, memory_format=None):
    generator_val = _unwrap_value(generator)
    dtype_val = _unwrap_value(dtype)
    layout_val = _unwrap_value(layout)
    memory_format_val = _unwrap_value(memory_format)
    device_val = _unwrap_value(device)
    if generator_val is not None:
        raise ValueError(f"not support non-default generator for {op_name}")
    if dtype_val is not None and not isinstance(dtype_val, torch.dtype):
        raise ValueError(f"only supports torch.dtype for {op_name} but got {dtype}")
    if layout_val not in (None, torch.strided):
        raise ValueError(f"not support non-default layout for {op_name}")
    if memory_format_val is not None:
        raise ValueError(f"not support non-default memory_format for {op_name}")
    if device_val is not None:
        _logger.warning(f"not support manual device in {op_name}, the device will be ignored")


def creation_function_size_check(op_name, size, *arg_size) -> Tuple[Union[int, IRObject]]:
    size_val = _unwrap_value(size)
    if isinstance(size_val, int):
        size = (size, *arg_size)
    elif isinstance(size_val, (tuple, list)):
        if len(arg_size) > 0:
            raise ValueError(f"get illegal input size={size}, arg_size={arg_size} in {op_name}")
    else:
        raise ValueError(f"get unknown input type size={size} in {op_name}")
    return size


def creation_function_dim_track(resolved_size: Union[IRObject, tuple[Union[int, IRObject]]]) -> list[ValueTrack]:
    if isinstance(resolved_size, IRObject):
        assert isinstance(resolved_size.value, (tuple, list))
        if len(resolved_size.value) == 0:
            # Scalar tensor is represented as shape (1,) in IRFullTensor.
            return [ValueTrack.new([resolved_size])]
        return [ValueTrack.new([resolved_size]) for _ in resolved_size.value]

    if len(resolved_size) == 0:
        # Scalar tensor is represented as shape (1,) in IRFullTensor.
        return [ValueTrack.new([])]
    dim_tracks = []
    for dim in resolved_size:
        if isinstance(dim, IRObject):
            # The dim has exactly the length of the size entry, so it shares the track (see `_same_length`).
            # Otherwise a following `view(b, s, ...)` cannot tell the dim is b and freezes it.
            dim_tracks.append(dim.value_track)
        else:
            # no dim dependency when dim is not IRObject
            dim_tracks.append(ValueTrack.new([]))
    return dim_tracks


def creation_function_set_dim_tracks(op: IRDimops, resolved_size: Union[IRObject, tuple[Union[int, IRObject]]]) -> IRDimops:
    # Output will be replaced in Parser,
    # Here we just pass the value tracks out
    output = IRFullTensor(_unwrap_value(resolved_size))
    output.dim_tracks = creation_function_dim_track(resolved_size)
    op.set_output(0, output)
    return op


def Empty(size, *arg_size, out=None, dtype=None, layout=None, device=None, requires_grad=False,
          pin_memory=False, memory_format=None, signature=None):
    """
    torch.empty(*size, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False, pin_memory=False,
                memory_format=torch.contiguous_format) → Tensor
    """
    dtype = dtype if dtype is not None else torch.get_default_dtype()
    creation_function_args_check('torch.empty', dtype=dtype, layout=layout, device=device, memory_format=memory_format)

    # using nnscaler runtime function is because we need set device on the correct device during runtime
    signature = 'nnscaler.runtime.function.empty'
    size = creation_function_size_check('torch.empty', size, *arg_size)
    kwargs = {'size': size, 'requires_grad': requires_grad,
              'dtype': dtype, 'pin_memory': pin_memory}
    anno, rules = _get_creator_anno_rules(_unwrap_value(size), True)
    return creation_function_set_dim_tracks(
        IRDimops(Empty, 'empty', signature, [anno], [], rules, **kwargs),
        size
    )


def Zeros(size, *arg_size, out=None, dtype=None, layout=None,
          device=None, requires_grad=False, signature=None):
    """
    torch.zeros(*size, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False) → Tensor
    """
    dtype = dtype if dtype is not None else torch.get_default_dtype()
    creation_function_args_check('torch.zeros', dtype=dtype, layout=layout, device=device)

    # using nnscaler runtime function is because we need set device on the correct device during runtime
    signature = 'nnscaler.runtime.function.zeros'
    size = creation_function_size_check('torch.zeros', size, *arg_size)
    kwargs = {'size': size, 'requires_grad': requires_grad, 'dtype': dtype}
    anno, rules = _get_creator_anno_rules(_unwrap_value(size), True)
    return creation_function_set_dim_tracks(
        IRDimops(Zeros, 'zeros', signature, [anno], [], rules, **kwargs),
        size
    )


def Ones(size, *arg_size, out=None, dtype=None, layout=None,
         device=None, requires_grad=False, signature=None):
    """
    torch.ones(*size, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False) → Tensor
    """
    dtype = dtype if dtype is not None else torch.get_default_dtype()
    creation_function_args_check('torch.ones', dtype=dtype, layout=layout, device=device)

    # using nnscaler runtime function is because we need set device on the correct device during runtime
    signature = 'nnscaler.runtime.function.ones'
    size = creation_function_size_check('torch.ones', size, *arg_size)
    kwargs = {'size': size, 'requires_grad': requires_grad, 'dtype': dtype}
    anno, rules = _get_creator_anno_rules(_unwrap_value(size), True)
    return creation_function_set_dim_tracks(
        IRDimops(Ones, 'ones', signature, [anno], [], rules, **kwargs),
        size
    )


def Rand(size, *arg_size, out=None, dtype=None, layout=None, device=None, requires_grad=False,
         pin_memory=False, memory_format=None, signature=None):
    """
    torch.rand(*size, *, generator=None, out=None, dtype=None, layout=torch.strided, device=None,
               requires_grad=False, pin_memory=False) → Tensor
    """
    dtype = dtype if dtype is not None else torch.get_default_dtype()
    creation_function_args_check('torch.rand', dtype=dtype, layout=layout, device=device, memory_format=memory_format)

    # using nnscaler runtime function is because we need set device on the correct device during runtime
    signature = 'nnscaler.runtime.function.rand'
    size = creation_function_size_check('torch.rand', size, *arg_size)
    kwargs = {'size': size, 'requires_grad': requires_grad,
              'dtype': dtype, 'pin_memory': pin_memory}
    anno, rules = _get_creator_anno_rules(_unwrap_value(size), True)
    return creation_function_set_dim_tracks(
        IRDimops(Rand, 'rand', signature, [anno], [], rules, **kwargs),
        size
    )


def Randn(size, *arg_size, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False,
         pin_memory=False, memory_format=None, signature=None):
    """
    torch.randn(*size, *, generator=None, out=None, dtype=None, layout=torch.strided, device=None,
                requires_grad=False, pin_memory=False) → Tensor
    """
    dtype = dtype if dtype is not None else torch.get_default_dtype()
    creation_function_args_check('torch.randn', generator=generator, dtype=dtype, layout=layout, device=device, memory_format=memory_format)

    # using nnscaler runtime function is because we need set device on the correct device during runtime
    signature = 'nnscaler.runtime.function.randn'
    size = creation_function_size_check('torch.randn', size, *arg_size)
    kwargs = {'size': size, 'requires_grad': requires_grad,
              'dtype': dtype, 'pin_memory': pin_memory}
    anno, rules = _get_creator_anno_rules(_unwrap_value(size), True)
    return creation_function_set_dim_tracks(
        IRDimops(Randn, 'randn', signature, [anno], [], rules, **kwargs),
        size
    )


def Full(size, fill_value, *, out=None, dtype=None, layout=None,
         device=None, requires_grad=False, signature=None):
    """
    torch.full(size, fill_value, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False)
    """
    dtype = dtype if dtype is not None else torch.get_default_dtype()
    creation_function_args_check('torch.full', dtype=dtype, layout=layout, device=device)

    # using nnscaler runtime function is because we need set device on the correct device during runtime
    signature = 'nnscaler.runtime.function.full'
    size = creation_function_size_check('torch.full', size)
    anno, rules = _get_creator_anno_rules(_unwrap_value(size), True)
    return creation_function_set_dim_tracks(
        IRDimops(Full, 'full', signature, [anno], [], rules,
                     size=size, fill_value=fill_value, dtype=dtype, requires_grad=requires_grad),
        size
    )


# Tensor.new_* are mapped to the creation ops, so that the sizes give the output dim tracks.
# Without them, `x.new_zeros(b, s, h)` is an unknown op with a dynamic input,
# so all its output dims are conservatively dynamic, including the constant h,
# and a following `view(b, s, 2, 8)` cannot be partitioned on h.
def NewZeros(input, size, *arg_size, dtype=None, layout=None, device=None, requires_grad=False,
             pin_memory=False, signature=None):
    """
    torch.Tensor.new_zeros(size, *, dtype=None, device=None, requires_grad=False, layout=torch.strided, pin_memory=False)
    """
    if _unwrap_value(dtype) is None:
        dtype = input.dtype
    return Zeros(size, *arg_size, dtype=dtype, layout=layout, device=device,
                 requires_grad=requires_grad, signature=signature)


def NewOnes(input, size, *arg_size, dtype=None, layout=None, device=None, requires_grad=False,
            pin_memory=False, signature=None):
    """
    torch.Tensor.new_ones(size, *, dtype=None, device=None, requires_grad=False, layout=torch.strided, pin_memory=False)
    """
    if _unwrap_value(dtype) is None:
        dtype = input.dtype
    return Ones(size, *arg_size, dtype=dtype, layout=layout, device=device,
                requires_grad=requires_grad, signature=signature)


def NewEmpty(input, size, *arg_size, dtype=None, layout=None, device=None, requires_grad=False,
             pin_memory=False, signature=None):
    """
    torch.Tensor.new_empty(size, *, dtype=None, device=None, requires_grad=False, layout=torch.strided, pin_memory=False)
    """
    if _unwrap_value(dtype) is None:
        dtype = input.dtype
    return Empty(size, *arg_size, dtype=dtype, layout=layout, device=device,
                 requires_grad=requires_grad, pin_memory=pin_memory, signature=signature)


def NewFull(input, size, fill_value, *, dtype=None, layout=None, device=None, requires_grad=False,
            pin_memory=False, signature=None):
    """
    torch.Tensor.new_full(size, fill_value, *, dtype=None, device=None, requires_grad=False, layout=torch.strided, pin_memory=False)
    """
    if _unwrap_value(dtype) is None:
        dtype = input.dtype
    return Full(size, fill_value, dtype=dtype, layout=layout, device=device,
                requires_grad=requires_grad, signature=signature)


def NewTensor(data, *, dtype=None, device=None,
              requires_grad=False, pin_memory=False, signature=None):
    """
    torch.tensor(data, *, dtype=None, device=None, requires_grad=False, pin_memory=False)
    """
    creation_function_args_check('torch.ones', device=device)

    # using nnscaler runtime function is because we need set device on the correct device during runtime
    signature = 'nnscaler.runtime.function.tensor'

    val = data
    if isinstance(data, IRTensor):
        size = data.shape
    elif isinstance(data, IRObject):
        size = torch.tensor(data.value).shape
    elif not isinstance(data, np.ndarray):
        size = np.array(data).shape
    else:
        # `repr(data)` is wrong for np.ndarray
        # (will output something like `array([1,2])`, which is not valid in gencode)
        # so we convert it to a list using `data.tolist()`
        val = data.tolist()
        size = data.shape

    size = size if len(size) > 0 else (1,)  # for scalar

    kwargs = {'data': val, 'requires_grad': requires_grad,
              'dtype': dtype, 'pin_memory': pin_memory}
    anno, rules = _get_creator_anno_rules(size, False)
    op = IRDimops(NewTensor, 'tensor', signature, [anno], [], rules, **kwargs)
    if IR.is_object(data) and isinstance(data.value, (list, tuple)) and not data.is_constant:
        # The shape of dynamic list data (e.g. a list of lengths given as a graph input) can change at runtime.
        # Otherwise e.g. a mask built from `torch.tensor(lens)` takes the traced batch size as constant.
        # A scalar always gives the same shape, whatever its value.
        return _set_output_dim_tracks(op, list(size), {i: ValueTrack.new([data]) for i in range(len(size))})
    return op


def Eye(n: int, m: Optional[int] = None, *, dtype=None, device=None,
        requires_grad=False, signature=None):
    """
    torch.eye(n, m=None, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False) → Tensor
    """
    dtype = dtype if dtype is not None else torch.get_default_dtype()
    creation_function_args_check('torch.eye', dtype=dtype, device=device)

    signature = 'nnscaler.runtime.function.eye'
    if m is None:
        m = n
    kwargs = {'n': n, 'm': m, 'requires_grad': requires_grad, 'dtype': dtype}
    anno, rules = _get_creator_anno_rules((_unwrap_value(n), _unwrap_value(m)), False)
    op = IRDimops(Eye, 'eye', signature, [anno], [], rules, **kwargs)
    # the output dims have the lengths `n` and `m`, same as CubeArange with an IRObject end
    return _set_output_dim_tracks(
        op, [_unwrap_value(n), _unwrap_value(m)],
        {dim: arg.value_track for dim, arg in enumerate((n, m)) if isinstance(arg, IRObject)},
    )


def _same_length(lhs: IRTensor, lhs_dim: int, rhs: IRTensor, rhs_dim: int) -> bool:
    """Whether two dims provably have the same length at runtime.

    Intentionally conservative (checks only equal `value_id` or equal constant lengths, not `sym_expr`):
    - A false negative is safe: it only freezes a dim traced as 1 (reducing partitionability).
    - A false positive is unsafe: sharing an identifier causes `ValueTracker` to merge their tracks
      (potentially turning a dynamic dim constant) and allows partitioning a dim that may broadcast at runtime.
    """
    lhs_track, rhs_track = lhs.dim_tracks[lhs_dim], rhs.dim_tracks[rhs_dim]
    if lhs_track.value_id == rhs_track.value_id:
        return True
    return lhs_track.is_constant and rhs_track.is_constant and lhs.shape[lhs_dim] == rhs.shape[rhs_dim]


def _broadcast_dim(src: IRTensor, src_dim: int, dst: IRTensor, dst_dim: int) -> Tuple[bool, bool]:
    """Annotate a dim of `src` that broadcasts to a dim of `dst`, where `dst` does not broadcast.

    The broadcasting is decided by the traced lengths,
    assuming a dim traced longer than 1 is not 1 at runtime.
    A static 1 always broadcasts.
    A dynamic dim traced as 1 may or may not broadcast at runtime,
    e.g. a (b, 1, s, s) mask traced with b=1 for a batch of queries.

    Returns:
        share (bool): whether the dims share an identifier, otherwise the `src` dim is annotated as '1'.
        freeze (bool): whether the `dst` dim must be frozen,
            since partitioning it would pair each shard with the whole `src` dim when it does not broadcast.
    """
    src_len, dst_len = src.shape[src_dim], dst.shape[dst_dim]
    if src_len != 1:
        if src_len != dst_len:
            raise ValueError(f"cannot broadcast {src} to {dst} at dim {src_dim} / {dst_dim}")
        return True, False
    if _same_length(src, src_dim, dst, dst_dim):
        return True, False
    if dst_len == 1 and dst.dim_tracks[dst_dim].is_constant:
        # src cannot broadcast to a static 1, so it must be 1 as well
        return True, False
    if src.dim_tracks[src_dim].is_constant:
        return False, False
    return False, True


def _handle_broadcast(lhs: IRTensor, rhs: IRTensor) -> Tuple[List[str]]:
    """Create shape annotations for element wise operator following broadcastable rules:
    https://pytorch.org/docs/stable/notes/broadcasting.html

    Args:
        lhs IRTensor: the lhs input tensor
        rhs IRTensor: the rhs input tensor

    Returns:
        lhs_anno List[str]: lhs shape annotation
        rhs_anno List[str]: rhs shape annotation
        out_anno List[str]: output shape annotation
    """
    ins_anno, out_anno = _handle_broadcast_multi([lhs, rhs])
    assert len(ins_anno) == 2
    return ins_anno[0], ins_anno[1], out_anno


def _handle_broadcast_multi(ins_list: List[IRTensor]) -> Tuple[Tuple[List[str]], List[str]]:
    """Similar to ``_handle_broadcast``, handle broadcast for more than two input tensors.

    Create shape annotations for element wise operator following broadcastable rules:
    https://pytorch.org/docs/stable/notes/broadcasting.html
    Dims of length 1 follow the same rules as `_broadcast_dim`:
    a static 1 always broadcasts, and a dynamic dim traced as 1 may or may not broadcast at runtime.

    Args:
        ins_list List[IRTensor]: the list of input tensors

    Returns:
        ins_anno (Tuple[List[str]]): a list of input tensors annotation
        out_anno (List[str]): output shape annotation
    """
    assert len(ins_list) >= 2, 'at least two tensor require for broadcast'
    ins_ndims = [len(inp.shape) for inp in ins_list]
    # init annotation string
    maxlen_shape = ins_list[ins_ndims.index(max(ins_ndims))].shape
    shape_anno = ShapeAnno.create_shape_str(maxlen_shape)
    ins_anno = [shape_anno[-ndims:] for ndims in ins_ndims]
    # expand dimensions for empty dimensions
    ins_ofst = [max(ins_ndims) - ndims for ndims in ins_ndims]
    ins_shape = [[1] * ins_ofst[idx] + list(inp.shape) for idx, inp in enumerate(ins_list)]
    # init out_shape
    out_anno = []
    for dim in range(len(maxlen_shape)):
        dim_annos = [None if dim - ins_ofst[idx] < 0 else anno[dim-ins_ofst[idx]] for idx, anno in enumerate(ins_anno)]
        not_none_annos = [anno for anno in dim_annos if anno is not None]
        assert len(not_none_annos) > 0
        not_none_anno = not_none_annos[0]
        # inputs that have this dim and are dynamic
        dyn_idxs = [
            idx for idx, anno in enumerate(dim_annos)
            if anno is not None and not ins_list[idx].dim_tracks[dim - ins_ofst[idx]].is_constant
        ]
        # inputs with the same track have the same length (e.g. `x + x * 2`)
        dyn_vids = {ins_list[idx].dim_tracks[dim - ins_ofst[idx]].value_id for idx in dyn_idxs}
        all_same = all(x[dim] == ins_shape[0][dim] for x in ins_shape)
        if all_same and ins_shape[0][dim] == 1 and dyn_idxs:
            # All lengths are 1 when tracing, but a dynamic one can be larger at runtime,
            # so static 1s broadcast to the dynamic dim(s).
            for idx, anno in enumerate(dim_annos):
                if anno is not None and idx not in dyn_idxs:
                    ins_anno[idx][dim-ins_ofst[idx]] = '1'
            if len(dyn_vids) == 1:
                # All dynamic inputs share the same track (already annotated with `not_none_anno`).
                out_anno.append(not_none_anno)
            else:
                # Multiple distinct dynamic dims traced as 1 may broadcast to each other at runtime.
                for idx in dyn_idxs:
                    ins_anno[idx][dim-ins_ofst[idx]] = '1'
                out_anno.append('?')
        elif all_same:
            out_anno.append(not_none_anno)
        else:
            not_one_shape = [shape[dim] for shape in ins_shape if shape[dim] != 1]
            if len(not_one_shape) > 0 and not all(s == not_one_shape[0] for s in not_one_shape):
                raise ValueError(f"cannot broadcast tensor list: {ins_list}")
            else:
                # A dynamic dim traced as 1 may not broadcast at runtime (it can have the other length),
                # so the other inputs cannot be partitioned on this dim while it stays whole:
                # freeze the identifier of the broadcast dim.
                has_dyn_one = any(
                    anno is not None and ins_shape[idx][dim] == 1
                    and not ins_list[idx].dim_tracks[dim - ins_ofst[idx]].is_constant
                    for idx, anno in enumerate(dim_annos)
                )
                broadcast_anno = not_none_anno + '^' if has_dyn_one else not_none_anno
                out_anno.append(broadcast_anno)
                for idx, anno in enumerate(dim_annos):
                    if anno is None:
                        continue
                    if ins_shape[idx][dim] == 1:
                        ins_anno[idx][dim-ins_ofst[idx]] = '1'
                    elif has_dyn_one:
                        ins_anno[idx][dim-ins_ofst[idx]] = broadcast_anno
    return ins_anno, out_anno


def _expand_modifier(out_idx: int) -> Callable:
    """Kwarg modifier that lets the partitioned `out_idx` dim of expand keep its local size."""
    def modifier(kwargs: Dict, idx: int, dim: int, num: int, subnode_idx: int) -> Dict:
        kwargs = dict(**kwargs)
        size = list(kwargs['size'])
        size[out_idx] = -1
        kwargs['size'] = size
        return kwargs
    return modifier


def Expand(input, size, *arg_size, signature = None):
    """
    torch.Tensor.expand(*sizes)
    """
    signature = 'torch.Tensor.expand'
    if is_list_or_tuple(size):
        # follow the behavior of torch.Tensor.Expand,
        if arg_size:
            raise ValueError(f"arg_size should not be provided when size is a list or tuple")
        complete_size = size
    else:
        # follow the behavior of torch.Tensor.Expand,
        if any(is_list_or_tuple(s) for s in arg_size):
            raise ValueError(f"list or tuple should not be provided in arg_size")
        complete_size = (size,) + arg_size

    size, size_is_ir = extract_variadic(complete_size)

    ori_len, exp_len = len(input.shape), len(size)
    if ori_len > exp_len:
        raise ValueError(f"Less dimensions than input is provided. input dims: {ori_len}, sizes: {exp_len}")
    if not all(dim == expand_dim or dim == 1 or expand_dim == -1 for dim, expand_dim in zip(input.shape, size[-ori_len:])):
        raise ValueError(f"The expanded size of the tensor ({size}) must match the existing size ({input.shape})")
    edim_ou = ShapeAnno.create_shape_str(size)
    edim_in = copy.copy(edim_ou[-ori_len:])
    is_whole_size_ir = isinstance(complete_size, IRObject)
    whole_dynamic = is_whole_size_ir and not complete_size.is_constant
    size_entries = list(complete_size.value) if is_whole_size_ir else list(complete_size)
    # Keep the size arguments as given, so the unpartitioned op has exactly the user's semantics.
    # For example, a dimension traced as 6 can be 1 at runtime and still needs to broadcast
    # to the size given by an IRObject argument.
    # The size of a partitioned dimension is rewritten to -1 by the rule from `_expand_modifier` instead.
    new_size = complete_size if is_whole_size_ir else size_entries
    rules = []
    # output dims whose length is given by the size argument instead of the input dim
    sized_out_dims = set(range(exp_len - ori_len))
    for idx, (dim, expand_dim) in enumerate(zip(input.shape, size[-ori_len:])):
        out_idx = exp_len - ori_len + idx
        entry = size_entries[out_idx]
        is_dynamic_arg = whole_dynamic if is_whole_size_ir else (isinstance(entry, IRObject) and not entry.is_constant)
        # 1. A whole-tuple IRObject size cannot have its entries rewritten, so freeze all dims.
        # 2. A singleton dim (dim == 1) cannot be partitioned and may broadcast at runtime, so freeze it.
        # 3. Otherwise the dim is partitionable:
        #    partitioning requires the input dim to be split without broadcast,
        #    so -1 is equivalent to the original argument in the partitioned op.
        if is_whole_size_ir or dim == 1:
            edim_in[idx] += '^'
            if expand_dim == -1 and not is_dynamic_arg:
                edim_ou[out_idx] = edim_in[idx]
            else:
                # A dynamic -1 (traced as -1) can be a positive length at runtime and broadcast,
                # so annotate as '?' instead of sharing `edim_in[idx]` (which could be constant).
                edim_ou[out_idx] = '?' if is_dynamic_arg else str(expand_dim)
                sized_out_dims.add(out_idx)
        else:
            rules.append(TransformRule([DimopSplit.D(idx)], [DimopSplit.D(out_idx)], _expand_modifier(out_idx)))
    for idx in range(exp_len - ori_len):
        entry = size_entries[idx]
        is_dynamic_arg = whole_dynamic if is_whole_size_ir else (isinstance(entry, IRObject) and not entry.is_constant)
        edim_ou[idx] = '?' if is_dynamic_arg else str(size[idx])
    anno = OpAnno.create_op_str([edim_in], [edim_ou])

    op = IRDimops(Expand, 'expand', signature, [anno], [input], rules, size=new_size)
    # Leading newly-added dims (`idx < exp_len - ori_len`) cannot be -1 in PyTorch expand,
    # so `idx - (exp_len - ori_len)` is always in bounds when `d == -1`.
    out_shape = [
        input.shape[idx - (exp_len - ori_len)] if d == -1 else d
        for idx, d in enumerate(size)
    ]
    # Attach explicit IRObject target dim tracks for dims decided by `size` (leading/broadcast dims).
    # Exclude -1 (including dynamic -1, whose value is not a length and is tracked via '?');
    # partitionable and static -1 dims are already linked to `input.dim_tracks` through shared identifiers.
    return _set_output_dim_tracks(op, out_shape, {
        idx: size_entries[idx].value_track
        for idx in sized_out_dims
        if isinstance(size_entries[idx], IRObject) and size_entries[idx].value != -1
    })


def ExpandAs(input, other, signature = None):
    """
    torch.Tensor.expand_as(input, other)

    `other` is a tensor input so that the op runs on local shards:
    when `other` is partitioned, `input` is expanded to the local shape of `other` without communication.
    It also keeps `other` consumed when it is only used for its shape,
    otherwise its producer would have an output that needs gradient but has no consumer.
    `other` gets no gradient from this op.

    The cost: when `other` is partitioned but this op is not,
    `other` is gathered to the whole tensor only to read its shape,
    while an `expand` with constant sizes would need no communication.
    """
    signature = 'torch.Tensor.expand_as'
    ori_len, exp_len = len(input.shape), len(other.shape)
    if ori_len > exp_len:
        raise ValueError(f"Less dimensions than input is provided. input dims: {ori_len}, other dims: {exp_len}")
    # the output has exactly the shape of `other`
    other_anno = ShapeAnno.create_shape_str(other.shape)
    in_anno = []
    for idx, dim in enumerate(input.shape):
        out_idx = exp_len - ori_len + idx
        try:
            share, freeze = _broadcast_dim(input, idx, other, out_idx)
        except ValueError:
            raise ValueError(f"The expanded size of the tensor ({other.shape}) must match the existing size ({input.shape})")
        in_anno.append(other_anno[out_idx] if share else '1')
        if freeze:
            other_anno[out_idx] += '^'
    anno = OpAnno.create_op_str([in_anno, other_anno], [other_anno])
    return IRDimops(ExpandAs, 'expand_as', signature, [anno], [input, other])


def Clone(input, *, memory_format=None, signature = None):
    """
    torch.clone(input, *, memory_format=torch.preserve_format)
    """
    assert _unwrap_value(memory_format) in (None, torch.preserve_format), f"Not supported for a specific memory format"
    annos = ['* -> *']
    return IRDimops(Clone, 'clone', signature, annos, [input])


def _elementwise_binary(create_fn: Callable, name: str, input, other, signature, **kwargs):
    """An elementwise op on two tensors (broadcast) or a tensor and a scalar."""
    if isinstance(input, IRTensor) and isinstance(other, IRTensor):
        lshape, rshape, oshape = _handle_broadcast(input, other)
        annos = [OpAnno.create_op_str([lshape, rshape], [oshape])]
    else:
        annos = ['*, ? -> *', '?, * -> *']
    return IRDimops(create_fn, name, signature, annos, [input, other], **kwargs)


def _bitwise_binary(create_fn: Callable, name: str, fn: Callable, input, other, signature):
    """Elementwise binary bitwise op with broadcasting, or a python value / IRPyFunc for non-tensors.

    Tensor operands need a dimops op.
    Without it, `_operator.and_` on tensors (e.g. `padding_mask & causal_mask`) becomes an IRPyFunc,
    whose tensor output dims are not related to the inputs,
    so the dynamic dims of the inputs are lost for the following ops.
    """
    if (not isinstance(input, IRObject)) and (not isinstance(other, IRObject)):
        return fn(input, other)
    if (not isinstance(input, IRTensor)) and (not isinstance(other, IRTensor)):
        return IRPyFunc(signature, [input, other], [_compute_binary_op(input, other, fn, name)])
    return _elementwise_binary(create_fn, name, input, other, signature)


def BitwiseOr(input, other, *, out=None, signature=None):
    """
    torch.bitwise_or(input, other, *, out=None) → Tensor
    """
    assert out is None
    return _bitwise_binary(BitwiseOr, 'bitwise_or', operator.or_, input, other, signature)


def BitwiseAnd(input, other, *, out=None, signature=None):
    """
    torch.bitwise_and(input, other, *, out=None) → Tensor
    """
    assert out is None
    return _bitwise_binary(BitwiseAnd, 'bitwise_and', operator.and_, input, other, signature)


def BitwiseXor(input, other, *, out=None, signature=None):
    """
    torch.bitwise_xor(input, other, *, out=None) → Tensor
    """
    assert out is None
    return _bitwise_binary(BitwiseXor, 'bitwise_xor', operator.xor, input, other, signature)


def BitwiseNot(input, *, out=None, signature=None):
    assert out is None
    if not isinstance(input, IRObject):
        return ~input
    assert isinstance(input, IRTensor)
    annos = ['* -> *']
    return IRDimops(BitwiseNot, 'bitwise_not', signature, annos, [input])


def IsNan(input, *, signature=None):
    """
    torch.isnan(input) → Tensor
    """
    return IRDimops(IsNan, 'isnan', signature, ['* -> *'], [input])


def IsInf(input, *, signature=None):
    """
    torch.isinf(input) → Tensor
    """
    return IRDimops(IsInf, 'isinf', signature, ['* -> *'], [input])


# TODO: this function should rewrite with pytree
def _unwrap_value(obj: Union[IRObject, Any]):
    if isinstance(obj, IRTensor):
        # A tensor is data rather than a value to unwrap.
        # Its value is only the traced metadata (a namedtuple, which cannot be rebuilt below),
        # so keep it, e.g. for `x[:, :n]` with a tensor `n`, which is rejected by FullSlice later.
        return obj
    if isinstance(obj, IRObject):
        return _unwrap_value(obj.value)
    elif isinstance(obj, (list, tuple)):
        return type(obj)(_unwrap_value(v) for v in obj)
    elif isinstance(obj, dict):
        return {k: _unwrap_value(v) for k, v in obj.items()}
    elif isinstance(obj, slice):
        return slice(_unwrap_value(obj.start), _unwrap_value(obj.stop), _unwrap_value(obj.step))
    else:
        return obj


def _set_sym_expr(track: ValueTrack, expr: Any) -> ValueTrack:
    """Record `expr` on a dynamic track (`None` means no known symbolic expression)."""
    if expr is not None:
        assert not track.is_constant, f'Cannot set sym_expr on a constant track: {track}'
        assert isinstance(expr, (str, tuple)), f'Expected symbolic expr, got {expr!r}'
        track.sym_expr = expr
    return track


def _derived_object(name: str, value: Any, operands: Tuple[Any, ...], expr: Any = None) -> IRObject:
    """Create an IRObject for a value computed from `operands` by a python operator.

    When any operand is dynamic, the result is marked non-constant and records its non-tensor
    IRObject operands in `value_track.deps`.
    Recording `deps` distinguishes a truly dynamic bool/str (e.g. `n > 2` with dynamic `n`,
    which has non-empty `deps` and can affect shapes) from a merely non-foldable flag
    (e.g. `self.training`, which has `deps=None` and does not affect shapes; see `_shape_source_tracks`).
    `expr` optionally records the symbolic integer formula on `value_track.sym_expr` (e.g. `b * s`).
    """
    is_dynamic = any(ir_object_contains_dynamic(v) for v in operands)
    out = IRObject(name=name, value=value, is_constant=not is_dynamic)
    if is_dynamic:
        for v in IR.get_objects(list(operands)):
            if not isinstance(v, IRTensor):
                out.value_track.add_dep(v)
        out.value_track.is_constant = False
        _set_sym_expr(out.value_track, expr)
    return out


def _compute_unary_op(input, fn, name):
    # Unary ops (exp/sqrt/rsqrt/log produce floats; neg is rarely a dim length) do not need sym_expr.
    out_val = fn(_unwrap_value(input))
    return _derived_object(name, out_val, (input,))


def _compute_binary_op(input, other, fn, name):
    out_val = fn(_unwrap_value(input), _unwrap_value(other))
    op = first_or((name for name, op_fn in SymExpr.OPS.items() if op_fn is fn), None)
    expr = SymExpr.op(op, SymExpr.value(input), SymExpr.value(other)) if op is not None else None
    return _derived_object(name, out_val, (input, other), expr)


def Add(input, other, alpha=1, *, out=None, signature = None):
    assert out is None
    if (not isinstance(input, IRObject)) and (not isinstance(other, IRObject)):
        return input + alpha * other
    if (not isinstance(input, IRTensor)) and (not isinstance(other, IRTensor)):
        return IRPyFunc(signature, [input, other], [_compute_binary_op(input, other, operator.add, 'add')])
    signature = 'torch.add'
    annos = ['*, ? -> *', '?, * -> *',]
    if isinstance(input, IRTensor) and isinstance(other, IRTensor):
        lshape, rshape, oshape = _handle_broadcast(input, other)
        annos = [OpAnno.create_op_str([lshape, rshape], [oshape])]
    return IRDimops(Add, 'add', signature, annos, [input, other], alpha=alpha)


def Sub(input, other, alpha=1, *, out=None, signature = None):
    assert out is None
    signature = 'torch.sub'
    if (not isinstance(input, IRObject)) and (not isinstance(other, IRObject)):
        return input - alpha * other
    if (not isinstance(input, IRTensor)) and (not isinstance(other, IRTensor)):
        return IRPyFunc(signature, [input, other], [_compute_binary_op(input, other, operator.sub, 'sub')])
    annos = ['*, ? -> *', '?, * -> *',]
    if isinstance(input, IRTensor) and isinstance(other, IRTensor):
        lshape, rshape, oshape = _handle_broadcast(input, other)
        annos = [OpAnno.create_op_str([lshape, rshape], [oshape])]
    return IRDimops(Sub, 'sub', signature, annos, [input, other], alpha=alpha)


def Mul(input, other, *, out=None, signature = None):
    assert out is None
    if (not isinstance(input, IRObject)) and (not isinstance(other, IRObject)):
        return input * other
    if (not isinstance(input, IRTensor)) and (not isinstance(other, IRTensor)):
        return IRPyFunc(signature, [input, other], [_compute_binary_op(input, other, operator.mul, 'mul')])
    signature = 'torch.mul'
    annos = ['*, ? -> *', '?, * -> *',]
    if isinstance(input, IRTensor) and isinstance(other, IRTensor):
        lshape, rshape, oshape = _handle_broadcast(input, other)
        annos = [OpAnno.create_op_str([lshape, rshape], [oshape])]
    return IRDimops(Mul, 'mul', signature, annos, [input, other])


def Mod(input, other, *, out = None, signature = None):
    assert out is None
    if (not isinstance(input, IRObject)) and (not isinstance(other, IRObject)):
        return input % other
    if (not isinstance(input, IRTensor)) and (not isinstance(other, IRTensor)):
        return IRPyFunc(signature, [input, other], [_compute_binary_op(input, other, operator.mod, 'mod')])
    signature = 'torch.fmod'
    annos = ['*, ? -> *']
    if isinstance(input, IRTensor) and isinstance(other, IRTensor):
        lshape, rshape, oshape = _handle_broadcast(input, other)
        annos = [OpAnno.create_op_str([lshape, rshape], [oshape])]
    return IRDimops(Mod, 'mod', signature, annos, [input, other])


def Div(input, other, *, rounding_mode=None, out=None, signature = None):
    rounding_mode_val = _unwrap_value(rounding_mode)
    assert rounding_mode_val in (None, 'trunc', 'floor') and out is None
    is_scalar = not isinstance(input, IRTensor) and not isinstance(other, IRTensor)
    # Scalars only come from `_operator.truediv`, which has no rounding mode.
    assert not (is_scalar and rounding_mode_val is not None), "rounding_mode is not supported for scalars"
    if (not isinstance(input, IRObject)) and (not isinstance(other, IRObject)):
        return input / other
    if is_scalar:
        return IRPyFunc(signature, [input, other], [_compute_binary_op(input, other, operator.truediv, 'div')])
    signature = 'torch.div'
    annos = ['*, ? -> *', '?, * -> *',]
    if isinstance(input, IRTensor) and isinstance(other, IRTensor):
        lshape, rshape, oshape = _handle_broadcast(input, other)
        annos = [OpAnno.create_op_str([lshape, rshape], [oshape])]
    return IRDimops(Div, 'div', signature, annos, [input, other], rounding_mode=rounding_mode)


def Exp(input, *, out=None, signature=None):
    """
    torch.exp(input, *, out=None)
    """
    assert out is None
    if not isinstance(input, IRObject):
        return torch.exp(input) if isinstance(input, torch.Tensor) else math.exp(input)
    if not isinstance(input, IRTensor):
        assert input.value is not None
        return IRPyFunc(signature, [input], [_compute_unary_op(input, math.exp, 'exp')])
    shape = ShapeAnno.create_shape_str(input.shape)
    annos = [OpAnno.create_op_str([shape], [shape])]
    return IRDimops(Exp, 'exp', signature, annos, [input])


def Sqrt(input, *, out=None, signature=None):
    """
    torch.sqrt(input, *, out=None)
    """
    assert out is None
    if not isinstance(input, IRObject):
        return torch.sqrt(input) if isinstance(input, torch.Tensor) else math.sqrt(input)
    if not isinstance(input, IRTensor):
        return IRPyFunc(signature, [input], [_compute_unary_op(input, math.sqrt, 'sqrt')])
    shape = ShapeAnno.create_shape_str(input.shape)
    annos = [OpAnno.create_op_str([shape], [shape])]
    return IRDimops(Sqrt, 'sqrt', signature, annos, [input])


def RSqrt(input, *, out=None, signature=None):
    assert out is None
    if not isinstance(input, IRObject):
        return torch.rsqrt(input)
    if not isinstance(input, IRTensor):
        # NOTE: can not find a common library implementation of rsqrt for non-tensor
        return IRPyFunc(signature, [input], [_compute_unary_op(input, lambda a: 1 / math.sqrt(a), 'rsqrt')])
    shape = ShapeAnno.create_shape_str(input.shape)
    annos = [OpAnno.create_op_str([shape], [shape])]
    return IRDimops(RSqrt, 'rsqrt', signature, annos, [input])


def FloorDiv(input, other, *, out=None, signature = None):
    assert out is None
    if (not isinstance(input, IRObject)) and (not isinstance(other, IRObject)):
        return input // other
    if (not isinstance(input, IRTensor)) and (not isinstance(other, IRTensor)):
        return IRPyFunc(signature, [input, other], [_compute_binary_op(input, other, operator.floordiv, 'fdiv')])
    annos = ['*, ? -> *', '?, * -> *',]
    if isinstance(input, IRTensor) and isinstance(other, IRTensor):
        lshape, rshape, oshape = _handle_broadcast(input, other)
        annos = [OpAnno.create_op_str([lshape, rshape], [oshape])]
    return IRDimops(FloorDiv, 'floordiv', signature, annos, [input, other])


def Pow(input, exponent, *, out=None, signature = None):
    assert out is None
    if (not isinstance(input, IRObject)) and (not isinstance(exponent, IRObject)):
        return input ** exponent
    if (not isinstance(input, IRTensor)) and (not isinstance(exponent, IRTensor)):
        return IRPyFunc(signature, [input, exponent], [_compute_binary_op(input, exponent, operator.pow, 'pow')])
    annos = ['*, ? -> *', '?, * -> *',]
    if isinstance(input, IRTensor) and isinstance(exponent, IRTensor):
        lshape, rshape, oshape = _handle_broadcast(input, exponent)
        annos = [OpAnno.create_op_str([lshape, rshape], [oshape])]
    return IRDimops(Pow, 'pow', signature, annos, [input, exponent])


def Neg(input, *, out=None, signature = None):
    assert out is None
    if not isinstance(input, IRObject): return -1 * input
    if not isinstance(input, IRTensor):
        return IRPyFunc(signature, [input], [_compute_unary_op(input, operator.neg, 'neg')])
    annos = ['* -> *']
    return IRDimops(Neg, 'neg', signature, annos, [input])


def Sin(input, *, out=None, signature = None):
    assert out is None
    annos = ['* -> *']
    return IRDimops(Sin, 'sin', signature, annos, [input])


def Cos(input, *, out=None, signature = None):
    assert out is None
    annos = ['* -> *']
    return IRDimops(Cos, 'cos', signature, annos, [input])


def Tanh(input, *, out=None, signature = None):
    assert out is None
    annos = ['* -> *']
    return IRDimops(Tanh, 'tanh', signature, annos, [input])


def GeLU(input, approximate='none', signature = None):
    annos = ['* -> *']
    signature = 'torch.nn.functional.gelu'
    return IRDimops(GeLU, 'gelu', signature, annos, [input], approximate=approximate)


def SiLU(input, inplace=False, signature = None):
    annos = ['* -> *']
    signature = 'torch.nn.functional.silu'
    return IRDimops(SiLU, 'silu', signature, annos, [input], inplace=inplace)


def LogSigmoid(input, signature = None):
    annos = ['* -> *']
    signature = 'torch._C._nn.log_sigmoid'
    return IRDimops(LogSigmoid, 'log_sigmoid', signature, annos, [input])


def ReLU(input, inplace=False, signature = None):
    annos = ['* -> *']
    signature = 'torch.nn.functional.relu'
    return IRDimops(ReLU, 'relu', signature, annos, [input], inplace=inplace)


# Elementwise activations.
# Without them, the outputs of these unregistered functions are conservatively dynamic in all dims,
# with tracks not related to the input dims,
# so e.g. a following head split `y.view(b, s, h, d)` cannot be partitioned at all.

def Mish(input, inplace=False, signature = None):
    signature = 'torch.nn.functional.mish'
    return IRDimops(Mish, 'mish', signature, ['* -> *'], [input], inplace=inplace)


def HardSwish(input, inplace=False, signature = None):
    signature = 'torch.nn.functional.hardswish'
    return IRDimops(HardSwish, 'hardswish', signature, ['* -> *'], [input], inplace=inplace)


def HardSigmoid(input, inplace=False, signature = None):
    signature = 'torch.nn.functional.hardsigmoid'
    return IRDimops(HardSigmoid, 'hardsigmoid', signature, ['* -> *'], [input], inplace=inplace)


def ELU(input, alpha=1.0, inplace=False, signature = None):
    signature = 'torch.nn.functional.elu'
    return IRDimops(ELU, 'elu', signature, ['* -> *'], [input], alpha=alpha, inplace=inplace)


def SELU(input, inplace=False, signature = None):
    signature = 'torch.nn.functional.selu'
    return IRDimops(SELU, 'selu', signature, ['* -> *'], [input], inplace=inplace)


def CELU(input, alpha=1.0, inplace=False, signature = None):
    signature = 'torch.nn.functional.celu'
    return IRDimops(CELU, 'celu', signature, ['* -> *'], [input], alpha=alpha, inplace=inplace)


def LeakyReLU(input, negative_slope=0.01, inplace=False, signature = None):
    signature = 'torch.nn.functional.leaky_relu'
    return IRDimops(LeakyReLU, 'leaky_relu', signature, ['* -> *'], [input], negative_slope=negative_slope, inplace=inplace)


def ReLU6(input, inplace=False, signature = None):
    signature = 'torch.nn.functional.relu6'
    return IRDimops(ReLU6, 'relu6', signature, ['* -> *'], [input], inplace=inplace)


def HardTanh(input, min_val=-1.0, max_val=1.0, inplace=False, signature = None):
    signature = 'torch.nn.functional.hardtanh'
    return IRDimops(HardTanh, 'hardtanh', signature, ['* -> *'], [input], min_val=min_val, max_val=max_val, inplace=inplace)


def SoftSign(input, signature = None):
    signature = 'torch.nn.functional.softsign'
    return IRDimops(SoftSign, 'softsign', signature, ['* -> *'], [input])


def TanhShrink(input, signature = None):
    signature = 'torch.nn.functional.tanhshrink'
    return IRDimops(TanhShrink, 'tanhshrink', signature, ['* -> *'], [input])


# Ops that are commonly applied to dynamic tensors.
# Without them, the outputs of these unregistered functions are conservatively dynamic in all dims,
# with tracks not related to the input dims,
# so e.g. a following `reshape(b, s, h)` cannot be partitioned at all
# (e.g. `q, k, v = qkv.unbind(0)` in an attention).

def Square(input, *, out=None, signature = None):
    assert out is None
    return IRDimops(Square, 'square', signature, ['* -> *'], [input])


def Log1p(input, *, out=None, signature = None):
    assert out is None
    return IRDimops(Log1p, 'log1p', signature, ['* -> *'], [input])


def Softplus(input, beta=1.0, threshold=20.0, signature = None):
    signature = 'torch.nn.functional.softplus'
    return IRDimops(Softplus, 'softplus', signature, ['* -> *'], [input], beta=beta, threshold=threshold)


def HardShrink(input, lambd=0.5, signature = None):
    signature = 'torch.nn.functional.hardshrink'
    return IRDimops(HardShrink, 'hardshrink', signature, ['* -> *'], [input], lambd=lambd)


def Maximum(input, other, *, out=None, signature = None):
    assert out is None
    return _elementwise_binary(Maximum, 'maximum', input, other, signature)


def Minimum(input, other, *, out=None, signature = None):
    assert out is None
    return _elementwise_binary(Minimum, 'minimum', input, other, signature)


def LogAddExp(input, other, *, out=None, signature = None):
    assert out is None
    return _elementwise_binary(LogAddExp, 'logaddexp', input, other, signature)


def _elementwise_ternary(create_fn: Callable, name: str, inputs: List[Any], signature, **kwargs):
    """An elementwise op on tensors (broadcast to each other) and scalars ('?')."""
    tensors = [t for t in inputs if isinstance(t, IRTensor)]
    if len(tensors) >= 2:
        tensor_annos, out_anno = _handle_broadcast_multi(tensors)
    else:
        out_anno = ShapeAnno.create_shape_str(tensors[0].shape)
        tensor_annos = [copy.copy(out_anno)]
    tensor_annos = iter(tensor_annos)
    in_annos = [next(tensor_annos) if isinstance(t, IRTensor) else ['?'] for t in inputs]
    anno = OpAnno.create_op_str(in_annos, [out_anno])
    return IRDimops(create_fn, name, signature, [anno], inputs, **kwargs)


def Lerp(input, end, weight, *, out=None, signature = None):
    assert out is None
    return _elementwise_ternary(Lerp, 'lerp', [input, end, weight], signature)


def AddCMul(input, tensor1, tensor2, *, value=1, out=None, signature = None):
    assert out is None
    return _elementwise_ternary(AddCMul, 'addcmul', [input, tensor1, tensor2], signature, value=value)


@_freeze_anno_if_dynamic('dims', 'arg_dims')
def Flip(input, dims, *arg_dims, signature = None):
    """
    torch.flip(input, dims) / torch.Tensor.flip(*dims)

    The flipped dims cannot be partitioned (the shards would be swapped).
    """
    signature = 'torch.flip'
    # `x.flip(0, 1)` passes dims variadically, while `torch.flip(x, (0, 1))` passes a tuple/list.
    # A whole container IRObject (e.g. a graph input) is kept as given for codegen.
    if isinstance(dims, (list, tuple)):
        dims = tuple(dims)
    elif isinstance(dims, IRObject) and isinstance(dims.value, (list, tuple)):
        # Keep dims as it is
        pass
    else:
        dims = (dims,) + arg_dims
    edim_in = ShapeAnno.create_shape_str(input.shape)
    for d in _unwrap_value(dims):
        edim_in[d % len(input.shape)] += '^' # % for negative indices
    anno = OpAnno.create_op_str([edim_in], [edim_in])
    return IRDimops(Flip, 'flip', signature, [anno], [input], dims=dims)


@_freeze_anno_if_dynamic('dim')
def CumProd(input, dim, *, dtype=None, out=None, signature = None):
    assert out is None
    dim_val = _unwrap_value(dim) % len(input.shape)
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_in[dim_val] += '^'
    anno = OpAnno.create_op_str([edim_in], [edim_in])
    return IRDimops(CumProd, 'cumprod', signature, [anno], [input], dim=dim, dtype=dtype)


@_freeze_anno_if_dynamic('dim')
def Sort(input, dim=-1, descending=False, stable=False, *, out=None, signature = None):
    """torch.sort: the sorted dim cannot be partitioned, the other dims are kept."""
    assert out is None
    dim_val = _unwrap_value(dim) % len(input.shape)
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_in[dim_val] += '^'
    anno = OpAnno.create_op_str([edim_in], [edim_in, edim_in])
    return IRDimops(Sort, 'sort', signature, [anno], [input], dim=dim, descending=descending, stable=stable)


@_freeze_anno_if_dynamic('dim')
def CumMax(input, dim, *, out=None, signature = None):
    """torch.cummax: values and indices, with the scanned dim not partitionable."""
    assert out is None
    dim_val = _unwrap_value(dim) % len(input.shape)
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_in[dim_val] += '^'
    anno = OpAnno.create_op_str([edim_in], [edim_in, edim_in])
    return IRDimops(CumMax, 'cummax', signature, [anno], [input], dim=dim)


@_ignore_anno_if_dynamic('dim')
def Glu(input, dim=-1, signature = None):
    """torch.nn.functional.glu: the gated dim is halved, and cannot be partitioned (the halves are paired)."""
    signature = 'torch.nn.functional.glu'
    dim_val = _unwrap_value(dim) % len(input.shape)
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_in[dim_val] += '^'
    edim_ou = copy.copy(edim_in)
    dim_track = input.dim_tracks[dim_val]
    half = input.shape[dim_val] // 2
    edim_ou[dim_val] = str(half) if dim_track.is_constant else '?'
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    op = IRDimops(Glu, 'glu', signature, [anno], [input], dim=dim)
    if not dim_track.is_constant:
        out_shape = list(input.shape)
        out_shape[dim_val] = half
        vt = _set_sym_expr(ValueTrack.new([dim_track]), SymExpr.op('floordiv', SymExpr.dim(input, dim_val), 2))
        _set_output_dim_tracks(op, out_shape, {dim_val: vt})
    return op


def OneHot(tensor, num_classes=-1, signature = None):
    """
    torch.nn.functional.one_hot(tensor, num_classes=-1)

    The new class dim has `num_classes` entries,
    which is the max value in the tensor plus 1 for `num_classes=-1` (a length that depends on the data).
    """
    signature = 'torch.nn.functional.one_hot'
    classes = _unwrap_value(num_classes)
    is_dynamic = classes == -1 or (isinstance(num_classes, IRObject) and not num_classes.is_constant)
    # With `num_classes=-1` (or a dynamic `num_classes` that may become `-1` at runtime),
    # the classes come from the max of the whole tensor, which a shard does not know,
    # so the tensor cannot be partitioned.
    edim_in = ShapeAnno.create_shape_str(tensor.shape, reduction='^' if is_dynamic else '')
    edim_ou = edim_in + ['?' if is_dynamic else str(classes)]
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    op = IRDimops(OneHot, 'one_hot', signature, [anno], [tensor], num_classes=num_classes,
                  data_dependent_shape=classes == -1)
    if classes != -1 and isinstance(num_classes, IRObject) and not num_classes.is_constant:
        out_shape = list(tensor.shape) + [classes]
        _set_output_dim_tracks(op, out_shape, {len(tensor.shape): num_classes.value_track})
    return op


@_ignore_anno_if_dynamic('dim')
def Unbind(input, dim=0, signature = None):
    """torch.unbind: one output for each slice of `dim`, which keeps the other dims."""
    dim_val = _unwrap_value(dim) % len(input.shape)
    dim_track = input.dim_tracks[dim_val]
    if not dim_track.is_constant:
        # The number of outputs is fixed at trace time, while it is the length of a dynamic dim.
        # It is only a warning, as for `Split`.
        _logger.warning(
            f"unbind of dynamic dimension {dim_val} has the traced number of outputs, "
            f"which fails at runtime if the dimension length changes."
        )
    if input.shape[dim_val] == 1 or len(input.shape) == 1:
        # A single output would be taken as a tensor instead of a tuple of one tensor,
        # and the outputs of a 1-D tensor are 0-d tensors, which the annotation cannot express,
        # so both are kept as unregistered ops (tracked conservatively).
        return _plain_op('unbind', signature, [input], dim=dim)
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_in[dim_val] += '^'
    edim_ou = edim_in[:dim_val] + edim_in[dim_val + 1:]
    anno = OpAnno.create_op_str([edim_in], [edim_ou] * input.shape[dim_val])
    return IRDimops(Unbind, 'unbind', signature, [anno], [input], dim=dim)


def _reduce_frozen(create_fn: Callable, name: str, input, dim, keepdim, signature, **kwargs):
    """A reduction whose partial results cannot be summed (e.g. max): the reduced dims are frozen."""
    dim_val = _unwrap_value(dim)
    ndims = len(input.shape)
    if dim_val is None or (isinstance(dim_val, (list, tuple)) and len(dim_val) == 0):
        dims = set(range(ndims))
    elif isinstance(dim_val, int):
        dims = {dim_val % ndims}
    else:
        dims = {d % ndims for d in dim_val}
    keepdim_val = _unwrap_value(keepdim)
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_ou = []
    for d in range(ndims):
        if d in dims:
            edim_in[d] += '^'
            if keepdim_val:
                edim_ou.append('1')
        else:
            edim_ou.append(edim_in[d])
    if not edim_ou:
        edim_ou = ['1']
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(create_fn, name, signature, [anno], [input], dim=dim, keepdim=keepdim, **kwargs)


@_ignore_anno_if_dynamic('dim', 'keepdim')
def AMax(input, dim=(), keepdim=False, *, out=None, signature = None):
    assert out is None
    return _reduce_frozen(AMax, 'amax', input, dim, keepdim, signature)


@_ignore_anno_if_dynamic('dim', 'keepdim')
def AMin(input, dim=(), keepdim=False, *, out=None, signature = None):
    assert out is None
    return _reduce_frozen(AMin, 'amin', input, dim, keepdim, signature)


@_ignore_anno_if_dynamic('dim', 'keepdim')
def LogSumExp(input, dim, keepdim=False, *, out=None, signature = None):
    assert out is None
    return _reduce_frozen(LogSumExp, 'logsumexp', input, dim, keepdim, signature)


def _norm_inputs(input, params: List[Any], frozen: List[bool]):
    """Annotations of a normalization: `n c *` with frozen dims, and per-channel params of `c`."""
    edim_in = ShapeAnno.create_shape_str(input.shape)
    for d, is_frozen in enumerate(frozen):
        if is_frozen:
            edim_in[d] += '^'
    return [edim_in] + [[edim_in[1]] for _ in params]


def GroupNorm(input, num_groups, weight=None, bias=None, eps=1e-05, signature = None):
    """
    torch.nn.functional.group_norm(input, num_groups, weight=None, bias=None, eps=1e-05)

    Statistics are over the channels of a group and the spatial dims,
    so only the batch dim is partitionable.
    It is called by `nnscaler.runtime.function.group_norm` with tensors first.
    """
    if (weight is None) != (bias is None):
        # TODO: CubeGroupNorm requires both weight and bias to be either None or not None,
        # otherwise fallback to plain op.
        return _plain_op('group_norm', signature, [input, num_groups, weight, bias], eps=eps)
    return CubeGroupNorm(input, weight, bias, num_groups=num_groups, eps=eps)


def CubeGroupNorm(input, weight=None, bias=None, num_groups=1, eps=1e-05, signature = None):
    """
    nnscaler.runtime.function.group_norm(input, weight, bias, num_groups, eps)

    The tensors are first, as the inputs of the op are given by position.
    """
    signature = 'nnscaler.runtime.function.group_norm'
    params = [t for t in (weight, bias) if t is not None]
    annos = _norm_inputs(input, params, [False] + [True] * (len(input.shape) - 1))
    anno = OpAnno.create_op_str(annos, [annos[0]])
    kwargs = {} if params else {'weight': None, 'bias': None}
    return IRDimops(CubeGroupNorm, 'group_norm', signature, [anno], [input] + params,
                    num_groups=num_groups, eps=eps, **kwargs)


def BatchNorm(input, running_mean, running_var, weight=None, bias=None, training=False,
              momentum=0.1, eps=1e-05, signature = None):
    """
    torch.nn.functional.batch_norm(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-05)

    Statistics are over the batch and spatial dims, so only the channel dim is partitionable.
    The tensors are given by position, so a call with a None before a tensor is kept unregistered.
    """
    tensors = [running_mean, running_var, weight, bias]

    # annotation requires the tensors are continous.
    num = len([t for t in tensors if t is not None])
    if any(t is None for t in tensors[:num]):
        return _plain_op('batch_norm', signature, [input] + tensors,
                                  training=training, momentum=momentum, eps=eps)

    params = tensors[:num]
    annos = _norm_inputs(input, params, [True, False] + [True] * (len(input.shape) - 2))
    anno = OpAnno.create_op_str(annos, [annos[0]])
    kwargs = {name: None for name in ('running_mean', 'running_var', 'weight', 'bias')[num:]}
    return IRDimops(BatchNorm, 'batch_norm', signature, [anno], [input] + params,
                    training=training, momentum=momentum, eps=eps, **kwargs)


def InstanceNorm(input, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True,
                 momentum=0.1, eps=1e-05, signature = None):
    """
    torch.nn.functional.instance_norm(input, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True, momentum=0.1, eps=1e-05)

    Statistics are over the spatial dims of each sample and channel,
    so the batch and channel dims are partitionable.
    """
    tensors = [running_mean, running_var, weight, bias]

    if any(t is not None for t in tensors):
        # Running stats are shared across the batch (cannot partition batch),
        # and weight/bias without running stats would put None before tensor positional args.
        return _plain_op('instance_norm', signature, [input] + tensors,
                         use_input_stats=use_input_stats, momentum=momentum, eps=eps)

    annos = _norm_inputs(input, [], [False, False] + [True] * (len(input.shape) - 2))
    anno = OpAnno.create_op_str(annos, [annos[0]])
    return IRDimops(InstanceNorm, 'instance_norm', signature, [anno], [input],
                    running_mean=None, running_var=None, weight=None, bias=None,
                    use_input_stats=use_input_stats, momentum=momentum, eps=eps)


def _pool(create_fn: Callable, name: str, input, nspatial: int, kernel_size, stride, padding, dilation,
          ceil_mode, signature, **kwargs):
    """A pooling op on the last `nspatial` dims, with partitionable leading dims."""
    if name.startswith('max_pool'):
        kwargs['dilation'] = dilation  # avg pools have no dilation
    def _tuple(v, default=None):
        v = _unwrap_value(v)
        if v is None or (isinstance(v, (list, tuple)) and len(v) == 0):
            v = default
        return tuple(v) if isinstance(v, (list, tuple)) else (v,) * nspatial
    ks = _tuple(kernel_size)
    st = _tuple(stride, ks)
    pad = _tuple(padding)
    dil = _tuple(dilation)
    in_sizes = list(input.shape[-nspatial:])
    if _unwrap_value(ceil_mode) or (isinstance(ceil_mode, IRObject) and not ceil_mode.is_constant):
        # the output length rounds up (or may round up at runtime), and is computed by PyTorch
        return _plain_op(name, signature, [input], kernel_size=kernel_size, stride=stride, padding=padding,
                                  ceil_mode=ceil_mode, **kwargs)
    out_sizes = [(size + 2 * p - d * (k - 1) - 1) // s + 1 for size, k, s, p, d in zip(in_sizes, ks, st, pad, dil)]
    in_annos, out_annos, out_tracks = _dynamic_spatial_dims(
        input, in_sizes, out_sizes, [kernel_size, stride, padding, dilation],
        affine=[(1, 2 * p - d * (k - 1) - 1, s, 1) for k, s, p, d in zip(ks, st, pad, dil)])
    prefix = ShapeAnno.create_shape_str(input.shape[:-nspatial])
    anno = OpAnno.create_op_str([prefix + in_annos], [prefix + out_annos])
    op = IRDimops(create_fn, name, signature, [anno], [input], kernel_size=kernel_size, stride=stride,
                  padding=padding, ceil_mode=ceil_mode, **kwargs)
    out_shape = list(input.shape[:-nspatial]) + out_sizes
    return _set_output_dim_tracks(op, out_shape, {
        len(prefix) + k: vt for k, vt in enumerate(out_tracks) if vt is not None
    })


def AvgPool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, signature = None):
    return _pool(AvgPool1d, 'avg_pool1d', input, 1, kernel_size, stride, padding, 1, ceil_mode, signature,
                 count_include_pad=count_include_pad)


def AvgPool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,
              divisor_override=None, signature = None):
    return _pool(AvgPool2d, 'avg_pool2d', input, 2, kernel_size, stride, padding, 1, ceil_mode, signature,
                 count_include_pad=count_include_pad, divisor_override=divisor_override)


def MaxPool1d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False,
              signature = None):
    if _unwrap_value(return_indices) or _dynamic_arg_objects(return_indices):
        # the indices are an extra output, and a dynamic flag can give them at runtime
        return _plain_op('max_pool1d', signature, [input], kernel_size=kernel_size, stride=stride,
                                  padding=padding, dilation=dilation, ceil_mode=ceil_mode, return_indices=return_indices)
    return _pool(MaxPool1d, 'max_pool1d', input, 1, kernel_size, stride, padding, dilation, ceil_mode, signature)


def MaxPool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False,
              signature = None):
    if _unwrap_value(return_indices) or _dynamic_arg_objects(return_indices):
        # the indices are an extra output, and a dynamic flag can give them at runtime
        return _plain_op('max_pool2d', signature, [input], kernel_size=kernel_size, stride=stride,
                                  padding=padding, dilation=dilation, ceil_mode=ceil_mode, return_indices=return_indices)
    return _pool(MaxPool2d, 'max_pool2d', input, 2, kernel_size, stride, padding, dilation, ceil_mode, signature)


def Interpolate(input, size=None, scale_factor=None, mode='nearest', align_corners=None,
                recompute_scale_factor=None, antialias=False, signature = None):
    """
    torch.nn.functional.interpolate

    The batch and channel dims are partitionable.
    An output spatial dim has the given size, or the input length times an integer scale factor.
    """
    signature = 'torch.nn.functional.interpolate'
    nspatial = len(input.shape) - 2
    in_sizes = list(input.shape[2:])
    kwargs = dict(size=size, scale_factor=scale_factor, mode=mode, align_corners=align_corners,
                  recompute_scale_factor=recompute_scale_factor, antialias=antialias)
    prefix = ShapeAnno.create_shape_str(input.shape[:2])
    in_tracks = input.dim_tracks[2:]
    in_annos = ['?' if not dt.is_constant else str(s) for dt, s in zip(in_tracks, in_sizes)]
    if _unwrap_value(size) is not None:
        if isinstance(size, IRObject) and isinstance(size.value, (list, tuple)):
            out_sizes = list(size.value)
            tracks = {} if size.is_constant else {2 + k: ValueTrack.new([size]) for k in range(nspatial)}
        else:
            sizes = size if isinstance(size, (list, tuple)) else (size,) * nspatial
            out_sizes = [_unwrap_value(s) for s in sizes]
            tracks = {
                2 + k: s.value_track for k, s in enumerate(sizes) if isinstance(s, IRObject) and not s.is_constant
            }
        out_annos = ['?' if 2 + k in tracks else str(s) for k, s in enumerate(out_sizes)]
    else:
        scales = _unwrap_value(scale_factor)
        scales = tuple(scales) if isinstance(scales, (list, tuple)) else (scales,) * nspatial
        is_int_scales = not _dynamic_arg_objects(scale_factor) and all(float(s).is_integer() for s in scales)
        out_sizes = [int(math.floor(x * float(s))) for x, s in zip(in_sizes, scales)]
        affine = [(int(s), 0, 1, 0) for s in scales] if is_int_scales else None
        in_annos, out_annos, out_tracks = _dynamic_spatial_dims(
            input, in_sizes, out_sizes, [scale_factor], affine=affine)
        tracks = {2 + k: vt for k, vt in enumerate(out_tracks) if vt is not None}
    anno = OpAnno.create_op_str([prefix + in_annos], [prefix + out_annos])
    op = IRDimops(Interpolate, 'interpolate', signature, [anno], [input], **kwargs)
    return _set_output_dim_tracks(op, list(input.shape[:2]) + out_sizes, tracks)


def Abs(input, *, out=None, signature = None):
    assert out is None
    annos = ['* -> *']
    return IRDimops(Abs, 'abs', signature, annos, [input])


def Clamp(input, min=None, max=None, *, out=None, signature = None):
    assert out is None
    annos = ['* -> *']
    return IRDimops(Clamp, 'clamp', signature, annos, [input], min=min, max=max)


def ViewAsComplex(input, signature = None):
    """
    torch.view_as_complex(input)
    """
    assert input.shape[-1] == 2
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_in[-1] = '2'
    if len(edim_in) == 1:
        edim_ou = ['1']
    else:
        edim_ou = copy.copy(edim_in[:-1])
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(ViewAsComplex, 'view_as_complex', signature, [anno], [input])


def ViewAsReal(input, signature = None):
    """
    torch.view_as_real(input)
    """
    if input.is_scalar_tensor():
        edim_in, edim_ou = ['1'], ['2']
    else:
        edim_in = ShapeAnno.create_shape_str(input.shape)
        edim_ou = copy.copy(edim_in)
        edim_ou.append('2')
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(ViewAsReal, 'view_as_real', signature, [anno], [input])


def ClampMin(input, min, *, out=None, signature = None):
    return Clamp(input, min=min, out=out, signature='torch.clamp')


@_freeze_anno_if_dynamic('dim')
def Softmax(input, dim=None, _stacklevel=3, dtype=None, signature = None):
    """
    torch.nn.functional.softmax(input, dim=None, _stacklevel=3, dtype=None)
    """
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_ou = copy.copy(edim_in)
    dim_val = _unwrap_value(dim)
    if dim_val is not None:
        edim_in[dim_val] += '^'
        edim_ou[dim_val] += '^'
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(Softmax, 'softmax', signature, [anno], [input],
                    dim=dim, _stacklevel=_stacklevel, dtype=dtype)


@_freeze_anno_if_dynamic('dim')
def LogSoftmax(input, dim=None, _stacklevel=3, dtype=None, signature=None):
    """
    torch.nn.functional.log_softmax(input, dim=None, _stacklevel=3, dtype=None)
    """
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_ou = copy.copy(edim_in)
    dim_val = _unwrap_value(dim)
    if dim_val is not None:
        edim_in[dim_val] += '^'
        edim_ou[dim_val] += '^'
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(LogSoftmax, 'log_softmax', signature, [anno], [input],
                    dim=dim, _stacklevel=_stacklevel, dtype=dtype)


def Dropout(input, p=0.5, training=True, inplace=False, signature = None):
    """
    torch.nn.functional.dropout(input, p=0.5, training=True, inplace=False)
    """
    annos = ['* -> *']
    return IRDimops(Dropout, 'dropout', signature, annos, [input],
                    p=p, training=training, inplace=inplace)


# Ops taking `training` (e.g. `self.training` of a module), which is not foldable.
# Without them, the unknown op has a dynamic input,
# so all its output dims are conservatively dynamic even in a static model,
# and the following ops cannot be partitioned on them.
def AlphaDropout(input, p=0.5, training=False, inplace=False, signature = None):
    """
    torch.nn.functional.alpha_dropout(input, p=0.5, training=False, inplace=False)
    """
    signature = 'torch.nn.functional.alpha_dropout'
    return IRDimops(AlphaDropout, 'alpha_dropout', signature, ['* -> *'], [input],
                    p=p, training=training, inplace=inplace)


def RReLU(input, lower=1. / 8, upper=1. / 3, training=False, inplace=False, signature = None):
    """
    torch.nn.functional.rrelu(input, lower=1./8, upper=1./3, training=False, inplace=False)
    """
    signature = 'torch.nn.functional.rrelu'
    return IRDimops(RReLU, 'rrelu', signature, ['* -> *'], [input],
                    lower=lower, upper=upper, training=training, inplace=inplace)


def _channel_dropout(create_fn: Callable, name: str, input, nkept: int, signature, **kwargs) -> IRDimops:
    """A dropout of whole channels: one mask value for each (batch, channel), shared by the other dims.

    The dims after the first `nkept` dims (the batch and channel dims) are frozen,
    since partitioning them would give each shard its own mask of a channel,
    so a channel could be dropped in some shards but not in others.
    """
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_in = edim_in[:nkept] + [e + '^' for e in edim_in[nkept:]]
    anno = OpAnno.create_op_str([edim_in], [edim_in])
    return IRDimops(create_fn, name, signature, [anno], [input], **kwargs)


def _dropout_nd(create_fn: Callable, name: str, nspatial: int, input, p, training, inplace, signature) -> IRDimops:
    # The input is (N, C, *spatial) or (C, *spatial) without a batch dim.
    nkept = 2 if len(input.shape) >= nspatial + 2 else 1
    return _channel_dropout(create_fn, name, input, nkept, f'torch.nn.functional.{name}',
                            p=p, training=training, inplace=inplace)


def Dropout1d(input, p=0.5, training=True, inplace=False, signature = None):
    """
    torch.nn.functional.dropout1d(input, p=0.5, training=True, inplace=False)
    """
    return _dropout_nd(Dropout1d, 'dropout1d', 1, input, p, training, inplace, signature)


def Dropout2d(input, p=0.5, training=True, inplace=False, signature = None):
    """
    torch.nn.functional.dropout2d(input, p=0.5, training=True, inplace=False)
    """
    return _dropout_nd(Dropout2d, 'dropout2d', 2, input, p, training, inplace, signature)


def Dropout3d(input, p=0.5, training=True, inplace=False, signature = None):
    """
    torch.nn.functional.dropout3d(input, p=0.5, training=True, inplace=False)
    """
    return _dropout_nd(Dropout3d, 'dropout3d', 3, input, p, training, inplace, signature)


def FeatureAlphaDropout(input, p=0.5, training=False, inplace=False, signature = None):
    """
    torch.nn.functional.feature_alpha_dropout(input, p=0.5, training=False, inplace=False)

    The input is (N, C, *), and each channel of a sample is masked as a whole.
    """
    return _channel_dropout(FeatureAlphaDropout, 'feature_alpha_dropout', input, min(2, len(input.shape)),
                            'torch.nn.functional.feature_alpha_dropout',
                            p=p, training=training, inplace=inplace)


def nnDropout(input, p=0.5, inplace=False, signature=None):
    """
    torch.nn.Dropout(p=0.5, inplace=False)
    """
    signature = 'nnscaler.runtime.function.nndropout'
    annos = ['* -> *']
    return IRDimops(nnDropout, 'Dropout', signature, annos, [input],
                    p=p, inplace=inplace)


def Detach(input, signature = None):
    """
    torch.Tensor.detach(input)
    """
    signature = 'torch.Tensor.detach'
    annos = ['* -> *']
    return IRDimops(Detach, 'detach', signature, annos, [input])


def NanToNum(input, nan=0.0, posinf=None, neginf=None, *, out=None, signature = None):
    assert out is None
    annos = ['* -> *']
    return IRDimops(NanToNum, 'nan_to_num', signature, annos, [input], nan=nan, posinf=posinf, neginf=neginf)


def Long(input, memory_format=None, signature = None):
    """
    torch.Tensor.long(memory_format=torch.preserve_format)
    """
    assert _unwrap_value(memory_format) in (None, torch.preserve_format)
    annos = ['* -> *']
    return IRDimops(Long, 'long', signature, annos, [input])


def Int(input, memory_format=None, signature = None):
    """
    Tensor.int(memory_format=torch.preserve_format) → Tensor
    """
    assert _unwrap_value(memory_format) in (None, torch.preserve_format)
    annos = ['* -> *']
    return IRDimops(Int, 'int', signature, annos, [input])


def Float(input, memory_format=None, signature = None):
    """
    Tensor.float(memory_format=torch.preserve_format) → Tensor
    """
    assert _unwrap_value(memory_format) in (None, torch.preserve_format)
    annos = ['* -> *']
    return IRDimops(Float, 'float', signature, annos, [input])


def Bool(input, memory_format=None, signature = None):
    """
    torch.Tensor.bool(memory_format=torch.preserve_format)
    """
    assert _unwrap_value(memory_format) in (None, torch.preserve_format)
    annos = ['* -> *']
    return IRDimops(Bool, 'bool', signature, annos, [input])


def Fill(input, value, signature = None):
    """
    torch.Tensor.fill_(value)
    """
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_ou = copy.copy(edim_in)
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(Fill, 'fill', signature, [anno], [input], value=value)


def MaskedFill(input, mask, value, signature = None):
    """
    torch.Tensor.masked_fill_(mask, value)
    """
    # The mask broadcasts to the input as in elementwise ops, aligned from the last dim.
    # Pairing the dims from the first one is wrong for a mask with fewer dims:
    # a causal (s, s) mask on (b, 1, s, s) scores gets `a b c d, a b -> a b c d`,
    # which fails the shape check at compile time.
    # `_handle_broadcast` also freezes the input dims where a dynamic mask dim is traced as 1,
    # as such a dim may not broadcast at runtime.
    edim_in0, edim_in1, edim_ou = _handle_broadcast(input, mask)
    anno = OpAnno.create_op_str([edim_in0, edim_in1], [edim_ou])
    return IRDimops(MaskedFill, 'masked_fill', signature, [anno], [input, mask], value=value)


def _dynamic_arg_objects(*args) -> List[IRObject]:
    """Dynamic IRObjects in (possibly nested) arguments, e.g. a dynamic stride or pad size."""
    return [o for o in IR.get_objects(list(args)) if not isinstance(o, IRTensor) and not o.is_constant]


def _dynamic_spatial_dims(
    input: IRTensor, in_sizes: List[int], out_sizes: List[int], args: List[Any], same_size: bool = False,
    affine: Optional[List[Tuple[int, int, int, int]]] = None,
) -> Tuple[List[str], List[str], List[Optional[ValueTrack]]]:
    """Annotations and output tracks of the trailing spatial dims of a conv-like op.

    An output spatial dim is computed from the input spatial dim and the size arguments (stride, padding, ...),
    so it is dynamic when either of them is dynamic.
    Its annotation is '?' then, as a number would only hold for the traced length.

    Args:
        same_size: the output spatial dims equal the input ones (e.g. `padding='same'`),
            so a dynamic output dim reuses the input track.
        affine: `(m, a, d, b)` of each dim, whose output length is `(length * m + a) // d + b`
            with constant size arguments, recorded as the `ValueTrack.sym_expr` of a dynamic output dim.

    Returns:
        input annotations, output annotations,
        and the output tracks (None for a constant dim).
    """
    in_tracks = input.dim_tracks[-len(in_sizes):]
    arg_deps = _dynamic_arg_objects(*args)
    in_annos = ['?' if not dt.is_constant else str(size) for dt, size in zip(in_tracks, in_sizes)]
    out_annos, out_tracks = [], []
    for k, (dt, in_size, size) in enumerate(zip(in_tracks, in_sizes, out_sizes)):
        if dt.is_constant and not arg_deps:
            out_annos.append(str(size))
            out_tracks.append(None)
        elif same_size and not arg_deps:
            out_annos.append('?')
            out_tracks.append(dt)
        else:
            out_annos.append('?')
            vt = ValueTrack.new([dt] + arg_deps)
            if affine is not None and not arg_deps:
                # (length * m + a) // d + b
                m, a, d, b = affine[k]
                expr = SymExpr.op('mul', SymExpr.dim(input, len(input.shape) - len(in_sizes) + k), m)
                expr = SymExpr.op('add', SymExpr.op('floordiv', SymExpr.op('add', expr, a), d), b)
                _set_sym_expr(vt, expr)
            out_tracks.append(vt)
    return in_annos, out_annos, out_tracks


@_ignore_anno_if_dynamic('dim')
def Topk(input, k, dim=None, largest=True, sorted=True, *, out=None, signature = None):
    """
    torch.topk(input, k, dim=None, largest=True, sorted=True, *, out=None)
    """
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_ou = copy.copy(edim_in)
    k_val = _unwrap_value(k)
    dim_val = _unwrap_value(dim)
    topk_dim = (-1 if dim_val is None else dim_val) % len(input.shape)
    is_dyn_k = isinstance(k, IRObject) and not k.is_constant
    edim_in[topk_dim] += '^'
    edim_ou[topk_dim] = '?' if is_dyn_k else str(k_val)
    anno = OpAnno.create_op_str([edim_in], [edim_ou, edim_ou])
    op = IRDimops(Topk, 'topk', signature, [anno], [input], k=k, dim=dim, largest=largest, sorted=sorted)
    if is_dyn_k:
        # the topk dim has length k
        out_shape = list(input.shape)
        out_shape[topk_dim] = k_val
        for idx in range(2):
            _set_output_dim_tracks(op, out_shape, {topk_dim: k.value_track}, idx)
    return op


@_ignore_anno_if_dynamic('as_tuple')
def Nonzero(input, *, out=None, as_tuple=False, signature = None):
    """
    torch.nonzero(input, *, out=None, as_tuple=False)
    """
    edim_in = ShapeAnno.create_shape_str(input.shape, reduction="^")
    # only the number of nonzero elements is unknown, which depends on the input data
    if _unwrap_value(as_tuple):
        edim_ou = list(['?'] for _ in range(len(input.shape)))
    else:
        edim_ou = [['?', str(len(input.shape))]]
    anno = OpAnno.create_op_str([edim_in], edim_ou)
    return IRDimops(Nonzero, 'nonzero', signature, [anno], [input], as_tuple=as_tuple, data_dependent_shape=True)


def Where(condition, input=None, other=None, *, out=None, signature = None):
    """
    torch.where
    """
    assert isinstance(condition, IRTensor)
    if input is None and other is None or \
        (input is IRObject and input.value is None) and (other is IRObject and other.value is None):
        return Nonzero(condition, as_tuple=True, signature = 'torch.nonzero')
    if input is None or other is None:
        raise ValueError("Both input and other must be provided together")
    if isinstance(input, IRTensor) and isinstance(other, IRTensor):
        (edim_in0, edim_in1, edim_in2), edim_out = _handle_broadcast_multi([condition, input, other])
    elif isinstance(input, IRTensor) and len(input.shape) > 0 and not (len(input.shape) == 1 and input.shape[0] == 1):
        edim_in0, edim_in1, edim_out = _handle_broadcast(condition, input)
        edim_in2 = ['?']
    elif isinstance(other, IRTensor) and len(other.shape) > 0 and not (len(other.shape) == 1 and other.shape[0] == 1):
        edim_in0, edim_in2, edim_out = _handle_broadcast(condition, other)
        edim_in1 = ['?']
    else:
        edim_in0 = ShapeAnno.create_shape_str(condition.shape)
        edim_in1, edim_in2 = ['?'], ['?']
        edim_out = copy.copy(edim_in0)

    annos = [OpAnno.create_op_str([edim_in0, edim_in1, edim_in2], [edim_out])]
    return IRDimops(Where, 'where', signature, annos, [condition, input, other])


def CubeLayerNorm(input, weight=None, bias=None, normalized_shape=None, eps=1e-05, signature = None):
    """
    nnscaler.runtime.function.layer_norm(input, weight, bias, normliazed_shape, eps)
    """
    signature = 'nnscaler.runtime.function.layer_norm'
    assert not (weight is None and bias is not None), f"Not support for None of weight and parameter of bias"
    letters = iter(string.ascii_lowercase)
    einput = ShapeAnno.create_shape_str(input.shape, iterator=letters)
    eoutput = copy.copy(einput)
    ndims = len(input.shape)
    norm_shape_val = _unwrap_value(normalized_shape)
    norm_ndims = 1 if isinstance(norm_shape_val, int) else len(norm_shape_val)
    for dim in range(norm_ndims):
        einput[ndims-1-dim] += '^'
        eoutput[ndims-1-dim] += '^'
    einputs, inputs = [einput], [input]
    kwargs = {}
    if weight is not None:
        eweight = ShapeAnno.create_shape_str(weight.shape, reduction='^', iterator=letters)
        einputs.append(eweight)
        inputs.append(weight)
    else:
        kwargs['weight'] = weight
    if bias is not None:
        ebias = ShapeAnno.create_shape_str(bias.shape, reduction='^', iterator=letters)
        einputs.append(ebias)
        inputs.append(bias)
    else:
        kwargs['bias'] = bias
    anno = OpAnno.create_op_str(einputs, [eoutput])
    kwargs['normalized_shape'] = normalized_shape
    kwargs['eps'] = eps
    return IRDimops(CubeLayerNorm, 'layernorm', signature, [anno], inputs, **kwargs)


def LayerNorm(input, normalized_shape, weight=None, bias=None, eps=1e-05, signature = None):
    """
    torch.nn.functional.layer_norm(input, normliazed_shape, weight=None, bias=None, eps)
    """
    return CubeLayerNorm(input, weight, bias, normalized_shape, eps, signature=signature)


@_ignore_anno_if_dynamic('dim', 'keepdim')
def Norm(input, p='fro', dim=None, keepdim=False, out=None, dtype=None, signature=None):
    assert _unwrap_value(dtype) is None, "Currently Norm only support dtype=None"
    einput = ShapeAnno.create_shape_str(input.shape)
    eoutput = copy.copy(einput)
    kwargs = {
        'p': p,
        'dim': dim,
        'keepdim': keepdim,
        'out': out,
        'dtype': dtype,
    }
    dim_val = _unwrap_value(dim)
    keepdim_val = _unwrap_value(keepdim)
    if dim_val is None:
        einput = [edim + '^' for edim in einput]
        anno = OpAnno.create_op_str([einput], [['1']])
        return IRDimops(Norm, 'norm', signature, [anno], [input], **kwargs)
    else:
        dims = (dim_val,) if isinstance(dim_val, int) else tuple(dim_val)
        for dimidx in dims:
            einput[dimidx] += '^'
        if keepdim_val:
            for dimidx in dims:
                eoutput[dimidx] = '1'
        else:
            sort_dim = sorted(d % len(input.shape) for d in dims)
            for dimidx in sort_dim[::-1]:
                eoutput.pop(dimidx)
            if not eoutput:
                eoutput = ['1']
        anno = OpAnno.create_op_str([einput], [eoutput])
        return IRDimops(Norm, 'norm', signature, [anno], [input], **kwargs)


@_ignore_anno_if_dynamic('dim', 'keepdim')
def Sum(input, dim=None, keepdim=False, *, dtype=None, signature = None):
    """
    torch.sum(input, *, dtype=None) -> Tensor
    torch.sum(input, dim, keepdim=False, *, dtype=None) -> Tensor

    @note troch.sum is overrided by two signatures, which may lead mismatch in torch.jit.script:
        may get (input, dtype) as input
    """
    assert _unwrap_value(dtype) is None, "Currently Sum only support dtype=None"
    einput = ShapeAnno.create_shape_str(input.shape)
    eoutput = copy.copy(einput)
    dim_val = _unwrap_value(dim)
    keepdim_val = _unwrap_value(keepdim)
    if dim_val is None:
        einput = [edim + '+' for edim in einput]
        anno = OpAnno.create_op_str([einput], [['1']])
        return IRDimops(Sum, 'sum', signature, [anno], [input], dim=dim, keepdim=keepdim)
    else:
        dims = (dim_val,) if isinstance(dim_val, int) else tuple(dim_val)
        for dimidx in dims:
            einput[dimidx] += '+'
        if keepdim_val:
            for dimidx in dims:
                eoutput[dimidx] = '1'
        else:
            sort_dim = sorted(d % len(input.shape) for d in dims)
            for dimidx in sort_dim[::-1]:
                eoutput.pop(dimidx)
            # handle the case of scalar tensor output
            if not eoutput:
                eoutput = ['1']
        anno = OpAnno.create_op_str([einput], [eoutput])
        return IRDimops(Sum, 'sum', signature, [anno], [input], dim=dim, keepdim=keepdim)


@_ignore_anno_if_dynamic('dim', 'keepdim')
def TorchAny(input, dim=None, keepdim=False, *, out=None, signature = None):
    """
    torch.any(input) -> Tensor
    torch.any(input, dim, keepdim=False, *, out=None) -> Tensor
    """
    einput = ShapeAnno.create_shape_str(input.shape, '^')
    dim_value = _unwrap_value(dim)
    if dim_value is None:
        anno = OpAnno.create_op_str([einput], [['1']])
        # Compatibility with older torch: `torch.any(x, dim=None)` fails on torch 2.1
        # (it takes None as a dim name), while torch 2.9 and later accept it.
        # So without a dim (`x.any()` or a constant `dim=None`), the op is emitted as `torch.any(x)`.
        # A dim given as an IRObject (e.g. a dynamic dim traced as None) is still passed,
        # so the generated code takes its runtime value.
        kwargs = {'dim': dim, 'keepdim': keepdim} if isinstance(dim, IRObject) else {}
        return IRDimops(TorchAny, 'any', signature, [anno], [input], **kwargs)
    else:
        eoutput = copy.copy(einput)
        keepdim_value = _unwrap_value(keepdim)
        if keepdim_value:
            eoutput[dim_value] = '1'
        else:
            eoutput.pop(dim_value)
            if not eoutput:
                eoutput = ['1']
        anno = OpAnno.create_op_str([einput], [eoutput])
        return IRDimops(TorchAny, 'any', signature, [anno], [input], dim=dim, keepdim=keepdim)


@_ignore_anno_if_dynamic('dim', 'keepdim')
def Mean(input, dim=None, keepdim=False, *, dtype=None, signature = None):
    """
    torch.mean(input, *, dtype=None)
    torch.mean(input, dim=None, keepdim=False, *, dtype=None)
    torch.Tensor.mean(input, dim=None, keepdim=False, *, dtype=None)
    """
    assert _unwrap_value(dtype) is None
    einput = ShapeAnno.create_shape_str(input.shape)
    eoutput = copy.copy(einput)
    dim_val = _unwrap_value(dim)
    keepdim_val = _unwrap_value(keepdim)
    if dim_val is not None:
        dims = (dim_val,) if isinstance(dim_val, int) else tuple(dim_val)
        dims = tuple(d % len(input.shape) for d in dims)
        for d in sorted(dims, reverse=True):
            einput[d] += '^'
            if keepdim_val:
                eoutput[d] = '1'
            else:
                eoutput.pop(d)
        if not eoutput:
            eoutput = ['1']
    else:
        eoutput = ['1']
        einput = [edim + '^' for edim in einput]
    anno = OpAnno.create_op_str([einput], [eoutput])
    return IRDimops(Mean, 'mean', signature, [anno], [input], dim=dim, keepdim=keepdim)


@_ignore_anno_if_dynamic('dim0', 'dim1')
def Transpose(input, dim0, dim1, signature = None):
    """
    out = torch.transpose(tensor, dim0, dim1)
    """
    dim0_val, dim1_val = _unwrap_value(dim0), _unwrap_value(dim1)
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_ou = copy.copy(edim_in)
    edim_ou[dim0_val], edim_ou[dim1_val] = edim_ou[dim1_val], edim_ou[dim0_val]
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(Transpose, 'transpose', signature, [anno], [input],
                    dim0=dim0, dim1=dim1)


@_ignore_anno_if_dynamic('dim')
def Split(tensor, split_size_or_sections, dim = 0, signature = None):
    """
    torch.functional.split(tensor, split_size_or_sections, dim=0) -> List[Tensor]
    """
    dim_val = _unwrap_value(dim) % len(tensor.shape)
    dim_track = tensor.dim_tracks[dim_val]
    is_dyn_dim = not dim_track.is_constant
    unwrap_split_size = _unwrap_value(split_size_or_sections)
    # output tracks of the split dim given by dynamic sizes (None: from the annotation)
    out_tracks: List[Optional[ValueTrack]] = []
    if isinstance(unwrap_split_size, int):
        sections = [unwrap_split_size for _ in range(tensor.shape[dim_val] // unwrap_split_size)]
        if tensor.shape[dim_val] % unwrap_split_size != 0:
            sections.append(tensor.shape[dim_val] % unwrap_split_size)
        size_deps = _dynamic_arg_objects(split_size_or_sections)
        if size_deps:
            if not is_dyn_dim or not _is_computed_from(split_size_or_sections, dim_track):
                # The number of outputs changes with a dynamic split size,
                # unless it scales with the (dynamic) dim, e.g. `x.size(1) // 2`.
                _check_fixed_num_outputs('split', [split_size_or_sections], dim_val)
            # full chunks have the split size, the remainder depends on the dim as well
            size_track = split_size_or_sections.value_track
            out_tracks = [size_track] * (tensor.shape[dim_val] // unwrap_split_size)
            if len(out_tracks) < len(sections):
                out_tracks.append(ValueTrack.new([dim_track] + size_deps))
        elif is_dyn_dim:
            # The number of outputs is fixed at trace time,
            # while it changes with a dynamic dim length for a constant split size.
            # It is only a warning: the dim may not change that much at runtime
            # (a dim marked dynamic is not always so, and an inferred one can be conservative),
            # and a changed number of outputs fails loudly when they are unpacked.
            # A dynamic split size (e.g. `x.size(1) // 2`) usually scales with the dim and gives no warning.
            _logger.warning(
                f"split of dynamic dimension {dim_val} by a constant split size {unwrap_split_size} "
                f"has the traced number of outputs, which fails at runtime if the dimension length changes it. "
                f"A split size computed from the dimension keeps the number, "
                f"e.g. `x.split((x.size({dim_val}) + 1) // 2, {dim_val})` for 2 chunks."
            )
    else:
        sections = list(unwrap_split_size)
        is_whole_ir = isinstance(split_size_or_sections, IRObject)
        if is_whole_ir:
            # A dynamic whole-container sections object (e.g. a graph input list) can change length at runtime.
            _check_fixed_num_outputs('split', [split_size_or_sections], dim_val)
            whole_deps = [split_size_or_sections] if not split_size_or_sections.is_constant else []
            out_tracks.extend(ValueTrack.new(whole_deps) if whole_deps else None for _ in sections)
        else:
            # A plain list/tuple has a fixed number of outputs at compile time (len(sections)).
            for raw in split_size_or_sections:
                if isinstance(raw, IRObject) and not raw.is_constant:
                    out_tracks.append(raw.value_track)  # the output has the length of this section
                else:
                    out_tracks.append(None)
    out_tracks += [None] * (len(sections) - len(out_tracks))
    assert sum(sections) == tensor.shape[dim_val]
    edim_in = ShapeAnno.create_shape_str(tensor.shape)
    edim_ous = [copy.copy(edim_in) for _ in sections]
    edim_in[dim_val] = '?' if is_dyn_dim else str(tensor.shape[dim_val])
    # For an integer split size on a dynamic dim, chunk lengths can shrink at runtime (e.g. remainder chunk).
    # For a list/tuple of sections, each constant section keeps its exact length at runtime.
    is_int_split = isinstance(unwrap_split_size, int)
    for edim_ou, dimlen, vt in zip(edim_ous, sections, out_tracks):
        edim_ou[dim_val] = '?' if vt is not None or (is_dyn_dim and is_int_split) else str(dimlen)
    anno = OpAnno.create_op_str([edim_in], edim_ous)
    op = IRDimops(Split, 'split', signature, [anno], [tensor], split_size_or_sections=split_size_or_sections, dim=dim)
    for idx, (dimlen, vt) in enumerate(zip(sections, out_tracks)):
        out_shape = list(tensor.shape)
        out_shape[dim_val] = dimlen
        _set_output_dim_tracks(op, out_shape, {dim_val: vt}, idx)
    return op


def Contiguous(input, memory_format = None, signature = None):
    """
    torch.Tensor.contiguous(Tensor self) -> Tensor
    """
    assert _unwrap_value(memory_format) in (None, torch.contiguous_format)
    anno = ['* -> *']
    signature = 'torch.Tensor.contiguous'
    return IRDimops(Contiguous, 'contiguous', signature, anno, [input])


class _SymLen:
    """A length represented as `coef * prod(sym ** power)` for provable grouping in view / reshape.

    Each symbol is an unknown dynamic length:
    - a `value_id` (int): the length of a dynamic dim or an IRObject (shared by equal tracks);
    - a `sym_expr` tuple (e.g. `('add', '#b', -1)`): a non-product sub-expression;
    - a non-track tuple (e.g. `('size', k)`, `('neg1',)`, `('shard', dim)`):
      an entry of a dynamic size object, an unresolved -1, or a partitioned dynamic dim.
    A constant length has `syms == {}` and `coef == length`.
    """
    __slots__ = ('coef', 'syms')

    def __init__(self, coef: int = 1, syms: Optional[Dict[Any, int]] = None):
        self.coef = coef
        self.syms = {s: n for s, n in (syms or {}).items() if n}

    @staticmethod
    def of_track(track: ValueTrack, value: int) -> '_SymLen':
        if track.is_constant:
            return _SymLen(value)
        if track.sym_expr is not None:
            # e.g. a dim merged from (b, s) by a view is b * s (see `ValueTrack.sym_expr`)
            return _SymLen.of_expr(track.sym_expr)
        return _SymLen(1, {track.value_id: 1})

    @staticmethod
    def of_dim(tensor: IRTensor, dim: int) -> '_SymLen':
        """The length of a dim of an input tensor.

        A partitioned dynamic dim is a new symbol, not related to any other length:
        its track describes the full dim (see rule 9),
        e.g. a shard of length b of a `2 * b` dim would be inferred to have length 2 * b,
        and the annotation would not match the shard.
        A constant dim has its shard length directly, so nested partitioning still works.
        """
        dt = tensor.dim_tracks[dim]
        if dt.is_constant:
            return _SymLen(tensor.shape[dim])
        if tensor.is_partitioned_dim(dim):
            return _SymLen(1, {('shard', dim): 1})
        return _SymLen.of_track(dt, tensor.shape[dim])

    @staticmethod
    def of_expr(expr: Any) -> '_SymLen':
        """The product form of a `ValueTrack.sym_expr`.

        Products and exact divisions by constants are expanded,
        and other sub-expressions (e.g. `s - 1`) are symbols themselves, keyed by the expressions.
        So `(s - 1) * 8` is still 8 times a symbol, which a following `view(b, s - 1, 8)` can match,
        and two `x[:, 1:]` of the same x have the same symbol.
        """
        if isinstance(expr, int):
            return _SymLen(expr)
        if isinstance(expr, str) and expr.startswith('#'):
            return _SymLen(1, {int(expr[1:]): 1})
        lhs, rhs = _SymLen.of_expr(expr[1]), _SymLen.of_expr(expr[2])
        if expr[0] == 'mul':
            return lhs * rhs
        if expr[0] == 'floordiv' and rhs.is_constant:
            quotient = lhs / rhs
            if quotient is not None:
                return quotient
        return _SymLen(1, {expr: 1})

    def to_expr(self) -> Any:
        """The `ValueTrack.sym_expr` of this length, None if it has a symbol not related to a track."""
        def _expr_of_sym(k):
            if isinstance(k, int):
                return f'#{k}'
            # a sub-expression from `of_expr`, otherwise a symbol of `_reshape_anno` not related to a track
            return k if k[0] in SymExpr.OPS else None

        exprs = [_expr_of_sym(k) for k in self.syms]
        if any(e is None for e in exprs):
            return None
        expr = None
        for k, e in sorted(zip(self.syms, exprs), key=lambda ke: repr(ke[0])):
            for _ in range(self.syms[k]):
                expr = e if expr is None else SymExpr.op('mul', expr, e)
        return self.coef if expr is None else SymExpr.op('mul', expr, self.coef)

    @property
    def is_constant(self) -> bool:
        return not self.syms

    def __mul__(self, other: '_SymLen') -> '_SymLen':
        syms = dict(self.syms)
        for s, n in other.syms.items():
            syms[s] = syms.get(s, 0) + n
        return _SymLen(self.coef * other.coef, syms)

    def __eq__(self, other) -> bool:
        return isinstance(other, _SymLen) and self.coef == other.coef and self.syms == other.syms

    def __truediv__(self, other: '_SymLen') -> Optional['_SymLen']:
        """The exact quotient, or None if `other` does not divide `self`."""
        if other.coef == 0 or self.coef % other.coef != 0:
            return None
        syms = dict(self.syms)
        for s, n in other.syms.items():
            if syms.get(s, 0) < n:
                return None
            syms[s] -= n
        return _SymLen(self.coef // other.coef, syms)

    @staticmethod
    def prod(lens: Iterable['_SymLen']) -> '_SymLen':
        result = _SymLen(1)
        for length in lens:
            result = result * length
        return result


def _exact_floordiv_syms(in_syms: List['_SymLen'], ou_syms: List['_SymLen']) -> Tuple[List['_SymLen'], List['_SymLen']]:
    """Take the divisions of a view / reshape size without -1 as exact, if it is implied.

    E.g. `x.view(b, h // 4, 4, w // 4, 4, c)` (window partition) on (b, h, w, c):
    the numbers of elements are equal at runtime (otherwise the view fails),
    and `(h // 4) * 4 <= h` (similarly for w),
    so if they are equal when the divisions are exact, all the divisions must be exact.
    Then h is `4 * (h // 4)`, and the groups can be proved.
    This needs the divisions only in the size entries (multiplied, as in a product),
    and no -1, which would take the remainder (e.g. `x.view(b, h // 4, 4, -1)`).
    """
    divisions: Dict[int, Tuple[int, Any]] = {}  # value id of the divided track -> (divisor, the division)
    conflicts = set()
    for sym in ou_syms:
        for k in sym.syms:
            if isinstance(k, tuple) and k[0] == 'floordiv' and isinstance(k[2], int) and k[2] > 0 \
                    and isinstance(k[1], str) and k[1].startswith('#'):
                vid = int(k[1][1:])
                if vid not in divisions:
                    divisions[vid] = (k[2], k)
                elif divisions[vid] != (k[2], k):
                    conflicts.add(vid)
    for vid in conflicts:
        divisions.pop(vid)
    # Bail out if `in_syms` already contains any division symbol `k`:
    # the exact-division proof relies on substitution only shrinking `in_syms` (`d * (h // d) <= h`)
    # against unshrunk `h // d` factors on the output side.
    if not divisions or any(k in sym.syms for sym in in_syms for _, k in divisions.values()):
        return in_syms, ou_syms

    def _subst(sym: '_SymLen') -> '_SymLen':
        coef, syms = sym.coef, {}
        for k, n in sym.syms.items():
            if k in divisions:
                divisor, division = divisions[k]
                coef *= divisor ** n
                k = division
            syms[k] = syms.get(k, 0) + n
        return _SymLen(coef, syms)

    new_in, new_ou = [_subst(s) for s in in_syms], [_subst(s) for s in ou_syms]
    if _SymLen.prod(new_in) == _SymLen.prod(new_ou):
        return new_in, new_ou
    return in_syms, ou_syms


def _reshape_size_entries(size: Any) -> Tuple[List[Any], Optional[IRObject]]:
    """The entries of a view / reshape size, and the size object if it is given as a whole."""
    if isinstance(size, IRObject):
        return list(size.value), size
    return list(size), None


def _reshape_anno(
    input: IRTensor, size: Any, kwarg_name: str,
) -> Tuple[str, List[TransformRule], Dict[int, ValueTrack], List[int]]:
    """Create the annotation and transform rules of view / reshape.

    The input dims and output dims are split into groups with equal numbers of elements,
    e.g. (10, 12, 16, 18) -> (10, 2, 3, 32, 18) gives ([10], [10]), ([12, 16], [2, 3, 32]), ([18], [18]).
    The first dims of a group can be partitioned together,
    breaking the larger one into inner dims when their ratio is a constant,
    e.g. `a (b 6) 16 c -> a b 3 32 c`.
    Constant 1's at the start of a group are skipped,
    e.g. (2, 16, 32, 32) -> (1, 32, 32, 32) gives `a 16 b c -> 1 (a 16) b c`.

    With dynamic dims, the traced lengths can match by chance,
    e.g. `x.view(n, -1, 8)` on a static (2, 6, 8) with n traced as 2,
    so the rules use provable lengths (`_SymLen`) instead of the traced ones:
    1. A group boundary (where the traced numbers of elements before it are equal) is used
       only if the provable numbers of elements before it, or after it, are equal on both sides.
       Groups between such boundaries have equal numbers of elements at runtime.
    2. The first dims of a group are partitioned together only if their provable ratio is a constant.
       Partitioning both by the same number keeps the numbers of elements equal.
       A group with a single dim on each side is always aligned.
    3. A -1 entry is constant only if the dynamic symbols cancel out in its provable length.
    4. A partitioned output dim must have a size entry that can be rewritten for the partitioned length
       (see `rewritable` below), otherwise its identifier is frozen.
       Otherwise `satisfy` returns True for the dim but the modifier fails in `instantiate`,
       which fails the compilation with policies (including autodist) that choose partitions by `satisfy`.
    Static models give the same groups and annotations as the traced lengths alone.

    Limitation: a partitioned dynamic entry is rewritten to -1,
    so a partitioned op cannot be partitioned again on another dynamic entry,
    e.g. `x.view(b, s, 4, 8)` partitioned on b gives `(-1, s, 4, 8)`, where s is frozen.

    Returns:
        the annotation, the transform rules,
        the tracks of the dynamic output dims (output dim -> track, see `_set_output_dim_tracks`),
        and the output shape with -1 resolved.
    """
    from functools import reduce
    from operator import mul

    in_shape = list(input.shape)
    in_tracks = list(input.dim_tracks)
    entries, whole_size = _reshape_size_entries(size)
    is_whole_size_dynamic = whole_size is not None and not whole_size.is_constant
    if not in_shape or not entries:
        # scalar tensor, no need to partition
        return '1 -> 1', [], {}, [_unwrap_value(d) for d in entries]

    neg1_idx = first_or((k for k, d in enumerate(entries) if _unwrap_value(d) == -1), None)
    ou_shape = [_unwrap_value(d) for d in entries]
    nele = reduce(mul, in_shape)
    if neg1_idx is not None:
        ou_shape[neg1_idx] = nele // (-reduce(mul, ou_shape))
    if nele != reduce(mul, ou_shape):
        raise ValueError(f"shape mismatch: {in_shape}, {ou_shape}")

    in_syms = [_SymLen.of_dim(input, k) for k in range(len(in_shape))]
    ou_syms: List[Optional[_SymLen]] = []
    for k, d in enumerate(entries):
        if k == neg1_idx:
            ou_syms.append(None)  # resolved below
        elif isinstance(d, IRObject):
            ou_syms.append(_SymLen.of_track(d.value_track, d.value))
        elif is_whole_size_dynamic:
            # an entry of a dynamic size object is not related to any track
            ou_syms.append(_SymLen(1, {('size', k): 1}))
        else:
            ou_syms.append(_SymLen(d))
    if neg1_idx is not None:
        others = _SymLen.prod(s for k, s in enumerate(ou_syms) if k != neg1_idx)
        # None if not divisible: the -1 is dynamic and not related to any track
        ou_syms[neg1_idx] = _SymLen.prod(in_syms) / others
    if neg1_idx is None:
        in_syms, ou_syms = _exact_floordiv_syms(in_syms, ou_syms)
    neg1_unknown = neg1_idx is not None and ou_syms[neg1_idx] is None
    if neg1_unknown:
        ou_syms[neg1_idx] = _SymLen(1, {('neg1',): 1})
    is_in_dyn = [not s.is_constant for s in in_syms]
    is_ou_dyn = [not s.is_constant for s in ou_syms]

    # rule 1: the provable group boundaries
    n_in, n_ou = len(in_shape), len(ou_shape)
    def _prefix(lens, k): return _SymLen.prod(lens[:k])
    def _suffix(lens, k): return _SymLen.prod(lens[k:])
    in_prefix = [reduce(mul, in_shape[:i], 1) for i in range(n_in + 1)]
    ou_prefix = [reduce(mul, ou_shape[:j], 1) for j in range(n_ou + 1)]

    def _provable(i: int, j: int) -> bool:
        # `('neg1',)` never appears in `in_syms`, so any side containing an unknown -1 naturally compares False.
        return _prefix(in_syms, i) == _prefix(ou_syms, j) or _suffix(in_syms, i) == _suffix(ou_syms, j)

    boundaries = [(0, 0)]
    for i in range(n_in + 1):
        for j in range(n_ou + 1):
            if in_prefix[i] != ou_prefix[j] or (i, j) == (0, 0):
                continue
            last_i, last_j = boundaries[-1]
            if i >= last_i and j >= last_j and _provable(i, j):
                boundaries.append((i, j))
    assert boundaries[-1] == (n_in, n_ou)

    neg1_constant = neg1_idx is not None and not is_ou_dyn[neg1_idx]

    def rewritable(j: int) -> bool:
        """Whether the size entry of output dim `j` can be rewritten for a partitioned length.

        A number is divided, and a -1 infers the partitioned length.
        A dynamic object is replaced by -1, which needs the other -1 (if any) to be a constant,
        so that it can be replaced by its value.
        A dynamic size object for the whole size is a single runtime value,
        whose entries cannot be rewritten.
        """
        if is_whole_size_dynamic:
            return False
        d = entries[j]
        if j == neg1_idx or not isinstance(d, IRObject) or d.is_constant:
            return True
        return neg1_idx is None or neg1_constant

    letters = iter(string.ascii_lowercase)
    in_anno: List[str] = []
    ou_anno: List[str] = []
    # (input dim, output dim) of each partitionable pair
    pairs: List[Tuple[int, int]] = []

    def _plain_in(i: int) -> str:
        return '?' if is_in_dyn[i] else str(in_shape[i])

    def _plain_ou(j: int) -> str:
        return '?' if is_ou_dyn[j] else str(ou_shape[j])

    # (i0, i1) and (j0, j1) are the boundaries of the current group of input and output dims respectively,
    # which can be annotated independently within this group.
    for (i0, j0), (i1, j1) in zip(boundaries[:-1], boundaries[1:]):
        # skip constant 1's at the start of the group
        while i0 < i1 and not is_in_dyn[i0] and in_shape[i0] == 1:
            in_anno.append('1')
            i0 += 1
        while j0 < j1 and not is_ou_dyn[j0] and ou_shape[j0] == 1:
            ou_anno.append('1')
            j0 += 1
        if i0 == i1 or j0 == j1:
            # The other side has only 1's,
            # so the dims left on this side (e.g. dynamic dims traced as 1) are 1 at runtime as well.
            in_anno.extend(_plain_in(i) for i in range(i0, i1))
            ou_anno.extend(_plain_ou(j) for j in range(j0, j1))
            continue

        in_rest, ou_rest = range(i0 + 1, i1), range(j0 + 1, j1)
        if len(ou_rest) == 0 and len(in_rest) > 0:
            # Input dims merged into a single output dim, e.g. `(b, s, 4) -> (b * s * 4,)`:
            # the output dim is exactly their product, since the group has equal numbers of elements.
            # Dynamic ones get frozen identifiers, so the output dim refers to them in its annotation
            # (`a b^ 4 -> (a b^ 4)`) and depends on them,
            # instead of a number that only holds for the traced length.
            can_split = rewritable(j0) and in_shape[i0] != 1
            # Freeze identifiers that cannot be rewritten or are traced as 1 (still shared to relate dims).
            letter = next(letters) if can_split else next(letters) + '^'
            rest_annos = [next(letters) + '^' if is_in_dyn[i] else str(in_shape[i]) for i in in_rest]
            # Merge only adjacent static dims (dropping 1's) so the hidden dim keeps the exact input dim order.
            merged = [letter]
            static_run = 1
            for a, i in zip(rest_annos, in_rest):
                if is_in_dyn[i]:
                    if static_run != 1:
                        merged.append(str(static_run))
                        static_run = 1
                    merged.append(a)
                else:
                    static_run *= in_shape[i]
            if static_run != 1:
                merged.append(str(static_run))
            in_anno.extend([letter] + rest_annos)
            ou_anno.append(f"({' '.join(merged)})")
            if can_split:
                pairs.append((i0, j0))
            continue

        # rule 2: the provable ratio of the first dims,
        # from the first dims themselves, or from the rest of the group (which has the inverse ratio).
        # `ratio = (in_inner, out_inner)`: inner factors of the input / output first dims
        # when factored around a shared identifier `letter` (at least one is 1),
        # e.g. `(6, 1)` gives `(a 6) -> a`, `(1, 6)` gives `a -> (a 6)`.
        ratio = None
        if len(in_rest) == 0 and len(ou_rest) == 0:
            ratio = (1, 1)
        else:
            if neg1_unknown and neg1_idx == j0:
                first_in = _SymLen.prod(ou_syms[j] for j in ou_rest)
                first_ou = _SymLen.prod(in_syms[i] for i in in_rest)
            else:
                first_in, first_ou = in_syms[i0], ou_syms[j0]
            larger = first_in / first_ou
            smaller = first_ou / first_in
            if larger is not None and larger.is_constant:
                ratio = (larger.coef, 1)
            elif smaller is not None and smaller.is_constant:
                ratio = (1, smaller.coef)
            elif larger is not None and in_shape[i0] > ou_shape[j0]:
                # The first input dim splits into the first output dim times a dynamic length,
                # e.g. `(b * s, d) -> (b, s, d)`, annotated as `(a 6) d -> a ? d` with s traced as 6.
                # The traced number only gives the inner length of the input dim at trace time:
                # the tracker does not change input dims,
                # and the dynamic output dims are '?' with their own tracks (see `ou_tracks`),
                # so no constant is derived from it.
                # Partitioning `a` splits the input dim into contiguous parts at runtime as well.
                # The other direction would need a dynamic inner length on the output dim,
                # which the tracker would take as a constant.
                ratio = (in_shape[i0] // ou_shape[j0], 1)
        if ratio is None:
            in_anno.extend(_plain_in(i) for i in range(i0, i1))
            ou_anno.extend(_plain_ou(j) for j in range(j0, j1))
            continue
        can_split = rewritable(j0) and (in_shape[i0] // ratio[0]) != 1
        letter = next(letters) if can_split else next(letters) + '^'
        in_anno.append(letter if ratio[0] == 1 else f'({letter} {ratio[0]})')
        ou_anno.append(letter if ratio[1] == 1 else f'({letter} {ratio[1]})')
        if can_split:
            pairs.append((i0, j0))
        in_anno.extend(_plain_in(i) for i in in_rest)
        ou_anno.extend(_plain_ou(j) for j in ou_rest)

    rules: List[TransformRule] = []
    for i, j in pairs:
        def modifier(kwargs: Dict, idx, dim, num: int, subnode_idx: int, j=j) -> Dict:
            kwargs = dict(**kwargs)
            new_size = list(_reshape_size_entries(kwargs[kwarg_name])[0])
            d = new_size[j]
            if j == neg1_idx:
                pass
            elif not isinstance(d, IRObject):
                new_size[j] = d // num
            elif d.is_constant:
                new_size[j] = d.value // num
            else:
                # Let PyTorch infer the partitioned dynamic length,
                # instead of baking a trace-time value.
                if neg1_idx is not None:
                    assert neg1_constant, 'checked by rewritable'
                    new_size[neg1_idx] = ou_shape[neg1_idx]
                new_size[j] = -1
            kwargs[kwarg_name] = tuple(new_size)
            return kwargs

        rules.append(TransformRule([DimopSplit.D(i)], [DimopSplit.D(j)], modifier))

    # The tracks of dynamic output dims.
    # The annotation only relates output dims to input dims,
    # but an output dim given by a dynamic entry (e.g. b in `x.view(2, b, 4)`) has exactly its length,
    # and a dim with a provable length (e.g. b * s merged from (b, s)) keeps it as `ValueTrack.sym_expr`,
    # so a following view can still relate it to b and s.
    in_tracks_by_id = {dt.value_id: dt for dt in in_tracks}
    ou_tracks: Dict[int, ValueTrack] = {}
    for j, d in enumerate(entries):
        if isinstance(d, IRObject) and not d.is_constant and j != neg1_idx:
            ou_tracks[j] = d.value_track
        elif is_ou_dyn[j] and not is_whole_size_dynamic:
            sym = ou_syms[j]
            items = list(sym.syms.items())
            if sym.coef == 1 and len(items) == 1 and items[0][1] == 1 and items[0][0] in in_tracks_by_id:
                ou_tracks[j] = in_tracks_by_id[items[0][0]]
            elif isinstance(expr := sym.to_expr(), (str, tuple)):
                ou_tracks[j] = ValueTrack(is_constant=False, sym_expr=expr)
    anno = OpAnno.create_op_str([in_anno], [ou_anno])
    return anno, rules, ou_tracks, ou_shape


def _reshape_op(create_fn: Callable, name: str, kwarg_name: str, input: IRTensor, size, arg_size: tuple):
    """Create a view / reshape op, normalizing the size arguments like PyTorch."""
    if isinstance(size, IRObject):
        assert size.value is not None, f"shape should have a reference value but got: {size}"
        if isinstance(size.value, int):
            size = (size,) + arg_size
        else:  # tuple[int] / list[int]
            # entries can be IRObjects, e.g. `shape = list(x.shape); x.view(shape)`
            assert len(arg_size) == 0, f"already got a tuple of int shape"
    else:  # int / tuple[int]
        size = ((size,) if isinstance(size, int) else tuple(size)) + arg_size
    assert all(isinstance(_unwrap_value(d), int) for d in _reshape_size_entries(size)[0]), f"but got {size}"
    anno, rules, ou_tracks, ou_shape = _reshape_anno(input, size, kwarg_name)
    op = IRDimops(create_fn, name, f'torch.Tensor.{name}', [anno], [input], rules, **{kwarg_name: size})
    return _set_output_dim_tracks(op, ou_shape, ou_tracks)


def View(input, size: Tuple[int], *arg_size, signature = None):
    """
    out = torch.Tensor.view(tensor: torch.Tensor, *size)
    """
    if isinstance(size, torch.dtype):
        raise ValueError(f"View by dtype is not supported: {size}")
    return _reshape_op(View, 'view', 'size', input, size, arg_size)


def Reshape(input, shape: Tuple[int], *arg_shape, signature = None):
    """
    torch.reshape(Tensor self, int[] shape) -> Tensor
    """
    return _reshape_op(Reshape, 'reshape', 'shape', input, shape, arg_shape)


@_ignore_anno_if_dynamic('dims', 'arg_dims')
def Permute(input, dims: Tuple[int], *arg_dims, signature = None):
    """
    torch.Tensor.permute(input, *dims)
    torch.permute(input, dims: Tuple[int])
    """
    if is_list_or_tuple(dims):
        complete_dims = dims
    else:
        complete_dims = (dims,) + arg_dims
    dim_vals, _ = extract_variadic(complete_dims)
    assert all(isinstance(dim, int) for dim in dim_vals), f"but got {dims}"
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_ou = [copy.copy(edim_in[dim]) for dim in dim_vals]
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(Permute, 'permute', signature, [anno], [input], dims=complete_dims)


@_ignore_anno_if_dynamic('dim')
def Squeeze(input, dim=None, signature = None):
    """
    out = torch.squeeze(tensor)
    """
    dim_val = _unwrap_value(dim)
    if isinstance(dim_val, int):
        dims_val = (dim_val,)
    elif dim_val is not None:
        dims_val = tuple(dim_val)
    else:
        dims_val = None
    if dims_val is not None:
        dims_val = tuple(d if d >= 0 else d + len(input.shape) for d in dims_val)
    edim_in = ShapeAnno.create_shape_str(input.shape)
    assert len(edim_in) == len(input.shape)
    edim_ou = []
    for idx in range(len(input.shape)):
        if dims_val is None or idx in dims_val:
            if input.shape[idx] != 1:
                # If this dimension is not 1, then we should never partation it
                # Otherwise, it could be squeezed mistakenly if the dimension after partition is 1
                # For example, a tensor with shape（2，4）
                # 1. for single gpu，
                # after calling squeeze(t, 0) the shape is still (2， 4）
                # 2. for 2 gpus, if we partition dim 0, then the tensor shape in each gpu will be (1,4)
                # after calling squeeze(t, 0), the shape becomes (4,) in each gpu
                # which is not correct
                edim_in[idx] += '^'
                edim_ou.append(edim_in[idx])
            # else remove this dimension in edim_out
            elif not input.dim_tracks[idx].is_constant:
                # A dynamic dim traced as 1 is removed here,
                # but it is kept at runtime when its length is larger,
                # which the traced graph cannot represent.
                # It is only a warning: the dim may always be 1 at runtime
                # (a dim marked dynamic is not always so, and an inferred one can be conservative).
                _logger.warning(
                    f"squeeze removes dynamic dimension {idx} of {input}, which is 1 when tracing. "
                    f"The output rank is wrong at runtime if its length is larger. "
                    f"Trace with a length larger than 1, or do not squeeze this dimension."
                )
        else:
            edim_ou.append(edim_in[idx])
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(Squeeze, 'squeeze', signature, [anno], [input], dim=dim)


@_ignore_anno_if_dynamic('dim')
def Unsqueeze(input, dim, signature = None):
    """
    out = torch.unsqueeze(tensor, dim)
    A dim value within the range [-input.dim() - 1, input.dim() + 1) can be used.
    Negative dim will correspond to unsqueeze() applied at dim = dim + input.dim() + 1.
    """
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_ou = copy.copy(edim_in)
    dim_val = _unwrap_value(dim)
    if dim_val < 0:
        dim_val += len(edim_ou) + 1
    edim_ou.insert(dim_val, '1')
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(Unsqueeze, 'unsqueeze', signature, [anno], [input], dim=dim)


def TypeAs(input: IRTensor, tensor: IRTensor, signature = None):
    """
    translate to To
    """
    return To(input, tensor)


def Triu(input, diagonal=0, *, out=None, signature = None):
    """
    out = torch.triu(tensor, diagonal)
    """
    edim_in = ShapeAnno.create_shape_str(input.shape)
    assert len(edim_in) >= 2
    edim_in[-1] += '^'
    edim_in[-2] += '^'
    edim_ou = copy.copy(edim_in)
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(Triu, 'triu', signature, [anno], [input], diagonal=diagonal)


def Tril(input, diagonal=0, *, out=None, signature=None):
    """
    torch.tril(input, diagonal=0, *, out=None)
    """
    assert out is None
    assert isinstance(input, IRTensor)
    edim_in = ShapeAnno.create_shape_str(input.shape)
    assert len(edim_in) >= 2
    edim_in[-1] += '^'
    edim_in[-2] += '^'
    edim_ou = copy.copy(edim_in)
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(Tril, 'tril', signature, [anno], [input],
                    diagonal=diagonal)


@_freeze_anno_if_dynamic('dim')
def CumSum(tensor, dim, signature = None):
    """
    out = torch.cumsum(tensor, dim)
    """
    dim_val = _unwrap_value(dim)
    edim_in = ShapeAnno.create_shape_str(tensor.shape)
    edim_in[dim_val] += '^'
    edim_ou = copy.copy(edim_in)
    anno = OpAnno.create_op_str([edim_in], [edim_ou])
    return IRDimops(CumSum, 'cumsum', signature, [anno], [tensor], dim=dim)


# def Pad(signature, inputs):
#     """
#     torch.nn.functional.pad(input: torch.Tensor, pad: List[int], mode='constant', value=0.0)
#     """
#     signature = 'torch.nn.functional.pad'
#     tensor, pad, mode, value = inputs
#     ianno = ShapeAnno.create_shape_str(tensor.shape)
#     oanno = []
#     ndims = len(pad) // 2
#     for dim in range(ndims):
#         pad_left, pad_right = pad[2 * dim], pad[2 * dim + 1]
#         if pad_left == 0 and pad_right == 0:
#             oanno.insert(0, ianno[-1-dim])
#         else:
#             ianno[-1-dim] = str(tensor.shape[-1-dim])
#             oanno.insert(0, str(tensor.shape[-1-dim] + pad_left + pad_right))
#     oanno = copy.copy(ianno[:len(tensor.shape) - ndims]) + oanno
#     anno = OpAnno.create_op_str([ianno], [oanno])
#     return IRDimops(Pad, 'pad', signature, [anno], [tensor], pad=pad, mode=mode, value=value)


def Pad(input, pad, mode='constant', value=0.0, signature = None):
    """
    torch.nn.functional.pad(input, pad, mode='constant', value=0.0)
    """
    if _unwrap_value(mode) != 'constant':
        raise ValueError(f"Currently only support mode='constant' but got {mode}")

    pad_vals, _ = extract_variadic(pad)
    if len(pad_vals) % 2 != 0:
        raise ValueError(f"pad should be a list of even length but got {pad}")

    pad_vals = [(pad_l, pad_r) for pad_l, pad_r in zip(pad_vals[::2], pad_vals[1::2])]
    pad_vals.reverse()
    pad_dim_num = len(pad_vals)

    # Dynamic pad arguments of each padded dim (in the same order as `pad_vals`):
    # the padded length changes with them even if the input dim is constant.
    is_whole_pad_ir = isinstance(pad, IRObject) and not isinstance(pad.value, int)
    if is_whole_pad_ir:
        whole_pad_deps = [pad] if not pad.is_constant else []
        pad_deps = [list(whole_pad_deps) for _ in range(pad_dim_num)]
    else:
        pad_args = list(pad) if isinstance(pad, (list, tuple)) else [pad]
        pad_deps = [
            [a for a in (arg_l, arg_r) if isinstance(a, IRObject) and not a.is_constant]
            for arg_l, arg_r in zip(pad_args[::2], pad_args[1::2])
        ]
        pad_deps.reverse()

    gener = iter(string.ascii_lowercase)
    prefix_anno = ShapeAnno.create_shape_str(input.shape[:-pad_dim_num], iterator=gener)
    pad_start = len(input.shape) - pad_dim_num
    pad_in_tracks = [input.dim_tracks[pad_start + i] for i in range(pad_dim_num)]
    is_dyn_out = [not dt.is_constant or bool(deps) for dt, deps in zip(pad_in_tracks, pad_deps)]
    in_pad_dim_anno = [
        '?' if not dt.is_constant else str(dim)
        for dt, dim in zip(pad_in_tracks, input.shape[-pad_dim_num:])
    ]
    out_pad_dim_anno = [
        '?' if is_dyn else str(dim + pad_l + pad_r)
        for is_dyn, dim, (pad_l, pad_r) in zip(is_dyn_out, input.shape[-pad_dim_num:], pad_vals)
    ]
    in_anno = prefix_anno + in_pad_dim_anno
    out_anno = prefix_anno + out_pad_dim_anno
    anno = OpAnno.create_op_str([in_anno], [out_anno])

    op = IRDimops(Pad, 'pad', signature, [anno], [input], pad=pad, mode=mode, value=value)
    if any(is_dyn_out):
        out_shape = list(input.shape)
        tracks = {}
        for i, (pad_l, pad_r) in enumerate(pad_vals):
            out_shape[pad_start + i] += pad_l + pad_r
            if not is_dyn_out[i]:
                continue
            dt = pad_in_tracks[i]
            if not pad_deps[i] and pad_l + pad_r == 0:
                # padded by constant zeros: same length as the input dim
                tracks[pad_start + i] = dt
            else:
                vt = ValueTrack.new([dt] + pad_deps[i])
                if not pad_deps[i]:
                    _set_sym_expr(vt, SymExpr.op('add', SymExpr.dim(input, pad_start + i), pad_l + pad_r))
                tracks[pad_start + i] = vt
        return _set_output_dim_tracks(op, out_shape, tracks)
    return op


# def Conv2D(signature, inputs):
#     """
#     torch.conv2d(input, weight, bias, stride, padding, dialation, groups)
#     https://pytorch.org/docs/stable/generated/torch.nn.functional.conv2d.html?highlight=torch%20conv2d#torch.nn.functional.conv2d
#     """
#     def adapt(anno: OpAnno, node: IRDimops) -> OpAnno:
#         iH, iW = node.input(0).shape[2:4]
#         stride = node.kwargs['stride']
#         padding = node.kwargs['padding']
#         dilation = node.kwargs['dilation']
#         dH = node.input(1).shape[2]
#         dW = node.input(1).shape[3]
#         oH = (iH + 2 * padding[0] - dilation[0] * (dH - 1) - 1) // stride[0] + 1
#         oW = (iW + 2 * padding[1] - dilation[1] * (dW - 1) - 1) // stride[1] + 1
#         anno.outputs[0][2] = DimAnno([str(oH)])
#         anno.outputs[0][3] = DimAnno([str(oW)])
#         return anno
#     annos = [
#         ('N iC+ H^ W^, oC iC+ dH^ dW^, oC -> N oC oH^ oW^', adapt),
#         ('N iC+ H^ W^, oC iC+ dH^ dW^ -> N oC oH^ oW^', adapt),
#     ]
#     tensors = inputs[0:3]
#     if tensors[-1] is None:
#         tensors = inputs[0:2]
#     stride, padding, dilation, groups = inputs[3:]
#     return IRDimops(signature, annos, tensors, 'conv2d',
#                     stride=stride, padding=padding, dilation=dilation, groups=groups)


# def Conv3D(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, signature = None):
#     """
#     torch.nn.functional.conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)
#     """
#     padding_val = _unwrap_value(padding)
#     # Expand with the original entries, so dynamic IRObjects are kept instead of their traced values.
#     if isinstance(padding_val, int):
#         padding_arg = [padding] * 4
#     elif len(padding_val) == 2:
#         padH, padW = padding.value if isinstance(padding, IRObject) else padding
#         padding_arg = [padH, padH, padW, padW]
#     else:
#         padding_arg = padding
#     return IRConv3D(signature, [input, weight, bias], 'conv3d',
#                     stride=stride, padding=padding_arg, dilation=dilation, groups=groups)


@_ignore_anno_if_dynamic('dim')
def CubeCat(*tensors, dim=0, signature = None):
    """
    torch.cat(tensors, dim=0, *, out=None)
    """
    # REMARK: IRFwOperation doesn't support taking a list of IRTensors.
    # Therefore, the argument interface is adapted to take unpacked tensors
    # with dimension. dim=None is for the support of kwarg inputs from torchfx
    assert all(isinstance(tensor, IRTensor) for tensor in tensors)
    dim_val = _unwrap_value(dim)
    assert isinstance(dim_val, int)
    dim_val %= len(tensors[0].shape)
    signature = 'nnscaler.runtime.function.cat'
    iannos = [ShapeAnno.create_shape_str(t.shape) for t in tensors]
    dimlens = [t.shape[dim_val] for t in tensors]
    cat_tracks = [t.dim_tracks[dim_val] for t in tensors]
    has_dyn_cat = any(not dt.is_constant for dt in cat_tracks)
    for ashape, dimlen, dt in zip(iannos, dimlens, cat_tracks):
        ashape[dim_val] = '?' if not dt.is_constant else str(dimlen)
    oannos = [copy.copy(iannos[-1])]
    oannos[0][dim_val] = '?' if has_dyn_cat else str(sum(dimlens))
    anno = OpAnno.create_op_str(iannos, oannos)
    op = IRDimops(CubeCat, 'cat', signature, [anno], tensors, dim=dim)
    if has_dyn_cat:
        out_shape = list(tensors[0].shape)
        out_shape[dim_val] = sum(dimlens)
        expr = 0
        for t in tensors:
            expr = SymExpr.op('add', expr, SymExpr.dim(t, dim_val))
        return _set_output_dim_tracks(op, out_shape, {dim_val: _set_sym_expr(ValueTrack.new(cat_tracks), expr)})
    return op


@_ignore_anno_if_dynamic('dim')
def Cat(tensors, dim=0, out=None, signature=None):
    """
    torch.cat(tensors, dim=0, *, out=None)
    """
    assert out is None
    return CubeCat(*tensors, dim=dim, signature=signature)


@_ignore_anno_if_dynamic('dim')
def CubeStack(*tensors, dim=0, signature=None):
    # REMARK: IRFwOperation doesn't support taking a list of IRTensors.
    # Therefore, the argument interface is adapted to take unpacked tensors
    # with dimension.
    assert all(isinstance(tensor, IRTensor) for tensor in tensors), f'but got {tensors}'
    dim_val = _unwrap_value(dim)
    assert isinstance(dim_val, int), f"but not {dim}"
    signature = 'nnscaler.runtime.function.stack'
    if tensors[0].is_scalar_tensor():
        iannos = ['1' for _ in tensors]
        oanno = [f'{len(tensors)}']
    else:
        iannos = [ShapeAnno.create_shape_str(t.shape) for t in tensors]
        oanno = [None for i in range(len(tensors[0].shape) + 1)]
        oanno[dim_val] = f'{len(tensors)}'
        offset = 0
        for i in range(len(oanno)):
            if oanno[i] is None:
                oanno[i] = copy.copy(iannos[-1][offset])
                offset += 1
    anno = OpAnno.create_op_str(iannos, [oanno])
    return IRDimops(CubeStack, 'stack', signature, [anno], tensors, dim=dim)


@_ignore_anno_if_dynamic('dim')
def Stack(tensors, dim=0, out=None, signature = None):
    """
    torch.stack(tensors, dim=0, *, out=None)
    It needs CubeStack and runtime.function.stack, because
        (i) if the tensors are packed in a list or tuple, it is treated as a whole tensor which is not aligned
            with tensor partitioning;
        (ii) if the tensors are not packed in a list or tuple, torch.stack cannot receive unpacked tensors.

    """
    assert out is None
    return CubeStack(*tensors, dim=dim, signature=signature)


def _is_computed_from(obj: Any, track: ValueTrack) -> bool:
    """Whether an IRObject is computed solely from `track` (and constants), e.g. `x.size(1) // 2` from dim 1 of x."""
    if not IR.is_object(obj):
        return False
    vt = obj.value_track
    if vt.value_id == track.value_id:
        return True
    if vt.sym_expr is not None:
        track_ids = SymExpr.referred_ids(track.sym_expr) if track.sym_expr is not None else {track.value_id}
        return SymExpr.referred_ids(vt.sym_expr) == track_ids
    return vt.deps == [track.value_id]


def _check_fixed_num_outputs(op_name: str, count_args: List[Any], dim_val: int):
    """Warn that the number of outputs is fixed at trace time, while it depends on a dynamic argument.

    E.g. `x.chunk(n, 2)` with a dynamic n gives the traced number of outputs.
    It is only a warning:
    a dynamic argument is often constant in practice (e.g. a config int given as a graph input),
    and a changed number of outputs fails loudly at runtime when they are unpacked,
    instead of giving wrong results.
    """
    deps = _dynamic_arg_objects(*count_args)
    if not deps:
        return
    _logger.warning(
        f"{op_name} of dimension {dim_val} by a dynamic argument ({deps}) has the traced number of outputs, "
        f"which fails at runtime if the argument changes the number of outputs."
    )


@_ignore_anno_if_dynamic('dim')
def Chunk(input: IRTensor, chunks, dim=0, signature = None):
    """
    torch.chunk(input, chunks, dim=0)

    Assumes the chunked dimension is divisible by `chunks` at runtime as well as trace time,
    so the number of outputs stays `chunks` and all output chunks share the same length track.
    """
    chunks_val = _unwrap_value(chunks)
    dim_val = _unwrap_value(dim) % len(input.shape)
    _check_fixed_num_outputs('chunk', [chunks], dim_val)
    assert input.shape[dim_val] % chunks_val == 0
    iannos = [ShapeAnno.create_shape_str(input.shape)]
    oannos = [copy.copy(iannos[0]) for _ in range(chunks_val)]
    # the chunk length also depends on a dynamic number of chunks
    is_dyn_chunk = not input.dim_tracks[dim_val].is_constant or bool(_dynamic_arg_objects(chunks))
    iannos[0][dim_val] = '?' if is_dyn_chunk else str(input.shape[dim_val])
    for oanno in oannos:
        oanno[dim_val] = '?' if is_dyn_chunk else str(input.shape[dim_val] // chunks_val)
    anno = OpAnno.create_op_str(iannos, oannos)
    ret = IRDimops(Chunk, 'chunk', signature, [anno], [input], chunks=chunks, dim=dim)

    # set proper value tracks for outputs
    output_shape = list(input.shape)
    output_shape[dim_val] = input.shape[dim_val] // chunks_val
    dim_vt = ValueTrack.new([chunks, input.dim_tracks[dim_val]])
    for d in range(chunks_val):
        _set_output_dim_tracks(ret, output_shape, {dim_val: dim_vt}, d)

    return ret


@_ignore_anno_if_dynamic('dim')
def Select(input, dim, index, signature = None):
    """
    torch.select(self:Tensor, dim:int, index:int) -> Tensor
    """
    dim_val = _unwrap_value(dim)
    ianno = ShapeAnno.create_shape_str(input.shape)
    oanno = copy.copy(ianno)
    ianno[dim_val] += '^'
    oanno.pop(dim_val)
    if not oanno:
        oanno = ['1']
    anno = OpAnno.create_op_str([ianno], [oanno])
    return IRDimops(Select, 'select', signature, [anno], [input], dim=dim, index=index)


@_ignore_anno_if_dynamic('dim')
def CubeIndexSelect(input: torch.Tensor, index: torch.Tensor, dim: int, signature = None):
    signature = 'nnscaler.runtime.function.index_select'
    dim_val = _unwrap_value(dim)
    edim_in = ShapeAnno.create_shape_str(input.shape)
    edim_in[dim_val] += '^'
    idx_anno = chr(ord(edim_in[-1][0]) + 1)
    edim_ou = copy.copy(edim_in)
    edim_ou[dim_val] = copy.copy(idx_anno)
    anno = OpAnno.create_op_str([edim_in, idx_anno], [edim_ou])
    # FIXME: runtime function support
    return IRDimops(CubeIndexSelect, 'index_select', signature, [anno], [input, index], dim=dim)


@_ignore_anno_if_dynamic('dim')
def IndexSelect(input: torch.Tensor, dim: int, index: torch.Tensor, *, out=None, signature = None):
    assert out is None
    return CubeIndexSelect(input, index, dim, signature=signature)


def _slice_len(s: slice, length: int) -> int:
    """The length of `s` on a dim of `length`, with the ends clamped like PyTorch."""
    return len(range(*s.indices(length)))


def _is_slice_len_constant(s: slice) -> bool:
    """Whether a slice with constant ends has the same length on any dynamic dim.

    Dynamic lengths are assumed to be at least 1 (empty tensors are not supported),
    and the length of such a slice is monotonic in the dim length,
    so it is constant if it is the same for the shortest and a very long dim.
    For example, `:1`, `-1:` and `2:2` are constant,
    while `:k` (k > 1) is not, e.g. truncation to a maximum length that a short input does not reach.
    """
    return _slice_len(s, 1) == _slice_len(s, 2 ** 62)


def FullSlice(tensor: IRTensor, *slicers: Tuple[Union[None, slice, int, IRTensor, IRObject]], signature=None):
    """
    Examples:
        >>> a = torch.randn((4,2))
        >>> a[(2,)], a[2]                          # shape [2]
        >>> a[2:3], a[2:3,:]                       # shape [1,2]
        >>> a[(2, slice(None, None, None))]        # shape [2]
        >>> a[(2, None)]                           # shape [1,2]
        >>> a[(2, slice(None, None, None)), None]  # shape [2,1]
        >>> a[(2, None, slice(None, None, None))]  # shape [1,2]
        >>> a[(2, torch.tensor([0, 1]), None)]     # shape [2,1]
    """
    signature = 'nnscaler.runtime.function.fullslice'

    # deal with ... in slice
    if any(slicer is Ellipsis for slicer in slicers):
        front_slicers, back_slicers, ellipsis_flag = [], [], False
        for slicer in slicers:
            if not slicer is Ellipsis:
                front_slicers.append(slicer) if not ellipsis_flag else back_slicers.append(slicer)
            else:
                ellipsis_flag = True
        front_count = len([slicer for slicer in front_slicers if slicer is not None])
        back_count = len([slicer for slicer in back_slicers if slicer is not None])
        assert front_count + back_count <= len(tensor.shape)
        mid_slicers = [slice(None, None, None) for _ in range(len(tensor.shape) - front_count - back_count)]
        slicers = tuple(front_slicers + mid_slicers + back_slicers)

    edim_in_additional = []
    fullslice_iterator = iter(string.ascii_lowercase)
    edim_in = ShapeAnno.create_shape_str(tensor.shape, iterator=fullslice_iterator)
    edim_ou = []
    in_idx = 0
    tensor_error_msg = ("Tensor is not supported in slice. "
        + "If the tensor is scalar type, you can conver it to int by tensor.item() or int(), then use it to index. "
        + "If the tensor is not scalar type, you may need to wrap related logic in a Customized Op."
    )
    def obj_helper(obj):
        if isinstance(obj, IRTensor):
            raise RuntimeError(tensor_error_msg)
        if isinstance(obj, IRObject):
            return obj.value
        else:
            return obj

    def _is_bool_list(lst: list) -> bool:
        """Return True if all leaf elements of a non-empty (possibly nested) list are bool."""
        return len(lst) > 0 and all(_is_bool_list(x) if isinstance(x, list) else isinstance(x, bool) for x in lst)

    def _list_shape(lst: list) -> List[int]:
        """Return the shape of a nested list, assuming all sublists at the same depth have the same length."""
        if len(lst) == 0:
            raise RuntimeError(f"Unsupported slicer {lst}. The length of the list in the slicer cannot be 0")
        return [len(lst)] + (_list_shape(lst[0]) if isinstance(lst[0], list) else [])

    # If there are more than one tensors or lists in slicers and their data type is not bool, they will broadcast to each other,
    # and the output shape will be inferred by the shapes of all tensors and lists in slicers, so we use '?' in edim_ou.
    def _is_non_bool_adv_index(slicer) -> bool:
        if isinstance(slicer, IRTensor):
            return slicer.dtype != torch.bool
        val = _unwrap_value(slicer)
        return isinstance(val, list) and len(val) > 0 and not _is_bool_list(val)

    _single_int_tensor = sum(_is_non_bool_adv_index(s) for s in slicers) <= 1
    output_shape_unkonwn = False
    slicers = list(slicers)
    out_shape_known: List[int] = []
    # number of tensor / list indices, and the masked dims of a bool tensor index in the output
    num_adv_indices, bool_mask_pos, bool_mask_len = 0, None, 0
    # (out_dim_idx, dep_list, sym_expr or None) for sliced dynamic dims, whose output anno is '?'
    dynamic_sliced_dims: List[Tuple[int, List[Any], Any]] = []
    for slicer in slicers:
        # Shallow unwrap instead of `_unwrap_value`: `_unwrap_value` recurses into `slice`
        # and strips IRObjects from `start`/`stop`/`step`, which the `slice` branch needs for tracking.
        slicer_val = slicer.value if IR.is_object(slicer) else slicer
        if slicer_val is None:
            edim_in_additional.append(['?'])
            edim_ou.append('1')
            out_shape_known.append(1)
        elif isinstance(slicer_val, int):
            edim_in_additional.append(['?'])
            edim_in[in_idx] += '^'
            in_idx += 1
        elif isinstance(slicer_val, slice):
            edim_in_additional.append(['?'])
            slice_deps = [
                d for d in (slicer_val.start, slicer_val.stop, slicer_val.step)
                if isinstance(d, IRObject) and not d.is_constant
            ]
            if isinstance(slicer, IRObject) and not slicer.is_constant:
                # a dynamic slice object as a whole
                slice_deps.append(slicer)
            # A slice from the start with step 1 to the end, or to a stop with the track of the dim
            # (e.g. `x[:, 0:]` or `x[:, :x.size(1)]`), takes the whole dim for any length,
            # and also the whole shard when the dim is partitioned.
            dim_vid = tensor.dim_tracks[in_idx].value_id
            is_whole_dim_slice = _unwrap_value(slicer_val.start) in (None, 0) \
                and _unwrap_value(slicer_val.step) in (None, 1) \
                and (slicer_val.stop is None or (
                    isinstance(slicer_val.stop, IRObject) and slicer_val.stop.value_track.value_id == dim_vid
                )) \
                and all(d is slicer_val.stop for d in slice_deps)
            if not is_whole_dim_slice:
                edim_in[in_idx] += '^'
            traced_slice = slice(obj_helper(slicer_val.start), obj_helper(slicer_val.stop), obj_helper(slicer_val.step))
            dimlen = _slice_len(traced_slice, tensor.shape[in_idx])
            # A constant slice keeps the whole constant dim when the traced lengths match,
            # but a dynamic slice does not, e.g. `pos[:, :n]` traced with n equal to the table length.
            is_identity_slice = is_whole_dim_slice or (
                # for example, [::-1] => we can use the same identifier for the dim, but we can't paritition this dim.
                tensor.dim_tracks[in_idx].is_constant and not slice_deps and dimlen == tensor.shape[in_idx]
            )
            if is_identity_slice:
                edim_ou.append(edim_in[in_idx])
            else:
                out_dim = len(edim_ou)
                # With a constant slice, the length of a dynamic dim matters only if the slice bounds depend on it,
                # e.g. `x[:, :1]` and `x[:, -1:]` always have length 1 (see `_is_slice_len_constant`).
                is_dyn_slice = bool(slice_deps) or (
                    not tensor.dim_tracks[in_idx].is_constant and not _is_slice_len_constant(traced_slice)
                )
                edim_ou.append('?' if is_dyn_slice else str(dimlen))
                if is_dyn_slice:
                    # here we cover two most common cases to induce symbolic expressions for the sliced dimension

                    expr = None
                    dim_expr = SymExpr.dim(tensor, in_idx)
                    if not slice_deps and traced_slice.step in (None, 1):
                        # `x[:, a:]` and `x[:, a:-k]` (constant a >= 0, k > 0) give the dim minus constants,
                        # assuming the dim stays long enough at runtime, as when tracing.
                        a = traced_slice.start or 0
                        b = traced_slice.stop
                        if a >= 0 and (b is None or b < 0):
                            expr = SymExpr.op('sub', dim_expr, a - (b or 0))
                    elif traced_slice.start in (None, 0) and traced_slice.step in (None, 1) \
                            and isinstance(slicer_val.stop, IRObject) and all(d is slicer_val.stop for d in slice_deps):
                        # `x[:, :n * k]` with `n = L // k` for the dim length L (e.g. cropping to whole frames):
                        # the stop is not larger than L, so it is the length.
                        # the check excludes the case when `stop` is larger than the real dim length.
                        stop_expr = SymExpr.value(slicer_val.stop)
                        if isinstance(stop_expr, tuple) and stop_expr[0] == 'mul' and isinstance(stop_expr[2], int) \
                                and stop_expr[1] == ('floordiv', dim_expr, stop_expr[2]) and stop_expr[2] > 0:
                            expr = stop_expr
                    dynamic_sliced_dims.append((out_dim, [tensor.dim_tracks[in_idx]] + slice_deps, expr))
            out_shape_known.append(dimlen)
            in_idx += 1
        elif isinstance(slicer_val, IRTensor):
            # TODO: output shape can be infered by shapes of all lists and tensors in slicers
            # Examples: a = torch.randn(3,4)
            # a[torch.tensor([0, 1, 2]) ,[0, 1, 1]] == a[[0, 1, 2] ,[0, 1, 1]] == [a[0, 0], a[1, 1], a[2, 1]]
            # a[[0] ,[0, 1, 1]] == a[[0, 0, 0] ,[0, 1, 1]]
            # a[[True, False, True]] == a[torch.tensor([0, 2])] == a[[0, 2]] == [a[0,:], a[2,:]]
            # a[[True, False, True], [0, 1]] == a[torch.tensor([0, 2]), [0, 1]] == a[[0, 2], [0, 1]] == [a[0, 0], a[2, 1]]
            # when dtype of IRTensor or value of list is bool, the input shape must be the same as the sliced tensor at corresponding dimensions
            slicer_anno = ShapeAnno.create_shape_str(slicer_val.shape, iterator=fullslice_iterator)
            if slicer_val.dtype != torch.bool:
                edim_in[in_idx] += '^'
                in_idx += 1
            else:
                slen = len(slicer_val.shape)
                for i in range(in_idx, in_idx+slen):
                    edim_in[i] += '^'
                in_idx += slen
            if not _single_int_tensor or slicer_val.dtype == torch.bool:
                slicer_anno = [ anno + "^" for anno in slicer_anno ]
                output_shape_unkonwn = True
            num_adv_indices += 1
            if slicer_val.dtype == torch.bool:
                # position and length of the masked dims in the output annotation
                bool_mask_pos, bool_mask_len = len(edim_ou), len(slicer_anno)
            edim_in_additional.append(slicer_anno)
            # For a bool mask, these dims are placeholders and will be collapsed into a single '?' below,
            # since a k-D bool mask flattens all k masked dims into 1 dim of length `mask.sum()`.
            edim_ou.extend(slicer_anno)
            out_shape_known.extend(slicer_val.shape)
        elif isinstance(slicer_val, list):
            lshape = _list_shape(slicer_val)
            is_bool_list = _is_bool_list(slicer_val)
            if is_bool_list and len(lshape) > 1:
                raise RuntimeError(f"Unsupported slicer {slicer}. The depth of the list in the slicer cannot exceed 1 when value type is bool")
            edim_in_additional.append(['?'])
            edim_in[in_idx] += '^'
            in_idx += 1
            num_adv_indices += 1
            if not _single_int_tensor or is_bool_list:
                output_shape_unkonwn = True
            else:
                if isinstance(slicer, IRObject) and not slicer.is_constant:
                    # The length of a dynamic list (e.g. a graph input) can change at runtime.
                    # Otherwise `x[:, ids]` takes the traced length of ids as constant.
                    for _ in lshape:
                        dynamic_sliced_dims.append((len(edim_ou), [slicer], None))
                        edim_ou.append('?')
                else:
                    edim_ou.extend([str(a) for a in lshape])
                out_shape_known.extend(lshape)
        else:
            raise RuntimeError(f"Unsupported slicer {slicer}. you may need to wrap related logic in a Customized Op.")

    if not output_shape_unkonwn:
        edim_ou += edim_in[in_idx:]
        out_shape_known.extend(tensor.shape[in_idx:])
        if len(edim_ou) == 0:
            # special case for scalar = torch.Tensor([1,2,3])[0]
            edim_ou.append('1')
            out_shape_known.append(1)

    # A single bool tensor index (e.g. `x[mask]`) turns the masked dims into one dim of unknown length,
    # and keeps the dims after it as they are, so they stay partitionable.
    # Annotating the whole output as '?' would make all following ops lose these dims,
    # e.g. `x[labels != -100]` from (b, s, h) gives (n, h),
    # and the hidden dim h could not be partitioned in a following linear or view.
    # The output dims from the other slicers are frozen (conservatively),
    # and the remaining input dims after the indexed ones are shared with the output.
    is_single_bool_mask = output_shape_unkonwn and num_adv_indices == 1 and bool_mask_pos is not None
    num_kept_dims = len(edim_in) - in_idx if is_single_bool_mask else 0

    edim_in = [edim_in]
    edim_in.extend(edim_in_additional)

    if output_shape_unkonwn:
        def _freeze(anno):
            return anno if anno.endswith(('^', '+', '?')) else anno + '^'
        if is_single_bool_mask:
            edim_ou = [_freeze(a) for a in edim_ou[:bool_mask_pos]] + ['?'] \
                + [_freeze(a) for a in edim_ou[bool_mask_pos + bool_mask_len:]] \
                + edim_in[0][len(edim_in[0]) - num_kept_dims:]
        else:
            edim_ou = ['?']

        # freeze all input dims except the kept ones for a single bool mask
        for i in range(len(edim_in)):
            # the kept dims of the sliced tensor (only for a single bool mask)
            num_free = num_kept_dims if i == 0 else 0  # 0 is input tensor, > 0 are slicers
            for j in range(len(edim_in[i]) - num_free):
                # current implementation doesn't use '()', so we don't consider it to simply the code
                assert '(' not in edim_in[i][j], 'no () is supposed to be used'
                edim_in[i][j] = _freeze(edim_in[i][j])

    anno = OpAnno.create_op_str(edim_in, [edim_ou])

    # indexing by a bool tensor gives a length that depends on the mask data
    data_dependent_shape = any(
        isinstance(s, IRTensor) and s.dtype == torch.bool for s in slicers
    )
    op = IRDimops(FullSlice, 'fullslice', signature, [anno], [tensor] + slicers,
                  data_dependent_shape=data_dependent_shape)
    if not output_shape_unkonwn and dynamic_sliced_dims:
        return _set_output_dim_tracks(op, out_shape_known, {
            out_dim: _set_sym_expr(ValueTrack.new(deps), expr)
            for out_dim, deps, expr in dynamic_sliced_dims
        })
    return op


@_ignore_anno_if_dynamic('dim')
def Slice(tensor: torch.Tensor, dim, start, end, step, signature = None):
    """
    aten::slice(input:Tensor, dim:int, start:Optional[int], end:Optional[int], step:int) -> Tensor
    """
    signature = 'torch.ops.aten.slice'
    dim_val = _unwrap_value(dim) % len(tensor.shape)
    ianno = ShapeAnno.create_shape_str(tensor.shape)
    oanno = copy.copy(ianno)
    ianno[dim_val] = str(tensor.shape[dim_val])

    def clip(ofst):
        ofst = ofst + tensor.shape[dim_val] if ofst < 0 else ofst
        return min(tensor.shape[dim_val], max(0, ofst))

    start_val = 0 if _unwrap_value(start) is None else _unwrap_value(start)
    end_val = tensor.shape[dim_val] if _unwrap_value(end) is None else _unwrap_value(end)
    clipped_start, clipped_end = clip(start_val), clip(end_val)

    step_val = _unwrap_value(step)
    out_dim_len = len(range(clipped_start, clipped_end, step_val))
    slice_deps = [d for d in (start, end, step) if isinstance(d, IRObject) and not d.is_constant]
    is_dyn_slice = not tensor.dim_tracks[dim_val].is_constant or bool(slice_deps)
    ianno[dim_val] = '?' if not tensor.dim_tracks[dim_val].is_constant else str(tensor.shape[dim_val])
    oanno[dim_val] = '?' if is_dyn_slice else str(out_dim_len)
    anno = OpAnno.create_op_str([ianno], [oanno])
    # Preserve dynamic/unbounded slice endpoints instead of baking trace-time dim lengths.
    if tensor.dim_tracks[dim_val].is_constant and not isinstance(start, IRObject) and not isinstance(end, IRObject):
        out_start, out_end = clipped_start, clipped_end
    else:
        out_start, out_end = start, end
    op = IRDimops(Slice, 'slice', signature, [anno], [tensor], dim=dim, start=out_start, end=out_end, step=step)
    if is_dyn_slice:
        out_shape = list(tensor.shape)
        out_shape[dim_val] = out_dim_len
        return _set_output_dim_tracks(
            op, out_shape, {dim_val: ValueTrack.new([tensor.dim_tracks[dim_val]] + slice_deps)}
        )
    return op


@_ignore_anno_if_dynamic('dim')
def SelectScatter(self: torch.Tensor, input: torch.Tensor, dim: int, index: int, signature = None):
    """
    torch.select_scatter(self:Tensor, input:Tensor, dim:int, index:int) -> Tensor
    """
    # 'torch.select_scatter' isn't supported by Torch2ONNX yet.
    signature = 'nnscaler.runtime.function.select_scatter'
    # shape check
    dim_val = _unwrap_value(dim)
    self_shape, input_shape = list(self.shape), input.shape
    self_shape.pop(dim_val)
    if not self_shape:
        self_shape = [1]
    assert tuple(self_shape) == tuple(input_shape)
    in1_anno = ShapeAnno.create_shape_str(self.shape)
    in2_anno = in1_anno.copy()
    in2_anno.pop(dim_val)
    if not in2_anno:
        in2_anno = ['1']
    # `index` is a global position, so the scattered dim cannot be partitioned.
    # Freeze it with an identifier instead of a number,
    # so the output dim stays equal to (and as dynamic as) the input dim.
    in1_anno[dim_val] += '^'
    out_anno = in1_anno.copy()
    anno = OpAnno.create_op_str([in1_anno, in2_anno], [out_anno])
    return IRDimops(SelectScatter, 'select_scatter', signature,
                    [anno], [self, input], dim=dim, index=index)


def Repeat(tensor, repeats: _VariadicInt, *arg_repeats, signature = None):
    """
    torch.Tensor.repeat(*sizes)
    """
    if isinstance(repeats, (list, tuple)) or (
        isinstance(repeats, IRObject) and isinstance(repeats.value, (list, tuple))
    ):
        # follow the behavior of torch.Tensor.repeat,
        # ignore arg_repeats in this case
        complete_repeats = repeats
    else:
        complete_repeats = (repeats,) + arg_repeats
    repeats, _ = extract_variadic(complete_repeats)
    if isinstance(complete_repeats, IRObject):
        repeats_is_dynamic = [not complete_repeats.is_constant] * len(complete_repeats.value)
    else:
        repeats_is_dynamic = [isinstance(r, IRObject) and not r.is_constant for r in complete_repeats]

    in_shape = list(tensor.shape)
    if len(in_shape) > len(repeats):
        raise ValueError("Number of dimensions of repeat dims can not be smaller than number of dimensions of tensor")
    expand = len(repeats) - len(tensor.shape)
    in_shape = [1] * expand + in_shape
    ou_shape = [dimlen * repeat for dimlen, repeat in zip(in_shape, repeats)]
    ianno, oanno = ShapeAnno.create_shape_str(in_shape), []
    for dim, dimlen in enumerate(ou_shape):
        if dim < expand:
            oanno.append('?' if repeats_is_dynamic[dim] else str(dimlen))
        else:
            if repeats[dim] != 1:
                ianno[dim] += '^'
                dim_anno = '?' if repeats_is_dynamic[dim] else [str(repeats[dim]), ianno[dim]]
            elif repeats_is_dynamic[dim]:
                # Dynamic repeat (may be > 1 at runtime) cannot be partitioned along this dim.
                ianno[dim] += '^'
                dim_anno = '?'
            else:
                dim_anno = ianno[dim]
            oanno.append(dim_anno)
    anno = OpAnno.create_op_str([ianno[expand:]], [oanno])
    return IRDimops(Repeat, 'repeat', signature, [anno], [tensor], repeats=complete_repeats)


def CubeEmbedding(input, weight, padding_idx, signature = None, **kwargs):
    """
    nnscaler.runtime.function.embedding(input, weight, padding_idx, start, stop)
    """
    signature = 'nnscaler.runtime.function.embedding'
    if isinstance(weight, IRSubTensor):
        start, stop = weight.indmap[0]
    else:
        start, stop = 0, weight.shape[0]
    # here we can split the vocab dim with `+`, because we rewrite the embedding logic to ensure the result is right
    # please review nnscaler.runtime.function.embedding for more information
    annos = ['*, n+ e -> * e']
    return IRDimops(CubeEmbedding, 'embedding', signature, annos, [input, weight],
                    padding_idx=padding_idx, start=start, stop=stop)


def Embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0,
              scale_grad_by_freq=False, sparse=False, signature = None):
    """
    torch.nn.functional.embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)
    """
    assert (
        _unwrap_value(max_norm) is None
        and _unwrap_value(norm_type) == 2.0
        and (not _unwrap_value(scale_grad_by_freq))
        and (not _unwrap_value(sparse))
    )
    return CubeEmbedding(input, weight, padding_idx, signature=signature)


@_ignore_anno_if_dynamic('start_dim', 'end_dim')
def Flatten(input, start_dim=0, end_dim=-1, signature = None):
    """
    torch.flatten(input, start_dim=0, end_dim=-1) -> Tensor
    """
    start_val = _unwrap_value(start_dim)
    end_val = _unwrap_value(end_dim)
    start_val = len(input.shape) + start_val if start_val < 0 else start_val
    end_val = len(input.shape) + end_val if end_val < 0 else end_val
    ishape = ShapeAnno.create_shape_str(input.shape)
    for dim in range(start_val, end_val + 1):
        ishape[dim] += '^'
    oshape = ishape[:start_val]
    oshape.append(ishape[start_val:end_val + 1])
    oshape.extend(ishape[end_val + 1:])
    anno = OpAnno.create_op_str([ishape], [oshape])
    return IRDimops(Flatten, 'flatten', signature, [anno], [input],
                    start_dim=start_dim, end_dim=end_dim)


@_freeze_anno_if_dynamic('dims')
def Roll(input, shifts: Union[int, Tuple[int]], dims=None, signature = None):
    dims_val = _unwrap_value(dims)
    if isinstance(dims_val, int):
        dims_set = {dims_val % len(input.shape)}
    elif dims_val is not None:
        dims_set = {d % len(input.shape) for d in dims_val}
    else:
        dims_set = None
    ishape = ShapeAnno.create_shape_str(input.shape)
    for dim in range(len(ishape)):
        if dims_set is None or dim in dims_set:
            ishape[dim] += '^'
    anno = OpAnno.create_op_str([ishape], [ishape])
    return IRDimops(Roll, 'roll', signature, [anno], [input], shifts=shifts, dims=dims)


def Inverse(input, *, out=None, signature=None):
    """
    torch.inverse(input, *, out=None) → Tensor
    """
    ishape = ShapeAnno.create_shape_str(input.shape)
    ishape = [i + '^' for i in ishape]
    oshape = copy.copy(ishape)
    anno = OpAnno.create_op_str([ishape], [oshape])
    return IRDimops(Inverse, 'inverse', signature, [anno], [input])


def AdaptiveAvgPool1d(input, output_size, signature = None):
    """
    torch.nn.functional.adaptive_avg_pool1d(input, output_size)
    """
    output_size_val = _unwrap_value(output_size)
    if isinstance(output_size_val, int):
        output_size_vals = (output_size_val,)
    else:
        output_size_vals = tuple(output_size_val)
    ishape = ShapeAnno.create_shape_str(input.shape)
    ishape[-1] += '^'
    size_deps = _dynamic_arg_objects(output_size)
    oshape = ishape[:-1] + ['?' if size_deps else str(size) for size in output_size_vals]
    anno = OpAnno.create_op_str([ishape], [oshape])
    op = IRDimops(AdaptiveAvgPool1d, 'adaptive_avg_pool1d', signature, [anno], [input], output_size=output_size)
    if size_deps:
        size_track = output_size.value_track if isinstance(output_size, IRObject) and isinstance(output_size_val, int) \
            else ValueTrack.new(size_deps)
        _set_output_dim_tracks(op, list(input.shape[:-1]) + list(output_size_vals), {len(input.shape) - 1: size_track})
    return op


@_ignore_anno_if_dynamic('reduction')
def CrossEntropy(input, target, weight=None,
                 size_average=None, ignore_index=- 100, reduce=None,
                 reduction='mean', label_smoothing=0.0, signature = None):
    """
    torch.nn.functional.cross_entropy(
        input, target, weight=None,
        size_average=None, ignore_index=- 100, reduce=None,
        reduction='mean', label_smoothing=0.0)
    """
    reduction_val = _unwrap_value(reduction)
    if reduction_val == 'none':
        annos = [
            'C^, N -> N',
            'N C^, N -> N',
            'N C^ *, N * -> N',
        ]
    elif reduction_val == 'sum':
        annos = [
            'C^, N -> 1',
            'N+ C^, N+ -> 1',
            'N+ C^ *, N+ * -> 1'
        ]
    else:
        annos = [
            'C^, N -> 1',
            'N^ C^, N^ -> 1',
            'N^ C^ *, N^ * -> 1'
        ]
    return IRDimops(
        CrossEntropy, 'cross_entropy',
        signature, annos, [input, target],
        weight=weight, size_average=size_average, ignore_index=ignore_index,
        reduce=reduce, reduction=reduction, label_smoothing=label_smoothing
    )


def GraphAnchor(name: str, signature = None):
    """
    nnscaler.runtime.function.anchor() -> None
    """
    node = IRGraphAnchor(signature, name)
    return node


def _comparison(creator: Callable, f: Callable, name: str, signature: str,
                input, other):
    """
    if both operands are scalars, returns bool.
    if one operand is a tensor, returns a broadcasted tensor with dtype being bool.

    @param creator Callable: the outside creation function
    @param f Callable: (Scalar, Scalar) -> bools
    """
    # case 0: return constant
    if (not IR.contains_object(input)) and (not IR.contains_object(other)):
        return f(input, other)
    # case1: torch.equal(tensor1, tensor2)
    if isinstance(input, IRTensor) and isinstance(other, IRTensor):
        lshape, rshape, oshape = _handle_broadcast(input, other)
        annos = [OpAnno.create_op_str([lshape, rshape], [oshape])]
        return IRDimops(creator, name, signature, annos, [input, other])
    # case2: torch.equal(tensor1, obj2) / torch.equal(obj1, tensor2)
    if isinstance(input, IRTensor) or isinstance(other, IRTensor):
        annos = ['*, ? -> *', '?, * -> *',]
        return IRDimops(creator, name, signature, annos, [input, other])
    # case3: torch.equal(obj1, obj2)
    else:
        return IRPyFunc(signature, [input, other], [_compute_binary_op(input, other, f, name)])


def CompareGT(input, other, *, out=None, signature = None):
    """
    torch.gt(input, other, *, out=None) -> Tensor
    """
    return _comparison(CompareGT, operator.gt, 'gt', signature, input, other)


def CompareLT(input, other, *, out=None, signature = None):
    """
    torch.lt(input, other, *, out=None) -> Tensor
    """
    return _comparison(CompareLT, operator.lt, 'lt', signature, input, other)


def CompareGE(input, other, *, out=None, signature = None):
    """
    torch.ge(input, other, *, out=None) -> Tensor
    """
    return _comparison(CompareGE, operator.ge, 'ge', signature, input, other)


def CompareLE(input, other, *, out=None, signature = None):
    """
    torch.gt(input, other, *, out=None) -> Tensor
    """
    return _comparison(CompareLE, operator.le, 'le', signature, input, other)


def CompareEQ(input, other, *, out=None, signature = None):
    """
    torch.eq(input, other, *, out=None)
    """
    return _comparison(CompareEQ, operator.eq, 'eq', signature, input, other)


def CompareNE(input, other, *, out=None, signature = None):
    """
    torch.ne(input, other, *, out=None)
    """
    return _comparison(CompareNE, operator.ne, 'ne', signature, input, other)


@_ignore_anno_if_dynamic('other_or_dim', 'dim', 'keepdim')
def Max(input, other_or_dim=None, keepdim=False, *, out=None, signature = None, **kwargs):
    """
    torch.max(input)
    torch.max(input, dim, keepdim=False, *, out=None)
    torch.max(input, other, *, out=None)
    """
    assert out is None
    if 'dim' in kwargs:
        assert other_or_dim is None and 'other' not in kwargs, f'dim and other cannot be both specified, get {kwargs}'
        other_or_dim = kwargs['dim']
    if 'other' in kwargs:
        assert other_or_dim is None and 'dim' not in kwargs, f'dim and other cannot be both specified, get {kwargs}'
        other_or_dim = kwargs['other']
    if isinstance(other_or_dim, IRTensor):
        other = other_or_dim
        lshape, rshape, oshape = _handle_broadcast(input, other)
        annos = [OpAnno.create_op_str([lshape, rshape], [oshape])]
        return IRDimops(Max, 'max', signature, annos, [input, other])
    else:
        other_or_dim_val = _unwrap_value(other_or_dim)
        if other_or_dim_val is None:
            edim_in = [s + '^' for s in ShapeAnno.create_shape_str(input.shape)]
            annos = [OpAnno.create_op_str([edim_in], [['1']])]
            return IRDimops(Max, 'max', signature, annos, [input])
        elif isinstance(other_or_dim_val, int):
            keepdim_val = _unwrap_value(keepdim)
            edim_in = ShapeAnno.create_shape_str(input.shape)
            edim_in[other_or_dim_val] += '^'
            edim_out = copy.copy(edim_in)
            if keepdim_val:
                edim_out[other_or_dim_val] = '1'
            else:
                edim_out.pop(other_or_dim_val)
                if not edim_out:
                    edim_out = ['1']
            kwargs = {'dim': other_or_dim, 'keepdim': keepdim}
            annos = [OpAnno.create_op_str([edim_in], [edim_out, edim_out])]
            return IRDimops(Max, 'max', signature, annos, [input], **kwargs)


def ShapeAsTensor(input: IRTensor, signature = None):
    """
    torch._shape_as_tensor
    """
    _logger.warning(
        'shape_as_tensor is interpreted as an IRPyFunc '
        'and generate an IRObject instead of IRTensor')
    signature = 'torch._shape_as_tensor'
    dyn_dims = [dt for dt in input.dim_tracks if not dt.is_constant]
    vt = ValueTrack(is_constant=not dyn_dims, deps=[dt.value_id for dt in dyn_dims] if dyn_dims else None)
    return IRPyFunc(signature, [input], [IRObject(name='shape', value=input.shape, value_track=vt)])


# ================== Non-autograd Function Space =================

def Size(tensor, dim=None, signature = None) -> Union[List[int], IRPyFunc]:
    """
    torch.Tensor.size(tensor, dim=None)
    """
    # TODO: this IRPyFunc is replicated on all devices of the segment and consumes the whole `tensor`,
    # so when `tensor` is partitioned (on any dim), an all-gather of it is inserted just to read its size.
    # Reading the size should not need the data,
    # e.g. reuse an existing IRObject of the same dim (such as a dataloader sample's size),
    # or read the local shard and scale it by the partition number.
    assert isinstance(tensor, IRTensor)
    dim_val = _unwrap_value(dim)
    is_dyn_dim = isinstance(dim, IRObject) and not dim.is_constant
    if isinstance(dim_val, int):
        if is_dyn_dim:
            # The dim read is decided at runtime, so the size can be any dim of the tensor.
            # Otherwise `x.size(d)` with a dynamic d takes the traced dim, which can be constant.
            vt = ValueTrack.new(list(tensor.dim_tracks) + [dim])
            vt.is_constant = False
        else:
            vt = tensor.dim_tracks[dim_val]
        val = IRObject(name='size', value=tensor.shape[dim_val], value_track=vt)
        return IRPyFunc(signature, [tensor], [val], dim=dim)
    else:
        assert dim_val is None
        if is_dyn_dim:
            vt = ValueTrack.new(list(tensor.dim_tracks) + [dim])
            vt.is_constant = False
            val = IRObject(name='size', value=tensor.shape, value_track=vt)
            return IRPyFunc(signature, [tensor], [val], dim=dim)
        val = tuple(IRObject('size', value=s, value_track=t) for s, t in zip(tensor.shape, tensor.dim_tracks))
        return IRPyFunc(signature, [tensor], [val])


def Dim(tensor, signature=None) -> Union[List[int], IRPyFunc]:
    """
    torch.Tensor.dim(tensor)
    """
    assert isinstance(tensor, IRTensor)
    # constant
    return len(tensor.shape)


def _resolve_overload_args(
    args: List[Any],
    kwargs: Dict[str, Any],
    positional_arg_names: List[List[str]],
    kwarg_names: List[List[str]],
    arg_types: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Resolve the arguments of a function with multiple overloads.
    """

    def _find_first_invalid_arg_name(arg_values, overload_idx):
        for arg_name in arg_values:
            if arg_name not in positional_arg_names[overload_idx] \
                and arg_name not in kwarg_names[overload_idx]:
                return arg_name
        return None

    arg_values = dict(kwargs)

    if args:
        # some parameters are passed as positional arguments
        # overload matching is done by checking the type of the first positional argument
        # here we use unwrapped value,
        # because if it's a wrapped IRObject, it's impossible for us to select the correct overload
        arg0 = IR.try_unwrap(args[0])
        for overload_idx in range(len(positional_arg_names)):
            # if arg[0] is None, use the first overload
            if arg0 is None or isinstance(arg0, arg_types[positional_arg_names[overload_idx][0]]):
                if len(args) > len(positional_arg_names[overload_idx]):
                    raise ValueError('Received too many positional arguments')

                for i, arg in enumerate(args):
                    arg_name = positional_arg_names[overload_idx][i]
                    if arg_name in arg_values:
                        raise ValueError(f'{arg_name} is specified as a keyword argument and as a positional argument')
                    # TODO: check the type of arg
                    #       Currently we assume that the type of arg is correct
                    #       We may need to add type checking in the future
                    #       when we know 100% how pytorch handles the overloads
                    arg_values[arg_name] = arg

                if invalid_arg_name := _find_first_invalid_arg_name(arg_values, overload_idx):
                    raise ValueError(f'{invalid_arg_name} is not a valid argument for this overload')

                break
        else:
            raise ValueError('Received an invalid combination of arguments')
    else:
        # no positional arguments are passed
        # In this case, we dont' know which overload to use
        # Here we will check the arguments and report error if it doesn't match any overloads.
        invalids = [_find_first_invalid_arg_name(arg_values, i) for i in range(len(positional_arg_names))]
        if all(invalids): # all overloads have error
            # just report the invalid argument of first overload
            raise ValueError(f'{invalids[0]} is not a valid argument')

    return arg_values


def To(
    input: IRTensor,
    *args,
    **kwargs,
):
    """
    torch.Tensor.to(*args, **kwargs) → Tensor
    three overloads:
    ```
        to(Device device=None, ScalarType dtype=None, bool non_blocking=False, bool copy=False, *, MemoryFormat? memory_format=None)
        to(ScalarType dtype, bool non_blocking=False, bool copy=False, *, MemoryFormat? memory_format=None)
        to(Tensor tensor, bool non_blocking=False, bool copy=False, *, MemoryFormat? memory_format=None)
    ```
    Pytorch will try to match the overloads from top to bottom.
    We will mimic the behavior here.
    """
    assert kwargs.pop('out', None) is None
    signature = kwargs.pop('signature', 'torch.Tensor.to')

    args_types ={
        'device': (int, str, torch.device),
        'dtype': torch.dtype,
        'tensor': IRTensor,
        'non_blocking': bool,
        'copy': bool,
        'memory_format': torch.memory_format,
    }

    positional_arg_names = [
        ('device', 'dtype', 'non_blocking', 'copy'),  # 1st overload
        ('dtype', 'non_blocking', 'copy'),            # 2nd overload
        ('tensor', 'non_blocking', 'copy'),           # 3rd overload
    ]

    kwarg_names = [
        ('memory_format',),
        ('memory_format',),
        ('memory_format',),
    ]

    arg_values = _resolve_overload_args(
        args,
        kwargs,
        positional_arg_names,
        kwarg_names,
        args_types,
    )

    if arg_values.get('device', None) is not None:
        warn_msg = 'nnscaler will handle the tensor device placement, the call of torch.Tensor.to(device=...) will be ignore, ' \
                   'if you really want to put the tensor on cpu to excute some op, please wrap all related ops in an independent function ' \
                   'and using nnscaler.register_op to register this function.'
        _logger.warning(warn_msg)

    annos = ['* -> *']
    if 'tensor' in arg_values:  # overload 3
        # Here we keep tensor.dtype,
        # and discard tensor.device, because we will handle the device placement
        arg_values['dtype'] = arg_values['tensor'].dtype
        arg_values.pop('tensor')
        # TODO: It may be better if we wrap dtype in an IRObject but it will introduce a lot of code.
        #       (e.g. we need to insert a getattr op in the graph)
        return IRDimops(To, 'to', signature, annos, [input], **arg_values)
    elif 'device' not in arg_values and 'dtype' in arg_values:  # overload 2
        return IRDimops(To, 'to', signature, annos, [input], **arg_values)
    else:  # overload 1
        # remove device from kwargs because we will handle the device placement
        filtered_kwargs = {k: v for k, v in arg_values.items() if k != 'device'}
        return IRDimops(To, 'to', signature, annos, [input], **filtered_kwargs)


def GetItem(a: Any, b: Any, signature = None) -> Union[Any, IRPyFunc]:
    """_operator.getitem(a, b): return a[b]"""
    obj, index = a, b
    # tensor slice
    if isinstance(obj, IRTensor):
        # TODO: support general tensor slicing: https://pytorch.org/cppdocs/notes/tensor_indexing.html
        index = (index,) if isinstance(index, (int, slice, IRTensor, IRObject, type(None))) else tuple(index)
        return FullSlice(obj, *index)
    # object slice
    if isinstance(obj, IRObject):
        assert obj.value is not None
        unwrap_index = _unwrap_value(index)
        val = obj.value[unwrap_index]
        if isinstance(val, IRTensor) and not _dynamic_arg_objects(index):
            out = val
        elif IR.contains_object(val, lambda o: isinstance(o, IRTensor)):
            # Dynamic index or slice producing tensors: let parser fill the frame tensor(s)
            # instead of wrapping IRTensor inside a nested IRObject.
            out = IRObject.missing
        else:
            if isinstance(val, IRObject) and not _dynamic_arg_objects(index):
                # A wrapped graph input can hold an IRObject item; preserve its track without nesting.
                out = IRObject(name='getitem', value=val.value, value_track=val.value_track)
                return IRPyFunc(signature, [obj, index], [out])
            out = _derived_object('getitem', _unwrap_value(val), (obj, index))
        return IRPyFunc(signature, [obj, index], [out])
    # obj is not a IRObject, index is a IRObject
    if any_ir_object_satisfy(index, lambda a: isinstance(a, IRObject)):
        val = obj[_unwrap_value(index)]
        if not _dynamic_arg_objects(index):
            # Static index into a plain container: return the item or sliced container directly without nesting.
            return val
        if IR.contains_object(val, lambda o: isinstance(o, IRTensor)):
            return IRPyFunc(signature, [obj, index], [IRObject.missing])
        out = _derived_object('getitem', _unwrap_value(val), (index,))
        return IRPyFunc(signature, [obj, index], [out])
    return obj[index]


def SetItem(__a: Any, __b: Any, __c: Any, *additonal, signature = None) -> Union[Any, IRPyFunc]:
    """
    _operator.setitem(__a, __b, __c) / nnscaler.runtime.function.setitem(__a, *__bc)

    If __a is a IRTensor and __b is a tuple, __b will be flatten to ensure we can give each element an annotation,
    and the returned value is a IRDimops.
    If __a is a IRObject, the returned value is a IRPyFunc.

    Note that in IRDimops.new, __c might not the original __c of the setitem during parse, it may be one of the elements of the flatten __b,
    in this case, original __c is the last element in additonal, original __b is (__b, __c, *additonal[:-1]).
    """
    signature = 'nnscaler.runtime.function.setitem'
    # additional is used to receive additional parameters due to __b flatten
    # unflatten __b here if additional is not empty
    if len(additonal) > 0:
        obj, index, val = __a, (__b, __c, *additonal[:-1]), additonal[-1]
    else:
        obj, index, val = __a, __b, __c
    if isinstance(obj, IRTensor):
        # TODO: move to some function like FullSlice when ready
        # TODO: give a IRTensor as return value or return a IRDimops
        gener = iter(string.ascii_lowercase)
        # obj annotation
        edim_obj = ShapeAnno.create_shape_str(obj.shape, '^', iterator=gener)
        edim_out = copy.copy(edim_obj)

        edim_ins = [edim_obj]

        # index annotation
        idxes = index if isinstance(index, tuple) else (index,)
        for idx in idxes:
            if isinstance(idx, IRTensor):
                edim_index = ShapeAnno.create_shape_str(idx.shape, '^', iterator=gener)
                edim_ins.append(edim_index)
            elif isinstance(idx, IRObject) and any_ir_object_satisfy(idx, lambda a: isinstance(a, IRTensor)):
                raise RuntimeError(f"setitem did not support slicers include tensor now, got {idx}")
            else:
                edim_ins.append(['?'])

        # value annotation
        if isinstance(val, IRTensor):
            edim_val = ShapeAnno.create_shape_str(val.shape, '^', iterator=gener)
            edim_ins.append(edim_val)
        else:
            edim_ins.append(['?'])

        anno = OpAnno.create_op_str(edim_ins, [edim_out])
        # because we cannot annotate the tensor inside tuple/dict, so here we flatten the idxes.
        return IRDimops(SetItem, 'setitem', signature, [anno], [obj, *idxes, val])

    unwrap_index = _unwrap_value(index)
    if not isinstance(obj, IRObject) and not _dynamic_arg_objects(index):
        # Static-index update on a plain container (e.g. `s = list(x.shape); s[-1] = 4`):
        # return a shallow-copied plain container directly so item IRObjects keep their tracks
        # without producing a nested IRObject.
        obj = copy.copy(obj)
        obj[unwrap_index] = val
        return obj

    raw_obj = copy.copy(obj.value if isinstance(obj, IRObject) else obj)
    raw_obj[unwrap_index] = val
    if IR.contains_object(raw_obj, lambda o: isinstance(o, IRTensor)):
        return IRPyFunc(signature, [__a, __b, __c], [IRObject.missing])
    out = _derived_object('object', _unwrap_value(raw_obj), (obj, index, val))
    return IRPyFunc(signature, [__a, __b, __c], [out])


def Len(__obj: Any, signature = None) -> Union[Any, IRPyFunc]:
    """builtins.len"""
    if isinstance(__obj, IRTensor):
        return IRPyFunc(signature, [__obj], [IRObject(value=__obj.shape[0], value_track=__obj.dim_tracks[0])])
    elif isinstance(__obj, IRObject):
        return IRPyFunc(signature, [__obj], [_derived_object('len', len(__obj.value), (__obj,))])
    else:
        return IRPyFunc(signature, [__obj], [IRObject(value=len(__obj))])


def GetAttr(instance: object, field: str, signature = None) -> Union[List[int], IRPyFunc]:
    """
    builtins.getattr(object, name[, default])
    NOTE: only deal with the attr "shape" of IRFullTensor, because other type of object may not
    have instantiated object or the attr is not simple value.
    """
    obj, name = instance, _unwrap_value(field)
    if isinstance(obj, IRTensor):
        if name == 'shape':
            assert isinstance(obj, IRFullTensor), f"type {type(obj)} is not supported"
            shape = tuple(IRObject('shape', value=s, value_track=t) for s, t in zip(obj.shape, obj.dim_tracks))
            return IRPyFunc(signature, [instance, field], [shape])
        if name == 'dtype':
            assert isinstance(obj, IRFullTensor), f"type {type(obj)} is not supported"
            assert hasattr(obj, name), f"attr {name} is not existed in {obj}"
            return getattr(obj, name)
        if name == 'device':
            assert isinstance(obj, IRFullTensor), f"type {type(obj)} is not supported"
            # FIXME: this is hack, IRFullTensor does not have attribute "device"
            return torch.device('cpu')
        if name == 'layout':
            assert isinstance(obj, IRFullTensor), f"type {type(obj)} is not supported"
            _logger.warning("getattr of 'layout' will always return torch.strided")
            return torch.strided
        if name == 'T':
            assert isinstance(obj, IRFullTensor), f"type {type(obj)} is not supported"
            assert len(obj.shape) == 2, "only 2-dim tensor support .T operation"
            return Transpose(obj, 0, 1, signature='torch.transpose')
    if isinstance(obj, torch.finfo):
        return getattr(obj, name)
    # Multiple outputs of an op (torch.return_types, e.g. `topk(...).values`) are kept as a tuple of tensors,
    # so a named field is taken by its position, the same as `topk(...)[0]`.
    # Otherwise a getattr op is created, and its output is a placeholder without the tracks of the op outputs,
    # e.g. the dynamic batch dim of `topk(x, 2).values` is taken as constant.
    # The generated `getattr((t1, t2), 'values')` also fails at runtime, as the tuple has no such field.
    if isinstance(obj, (tuple, list)) and name in _RETURN_TYPE_FIELDS and all(isinstance(t, IRTensor) for t in obj):
        idx = _RETURN_TYPE_FIELDS[name]
        if idx < len(obj):
            return obj[idx]
    return IRPyFunc(signature, [instance, field], [IRObject.missing])


# field positions of torch.return_types used by mapped ops (topk, sort, cummax, and max / min with a dim)
_RETURN_TYPE_FIELDS = {'values': 0, 'indices': 1}


def FInfo(dtype: torch.dtype, signature = None) -> torch.finfo:
    dtype_val = _unwrap_value(dtype)
    assert isinstance(dtype_val, torch.dtype)
    return torch.finfo(dtype_val)


@_ignore_anno_if_dynamic('reduction')
def NLLLoss(input, target, weight=None, size_average=None,
            ignore_index=-100, reduce=None, reduction='mean',
            signature=None):
    """
    torch.nn.functional.nll_loss(input, target, weight=None, size_average=None,
                                 ignore_index=-100, reduce=None, reduction='mean')
    """
    if weight is not None:
        raise NotImplementedError("weight has not support for torch.nn.functional.nll_loss")
    if _unwrap_value(reduction) == 'none':
        annos = [
            'C^, N -> N',
            'N C^, N -> N',
            'N C^ *, N * -> N *'
        ]
    elif _unwrap_value(reduction) == 'sum':
        annos = [
            'C^, N -> 1',
            'N+ C^, N+ -> 1',
            'N+ C^ *, N+ * -> 1'
        ]
    elif _unwrap_value(reduction) == 'mean':
        # TODO(nishang): here should consider about the ignore idx and the scale of the result if we apply tp
        # for now, we give '^' to all anno, only replicated is allowed for mean reduction.
        annos = [
            'C^, N^ -> 1',
            'N^ C^, N^ -> 1',
            'N^ C^ *, N^ * -> 1'
        ]
    else:
        raise NotImplementedError(f'unknow reduction in torch.nn.functional.nll_loss: {reduction}')
    return IRDimops(
        NLLLoss, 'nll_loss',
        signature, annos, [input, target],
        weight=weight, size_average=size_average, ignore_index=ignore_index,
        reduce=reduce, reduction=reduction)


@_ignore_anno_if_dynamic('reduction')
def L1Loss(input, target, size_average=None, reduce=None, reduction='mean', signature=None):
    """
    torch.nn.functional.l1_loss(input, target, size_average=None, reduce=None, reduction='mean')
    """
    if not isinstance(input, IRTensor) or not isinstance(target, IRTensor):
        raise ValueError(f"expect input and target are IRTensor, but get input={input} and target={target}")
    if input.shape != target.shape:
        raise ValueError(f"shape mismatched, input shape is {input.shape}, target shape is {target.shape}")
    if _unwrap_value(reduction) == 'none':
        annos = ['*, * -> *']
    elif _unwrap_value(reduction) == 'sum':
        edim_in = ShapeAnno.create_shape_str(input.shape, '+')
        annos = [OpAnno.create_op_str([edim_in, edim_in], ['1'])]
    elif _unwrap_value(reduction) == 'mean':
        # TODO(nishang): I don't know how to give a correct tp anno, the result of loss will be scaled by tp number if we apply tp
        # for now, we give '^' to all anno, only replicated is allowed for mean reduction.
        edim_in = ShapeAnno.create_shape_str(input.shape, '^')
        annos = [OpAnno.create_op_str([edim_in, edim_in], ['1'])]
    else:
        raise NotImplementedError(f'unknow reduction in torch.nn.functional.l1_loss: {reduction}')
    return IRDimops(L1Loss, 'l1_loss', signature, annos, [input, target],
                    size_average=size_average, reduce=reduce, reduction=reduction)


def MakeTuple(inputs: Iterable, signature=None):
    """
    builtins.tuple
    1. inputs can be an IRObject or a tuple/list of any type(including IRObject)
    2. If inputs is IRObject, return IRPyFunc op
       Otherwise, return concrete value.
    """
    if not isinstance(inputs, IRObject):
        return tuple(inputs)

    if isinstance(inputs, IRTensor) or IR.contains_object(inputs.value, lambda o: isinstance(o, IRTensor)):
        return IRPyFunc(signature, inputs=[inputs], outputs=[IRObject.missing])
    ir_value = _derived_object('tuple', tuple(_unwrap_value(inputs.value)), (inputs,))
    return IRPyFunc(signature, inputs=[inputs], outputs=[ir_value])


def MakeList(inputs: Iterable, signature=None):
    """
    builtins.list
    1. inputs can be an IRObject or a tuple/list of any type(including IRObject)
    2. If inputs is IRObject, return IRPyFunc op
       Otherwise, return concrete value.
    """
    if not isinstance(inputs, IRObject):
        return list(inputs)

    if isinstance(inputs, IRTensor) or IR.contains_object(inputs.value, lambda o: isinstance(o, IRTensor)):
        return IRPyFunc(signature, inputs=[inputs], outputs=[IRObject.missing])
    ir_value = _derived_object('list', list(_unwrap_value(inputs.value)), (inputs,))
    return IRPyFunc(signature, inputs=[inputs], outputs=[ir_value])


def MakeSlice(*inputs: Iterable, signature=None):
    return slice(*inputs)


def Is(input, other, signature=None):
    if not isinstance(input, IRObject) and not isinstance(other, IRObject):
        return input is other
    else:
        return IRPyFunc(signature, [input, other], [_compute_binary_op(input, other, operator.is_, 'is')])


def IsNot(input, other, signature=None):
    if not isinstance(input, IRObject) and not isinstance(other, IRObject):
        return input is not other
    else:
        return IRPyFunc(signature, [input, other], [_compute_binary_op(input, other, operator.is_not, 'is_not')])


def ScaledDotProductAttention(query, key, value, attn_mask=None, dropout_p=0.0,
                              is_causal=False, signature = None, **kwargs):
    """
    torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)

    For a common attention, the generated anno is like (a e d^, a b^ d^, a b^ c -> a e c).
    """
    signature = 'torch.nn.functional.scaled_dot_product_attention'
    if not isinstance(query, IRTensor) or not isinstance(key, IRTensor) or not isinstance(value, IRTensor):
        raise ValueError(f'query: {query}, key: {key}, value: {value} should be IRTensor, something went wrong.')
    gener = ShapeAnno.default_ident_iterator()
    enable_gqa = kwargs.get('enable_gqa', False)
    is_gqa = bool(_unwrap_value(enable_gqa)) or (isinstance(enable_gqa, IRObject) and not enable_gqa.is_constant)
    if (
        is_gqa
        and len(query.shape) >= 3 and len(key.shape) >= 3 and len(value.shape) >= 3
        and query.shape[-3] != key.shape[-3] and key.shape[-3] != 1
    ):
        if query.shape[:-3] == key.shape[:-3] == value.shape[:-3]:
            b_shared = [next(gener) for _ in range(len(value.shape) - 3)]
            b_q, b_k, b_v, b_out = list(b_shared), list(b_shared), list(b_shared), list(b_shared)
        else:
            (b_q, b_k, b_v), b_out = _broadcast_prefix_dims(
                [query, key, value],
                [len(query.shape) - 3, len(key.shape) - 3, len(value.shape) - 3],
                gener,
            )
        qh_id = next(gener) + '^'
        kvh_id = next(gener) + '^'
        q_prefix = b_q + [qh_id]
        k_prefix = b_k + [kvh_id]
        v_prefix = b_v + [kvh_id]
        out_prefix = b_out + [qh_id]
    elif query.shape[:-2] == key.shape[:-2] == value.shape[:-2]:
        b_shared = [next(gener) for _ in range(len(value.shape) - 2)]
        q_prefix, k_prefix, v_prefix, out_prefix = (
            list(b_shared), list(b_shared), list(b_shared), list(b_shared)
        )
    else:
        (q_prefix, k_prefix, v_prefix), out_prefix = _broadcast_prefix_dims(
            [query, key, value],
            [len(query.shape) - 2, len(key.shape) - 2, len(value.shape) - 2],
            gener,
        )
    kv_seq_id = next(gener) + '^'
    v_dim_id = next(gener)
    qk_dim_id = next(gener) + '^'
    q_seq_id = next(gener)
    is_causal_maybe = _unwrap_value(is_causal) or (isinstance(is_causal, IRObject) and not is_causal.is_constant)
    if is_causal_maybe or attn_mask is not None:
        q_seq_id += '^'
    value_anno = v_prefix + [kv_seq_id, v_dim_id]
    key_anno = k_prefix + [kv_seq_id, qk_dim_id]
    query_anno = q_prefix + [q_seq_id, qk_dim_id]
    out_anno = out_prefix + [q_seq_id, v_dim_id]
    if attn_mask is not None:
        if not isinstance(attn_mask, IRTensor):
            raise ValueError(f'attn_mask: {attn_mask} should be IRTensor, something went wrong.')
        if len(attn_mask.shape) < 2 or len(attn_mask.shape) > len(out_anno):
            raise ValueError(f'attn_mask shape {attn_mask.shape} is not supported, while query/output shape has rank {len(out_anno)}')
        attn_mask_anno = []
        frozen_identifiers = []
        for index in range(len(attn_mask.shape) - 1):
            target_dim = -2 - index
            if index == 0:
                share, freeze = _broadcast_dim(attn_mask, target_dim, query, -2)
                ref_ident = query_anno[-2]
            else:
                owners = [
                    (t, target_dim) for t in (query, key, value)
                    if len(t.shape) >= -target_dim and t.shape[target_dim] != 1
                ]
                owner_t, owner_d = owners[0] if owners else (query, target_dim if len(query.shape) >= -target_dim else -2)
                share, freeze = _broadcast_dim(attn_mask, target_dim, owner_t, owner_d)
                ref_ident = out_anno[target_dim]
            attn_mask_anno.insert(0, ref_ident if share else '1')
            if freeze and not ref_ident.endswith('^') and ref_ident not in ('1', '?'):
                frozen_identifiers.append(ref_ident)
        if frozen_identifiers:
            def _freeze(annos):
                return [a + '^' if a in frozen_identifiers else a for a in annos]
            query_anno, key_anno, value_anno, out_anno = map(_freeze, (query_anno, key_anno, value_anno, out_anno))
        # the key length dim is always frozen, so only the anno matters here
        share, _ = _broadcast_dim(attn_mask, -1, key, -2)
        attn_mask_anno.append(key_anno[-2] if share else '1')
        anno = OpAnno.create_op_str([query_anno, key_anno, value_anno, attn_mask_anno], [out_anno])
        return IRDimops(ScaledDotProductAttention, 'scaled_dot_product_attention', signature, [anno], [query, key, value, attn_mask],
                    dropout_p=dropout_p, is_causal=is_causal, **kwargs)
    else:
        anno = OpAnno.create_op_str([query_anno, key_anno, value_anno], [out_anno])
        return IRDimops(ScaledDotProductAttention, 'scaled_dot_product_attention', signature, [anno], [query, key, value],
                        dropout_p=dropout_p, is_causal=is_causal, **kwargs)


@_ignore_anno_if_dynamic('other_or_dim', 'dim', 'keepdim')
def Min(input, other_or_dim=None, keepdim=False, *, out=None, signature = None, **kwargs):
    """
    torch.min(input)
    torch.min(input, dim, keepdim=False, *, out=None)
    torch.min(input, other, *, out=None)
    """
    assert out is None
    if 'dim' in kwargs:
        assert other_or_dim is None and 'other' not in kwargs, f'dim and other cannot be both specified, get {kwargs}'
        other_or_dim = kwargs['dim']
    if 'other' in kwargs:
        assert other_or_dim is None and 'dim' not in kwargs, f'dim and other cannot be both specified, get {kwargs}'
        other_or_dim = kwargs['other']
    if isinstance(other_or_dim, IRTensor):
        other = other_or_dim
        lshape, rshape, oshape = _handle_broadcast(input, other)
        annos = [OpAnno.create_op_str([lshape, rshape], [oshape])]
        return IRDimops(Min, 'min', signature, annos, [input, other])
    else:
        other_or_dim_val = _unwrap_value(other_or_dim)
        if other_or_dim_val is None:
            edim_in = [s + '^' for s in ShapeAnno.create_shape_str(input.shape)]
            annos = [OpAnno.create_op_str([edim_in], [['1']])]
            return IRDimops(Min, 'min', signature, annos, [input])
        elif isinstance(other_or_dim_val, int):
            keepdim_val = _unwrap_value(keepdim)
            edim_in = ShapeAnno.create_shape_str(input.shape)
            edim_in[other_or_dim_val] += '^'
            edim_out = copy.copy(edim_in)
            if keepdim_val:
                edim_out[other_or_dim_val] = '1'
            else:
                edim_out.pop(other_or_dim_val)
                if not edim_out:
                    edim_out = ['1']
            kwargs = {'dim': other_or_dim, 'keepdim': keepdim}
            annos = [OpAnno.create_op_str([edim_in], [edim_out, edim_out])]
            return IRDimops(Min, 'min', signature, annos, [input], **kwargs)


def Log(input, *, out=None, signature=None):
    """
    torch.log(input, *, out=None) -> Tensor
    """
    assert out is None
    if not isinstance(input, IRObject):
        return torch.log(input) if isinstance(input, torch.Tensor) else math.log(input)
    if not isinstance(input, IRTensor):
        return IRPyFunc(signature, [input], [_compute_unary_op(input, math.log, 'log')])
    edim_in = ShapeAnno.create_shape_str(input.shape)
    annos = [OpAnno.create_op_str([edim_in], [edim_in])]
    return IRDimops(Log, 'log', signature, annos, [input])


def FullLike(input, fill_value, *, dtype=None, layout=None,
             device=None, requires_grad=False, memory_format=None, signature=None):
    """
    torch.full_like(input, fill_value, *, dtype=None, layout=torch.strided, device=None, requires_grad=False, memory_format=torch.preserve_format) → Tensor
    """
    creation_function_args_check('torch.full_like', dtype=dtype, layout=layout, memory_format=memory_format)
    kwargs = {'fill_value': fill_value, 'requires_grad': requires_grad,'dtype': dtype}
    shape = ShapeAnno.create_shape_str(input.shape)
    annos = [OpAnno.create_op_str([shape], [shape])]
    return IRDimops(FullLike, 'full_like', signature, annos,[input],**kwargs)


def ZerosLike(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None, signature=None):
    """
    torch.zeros_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=torch.preserve_format) → Tensor
    """
    creation_function_args_check('torch.zeros_like', dtype=dtype, layout=layout, memory_format=memory_format)
    kwargs = {'requires_grad': requires_grad, 'dtype': dtype}
    shape = ShapeAnno.create_shape_str(input.shape)
    annos = [OpAnno.create_op_str([shape], [shape])]
    return IRDimops(ZerosLike, 'zeros_like', signature, annos, [input], **kwargs)


def OnesLike(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None, signature=None):
    """
    torch.ones_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=torch.preserve_format) → Tensor
    """
    creation_function_args_check('torch.ones_like', dtype=dtype, layout=layout, memory_format=memory_format)
    kwargs = {'requires_grad': requires_grad, 'dtype': dtype}
    shape = ShapeAnno.create_shape_str(input.shape)
    annos = [OpAnno.create_op_str([shape], [shape])]
    return IRDimops(OnesLike, 'ones_like', signature, annos, [input], **kwargs)


def RandLike(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None, signature=None):
    """
    torch.rand_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=torch.preserve_format) → Tensor
    """
    creation_function_args_check('torch.rand_like', dtype=dtype, layout=layout, memory_format=memory_format)
    kwargs = {'requires_grad': requires_grad, 'dtype': dtype}
    shape = ShapeAnno.create_shape_str(input.shape)
    annos = [OpAnno.create_op_str([shape], [shape])]
    return IRDimops(RandLike, 'rand_like', signature, annos, [input], **kwargs)


def RandnLike(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None, signature=None):
    """
    torch.randn_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=torch.preserve_format) → Tensor
    """
    creation_function_args_check('torch.randn_like', dtype=dtype, layout=layout, memory_format=memory_format)
    kwargs = {'requires_grad': requires_grad, 'dtype': dtype}
    shape = ShapeAnno.create_shape_str(input.shape)
    annos = [OpAnno.create_op_str([shape], [shape])]
    return IRDimops(RandnLike, 'randn_like', signature, annos, [input], **kwargs)


def Addmm(input: IRTensor, mat1: IRTensor, mat2: IRTensor, *, beta=1, alpha=1, out=None, signature = None):
    """
    torch.addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None) → Tensor
    """
    if out is not None:
        raise ValueError("Expected 'out' to be None")
    if len(mat1.shape) != 2 or len(mat2.shape) != 2:
        raise ValueError("mat1 and mat2 must both be 2-dimensional.")
    if mat1.shape[-1] != mat2.shape[-2]:
        raise ValueError("Shapes of mat1 and mat2 are incompatible for matrix multiplication.")
    matmul_result_shape = (mat1.shape[0], mat2.shape[1])
    if len(input.shape) < 2:
        matmul_result = IRTensor(shape=matmul_result_shape)
        lshape, rshape, oshape = _handle_broadcast(input, matmul_result)
        anno = f"{' '.join(lshape)}, {rshape[0]} k^, k^ {rshape[1]} -> {' '.join(oshape)}"
    elif len(input.shape) == 2:
        if (input.shape[0] != 1 and input.shape[0] != matmul_result_shape[0]) or \
                (input.shape[1] != 1 and input.shape[1] != matmul_result_shape[1]):
            raise ValueError("`input` shape cannot be broadcasted to match the result of mat1 @ mat2.")
        else:
            # input broadcasts to the result (see `_broadcast_dim`),
            # e.g. a dynamic dim traced as 1 may not broadcast at runtime, which freezes the result dim
            share0, freeze0 = _broadcast_dim(input, 0, mat1, 0)
            share1, freeze1 = _broadcast_dim(input, 1, mat2, 1)
            a, b = 'a^' if freeze0 else 'a', 'b^' if freeze1 else 'b'
            anno = f'{a if share0 else "1"} {b if share1 else "1"}, {a} k^, k^ {b} -> {a} {b}'
    else:
        raise ValueError("The `input` tensor does not have a compatible shape for this operation.")
    return IRDimops(Addmm, 'addmm', signature, [anno], [input, mat1, mat2], beta=beta, alpha=alpha)


def Type(tensor: IRTensor, dtype: Optional[Union[str, torch.dtype, IRObject]] = None, non_blocking: bool = False, out=None, signature=None, **kwargs):
    """
    Tensor.type(dtype=None, non_blocking=False, **kwargs) → str or Tensor
    """
    if out is not None:
        raise ValueError("Expected 'out' to be None")
    annos = ['* -> *']
    original_dtype = dtype
    dtype = _unwrap_value(dtype)
    if dtype is None:
        return IRPyFunc(signature,[tensor], [IRObject(value=str(tensor.dtype))])
    else:
        if isinstance(dtype, str):
            return IRDimops(Type, 'type', signature, annos, [tensor], dtype=original_dtype, non_blocking=non_blocking)
        elif isinstance(dtype, torch.dtype):
            return IRDimops(Type, 'type', signature, annos, [tensor], dtype=original_dtype, non_blocking=non_blocking)
        else:
            raise RuntimeError(f'function.type with unknown arg: {dtype}')


def Outer(input, vec2, *, out=None, signature=None):
    """
    torch.outer(input, vec2, *, out=None) → Tensor
    """
    if out is not None:
        raise ValueError("Expected 'out' to be None")
    if not (len(input.shape) == 1 and len(vec2.shape) == 1):
        raise ValueError("'input' and 'vec2' must both be 1-D tensors.")
    anno = 'n, m -> n m'
    return IRDimops(Outer, 'outer', signature, [anno], [input, vec2])


def Erf(input, *, out=None, signature=None):
    """
    torch.erf(input, *, out=None) → Tensor
    """
    if out is not None:
        raise ValueError("Expected 'out' to be None")
    shape = ShapeAnno.create_shape_str(input.shape)
    annos = [OpAnno.create_op_str([shape], [shape])]
    return IRDimops(Erf, 'erf', signature, annos, [input])


def Conv1D(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, signature=None):
    """
    torch.nn.functional.conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1) → Tensor
    """
    if len(input.shape) not in [2, 3]:
        raise ValueError(f"Expected input tensor to have 2 or 3 dimensions, but got {input.shape}")
    stride_val = IR.try_unwrap(stride)
    padding_val = IR.try_unwrap(padding)
    is_same_padding = padding_val == 'same'
    dilation_val = IR.try_unwrap(dilation)
    groups_val = IR.try_unwrap(groups)
    if isinstance(stride_val, int):
        stride_val = (stride_val,)
    if isinstance(dilation_val, int):
        dilation_val = (dilation_val,)
    kW = weight.shape[-1]
    effective_kernel_size = (kW - 1) * dilation_val[0]
    if isinstance(padding_val, str):
        if padding_val == 'same':
            # For 'same' padding, calculate padding needed to keep the output shape the same as input shape
            # this mode doesn’t support any stride values other than 1.
            iW = input.shape[-1]
            total_padding = (iW - 1) * stride_val[0] + effective_kernel_size + 1 - iW
            pad_ = total_padding // 2
            # NOTE: While we calculate padding for both sides, conv1d expects a single integer for symmetrical padding.
            padding_val = (pad_, )
        elif padding_val == 'valid':
            padding_val = (0, )
        else:
            raise ValueError("Unsupported padding value: {}. Use 'valid', 'same', or an integer.".format(padding_val))
    elif isinstance(padding_val, int):
        padding_val = (padding_val,)
    elif not isinstance(padding_val, tuple):
        raise ValueError("Padding must be a string ('valid', 'same'), an integer, or a tuple")

    iC, iW = input.shape[-2:]
    oC, iCg, kW = weight.shape
    oW = (iW + 2 * padding_val[0] - effective_kernel_size - 1) // stride_val[0] + 1
    (iW_anno,), (oW_anno,), (oW_track,) = _dynamic_spatial_dims(
        input, [iW], [oW], [stride, padding, dilation], same_size=is_same_padding,
        affine=[(1, 2 * padding_val[0] - effective_kernel_size - 1, stride_val[0], 1)])
    if iC // groups_val != iCg:
        raise ValueError(f'Input shape and weight shape are not compatible for the number of groups. input shape: {input.shape}, weight shape: {weight.shape}, groups: {groups_val}')
    if oC % groups_val != 0:
        raise ValueError('The output channels of weight must be divisible by the number of groups.')
    def modifier(kwargs: Dict, idx, dim, num: int, subnode_idx: int) -> Dict:
        # only for partitioning groups
        kwargs = dict(**kwargs)
        kw_groups = kwargs['groups']
        if isinstance(kw_groups, IRObject):
            _logger.warning(f'partition groups in IRObject: {kw_groups}')
            kw_groups = kw_groups.value
        kwargs['groups'] = kw_groups // num
        return kwargs
    if len(input.shape) == 2:
        if bias is None:
            if groups_val == 1:
                annos = [f'iC+ {iW_anno}, oC iC+ {kW} -> oC {oW_anno}']
                rules = None
            else:
                rules = [TransformRule([DimopSplit.D(0), DimopSplit.D(0)], [DimopSplit.D(0)], modifier)]
                annos = [f'(g {iCg}) {iW_anno}, (g {oC // groups_val}) {iCg} {kW} -> (g {oC // groups_val}) {oW_anno}']
        else:
            if groups_val == 1:
                annos = [f'iC^ {iW_anno}, oC iC^ {kW}, oC -> oC {oW_anno}']
                rules = None
            else:
                rules = [TransformRule([DimopSplit.D(1), DimopSplit.D(0), DimopSplit.D(0)], [DimopSplit.D(0)], modifier)]
                annos = [f'(g {iCg}) {iW_anno}, (g {oC // groups_val}) {iCg} {kW}, (g {oC // groups_val}) -> (g {oC // groups_val}) {oW_anno}']
    elif len(input.shape) == 3:
        if bias is None:
            # NOTE: cannot support partitioning inchannel when groups>1
            if groups_val == 1:
                annos = [f'n iC+ {iW_anno}, oC iC+ {kW} -> n oC {oW_anno}']
                rules = None
            else:
                rules = [TransformRule([DimopSplit.D(1), DimopSplit.D(0)], [DimopSplit.D(1)], modifier)]
                annos = [f'n (g {iCg}) {iW_anno}, (g {oC//groups_val}) {iCg} {kW} -> n (g {oC//groups_val}) {oW_anno}']
        else:
            # NOTE: not supported value partition of bias yet
            if groups_val == 1:
                annos = [f'n iC^ {iW_anno}, oC iC^ {kW}, oC -> n oC {oW_anno}']
                rules = None
            else:
                rules = [TransformRule([DimopSplit.D(1), DimopSplit.D(0), DimopSplit.D(0)], [DimopSplit.D(1)], modifier)]
                annos = [f'n (g {iCg}) {iW_anno}, (g {oC//groups_val}) {iCg} {kW}, (g {oC//groups_val}) -> n (g {oC//groups_val}) {oW_anno}']
    op = IRDimops(Conv1D, 'conv1d', signature, annos, [input, weight, bias] if bias is not None else [input, weight], rules,
                    stride=stride, padding=padding, dilation=dilation, groups=groups)
    return _set_output_dim_tracks(
        op, list(input.shape[:-2]) + [oC, oW],
        {len(input.shape) - 1: oW_track},
    )


def ConvTranspose1D(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1, signature=None):
    """
    torch.nn.functional.conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)
    """
    if len(input.shape) not in [2, 3]:
        raise ValueError(f"Expected input tensor to have 2 or 3 dimensions, but got {input.shape}")
    stride_val = IR.try_unwrap(stride)
    padding_val = IR.try_unwrap(padding)
    output_padding_val = IR.try_unwrap(output_padding)
    dilation_val = IR.try_unwrap(dilation)
    groups_val = IR.try_unwrap(groups)
    if isinstance(stride_val, int):
        stride_val = (stride_val,)
    if isinstance(padding_val, int):
        padding_val = (padding_val,)
    if isinstance(output_padding_val, int):
        output_padding_val = (output_padding_val,)
    if isinstance(dilation_val, int):
        dilation_val = (dilation_val,)
    if not (len(stride_val) == 1 and len(padding_val) == 1 and len(output_padding_val) == 1 and len(dilation_val) == 1):
        raise ValueError("stride, padding, output_padding, and dilation must have a length of 1")
    if weight.shape[1] % groups_val != 0:
        raise ValueError(f'Weight output channels must be divisible by groups. weight output channels: {weight.shape[1]}, groups: {groups_val}')
    if input.shape[-2] != weight.shape[0]:
        raise ValueError(f'Input channels and weight input channels must be the same. input channels: {input.shape[-2]}, weight input channels: {weight.shape[0]}')
    if input.shape[-2] % groups_val != 0 or weight.shape[0] % groups_val != 0:
        raise ValueError(f'Input shape and groups are not compatible. input shape: {input.shape}, weight shape: {weight.shape}, groups: {groups_val}')
    iW = input.shape[-1]
    kW = weight.shape[2]
    oW = (iW - 1) * stride_val[0] - 2 * padding_val[0] + dilation_val[0] * (kW - 1) + output_padding_val[0] + 1
    (iW_anno,), (oW_anno,), (oW_track,) = _dynamic_spatial_dims(
        input, [iW], [oW], [stride, padding, output_padding, dilation],
        affine=[(stride_val[0], -stride_val[0] - 2 * padding_val[0] + dilation_val[0] * (kW - 1) + output_padding_val[0] + 1, 1, 0)])
    # iC+ represents the merging of input channels
    # Example: If the input is (batch_size, 3, 32), with three input channels
    # Partition: The 3 input channels can be logically divided into 3 subsets (each subset contains 1 channel).
    # In the convolution calculation, these three subsets are combined into a whole for processing, and the output result is a new feature graph.
    if len(input.shape) == 2:
        if bias is None:
            annos = [f'iC+ {iW_anno}, iC+ oC {kW} -> oC {oW_anno}'] if groups_val == 1 else \
                    [f'(groups group_size^) {iW_anno}, (groups group_size^) oC {kW} -> (groups oC) {oW_anno}']
            op = IRDimops(ConvTranspose1D, 'conv_transpose1d', signature, annos, [input, weight],
                            bias=None, stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation)
        else:
            annos = [f'iC+ {iW_anno}, iC+ oC {kW}, oC -> oC {oW_anno}'] if groups_val == 1 else \
                    [f'(groups group_size^) {iW_anno}, (groups group_size^) oC {kW}, oC -> (groups oC) {oW_anno}']
            op = IRDimops(ConvTranspose1D, 'conv_transpose1d', signature, annos, [input, weight, bias],
                        stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation)
    if len(input.shape) == 3:
        if bias is None:
            annos = [f'n iC+ {iW_anno}, iC+ oC {kW} -> n oC {oW_anno}'] if groups_val == 1 else \
                    [f'n (groups group_size^) {iW_anno}, (groups group_size^) oC {kW} -> n (groups oC) {oW_anno}']
            op = IRDimops(ConvTranspose1D, 'conv_transpose1d', signature, annos, [input, weight],
                            bias=None, stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation)
        else:
            annos = [f'n iC+ {iW_anno}, iC+ oC {kW}, oC -> n oC {oW_anno}'] if groups_val == 1 else \
                    [f'n (groups group_size^) {iW_anno}, (groups group_size^) oC {kW}, oC -> n (groups oC) {oW_anno}']
            op = IRDimops(ConvTranspose1D, 'conv_transpose1d', signature, annos, [input, weight, bias],
                        stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation)
    return _set_output_dim_tracks(
        op, list(input.shape[:-2]) + [weight.shape[1] * groups_val, oW],
        {len(input.shape) - 1: oW_track},
    )


def Conv2D(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, signature=None):
    """
    torch.nn.functional.conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)

    NOTE: the helo-exchange partitioning is supported in IRConv2D
    TODO: partitioning groups or iC+ is possible, but need full fledged implementation of the annotation
    """
    if len(input.shape) not in [3, 4]:
        raise ValueError(f"Expected input tensor to have 3 or 4 dimensions, but got {input.shape}")
    stride_val = IR.try_unwrap(stride)
    padding_val = IR.try_unwrap(padding)
    is_same_padding = padding_val == 'same'
    dilation_val = IR.try_unwrap(dilation)
    groups_val = IR.try_unwrap(groups)
    if isinstance(stride_val, int):
        stride_val = (stride_val, stride_val)
    if isinstance(dilation_val, int):
        dilation_val = (dilation_val, dilation_val)
    if isinstance(padding_val, str):
        if padding_val == 'same':
            kH, kW = weight.shape[2:4]
            iH, iW = input.shape[-2:]
            effective_kernel_size_h = (kH - 1) * dilation_val[0] + 1
            effective_kernel_size_w = (kW - 1) * dilation_val[1] + 1
            total_padding_h = (iH - 1) * stride_val[0] + effective_kernel_size_h - iH
            total_padding_w = (iW - 1) * stride_val[1] + effective_kernel_size_w - iW
            pad_h = total_padding_h // 2
            pad_w = total_padding_w // 2
            padding_val = (pad_h, pad_w)
        elif padding_val == 'valid':
            padding_val = (0, 0)
        else:
            raise ValueError("Unsupported padding value: {}. Use 'valid', 'same', or an integer.".format(padding_val))
    elif isinstance(padding_val, int):
        padding_val = (padding_val, padding_val)
    elif not isinstance(padding_val, tuple):
        raise ValueError("Padding must be a string ('valid', 'same'), an integer, or a tuple")
    iC, iH, iW = input.shape[-3:]
    oC, iCg, kH, kW = weight.shape
    oH = (iH + 2 * padding_val[0] - dilation_val[0] * (kH - 1) - 1) // stride_val[0] + 1
    oW = (iW + 2 * padding_val[1] - dilation_val[1] * (kW - 1) - 1) // stride_val[1] + 1
    (iH_anno, iW_anno), (oH_anno, oW_anno), (oH_track, oW_track) = _dynamic_spatial_dims(
        input, [iH, iW], [oH, oW], [stride, padding, dilation], same_size=is_same_padding,
        affine=[(1, 2 * padding_val[i] - dilation_val[i] * (kk - 1) - 1, stride_val[i], 1) for i, kk in enumerate((kH, kW))])

    if iC // groups_val != iCg:
        raise ValueError(f'Input shape and weight shape are not compatible for the number of groups. input shape: {input.shape}, weight shape: {weight.shape}, groups: {groups_val}')
    if oC % groups_val != 0:
        raise ValueError('The output channels of weight must be divisible by the number of groups.')

    def modifier(kwargs: dict, idx, dim, num: int, subnode_idx: int) -> dict:
        # only for partitioning groups
        kwargs = dict(**kwargs)
        kw_groups = kwargs['groups']
        if isinstance(kw_groups, IRObject):
            kw_groups = kw_groups.value
        kwargs['groups'] = kw_groups // num
        return kwargs

    if len(input.shape) == 3:
        if bias is None:
            if groups_val == 1:
                annos = [f'iC+ {iH_anno} {iW_anno}, oC iC+ {kH} {kW} -> oC {oH_anno} {oW_anno}']
                rules = None
            else:
                # NOTE: g can be partitioned only when rules are provided
                annos = [f'(g {iCg}) {iH_anno} {iW_anno}, (g {oC // groups_val}) {iCg} {kH} {kW} -> (g {oC // groups_val}) {oH_anno} {oW_anno}']
                rules = [TransformRule([DimopSplit.D(0), DimopSplit.D(0)], [DimopSplit.D(0)], modifier)]
        else:
            # NOTE: not supported value partition of bias yet
            if groups_val == 1:
                annos = [f'iC^ {iH_anno} {iW_anno}, oC iC^ {kH} {kW}, oC -> oC {oH_anno} {oW_anno}']
                rules = None
            else:
                annos = [f'(g {iCg}) {iH_anno} {iW_anno}, (g {oC // groups_val}) {iCg} {kH} {kW}, (g {oC // groups_val}) -> (g {oC // groups_val}) {oH_anno} {oW_anno}']
                rules = [TransformRule([DimopSplit.D(0), DimopSplit.D(0), DimopSplit.D(0)], [DimopSplit.D(0)], modifier)]
    elif len(input.shape) == 4:
        if bias is None:
            if groups_val == 1:
                annos = [f'n iC+ {iH_anno} {iW_anno}, oC iC+ {kH} {kW} -> n oC {oH_anno} {oW_anno}']
                rules = None
            else:
                # NOTE: g can be partitioned only when rules are provided
                annos = [f'n (g {iCg}) {iH_anno} {iW_anno}, (g {oC // groups_val}) {iCg} {kH} {kW} -> n (g {oC // groups_val}) {oH_anno} {oW_anno}']
                rules = [TransformRule([DimopSplit.D(1), DimopSplit.D(0)], [DimopSplit.D(1)], modifier)]
        else:
            # NOTE: not supported value partition of bias yet
            if groups_val == 1:
                annos = [f'n iC^ {iH_anno} {iW_anno}, oC iC^ {kH} {kW}, oC -> n oC {oH_anno} {oW_anno}']
                rules = None
            else:
                annos = [f'n (g {iCg}) {iH_anno} {iW_anno}, (g {oC // groups_val}) {iCg} {kH} {kW}, (g {oC // groups_val}) -> n (g {oC // groups_val}) {oH_anno} {oW_anno}']
                rules = [TransformRule([DimopSplit.D(1), DimopSplit.D(0), DimopSplit.D(0)], [DimopSplit.D(1)], modifier)]

    op = IRDimops(Conv2D, 'conv2d', signature, annos, [input, weight, bias] if bias is not None else [input, weight], rules,
                    stride=stride, padding=padding, dilation=dilation, groups=groups)
    return _set_output_dim_tracks(
        op, list(input.shape[:-3]) + [oC, oH, oW],
        {len(input.shape) - 2: oH_track, len(input.shape) - 1: oW_track},
    )


def ConvTranspose2D(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1, signature = None):
    """
    torch.nn.functional.conv_transpose2d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)
    """
    if len(input.shape) not in [3, 4]:
        raise ValueError(f"Expected input tensor to have 3 or 4 dimensions, but got {input.shape}")
    stride_val = IR.try_unwrap(stride)
    padding_val = IR.try_unwrap(padding)
    output_padding_val = IR.try_unwrap(output_padding)
    dilation_val = IR.try_unwrap(dilation)
    groups_val = IR.try_unwrap(groups)
    if isinstance(stride_val, int):
        stride_val = (stride_val, stride_val)
    if isinstance(padding_val, int):
        padding_val = (padding_val, padding_val)
    if isinstance(output_padding_val, int):
        output_padding_val = (output_padding_val, output_padding_val)
    if isinstance(dilation_val, int):
        dilation_val = (dilation_val, dilation_val)
    if not (len(stride_val) == 2 and len(padding_val) == 2 and len(output_padding_val) == 2 and len(dilation_val) == 2):
        raise ValueError("stride, padding, output_padding, and dilation must have a length of 2")
    iH, iW = input.shape[-2:]
    kH, kW = weight.shape[2:4]
    oH = (iH - 1) * stride_val[0] - 2 * padding_val[0] + dilation_val[0] * (kH - 1) + output_padding_val[0] + 1
    oW = (iW - 1) * stride_val[1] - 2 * padding_val[1] + dilation_val[1] * (kW - 1) + output_padding_val[1] + 1
    (iH_anno, iW_anno), (oH_anno, oW_anno), (oH_track, oW_track) = _dynamic_spatial_dims(
        input, [iH, iW], [oH, oW], [stride, padding, output_padding, dilation],
        affine=[(stride_val[i], -stride_val[i] - 2 * padding_val[i] + dilation_val[i] * (kk - 1) + output_padding_val[i] + 1, 1, 0)
                for i, kk in enumerate((kH, kW))])
    if input.shape[-3] != weight.shape[0]:
        raise ValueError(f'Input channels and weight input channels must be the same. input channels: {input.shape[-3]}, weight input channels: {weight.shape[0]}')
    if input.shape[-3] % groups_val != 0:
        raise ValueError(f'Input shape and groups are not compatible. input shape: {input.shape}, groups: {groups_val}')
    if weight.shape[0] % groups_val != 0:
        raise ValueError(f'Weight shape and groups are not compatible. weight shape: {weight.shape}, groups: {groups_val}')
    # FIXME: inchannel is reduction dim or outchannel?
    # iC+ represents the merging of input channels
    if len(input.shape) == 3:
        if bias is None:
            annos = [f'iC+ {iH_anno} {iW_anno}, iC+ oC {kH} {kW} -> oC {oH_anno} {oW_anno}'] if groups_val == 1 else \
                    [f'(groups group_size^) {iH_anno} {iW_anno}, (groups group_size^) oC {kH} {kW} -> (groups oC) {oH_anno} {oW_anno}']
            op = IRDimops(ConvTranspose2D, 'conv_transpose2d', signature, annos, [input, weight],
                            bias=None, stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation)
        else:
            annos = [f'iC+ {iH_anno} {iW_anno}, iC+ oC {kH} {kW}, oC -> oC {oH_anno} {oW_anno}'] if groups_val == 1 else \
                    [f'(groups group_size^) {iH_anno} {iW_anno}, (groups group_size^) oC {kH} {kW}, oC -> (groups oC) {oH_anno} {oW_anno}']
            op = IRDimops(ConvTranspose2D, 'conv_transpose2d', signature, annos, [input, weight, bias],
                            stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation)
    if len(input.shape) == 4:
        if bias is None:
            annos = [f'n iC+ {iH_anno} {iW_anno}, iC+ oC {kH} {kW} -> n oC {oH_anno} {oW_anno}'] if groups_val == 1 else \
                    [f'n (groups group_size^) {iH_anno} {iW_anno}, (groups group_size^) oC {kH} {kW} -> n (groups oC) {oH_anno} {oW_anno}']
            op = IRDimops(ConvTranspose2D, 'conv_transpose2d', signature, annos, [input, weight],
                            bias=None, stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation)
        else:
            annos = [f'n iC+ {iH_anno} {iW_anno}, iC+ oC {kH} {kW}, oC -> n oC {oH_anno} {oW_anno}'] if groups_val == 1 else \
                    [f'n (groups group_size^) {iH_anno} {iW_anno}, (groups group_size^) oC {kH} {kW}, oC -> n (groups oC) {oH_anno} {oW_anno}']
            op = IRDimops(ConvTranspose2D, 'conv_transpose2d', signature, annos, [input, weight, bias],
                            stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation)
    return _set_output_dim_tracks(
        op, list(input.shape[:-3]) + [weight.shape[1] * groups_val, oH, oW],
        {len(input.shape) - 2: oH_track, len(input.shape) - 1: oW_track},
    )


def SVD(input, some=True, compute_uv=True, *, out=None, signature=None):
    """
    torch.svd(input, some=True, compute_uv=True, *, out=None)

    NOTE: the signature of torch.linalg.svd is different with torch.svd, don't forward torch.linalg.svd to this function
    """
    if not isinstance(input, IRTensor):
        raise ValueError(f"expect input is an IRTensor, but get input={input}")
    if len(input.shape) < 2:
        raise ValueError(f"expect input at least a 2-D tensor, but get input with shape {input.shape}")

    some_value = _unwrap_value(some)
    compute_uv_value = _unwrap_value(compute_uv)

    in_shape = ShapeAnno.create_shape_str(input.shape, '^')
    m, n = input.shape[-2:]
    # for the some is False or compute_uv is False
    o1_shape = copy.copy(in_shape)
    o1_shape[-1] = o1_shape[-2]
    o2_shape = [in_shape[-1] if m > n else in_shape[-2]]
    o3_shape = copy.copy(in_shape)
    o3_shape[-2] = o3_shape[-1]

    if some_value and compute_uv_value:
        o1_shape[-1] = in_shape[-2] if m < n else in_shape[-1]
        o3_shape[-1] = in_shape[-2] if m < n else in_shape[-1]

    annos = [OpAnno.create_op_str([in_shape], [o1_shape, o2_shape, o3_shape])]
    return IRDimops(SVD, 'svd', signature, annos, [input], some=some, compute_uv=compute_uv)


def Diag(input, diagonal=0, *, out=None, signature=None):
    """
    torch.diag(input, diagonal=0, *, out=None) -> Tensor
    """
    assert isinstance(input, IRTensor)
    diagonal_value = _unwrap_value(diagonal)
    # the output lengths are derived from the input dims and `diagonal`
    deps = [dt for dt in input.dim_tracks if not dt.is_constant] + _dynamic_arg_objects(diagonal)
    if len(input.shape) == 1:
        dim_len = input.shape[0]
        odim_len = dim_len + abs(diagonal_value)
        out_len = '?' if deps else str(odim_len)
        anno = f'{dim_len} -> {out_len} {out_len}'
        out_shape = [odim_len, odim_len]
    else:
        # TODO: in fact, we can partition with modifier here, will do it latter
        if diagonal_value >= 0:
            outlen = min(input.shape[0], input.shape[1] - diagonal_value)
        else:
            outlen = min(input.shape[0] + diagonal_value, input.shape[1])
        anno = f'{input.shape[0]} {input.shape[1]} -> {"?" if deps else max(0, outlen)}'
        out_shape = [max(0, outlen)]
    op = IRDimops(Diag, 'diag', signature, [anno], [input], diagonal=diagonal)
    if not deps:
        return op
    if len(input.shape) == 1 and not isinstance(diagonal, IRObject) and diagonal_value == 0:
        out_track = input.dim_tracks[0]  # the same length as the input
    else:
        out_track = ValueTrack.new(list(input.dim_tracks) + _dynamic_arg_objects(diagonal))
    return _set_output_dim_tracks(op, out_shape, {dim: out_track for dim in range(len(out_shape))})


@_ignore_anno_if_dynamic('dim')
def Gather(input: IRTensor, dim, index: IRTensor, sparse_grad=False, out=None, signature=None):
    """
    torch.gather(input, dim, index, *, sparse_grad=False, out=None) -> Tensor
    """
    dim_value = _unwrap_value(dim)
    if not (-len(input.shape) <= dim_value < len(input.shape)):
        raise ValueError(f"Dimension {dim_value} is out of bounds for input with {len(input.shape)} dimensions.")
    dim_value = (dim_value + len(input.shape)) % len(input.shape)
    if len(input.shape) != len(index.shape):
        raise ValueError("The dimensions of 'input' and 'index' must be the same.")
    for i, (dim_input, dim_index) in enumerate(zip(input.shape, index.shape)):
        if i != dim_value and dim_index > dim_input:
            raise ValueError(f"Index size {dim_index} at dimension {i} exceeds input size {dim_input} at the same dimension.")
    gener = ShapeAnno.default_ident_iterator()
    input_anno = ShapeAnno.create_shape_str(input.shape, iterator=gener)
    index_anno = ShapeAnno.create_shape_str(index.shape, iterator=gener)
    for i, (dim_input, dim_index) in enumerate(zip(input.shape, index.shape)):
        if dim_input != dim_index or not _same_length(input, i, index, i):
            input_anno[i] += '^'
            index_anno[i] += '^'
        elif i == dim_value:
            index_anno[i] = input_anno[i]
            input_anno[i] += '^'
            index_anno[i] += '^'
        else:
            index_anno[i] = input_anno[i]
    anno = OpAnno.create_op_str([input_anno, '?', index_anno], [index_anno])
    return IRDimops(Gather, 'gather', signature, [anno], [input, dim, index], sparse_grad=sparse_grad)


def Ceil(input: IRTensor, out=None, signature=None):
    """
    # torch.ceil(input, *, out=None) → Tensor
    """
    if out is not None:
        raise ValueError("Expected 'out' to be None")
    annos = ['* -> *']
    return IRDimops(Ceil, 'ceil', signature, annos, [input])


def Sign(input: IRTensor, out=None, signature=None):
    """
    torch.sign(input, *, out=None) → Tensor
    """
    if out is not None:
        raise ValueError("Expected 'out' to be None")
    annos = ['* -> *']
    return IRDimops(Sign, 'sign', signature, annos, [input])


def Unfold(input: IRTensor, kernel_size, dilation=1, padding=0, stride=1, signature=None):
    """
    Extracts sliding local blocks from a batched input tensor.
    torch.nn.functional.unfold(input, kernel_size, dilation=1, padding=0, stride=1)
    """
    if not isinstance(input, IRTensor) or len(input.shape) != 4:
        raise ValueError("Input must be an IRTensor with 4 dimensions, [N, C, H, W].")

    def _to_pair(val):
        uval = _unwrap_value(val)
        return (uval, uval) if isinstance(uval, int) else tuple(uval)

    ks = _to_pair(kernel_size)
    dil = _to_pair(dilation)
    pad = _to_pair(padding)
    st = _to_pair(stride)
    N, C, H, W = input.shape
    H_out = (H + 2 * pad[0] - dil[0] * (ks[0] - 1) - 1) // st[0] + 1
    W_out = (W + 2 * pad[1] - dil[1] * (ks[1] - 1) - 1) // st[1] + 1
    L = H_out * W_out
    kernel_area = ks[0] * ks[1]
    size_args = [kernel_size, dilation, padding, stride]
    (H_anno, W_anno), _, out_tracks = _dynamic_spatial_dims(input, [H, W], [H_out, W_out], size_args)
    # L (= H_out * W_out) is dynamic if any output spatial dim is.
    # Its dependencies are the input dims and arguments,
    # as the per-dim output tracks are not in the graph.
    is_dyn_L = any(vt is not None for vt in out_tracks)
    L_anno = '?' if is_dyn_L else str(L)
    # A dynamic kernel size changes the output channel dim (C * kernel_area).
    # It cannot be written as `(C k)` then, so C is frozen to keep the partition semantics right.
    kernel_deps = _dynamic_arg_objects(kernel_size)
    if kernel_deps:
        anno = f'N C^ {H_anno} {W_anno} -> N ? {L_anno}'
    else:
        anno = f'N C {H_anno} {W_anno} -> N (C {kernel_area}) {L_anno}'
    op = IRDimops(
        Unfold, 'unfold', signature, [anno], [input],
        kernel_size=kernel_size, dilation=dilation, padding=padding, stride=stride,
    )
    L_track = ValueTrack.new(list(input.dim_tracks[2:]) + _dynamic_arg_objects(*size_args)) if is_dyn_L else None
    C_track = ValueTrack.new([input.dim_tracks[1]] + kernel_deps) if kernel_deps else None
    return _set_output_dim_tracks(op, [N, C * kernel_area, L], {1: C_track, 2: L_track})


def Sigmoid(input, *, out=None, signature=None):
    '''
    torch.sigmoid(input, *, out=None) → Tensor
    '''
    if out is not None:
        raise ValueError("Expected 'out' to be None")
    annos = ['* -> *']
    return IRDimops(Sigmoid, 'sigmoid', signature, annos, [input])


def Item(input, signature = None):
    """
    torch.Tensor.item()
    """
    # set output value to IRObject.missing_value,
    # because the output is unknown here.
    # It will be filled with real value in parser.
    return IRPyFunc(
        signature, inputs=[input],
        outputs=[IRObject('item', value=IRObject.missing_value, is_constant=False)],
        constant_foldable=False
    )


def DictKeys(o: Union[Dict, IRObject], signature=None):
    signature = 'nnscaler.runtime.function.dict_keys'

    if not isinstance(o, dict) and not (isinstance(o, IRObject) and isinstance(o.value, dict)):
         raise ValueError(f'the input should be a dict or an IRObject with dict value, but get {o}')

    # put tuple of keys as value, because tuple supports all operations of dict.keys()
    value = tuple(o.keys() if isinstance(o, dict) else o.value.keys())

    # set is_constant to False to make sure it will never be folded.
    ir_value = IR.new('dictkeys', value, is_constant=False)
    return IRPyFunc(signature, inputs=[o], outputs=[ir_value])


def DictValues(o: Union[Dict, IRObject], signature=None):
    signature = 'nnscaler.runtime.function.dict_values'

    if not isinstance(o, dict) and not (isinstance(o, IRObject) and isinstance(o.value, dict)):
         raise ValueError(f'the input should be a dict or an IRObject with dict value, but get {o}')

    # put tuple of values as value, because tuple supports all operations of dict.values()
    value = o.values() if isinstance(o, dict) else o.value.values()

    # set is_constant to False to make sure it will never be folded.
    ir_value = IR.new('dictvalues', value, is_constant=False)
    return IRPyFunc(signature, inputs=[o], outputs=[ir_value])


def DictItems(o: Union[Dict, IRObject], signature=None):
    signature = 'nnscaler.runtime.function.dict_items'

    if not isinstance(o, dict) and not (isinstance(o, IRObject) and isinstance(o.value, dict)):
         raise ValueError(f'the input should be a dict or an IRObject with dict value, but get {o}')

    # put tuple of kv pairs as value, because tuple supports all operations of dict.items()
    value = o.items() if isinstance(o, dict) else o.value.items()

    # set is_constant to False to make sure it will never be folded.
    ir_value = IR.new('dictitems', value, is_constant=False)
    return IRPyFunc(signature, inputs=[o], outputs=[ir_value])
