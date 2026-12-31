#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import inspect
import re
from typing import Generator, Iterable, List, Any, Optional, Tuple, Dict
import logging

import torch

from nnscaler.ir.cten import IR, IRCell, IRTensor, IRObject, IRExpr, SymExpr
from nnscaler.ir.tensor import IRSubTensor
from nnscaler.ir.operator import IRDataOperation, IRFwOperation
from nnscaler.ir.adapter import IRWeightReducer, IRAdapter
from nnscaler.ir.adapter.prim import CommPrim, ShapeCommPrim, dynamic_shape_template

from nnscaler.graph.segment import IRSegment

from nnscaler.codegen.frontend_mapping import Sign2EmitRule
from nnscaler.graph.parser.register import EmitContext, accepts_emit_context

from nnscaler.flags import CompileFlag
from nnscaler.utils import first_or

_logger = logging.getLogger(__name__)


def collect_known_vids(
    var_name: str,
    obj: Any,
    known_vids: Dict[int, str],
    shape_sources: Dict[str, str],
    vid_to_svar: Optional[Dict[int, str]] = None,
) -> None:
    """
    Populate `known_vids[value_id] -> runtime Python expression` from a live object,
    recording every referenced `IRTensor` (standalone or nested inside a tuple/list/dict)
    as a dedicated `_<var>_shape` variable in `shape_sources`
    (`_<sanitized_var>_<tid>_shape` for a tensor nested in a container, see below).

    if vid_to_svar is provided, it will be populated with the mapping from value IDs to their corresponding shape variable names.

    For example:
    1. For a tensor `t`:
        shape_sources['_t_<tid>_shape'] = 't_<tid>.shape'   # the variable name `t_<tid>` has the tid
        known_vids[t.dim_tracks[0].value_id] -> '_t_<tid>_shape[0]'
    2. For `samples['tokens']`:
        shape_sources['_samples_tokens_<tid>_shape'] = "samples['tokens'].shape"
        known_vids[tokens.dim_tracks[0].value_id] -> '_samples_tokens_<tid>_shape[0]'
    3. For an IR object `obj` with a tracked int value:
        known_vids[obj.value_track.value_id] -> 'var_name'
    4. For a nested structure (tuple, list, dict) containing tensors or IR objects:
        known_vids for each element will be populated recursively.

    Args:
        var_name (str): the variable name corresponding to `obj`
        obj (Any): the live object
        known_vids (Dict[int, str]): mapping from value IDs to their corresponding expressions
        shape_sources (Dict[str, str]): records `<shape_var> -> '<expr>.shape'`
            for every `IRTensor` that contributes a new dynamic `value_id`.
        vid_to_svar (Dict[int, str], optional): records `value_id -> <shape_var>` for tensor dims.
    """
    if isinstance(obj, IRTensor):
        if obj.is_attr() or obj.is_scalar_tensor():
            return
        # Leading `_` guarantees a valid Python identifier even if `var_name` starts with `_<digit>`.
        if var_name.isidentifier():
            # A variable name is unique to its tensor (it already ends with the tid, e.g. `x_38`).
            svar = f'_{var_name}_shape'
        else:
            # A tensor nested in a container (e.g. `samples['tokens']` or `t[0]`) keeps its tid:
            # different expressions can be sanitized to the same name (e.g. `a['b_c']` and `a['b']['c']`).
            svar = f"_{re.sub(r'[^0-9a-zA-Z_]+', '_', var_name).strip('_')}_{obj.tid}_shape"
        added = False
        for d, dt in enumerate(obj.dim_tracks):
            if dt.is_constant or dt.value_id in known_vids:
                continue
            if isinstance(obj, IRSubTensor):
                if obj.shape[d] <= 0 or obj.parent.shape[d] % obj.shape[d] != 0:
                    # Skip this dimension if the shape is not positive or not divisible by the parent shape
                    # which means we will need a runtime shape sync.
                    continue
                scale = obj.parent.shape[d] // obj.shape[d]
            else:
                scale = 1
            known_vids[dt.value_id] = f'{svar}[{d}]' if scale == 1 else f'({svar}[{d}] * {scale})'
            if vid_to_svar is not None:
                vid_to_svar[dt.value_id] = svar
            added = True
        if added:
            shape_sources.setdefault(svar, f'{var_name}.shape')
        return
    if IR.is_object(obj):
        if isinstance(obj.value, int) and not isinstance(obj.value, bool):
            if not obj.value_track.is_constant:
                known_vids.setdefault(obj.value_track.value_id, var_name)
            return
        obj = obj.value
    if isinstance(obj, (tuple, list)):
        for i, elem in enumerate(obj):
            collect_known_vids(f'{var_name}[{i}]', elem, known_vids, shape_sources, vid_to_svar)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, (str, int, float)):
                collect_known_vids(f'{var_name}[{k!r}]', v, known_vids, shape_sources, vid_to_svar)


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A437 [violated] The receiver shape computed from sym_expr equals the runtime shape of the moved
#   tensor
# - A442 [held] The move shape for an intersection chunk equals runtime_full // (traced_full /
#   traced_chunk)
def resolve_prim_shape_expr(
    prim: ShapeCommPrim,
    known_vids: Dict[int, str],
    used_vids: Optional[set] = None,
) -> Optional[str]:
    """
    Resolve the runtime `shape` expression for a dynamic `SHAPE_COMM_PRIMS` from `known_vids`.

    For each dim, the expression is resolved
    1. from `known_vids` if the value ID is known
    2. from `sym_expr` if available and can be converted to a Python expression
    3. otherwise it falls back to a runtime shape sync.

    Args:
        prim (ShapeCommPrim): the shape communication primitive
        known_vids (Dict[int, str]): mapping from value IDs to their corresponding variable names
        used_vids (set, optional): if given, collects the `value_id`s referenced from `known_vids`.

    Returns:
        Optional[str]: the resolved shape expression if possible, otherwise None
    """
    ref_t = first_or(prim.inputs() + prim.outputs(), lambda t: isinstance(t, IRSubTensor))
    if ref_t is None:
        return None
    if ref_t.is_scalar_tensor():
        return '()'
    dim_exprs: List[str] = []
    for d, prim_len in enumerate(prim.kwargs['shape']):
        dt = ref_t.dim_tracks[d]
        if dt.is_constant:
            dim_exprs.append(repr(prim_len))
            continue
        full_expr = known_vids.get(dt.value_id)
        if full_expr is not None:
            if used_vids is not None:
                used_vids.add(dt.value_id)
        elif dt.sym_expr is not None:
            full_expr = SymExpr.to_py_expr(dt.sym_expr, known_vids, used_vids)
        # Fall back to runtime shape sync if the dim cannot be expressed, was traced as 0
        # (e.g. empty tensor where shard ratio `0 / 0` is indeterminate), or has a non-integer ratio.
        if full_expr is None or prim_len <= 0 or ref_t.parent.shape[d] % prim_len != 0:
            return None
        ratio = ref_t.parent.shape[d] // prim_len
        dim_exprs.append(full_expr if ratio == 1 else f'({full_expr} // {ratio})')
    return f'({dim_exprs[0]},)' if len(dim_exprs) == 1 else f'({", ".join(dim_exprs)})'


class IRValue:
    """
    A wrapper of the tensor name (as a variable name).
    This is used to avoid the tensor name to be quoted in repr.
    repr('name') => "'name'"
    repr(IRValue('name')) => "name"
    """
    def __init__(self, name: str):
        self.name = name

    def __repr__(self):
        return self.name


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A499 [violated] Every literal returned by _safe_repr_value is a valid Python expression in the
#   generated module's namespace
# - A507 [violated] Every non-IR value accepted by the isinstance whitelist has a repr that is a
#   valid literal in the gencode namespace
# - A611 [violated] repr() of every whitelisted constant evaluates back to the same value in the
#   gencode namespace
def _safe_repr_value(val: Any, prefix_attr: Optional[str] = None,
    *,
    strip_star: bool = True,
) -> Any:
    """
    Return repr-able value of a tensor or value.
    For tensor, return IRValue({prefix}{tensor.name}_{tensor.tid})
    For non-tensor, return as it is

    Args:
        val (Any): tensor or non-tensor value
        prefix_attr (str): prefix to the tensor name if the tensor is an attribute
        strip_star (bool): whether to strip leading * for *args and **kwargs
    Returns:
        the val that can be repr safely
    """
    if isinstance(val, IRValue):
        return val
    if isinstance(val, IRObject):
        tensor_name = val.name
        if strip_star:
            tensor_name = tensor_name.lstrip('*')
        tensor_name = tensor_name.replace('.', '_')
        name = '_'.join([tensor_name, str(val.tid)])
        if prefix_attr is not None and val.is_attr():
            name = prefix_attr + name
        return IRValue(name)
    elif isinstance(val, IRExpr):
        ops = [repr(_safe_repr_value(o, prefix_attr, strip_star=strip_star)) for o in val.operands]
        if val.op is None:
            return IRValue(ops[0])
        if val.op in IRExpr._CALL_OPS:
            return IRValue(f"{IRExpr._CALL_OPS[val.op][0]}({', '.join(ops)})")
        if len(ops) == 1:
            return IRValue(f'({val.op}{ops[0]})')
        assert len(ops) == 2, f"Unsupported number of operands for binary operation: {len(ops)}"
        return IRValue(f'({ops[0]} {val.op} {ops[1]})')
    elif isinstance(val, slice):
        return slice(_safe_repr_value(val.start, prefix_attr, strip_star=strip_star), _safe_repr_value(val.stop, prefix_attr, strip_star=strip_star), _safe_repr_value(val.step, prefix_attr, strip_star=strip_star))
    elif isinstance(val, dict):
        return {_safe_repr_value(k, prefix_attr, strip_star=strip_star): _safe_repr_value(v, prefix_attr, strip_star=strip_star) for k, v in val.items()}
    elif isinstance(val, list):
        return [_safe_repr_value(v, prefix_attr, strip_star=strip_star) for v in val]
    elif isinstance(val, tuple):
        # TODO: support subclasses of tuple, like torch.Size?
        return tuple(_safe_repr_value(v, prefix_attr, strip_star=strip_star) for v in val)
    elif isinstance(val, (int, str, bool, float, type(None), bytes, type(Ellipsis), torch.dtype)):
        return val
    elif isinstance(val, torch.device):
        # use device string representation
        # this should be rarely used
        # as we will ignore device parameters.
        return val.type if val.index is None else f'{val.type}:{val.index}'
    raise ValueError(f'Unsupported data type: {type(val)}')


def _safe_str_dict(val: Dict[str, Any], prefix_attr: Optional[str] = None) -> Dict[str, str]:
    """
    Return str-able value of a dict of tensors or values.
    """
    return {k: repr(_safe_repr_value(v, prefix_attr)) for k, v in val.items()}


class CodeEmission:
    """
    Basic emission
    """
    def node_name(self, node: IRCell) -> str:
        return f"{node.name}{node.cid}"

    def tensor_name(self, val: Any, prefix_attr: Optional[str] = None,
        *,
        strip_star: bool = True,
    ) -> str:
        """
        Return representation of a value or a tensor.
        For tensor, return the {prefix}{tensor.name}_{tensor.tid}
        For non-tensor, return its repr

        Args:
            val (Any): tensor or non-tensor value
            prefix_attr (Optional[str]): prefix to the tensor name if the tensor is an attribute
            strip_star (bool): whether to strip leading * for *args and **kwargs
                You should set it to False when you want to generate code for
                function arguments.
        Returns:
            representation of the val in str
        """
        return repr(_safe_repr_value(val, prefix_attr, strip_star=strip_star))

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A506 [violated] Every graph output rendered into a 'return' statement evaluates in the
    #   gencode namespace to a value equal to (and of the same type as) the traced output
    def complex_name(self, val: Any, prefix_attr: Optional[str]=None) -> str:
        """
        Return the val name with complex data type over IRObject
        Currently support complex data type of Dict, List, Tuple, IRObject
        """
        modifier = lambda t: IRValue(self.tensor_name(t, prefix_attr))
        val = IRSegment.modify_objects_of_complex(val, modifier)
        # TODO: use repr() instead of str()
        return str(val)

    def tuple_name(self, tensors: List[Any],
                   skip_attr: bool = False, prefix_attr: Optional[str] = None) -> str:
        """
        Return the tupled tensor name.

        @param tensors List[Any]: list of any value
        @param skip_attr bool: whether to skip graph attribute in the tensors
        @param prefix_attr bool: whether to add a prefix for graph attribute

        @return name str: the tupled tensor name
        """
        names = []
        for t in tensors:
            if isinstance(t, IRTensor) and skip_attr and t.is_attr():
                continue
            names.append(self.tensor_name(t, prefix_attr))
        # TODO: use repr()
        name = '(' + ', '.join(names + ['']) + ')'
        return name

    def return_name(self, tensors: List[Any],
                    skip_attr: bool = False, prefix_attr: Optional[str] = None) -> str:
        names = []
        for t in tensors:
            if isinstance(t, IRTensor) and skip_attr and t.is_attr():
                continue
            names.append(self.tensor_name(t, prefix_attr))
        names = '_' if len(names) == 0 else ', '.join(names)
        return names

    def return_name_complex(self, vals: List[Any],
                            skip_attr: bool = False, prefix_attr: Optional[str] = None) -> str:
        names = []
        for t in vals:
            if isinstance(t, IRObject) and skip_attr and t.is_attr():
                continue
            names.append(self.complex_name(t, prefix_attr))
        names = '_' if len(names) == 0 else ', '.join(names)
        return names

    def kwargs_name(self, **kwargs) -> str:
        """Get kwarg name"""
        names = []
        # turn object into name
        modifier = lambda t: IRValue(self.tensor_name(t))
        kwargs = IRSegment.modify_objects_of_complex(kwargs, modifier)
        for name, val in kwargs.items():
            # TODO: use repr() instead of str()
            # names.append(f'{name}={repr(val)}')
            # the problem here is current adapter prims use dtype as str for code generation
            # It is too big change for now, and will fix it later.
            names.append(f'{name}={val}')
        name = ', '.join(names)
        return name

    def kwargs_dict(self, **kwargs) -> Dict[str, str]:
        """Get kwarg dict
        Key is the orignial string
        And value is the `repr` of the value,
        so you can safely use it in the code generation
        """
        return _safe_str_dict(kwargs)


class FuncEmission(CodeEmission):
    def __init__(self):
        super().__init__()
        self._emit_rules = Sign2EmitRule()

    def emit_dataloader(self, node: IRDataOperation) -> List[str]:
        outputs = self.return_name(node.outputs())
        return [f'{outputs} = next({self.tensor_name(node.input(0))})']

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A220 [violated] Attribute tensors in kwargs are rendered with prefix_attr (self.).
    # - A316 [held] Tensor kwargs are emitted by bare local name {name}_{tid}, without the self.
    #   attribute prefix
    def emit_fnode(self, node: IRFwOperation, runtime_devid: int, plan_ndevs: int, runtime_ndevs: int,
                   prefix_attr: str = None, *, share_scale_unit_code: bool = False) -> List[str]:
        """Emit forward node code

        The result will look like (the lines are split into `List[str]`)
        ```
        # comment if have
        tensor_3333 = torch.view(tensor_2222, [1,2,3,4,5])
        ```

        The fields storing intermediate codes that are populated by this method:
        -   NONE

        Args:
            node (IRFwOperation): the forward node to emit
            runtime_devid (int): the device id at the runtime
            plan_ndevs (int): the number of devices in the scale unit
            runtime_ndevs (int): the number of devices at the runtime, which is a multiple of `plan_ndevs`
            prefix_attr (str): prefix to the tensor name
            share_scale_unit_code (bool): whether the generated code is shared by all scale units.
                If True, `runtime_devid` is the device id inside the scale unit, and the emit rule
                gets an `EmitContext` without a concrete scale unit index. Legacy emit rules
                (taking runtime_devid, plan_ndevs, runtime_ndevs) cannot be used in this mode.

        Returns:
            List[str]: the lines of the statements of the final Python code
        """
        assert isinstance(node, IRFwOperation)
        codes = []
        # insert comment
        if node.comment is not None:
            codes.append(f'# {node.comment}')
        if CompileFlag.line_timer:
            codes.append(f'nnscaler.runtime.function.print_time({repr(node.comment or node.signature)})')

        signature = node.signature
        # setup arg string
        inputs = [self.tensor_name(t, prefix_attr=prefix_attr) for t in node.inputs()]
        # setup kwarg string
        kwargs = self.kwargs_dict(**node.kwargs)

        emit_rule = self._emit_rules.map(signature)
        if accepts_emit_context(emit_rule):
            ctx = EmitContext(
                plan_devid=runtime_devid % plan_ndevs,
                plan_ngpus=plan_ndevs,
                runtime_ngpus=runtime_ndevs,
                scale_unit_index=None if share_scale_unit_code else runtime_devid // plan_ndevs,
            )
            body = emit_rule(node, inputs, kwargs, ctx)
        elif share_scale_unit_code:
            raise RuntimeError(
                f"The emit function of {signature} uses the legacy signature "
                f"(node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs), "
                f"which cannot generate code shared by all scale units."
            )
        else:
            body = emit_rule(node, inputs, kwargs, runtime_devid, plan_ndevs, runtime_ndevs)

        def _to_tuple_str(names: List[str]) -> str:
            if len(names) == 1:
                return f'({names[0]}, )'
            return '(' + ', '.join(names) + ')'

        def _insert_hook(outputs=None, is_pre: bool=False, output_len: int = 0):
            hook = node.pre_hook if is_pre else node.post_hook
            if not hook:
                return
            module_path = inspect.getmodule(hook).__name__
            fsig = f'{module_path}.{hook.__name__}'
            kw_pairs = list()
            for key, val in kwargs.items():
                code = f'{key}={val}'
                kw_pairs.append(code)
            # call_hook skips the hook when a recompute region replays the op in backward.
            codes.append(
                f'nnscaler.runtime.function.call_hook({fsig}, self, ' +
                    repr(node.hook_meta) + ', ' +
                    f"{_to_tuple_str(inputs)}, " +
                    f"dict({', '.join(kw_pairs)})" +
                    ('' if is_pre else ', ' + outputs) +
                ')'
            )

        _insert_hook(is_pre=True)

        if len(node.outputs()) == 0:
            codes.append(body)
            _insert_hook(is_pre=False, outputs='None')
        else:
            irobj_path = {}
            def r(t, current_path):
                if isinstance(t, IRObject):
                    irobj_path[t] = current_path
                elif isinstance(t, (list, tuple)):
                    for i, v in enumerate(t):
                        r(v, current_path + [i])
                elif isinstance(t, dict):
                    for k, v in t.items():
                        r(v, current_path + [k])
                else:
                    # do nothing
                    pass
            r(node.outputs(), [])
            if all(len(x) == 1 for x in irobj_path.values()):
                # if all IRObjects are leafs, we can directly assign the output
                outputs = [self.tensor_name(t) for t in node.outputs()]
                outputs_str = ', '.join(outputs)
                codes.append(f'{outputs_str} = {body}')
                _insert_hook(
                    outputs=outputs_str if len(node.outputs()) == 1 else _to_tuple_str(outputs),
                    is_pre=False
                )
            else:
                outputs = []
                im_outputs = []
                for t in node.outputs():
                    if isinstance(t, IRObject):
                        outputs.append(self.tensor_name(t))
                    else:
                        # new intermediate output
                        im_ouptut = self.tensor_name(IRObject('im_output'))
                        im_outputs.append(im_ouptut)
                        outputs.append(im_ouptut)
                outputs_str = ', '.join(outputs)
                codes.append(f'{outputs_str} = {body}')
                _insert_hook(
                    outputs=outputs_str if len(node.outputs()) == 1 else _to_tuple_str(outputs),
                    is_pre=False
                )

                for t, path in irobj_path.items():
                    if len(path) == 1: # immediate output, skip
                        continue
                    out = outputs[path[0]]
                    for p in path[1:]:
                        out = f'{out}[{repr(p)}]' # extract step by step
                    codes.append(f'{self.tensor_name(t)} = {out}')
                # release intermediate outputs
                # because they are not used in the future, and don't managed by lifecycle
                for im_output in im_outputs:
                    codes.append(f'del {im_output}')

        return codes

    @staticmethod
    def shape_arg_name(prim_idx: int) -> str:
        return f'_shape_{prim_idx}'

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A320 [violated] A custom autograd adapter with several local inputs is called with unpacked
    #   arguments matching its forward signature
    # - A324 [violated] A custom autograd adapter call passes one positional argument per adapter
    #   input
    # - A496 [held] A pending async prim output is waited before any later prim in the same adapter
    #   consumes it, so a producer-side all_gather followed by move has no window
    def emit_adapter(self, node: IRAdapter, prefix_attr: Optional[str] = None,
                     async_op: bool = False, autograd_extra_args: Optional[List[str]] = None,
                     use_shape_args: bool = False) -> List[str]:
        """
        Emit the statment of the adapter call

        The resultant `List[str]` will be lines of the statements of the final
        Python method for the targeted Segment,
        without the method signature and the return statement.

        Args:
            node (IRAdapter)
            prefix_attr (str | None): prefix to the tensor name
            async_op (bool): whether to enable async communication
            autograd_extra_args (List[str] | None): extra leading arguments of the `.apply(...)` call
                of an autograd adapter (see `AutogradAdapterCodeGen.gen`).
            use_shape_args (bool): if True, reference `_shape_0`, `_shape_1`, ... parameters for dynamic
                shape-requiring CommPrims; otherwise emit the `(None | int, ...)` template directly.
        """
        codes = []
        assert len(node.device) == 1, f"Expected adapter to be dispatched:\n{node.extra_repr()}"
        # an autograd adapter (a custom differentiable one, whose `signature` has been set to
        # `AdapterXX.apply` of its generated `torch.autograd.Function`) is emitted as that single
        # call; any other adapter is emitted as the sequence of its primitives.
        is_autograd_adapter = node.is_custom_autograd
        prims = [node] if is_autograd_adapter else [prim for prim in node.prims]

        # Outputs of asynchronous communication still carry pending work, keyed
        # by the returned tensor object. Any consumer inside this adapter must
        # wait first: a local transform such as chunk would otherwise read the
        # buffer before the data arrives and return a new tensor that no longer
        # maps to the registered handle, so later waits would be silent no-ops.
        pending = set()
        for prim_idx, prim in enumerate(prims):
            if async_op:
                for inp in prim.inputs():
                    if inp.tid not in pending:
                        continue
                    name = self.tensor_name(inp, prefix_attr=prefix_attr)
                    codes.append(f'{name} = nnscaler.runtime.executor.AsyncCommHandler().wait({name})')
                    pending.remove(inp.tid)
            if len(prim.inputs()) == 1:
                itensors = self.tensor_name(prim.inputs()[0], prefix_attr=prefix_attr)
            else:
                itensors = self.tuple_name(prim.inputs(), prefix_attr=prefix_attr)
            if is_autograd_adapter and autograd_extra_args:
                itensors = ', '.join(autograd_extra_args + [itensors])
            prim_kwargs = dict(prim.kwargs)
            if not is_autograd_adapter and (tmpl := dynamic_shape_template(prim)) is not None:
                # `tmpl is not None` means that the shape of this prim is dynamic.
                # Use `tmpl` (runtime shape sync) when `use_shape_args` is False.
                # `is_autograd_adapter` handles dynamic shapes in `AutogradAdapterCodeGen.emit_prim`.
                prim_kwargs['shape'] = self.shape_arg_name(prim_idx) if use_shape_args else tmpl
            if async_op and isinstance(prim, CommPrim):
                prim_kwargs['async_op'] = True
                pending.update(out.tid for out in prim.outputs() if isinstance(out, IRTensor))
            kwargs = self.kwargs_name(**prim_kwargs)
            outputs = self.return_name(prim.outputs())
            if CompileFlag.line_timer:
                codes.append(f'nnscaler.runtime.function.print_time({repr(prim.signature)})')
            code = f'{outputs} = {prim.signature}({itensors}, {kwargs})'
            codes.append(code)
        return codes

    def emit_reducer(self, node: IRWeightReducer) -> List[str]:
        """
        Emit the statment to invoke a reducer object.

        The fields storing intermediate codes that are populated by this method:
        -   NONE
        """
        reducer_name = f'self.wreducer{node._id}'
        codes = []
        if CompileFlag.line_timer:
            codes.append(f'nnscaler.runtime.function.print_time({repr(reducer_name)})')
        codes.append(f'{reducer_name}.sync_grads()')
        return codes

    def emit_release(self, tensors: Iterable[IRTensor]) -> str:
        tnames : Generator = (self.tensor_name(t) for t in tensors)
        return 'del ' + ', '.join(tnames)

    def emit_release_storage(self, tensors: Iterable[IRTensor]) -> str:
        tnames : Generator = (self.tensor_name(t) for t in tensors)
        return f'nnscaler.runtime.executor.release_storage({", ".join(tnames)})'

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A327 [violated] The segment holding the loss gets the loss in output_tensors for backward
    # - A335 [violated] Every forward output whose grad is a backward input appears in
    #   output_tensors (grads of distinct outputs are distinct)
    # - A347 [inconclusive] No accepted flat-graph plan puts two same-grad value pieces in one
    #   segment's outputs with a live downstream segment
    def get_backward_callsite_io_tensors(
        self, bwop: IRCell
    ) -> Tuple[List[IRSubTensor], List[IRSubTensor], List[IRSubTensor], List[IRSubTensor]]:
        """
        Get backward inputs and outputs

        A tuple of 4 lists will be returned:
        ```
        (input_tensors, output_tensors, output_grads, input_grads)
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~  ~~~~~~~~~~~
        #inputs to 'backward'                         outputs of 'backward'
        ```
        See `nnscaler.runtime.executor.backward` for more details.

        Args:
            bwop (IRCell): backward node

        Returns:
            tupe of 4 lists:
            input_tensors (List[IRSubTensor]): forward input tensors (also backward iutput)
            output_tensors (List[IRSubTensor]): forward output tensors (also backward input)
            output_grads (List[IRSubTensor]): gradient of forward output tensors
                (also backward input)
            input_grads (List[IRSubTensor]): gradient of forward input tensors
                (also backward output)
        """
        assert not bwop.isfw()
        fwop: IRCell = bwop.mirror

        grad2tensor = {}
        for t in fwop.inputs() + fwop.outputs():
            if isinstance(t, IRSubTensor) and t.grad is not None:
                grad2tensor[t.grad] = t

        input_grads = [t for t in bwop.outputs() if isinstance(t, IRSubTensor)]
        output_grads = [t for t in bwop.inputs() if isinstance(t, IRSubTensor)]
        input_tensors = [grad2tensor[g] for g in input_grads if g in grad2tensor]
        output_tensors = [grad2tensor[g] for g in output_grads if g in grad2tensor]

        return input_tensors, output_tensors, output_grads, input_grads
