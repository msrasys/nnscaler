#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import inspect
from typing import Generator, Iterable, List, Any, Optional, Tuple, Dict
import logging

import torch

from nnscaler.ir.cten import IRCell, IRTensor, IRObject, IRExpr
from nnscaler.ir.tensor import IRSubTensor
from nnscaler.ir.operator import IRDataOperation, IRFwOperation
from nnscaler.ir.adapter import IRWeightReducer, IRAdapter
from nnscaler.ir.adapter.prim import CommPrim, ObjectBroadcastPrim, ObjectMovePrim

from nnscaler.graph.segment import IRSegment

from nnscaler.codegen.frontend_mapping import Sign2EmitRule
from nnscaler.graph.parser.register import EmitContext, accepts_emit_context

from nnscaler.flags import CompileFlag

_logger = logging.getLogger(__name__)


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
            codes.append(
                f'{fsig}(self, ' +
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

    def emit_adapter(self, node: IRAdapter, prefix_attr: Optional[str] = None,
                     async_op: bool = False, autograd_extra_args: Optional[List[str]] = None) -> List[str]:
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
        for prim in prims:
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
            # Object-list transports are synchronous and have no tensor handle to wait on.
            if async_op and isinstance(prim, CommPrim) and not isinstance(prim, (ObjectMovePrim, ObjectBroadcastPrim)):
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
