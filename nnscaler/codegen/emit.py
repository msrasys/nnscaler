#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import ast
import inspect
from typing import Generator, Iterable, List, Any, Optional, Tuple, Dict, Set
import logging

import torch

from nnscaler.ir.cten import IRCell, IRTensor, IRObject
from nnscaler.ir.tensor import IRSubTensor
from nnscaler.ir.operator import IRDataOperation, IRFwOperation
from nnscaler.ir.adapter import IRWeightReducer, IRAdapter
from nnscaler.ir.adapter.prim import CommPrim, MovePrim, ChunkPrim

from nnscaler.graph.segment import IRSegment

from nnscaler.codegen.frontend_mapping import Sign2EmitRule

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

    def emit_fnode(self, node: IRFwOperation, runtime_devid: int, plan_ndevs: int, runtime_ndevs: int, prefix_attr: str = None) -> List[str]:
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

        Returns:
            List[str]: the lines of the statements of the final Python code
        """
        before, call = self._fnode_parts(node, runtime_devid, plan_ndevs, runtime_ndevs, prefix_attr)
        return before + call

    def _fnode_parts(self, node, runtime_devid, plan_ndevs, runtime_ndevs, prefix_attr, *, pending=None):
        """Split at the operator call, keeping its pre-hook before submit and its outputs/post-hook at bind."""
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

        before, codes = codes, []
        if pending is not None:
            if emit_rule == self._emit_rules.emit_common:
                operands = [*inputs, *(f'{key}={value}' for key, value in kwargs.items())]
            else:
                # The public custom emitter ABI returns one Python expression.
                # Preserve its rank-specific operands without reinterpreting generated statements.
                expr = ast.parse(body, mode='eval').body
                if not isinstance(expr, ast.Call) or ast.unparse(expr.func) != signature:
                    raise ValueError('Async operators require a direct emitted operator call')
                if any(isinstance(n, ast.Call) for arg in [*expr.args, *expr.keywords] for n in ast.walk(arg)):
                    raise ValueError('Async operator arguments must be values, not nested function calls')
                operands = [ast.unparse(arg) for arg in (*expr.args, *expr.keywords)]
            before.append(f"{pending} = _module_streams.submit({', '.join([signature, *operands])})")
            body = f"{pending}.complete({', '.join(operands)})"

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

        return before, codes

    def _adapter_prims(self, node: IRAdapter) -> List:
        return [node] if node.differentiable and node.custom else [prim for prim in node.prims]

    def is_async_recv_adapter(self, node: IRAdapter) -> bool:
        if node.differentiable and node.custom:
            return False
        prims = self._adapter_prims(node)
        return (
            len(node.inputs()) == 0
            and len(node.outputs()) == 1
            and len(prims) > 0
            and isinstance(prims[0], MovePrim)
            and len(prims[0].inputs()) == 0
            and len(prims[0].outputs()) == 1
        )

    def _emit_adapter_prims(
        self,
        prims: List,
        prefix_attr: Optional[str] = None,
        async_op: bool = False,
        input_name_overrides: Optional[Dict[int, str]] = None,
        release_after_send: Optional[Dict[int, str]] = None,
    ) -> List[str]:
        codes = []
        input_name_overrides = input_name_overrides or {}
        release_after_send = release_after_send or {}
        pending_outputs = set()

        def _input_name(inp: IRObject) -> str:
            if isinstance(inp, IRObject) and inp.tid in input_name_overrides:
                return input_name_overrides[inp.tid]
            return self.tensor_name(inp, prefix_attr=prefix_attr)

        for prim in prims:
            prim_inputs = prim.inputs()
            for inp in prim_inputs:
                if isinstance(inp, IRObject) and inp.tid in pending_outputs:
                    name = _input_name(inp)
                    # A collective callback can replace its placeholder. Wait
                    # before a transform or another collective consumes it.
                    codes.append(f'{name} = nnscaler.runtime.executor.AsyncCommHandler().wait({name})')
                    pending_outputs.remove(inp.tid)
            if len(prim_inputs) == 0:
                itensors = '()'
            elif len(prim_inputs) == 1:
                itensors = _input_name(prim_inputs[0])
            else:
                itensors = '(' + ', '.join(_input_name(inp) for inp in prim_inputs) + ')'
            prim_kwargs = dict(prim.kwargs)
            if async_op and isinstance(prim, CommPrim):
                prim_kwargs['async_op'] = True
            if async_op and isinstance(prim, MovePrim) and len(prim_inputs) > 0:
                release_tensor_name = release_after_send.get(prim_inputs[0].tid)
                if release_tensor_name is not None:
                    prim_kwargs['release_after_send'] = IRValue(release_tensor_name)
            kwargs = self.kwargs_name(**prim_kwargs)
            outputs = self.return_name(prim.outputs())
            if CompileFlag.line_timer:
                codes.append(f'nnscaler.runtime.function.print_time({repr(prim.signature)})')
            codes.append(f'{outputs} = {prim.signature}({itensors}, {kwargs})')
            if async_op and isinstance(prim, CommPrim):
                pending_outputs.update(out.tid for out in prim.outputs() if isinstance(out, IRObject))
        return codes

    def _pipeline_output_release_after_send(
        self,
        node: IRAdapter,
        prims: List,
        prefix_attr: Optional[str],
        pseudo_free_source_tids: Optional[Set[int]],
    ) -> Dict[int, str]:
        if not CompileFlag.pipeline_output_pseudo_free:
            return {}
        if not pseudo_free_source_tids:
            return {}
        if not node.isfw() or len(node.outputs()) != 0:
            return {}
        if node.differentiable and node.custom:
            return {}

        source_by_tid = {}
        for inp in node.inputs():
            if not isinstance(inp, IRSubTensor):
                continue
            if not inp.requires_grad or inp.is_attr() or inp.is_grad():
                continue
            if inp.tid not in pseudo_free_source_tids:
                continue
            source_by_tid[inp.tid] = inp

        release_after_send = {}
        for prim in prims:
            if (
                isinstance(prim, ChunkPrim)
                and len(prim.inputs()) == 1
                and len(prim.outputs()) == 1
            ):
                source = source_by_tid.get(prim.input(0).tid)
                if source is not None:
                    source_by_tid[prim.output(0).tid] = source
            if isinstance(prim, MovePrim) and len(prim.inputs()) == 1:
                source = source_by_tid.get(prim.input(0).tid)
                if source is not None:
                    release_after_send[prim.input(0).tid] = self.tensor_name(
                        source,
                        prefix_attr=prefix_attr,
                    )
        return release_after_send

    def emit_async_recv_adapter_wait(self, node: IRAdapter, prefix_attr: Optional[str] = None) -> List[str]:
        assert self.is_async_recv_adapter(node), f'Expected async recv adapter, got {node}'
        prims = self._adapter_prims(node)
        codes = ['__pending = nnscaler.runtime.executor.AsyncCommHandler().wait(__pending)']
        first_output = prims[0].output(0)
        codes += self._emit_adapter_prims(
            prims[1:],
            prefix_attr=prefix_attr,
            async_op=False,
            input_name_overrides={first_output.tid: '__pending'},
        )

        final_output = self.tensor_name(node.output(0), prefix_attr=prefix_attr)
        emitted_outputs = {
            out.tid
            for prim in prims[1:]
            for out in prim.outputs()
            if isinstance(out, IRObject)
        }
        if node.output(0).tid not in emitted_outputs:
            codes.append(f'{final_output} = __pending')
        return codes

    def emit_adapter(self, node: IRAdapter, prefix_attr: Optional[str] = None,
                     async_op: bool = False,
                     pseudo_free_source_tids: Optional[Set[int]] = None) -> List[str]:
        """
        Emit the statment of the adapter call

        The resultant `List[str]` will be lines of the statements of the final
        Python method for the targeted Segment,
        without the method signature and the return statement.

        Args:
            node (IRAdapter)
            prefix_attr (str | None): prefix to the tensor name
            async_op (bool): whether to enable async communication
        """
        assert len(node.device) == 1, f"Expected adapter to be dispatched:\n{node.extra_repr()}"
        prims = self._adapter_prims(node)

        if async_op and self.is_async_recv_adapter(node):
            codes = self._emit_adapter_prims(prims[:1], prefix_attr=prefix_attr, async_op=True)
            first_output = self.tensor_name(prims[0].output(0), prefix_attr=prefix_attr)
            final_output = self.tensor_name(node.output(0), prefix_attr=prefix_attr)
            if first_output != final_output:
                codes.append(f'{final_output} = {first_output}')
            return codes

        if async_op:
            # Local transforms wait for their dependencies in _emit_adapter_prims.
            # Keep the existing restriction on multiple communication groups.
            colls = [p for p in prims if isinstance(p, CommPrim)]
            devices = [set(p.device) for p in colls]
            if len(colls) > 1 and not all(devs == devices[0] for devs in devices[1:]):
                async_op = False
                _logger.warning("Collective primitives are not running on the same device group, async_op is disabled.")

        release_after_send = {}
        if async_op:
            release_after_send = self._pipeline_output_release_after_send(
                node,
                prims,
                prefix_attr,
                pseudo_free_source_tids,
            )

        return self._emit_adapter_prims(
            prims,
            prefix_attr=prefix_attr,
            async_op=async_op,
            release_after_send=release_after_send,
        )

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

    def emit_release(self, tensors: Iterable[IRObject]) -> str:
        tnames : Generator = (self.tensor_name(t) for t in tensors)
        return 'del ' + ', '.join(tnames)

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
