#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

r"""
IRCell:
    a graph node component serving for different purpose,
    e.g., operator, device graph, graph

IRTensor:
    Tensor representation serving for edges to connect IRCells

The input of IRCell are IRTensors or any deterministic values (e.g., int).
If an IRTensor is the input of Cell, then Cell.device \in IRTensor.deivce

The output of IRCell are IRTensors or any deterministic values (e.g., int)
If an IRTensor is the output of Cell, then Cell.device == IRTensor.device
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import BinaryIO, ClassVar, Iterable, List, Set, Tuple, Type, Union, Optional, Any, Dict, Callable
from collections import OrderedDict
import copy
import io
import operator
import threading
import dill
import torch

from nnscaler.ir.unique import IDGenerator
from nnscaler.ir.dtype import DTypeInfo
from nnscaler.utils import _DICT_ITEMS_TYPE, _DICT_VALUES_TYPE, load_type, get_dynamic


NestedVarOrStatic = Union[Any, 'IRObject', List['IRObject'], 'IRTensor']

# Held for the whole `IR.no_cell_pickle_context`, which patches the class-wide `IRObject.__getstate__`,
# so that contexts entered from several threads restore the patch in order instead of leaving it installed.
# This is only a safeguard: the project does not support reading or writing graph-related objects
# from several threads, and a pickle or deepcopy of an IR object on another thread during a dump
# still drops its `_cell`.
# Reentrant so a context can nest in the same thread, where patches are restored in stack order.
_NO_CELL_PICKLE_LOCK = threading.RLock()


class IRCell:
    r"""
    IRCell serves as a general node for different purpose
    """

    def __init__(self,
                 name: str,
                 signature: str,
                 input_length: int,
                 output_length: int):
        """
        Create a node with name (variable name) and module type (module_name)

        Notes: setting input / kwarg / output IRObject will cause a copy-on-write
        behavior, where the IRObject will be copied (see `set_input` and `set_output`)
        to prevent users accidently updating it outside.

        To update the IRObject in input / kwarg / output, please use `find`, `input(s)`,
        and `output(s)` to get the real instance tensor in the IRCell.

        Args:
            name (str): the cell name
            signature (str): the cell function signature,
                e.g., torch.functional.nn.linear
            input_length (int): the number of inputs for the op
            output_length (int): the number of outputs for the op
        """
        # node info
        self._id: int = IDGenerator().gen_cell_id()
        self.name: str = name
        self.signature = signature

        self._device: Tuple[int] = ()

        # input tensors
        self._inputs: List[NestedVarOrStatic] = [None,] * input_length
        self._kwargs: Dict[str, NestedVarOrStatic] = {}
        # output tensors
        self._outputs: List[NestedVarOrStatic] = [None,] * output_length

        self._mirror: Optional[IRCell] = None
        # the comment for code generation
        self._comment: Optional[str] = None
        # the module stack that preserves the hierarchy information
        self._module_stack: Optional[OrderedDict[str, Any]] = None
        self._module_call_stack: Optional[OrderedDict[str, int]] = None
        # the original call expression
        # Note:
        # 1. some cells may not have call expression if the cell is not from function call (e.g., __getitem__)
        # 2. call_expr can be inaccurate when function call happens
        # inside pytorch official module (like in torch.nn namespace) forward,
        # (e.g., F.linear inside nn.Linear), in this case, call_expr will be module call expression.
        self._call_expr: Optional[str] = None
        # the operation context information
        self._op_context: Optional[Dict[str, Any]] = None

        # function to be called before the op is executed
        # which will be inserted in the runtime code before the op call.
        # op's inputs will be passed to the hook.
        # The signature will be like
        # def pre_hook(module: ParallelModule, meta: Any, inputs: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        self._pre_hook: Optional[Callable[..., None]] = None
        # function to be called after the op is executed
        # which will be inserted in the runtime code after the op call.
        # op's inputs and outputs will be passed to the hook.
        # the signature will be like
        # def post_hook(module: ParallelModule, meta: Any, inputs: Tuple[Any, ...], kwargs: Dict[str, Any], output: Any) -> None:
        self._post_hook: Optional[Callable[..., None]] = None
        self._hook_meta: Any = None

    @property
    def cid(self) -> int:
        """
        Get cell id

        @return cid int: the cell id.
        """
        return self._id

    @property
    def device(self) -> Tuple[int]:
        return self._device

    @device.setter
    def device(self, device_id: Union[int, List[int]]):
        """
        Set the operation device.
        """
        if isinstance(device_id, int):
            device_id = (device_id,)
        if not all([isinstance(devid, int) for devid in device_id]):
            raise KeyError("Require device Union[int, List[int]]")
        self._device = tuple(device_id)

    def dispatch(self, device: int):
        """
        Instantiate this node to a specified device. Its mirror node will also
        be dispatched and paired with this node.

        For single operators, the mirror node will be reserved.
        For nodes that cover multiple devices, e.g., IRSegment and IRAdapter,
        the mirror node will be removed and require additional `make_pair` elsewhere.

        @param device int: device id
        @return dispatched_node IRCell: the node that only has one device placement.
        """
        assert len(self.device) == 1, \
            f"Require dispatch implementation for node type: {type(self)}"
        if isinstance(self.mirror, IRCell):
            assert len(self.mirror.device) == 1, \
                f"IRCell got unexpected mirro node that has multiple device placement.\n{self.mirror}"
        assert device in self.device, f"Fail to dispatch to device {device}. node: {self}"
        return self

    @property
    def mirror(self):
        """
        The mirror cell. E.g., forward op / backward op.
        """
        return self._mirror

    @mirror.setter
    def mirror(self, other):
        raise RuntimeError("Use IRCell.make_pair instead")

    @staticmethod
    def make_pair(cell1, cell2):
        if isinstance(cell1, IRCell):
            cell1._mirror = cell2
        elif cell1 is not None:
            raise TypeError("Expected cell1 to be IRCell or None")
        if isinstance(cell2, IRCell):
            cell2._mirror = cell1
        elif cell2 is not None:
            raise TypeError("Expected cell2 to be IRCell or None")

    def isfw(self) -> bool:
        """
        Return if the IRCell is executed fully in forward phase.
        This needs to be overrided by derived classes
        """
        return True

    @property
    def kwargs(self) -> Dict[str, NestedVarOrStatic]:
        return self._kwargs

    def input(self, index: int) -> NestedVarOrStatic:
        """Get the index-th input

        Args:
            index (int): index of the inputs

        Returns:
            NestedVarOrStatic: (nested) IRObject or any static value (int, bool, str, etc)
        """
        return self._inputs[index]

    # 'maxsize=None' set no limit on cache growth, but it's ok since we have no args
    @lru_cache(maxsize=None)
    def inputs(self) -> Tuple[NestedVarOrStatic]:
        """Get all input values

        Returns:
            Tuple[NestedVarOrStatic]
        """
        return tuple(self._inputs)

    @lru_cache(maxsize=None)
    def iobjs(self) -> Tuple[IRObject]:
        """
        Get all IRObject in the inputs and kwargs.

        The order follows the inputs order then kwargs order.

        Returns:
            Tuple[IRObject]: all IRObject in the inputs
        """
        return tuple(IRCell.get_objects_from_complex([self._inputs, self._kwargs]))

    def output(self, index: int) -> NestedVarOrStatic:
        """Get the index-th output value

        Args:
            index (int): index of the outputs

        Returns:
            NestedVarOrStatic: (nested) IRObject or any static value (int, bool, str, etc)
        """
        return self._outputs[index]

    @lru_cache(maxsize=None)
    def oobjs(self) -> Tuple[IRObject]:
        """
        Get all IRObjects in the outputs.

        Returns:
            Tuple[IRObject]: all IRObject in the outputs
        """
        return tuple(IRCell.get_objects_from_complex(self._outputs))

    # 'maxsize=None' set no limit on cache growth, but it's ok since we have no args
    @lru_cache(maxsize=None)
    def outputs(self) -> Tuple[NestedVarOrStatic]:
        """Get all output values

        Returns:
            Tuple[NestedVarOrStatic]
        """
        return tuple(self._outputs)

    def _copy_and_set_cell(self, x: IRObject) -> IRObject:
        x = copy.copy(x)
        x.cell = self
        return x

    def reset_inputs(self, length:int) -> None:
        """
        Resize the inputs list to the new length and reset all input items to None.
        """
        self._inputs = [None] * length
        self.inputs.cache_clear()
        self.iobjs.cache_clear()

    def set_input(self, index: int, val: NestedVarOrStatic) -> NestedVarOrStatic:
        """Set the index-th input

        Args:
            val (NestedVarOrStatic): (nested) IRObject or any deterministic value (int, bool, str, etc)

        Returns:
            NestedVarOrStatic: copied value
        """
        # recursive set cell
        val = IRCell.modify_objects_of_complex(val, self._copy_and_set_cell)

        self._inputs[index] = val
        self.inputs.cache_clear()
        self.iobjs.cache_clear()
        return val

    def reset_kwargs(self) -> None:
        """
        Clear all kwargs
        """
        self._kwargs = {}
        self.iobjs.cache_clear()

    def set_kwarg(self, name: str, val: NestedVarOrStatic) -> NestedVarOrStatic:
        """Set the kwarg with name

        Args:
            val (NestedVarOrStatic): (nested) IRObject or any deterministic value (int, bool, str, etc)

        Returns:
            NestedVarOrStatic: copied value
        """
        # TODO: is it possible that kwargs can be IRTensor?
        # But it is used in unit tests.
        # if isinstance(val, IRTensor):
        #     raise ValueError("IRTensor is not allowed to be a kwarg")

        # recursive set cell
        val = IRCell.modify_objects_of_complex(val, self._copy_and_set_cell)

        self._kwargs[name] = val
        self.iobjs.cache_clear()
        return val

    def reset_outputs(self, length:int) -> None:
        """
        Resize the outputs list to the new length and reset all output items to None.
        """
        self._outputs = [None] * length
        self.outputs.cache_clear()
        self.oobjs.cache_clear()

    def set_output(self, index: int, val: NestedVarOrStatic):
        """
        Set the node outputs[output_index] with the tensor

        Args:
            val (NestedVarOrStatic): (nested) IRObject or any deterministic value (int, bool, str, etc)

        Returns:
            NestedVarOrStatic: copied value
        """
        # recursive set cell
        val = IRCell.modify_objects_of_complex(val, self._copy_and_set_cell)

        self._outputs[index] = val
        self.outputs.cache_clear()
        self.oobjs.cache_clear()
        return val

    def replace_input(self, old: IRObject, new: IRObject):
        """Replace the old input (including kwargs) with the new input

        Args:
            old (IRObject): the old input
            new (IRObject): the new input
        """
        def replace(obj):
            val = copy.copy(new) if obj == old else obj
            val.cell = self
            return val

        self._inputs = IRCell.modify_objects_of_complex(self._inputs, replace)
        self._kwargs = IRCell.modify_objects_of_complex(self._kwargs, replace)
        self.inputs.cache_clear()
        self.iobjs.cache_clear()

    def replace_output(self, old: IRObject, new: IRObject):
        """Replace the old output with the new output

        Args:
            old (IRObject): the old output
            new (IRObject): the new output
        """
        def replace(obj):
            val = copy.copy(new) if obj == old else obj
            val.cell = self
            return val

        self._outputs = IRCell.modify_objects_of_complex(self._outputs, replace)
        self.outputs.cache_clear()
        self.oobjs.cache_clear()

    def replace(self, old: IRObject, new: IRObject):
        """Replace the old object with the new object in inputs, kwargs, and outputs

        Args:
            old (IRObject): the old object
            new (IRObject): the new object
        """
        self.replace_input(old, new)
        self.replace_output(old, new)

    def find(self, obj: IRObject) -> Tuple[IRObject]:
        """Find all the objects equal to `obj` in inputs, kwargs, or outputs

        Args:
            obj (IRObject): the object to find

        Returns:
            Tuple[IRObject]: all the objects equal to `obj`
        """
        outs = []
        IRCell.get_objects_from_complex(self._inputs, outs)
        IRCell.get_objects_from_complex(self._kwargs, outs)
        IRCell.get_objects_from_complex(self._outputs, outs)
        return tuple(out for out in outs if out == obj)

    @property
    def comment(self) -> Optional[str]:
        return self._comment

    @comment.setter
    def comment(self, info: str):
        """
        Tag an info to the cell
        """
        assert isinstance(info, str), "comment only allowed to be string"
        self._comment = info

    @property
    def module_stack(self) -> Optional[OrderedDict[str, Any]]:
        """
        Get the module stack, which preserves the hierarchy information
        of modules this cell belongs to.
        For example, if this cell is from model.submodule.layers.0.block0.conv2d,
        then the module stack will be:
            OrderedDict([
                ('model.submodule', <submodule class>),
                ('model.submodule.layers.0.block0', <block0 class>),
                ('model.submodule.layers.0.block0.conv2d', <conv2d class>),
            ])

        Please note
        1. Root module (e.g., model) is not included in the stack.
        2. Only modules that have `.forward` function are included in the stack,
        so in above example, `torch.nn.ModuleList` is not included.
        """
        return self._module_stack

    @module_stack.setter
    def module_stack(self, stack: OrderedDict[str, Any]):
        """
        Set the module stack
        """
        self._module_stack = stack

    @property
    def module_call_stack(self) -> Optional[OrderedDict[str, int]]:
        """Per-trace invocation IDs keyed by the FQNs in ``module_stack``."""
        return getattr(self, '_module_call_stack', None)

    @module_call_stack.setter
    def module_call_stack(self, stack: Optional[OrderedDict[str, int]]):
        self._module_call_stack = stack

    @property
    def module_class_chain(self) -> list[type[torch.nn.Module]]:
        """
        Get the module chains the IRCell belongs to.
        If module stack is None or empty, return [].
        """
        if not self._module_stack:
            return []
        return list(self._module_stack.values())

    @property
    def fqn(self) -> str:
        """
        Get the fully qualified module name the IRCell belongs to.
        If module stack is None or empty, return ''.
        """
        if not self._module_stack:
            return ''
        return list(self._module_stack.keys())[-1]

    def get_module_fqn(
            self, module_class: Type[torch.nn.Module],
            *,
            include_subclass: bool = False
    ) -> str:
        """
        Get the first fully qualified module name for the given module class
        in the module stack. If not found, return ''.

        Args:
            module_class (Type[torch.nn.Module]): the module class to find
            include_subclass (bool): whether to include subclass of the module_class

        Returns:
            str: the fully qualified module name
        """
        if not self._module_stack:
            return ''
        for fqn, mod_cls in self._module_stack.items():
            if mod_cls == module_class or (
                include_subclass and issubclass(mod_cls, module_class)
            ):
                return fqn
        return ''

    @property
    def call_expr(self) -> Optional[str]:
        return self._call_expr

    @call_expr.setter
    def call_expr(self, expr: Optional[str]):
        self._call_expr = expr

    @property
    def fn(self) -> Optional[Callable]:
        """
        Get the function of this cell based on its signature.
        Return None if the function cannot be loaded. (e.g. virtual ops like `self_getattr`)

        Returns:
            Callable: the function object
        """
        try:
            return load_type(self.signature)
        except Exception as e:
            return None

    @property
    def pre_hook(self) -> Optional[Callable[..., None]]:
        return self._pre_hook

    @pre_hook.setter
    def pre_hook(self, hook: Optional[Callable[..., None]]):
        self._pre_hook = hook

    @property
    def post_hook(self) -> Optional[Callable[..., None]]:
        return self._post_hook

    @post_hook.setter
    def post_hook(self, hook: Optional[Callable[..., None]]):
        self._post_hook = hook

    @property
    def hook_meta(self) -> Any:
        return self._hook_meta

    @hook_meta.setter
    def hook_meta(self, meta: Any):
        self._hook_meta = meta

    @property
    def op_context(self) -> Optional[Dict[str, Any]]:
        return self._op_context

    @op_context.setter
    def op_context(self, context: Optional[Dict[str, Any]]):
        self._op_context = context

    def set_op_context(self, name: str, value: Any):
        """
        Set a key-value pair in the op context.
        """
        if self._op_context is None:
            self._op_context = {}
        self._op_context[name] = value

    def get_op_context(self, name: str, default=None) -> Any:
        """
        Get a value from the op context with the key name.
        """
        if self._op_context is None:
            return default
        return self._op_context.get(name, default)

    def __repr__(self) -> str:
        """
        Cell string presentation
        """
        ins = [t for t in self.inputs() if isinstance(t, IRTensor)]
        dscp = (f"Cell{self._id}-{self.device}(sign={self.signature}, "
                f"inputs={ins}, "
                f"outputs={self.outputs()})")
        return dscp

    @staticmethod
    def get_objects_from_complex(val: Any, _objects: List[IRObject] = None) -> List[IRObject]:
        """
        Get all IRObjects (including IRTensor) from a complex data structure

        Supported complex of types: List, Tuple, Dict, Slice

        Args:
            val (Any): the complex data structure to be traversed
            _objects (List[IRObject] | None):
                if provided, the objects will be appened into this
        Returns:
            List[IRObject]: all IRObject
        """
        _objects = [] if _objects is None else _objects
        if isinstance(val, (tuple, list)):
            for item in val:
                IRCell.get_objects_from_complex(item, _objects)
        elif isinstance(val, dict):
            for key, value in val.items():
                IRCell.get_objects_from_complex(key, _objects)
                IRCell.get_objects_from_complex(value, _objects)
        elif isinstance(val, slice):
            IRCell.get_objects_from_complex([val.start, val.stop, val.step], _objects)
        elif isinstance(val, IRExpr):
            IRCell.get_objects_from_complex(val.operands, _objects)
        elif isinstance(val, IRObject):
            _objects.append(val)
        return _objects

    @staticmethod
    def modify_objects_of_complex(val: Any, modifier: Callable[['IRObject'], 'IRObject']) -> Any:
        """Return a complex data structure with modified IRObjects

        Supported complex of types: List, Tuple, Dict, Slice, IRTensor, IRObject

        Args:
            val (Any): the complex data structure to be modified
            modifier (Callable): a modifier that takes an IRObject and return a new one.

        Return:
            new_val (Any): complex data structure with modified IRObjects
        """
        rcall = IRCell.modify_objects_of_complex
        if isinstance(val, tuple):
            return tuple(rcall(item, modifier) for item in val)
        if isinstance(val, list):
            return list(rcall(item, modifier) for item in val)
        if isinstance(val, dict):
            return {rcall(key, modifier):rcall(value, modifier) for key, value in val.items()}
        if isinstance(val, slice):
            return slice(rcall(val.start, modifier), rcall(val.stop, modifier), rcall(val.step, modifier))
        if isinstance(val, IRExpr):
            return IRExpr(val.op, rcall(val.operands, modifier))
        if isinstance(val, IRObject):
            return modifier(val)
        return val


def _exact_div(value, num):
    if value % num != 0:
        raise ValueError(f'{value} is not divisible by {num}')
    return value // num


def _partition_size(size, dim: int, num: int) -> tuple:
    size = list(size)
    size[dim] = _exact_div(size[dim], num)
    return tuple(size)


class IRExpr:
    """Lightweight runtime arithmetic expression over IRObjects, emitted inline by codegen (e.g. `(h_1 // 2)`).

    It is used in the kwargs of partitioned ops (see `DimSplitEinops.instantiate`),
    to compute an argument (e.g. the `h` of each shard) from runtime values instead of baking traced ones.
    Unlike `SymExpr`, which only proves relations between tracks at parse time,
    its operands are IRObjects with runtime variables, and it is executed with Python semantics.

    `operands` holds 1 item for a leaf (`op is None`, wrapping an `IRObject`) or unary op,
    and 2 items `(lhs, rhs)` for a binary op.
    A call op (e.g. `exact_div`) is emitted as a call of its runtime function.

    Its value at runtime is unknown,
    so it only supports arithmetic, while comparisons and conversions (e.g. `==`, `<`, `bool()`, `int()`) raise:
    otherwise `assert h % num == 0` in a modifier would silently be False (the default `==` compares identity),
    and `int(h)` would bake the traced value.
    """
    _UNARY_OPS = {'-': operator.neg}
    _BINARY_OPS = {
        '+': operator.add, '-': operator.sub, '*': operator.mul,
        '//': operator.floordiv, '/': operator.truediv, '%': operator.mod,
    }
    # op name -> (runtime function emitted by codegen, function to compute the traced value)
    _CALL_OPS = {
        'exact_div': ('nnscaler.runtime.function.exact_div', _exact_div),
        'partition_size': ('nnscaler.runtime.function.partition_size', _partition_size),
    }

    def __init__(self, op: Optional[str], operands: Tuple[Any, ...]):
        self.op = op
        self.operands = operands

    @classmethod
    def _eval_fn(cls, op: str, arity: int) -> Callable:
        if op in cls._CALL_OPS:
            return cls._CALL_OPS[op][1]
        return cls._UNARY_OPS[op] if arity == 1 else cls._BINARY_OPS[op]

    @property
    def value(self) -> Any:
        if self.op is None:
            return IR.try_unwrap(self.operands[0])
        fn = self._eval_fn(self.op, len(self.operands))
        return fn(*(IR.try_unwrap(o) for o in self.operands))

    @classmethod
    def leaf(cls, obj: 'IRObject') -> 'IRExpr':
        return cls(None, (obj,))

    @classmethod
    def make(cls, op: str, *operands: Any) -> Any:
        unwrapped = tuple(x.operands[0] if isinstance(x, cls) and x.op is None else x for x in operands)
        if any(isinstance(x, cls) for x in operands) \
                and not all(isinstance(x, (int, float, IRObject, IRExpr)) for x in unwrapped):
            # e.g. `[1] * h`, which would only fail later when the result is used
            cls._unsupported(operands)
        fn = cls._eval_fn(op, len(unwrapped))
        if not any(isinstance(x, (IRObject, IRExpr)) for x in unwrapped):
            return fn(*unwrapped)
        expr = cls(op, unwrapped)
        # Validate the traced value eagerly (e.g. exact_div divisibility check).
        _ = expr.value
        return expr

    @classmethod
    def exact_div(cls, value: Any, num: int) -> Any:
        """`value // num` for a partitioned length or argument, checked to be exact at runtime.

        A traced value is only checked when tracing,
        and a runtime value that is not divisible would silently give wrong shapes with `//`.
        """
        return cls.make('exact_div', value, num)

    @classmethod
    def partition_size(cls, size: Any, dim: int, num: int) -> Any:
        """Partition `size[dim]` by `num` for a whole-container `IRObject` / `IRExpr` size at runtime."""
        return cls.make('partition_size', size, dim, num)

    def _unsupported(self, *args):
        # `self` is the expression, or the operands of an unsupported operation (see `make`)
        raise TypeError(
            f'{self!r} is computed at runtime and only supports arithmetic (+, -, *, //, /, %). '
            f'It cannot be compared or converted (e.g. ==, <, bool(), int()), '
            f'e.g. in a partition modifier.'
        )

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _unsupported
    __bool__ = __int__ = __float__ = __index__ = __iter__ = _unsupported
    # keep the identity hash, which defining __eq__ would remove
    __hash__ = object.__hash__

    def __neg__(self): return self.make('-', self)
    def __pos__(self): return self
    def __add__(self, other): return self.make('+', self, other)
    def __radd__(self, other): return self.make('+', other, self)
    def __sub__(self, other): return self.make('-', self, other)
    def __rsub__(self, other): return self.make('-', other, self)
    def __mul__(self, other): return self.make('*', self, other)
    def __rmul__(self, other): return self.make('*', other, self)
    def __floordiv__(self, other): return self.make('//', self, other)
    def __rfloordiv__(self, other): return self.make('//', other, self)
    def __truediv__(self, other): return self.make('/', self, other)
    def __rtruediv__(self, other): return self.make('/', other, self)
    def __mod__(self, other): return self.make('%', self, other)
    def __rmod__(self, other): return self.make('%', other, self)

    def __repr__(self) -> str:
        if self.op is None:
            return f'IRExpr({self.operands[0]!r})'
        if self.op in self._CALL_OPS:
            return f'IRExpr({self.op}({", ".join(repr(o) for o in self.operands)}))'
        if len(self.operands) == 1:
            return f'IRExpr({self.op}{self.operands[0]!r})'
        return f'IRExpr({self.operands[0]!r} {self.op} {self.operands[1]!r})'


class SymExpr:
    """Helpers for symbolic length expressions on value tracks (`ValueTrack.sym_expr`).

    An expression is an int, `'#value_id'` for the value of a track, or `(op, lhs, rhs)` of such expressions.
    It is used at parse time to prove relations between lengths (e.g. equal, or divisible),
    for annotations (e.g. view / reshape) and equivalence merging,
    and it is never executed:
    a track may have no runtime variable (e.g. the length of a tensor dim).

    Unlike `IRExpr`, which is computed at runtime by the generated code from IRObjects,
    and `SymDim` (in `nnscaler.graph.parser.register`), which is a handle of a length in a `shape_fn`.
    """

    OPS = {'add': operator.add, 'sub': operator.sub, 'mul': operator.mul, 'floordiv': operator.floordiv}
    PY_OPS = {'add': '+', 'sub': '-', 'mul': '*', 'floordiv': '//'}

    @classmethod
    def to_py_expr(
        cls,
        expr: Any,
        known_vids: Dict[int, str],
        used_vids: Optional[set] = None,
    ) -> Optional[str]:
        """
        Compile a `SymExpr` into a runtime Python expression using `known_vids` (`value_id -> expr`).

        If you provide a `used_vids` set, it will be populated with the value IDs that are actually used in the compiled expression.

        Args:
            expr: The symbolic expression to compile.
            known_vids: A dictionary mapping value IDs to their corresponding Python expressions.
            used_vids: An optional set to track which value IDs are used in the compiled expression.

        Returns:
            The compiled Python expression as a string if it can be resolved, or None otherwise.
        """
        if isinstance(expr, int) and not isinstance(expr, bool):
            return repr(expr)
        if isinstance(expr, str) and expr.startswith('#'):
            vid = int(expr[1:])
            res = known_vids.get(vid)
            if res is not None and used_vids is not None:
                used_vids.add(vid)
            return res
        if isinstance(expr, tuple) and len(expr) == 3:
            py_op = cls.PY_OPS.get(expr[0])
            if py_op is None:
                return None
            l_code = cls.to_py_expr(expr[1], known_vids, used_vids)
            r_code = cls.to_py_expr(expr[2], known_vids, used_vids)
            return None if (l_code is None or r_code is None) else f'({l_code} {py_op} {r_code})'
        return None

    @classmethod
    def track(cls, track: ValueTrack, value: int) -> Any:
        """The expression of a value with `track` for `ValueTrack.sym_expr`.

        A constant is its value, and the expression of a track with one is inlined,
        so that expressions only refer to tracks without expressions.
        """
        if track.is_constant:
            return value
        if track.sym_expr is not None:
            return track.sym_expr
        # If the track has no expression yet, it is considered a leaf expression
        # and represented by its value_id
        return f'#{track.value_id}'

    @classmethod
    def dim(cls, tensor: IRTensor, dim: int) -> Any:
        """The expression of a dim of an input tensor for `ValueTrack.sym_expr`.

        A partitioned dynamic dim is unknown (None):
        its track describes the full dim, e.g. `2 * b` for a shard of length b.
        A constant dim has its shard length directly.
        """
        dt = tensor.dim_tracks[dim]
        if dt.is_constant:
            return tensor.shape[dim]
        if tensor.is_partitioned_dim(dim):
            # after partitioning, the exact length/expression of this dim is unknown
            return None
        return cls.track(dt, tensor.shape[dim])

    @classmethod
    def value(cls, v: Any) -> Any:
        """The expression of an int or an IRObject of int, None for other values."""
        if IR.is_object(v):
            if isinstance(v.value, int) and not isinstance(v.value, bool):
                return cls.track(v.value_track, v.value)
            return None
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    @classmethod
    def op(cls, op: str, lhs: Any, rhs: Any) -> Any:
        """The expression `(op, lhs, rhs)`, or None if an operand is unknown.

        Constants are folded, so that equal values tend to have equal expressions,
        e.g. `(s - 1) + 1` is `s` (a conv with kernel size 3 and padding 1), and `s - 1` is `s + -1`.
        """
        if lhs is None or rhs is None:
            return None
        if isinstance(lhs, int) and isinstance(rhs, int):
            return cls.OPS[op](lhs, rhs)

        # normalize
        if op == 'sub' and isinstance(rhs, int):
            op, rhs = 'add', -rhs
        if op in ('add', 'mul') and isinstance(lhs, int):
            lhs, rhs = rhs, lhs  # the constant goes to the right

        # fold constants in nested expressions if possible
        if isinstance(rhs, int) and isinstance(lhs, tuple) and lhs[0] == op and isinstance(lhs[2], int) \
                and (op != 'floordiv' or rhs > 0):
            # (x + a) + b = x + (a + b), (x * a) * b = x * (a * b),
            # and (x // a) // b = x // (a * b) for a positive b
            folded = lhs[2] * rhs if op in ('mul', 'floordiv') else lhs[2] + rhs
            return cls.op(op, lhs[1], folded)

        if (op == 'add' and rhs == 0) or (op in ('mul', 'floordiv') and rhs == 1):
            return lhs

        return (op, lhs, rhs)

    @classmethod
    def referred_ids(cls, expr: Any) -> set[int]:
        """All track `value_id`s referred to by `expr`."""
        if isinstance(expr, str) and expr.startswith('#'):
            return {int(expr[1:])}
        if isinstance(expr, tuple):
            return cls.referred_ids(expr[1]) | cls.referred_ids(expr[2])
        return set()

    @classmethod
    def refers_to(cls, expr: Any, value_ids: set[int]) -> bool:
        """Whether a `sym_expr` refers to any of the tracks."""
        if isinstance(expr, str) and expr.startswith('#'):
            return int(expr[1:]) in value_ids
        if isinstance(expr, tuple):
            return cls.refers_to(expr[1], value_ids) or cls.refers_to(expr[2], value_ids)
        return False


@dataclass
class ValueTrack:
    """
    Track the value of an IRObject or a dimension of IRTensor.
    Currently only implemented for dimension via IRDimops annotation.

    Example:
    `l (2 h) m -> l h (2 m)`:
    Input Tensor Tracks (2/5 is external dependencies for illustration):
        dim 0: ValueTrack(value_id=10, dependencies=[])  # l
        dim 1: ValueTrack(value_id=20, dependencies=[])   # (2 h)
        dim 2: ValueTrack(value_id=30, dependencies=[2, 5])   # m
    Then we can infer the output Tensor Tracks:
    Output Tensor Tracks:
        dim 0: ValueTrack(value_id=10, dependencies=[])  # reuse input dim 0, since they are the same
        dim 1: ValueTrack(value_id=40, dependencies=[20])   # it depends on input dim 1: (2 h)
        dim 2: ValueTrack(value_id=50, dependencies=[30])   # it depends on input dim 2: m
    """
    value_id: int = field(default_factory=IDGenerator().gen_value_id)
    # By default, we consider the value is constant
    # unless it is set to not constant
    # via mark_dynamic or it is from input or explicitly set in function.py
    is_constant: bool = True
    # None: unknown dependencies
    # []: no dependencies
    deps: Optional[list[int]] = None
    # Whether the value is declared dynamic by a graph input:
    # a tensor dim marked by `mark_dynamic`, or a non-tensor graph input.
    # Such a value always stays dynamic,
    # even when it is found equivalent to a constant (see ValueTracker).
    is_dynamic_input: bool = False
    # How a dynamic value is computed from other values, if known:
    # `f'#{value_id}'` for another track, or `(op, lhs, rhs)` with op in 'add', 'sub', 'mul' and 'floordiv'
    # (operands may be `int`, `f'#{value_id}'`, or nested tuples),
    # e.g. a dim merged from (b, s, 4) by a view is `('mul', ('mul', f'#{b}', f'#{s}'), 4)`.
    # Always None when `is_constant` is True (constants are represented by their concrete value, not `sym_expr`).
    # For a dynamic track, None means a base symbol with no known symbolic derivation (referred to as `f'#{value_id}'`).
    # The tracks referred to have no expression themselves (they are inlined).
    # Only dependencies tell that a value is derived from others, but not how,
    # so without this a following `view(b, s, -1)` cannot prove that the merged dim is b * s.
    # None means unknown
    sym_expr: Optional[Any] = field(default=None, repr=False)

    def with_no_dep(self) -> 'ValueTrack':
        """
        Initialize this ValueTrack with no dependencies.
        """
        self.deps = []
        return self

    def add_dep(self, dep: Union[Any, 'ValueTrack', 'IRObject']) -> 'ValueTrack':
        """
        Initialize or add a dependency to the ValueTrack.
        If dep is not IRObject or ValueTrack, do nothing.
        """
        if self.deps is None:
            self.deps = []

        if not isinstance(dep, (ValueTrack, IRObject)):
            return self

        if isinstance(dep, IRTensor):
            raise TypeError("Cannot directly add IRTensor as dependency.")

        dep: ValueTrack = dep.value_track if isinstance(dep, IRObject) else dep
        dep_value_id = dep.value_id
        if dep_value_id not in self.deps:
            self.deps.append(dep_value_id)
            self.is_constant = self.is_constant and dep.is_constant

        return self

    def merge(self, other: ValueTrack) -> 'ValueTrack':
        """
        Merge another ValueTrack into this one.
        The merged ValueTrack will have dependencies from both ValueTracks.
        """
        if self.deps is None:
            self.deps = other.deps
        else:
            self.deps.extend(other.deps or [])

        if self.deps is not None:
            self.deps = list(set(self.deps))

        self.is_constant = self.is_constant and other.is_constant
        self.is_dynamic_input = self.is_dynamic_input or other.is_dynamic_input
        if self.sym_expr is None:
            # Keep the first expression when both exist;
            # equal runtime lengths can have syntactically different expressions (e.g. `a - 1` and `b - 1`),
            # and we do not solve symbolic equations across them yet.
            self.sym_expr = other.sym_expr
        return self

    @classmethod
    def new(cls, deps: Iterable[Union[Any, 'ValueTrack', 'IRObject']], is_constant: Optional[bool] = None) -> 'ValueTrack':
        vt = cls()
        if is_constant is not None:
            vt.is_constant = is_constant
        vt.deps = []
        for dep in deps:
            vt.add_dep(dep)
        return vt

    def mark_as_input(self) -> 'ValueTrack':
        """
        Mark this ValueTrack as graph input, which should be not constant and have no dependencies.
        """
        self.is_constant = False
        self.is_dynamic_input = True
        self.deps = []
        return self


_missing_value = object()

class IRObject:
    """
    IRObject serves as general data of IRGraph edge

    There are two special IRObject for lazy evaluation:
        1. IRObject.missing: a singleton object to represent missing object
           It is used to tell parser that we don't know the real object yet.
           The parser is supposed to create a new IRObject to replace it.
           For example, all custom ops will have missing outputs.It relies on parser to set them.
        2. IRObject(..., value=missing_value, ...): an object with unknown value
           It is used to tell parser that we don't know the real value yet.
           The parser is supposed to set the value.
           We have this because we want ops to pass out `value_track` even when the value is unknown.
           For example, `Item()` op in `function.py` will create such object.
    """
    # will be set after class definition
    missing: ClassVar['IRObject'] = None
    missing_value: ClassVar[object] = _missing_value

    def __init__(
        self,
        name: Optional[str] = None,
        tid: Optional[int] = None,
        value: Any = _missing_value,
        is_constant: Optional[bool] = None,
        *,
        value_track: Optional[ValueTrack] = None,
    ) -> None:
        """
        Args:
            name (str): object name
            tid (int): object unique id
            val (Any): the value of this object
            is_constant (bool): if the value is a constant during the whole training / inference
                This flag is only used in constant_folding mode, to prevent the object from being folded.
                An IROject is considered not constant when either of two satisifies:
                    1. val is a tensor
                    2. val is model input, or is the result of a non-torch operation on another not constant IRObject
                Please note is_constant flag is only used in parser,
                so after parser, you can totally ignore this flag.
                We keep this flag in IRObject for backward compatibility.
                If both is_constant and value_track are provided,
                `value_track.is_constant` will be overrided by this flag.
            value_track (ValueTrack): the value track info of this object
        """
        self._id: int = tid if isinstance(tid, int) else IDGenerator().gen_tensor_id()
        self.name: str = name if name else 'obj'
        self._cell: Optional[IRCell] = None
        self._is_attr: bool = False
        self._value: Any = value
        self._value_track: ValueTrack = value_track or ValueTrack()
        if is_constant is not None:
            self._value_track.is_constant = is_constant

    def __hash__(self) -> int:
        return self._id

    def getstate_for_dump(self):
        """
        __getstate__ method for pickle dump

        @warning: dump an IRObject will disconnect the tensor to its cell
        """
        state = self.__dict__.copy()
        # this will decouple the interconnected object and cell during dump.
        state['_cell'] = None
        return state

    @property
    def tid(self) -> int:
        """Get object id"""
        return self._id

    @property
    def cell(self) -> IRCell:
        return self._cell

    @cell.setter
    def cell(self, val: Optional[IRCell]):
        assert isinstance(val, IRCell) or val is None, "Expected cell to be Optional[IRCell]"
        self._cell = val

    @property
    def device(self) -> Tuple[int]:
        if self._cell:
            return tuple(self._cell.device)
        else:
            return ()

    @device.setter
    def device(self, val: Union[int, List[int]]):
        raise RuntimeError(
            "IRObject placement is not allowed to set manually"
        )

    @property
    def parent(self):
        """Get parent"""
        return self

    @property
    def value(self) -> Any:
        """Get example value"""
        return self._value

    @value.setter
    def value(self, val: Any):
        self._value = val

    def is_value_missing(self) -> bool:
        """Check if the value is missing"""
        return self._value is IRObject.missing_value

    @property
    def value_track(self) -> ValueTrack:
        """Get value track info"""
        return self._value_track

    @value_track.setter
    def value_track(self, val: ValueTrack):
        self._value_track = val

    @property
    def is_constant(self) -> bool:
        return self._value_track.is_constant

    @is_constant.setter
    def is_constant(self, val: bool):
        self._value_track.is_constant = val

    def __eq__(self, obj) -> bool:
        if not isinstance(obj, IRObject):
            return False
        return self._id == obj.tid

    def __copy__(self):
        """Copy this object but remove the cell information"""
        if type(self) is not IRObject:
            raise TypeError("__copy__() is only supported for IRObject, but got type {}".format(type(self)))

        if self is IRObject.missing:  # missing object is singleton
            return IRObject.missing
        return IRObject(self.name, self._id, self._value, self.is_constant, value_track=self._value_track)

    def like(self):
        """
        Create a IRObject with same attributes but a different id and empty cell.
        """
        if type(self) is not IRObject:
            raise TypeError("like() is only supported for IRObject, but got type {}".format(type(self)))

        if self is IRObject.missing:  # missing object is singleton
            return IRObject.missing

        obj = IRObject(
            self.name, None, self._value, self.is_constant, value_track=self._value_track
        )
        return obj

    def as_attr(self):
        """
        Set the obj as graph attributes
        """
        self._is_attr = True
        return self

    def is_attr(self) -> bool:
        """!
        Check if the object is graph attribute.

        @return is_attr boolean: True if is graph attribute (buffer or parameter or gradient of parameter)
        """
        return self._is_attr

    def overlap(self, other: Any) -> bool:
        """!
        Check whether two object can be overlapped
        """
        if isinstance(other, IRObject):
            return other.tid == self._id
        else:
            return False

    def __repr__(self):
        return f'Object({self.name}{self.tid}, val={self.value}, is_constant={self.is_constant})'


IRObject.missing = IRObject('missing', -1, None)


class IR:
    @classmethod
    def new(cls,
        name: str,
        data: Any,
        *,
        tensor_types: Tuple = (torch.Tensor,),
        is_constant: bool = False,
        requires_grad: Optional[bool] = None,
        tosub: bool = False,
    ) -> Any:
        """
        Convert complex data type of
            collection_types (tuple, list, dict, slice, DICT_VALUES_TYPE, DICT_ITEMS_TYPE)
            tensor_types (has shape/dtype/requires_grad)
        into intermediate representation object.

        Note:
        1. dict_values will be converted into `Tuple`
           dict_items will be converted into `Tuple[Tuple[Key, Value]]`
        2. This function cannot be used after logical graph is created (i.e., after parser).

        Rule:
            1. All tensor-like objects will be converted into IRFullTensor
            2. For any complex types,
                a. if there is no tensor-like object, the whole object will be converted into IRObject
                b. if there is tensor-like object, all items will be converted into IRObject.
        Examples:
            [1, 2, torch.tensor(3)]
                -> [IRObject(1), IRObject(2), IRFullTensor(3)]
            {'a': [1, 2, 3], 'b': torch.tensor(2)}
                -> {'a': IRObject([1, 2, 3]), 'b': IRFullTensor(2)}
            {'a': [1, 2, torch.tensor(3)], 'b': 2}
                -> {'a': [IRObject(1), IRObject(2), IRFullTensor(3)], 'b': IRObject(2)}
        Args:
            name (str): the object name
            data (Any): the complex data structure to be converted
            tensor_types (Tuple): the tensor data types to be converted
            tosub(bool): whether convert all full tensors to sub-tensor
            is_constant (bool): whether the object is constant
            requires_grad (Optional[bool]): the requires_grad flag for the tensor-like object
                None: will respect the original requires_grad flag
                True: will set requires_grad to True
                False: will set requires_grad to False
        """
        from nnscaler.ir.tensor import IRFullTensor, IRSubTensor

        tensor_types = tuple(tensor_types)

        def _inner(obj) -> Tuple[Any, bool]:
            """second return is to know if there is any tensor-like object"""

            if isinstance(obj, IRObject) :
                assert not isinstance(obj, IRSubTensor), "IRSubTensor is not supported"
                # Never reuse existing ir object
                # to make sure we have SSA semantics.
                if isinstance(obj, IRFullTensor):
                    new_ir_tensor = obj.like()
                    if tosub:
                        new_ir_tensor = new_ir_tensor.tosub()
                    new_ir_tensor._value = obj.value
                    return new_ir_tensor, True
                else:
                    return IRObject(
                        name, value=obj.value,
                        is_constant=is_constant, value_track=obj.value_track
                    ), False

            if isinstance(obj, tensor_types):
                if requires_grad is None:
                    rg = obj.requires_grad
                else:
                    # PyTorch only supports floating point and complex tensors for autograd.
                    # To align with PyTorch, we set requires_grad to False for other types.
                    rg = requires_grad and (obj.dtype.is_floating_point or obj.dtype.is_complex)

                tensor = IRFullTensor(
                    list(obj.shape),
                    name,
                    dtype=obj.dtype,
                    requires_grad=rg,
                )

                for dyn_idx in get_dynamic(obj):
                    tensor.dim_tracks[dyn_idx].is_constant = False
                    tensor.dim_tracks[dyn_idx].is_dynamic_input = True

                if tosub:
                    tensor = tensor.tosub()
                tensor._value = obj  # is required in SemanticModel.forward
                return tensor, True

            if isinstance(obj, slice):
                result = [_inner(item) for item in [obj.start, obj.stop, obj.step]]
                if not any(r[1] for r in result):
                    # try not to re-construct the slice if possible.
                    unwrapped_value = cls.try_unwrap(obj) if cls.contains_object(obj) else obj
                    return IRObject(name, value=unwrapped_value, is_constant=is_constant), False
                else:
                    return slice(*[r[0] for r in result]), True

            if isinstance(obj, tuple):
                result = [_inner(item) for item in obj]
                if not any(r[1] for r in result):
                    # try not to re-construct the tuple if possible.
                    unwrapped_value = cls.try_unwrap(obj) if cls.contains_object(obj) else obj
                    return IRObject(name, value=unwrapped_value, is_constant=is_constant), False
                else:
                    return tuple(r[0] for r in result), True

            if isinstance(obj, list):
                result = [_inner(item) for item in obj]
                if not any(r[1] for r in result):
                    # try not to re-construct the list if possible.
                    unwrapped_value = cls.try_unwrap(obj) if cls.contains_object(obj) else obj
                    return IRObject(name, value=unwrapped_value, is_constant=is_constant), False
                else:
                    return [r[0] for r in result], True

            if isinstance(obj, dict):
                if not all(isinstance(key, str) for key in obj.keys()):
                    raise TypeError(f"only support dict type with str key, but got {obj.keys()}.")
                result = {k: _inner(v) for k, v in obj.items()}
                if not any(r[1] for r in result.values()):
                    # try not to re-construct the dict if possible.
                    unwrapped_value = cls.try_unwrap(obj) if cls.contains_object(obj) else obj
                    return IRObject(name, value=unwrapped_value, is_constant=is_constant), False
                else:
                    return {k: r[0] for k, r in result.items()}, True

            if isinstance(obj, _DICT_VALUES_TYPE):
                result = [_inner(item) for item in obj]
                if not any(r[1] for r in result):
                    return IRObject(name, value=cls.try_unwrap(tuple(obj)), is_constant=is_constant), False
                else:
                    return tuple(r[0] for r in result), True

            if isinstance(obj, _DICT_ITEMS_TYPE):
                result = {k: _inner(v) for k, v in obj}
                if not any(r[1] for r in result.values()):
                    return IRObject(name, value=cls.try_unwrap(tuple(obj)), is_constant=is_constant), False
                else:
                    return tuple((k,r[0]) for k, r in result.items()), True

            return IRObject(name, value=obj, is_constant=is_constant), False

        return _inner(data)[0]

    @classmethod
    def get_objects(cls, val: Any) -> List[IRObject]:
        """
        Get all IRObjects from a complex data structure

        Supported complex of types: List, Tuple, Dict, Slice

        Args:
            val (Any): the complex data structure to be modified
            _objects (List[IRObject] | None):
                if provided, the objects will be appened into this

        Return:
            List[IRObject]: all IRObject
        """
        return IRCell.get_objects_from_complex(val)

    @classmethod
    def get_object_paths(cls, val: Any) -> Dict[IRObject, List[str]]:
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
            elif isinstance(t, slice):
                raise ValueError("slice is not supported in get_object_paths")
            else:
                # do nothing
                pass
        r(val, [])
        return irobj_path

    @classmethod
    def contains_object(cls, val: Any, condition: Optional[Callable[[IRObject], bool]]=None) -> bool:
        """
        Check if there is any IRObject in the complex data structure that satisfies the condition

        Supported complex of types: List, Tuple, Dict, Slice

        Args:
            val (Any): the complex data structure to be checked
            condition (Optional[Callable[[IRObject], bool]]): the condition to check. If None, check if there is any IRObject

        Return:
            bool: True if there is any IRObject that matches the condition
        """
        if isinstance(val, dict):
            return any(cls.contains_object(v, condition) for v in val.values())
        elif isinstance(val, (list, tuple)):
            return any(cls.contains_object(v, condition) for v in val)
        elif isinstance(val, slice):
            return any(cls.contains_object(v, condition) for v in (val.start, val.stop, val.step))
        elif isinstance(val, IRExpr):
            return cls.contains_object(val.operands, condition)
        elif isinstance(val, IRObject):
            return condition is None or condition(val)
        else:
            return False

    @classmethod
    def contains_non_constant_object(cls, val: Any) -> bool:
        """
        Check if there is any non-constant IRObject in the complex data structure

        Supported complex of types: List, Tuple, Dict, Slice

        Args:
            val (Any): the complex data structure to be checked

        Return:
            bool: True if there is any non-constant IRObject
        """
        return cls.contains_object(val, lambda x: not x.is_constant)

    @classmethod
    def modify_objects(cls, val: Any, modifier: Callable[['IRObject'], 'IRObject']) -> Any:
        """
        Return a complex data structure with modified IRObjects

        Supported complex of types: List, Tuple, Dict, Slice

        Args:
            val (Any): the complex data structure to be modified
            modifier (Callable): a modifier that takes an IRObject and return a new one.

        Return:
            new_val (Any): complex data structure with modified IRObjects
        """
        return IRCell.modify_objects_of_complex(val, modifier)

    @classmethod
    def modify_objects_inplace(cls, val: Any, modifier: Callable[['IRObject'], None]) -> Any:
        """Modify a complex data structure inplace.

        Supported complex of types: List, Tuple, Dict, Slice, IRTensor, IRObject

        Args:
            val (Any): the complex data structure to be modified
            modifier (Callable): a modifier that takes an IRObject and returns nothing.

        Returns:
            The input val (for chaining convenience).
        """
        rcall = cls.modify_objects_inplace
        if isinstance(val, (list, tuple)):
            for item in val:
                rcall(item, modifier)
        if isinstance(val, dict):
            for k, v in val.items():
                rcall(k, modifier)
                rcall(v, modifier)
        if isinstance(val, slice):
            for v in (val.start, val.stop, val.step):
                rcall(v, modifier)
        if isinstance(val, IRExpr):
            rcall(val.operands, modifier)
        if isinstance(val, IRObject):
            modifier(val)
        return val

    @classmethod
    def tosub(cls, obj: Any) -> Any:
        """
        Convert complex data type of tensor-like object into sub-tensor

        Args:
            obj (Any): the complex data structure to be converted
        """
        from nnscaler.ir.tensor import IRFullTensor
        modifier = lambda t: t.tosub() if isinstance(t, IRFullTensor) else t
        return IRCell.modify_objects_of_complex(obj, modifier)

    @classmethod
    def try_unwrap(cls, x: Union[Any, 'IRObject'], unwrap_ir_tensor=False) -> Any:
        """
        Unwrap the IRObject to its original value if it is an IRObject
        otherwise, go recursively.

        Args:
            x (Any): the object to unwrap
            unwrap_ir_tensor (bool): whether unwrap IRTensor

        Returns:
            Any: the original value
        """
        if isinstance(x, IRExpr):
            return x.value
        if isinstance(x, IRObject):
            if not isinstance(x, IRTensor) or unwrap_ir_tensor:
                return x.value
            return x
        elif isinstance(x, (list, tuple)):
            return type(x)(cls.try_unwrap(v) for v in x)
        elif isinstance(x, dict):
            return {k: cls.try_unwrap(v) for k, v in x.items()}
        elif isinstance(x, slice):
            return slice(cls.try_unwrap(x.start), cls.try_unwrap(x.stop), cls.try_unwrap(x.step))
        else:
            return x

    @classmethod
    def is_object(cls, val: Any, include_ir_tensor=False) -> bool:
        """
        Check if the value is an IRObject
        """
        return isinstance(val, IRObject) and (include_ir_tensor or not isinstance(val, IRTensor))

    @staticmethod
    def no_cell_pickle_context():
        """
        Drop `IRObject._cell` while pickling, recording each dropped (object, cell) pair in `dropped_cells`.

        The patch is class-wide: while it is active, an IR object that another thread pickles
        or deep-copies outside this context also loses its `_cell`.
        """
        class PicklingContextNoCell:
            _missing = object()

            def __init__(self):
                # (object, cell) pairs whose `_cell` was dropped, in pickling order
                self.dropped_cells: List[Tuple[IRObject, IRCell]] = []
                self._saved_getstate = self._missing

            def __enter__(self):
                dropped_cells = self.dropped_cells
                def getstate(obj: IRObject):
                    if obj._cell is not None:
                        dropped_cells.append((obj, obj._cell))
                    return IRObject.getstate_for_dump(obj)
                _NO_CELL_PICKLE_LOCK.acquire()
                # Only the class's own attribute is saved:
                # without one, pickle falls back to its default (`object.__getstate__` on Python 3.11+).
                self._saved_getstate = IRObject.__dict__.get('__getstate__', self._missing)
                IRObject.__getstate__ = getstate
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                try:
                    if self._saved_getstate is self._missing:
                        del IRObject.__getstate__
                    else:
                        IRObject.__getstate__ = self._saved_getstate
                finally:
                    _NO_CELL_PICKLE_LOCK.release()
        return PicklingContextNoCell()

    @staticmethod
    def dumps(obj: Any) -> bytes:
        """
        Pickle ``obj``, which contains IR objects, with dill, keeping every `IRObject.cell`.

        Pickled directly, `_cell` would make dill recurse along chains of object -> cell -> object,
        which are as long as the graph.
        So it is dropped while ``obj`` is pickled (`no_cell_pickle_context`).
        The dropped (object, cell) pairs are pickled afterwards as flat lists by the same pickler,
        whose memo makes them refer to the instances already pickled.
        A pair can bring in a cell that ``obj`` does not reach otherwise,
        e.g. the `DummyInputOuput` that gives the tensors of an adapter their device,
        and so further pairs: pairs are pickled until none is left, then a `None` marks the end.
        """
        buffer = io.BytesIO()
        IR.dump(obj, buffer)
        return buffer.getvalue()

    @staticmethod
    def dump(obj: Any, file: BinaryIO, *, pickler_type=dill.Pickler) -> None:
        """Write the object and its cell back-references through a single pickler memo."""
        with IR.no_cell_pickle_context() as context:
            pickler = pickler_type(file)
            pickler.dump(obj)
            dumped = 0
            while dumped < len(context.dropped_cells):
                pairs = context.dropped_cells[dumped:]
                dumped = len(context.dropped_cells)
                pickler.dump(pairs)
            # `None` ends the pair batches.
            # It also tells this format from an old-format dump, a single pickle,
            # whose second load hits the end of the data instead (see `IR._load`).
            pickler.dump(None)

    @staticmethod
    def loads(data: bytes) -> Any:
        """
        Unpickle data written by `IR.dumps`, re-attaching every `IRObject.cell`.

        Raises:
            ValueError: if ``data`` carries no cells, i.e. it was not written by `IR.dumps`.
        """
        return IR.load(io.BytesIO(data))

    @staticmethod
    def load(file: BinaryIO) -> Any:
        """Read an IR.dump stream, including its cell back-references."""
        obj, cells_restored = IR._load(file)
        if not cells_restored:
            raise ValueError("The data carries no IRObject cells: it was not written by `IR.dumps`.")
        return obj

    @staticmethod
    def _load(file: BinaryIO) -> Tuple[Any, bool]:
        """
        `IR.loads` from a binary stream, unpickling directly from it,
        that also accepts data written by a plain `dill.dumps` under `no_cell_pickle_context`
        (graph dumps of older versions), which carries no cells.

        Returns:
            Tuple[Any, bool]: the unpickled object, and whether its cells were restored.
        """
        unpickler = dill.Unpickler(file)
        obj = unpickler.load()
        try:
            pairs = unpickler.load()
        except EOFError:
            return obj, False
        while pairs is not None:
            for ir_obj, cell in pairs:
                ir_obj.cell = cell
            pairs = unpickler.load()
        return obj, True

    @classmethod
    def set_object_device(cls, val: Any, device: Union[int, List[int]]) -> Any:
        """Set the device of IRObjects in a (possibly complex) data structure.

        Creates a lightweight dummy cell to hold the device assignment,
        since device is a property of IRCell, not IRObject directly.

        Args:
            val: an IRObject or complex structure containing IRObjects
            device: the device id(s) to assign

        Returns:
            The same val (modified in-place).
        """
        def modifier(obj: IRObject) -> None:
            obj.cell = IRCell(
                name='_dev_holder',
                signature='dummy',
                input_length=1, output_length=1
            )
            obj.cell.device = device

        return cls.modify_objects_inplace(val, modifier)

    @classmethod
    def copy_and_set_object_device(cls, val: Any, device: Union[int, List[int]]) -> Any:
        """Copy the IRObject and set the device of the copy.

        Creates a lightweight dummy cell to hold the device assignment,
        since device is a property of IRCell, not IRObject directly.

        Args:
            device: the device id(s) to assign

        Returns:
            A copy of val with the device set.
        """
        def _copy_and_set(x: IRObject) -> IRObject:
            x = copy.copy(x)
            x.cell = IRCell(
                name='_dev_holder',
                signature='dummy',
                input_length=1, output_length=1
            )
            x.cell.device = device
            return x
        return cls.modify_objects(val, _copy_and_set)

    @classmethod
    def index_with_same_parent(cls, tensor: IRObject, tensors: List[Any]) -> Optional[int]:
        """
        Find the index of a tensor in a list of tensors that shares the same parent.

        Args:
            tensor (IRObject): The tensor to find.
            tensors (List[Any]): The list to search, e.g. the inputs of an op. Entries
                that are not IRObject (plain python values such as the key of
                `dict.get(obj, 'key', default)`) have no parent and are skipped.

        Returns:
            Optional[int]: The index of the tensor with the same parent, or None if not found.
        """
        tensor_index_in_seg_output = None
        for idx, seg_output in enumerate(tensors):
            if not isinstance(seg_output, IRObject):
                continue
            if seg_output.parent == tensor.parent:
                tensor_index_in_seg_output = idx
                break
        return tensor_index_in_seg_output


class IRTensor(IRObject):
    """
    IRTensor serves as tensor data of IRGraph edge

    Note by setting IRTensor name to "None" indicates this tensor holds nothing
    and will be translated to None in code generation.

    Note scalar tensors will always be converted to 1-d tensors.
    So all further operations could ignore the scalar tensor case.
    You can get the original shape with `origin_shape` property.
    """
    def __init__(self, shape=None, name='tensor', dtype=None, tid=None, *,
        is_attr=False, is_grad=False, requires_grad=False, persistent=False,
    ):
        super().__init__(name, tid, is_constant=False)
        self._is_scalar_tensor: bool = True
        self._shape: Tuple[int, ...] = ()
        self._dim_tracks: Tuple[ValueTrack, ...] = ()
        self._dtype: Optional[torch.dtype] = None
        # tensor gradient
        self._is_grad: bool = False
        self._requires_grad: bool = False
        # _persistent is a buffer only field, but in inference mode all params will be post-processed to buffers,
        # so set _persistent True in as_param() for register these params to persistent buffers.
        self._persistent: bool = False
        self._update(
            shape=shape if shape is not None else (),
            name=name,
            dtype=dtype,
            is_attr=is_attr,
            is_grad=is_grad,
            requires_grad=requires_grad,
            persistent=persistent,
        )
        self._cell: Optional[IRCell] = None

    def _update(
            self,
            shape=None,
            name=None,
            dtype=None,
            is_attr=None,
            is_grad=None,
            requires_grad=None,
            persistent=None,
            dim_tracks=None,
    ):
        """
        Set tensor metadata
        """
        if shape is not None:
            self._is_scalar_tensor = not shape
            # will always convert scalar tensor to 1-d tensor
            self._shape: Tuple[int, ...] = (1,) if not shape else tuple(shape)
            # reset dim tracks
            self._dim_tracks = tuple(ValueTrack() for _ in self._shape)
        if dim_tracks is not None:
            if not isinstance(dim_tracks, (list, tuple)):
                raise ValueError("dim_tracks must be a list or tuple")
            if len(dim_tracks) != len(self._shape):
                raise ValueError("dim_tracks length must be equal to shape length")
            # None means starting a new dim track
            self._dim_tracks = tuple(v if v is not None else ValueTrack() for v in dim_tracks)
        if name is not None or self.name is None:
            self.name = name
        if dtype is not None:
            if not isinstance(dtype, torch.dtype):
                raise ValueError(
                    "Only support setting IRTensor with dtype of torch.dtype"
                )
            self._dtype = dtype
        if is_attr is not None:
            self._is_attr = is_attr
        if is_grad is not None:
            self._is_grad = is_grad
        if requires_grad is not None:
            self._requires_grad = requires_grad
        if persistent is not None:
            self._persistent = persistent

        return self

    @property
    def dtype(self) -> Optional[torch.dtype]:
        """Tensor data type"""
        return self._dtype

    def is_param(self) -> bool:
        """!
        Check if the tensor is parameter (with requires_grad = True).

        @return is_param boolean: True if is parameter.
        """
        return not self._is_grad and self._is_attr and self._requires_grad

    def is_buffer(self) -> bool:
        """!
        Check if the tensor is buffer.

        @return is_buffer boolean: True if is buffer.
        """
        return not self._is_grad and self._is_attr and not self._requires_grad

    def is_persistent(self) -> bool:
        """!
        Check if the tensor is persistent buffer.

        @return is_persistent boolean: True if is persistent.
        """
        return self.is_buffer() and self._persistent

    def is_grad(self) -> bool:
        """!
        Check if the tensor is gradient

        @return is_grad boolean: True if is gradient
        """
        return self._is_grad

    def is_scalar_tensor(self) -> bool:
        """!
        Check if the tensor is scalar tensor

        @return is_scalar_tensor boolean: True if is scalar tensor
        """
        return self._is_scalar_tensor

    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    def __copy__(self):
        """
        Copy the tensor that will have the exactly same id
        except the empty attached cell

        Returns:
            tensor
        """
        tensor = IRTensor(self._shape, self.name, tid=self._id)
        for key in self.__dict__:
            setattr(tensor, key, getattr(self, key))
        # clear attached cells
        tensor.cell = None
        return tensor

    @property
    def origin_shape(self) -> Tuple[int]:
        """
        Get the original shape of the tensor
        (Because self.shape will convert scalar tensor to 1-dim tensor)
        """
        return self.shape if not self.is_scalar_tensor() else ()

    @property
    def shape(self) -> Tuple[int, ...]:
        # NOTE: here return a tuple but not a real torch.Size obj may have risk, here is an example:
        # (torch.Size + tuple -> torch.Size) will change to (tuple + tuple -> tuple), is ok.
        # (torch.Size + list -> torch.Size) will change to (tuple + list -> error), is wrong.
        return self._shape

    @property
    def dim_tracks(self) -> Tuple[ValueTrack, ...]:
        """
        Get the track of each dimension
        """
        return self._dim_tracks

    def is_partitioned_dim(self, dim: int) -> bool:
        """Whether `dim` is only a part of the full dim (overridden by `IRSubTensor`)."""
        return False

    @dim_tracks.setter
    def dim_tracks(self, val: Tuple[Optional[ValueTrack], ...]):
        """
        Set the unique id of each dimension
        """
        self._update(dim_tracks=val)

    def set_dim_track(self, dim: int, track: ValueTrack):
        """
        Set the track of a specific dimension
        """
        if dim < 0 or dim >= len(self._shape):
            raise IndexError("dim out of range")
        dim_tracks = list(self._dim_tracks)
        dim_tracks[dim] = track
        self.dim_tracks = tuple(dim_tracks)

    def dim_constant(self, dim: int) -> bool:
        """
        Check if a dim is constant
        """
        if dim < 0 or dim >= len(self._shape):
            raise IndexError("dim out of range")
        return self._dim_tracks[dim].is_constant

    def dims_constant(self) -> bool:
        """
        Check if all dims are constant
        """
        return all(track.is_constant for track in self._dim_tracks)

    def nelement(self) -> int:
        """
        Get total number of element in the tensor.
        """
        if self.shape is None:
            raise RuntimeError("Tensor shape is not set")
        cnt = 1
        for num in self.shape:
            cnt *= num
        return cnt

    def byte_size(self) -> int:
        return self.nelement() * DTypeInfo.get_byte_size(self.dtype)

    def backward(self) -> None:
        """
        Autograd backward on the tensor, which is used in @compile

        The backward will apply on the program graph

        @return None
        """
        from nnscaler.program import Program, is_global_graph_enabled
        assert is_global_graph_enabled(), "Require global graph enabled to call loss.backward()"
        graph = Program().get_graph()
        return graph.backward(self)

    def __repr__(self):
        dscp = f'Tensor(id={self._id}, shape={self.shape}, device={self.device})'
        return dscp
