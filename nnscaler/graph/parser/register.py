#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""
Register cutomized function
"""

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union
from functools import partial
import inspect
import logging

import torch
from torch import ScriptFunction

from nnscaler.graph.function.dimops import IRDimops, OpAnno, TransformRule
from nnscaler.graph.tracer.wrap_utils import (
    is_autograd_apply,
    is_autograd_op,
    is_default_leaf_function,
)
from nnscaler.ir.operator import IRTensor, IRFwOperation
from nnscaler.utils import _PUBLIC_TORCH_NAMESPACES, get_full_qualified_name, load_type

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmitContext:
    """
    Rank information passed to an `emit_fn` during code generation.

    When `runtime_ngpus > plan_ngpus`, the plan is replicated over scale units
    (`runtime_ngpus // plan_ngpus` of them). Code generated for a rank in one
    scale unit differs from the same position in another unit only by a rank
    offset, so nnScaler can emit a single file per plan device and shift ranks
    at runtime. In that case the scale unit index is unknown at codegen time:
    `scale_unit_index` is None and `emit_fn` must produce code that computes
    runtime ranks from the expression `scale_unit_index_expr` instead of
    hard-coding them. `ranks()` and `scale_unit_ranks` build such expressions
    and return plain literals when the scale unit index is known, so one
    `emit_fn` serves both cases.
    """
    # position of the device inside its scale unit: runtime_devid % plan_ngpus
    plan_devid: int
    # number of devices in one scale unit (plan_ngpus)
    plan_ngpus: int
    # number of devices at runtime, a multiple of plan_ngpus
    runtime_ngpus: int
    # runtime_devid // plan_ngpus, or None when the generated code is shared
    # by all scale units and must read the index at runtime.
    scale_unit_index: Optional[int] = None
    # Python expression evaluating to the scale unit index at runtime.
    # Only used when `scale_unit_index` is None.
    scale_unit_index_expr: str = 'self.scale_unit_index'

    @property
    def is_shared(self) -> bool:
        """Whether the generated code is shared by all scale units."""
        return self.scale_unit_index is None

    @property
    def rank_offset_expr(self) -> str:
        """Expression of the rank of the first device in this scale unit."""
        if self.scale_unit_index is not None:
            return repr(self.scale_unit_index * self.plan_ngpus)
        return f'{self.scale_unit_index_expr} * {self.plan_ngpus}'

    @property
    def rank_expr(self) -> str:
        """Expression of the runtime rank of the current device."""
        if self.scale_unit_index is not None:
            return repr(self.scale_unit_index * self.plan_ngpus + self.plan_devid)
        return f'({self.rank_offset_expr} + {self.plan_devid})'

    def ranks(self, plan_ranks: Iterable[int]) -> str:
        """
        Expression of the runtime ranks of devices `plan_ranks` (positions inside
        the scale unit) in the current scale unit, e.g. a process group.
        """
        plan_ranks = [int(r) for r in plan_ranks]
        if self.scale_unit_index is not None:
            return repr([r + self.scale_unit_index * self.plan_ngpus for r in plan_ranks])
        return f'[r + {self.rank_offset_expr} for r in {plan_ranks!r}]'

    @property
    def scale_unit_ranks(self) -> str:
        """Expression of the runtime ranks of all devices in the current scale unit."""
        return self.ranks(range(self.plan_ngpus))


# `emit_fn` signatures accepted by `register_op` / `update_op`:
# - EmitContext style: (node, args, kwargs, ctx: EmitContext) -> str
# - legacy style: (node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs) -> str
#   Legacy emit functions hard-code runtime ranks, so a graph using one is
#   generated once per runtime rank instead of once per plan device.
EmitFn = Union[
    Callable[[IRFwOperation, List[str], Dict[str, str], 'EmitContext'], str],
    Callable[[IRFwOperation, List[str], Dict[str, str], int, int, int], str],
]


def accepts_emit_context(emit_fn: Callable) -> bool:
    """
    Whether `emit_fn` uses the `EmitContext` signature `(node, args, kwargs, ctx)`
    rather than the legacy `(node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs)`.

    A callable that accepts 4 positional arguments is EmitContext style (including one that
    also accepts 6, e.g. with `*args` or defaulted parameters); otherwise one that accepts 6
    is legacy. Anything accepting neither is rejected.
    """
    if not callable(emit_fn):
        raise TypeError("Expected an emit function")
    try:
        sig = inspect.signature(emit_fn)
    except (TypeError, ValueError):  # no signature available (e.g. some builtins): assume new signature
        return True

    def binds(nargs: int) -> bool:
        try:
            sig.bind(*([None] * nargs))
            return True
        except TypeError:
            return False

    if binds(4):
        return True
    if binds(6):
        return False
    raise TypeError(
        f"emit_fn {emit_fn} must accept (node, args, kwargs, ctx: EmitContext) "
        f"or the legacy (node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs)"
    )


class CustomizedOps:
    """Customized op registry."""

    # signature -> IRDimop creation function
    kOpMap: Dict[str, Callable] = {}
    # signature -> runtime function
    kOpRuntime: Dict[str, Callable] = {}
    # signature -> fake runtime function
    # TODO: autograd function cannot have fake runtime function now
    kOpFakeRuntime: Dict[str, Optional[Callable]] = {}
    # CPU-safe shape/metadata fakes and the subset whose outputs can be reused.
    kOpFakeRuntimeCPU: Dict[str, bool] = {}
    kOpFakeRuntimeCacheable: Dict[str, bool] = {}
    # signature -> runtime function implementation code
    kOpCodeDef: Dict[str, str] = {}
    # signature -> special emit function, will not store if emit_fn is None
    # It accepts the node, repred args, repred kwargs and an EmitContext (or the legacy
    # runtime_devid, plan_ndevs, runtime_ndevs) as input and returns the generated code.
    kOpEmit: Dict[str, EmitFn] = {}
    # signature -> input generator function
    # It accepts the IRFwOperation as input and returns the list of input tensors, which is used
    # during operator profiling.
    kOpInputGen: Dict[str, Callable[[IRFwOperation], List[torch.Tensor]]] = {}
    @staticmethod
    def map(signature: str) -> Callable:
        """Get IRDimop creation function by signature

        Args:
            signature (str): operator signature

        Returns:
            Callable: IRDimop creation function
        """
        if signature not in CustomizedOps.kOpMap:
            raise KeyError(f"{signature} is not found in registered ops")
        return partial(CustomizedOps.kOpMap[signature], signature=signature)

    @staticmethod
    def exist(signature: str) -> bool:
        """Check if the signature is registered"""
        return signature in CustomizedOps.kOpMap

    @staticmethod
    def register(
        signature: str, op_create_fn: Callable, code: str, runtime_fn: Callable,
        *,
        emit_fn: Optional[EmitFn] = None,
        input_gen_fn: Callable[[IRFwOperation], List[torch.Tensor]] = None,
        fake_fn: Optional[Callable] = None,
        fake_fn_on_cpu: bool = False,
        fake_fn_cacheable: bool = False,
    ) -> None:
        """Register an operator

        Args:
            signature (str): operator signature
            op_create_fn (Callable): IRDimops creation function
            code (str): runtime function implementation code
            runtime_fn (Callable): runtime function
            emit_fn (Callable): special emit function for codegen, will use default emit function if emit_fn is None.
                                It accepts the node, repred args, repred kwargs and an `EmitContext` as input and
                                returns the generated code. The legacy signature taking runtime_devid, plan_ndevs,
                                runtime_ndevs is still accepted. See `EmitContext`.
            input_gen_fn (Callable): input generator function for profiler, will use default input generator function
                                     if input_gen_fn is None. kwargs are same as that in the input node.
            fake_fn (Callable): a lightweight substitute for runtime_fn during tracing.
                It must have the same signature (inputs and outputs) as runtime_fn so that
                the two are interchangeable.
                If fake_fn is None, runtime_fn will be used,
                which may cause errors if runtime_fn contains operations
                that cannot run during tracing (e.g., distributed communication ops).
        Returns:
            None
        """
        builtins = ['_operator.', 'torch.', 'nnscaler.runtime.function.']
        if any(signature.startswith(builtin) for builtin in builtins):
            raise RuntimeError(f"Cannot register operators with signature starting from any of {builtins}")
        assert signature not in CustomizedOps.kOpMap, f"function {signature} is already registered"
        if emit_fn is not None:
            accepts_emit_context(emit_fn)  # validate the signature before touching the registries
        _validate_fake_options(fake_fn, fake_fn_on_cpu, fake_fn_cacheable)
        CustomizedOps.kOpMap[signature] = op_create_fn
        CustomizedOps.kOpRuntime[signature] = runtime_fn
        CustomizedOps.kOpFakeRuntime[signature] = fake_fn
        CustomizedOps.kOpFakeRuntimeCPU[signature] = fake_fn_on_cpu
        CustomizedOps.kOpFakeRuntimeCacheable[signature] = fake_fn_cacheable
        CustomizedOps.kOpCodeDef[signature] = code
        if emit_fn is not None:
            CustomizedOps.kOpEmit[signature] = emit_fn
        if input_gen_fn is not None:
            CustomizedOps.kOpInputGen[signature] = input_gen_fn


def _validate_fake_options(fake_fn, on_cpu, cacheable):
    if type(on_cpu) is not bool or type(cacheable) is not bool:
        raise TypeError('fake_fn_on_cpu and fake_fn_cacheable must be bool')
    if on_cpu and fake_fn is None:
        raise ValueError('fake_fn_on_cpu requires fake_fn')
    if cacheable and not on_cpu:
        raise ValueError('fake_fn_cacheable requires fake_fn_on_cpu')


def register_op(annotation: Union[str, Callable], name: Optional[str] = None,
                code_impl_pattern: str = 'import',
                *,
                emit_fn: Optional[EmitFn] = None,
                transform_rules: Tuple[TransformRule] = None,
                input_gen_fn: Callable[[IRFwOperation], List[torch.Tensor]] = None,
                fake_fn: Optional[Callable] = None,
                data_dependent_shape: bool = False,
                fake_fn_on_cpu: bool = False,
                fake_fn_cacheable: bool = False,
    ) -> Callable:
    """
    Register a function with IRDimops annotations.

    This function is cooperated with IRDimops. Users can only register functions defined under a module, instead of
    ones defined inside a function / class or __main__ scope.

    The annotation (`annotation`) specifies the number of inputs as *args,
    and treat all the rest inputs as **kwargs.

    For tensor-type inputs, the annotation should be a string of identifiers separated by space, e.g., `'a b'`;
    For non-tensor-type inputs, the annotation should be specified '?'.

    Examples:

    ```python
    import nnscaler
    from third_party import func

    nnscaler.graph.parser.register('a (b c) -> (a b) c')(func)
    ```

    or,

    ```python
    import nnscaler
    from third_party import func

    @nnscaler.graph.parser.register('a (b c) -> (a b) c')
    def func(x, b = 4):
        xxx
    ```

    or,

    ```python
    import nnscaler
    from third_party import func

    def anno_fn(*inputs, **kwargs):
        return 'a (b c) -> (a b) c'

    nnscaler.graph.parser.register(anno_fn)(func)
    ```

    Args:
        annotation (str | Callable): operator annotation of IRDimops or callable function that generates IRFwOperation.
            - op annotation: e.g., 'a (b c) -> (a b) c'
            - a callable function that generates op annotation (str). The function
            taks inputs and kwargs as arguments and returns the operator annotation.
        name (str | None): operator name. Only usable when node_repr is a string.
        code_impl_pattern (str):
            can only be 'import' or 'source'. If 'import', will generate code with
            import statement. If 'source', will take the source code directly.
            Default: 'import'.
        emit_fn (Callable): special emit function for codegen, it accepts the node, repred args, repred kwargs and an
            `EmitContext` as input and returns the generated code. Use `EmitContext.ranks()` / `scale_unit_ranks` to
            emit process groups so the generated code can be shared across scale units.
            The legacy signature `(node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs)` is still accepted,
            but it forces one generated file per runtime rank.
            Default: None.
        transform_rules (Tuple[TransformRule]): a tuple of special TransformRules which will be used when partitioning the node.
            Default: None.
        input_gen_fn (Callable): input generator function for profiler, this function accepts the IRFwOperation as input and returns
            the list of input tensors, which is used during operator profiling. kwargs are same as that in the input node. By default, the
            profiler will use `torch.rand` for floating point data types and `torch.zeros` for special types like `torch.int64` and `torch.bool`.
            However, input tensors' contents may influence the speed dramatically. The mask in attention and dispatched expert index in MoE
            are real examples. To handle this scenario, user can provide the customized `input_gen_fn`.
            Default: None.
        fake_fn (Callable): a lightweight substitute for runtime_fn during tracing.
            It must have the same signature (inputs and outputs) as runtime_fn so that
            the two are interchangeable.
            If fake_fn is None, runtime_fn will be used directly,
            which may cause errors if runtime_fn contains operations
            that cannot run during tracing (e.g., distributed communication ops).
            Default: None.
        data_dependent_shape (bool): whether the lengths of the output dims annotated with '?' depend on the input data
            (e.g. the number of selected elements), not only on input shapes.
            If True, these dims are always treated as dynamic.
            Otherwise, they are taken as derived from the inputs, and are dynamic only when an input is.
            Default: False.

        fake_fn_on_cpu: Execute the fake using CPU inputs for CPU/offload tracing. The runtime operator
            is unchanged. The fake must support CPU inputs and reproduce runtime output metadata.
        fake_fn_cacheable: In reuse_cache tracing the CPU fake may reuse outputs for the same input
            metadata. Opt in only for pure metadata-only fakes with fresh, immutable tensor outputs.

    Returns:
        fn (Callable): the runtime function
    """

    def decorator(fn: Callable):
        nonlocal code_impl_pattern

        if not callable(fn):
            raise TypeError("Expected a runtime function")

        if fake_fn is not None and not callable(fake_fn):
            raise TypeError("Expected a fake function")

        if data_dependent_shape and isinstance(annotation, str) and '?' not in annotation.split('->')[-1]:
            # The flag only applies to output dims annotated with '?'.
            _logger.warning(
                f'data_dependent_shape=True has no effect on {fn.__name__}: '
                f'no output dim is annotated with \'?\' in {annotation}'
            )

        # TODO: add support for autograd function in the future
        if fake_fn is not None and is_autograd_op(fn):
            raise ValueError("Autograd function cannot have fake runtime function. "
                             "Please wrap the autograd function and register the wrapper function instead.")

        if inspect.isclass(fn) and is_autograd_op(fn):
            _ = decorator(fn.apply)  # register `apply` method of the autograd function
            return fn  # return the class itself

        # step 1. get function signature and inputs
        def get_import_path(fn: Callable) -> str:
            if is_autograd_apply(fn):
                import_path = inspect.getmodule(fn.__self__).__name__
            elif isinstance(fn, ScriptFunction):
                # fn._torchdynamo_inline is the original function
                import_path = inspect.getmodule(fn._torchdynamo_inline).__name__
            else:
                import_path = inspect.getmodule(fn).__name__
            return import_path

        import_path = get_import_path(fn)
        if import_path == '__main__':
            raise NotImplementedError(
                f"Cannot register function {fn} in __main__ module. "
                f"Try to define it in another module and import into main")

        if is_autograd_apply(fn):
            fsig = f'{import_path}.{fn.__self__.__name__}.apply'
            op_name = name if name is not None else fn.__self__.__name__
            args = inspect.signature(fn.__self__.forward)
            arg_names = list(args.parameters.keys())[1:]
        elif isinstance(fn, ScriptFunction):
            # fn._torchdynamo_inline is the original function
            fsig = f'{import_path}.{fn._torchdynamo_inline.__name__}'
            op_name = name if name is not None else fn.name
            args = inspect.signature(fn._torchdynamo_inline)
            arg_names = list(args.parameters.keys())
        else:
            fsig = f'{import_path}.{fn.__name__}'
            op_name = name if name is not None else fn.__name__
            args = inspect.signature(fn)
            arg_names = list(args.parameters.keys())

        arg_defaults = {name: parameter.default for name, parameter in args.parameters.items()
                        if parameter.default is not inspect.Parameter.empty}

        # step 2. get customized op code
        def get_source_code(fn: Callable) -> str:
            if is_autograd_apply(fn):
                code = inspect.getsource(fn.__self__)
                code = code[code.index(f'class {fn.__self__.__name__}'):]
            elif isinstance(fn, ScriptFunction):
                raise NotImplementedError('Do not support get source code for ScriptFunction.')
            else:
                code = inspect.getsource(fn)
                code = code[code.index('def'):]
            return code

        def get_import_code(fn: Callable) -> str:
            import_path = get_import_path(fn)
            code = f'import {import_path}'
            return code

        if code_impl_pattern == 'import':
            code = get_import_code(fn)
        elif code_impl_pattern == 'source':
            code = get_source_code(fn)
        else:
            raise ValueError(f'code_impl_pattern should be either "import" or "source", got {code_impl_pattern}')

        # step 3. define customized IRDimops creation function
        if not (isinstance(annotation, str) or callable(annotation)):
            raise TypeError(f"annotation should be either str or callable, got {type(annotation)}")

        def udfop(*args, signature=None, **kwargs):
            anno = annotation if isinstance(annotation, str) else annotation(*args, **kwargs)
            if not isinstance(anno, str):
                raise TypeError(f"node_repr should return a string, but got {type(anno)}: {anno}")
            anno = OpAnno(anno)
            ninputs = len(anno.inputs())
            if len(args) < ninputs:
                # try to fill args with kwargs
                args = list(args)
                kwargs = dict(kwargs)
                for idx in range(len(args), ninputs):
                    if arg_names[idx] in kwargs:
                        args.append(kwargs.pop(arg_names[idx]))
                    elif arg_names[idx] in arg_defaults:
                        args.append(arg_defaults[arg_names[idx]])
                    else:
                        raise ValueError(f"calling function {signature} should include at least {ninputs} *args")
            tensors = args[:ninputs]
            for idx, t in enumerate(tensors):
                # argument check
                if not anno.input(idx).ignore:
                    if not isinstance(t, IRTensor):
                        raise ValueError(
                            f"{idx}-th input needs IRTensor, but got {type(t)}: {t}\n"
                            f"signature: {signature}\n"
                            f"annotation: {anno}")
            kwarg_names = [name for name in arg_names[ninputs:]]
            kwarg_vals = args[ninputs:]
            for name, val in zip(kwarg_names, kwarg_vals):
                kwargs[name] = val
            return IRDimops(udfop, op_name, signature, [repr(anno)], tensors, **kwargs, transform_rules=transform_rules,
                            data_dependent_shape=data_dependent_shape)

        # step 4. register in CustomizedOps
        _logger.info(f'registering op {fsig}...')
        CustomizedOps.register(
            fsig, udfop, code, fn,
            emit_fn=emit_fn,
            input_gen_fn=input_gen_fn,
            fake_fn=fake_fn,
            fake_fn_on_cpu=fake_fn_on_cpu,
            fake_fn_cacheable=fake_fn_cacheable,
        )
        return fn

    return decorator


# [Deprecated] register_op alias
# Will remove in future.
register = register_op
no_change = object()


# Each entry is (import path, namespace object).
_TORCH_TENSOR_NAMESPACES = (
    ('torch', torch),
    ('torch.Tensor', torch.Tensor),
)

_RUNTIME_NAMESPACES = _PUBLIC_TORCH_NAMESPACES + (
    ('torch._C._nn', torch._C._nn),
    ('torch._C._linalg', torch._C._linalg),
    ('torch._C._fft', torch._C._fft),
    ('torch._C._special', torch._C._special),
)


def _get_torch_op_aliases(runtime_fn: Callable) -> tuple[str, ...]:
    """
    Return runtime aliases and same-name torch/Tensor aliases for a PyTorch operator.
    Dunder locations are excluded, and dunder-only callables are unsupported.
    Inplace/out-of-place counterparts are not inferred.
    """
    name = getattr(runtime_fn, '__name__', None)
    if name and name.startswith('__') and name.endswith('__'):
        raise ValueError("Dunder operator entry points are not supported by update_op")
    signature = get_full_qualified_name(runtime_fn)
    aliases = []

    candidates = [runtime_fn]

    # Module-inherited attributes such as torch.__eq__ are not Torch operators.
    bridge_functions = [
        vars(namespace).get(name) if inspect.ismodule(namespace) else getattr(namespace, name, None)
        for _, namespace in _TORCH_TENSOR_NAMESPACES
    ] if name else []
    # torch.add and torch.Tensor.add share a parser signature despite different identities.
    if any(candidate is runtime_fn for candidate in bridge_functions):
        for (namespace_name, _), candidate in zip(_TORCH_TENSOR_NAMESPACES, bridge_functions):
            if callable(candidate):
                aliases.append(f'{namespace_name}.{name}')
                candidates.append(candidate)

    for namespace_name, namespace in _RUNTIME_NAMESPACES:
        for alias_name, value in vars(namespace).items():
            if alias_name.startswith('__') and alias_name.endswith('__'):
                continue
            if any(value is candidate for candidate in candidates):
                aliases.append(f'{namespace_name}.{alias_name}')

    if not aliases:
        raise ValueError(f"No non-dunder runtime alias found for {signature}")

    return tuple(dict.fromkeys([signature] + aliases))


def _is_existing_tracer_leaf(runtime_fn: Callable, signatures: tuple[str, ...]) -> bool:
    candidates = {runtime_fn}
    for signature in signatures:
        try:
            candidates.add(load_type(signature))
        except RuntimeError:
            pass
    return any(
        is_default_leaf_function(candidate)
        for candidate in candidates
    )


def update_op(
    runtime_fn: Callable,
    *,
    op_create_fn: Optional[Callable] = no_change,
    code: Optional[str] = no_change,
    emit_fn: Optional[EmitFn] = no_change,
    input_gen_fn: Callable[[IRFwOperation], List[torch.Tensor]] = no_change,
    fake_fn: Optional[Callable] = no_change,
    fake_fn_on_cpu: bool = no_change,
    fake_fn_cacheable: bool = no_change,
) -> Callable:
    """Update metadata for an operator already recognized by tracing or parsing.

    The target must either have an existing IR creator or already be a callable
    leaf in concrete tracing. Existing callable leaves include default wrapped
    functions, callable Tensor methods or properties, and
    ``torch.autograd.Function.apply``. Use :func:`register_op`
    for an ordinary Python function that the tracer would otherwise trace
    through. Pass an importable function or unbound method such as
    ``torch.Tensor.add`` rather than an instance-bound method such as ``x.add``.
    Dunder locations such as ``torch.Tensor.__add__`` are not aliases.
    Callables exposed only through dunder locations are rejected.

    ``fake_fn`` replaces execution only while concrete values are collected
    during tracing. The FX node keeps ``runtime_fn`` as its target, so generated
    runtime code does not call the fake. A PyTorch callable may have multiple
    patch locations, such as ``torch.linalg.norm`` and its internal ``torch._C``
    callable; all locations that reference the same callable use the fake while
    preserving the same node target.

    Updates are propagated to identity aliases discovered in supported PyTorch
    namespaces, plus the same-name ``torch``/``torch.Tensor`` bridge used by
    parser method normalization.

    Each optional argument is independent. Leaving it as ``no_change`` keeps
    the current customized or system-defined behavior. Passing ``None`` removes
    the corresponding customized override. An ``op_create_fn`` override can be
    removed only when the operator remains representable through an existing
    tracer leaf or a system creator; removing the only creator of a custom
    operator is rejected.

    Autograd Function classes are normalized to their ``apply`` method.
    Autograd Functions cannot use ``fake_fn``; wrap the call in a plain
    function and register that wrapper when fake tracing behavior is required.

    Args:
        runtime_fn: Original operator callable whose identity is preserved in
            the traced graph.
        op_create_fn: Optional IR creation override.
        code: Optional runtime implementation source.
        emit_fn: Optional code emission override.
        input_gen_fn: Optional profiler input generator override.
        fake_fn: Optional tracing-only runtime replacement.
        fake_fn_on_cpu: Permit the replacement to execute on CPU inputs during CPU/offload tracing.
        fake_fn_cacheable: Permit trace-local reuse of immutable, metadata-only CPU fake outputs.
            Replacing or removing a fake clears its previous placement/cache options unless redeclared.

    Returns:
        The callable originally passed as ``runtime_fn``.
    """
    if not callable(runtime_fn):
        raise TypeError("Expected a runtime function")
    original_runtime_fn = runtime_fn
    if is_autograd_op(runtime_fn):
        runtime_fn = runtime_fn.apply
    if fake_fn is not no_change and fake_fn is not None and not callable(fake_fn):
        raise TypeError("Expected a fake function")
    if op_create_fn is not no_change and op_create_fn is not None and not callable(op_create_fn):
        raise TypeError("Expected an op creation function")
    if code is not no_change and code is not None and not isinstance(code, str):
        raise TypeError("Expected code to be a string")
    if emit_fn is not no_change and emit_fn is not None:
        accepts_emit_context(emit_fn)  # validate the signature
    if input_gen_fn is not no_change and input_gen_fn is not None and not callable(input_gen_fn):
        raise TypeError("Expected an input generator function")
    if fake_fn is not no_change and fake_fn is not None and is_autograd_apply(runtime_fn):
        raise ValueError("Autograd function cannot have fake runtime function. "
                         "Please wrap the autograd function and register the wrapper function instead.")

    name = getattr(runtime_fn, '__name__', None)
    if name and name.startswith('__') and name.endswith('__'):
        raise ValueError("Dunder operator entry points are not supported by update_op")
    signature = get_full_qualified_name(runtime_fn)
    signatures = (
        _get_torch_op_aliases(runtime_fn)
        if signature.startswith('torch.') and not is_autograd_apply(runtime_fn)
        else (signature,)
    )
    # Import locally because mapping imports this module to access CustomizedOps.
    from nnscaler.graph.parser.mapping import SignFx2Op
    is_tracer_leaf = _is_existing_tracer_leaf(runtime_fn, signatures)
    if not is_tracer_leaf and not any(SignFx2Op.exist(signature) for signature in signatures):
        raise KeyError(
            f"{signatures[0]} is neither an existing tracer leaf nor a registered operator. "
            "Please use register_op to register a new operator."
        )

    # we can't remove op_create_fn for custom ops.
    if (
        op_create_fn is None
        and not is_tracer_leaf
        and not any(signature in SignFx2Op.kOpMap for signature in signatures)
    ):
        raise ValueError(
            f"{signatures[0]} has no existing tracer leaf or system op creator to fall back to. "
            "A custom operator's op_create_fn cannot be deleted."
        )

    # Validate all aliases before modifying any registry. Replacing a fake
    # requires a fresh declaration of placement/purity for the new callable.
    fake_options = {}
    for alias in signatures:
        old = CustomizedOps.kOpFakeRuntime.get(alias)
        active = old if fake_fn is no_change else fake_fn
        unchanged = active is old
        on_cpu = ((unchanged and CustomizedOps.kOpFakeRuntimeCPU.get(alias, False))
                  if fake_fn_on_cpu is no_change else fake_fn_on_cpu)
        cacheable = ((unchanged and on_cpu and CustomizedOps.kOpFakeRuntimeCacheable.get(alias, False))
                     if fake_fn_cacheable is no_change else fake_fn_cacheable)
        _validate_fake_options(active, on_cpu, cacheable)
        fake_options[alias] = on_cpu, cacheable

    for alias in signatures:
        try:
            CustomizedOps.kOpRuntime[alias] = load_type(alias)
        except RuntimeError:
            CustomizedOps.kOpRuntime[alias] = runtime_fn

        if op_create_fn is not no_change:
            if op_create_fn is None:
                CustomizedOps.kOpMap.pop(alias, None)
            else:
                CustomizedOps.kOpMap[alias] = op_create_fn

        if code is not no_change:
            if code is None:
                CustomizedOps.kOpCodeDef.pop(alias, None)
            else:
                CustomizedOps.kOpCodeDef[alias] = code

        CustomizedOps.kOpFakeRuntimeCPU[alias], CustomizedOps.kOpFakeRuntimeCacheable[alias] = fake_options[alias]
        if fake_fn is not no_change:
            if fake_fn is None:
                CustomizedOps.kOpFakeRuntime.pop(alias, None)
            else:
                CustomizedOps.kOpFakeRuntime[alias] = fake_fn

        if emit_fn is not no_change:
            if emit_fn is None:
                CustomizedOps.kOpEmit.pop(alias, None)
            else:
                CustomizedOps.kOpEmit[alias] = emit_fn

        if input_gen_fn is not no_change:
            if input_gen_fn is None:
                CustomizedOps.kOpInputGen.pop(alias, None)
            else:
                CustomizedOps.kOpInputGen[alias] = input_gen_fn

    return original_runtime_fn
