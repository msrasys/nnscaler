#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""In-memory initialization of generated modules.

Deferred initialization records pure dispatched operations using meta tensors for
selective CPU/CUDA replay. Data-dependent tags and meta NotImplementedError trigger a
logged concrete execution during capture; tensor results are then discarded.
This supports scalar control flow but is not a general lazy tensor implementation:
mutations and aliasing operations still require explicit support.

Replay restores the captured default dtype. Supported random operations, including
generically recorded operators tagged as seeded nondeterministic, use independent
per-operation seeds rather than eager PyTorch's random-number stream. Meta execution
does not isolate RNG side effects. Custom-operator replay preserves Python, NumPy,
torch CPU and current-device CUDA RNG states; native random replay uses private
generators or scoped RNG on the replay device.
Existing real inputs are borrowed and must remain unchanged until
replay. ``torch.tensor`` literals allocate before dispatch, and concrete fallback
temporarily allocates real storage, so these allocations are not deferred.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
import inspect
import logging
import random
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Dict, Generator, Optional, Type

import numpy as np
import torch
from torch.utils._python_dispatch import (
    TorchDispatchMode, _get_current_dispatch_mode_stack, _pop_mode_temporarily,
)

from nnscaler.utils import get_member_by_name

if TYPE_CHECKING:
    from nnscaler.runtime.module import AttrMeta


_logger = logging.getLogger(__name__)


@contextmanager
def _default_dtype(dtype):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        yield
    finally:
        torch.set_default_dtype(previous)


@contextmanager
def preserve_rng_state():
    """Preserve Python, NumPy, torch CPU and current-device CUDA RNG states."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@contextmanager
def _initialization_rng(seed: Optional[int]):
    with preserve_rng_state() if seed is not None else nullcontext():
        if seed is not None:
            random.seed(seed)
            # Deferred node seeds are 63-bit; NumPy's legacy RNG accepts 32-bit seeds.
            np.random.seed(seed % (2 ** 32))
            # torch.manual_seed also changes other CUDA devices, outside the saved RNG scope.
            torch.random.default_generator.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        yield


def create_init_module(
    module_class: Type[torch.nn.Module],
    module_fn: Optional[Callable[[], torch.nn.Module]],
    module_dtype: Optional[torch.dtype],
    *,
    seed: Optional[int] = None,
) -> torch.nn.Module:
    """Construct a source module with scoped RNG, inheriting the caller's device context."""
    with _initialization_rng(seed):
        module = module_class() if module_fn is None else module_fn()
        if type(module) is not module_class:
            raise ValueError(f"module_fn should return a {module_class} instance.")
        if module_dtype is not None:
            module.to(dtype=module_dtype)
    return module


def create_shard_init_weights(
    module_class: Type[torch.nn.Module],
    attr_meta_map: Dict[str, "AttrMeta"],
    *,
    seed: int,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Run the hook and its lazy iteration with scoped RNG in the caller's device context."""
    initializer = getattr(module_class, '__shard__init__', None)
    if not callable(initializer):
        raise RuntimeError(
            "A shard initializer must define "
            "__shard__init__(attr_meta_map) as a staticmethod or classmethod."
        )
    with _initialization_rng(seed):
        values = initializer(attr_meta_map)
        if isinstance(values, dict):
            values = values.items()
        yield from values


def _get_init_source_groups(
    module: torch.nn.Module, attr_meta_map: Dict[str, "AttrMeta"],
) -> Dict[int, tuple[torch.Tensor, list[tuple[str, "AttrMeta"]]]]:
    # Source identity -> (source tensor, [(local attribute name, metadata), ...]).
    groups: Dict[int, tuple[torch.Tensor, list[tuple[str, "AttrMeta"]]]] = {}
    for attr, meta in attr_meta_map.items():
        source = get_member_by_name(module, meta.orig_name)
        if (
            not isinstance(source, torch.Tensor)
            or tuple(source.shape) != tuple(meta.shape)
            or source.dtype != meta.dtype
        ):
            raise RuntimeError(
                f"Invalid initialization tensor for {meta.orig_name}: "
                f"expected shape {meta.shape} and dtype {meta.dtype}."
            )
        if id(source) not in groups:
            groups[id(source)] = (source, [])
        groups[id(source)][1].append((attr, meta))
    return groups


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A63 [held] Shard replay of a deterministic constructor equals eager construction.
# - A451 [held] tied weights / same source object share one materialization and replicas are bitwise
#   equal
def capture_init_weights(
    attr_meta_map: Dict[str, "AttrMeta"],
    *,
    module_fn: Optional[Callable[[], torch.nn.Module]] = None,
    module: Optional[torch.nn.Module] = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Implement the __shard__init__ contract using captured construction.

    The bound factory supplies constructor arguments, dtype and initialization seed.
    Concrete fallback and captured tensor replay use the caller's device at capture time.
    A supplied instance is used as-is. Yield local views without value-division;
    ParallelModule copies each view before advancing and applies val_chunks.
    Consumers must release each view before requesting the next source tensor.
    """
    if not attr_meta_map:
        return
    capture = None
    if module is None:
        if module_fn is None:
            raise RuntimeError(
                "Independent initialization requires parallelize() with the original "
                "module class/module_fn, or an init_module instance."
            )
        # Resolve before dispatch can temporarily remove the default-device context.
        with DeferredInitialization(device=torch.empty(0).device) as capture:
            module = module_fn()
    with torch.no_grad():
        # Multiple local attributes can use one source; replay it once for all slices.
        for source, entries in _get_init_source_groups(module, attr_meta_map).values():
            value = source if capture is None else capture.materialize(source)
            for attr, meta in entries:
                yield attr, value[meta.slicers]
            del value


def _unsupported(reason):
    return RuntimeError(
        f"Deferred initialization failed: {reason}. Use other parameter initialization strategies for this constructor."
    )


def _layout(tensor):
    # Shape, stride and element offset are expressed in the view's dtype.
    return (tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset(), tensor.dtype)


def _restore_view(tensor, layout):
    shape, stride, offset, dtype = layout
    if tensor.dtype == dtype:
        return tensor.as_strided(shape, stride, offset)
    # Reinterpret bytes without converting values; view(dtype) alone requires compatible strides.
    return torch.empty(0, dtype=dtype, device=tensor.device).set_(
        tensor.untyped_storage(), offset, shape, stride)


def _byte_span(tensor):
    # Nonempty tensor's bounding interval (start byte, exclusive end byte).
    # This includes unused gaps between strided elements, not just occupied bytes.
    # Disjoint spans prove no overlap; intersecting spans only indicate possible
    # overlap, so the caller may conservatively reject actually disjoint views.
    start = tensor.storage_offset()
    end = start + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())) + 1
    return start * tensor.element_size(), end * tensor.element_size()


def _map(value, transform):
    if isinstance(value, (tuple, list)):
        return type(value)(_map(item, transform) for item in value)
    if isinstance(value, dict):
        return {key: _map(item, transform) for key, item in value.items()}
    return transform(value)


# An alternative is to route patched Python functions through torch.library
# operators, letting the dispatcher handle mode chaining. For example:
#     lib = torch.library.Library("deferred_python_initializer", "DEF")
#     lib.define(...)
#     lib.impl(...)
# Capture could store the original callable and replay metadata so registrations
# can be removed on exit.
@dataclass(eq=False)
class PyFunction:
    """A Python callable using the same schema, tags and operation names as dispatch.

    Registered writes/views extend DeferredInitialization's routing.
    Writes preserve metadata and return their first argument; pure functions
    return fresh tensors. Use ``call_with_normalized_args`` at the constructor entry.
    """

    func: Callable[..., Any]
    schema: str
    tags: tuple = ()
    _schema: torch.FunctionSchema = field(init=False, repr=False)
    signature: inspect.Signature = field(init=False, repr=False)

    def __post_init__(self):
        self._schema = torch._C.parse_schema(self.schema)
        try:
            self.signature = inspect.signature(self.func)
        except ValueError:
            # Builtins such as Tensor.tolist expose no Python signature.
            self.signature = inspect.Signature([
                inspect.Parameter(
                    arg.name,
                    inspect.Parameter.KEYWORD_ONLY if arg.kwarg_only else inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    default=arg.default_value if arg.has_default_value() else inspect.Parameter.empty,
                )
                for arg in self._schema.arguments
            ])

    def as_function(self):
        # A plain function binds self when installed on Tensor, unlike a bound PyFunction method.
        def call(*args, **kwargs):
            return self.call_with_normalized_args(*args, **kwargs)
        return call

    def __call__(self, *args, **kwargs):
        # Like dispatcher redispatch, each handler runs with only the lower modes
        # active. Calling func(...) forwards this same PyFunction to the next mode.
        if _get_current_dispatch_mode_stack():
            with _pop_mode_temporarily() as mode:
                return mode.__torch_dispatch__(self, (), args, kwargs)
        # In-place Python initializers need no meta execution, only the write recipe.
        if args and isinstance(args[0], torch.Tensor) and args[0].is_meta:
            # Schema alias_info describes storage aliasing: Tensor(a) shares alias
            # set "a"; Tensor(a!) also marks a write (is_write). Without an alias
            # annotation, alias_info is None. Aliasing alone does not imply mutation.
            # TODO: this may not right for all functions.
            #       we should check its correctness for each specific function.
            alias = self._schema.arguments[0].alias_info
            if alias is not None and alias.is_write:
                return args[0]
        return self.func(*args, **kwargs)

    def call_with_normalized_args(self, *args, **kwargs):
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        # Keep replay-controlled arguments out of the positional recipe.
        options = {name: bound.arguments.pop(name) for name in ("generator", "device")
                   if name in bound.arguments}
        return self(*bound.args, **bound.kwargs, **options)


@dataclass(eq=False)
class _Node:
    # Meta-only layout template; None for a shared structured/scalar result.
    tensor: Optional[torch.Tensor]
    # Captured operator or PyFunction; None for projection nodes.
    func: Any
    # Positional arguments with tensor dependencies snapshotted; excludes the write destination.
    args: Any
    # Snapshotted keyword arguments; generators are replaced during replay using seed.
    kwargs: Any
    # Per-operation random seed; None when no seeded replay is needed.
    seed: Optional[int] = None
    # Old storage version copied into a fresh buffer before this write.
    # None for full overwrites that do not need the old contents, and for non-write nodes.
    previous: Optional["_Node"] = None
    # Write destination layout (shape, stride, storage_offset) within that fresh buffer.
    # A non-None value identifies a write node.
    target: Any = None
    # Capture-time default dtype, temporarily restored when executing the operator.
    default_dtype: torch.dtype = field(default_factory=torch.get_default_dtype)
    # Shared producer for a projection node; its result is indexed, not copied or modified.
    operation: Optional["_Node"] = None
    # Index/key path from operation's structured result to this tensor; otherwise empty.
    projection: tuple = ()


@dataclass
class _Storage:
    tensor: torch.Tensor
    # Latest allocation or write to this storage.
    node: _Node


@dataclass
class _Read:
    node: _Node
    layout: tuple[tuple[int, ...], tuple[int, ...], int, torch.dtype]  # (shape, stride, storage_offset, dtype)


@dataclass
class _External:
    # External tensors are those created outside the capture context
    # They are not managed by the deferred initialization system and are assumed to be fully initialized.
    # And during capture, they must not be modified.
    tensor: torch.Tensor
    version: int


class DeferredInitialization(TorchDispatchMode):
    """Capture a model factory, then materialize individual tensors on CPU or CUDA.

    Example::

        with DeferredInitialization() as capture:
            model = factory()
        weight = capture.materialize(model.weight)

    Pure dispatched operators normally produce meta tensors and dependency
    recipes, including projections of shared multi-output operations. When an
    operator lacks meta support or needs data, capture replays its dependencies
    on the configured device to determine output metadata. Tensor results return to the capture
    graph as meta tensors; scalar results can drive constructor control flow.
    Fallback therefore trades capture-time memory for broader constructor support.

    Each materialization evaluates only reachable dependencies with an ephemeral
    cache. Copied weights may require replaying their sources. Fallback operations
    are replayed like ordinary operations, without retaining concrete results
    between calls. Recipes capture the default dtype and random
    seeds; random values are repeatable but need not match eager initialization.

    Empty allocations are replayed without initializing their values, like eager
    PyTorch. Supported writes require a provably non-overlapping destination view; these include
    scalar/tensor arithmetic, ``erfinv_`` and ``clamp_``. Tensor arithmetic operands
    may alias the target only with the same dtype/layout or disjoint byte spans.
    External writes, ``out=``, other mutations, unsupported aliasing
    operators and overlapping allocation layouts are rejected. Capture is single-use,
    and public ``materialize`` calls must occur after leaving the context.
    Only initialization inside the context is replayed; later value mutations of
    captured meta tensors are ignored. Do not change their metadata afterwards.
    Constructors must be valid under eager PyTorch; capture/replay does not
    reproduce every native input-validation error.
    """

    # Remaining unsupported operations:
    # - masked_scatter_, addmm_, addmv_, baddbmm_: eager can accept source/target
    #   overlap, but replay separates their storage and can change the result.
    # - _conj, _neg_view: layouts do not retain conjugate/negative view bits.
    # - _foreach_*_ and rrelu_with_noise_ (training rrelu_): replay tracks only one
    #   write target, not a tensor list or the separately mutated noise tensor.
    # - out= (including ldexp_'s mul.out): output buffers need explicit tracking;
    #   these overloads are rejected before name-based dispatch.
    # - Sparse/nested/MKLDNN/named tensors need additional layout or meta support.
    # - Sobol state mutators and _reshape_from_tensor need concrete state/shape
    #   data; the pure-op fallback does not cover the write/view paths.
    _views = {
        "detach", "alias", "view", "_unsafe_view", "transpose", "transpose_", "t", "t_", "permute",
        "slice", "select", "unsqueeze", "unsqueeze_", "squeeze", "squeeze_",
        "expand", "unbind", "split", "split_with_sizes", "diagonal", "unfold", "as_strided", "as_strided_",
        "view_as_real", "view_as_complex", "_reshape_alias", "unsafe_split",
        "unsafe_split_with_sizes", "slice_inverse", "resize_", "resize_as_", "set_",
    }
    # Indexed writes also need the previous value, even for a full target view:
    # indices may leave some elements untouched.
    _arithmetic_writes = {
        "__ilshift__", "__irshift__", "_add_relu_", "_index_put_impl_", "add_", "addbmm_", "addcdiv_",
        "addcmul_", "addr_", "atan2_", "bitwise_and_", "bitwise_left_shift_",
        "bitwise_or_", "bitwise_right_shift_", "bitwise_xor_", "copysign_", "div_",
        "embedding_renorm_", "eq_", "floor_divide_", "fmod_", "gcd_", "ge_", "gt_",
        "heaviside_", "hypot_", "igamma_", "igammac_", "index_add_", "index_copy_",
        "index_fill_", "index_put_", "index_reduce_", "lcm_", "le_", "lerp_",
        "logical_and_", "logical_or_", "logical_xor_", "lt_", "masked_fill_",
        "mul_", "ne_", "nextafter_", "pow_", "put_", "remainder_",
        "scatter_", "scatter_add_", "scatter_reduce_", "sub_", "xlogy_",
    }
    _unary_writes = {
        "abs_", "acos_", "acosh_", "asin_", "asinh_", "atan_", "atanh_",
        "bitwise_not_", "ceil_", "celu_", "clamp_", "clamp_max_", "clamp_min_",
        "conj_physical_", "cos_", "cosh_", "cumprod_", "cumsum_", "deg2rad_",
        "digamma_", "elu_", "erf_", "erfc_", "erfinv_", "exp_", "exp2_", "expm1_",
        "floor_", "frac_", "gelu_", "hardsigmoid_", "hardswish_", "hardtanh_",
        "i0_", "leaky_relu_", "lgamma_", "log_", "log10_", "log1p_", "log2_",
        "logical_not_", "logit_", "mish_", "mvlgamma_", "nan_to_num_", "neg_",
        "polygamma_", "rad2deg_", "reciprocal_", "relu_", "renorm_", "round_",
        "rsqrt_", "sgn_", "sigmoid_", "sign_", "silu_", "sin_", "sinc_", "sinh_",
        "sqrt_", "tan_", "tanh_", "threshold_", "tril_", "triu_", "trunc_",
    }
    _random_writes = {
        "uniform_", "normal_", "random_", "bernoulli_", "exponential_",
        "geometric_", "log_normal_", "cauchy_",
    }
    _sampling = {"normal", "bernoulli", "poisson", "multinomial"}
    _random_factories = {"rand", "randn", "randint", "randperm"}
    _random_like = {"rand_like", "randn_like", "randint_like"}
    _writes = {
        "fill_", "zero_", "copy_", "_fill_mem_eff_dropout_mask_",
    } | _arithmetic_writes | _random_writes | _unary_writes
    _random = _random_factories | _random_like | _random_writes | _sampling

    def __init__(self, device: str | torch.device = "cpu"):
        super().__init__()
        device = torch.device(device)
        if device.type not in ("cpu", "cuda"):
            raise _unsupported(f"replay device must be CPU or CUDA, got {device}")
        # Pin unindexed CUDA so fallback and materialization cannot follow different current devices.
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self._device = device
        # Maps untyped storage pointers to storage metadata.
        # only track tensors created within the capture context
        # external tensors are not tracked
        self._storages: dict[int, _Storage] = {}
        self._calls = 0  # Dispatch count used to derive distinct per-operation random seeds.
        self._used = False  # Permanently set on first entry to prevent capture-context reuse.
        self._active = False  # True inside capture, when materialization is forbidden.

    def __enter__(self):
        if self._used:
            raise _unsupported("a capture context cannot be reused")
        self._used = True
        with ExitStack() as patches:
            for (module, name), (schema, tags, should_patch) in _PYTHON_FUNCTION_PATCHES.items():
                if should_patch():
                    original = getattr(module, name)
                    patches.callback(setattr, module, name, original)
                    setattr(module, name, PyFunction(original, schema, tags).as_function())
            self._patches = patches.pop_all()
        try:
            result = super().__enter__()
        except BaseException:
            self._patches.close()
            raise
        self._active = True
        return result

    def __exit__(self, *args):
        self._active = False
        try:
            return super().__exit__(*args)
        finally:
            self._patches.close()

    def _storage(self, tensor: torch.Tensor):
        if tensor.layout != torch.strided:
            raise _unsupported("only strided tensors are supported")
        return self._storages.get(tensor.untyped_storage())

    def _snapshot(self, value):
        """
        Three types of values:
        1. _Read: Internal tensors created within the capture context
        2. _External: External tensors not created within the capture context
        3. Other Python values (ints, floats, tuples, etc.)
        """
        if not isinstance(value, torch.Tensor):
            return value

        # internal tensors are those created within the capture context. They are tracked by their storage.
        storage = self._storage(value)
        if storage is not None:
            return _Read(storage.node, _layout(value))

        # external tensors are those not created within the capture context. They are tracked
        # by their version to detect modifications after capture.
        if value.is_meta:
            raise _unsupported("an untracked meta tensor has no initialization recipe")
        try:
            return _External(value, value._version)
        except RuntimeError as exc:
            raise _unsupported("external inference tensors cannot be version checked") from exc

    def _register(self, tensor, node):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_meta:
            raise _unsupported("an operation did not produce a meta tensor")
        # Checks whether distinct elements of this tensor share a storage location:
        # 0 = no overlap, 1 = overlap, 2 = too hard to determine (not proof of overlap).
        # Conservatively reject both overlapping and indeterminate allocation layouts.
        if torch._debug_has_internal_overlap(tensor) != 0:
            raise _unsupported("allocations with overlapping or non-dense strides")
        # Share storage, but keep the allocation layout independent of in-place view metadata.
        self._storages[tensor.untyped_storage()] = _Storage(tensor.detach(), node)
        return tensor

    def __torch_dispatch__(self, func: torch._ops.OpOverload | PyFunction, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        # Schema names are "namespace::operator" (e.g. "aten::add"), without the overload suffix;
        # overload_name is an operator-specific string, not an enum or a fixed set:
        # "" is the unnamed overload (exposed as .default by torch.ops);
        # add's "Tensor"/"Scalar" select a tensor/scalar second operand;
        # add's "out"/"Scalar_out" write into the supplied out tensor;
        # empty's "memory_format" selects the signature accepting memory_format.
        name = func._schema.name.split("::")[-1]
        self._calls += 1
        # out= writes into existing storage outside the supported _write path.
        # Schema flags also cover Scalar_out and outputs named min/max or values/indices.
        if any(arg.is_out for arg in func._schema.arguments):
            raise _unsupported(f"out= overload {func}")

        if name in self._views:
            return self._view(func, args, kwargs)
        if name in self._writes:
            return self._write(func, name, args, kwargs)
        if name == "lift_fresh":
            # Literals already own real storage before dispatch; borrow it and
            # use the ordinary clone recipe for independent materializations.
            return self._op(torch.ops.aten.clone.default, "clone", args, kwargs)

        return self._op(func, name, args, kwargs)

    def _view(self, func, args, kwargs):
        # Views normally share a producer's recipe; storage growth needs a new version.
        storage = self._storage(args[0])
        if storage is None and args[0].is_meta:
            raise _unsupported(f"view of an untracked meta tensor in {func}")
        if storage is None and func._schema.is_mutable:
            raise _unsupported(f"mutation of external data in {func}")
        if func._schema.name == "aten::set_" and len(args) > 1:
            # make sure set_ only operates on captured storage
            source = args[1]
            # source can be a tensor or a storage
            source_storage = source.untyped_storage() if isinstance(source, torch.Tensor) else source
            if source_storage not in self._storages:
                raise _unsupported("set_ source must have captured storage")
        # Captured tensors only change meta state here; replay restores their resulting layouts.
        result = func(*args, **kwargs)
        views = result if isinstance(result, (tuple, list)) else (result,)
        for view in views:
            if view.untyped_storage() is not args[0].untyped_storage():
                raise _unsupported(f"view {func} unexpectedly allocated new storage")
        if func._schema.is_mutable:
            # set_(source) may now refer to a different, already captured storage.
            # even the storage size is changed (data_ptr is changed)
            # storage as a key in self._storages is still the same,
            # even if its size changes.
            storage = self._storage(result)
            if storage is None:
                # untracked storage is only allowed for empty set_() calls (empty storage)
                if func._schema.name != "aten::set_" or len(args) != 1 or result.numel():
                    raise _unsupported(f"view {func} produced untracked storage")
                # set_() starts an independent empty recipe; aliases keep the old storage.
                node = _Node(result, torch.ops.aten.empty.memory_format, ([0],), {"dtype": result.dtype})
                self._register(result, node)
            else:
                # The fixed template describes recorded capacity, not the resized view's size.
                # Shrinking within that capacity keeps the old recipe and its hidden tail.
                old_size = storage.tensor.numel() * storage.tensor.element_size()
                new_size = result.untyped_storage().nbytes()

                if new_size > old_size:
                    # Copy physical bytes, preserving aliases across dtypes and layouts.
                    # The new tail remains uninitialized. Layout: (shape, stride, offset, dtype).
                    prefix = ((old_size,), (1,), 0, torch.uint8)
                    template = torch.empty(new_size, dtype=torch.uint8, device="meta")
                    previous = _Read(storage.node, prefix)
                    # Pass the old prefix as a copy_ operand, leaving node.previous unset:
                    # its full-tensor copy would fail when allocation shapes differ.
                    # Live aliases advance to this version; old _Read snapshots stay unchanged.
                    storage.node = _Node(template, torch.ops.aten.copy_.default, (previous,), {}, target=prefix)
                    storage.tensor = template
                # Otherwise, the new size fits within the old capacity;
                # it reuse the existing storage without allocating new memory.
                # no action needed.
        return result

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A472 [held] Backend-selecting composites (sdpa, conv, batch_norm, max_pool1d, cdist)
    #   decompose the same way with grad on/off on meta tensors.
    def _op(self, func, name, args, kwargs):
        """Capture factories, copies and other pure operations using meta execution.

        Single tensors use a direct recipe, just like factory allocations.
        Structured outputs project a shared recipe; missing-meta/data-dependent
        kernels execute temporarily to determine output metadata and scalar values.
        """
        # Alias annotations describe storage sharing; is_write marks mutation.
        # Mutation should be handled explicitly in `self._write`
        # Reject remaining writes here rather than record them as pure operations.
        if any(arg.alias_info is not None and arg.alias_info.is_write
               for arg in func._schema.arguments):
            raise _unsupported(f"unsupported mutation {func}")

        # Alias-returning operators (like view/slice) should be handled in `self._view`.
        # note x.to(x.dtype) will be intercepted in higher level
        # and will not go to `__torch_dispatch__`
        if any(ret.alias_info is not None for ret in func._schema.returns):
            raise _unsupported(f"unsupported aliasing operation {func}")

        # Handle generator arguments by moving them to kwargs and truncating args.
        # because some functions accept the generator as a positional argument (like poisson),
        # we move it to kwargs to standardize handling.
        for index, arg in enumerate(func._schema.arguments):
            if arg.name == "generator" and index < len(args):
                kwargs.update((schema.name, value) for schema, value in
                              zip(func._schema.arguments[index:], args[index:]))
                args = args[:index]
                break

        random_op = torch.Tag.nondeterministic_seeded in func.tags
        seed = self._seed(name, kwargs, random_op=random_op)
        recipe_args = _map(args, self._snapshot)
        recipe_kwargs = _map(kwargs, self._snapshot)
        recipe_kwargs.pop("generator", None)
        node = _Node(None, func, recipe_args, recipe_kwargs, seed)

        meta_kwargs = _map(kwargs, self._to_meta)
        if "generator" in meta_kwargs:
            meta_kwargs["generator"] = None
        if any(arg.name == "device" for arg in func._schema.arguments):
            meta_kwargs["device"] = torch.device("meta")
        meta_args = _map(args, self._to_meta)

        reason = None
        if any(tag in func.tags for tag in (
            torch.Tag.data_dependent_output,   # .item
            torch.Tag.dynamic_output_shape,    # .nonzero/unique_dim
        )):
            reason = "operator output requires concrete data"
        else:
            try:
                if name == "randint_like" and isinstance(args[1], torch.Tensor):
                    # PyTorch 2.10's Tensor overload loses strides on meta.
                    # Match eager/replay layout without reading the bound.
                    meta_kwargs.pop("generator", None)
                    result = torch.empty_like(meta_args[0], **meta_kwargs)
                else:
                    result = func(*meta_args, **meta_kwargs)
            except NotImplementedError as exc:
                reason = str(exc)

        if reason is not None:
            _logger.warning("Deferred initialization concrete fallback for %s: %s", func, reason)
            result = _map(self._replay(node), self._to_meta)

        if isinstance(result, torch.Tensor):
            node.tensor = result
            return self._register(result, node)

        def register(value, path=()):
            if isinstance(value, (tuple, list)):
                return type(value)(register(item, path + (index,))
                                   for index, item in enumerate(value))
            if isinstance(value, dict):
                return {key: register(item, path + (key,)) for key, item in value.items()}
            if isinstance(value, torch.Tensor):
                projection = _Node(value, None, (), {}, operation=node, projection=path)
                return self._register(value, projection)
            return value

        return register(result)

    def _to_meta(self, value):
        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided:
                raise _unsupported("only strided inputs are supported")
            if value.is_meta:
                return value
            return torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device="meta")
        return value

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A450 [held] per-op seeds depend only on initial seed and dispatch index, so the stream does
    #   not depend on which tensors a rank replays
    # - A463 [violated] The ATen dispatch sequence of a constructor is the same in the compile-time
    #   capture (grad on) and the runtime capture (no_grad), so _calls-based seeds match.
    # - A471 [violated] The compile capture and the runtime capture dispatch the same op sequence
    #   for the same constructor, so per-op seeds (initial_seed + _calls*K) agree.
    def _seed(self, name, kwargs, *, random_op=False):
        if name not in self._random and not random_op:
            return None
        generator = kwargs.get("generator")
        initial = torch.initial_seed() if generator is None else generator.initial_seed()
        return (initial + self._calls * 0x9E3779B97F4A7C15) % (2 ** 63)

    def _write(self, func, name, args, kwargs):
        tensor = args[0]
        storage = self._storage(tensor)
        if storage is None:
            raise _unsupported(f"mutation of external data in {func}")

        # Check for potentially overlapping mutations in non-contiguous tensors.
        # for example, if two elements share the same memory location due to non-contiguous layout,
        # it could lead to overlapping mutations.
        # the following check ensures that no two elements in the tensor share the same memory location.
        # (but this is a conservative check and may reject some valid layouts)
        if tensor.numel() and not tensor.is_contiguous():
            # Largest element offset reached by dimensions already checked.
            max_offset = 0
            # Process (stride, size) dimensions from smallest stride to largest.
            for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
                if size <= 1:
                    continue
                # The next copy must start beyond the current copy's last element.
                # Otherwise their bounding intervals overlap; conservatively reject.
                if stride <= max_offset:
                    raise _unsupported(f"potentially overlapping mutation in {func}")
                max_offset += (size - 1) * stride

        # the following check ensures that arithmetic and unary writes do not overlap with tensors in the args[1:].
        # (but this is a conservative check and may reject some valid layouts)
        if name in self._arithmetic_writes | self._unary_writes and tensor.numel():
            start, end = _byte_span(tensor)
            for value in (*args[1:], *kwargs.values()):
                if not isinstance(value, torch.Tensor) or not value.numel() or self._storage(value) is not storage:
                    continue
                if value.dtype == tensor.dtype and _layout(value) == _layout(tensor):
                    continue
                other_start, other_end = _byte_span(value)
                # Replay writes a fresh buffer but reads old nodes, removing physical
                # aliasing. Reject possible cross-element overlap before it is lost.
                if start < other_end and other_start < end:
                    raise _unsupported(f"overlapping tensor operand in {func}")

        full = _layout(tensor) == _layout(storage.tensor)
        needs_previous = not full or name in self._arithmetic_writes | self._unary_writes

        # capture the arguments and keyword arguments for the node
        # so we can later replay the operation with the exact same arguments and keyword arguments.
        recipe_args = _map(args[1:], self._snapshot)
        recipe_kwargs = _map(kwargs, self._snapshot)
        seed = self._seed(name, kwargs)
        # remove the generator from the captured keyword arguments
        # replay replaces it with a private generator using node.seed.
        recipe_kwargs.pop("generator", None)
        node = _Node(storage.tensor, func, recipe_args, recipe_kwargs, seed,
                     storage.node if needs_previous else None, _layout(tensor))

        # result is fake
        # so we replace the generator with None to avoid affecting the actual RNG state.
        meta_kwargs = dict(kwargs)
        if "generator" in meta_kwargs:
            meta_kwargs["generator"] = None
        result = func(*args, **meta_kwargs)
        storage.node = node

        return result

    def materialize(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Replay just ``tensor`` and its dependencies on the device chosen at construction.
        Capture-time concrete fallback uses the same device. CPU and CUDA random samples
        may differ; data-dependent constructor decisions are not reevaluated as branches.

        The captured recipes form a DAG, not just a chain of writes:

        - ``_Node`` directly records a factory, copy, write or single-output pure
          operator with its arguments, capture-time default dtype and random seed.
          Structured outputs instead project one shared recipe node through
          ``operation``/``projection``; that shared node has no tensor template.
          Concrete fallback uses the same recipes and is re-executed as needed.
        - ``_Read`` entries in recipe args/kwargs reference a specific producer
          node and a view layout (shape, stride, storage offset, dtype).
        - Empty allocations are ordinary nodes. All tensor arguments reference
          their original producers, even when an operator only needs their layout.
        - A mutation node's ``previous`` references the destination's old value
          when needed; ``target`` identifies the view to modify. Full overwrites
          can omit ``previous``.
        - ``_External`` inputs borrow real tensors and record their versions;
          they are data sources rather than replayable producer nodes.
        - Each ``_Storage.node`` points to that storage's latest captured value.
          Earlier reads keep their original node references across later writes.

        For example, ``x = ones(4); y = full((2,), 7); x[1:3].copy_(y)``
        produces these dependency edges::

            N1: ones(4) -------- previous -----+
                                              +--> N3: copy_ into x[1:3]
            N2: full((2,), 7) -- args[0]._Read -+

        After capture ends, snapshot the requested tensor and recursively resolve
        only its reachable dependencies. ``resolve`` reconstructs storage views
        in their recorded dtype and validates external versions before moving external
        inputs to the replay device. ``execute`` resolves operator arguments, creates a private
        generator or scoped RNG state on that device from the saved seed when present,
        and executes the operator under its captured default dtype.
        Mutation nodes allocate a new buffer, copy ``previous`` if required, then
        write through the target view; this leaves older node values unchanged.

        A per-call cache evaluates each shared node at most once. Replay runs
        under ``no_grad`` and clears the cache even on failure; separate calls
        recompute dependencies, including fallback operations.
        Selection is by node, not individual elements:
        requesting a small view may still materialize its full producer. No final
        clone is added, so returned views may retain larger storage and external
        inputs already on the replay device may share storage with the result. The original meta tensor is
        not replaced or populated.
        """
        if self._active:
            raise _unsupported("materialize must be called after leaving capture")
        value = self._snapshot(tensor)
        return self._replay(value)

    def _replay(self, value):
        # Dispatch temporarily removes this mode while invoking its handler;
        # fallback can replay here without disabling other observers/modes.
        cache = {}
        device = self._device

        def resolve(item: _Read | _External | Any):
            if isinstance(item, _Read):
                return _restore_view(evaluate(item.node), item.layout)
            if isinstance(item, _External):
                if item.tensor._version != item.version:
                    raise _unsupported("external tensor data changed after capture")
                return item.tensor.detach().to(device=device)
            if isinstance(item, _Node):
                return evaluate(item)
            return item

        def evaluate(node: _Node):
            if node in cache:
                return cache[node]
            if node.operation is not None:  # virtual node for a projected result
                result = evaluate(node.operation)
                for index in node.projection:
                    result = result[index]
            elif node.target is not None:  # inplace write node
                # allocate a full tensor for the inplace write (target is the location being written to)
                result = torch.empty_strided(node.tensor.shape, node.tensor.stride(),
                                             dtype=node.tensor.dtype, device=device)
                if node.previous is not None:
                    result.copy_(evaluate(node.previous))
                # inplace write to result
                execute(node, _restore_view(result, node.target))
            else:  # normal node
                result = execute(node)
            cache[node] = result
            return result

        def execute(node: _Node, target: Optional[torch.Tensor] = None):
            args = _map(node.args, resolve)
            kwargs = _map(node.kwargs, resolve)
            func = node.func
            name = func._schema.name.split("::")[-1]
            custom = not func._schema.name.startswith("aten::")
            accepts_generator = any(arg.name == "generator" for arg in func._schema.arguments)
            if node.seed is not None and (accepts_generator or name in self._random_factories):
                kwargs["generator"] = torch.Generator(device=device).manual_seed(node.seed)
            if target is not None:
                args = (target, *args)
            elif any(arg.name == "device" for arg in func._schema.arguments):
                kwargs["device"] = device

            # ATen uses private generators or the device RNG scope below. Custom
            # kernels may also use Python/NumPy/CUDA RNG. Avoid allocating RNG
            # snapshots for native deterministic operations and private generators.
            with _default_dtype(node.default_dtype), (
                (_initialization_rng(node.seed) if node.seed is not None else preserve_rng_state())
                if custom else nullcontext()
            ):
                if name in self._random_like:
                    # Use the Python API's overload selection, including tensor
                    # bounds, but support older *_like APIs without generators.
                    kwargs.pop("generator", None)
                    func = getattr(torch, name)
                elif name in self._random_factories:
                    func = getattr(torch, name)
                if not custom and node.seed is not None and (
                    name in self._random_like or "generator" not in kwargs
                ):
                    # use global RNG if the operation does not accept a generator
                    with torch.random.fork_rng(
                        devices=[torch.cuda.current_device()] if device.type == "cuda" else [],
                    ):
                        if device.type == "cuda":
                            torch.cuda.manual_seed(node.seed)
                        else:
                            torch.random.default_generator.manual_seed(node.seed)
                        return func(*args, **kwargs)
                return func(*args, **kwargs)

        try:
            with torch.no_grad(), (
                torch.cuda.device(device) if device.type == "cuda" else nullcontext()
            ):
                return resolve(value)
        except Exception as exc:
            raise _unsupported(f"replay failed: {exc}") from exc
        finally:
            cache.clear()


# Key: (module or class owning the function, attribute name).
# Value: (operator schema, dispatch tags, predicate evaluated on entry to enable the patch).
# Registered writes must fully initialize the destination view, preserving its metadata.
_PYTHON_FUNCTION_PATCHES: dict[
    tuple[ModuleType | type, str], tuple[str, tuple[torch.Tag, ...], Callable[[], bool]]
] = {
    # Tensor.tolist bypasses ATen scalar dispatch, unlike Tensor.item.
    (torch.Tensor, "tolist"): (
        "python::tolist(Tensor self) -> Any",
        (torch.Tag.data_dependent_output,),
        lambda: True,
    ),
    # PyTorch 2.12+ skips meta initialization before dispatch. Patch the helper
    # so existing aliases of the public initializer also capture the whole call.
    (torch.nn.init, "_no_grad_trunc_normal_"): (
        "python::trunc_normal_(Tensor(a!) tensor, float mean, float std, float a, float b, "
        "Generator? generator=None) -> Tensor(a!)",
        (torch.Tag.nondeterministic_seeded,),
        lambda: torch.__version__ >= (2, 12),
    ),
    (torch.nn.init, "eye_"): (
        "python::eye_(Tensor(a!) tensor) -> Tensor(a!)",
        (),
        lambda: True,
    ),
    # PyTorch 2.0-2.1 lacks generator arguments; replay must use the scoped RNG
    # without passing that keyword. PyTorch 2.2+ accepts a private generator.
    (torch.nn.init, "orthogonal_"): (
        "python::orthogonal_(Tensor(a!) tensor, float gain=1"
        + (", Generator? generator=None" if torch.__version__ >= (2, 2) else "")
        + ") -> Tensor(a!)",
        (torch.Tag.nondeterministic_seeded,),
        lambda: True,
    ),
    (torch.nn.init, "sparse_"): (
        "python::sparse_(Tensor(a!) tensor, float sparsity, float std=0.01"
        + (", Generator? generator=None" if torch.__version__ >= (2, 2) else "")
        + ") -> Tensor(a!)",
        (torch.Tag.nondeterministic_seeded,),
        lambda: True,
    ),
}

# Classify enabled names once; predicates are checked again on context entry.
for _schema_text, _tags, _should_patch in _PYTHON_FUNCTION_PATCHES.values():
    if not _should_patch():
        continue
    _schema = torch._C.parse_schema(_schema_text)
    _name = _schema.name.split("::")[-1]
    _alias = _schema.arguments[0].alias_info if _schema.arguments else None
    if _alias is not None and _alias.is_write:
        DeferredInitialization._writes.add(_name)
    elif any(ret.alias_info is not None for ret in _schema.returns):
        DeferredInitialization._views.add(_name)
    if torch.Tag.nondeterministic_seeded in _tags:
        DeferredInitialization._random.add(_name)
