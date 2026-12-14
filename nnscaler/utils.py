#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import builtins
import copy
import importlib
import bisect
from contextlib import contextmanager
from functools import wraps, cache
from typing import (
    Generator, Optional, Tuple, Callable, Dict, List, Set, Any,
    Iterable, Type, TypedDict, Union, Protocol, ClassVar, cast, TypeVar
)
import logging
from pathlib import Path
import sys
from collections import defaultdict, OrderedDict
from dataclasses import dataclass, field
import inspect
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
import itertools
import numpy as np

import nnscaler
from nnscaler.flags import RuntimeFlag, CompileFlag

import torch


_logger = logging.getLogger(__name__)


@contextmanager
def recursion_limit(limit: int, *, increase_only: bool = False) -> Generator[None, None, None]:
    """Temporarily set the Python recursion limit.

    When ``increase_only`` is true, do nothing if ``limit`` does not exceed the
    current recursion limit.
    """
    previous_limit = sys.getrecursionlimit()
    if increase_only and limit <= previous_limit:
        yield
        return
    try:
        sys.setrecursionlimit(limit)
        yield
    finally:
        sys.setrecursionlimit(previous_limit)


def print_each_rank(msg: str, rank_only: Optional[int] = None, logger: Optional[logging.Logger] = None):
    """Logging the message.

    Args:
        msg (str): message to be logged.
        rank_only (int, optional):
            the rank to be logged. Defaults to None, which means all ranks.
        logger (logging.Logger, optional):
            the logger to use. Defaults to print.

    Returns:
        None
    """
    logger_fn = print if logger is None else logger.info
    if CompileFlag.dev_mode:
        logger_fn(msg)
        return

    myrank = torch.distributed.get_rank()
    for rank in range(torch.distributed.get_world_size()):
        if rank_only is None:
            if myrank == rank:
                logger_fn('rank [{}]: {}'.format(rank, msg))
        else:
            if myrank == rank_only and rank_only == rank:
                logger_fn('rank [{}]: {}'.format(rank, msg))
        torch.distributed.barrier()


def _load_module_attr(filename: str, name: str):
    # TODO: use `importlib.import_module` instead
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module  # so you can find the loaded module in sys.modules
    return module


def load_model(filename: Optional[str] = None, load_content: bool = True, fullmodel_filename: Optional[str] = None):
    filename = f'gencode{nnscaler.runtime.device.DeviceGroup().rank}.py' if filename is None else filename
    module = _load_module_attr(filename, Path(filename).stem)
    loaded_module: nnscaler.runtime.module.CubeModule = module.GenModel().cuda()
    non_persistent_buffers = loaded_module.get_non_persistent_buffers()
    if non_persistent_buffers:
        names = [name for name, _ in non_persistent_buffers.items()]
        _logger.warning(f'Detected non-persistent buffers: {names}, will load content, make sure fullmodel.pt.* are available and consistent.')
        if not load_content:
            load_content = True
    # load parameter content
    if load_content:
        _logger.info("loading parameter content...")
        if not fullmodel_filename:
            fullmodel_filename = str(Path(filename).with_name('fullmodel.pt'))
        loaded_module.load_attr_content(fullmodel_filename)
    # initialize reducer
    for reducer in loaded_module.reducers:
        reducer.build_buckets()
    return loaded_module


def load_default_schedule(filename: Optional[str] = None):
    filename = f'gencode{nnscaler.runtime.device.DeviceGroup().rank}.py' if filename is None else filename
    module = _load_module_attr(filename, Path(filename).stem)
    return module._train_step


def load_eval_schedule(filename: Optional[str] = None):
    filename = f'gencode{nnscaler.runtime.device.DeviceGroup().rank}.py' if filename is None else filename
    module = _load_module_attr(filename, Path(filename).stem)
    return module._infer_step


def get_member_by_name(model: torch.nn.Module, name: str) -> Any:
    """
    Get the member of the model by its full name.
    if name is empty, return the model itself.
    """
    if not name:
        return model
    sliced_names = name.split(".")
    model_attr = model
    for sliced_name in sliced_names:
        model_attr = getattr(model_attr, sliced_name)
    return model_attr


def set_member_by_name(model: Any, name: str, value: Any) -> None:
    """
    Set the member of the model by its full name.
    """
    if not name:
        raise ValueError("Name cannot be empty")
    class _ValueHolder:
        """
        A value holder.
        In python you can't call `setattr` on object, but you can call it on its subclasses.
        """
        pass
    sliced_names = name.split(".")
    model_attr = model
    for sliced_name in sliced_names[:-1]:
        if not hasattr(model_attr, sliced_name):
            setattr(model_attr, sliced_name, _ValueHolder())
        model_attr = getattr(model_attr, sliced_name)
    setattr(model_attr, sliced_names[-1], value)


def get_shared_params(model: torch.nn.Module) -> List[List[str]]:
    paramid2name = defaultdict(set)
    for name in model.state_dict().keys():
        param = get_member_by_name(model, name)
        paramid = id(param)
        paramid2name[paramid].add(name)
    return [list(names) for _, names in paramid2name.items() if len(names) > 1]


@dataclass
class BroadcastGroup:
    src_rank: int      # the source rank in the group which the current rank belongs to
    ranks: List[int]   # the ranks in the group which the current rank belongs to
    group: torch.distributed.ProcessGroup


def setup_stride_broadcast_group(stride_size: int) -> BroadcastGroup:
    """
    Setup the broadcast group for the given stride size.

    For example, assume stride size is 4, then
    we will create 4 broadcasting groups:
        [0, 4, 8, ...],
        [1, 5, 9, ...],
        [2, 6, 10, ...],
        [3, 7, 11, ...]
    the broadcast will happen in above groups, the sending rank is the first rank in the group.

    Args:
        stride_size (int): the stride size.
    Returns:
        BroadcastGroup: the source rank and the broadcast group.
    """
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    nnscaler.runtime.device.DeviceGroup().get_groups([
        list(range(i, world_size, stride_size)) for i in range(stride_size)
    ])

    curr_parallel_group_ranks = list(range(rank % stride_size, world_size, stride_size))
    curr_parallel_group = nnscaler.runtime.device.DeviceGroup().get_group(curr_parallel_group_ranks)
    src_rank = min(curr_parallel_group_ranks)

    return BroadcastGroup(
        src_rank=src_rank,
        ranks=curr_parallel_group_ranks,
        group=curr_parallel_group
    )


def set_default_logger_level(level):
    """Set the logger level with predefined logging format.

    Args:
        level (int): the level of the logger.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )


@contextmanager
def enforce_zero_num_worker(cls) -> Generator[None, None, None]:
    """Context manager to enforce the number of workers to be 0 in DataLoader."""
    _old__init__ = cls.__init__
    def _new__init__(self, *args, **kwargs) -> None:
        kwargs['num_workers'] = 0
        kwargs['prefetch_factor'] = None
        kwargs['persistent_workers'] = False
        _old__init__(self, *args, **kwargs)
    cls.__init__ = _new__init__
    yield
    cls.__init__ = _old__init__


def rank_zero_only(fn: Callable[..., None]) -> Callable[..., None]:
    """
    Wrap a function to call internal function only in rank zero.
    Function that can be used as a decorator to enable a function/method being called only on global rank 0.
    Please note
    1. that the fn should be no return values, and no side effect.
    So it is only recommend to use this decorator for logging or printing.
    2. `fn` will also be called if the distributed environment is not initialized.
    """

    @wraps(fn)
    def wrapped_fn(*args, **kwargs):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else None
        if rank == 0 or rank is None:
            fn(*args, **kwargs)

    return wrapped_fn


_DICT_ITEMS_TYPE = type({}.items())
_DICT_KEYS_TYPE = type({}.keys())
_DICT_VALUES_TYPE = type({}.values())
TRANSFORM_SUPPORTED_COLLECTION_TYPES = (tuple, list, dict, set, slice, _DICT_ITEMS_TYPE, _DICT_KEYS_TYPE, _DICT_VALUES_TYPE)


def _transform_recursively(data: Any, fn: Callable[[Any], Any],
    target_types: Union[Callable[[Any], bool], Type, Tuple[Type, ...]],
    collection_types = (tuple, list, dict), skip_dict_keys = True
) -> tuple[bool, Any]:
    if collection_types is None:
        collection_types = TRANSFORM_SUPPORTED_COLLECTION_TYPES
    if isinstance(data, collection_types):
        if isinstance(data, tuple):
            result = tuple(_transform_recursively(t, fn, target_types, collection_types, skip_dict_keys) for t in data)
            changed = any(c for c, _ in result)
            if changed:
                return True, tuple(v for _, v in result)
            else:
                return False, data
        if isinstance(data, list):
            result = [_transform_recursively(t, fn, target_types, collection_types, skip_dict_keys) for t in data]
            changed = any(c for c, _ in result)
            if changed:
                return True, [v for _, v in result]
            else:
                return False, data
        if isinstance(data, set):
            result = [_transform_recursively(t, fn, target_types, collection_types, skip_dict_keys) for t in data]
            changed = any(c for c, _ in result)
            if changed:
                return True, {v for _, v in result}
            else:
                return False, data
        if isinstance(data, dict):
            if skip_dict_keys:
                keys = {k: (False, k) for k in data.keys()}
            else:
                keys = {
                    k: _transform_recursively(k, fn, target_types, collection_types, skip_dict_keys)
                    for k in data.keys()
                }
            changed = any(c for c, _ in keys.values())
            result = {
                k: _transform_recursively(v, fn, target_types, collection_types, skip_dict_keys)
                for k, v in data.items()
            }
            changed = changed or any(c for c, _ in result.values())
            if changed:
                dict_cls = OrderedDict if isinstance(data, OrderedDict) else dict
                new_dict = dict_cls((keys[k][1], v) for k, (_, v) in result.items())
                if hasattr(data, '_metadata'):
                    new_dict._metadata = copy.deepcopy(data._metadata)
                return True, new_dict
            else:
                return False, data
        if isinstance(data, _DICT_ITEMS_TYPE):
            if skip_dict_keys:
                keys = {k: (False, k) for k, _ in data}
            else:
                keys = {
                    k: _transform_recursively(k, fn, target_types, collection_types, skip_dict_keys)
                    for k, _ in data
                }

            changed = any(c for c, _ in keys.values())
            result = {
                k: _transform_recursively(v, fn, target_types, collection_types, skip_dict_keys)
                for k, v in data
            }
            changed = changed or any(c for c, _ in result.values())
            if changed:
                return True, {
                    keys[k][1]: v for k, (_, v) in result.items()
                }.items()
            else:
                return False, data
        if isinstance(data, _DICT_KEYS_TYPE):
            result = [
                _transform_recursively(k, fn, target_types, collection_types, skip_dict_keys)
                for k in data
            ]
            changed = any(c for c, _ in result)
            if changed:
                return True, {
                    v: i for i, (_, v) in enumerate(result)
                }.keys()
            else:
                return False, data
        if isinstance(data, _DICT_VALUES_TYPE):
            result = {
                i: _transform_recursively(v, fn, target_types, collection_types, skip_dict_keys)
                for i, v in enumerate(data)
            }
            changed = any(c for c, _ in result.values())
            if changed:
                return True, {
                    i: v for i, (_, v) in result.items()
                }.values()
            else:
                return False, data
        if isinstance(data, slice):
            result = (
                _transform_recursively(data.start, fn, target_types, collection_types, skip_dict_keys),
                _transform_recursively(data.stop, fn, target_types, collection_types, skip_dict_keys),
                _transform_recursively(data.step, fn, target_types, collection_types, skip_dict_keys),
            )
            if any(c for c, _ in result):
                return True, slice(
                    result[0][1],
                    result[1][1],
                    result[2][1]
                )
            else:
                return False, data
        raise ValueError(f"Unsupported collection type: {type(data)}")
    elif isinstance(target_types, (tuple, list)) or inspect.isclass(target_types):
        if isinstance(data, target_types):
            return True, fn(data)
    elif callable(target_types):  # not a class, but callable. treat as a check function.
        if target_types(data):
            return True, fn(data)
    return False, data


def transform_recursively(data: Any, fn: Callable[[Any], Any],
    target_types: Union[Callable[[Any], bool], Type, Tuple[Type, ...]],
    collection_types = (tuple, list, dict), skip_dict_keys = True
) -> Any:
    """
    Transform the data with the given function, will recursively apply the function to the nested data.
    Currently supported collection types is SUPPORTED_COLLECTION_TYPES.
    Args:
        data: the data to be transformed.
        fn: the function to apply.
        target_types: the target types to apply the function.
        collection_types: the collection types to apply the function to the nested data.
            Will handle all supported types if None.
        skip_dict_keys: whether to skip the dict keys (for types dict, _DICT_ITEMS_TYPE).
            _DICT_KEYS_TYPE is not skipped, if you want to skip it, just remove it from the collection_types.
    """
    _, result = _transform_recursively(data, fn, target_types, collection_types, skip_dict_keys)
    return result


def check_recursively(data, fn: Callable[[Any], bool],
    collection_types = (tuple, list, dict),
    skip_dict_keys = True
) -> bool:
    """
    Check the data with the given function, will recursively apply the function to the nested data.
    Args:
        data: the data to be checked.
        fn: the function to check.
        collection_types: the collection types to apply the function to the nested data.
        skip_dict_keys: whether to skip the dict keys (for types dict, _DICT_ITEMS_TYPE).
            _DICT_KEYS_TYPE is not skipped, if you want to skip it, just remove it from the collection_types.

    """
    if collection_types is None:
        collection_types = TRANSFORM_SUPPORTED_COLLECTION_TYPES

    if isinstance(data, collection_types):
        if isinstance(data, (list, tuple, set, _DICT_KEYS_TYPE, _DICT_VALUES_TYPE)):
            return any(check_recursively(t, fn, collection_types) for t in data)
        if isinstance(data, dict):
            if skip_dict_keys:
                return any(
                    check_recursively(v, fn, collection_types)
                    for v in data.values()
                )
            else:
                return any(
                    check_recursively(k, fn, collection_types) or check_recursively(v, fn, collection_types)
                    for k, v in data.items()
                )
        if isinstance(data, _DICT_ITEMS_TYPE):
            if skip_dict_keys:
                return any(
                    check_recursively(v, fn, collection_types)
                    for _, v in data
                )
            else:
                return any(
                    check_recursively(k, fn, collection_types) or check_recursively(v, fn, collection_types)
                    for k, v in data
                )
        if isinstance(data, slice):
            return any((
                check_recursively(data.start, fn, collection_types),
                check_recursively(data.stop, fn, collection_types),
                check_recursively(data.step, fn, collection_types)
            ))
        raise ValueError(f"Unsupported collection type: {type(data)}")

    return fn(data)


def is_running_distributed() -> bool:
    """Check if the current process is running under torchrun."""
    # TORCHELASTIC_RUN_ID is more unique than 'RANK'/'WORLD_SIZE'
    # so we use it to determine if the process is running under torchrun.
    # TODO: Is there a better way?
    return 'TORCHELASTIC_RUN_ID' in os.environ


ItemT = TypeVar('ItemT')
ItemU = TypeVar('ItemU')


def select_many(data: Iterable[ItemT], fn: Callable[[ItemT], Iterable[ItemU]]) -> Iterable[ItemU]:
    """Select many elements from the iterable with the given function."""
    for item in data:
        yield from fn(item)


def first(data: Iterable[ItemT], fn: Optional[Callable[[ItemT], bool]] = None) -> ItemT:
    """Get the first element from the iterable that satisfies the given function."""
    for item in data:
        if fn is None or fn(item):
            return item
    raise ValueError("No element satisfies the condition.")


def first_or(data: Iterable[ItemT], fn: Optional[Callable[[ItemT], bool]] = None, *, default=None) -> Optional[ItemT]:
    """
    Get the first element from the iterable that satisfies the given function,
    or return default value.
    """
    for item in data:
        if fn is None or fn(item):
            return item
    return default


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


class StepwiseConfig:
    """A piecewise-constant integer configuration keyed by global step thresholds.

    Wraps either a single ``int`` (constant for all steps) or a ``dict[int, int]``
    whose keys are step thresholds.
    """
    @staticmethod
    def value_at(config: Union[int, Dict[int, int]], step: int) -> int:
        """
        Active value at global ``step``.
        if step <= min(config.keys()), will return config[min(config.keys())],
        if step >= max(config.keys()), will return config[max(config.keys())].
        """
        if isinstance(config, int):
            return config
        if not config:
            raise ValueError("Config dict must not be empty")
        keys = sorted(config)
        i = max(bisect.bisect_right(keys, step) - 1, 0)
        return config[keys[i]]

    @staticmethod
    def sum_value(config: Union[int, Dict[int, int]], start_step: int, end_step: int) -> int:
        """Sum of ``value_at(step)`` for ``step`` in ``[start_step, end_step)``."""
        if isinstance(config, int):
            return config * (end_step - start_step)
        if not config:
            raise ValueError("Config dict must not be empty")
        keys = sorted(config)
        remaining = end_step - start_step
        step = start_step
        total = 0
        i = max(bisect.bisect_right(keys, step) - 1, 0)
        while remaining > 0:
            cur = config[keys[i]]
            if i + 1 < len(keys):
                # steps [step, keys[i + 1]) all use `cur`
                seg_steps = min(keys[i + 1] - step, remaining)
                total += seg_steps * cur
                remaining -= seg_steps
                step += seg_steps
                i += 1
            else:
                # last segment: `cur` holds for all remaining steps
                total += remaining * cur
                remaining = 0
        return total

    @staticmethod
    def steps_to_consume(config: Union[int, Dict[int, int]], num_items: int, start_step: int = 0) -> int:
        """Number of steps to consume ``num_items`` items starting at ``start_step``,
        where each step consumes ``value_at(step)`` items.
        """
        if isinstance(config, int):
            return ceil_div(num_items, config)

        if not config:
            raise ValueError("Config dict must not be empty")

        keys = sorted(config)
        remaining = num_items
        step = start_step
        nsteps = 0
        i = max(bisect.bisect_right(keys, step) - 1, 0)
        while remaining > 0:
            cur = config[keys[i]]
            if i + 1 < len(keys):
                # steps [step, keys[i + 1]) all use `cur`
                seg_steps = keys[i + 1] - step
                seg_capacity = seg_steps * cur
                if remaining <= seg_capacity:
                    nsteps += ceil_div(remaining, cur)
                    remaining = 0
                else:
                    remaining -= seg_capacity
                    nsteps += seg_steps
                    step = keys[i + 1]
                    i += 1
            else:
                # last segment: `cur` holds for all remaining steps
                nsteps += ceil_div(remaining, cur)
                remaining = 0
        return nsteps

    @staticmethod
    def step_and_offset(config: Union[int, Dict[int, int]], num_items: int, start_step: int = 0) -> Tuple[int, int]:
        """Locate the position of item index ``num_items`` when consuming items
        starting at ``start_step``, where each step ``s`` holds ``value_at(s)`` items.

        Returns ``(step, offset)`` such that
        ``num_items == sum(value_at(k) for k in [start_step, step)) + offset``
        with ``0 <= offset < value_at(step)``. Equivalently, after consuming
        ``num_items`` items, ``step`` is the step currently being filled and
        ``offset`` is how many of its items are already consumed.
        """
        if num_items < 0:
            raise ValueError("num_items must be non-negative")

        if isinstance(config, int):
            return start_step + num_items // config, num_items % config

        if not config:
            raise ValueError("Config dict must not be empty")

        keys = sorted(config)
        remaining = num_items
        step = start_step
        i = max(bisect.bisect_right(keys, step) - 1, 0)
        while True:
            cur = config[keys[i]]
            if i + 1 < len(keys):
                # steps [step, keys[i + 1]) all use `cur`
                seg_steps = keys[i + 1] - step
                seg_capacity = seg_steps * cur
                if remaining < seg_capacity:
                    return step + remaining // cur, remaining % cur
                remaining -= seg_capacity
                step = keys[i + 1]
                i += 1
            else:
                # last segment: `cur` holds for all remaining steps
                return step + remaining // cur, remaining % cur

    @staticmethod
    def steps_per_period(
        config: Union[int, Dict[int, int]],
        items_per_period: int,
        max_periods: Optional[int] = None,
        max_total_steps: Optional[int] = None,
    ) -> Dict[int, int]:
        """Number of steps in each period when every period consumes
        ``items_per_period`` items and each global step ``s`` consumes
        ``value_at(s)`` items.

        Steps are counted globally across periods, so the per-period step count
        can change as later periods start at higher global steps (where
        ``value_at`` may differ). The result is a piecewise dict keyed by period
        index -> number of steps in that period; only periods whose count
        differs from the previous one are stored, so it can be read back with
        :meth:`value_at`.

        ``max_periods`` / ``max_total_steps`` stop the enumeration early once the
        given number of periods / cumulative steps is reached (to avoid computing
        beyond a run's limits); they never change the values that are emitted.
        """
        if items_per_period <= 0:
            raise ValueError("items_per_period must be positive")

        if isinstance(config, int):
            return {0: ceil_div(items_per_period, config)}

        if not config:
            raise ValueError("Config dict must not be empty")

        max_variant_step = max(config)
        result: Dict[int, int] = {}
        accum_steps = 0
        period = 0
        prev_steps = None
        while True:
            steps_this_period = StepwiseConfig.steps_to_consume(config, items_per_period, accum_steps)
            if steps_this_period != prev_steps:
                result[period] = steps_this_period
                prev_steps = steps_this_period

            # once a period starts past the last threshold, every later period is
            # identical, so the compressed dict already captures all of them
            if accum_steps >= max_variant_step:
                break
            if max_periods and period + 1 >= max_periods:
                break
            if max_total_steps and accum_steps + steps_this_period >= max_total_steps:
                break

            accum_steps += steps_this_period
            period += 1

        return result


# ref: https://stackoverflow.com/questions/128573/using-property-on-classmethods
class classproperty(property):
    """
    A simple class property decorator.
    """
    def __get__(self, obj, objtype=None):
        # obj will be None when accessed from the class like `MyClass.my_property`
        return super(classproperty, self).__get__(objtype)
    # This hack doesn't work for __set__ and __delete__.
    # so here __set__ and __delete__ are not implemented, and the property is read-only


# ref: https://stackoverflow.com/questions/54668000/type-hint-for-an-instance-of-a-non-specific-dataclass
class IsDataclass(Protocol):
    # as already noted in comments, checking for this attribute is currently
    # the most reliable way to ascertain that something is a dataclass
    __dataclass_fields__: ClassVar[Dict[str, Any]]


# ref: https://github.com/pydantic/pydantic/discussions/8600
@dataclass(frozen=True)
class _GetFields:
    _dataclass_type: Type[IsDataclass]

    def __getattr__(self, item: str) -> Any:
        if item in self._dataclass_type.__dataclass_fields__:
            return item
        raise AttributeError(f'"{item}" is not a valid field in type: {self._dataclass_type}')


TDataClass = TypeVar("TDataClass", bound=Type[IsDataclass])
def fields(model: TDataClass, /) -> TDataClass:
    """
    This function is used to get the field names(in str) of a dataclass.
    This is a workaround for the lack of `__name__` of dataclass field.
    """
    return cast(TDataClass, _GetFields(model))


class _UncheckedFields:
    def __getattr__(self, item: str) -> Any:
        return item


TUncheckedClass = TypeVar("TAnyClass")
def unchecked_fields(_: TUncheckedClass, /) -> TUncheckedClass:
    """
    This function is used to get the field names(in str) of any object without checking
    This is a workaround for the lack of `__name__` of member.
    """
    return cast(TUncheckedClass, _UncheckedFields())


@cache
def load_type(type_name: str):
    """
    Load function/class from its full qualified name
    """
    if callable(type_name):  # a function or class
        return type_name

    parts = type_name.split('.')

    last_ex = None
    # s: the number of parts to be the namespace
    # s == 0: use builtins
    # so the range() part includes 0 (with stop=-1)
    for s in range(len(parts) - 1, -1, -1):
        if s == 0:
            nm = builtins
        else:
            namespace = '.'.join(parts[:s])
            try:
                nm = importlib.import_module(namespace)
                break
            except (ImportError, ModuleNotFoundError) as e:
                last_ex = e

    try:
        for i in range(s, len(parts)):
            nm = getattr(nm, parts[i])
        return nm
    except AttributeError as e:
        # give a hint of the import error
        # TODO: a better way?
        e.__context__ = last_ex
        raise RuntimeError(f"Failed to load type {type_name}") from e


# Each entry is (import path, namespace object).
_PUBLIC_TORCH_NAMESPACES = (
    ('torch.Tensor', torch.Tensor),
    ('torch', torch),
    ('torch.nn.functional', torch.nn.functional),
    ('torch.functional', torch.functional),
    ('torch.linalg', torch.linalg),
    ('torch.fft', torch.fft),
    ('torch.special', torch.special),
)


def _get_public_torch_callable_name(fn: Callable) -> Optional[str]:
    name = getattr(fn, '__name__', None)
    if name:
        for namespace_name, namespace in _PUBLIC_TORCH_NAMESPACES:
            if getattr(namespace, name, None) is fn:
                return f'{namespace_name}.{name}'

    # Restrict different-name alias lookup to Torch C callables, e.g. linalg_norm -> torch.linalg.norm.
    module = getattr(fn, '__module__', None)
    if not isinstance(module, str) or not module.startswith('torch._C'):
        return None
    for namespace_name, namespace in _PUBLIC_TORCH_NAMESPACES:
        for alias, value in vars(namespace).items():
            if value is fn:
                return f'{namespace_name}.{alias}'
    return None


def get_full_qualified_name(fn: Callable, *, apply_autograd_function: bool = True) -> str:
    """
    Get the import-style fully qualified name of a callable.

    Note: This function provides a standard way to obtain the fully qualified name of a callable,
    There are other functions in this repo that may provide alternative ways to obtain fully qualified names,
    When the results from this function differ from other methods,
    this function's output should be considered the standard reference,
    and other methods should be updated to align with this standard.

    Args:
        fn (Callable): The callable to get the fully qualified name for.
        apply_autograd_function (bool, optional): Whether to append `.apply` for autograd.Function subclasses. Defaults to True.

    Returns:
        str: The fully qualified name of the callable.
    """
    qualname = _get_full_qualified_name(fn, apply_autograd_function=apply_autograd_function)
    # Local functions, lambdas, and similarly synthetic names cannot be resolved by attribute lookup.
    if '<locals>' in qualname or any(not part.isidentifier() for part in qualname.split('.')):
        raise ValueError(f"{fn} is not defined at an importable module or class scope")
    return qualname


def _get_full_qualified_name(fn: Callable, *, apply_autograd_function: bool = True) -> str:
    if apply_autograd_function and inspect.isclass(fn) and issubclass(fn, torch.autograd.Function):
        return f'{fn.__module__}.{fn.__qualname__}.apply'
    if isinstance(fn, torch.ScriptFunction):
        # ScriptFunction metadata describes the wrapper type; use the original Python function.
        fn = fn._torchdynamo_inline
    # Public PyTorch wrappers may unwrap to non-importable local implementation functions.
    public_torch_name = _get_public_torch_callable_name(fn)
    if public_torch_name is not None:
        return public_torch_name
    bound_self = getattr(fn, '__self__', None)
    # Raw descriptors obtained from Class.__dict__ expose the underlying function via __func__.
    if isinstance(fn, (staticmethod, classmethod)):
        fn = fn.__func__
    # Bound instance methods and classmethods also expose their original function via __func__.
    if inspect.ismethod(fn):
        fn = fn.__func__
    # Follow functools.wraps/update_wrapper and any decorator implementing the __wrapped__ protocol.
    fn = inspect.unwrap(fn)
    # Reject non-callable descriptor payloads before inspecting function metadata.
    if not callable(fn):
        raise TypeError(f"Expected a callable, but got {type(fn)}")

    qualname = getattr(fn, '__qualname__', None)
    name = qualname.rsplit('.', 1)[-1] if qualname else getattr(fn, '__name__', None)
    if name == 'apply' and inspect.isclass(bound_self) and issubclass(bound_self, torch.autograd.Function):
        return f'{bound_self.__module__}.{bound_self.__qualname__}.apply'

    # PyTorch C callables expose internal owner names; prefer their public import paths.
    public_torch_name = _get_public_torch_callable_name(fn)
    if public_torch_name is not None:
        return public_torch_name

    # Python functions and methods normally provide both fields directly.
    module = getattr(fn, '__module__', None)

    # C-level method descriptors expose their defining class through __objclass__.
    owner = getattr(fn, '__objclass__', None)
    if owner is None:
        # Built-in classmethods such as dict.fromkeys expose the owner through __self__.
        if inspect.isclass(bound_self):
            owner = bound_self
    # Some built-in callables omit __module__, so use the defining class's module.
    if module is None and owner is not None:
        module = owner.__module__
    # Build a qualified name from the owner when a built-in callable omits __qualname__.
    if qualname is None and owner is not None:
        qualname = f'{owner.__qualname__}.{name}'

    # A fully qualified name requires both a module path and a name within that module.
    if not module or not qualname:
        raise ValueError(f"Cannot determine the fully qualified name of {fn}")
    # Join the importable module path with the function's class-aware qualified name.
    return f'{module}.{qualname}'


class accum_mode:
    """Make cube execution in gradient accumulation mode.

    This is only required when `ASYNC_REDUCER=1`.

    A typical usage is:

    ```
    for _ in range(num_iters):
        for step in range(accum_steps):
            datas = next(dataloader)
            with nnscaler.accum_mode(begin=(step == 0), end=(step == accum_steps - 1)):
                train_iter(model, *datas)
        optimizer.step()
        optimizer.zero_grad()
    ```

    Or,

    ```
    for _ in range(num_iters):
        for step in nnscaler.accum_mode.steps(accum_steps):
            datas = next(dataloader)
            train_iter(model, *datas)
        optimizer.step()
        optimizer.zero_grad()
    ```
    """
    def __init__(self, begin: bool = True, end: bool = True):
        """Turn on/off accumulation mode.

        Args:
            begin (bool): Whether the iteration is the first accumulation step.
                If True, the `model.zero_grad()` will be enabled to zero out gradients
                of the parameters in the reducer.
            end (bool): Whether the iteration is the last accumulation step.
                If True, the `model.reduce_grad()` will be enabled to reduce gradients at
                the end of the iteration.
        """
        self.begin: bool = begin
        self.end: bool = end
        self.old: Tuple[bool, bool] = None

    def __enter__(self):
        """Enter the accumulation mode.

        Example usage:

        ```
        for _ in range(num_iters):
            for step in range(accum_steps):
                datas = next(dataloader)
                with nnscaler.accum_mode(begin=(step == 0), end=(step == accum_steps - 1)):
                    train_iter(model, *datas)
            optimizer.step()
            optimizer.zero_grad()
        ```

        """
        self.old = (RuntimeFlag.skip_zero_grad, RuntimeFlag.skip_reducer)
        RuntimeFlag.skip_zero_grad = (not self.begin)
        RuntimeFlag.skip_reducer = (not self.end)

    def __exit__(self, *args):
        RuntimeFlag.skip_zero_grad, RuntimeFlag.skip_reducer = self.old
        self.old = None

    @staticmethod
    def steps(nsteps: int):
        """Perform the accumulation in `nsteps` steps.

        This interface doesn't require to set the `begin` and `end` flags
        during the initilization of `accum_mode`.

        Example usage:

        ```
        for _ in range(num_iters):
            for step in nnscaler.accum_mode.steps(accum_steps):
                datas = next(dataloader)
                train_iter(model, *datas)
            optimizer.step()
            optimizer.zero_grad()
        ```

        Args:
            nsteps (int): The number of accumulation steps.

        Yield:
            int: The current step index.
        """
        old = (RuntimeFlag.skip_zero_grad, RuntimeFlag.skip_reducer)
        for step in range(nsteps):
            RuntimeFlag.skip_zero_grad = (not (step == 0))
            RuntimeFlag.skip_reducer = (not (step == nsteps - 1))
            yield step
        RuntimeFlag.skip_zero_grad, RuntimeFlag.skip_reducer = old


class AdamOptState(TypedDict):
    step: torch.Tensor
    exp_avg: torch.Tensor
    exp_avg_sq: torch.Tensor


class MuonOptState(TypedDict):
    momentum_buffer: torch.Tensor


class DionOptState(TypedDict):
    momentum: torch.Tensor


class OptStateParamGroup(TypedDict):
    params: list[int]
    lr: float


class OptStateDict(TypedDict):
    state: dict[int, AdamOptState | MuonOptState | DionOptState]
    param_groups: list[OptStateParamGroup]


TENSOR_DYNAMIC_DIMS_FIELD_NAME = '_nnscaler_dynamic_dims'
# for nnscaler custom class (TensorMetadata)
NNSCALER_DYNAMIC_DIMS_NAME = 'dynamic_dims'


def mark_dynamic(tensor: torch.Tensor, dims: int | list[int] | tuple[int]) -> torch.Tensor:
    """
    Mark the dim of a tensor as dynamic, which means it can be changed in the future.
    This is the same with `torch._dynamo.mark_dynamic`
    """
    dims = [dims] if isinstance(dims, int) else dims
    setattr(tensor, TENSOR_DYNAMIC_DIMS_FIELD_NAME, set(dims) if dims else set())
    return tensor


def copy_dynamic(src: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
    """
    Copy the dynamic dims from src to tensor, and return the tensor.
    """
    if hasattr(src, TENSOR_DYNAMIC_DIMS_FIELD_NAME):
        setattr(tensor, TENSOR_DYNAMIC_DIMS_FIELD_NAME, getattr(src, TENSOR_DYNAMIC_DIMS_FIELD_NAME))
    return tensor


def get_dynamic(tensor: Any) -> set[int]:
    """
    Get the dynamic dims of a tensor.
    It also works when tensor is not an instance of torch.Tensor
    """
    if isinstance(tensor, torch.Tensor):
        return getattr(tensor, TENSOR_DYNAMIC_DIMS_FIELD_NAME, set())
    else:
        return getattr(tensor, NNSCALER_DYNAMIC_DIMS_NAME, set())


def nested_state_equal(lhs: Any, rhs: Any) -> bool:
    """Compare nested state structures (dicts, lists, tuples, tensors, primitives) safely."""
    if type(lhs) is not type(rhs):
        return False
    if isinstance(lhs, torch.Tensor):
        return lhs.dtype == rhs.dtype and lhs.shape == rhs.shape and bool(torch.equal(lhs.cpu(), rhs.cpu()))
    if isinstance(lhs, dict):
        return lhs.keys() == rhs.keys() and all(nested_state_equal(lhs[k], rhs[k]) for k in lhs)
    if isinstance(lhs, (list, tuple)):
        return len(lhs) == len(rhs) and all(nested_state_equal(x, y) for x, y in zip(lhs, rhs))
    return lhs == rhs


@contextmanager
def suppress_warnings(message):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=message)
        yield


def broadcast_files(
    file_groups: List[List[Union[str, Path]]],
    *,
    max_workers: int = 8,
):
    """Broadcast files from src to all other nodes. Files are grouped into file_groups,
    and each group of files are broadcasted together to get better performance.

    Args:
        files (List[List[str | Path]]): List of file groups to be broadcasted.
            Note that the file names should be the same across all ranks.
    """
    from nnscaler.runtime.device import DeviceGroup

    # filter out empty file groups
    file_groups = [
        fg for fg in file_groups if fg
    ]

    curr_rank = torch.distributed.get_rank()
    local_world_size = DeviceGroup().local_world_size
    world_size = torch.distributed.get_world_size()
    local_rank = curr_rank % local_world_size

    # create groups, make sure all groups are created correctly
    DeviceGroup().get_groups([
        list(range(i, world_size, local_world_size)) for i in range(local_world_size)
    ])

    # collect file sizes and broadcast
    if curr_rank == 0:
        file_group_sizes: List[List[int]] = [
            [os.path.getsize(file) for file in files] for files in file_groups
        ]
        exchange_objects = [file_group_sizes]
    else:
        exchange_objects = [None]

    torch.distributed.broadcast_object_list(exchange_objects, src=0)
    file_group_sizes = exchange_objects[0]

    # sort file_groups by size descending to improve overlapping
    file_groups_sizes_pairs = list(zip(file_groups, file_group_sizes))
    file_groups_sizes_pairs.sort(key=lambda x: sum(x[1]), reverse=True)
    file_groups = [pair[0] for pair in file_groups_sizes_pairs]
    file_group_sizes = [pair[1] for pair in file_groups_sizes_pairs]

    def _write_file(file: Union[str, Path], buffer, start, size):
        _logger.info(f'Rank {curr_rank}: Writing file {file} of size {size} bytes.')
        # have better performance than open + write
        buffer[start: start + size].numpy().tofile(file)

    def _read_file(file, buffer, start, size):
        _logger.info(f'Rank {curr_rank}: Reading file {file} of size {size} bytes.')
        # slightly faster than open + read
        buffer[start: start + size] = torch.from_numpy(np.fromfile(file, dtype=np.uint8))

    def _write_files(buffer, files, file_sizes):
        buffer = buffer.cpu()
        file_starts = itertools.accumulate([0] + file_sizes[:-1])
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            executor.map(
                lambda args: _write_file(args[0], buffer, args[1], args[2]),
                zip(files, file_starts, file_sizes)
            )

    def _send_file_group(src, files, file_sizes):
        total_size = sum(file_sizes)

        ranks = list(range(src, world_size, local_world_size))
        group = DeviceGroup().get_group(ranks)
        file_buffer = torch.empty(total_size, dtype=torch.uint8, device='cpu').pin_memory()

        if curr_rank < local_world_size:
            file_starts = itertools.accumulate([0] + file_sizes[:-1])
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                executor.map(
                    lambda args: _read_file(args[0], file_buffer, args[1], args[2]),
                    zip(files, file_starts, file_sizes)
                )
            broadcast_tensor = file_buffer.cuda()
        else:
            broadcast_tensor = torch.empty(total_size, dtype=torch.uint8, device='cuda')

        torch.distributed.broadcast(broadcast_tensor, src=src, group=group)

        if curr_rank >= local_world_size:
            file_buffer.copy_(broadcast_tensor)
            _write_files(file_buffer, files, file_sizes)

    # we split the file groups among local ranks
    # each local rank sends its assigned file groups (in round robin fashion)
    for i in range(local_rank, len(file_groups), local_world_size):
        _send_file_group(local_rank, file_groups[i], file_group_sizes[i])


class _TensorIndex:
    def __init__(self, index: int):
        self.index = index

    def __repr__(self):
        return f"_TensorIndex({self.index})"


def extract_tensors(data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[torch.Tensor]]:
    """
    Extract tensors from a collection, and return the skeleton (by replacing tensors with _TensorIndex) and the list of tensors.
    Args:
        data (Dict[str, Any]): The collection to be extracted.
    Returns:
        Tuple[Dict[str, Any], List[torch.Tensor]]: The skeleton and the list of tensors.
    """
    tensors = []

    # used to deduplicate tensors
    # TODO: Consider more robust way to identify tensors
    # key: (tensor.data_ptr(), tensor.shape, tensor.stride()), value: _Index
    tensor_ids: dict[tuple[int, tuple[int, ...], tuple[int, ...]], _TensorIndex] = {}
    def transform_fn(o: torch.Tensor) -> Any:
        key = (o.data_ptr(), o.shape, o.stride())
        if key in tensor_ids:
            idx = tensor_ids[key]
        else:
            idx = _TensorIndex(len(tensors))
            tensor_ids[key] = idx
            tensors.append(o)
        return idx
    skeleton = transform_recursively(data, transform_fn, target_types=(torch.Tensor,))

    return skeleton, tensors


def refill_tensors(skeleton: Dict[str, Any], tensors: List[torch.Tensor]) -> Dict[str, Any]:
    """
    Refill tensors into the skeleton, and return the data.
    This is the inverse operation of `extract_tensors`.

    Args:
        skeleton (Dict[str, Any]): The skeleton to be refilled.
        tensors (List[torch.Tensor]): The list of tensors to be refilled.
    Returns:
        Dict[str, Any]: The data.
    """
    def transform_fn(o: _TensorIndex) -> Any:
        return tensors[o.index]
    state_dict = transform_recursively(skeleton, transform_fn, target_types=_TensorIndex)
    return state_dict


def broadcast_mixed_data(
    data: Optional[dict] = None,
    *,
    src_rank: int = 0,
    group: Optional[torch.distributed.ProcessGroup] = None,
    device: Optional[Union[str, torch.device]] = None,
):
    """
    Broadcast the data (containing tensors) from `src_rank` to the ranks in `group`
    (`src_rank` is based on the global process group, and should be a member of `group`).

    Args:
        data (Optional[dict]): The data to be broadcasted.
            for non-src ranks, this must be None.
        src_rank (int): The source global rank to broadcast from. Default: 0.
            Source rank is based on global process group (regardless of ``group`` argument)
        group (torch.distributed.ProcessGroup, optional): The process group to use for broadcasting.
            If None, the default process group will be used. Default: None.
        device (str or torch.device, optional): The device to use for receiving tensors on non-src ranks.
            If None, the current cuda device will be used. Default: None.

    Returns:
        dict: The broadcasted data.
            For src_rank, it is the same as the input data.
            For non-src ranks, it is the broadcasted data. the device of tensors will be cuda.
    """
    device = device or torch.cuda.current_device()
    if isinstance(device, str):
        # need to compare device later, so convert to torch.device
        device = torch.device(device)

    rank = torch.distributed.get_rank()

    # share the structure and tensor shapes
    if rank == src_rank:
        if data is None:
            raise ValueError("data must not be None in src_rank")
        skeleton, tensors = extract_tensors(data)
        meta_tensors = [t.to('meta') for t in tensors]
        sent = [(skeleton, meta_tensors)]
    else:
        if data is not None:
            raise ValueError("data must be None in non-src ranks")
        skeleton, tensors, meta_tensors = None, None, None
        sent = [None]

    torch.distributed.broadcast_object_list(sent, src=src_rank, group=group)
    skeleton, meta_tensors = sent[0]
    if rank != src_rank:
        tensors = [None] * len(meta_tensors)

    # broadcast tensor data
    for i in range(len(tensors)):
        if rank != src_rank:
            tensor = torch.empty_like(meta_tensors[i], device='cuda')
        else:
            # make sure tensors are in cuda
            tensor = tensors[i].cuda()

        torch.distributed.broadcast(tensor, src=src_rank, group=group)

        if rank != src_rank:
            tensors[i] = tensor.to(device, non_blocking=True)
        else:
            # try to reuse the existing tensors if device matches
            if tensor.device == device:
                tensors[i] = tensor
            else:
                tensors[i] = tensors[i].to(device, non_blocking=True)

    torch.cuda.synchronize()
    # refill tensors
    return refill_tensors(skeleton, tensors)


def gather_mixed_data(
    data: dict,
    *,
    src_rank: int = 0,
    group: Optional[torch.distributed.ProcessGroup] = None,
    device: Optional[Union[str, torch.device]] = None,
):
    """
    Gather the data (containing tensors) from all ranks to src_rank.

    Args:
        data (dict): The data to be gathered.
        src_rank (int): The source rank to gather to. Default: 0.
        group (torch.distributed.ProcessGroup, optional): The process group to use for gathering.
            If None, the default process group will be used. Default: None.
        device (str or torch.device, optional): The device to use for receiving tensors on src_rank.
            If None, the current cuda device will be used. Default: None.
            If you want to save memory, you can set it to 'cpu' to move tensors to cpu after receiving.
    Returns:
        dict: The gathered data.
            For src_rank, it is the gathered data from all ranks.
            For non-src ranks, it is None.
    """
    device = torch.cuda.current_device() if device is None else device

    rank = torch.distributed.get_rank(group=group)
    world_size = torch.distributed.get_world_size(group=group)
    result = [None] * world_size
    result[rank] = data

    skeleton, tensors = extract_tensors(data)
    sent = (skeleton, [t.to('meta') for t in tensors])

    # Gather metadata from all ranks
    gathered_sent = [None for _ in range(world_size)]
    torch.distributed.all_gather_object(gathered_sent, sent, group=group)

    def _send_recv_tensors(
        sender: int,
        skel: Dict[str, Any],
        tensors: list[torch.Tensor]
    ) -> Dict[str, Any]:
        if rank == src_rank:
            assert all(tensor.device.type == 'meta' for tensor in tensors), \
                "Tensors should be on meta device on rank 0."
        if rank != src_rank:
            assert all(tensor.device.type != 'meta' for tensor in tensors), \
                f"Tensors should not be on meta device on rank {rank}."

        if rank == src_rank:
            cuda_tensors = [torch.empty_like(tensor, device='cuda') for tensor in tensors]
        else:
            cuda_tensors = [tensor.cuda() for tensor in tensors]

        for i in range(len(tensors)):
            if rank == src_rank:
                torch.distributed.recv(cuda_tensors[i], group_src=sender, group=group)
            else:
                torch.distributed.send(cuda_tensors[i], group_dst=src_rank, group=group)

        if rank == src_rank:
            tensors = [tensor.to(device, non_blocking=True) for tensor in cuda_tensors]
            return transform_recursively(
                skel,
                lambda idx: tensors[idx.index],
                target_types=_TensorIndex,
            )
        else:
            return None  # only rank 0 needs the recovered state dict

    # TODO: It may have performance issue if the number of ranks is large
    for i in range(0, world_size):
        if i == src_rank:
            continue
        if rank == src_rank:
            result[i] = _send_recv_tensors(i, gathered_sent[i][0], gathered_sent[i][1])
        elif rank == i:
            _send_recv_tensors(rank, skeleton, tensors)
        torch.distributed.barrier(group=group)

    torch.cuda.synchronize()

    if rank == src_rank:
        return result
    else:
        return None
