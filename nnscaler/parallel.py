#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from concurrent.futures import ProcessPoolExecutor
from enum import Enum
from functools import partial
import types
from typing import Callable, Any, Dict, Iterable, Mapping, Optional, Tuple, Type, Union, TypeVar, List, Set, Literal
from pathlib import Path
import inspect
import sys
import importlib
import importlib.util
import multiprocessing
import threading
from dataclasses import dataclass, asdict, field, replace
from contextlib import contextmanager
import logging
import copy
import os
from collections import OrderedDict, defaultdict
import pickle

import dill
import torch
import torch.distributed

from nnscaler.codegen import ModuleCodeGen
from nnscaler.codegen.schedule.schedule import ScheduleCodeGen

from nnscaler.execplan import ExecutionPlan
from nnscaler.execplan.planpass.fusion import DiffFusion
from nnscaler.execplan.planpass.grouping import Grouping

from nnscaler.graph import IRGraph
from nnscaler.graph import parser
from nnscaler.graph.function.anchor import IRGraphAnchor
from nnscaler.graph.function.pyfunc import IRPyFunc
from nnscaler.graph.function.wrapnn import convert_to_wrapnn, wrapnn
from nnscaler.graph.gener.gen import IRAdapterGener
from nnscaler.graph.parser import FxModuleParser
from nnscaler.graph.tracer.trace_strategy import (
    has_meta_tensors, place_real_tensors_to_cpu, trace_strategy_class,
)
from nnscaler.graph.schedule.predefined import PredefinedSched
from nnscaler.graph.schedule.schedplan import ScheduleAction, SchedulePlan

from nnscaler.ir.cten import IRObject, IRTensor, IR
from nnscaler.ir.operator import IRBpOperation, IRDataOperation
from nnscaler.ir.tensor import IRFullTensor
from nnscaler.ir.unique import IDGenerator

from nnscaler.runtime.adapter.reducer import Bucket, Reducer, ParamBucketConfig
from nnscaler.runtime.device import DeviceGroup
from nnscaler.runtime.checkpoint import (
    _OPTIMIZER_NON_PARALLEL_NAMES_KEY, _check_non_parallel_param_order, _finalize_optimizer_layout,
    _OPTIMIZER_PARALLEL_SLOTS_KEY, _check_optimizer_layout, _preserve_optimizer_slots,
    _save_merged_optimizer_layout, _align_merged_optimizer_state, _validate_broadcast_layouts,
    align_state_dict_names, load_from_rank_state_dicts, slice_tensor,
)
from nnscaler.runtime.initialization import (
    create_init_module, create_shard_init_weights, DeferredInitialization,
)
from nnscaler.runtime.gnorm import calcuate_gnorm, clip_grads
from nnscaler.runtime.module import (
    AttrMeta,
    Zero3AttrMeta,
    CubeModule,
    ParallelModule,
    OriginModuleMetadata,
    ExtraState,
    dedup_attrs,
    NonParallelModule,
    _check_optimizer_state,
)

from nnscaler.flags import CompileFlag, RuntimeFlag
import nnscaler.policies as policies
from nnscaler.program import disable_global_graph
from nnscaler.utils import (
    get_member_by_name,
    load_type,
    set_member_by_name,
    setup_stride_broadcast_group,
    get_shared_params,
    OptStateDict,
    copy_dynamic,
    broadcast_files,
    first,
    recursion_limit,
)

logger = logging.getLogger(__name__)

DILL_RECURSION_LIMIT = 10000

_PREDEFINE_SCHEDS: Dict[str, Callable[[IRGraph, int, int], SchedulePlan]] = {}
_PREDEFINED_INFERENCE_SCHEDS = ['infer_pipe']
_PREDEFINE_SCHED_NAME_PREFIX = 'sched_'
for k, v in PredefinedSched.__dict__.items():
    if isinstance(v, staticmethod) and k.startswith(_PREDEFINE_SCHED_NAME_PREFIX):
        _PREDEFINE_SCHEDS[k[len(_PREDEFINE_SCHED_NAME_PREFIX):]] = getattr(PredefinedSched, k)  # be compatible with python 3.8

# ZeRO-3 gathers a parameter with backward hooks on the activations right before the op's backward
# and evicts it again as soon as the input gradient of that op has been produced.
# Both hooks fire while the input backward runs, so a deferred weight backward
# only sees the local shard of the parameter and cannot accumulate the full dW.
# Reject every FBW form (the use_fbw flag and explicit I/W schedule actions) until
# the weight backward can re-gather parameters by itself.
_ZERO3_FBW_UNSUPPORTED = (
    "FBW schedules (use_fbw or explicit input/weight backward actions) "
    "are not supported with ZeRO-3: parameters are evicted during the input backward."
)


def _check_zero3_schedule(graph: IRGraph, compute_config: 'ComputeConfig') -> None:
    """Reject bound schedules with explicit I/W actions under ZeRO-3.

    A policy may bind a plan by constructing `SchedulePlan(graph, ...)` itself,
    so this runs on whatever the policy returned rather than only on
    `apply_pipeline_scheduler`.
    """
    if compute_config.use_zero <= 1 or graph.sched is None:
        return
    plans = graph.sched.values() if isinstance(graph.sched, dict) else [graph.sched]
    split_actions = (ScheduleAction.BACKWARD_INPUT, ScheduleAction.BACKWARD_WEIGHT)
    for plan in plans:
        if any(block.action in split_actions for block in plan.all_blocks()):
            raise ValueError(_ZERO3_FBW_UNSUPPORTED)


_PREDEFINED_POLICIES: Dict[str, Callable[[IRGraph, 'ComputeConfig'], IRGraph]] = {}
_PREDEFINED_POLICIES_NAME_PREFIX = 'pas_'
for k, v in policies.__dict__.items():
    if callable(v) and k.startswith(_PREDEFINED_POLICIES_NAME_PREFIX):
        _PREDEFINED_POLICIES[k[len(_PREDEFINED_POLICIES_NAME_PREFIX):]] = v


class ParamInitStrategy:
    """
    Parameter initialization strategy type
    Possible values are:
    'file'     : load parameters from fullmodel.pt
    'full'     : initialize a full original model and copy its local parameter slices.
                 Save non-persistent buffers to npbuffer.pt for resume without reconstruction.
                 The initialization is done on CPU to ensure consistency across devices.
    'shard'    : use the original module's `__shard__init__(attr_meta_map)` method
                 when defined, otherwise capture construction via `TorchDispatchMode`
                 and replay required tensors on GPU to produce local slices.
                 The only strategy that accepts a module constructed on the meta device
                 (traced with trace_strategy='meta').
    """
    FILE = 'file'
    FULL = 'full'
    SHARD = 'shard'


@dataclass(frozen=True)
class ComputeConfig:
    plan_ngpus: int
    runtime_ngpus: Optional[int] = None

    # whether to fold constant when generating code
    constant_folding: bool = False

    # how to execute the functions during trace.
    # 'meta' requires param_init_strategy='shard': the model is not materialized at compile time.
    trace_strategy: str = 'cuda_run_cpu_offload'

    # Only support 0/1/3 for now
    # If you set use_zero to 2, ZeRO stage 3 will be used internally.
    # 0: no zero
    # 1: ZeRO stage 1
    # 2: ZeRO stage 3
    # 3: ZeRO stage 3
    use_zero: int = 0
    zero_ngroups: int = 1
    # whether to use reduce scatter for zero
    # Please note
    # 1. this only works when `use_zero` is not 0 and `zero_ngroups` is 1.
    # 2. In some cases, it can introduce parity issue. So use it with caution.
    zero_use_reduce_scatter: bool = False
    # whether to use parameter level sharding in zero (default False).
    # This option only works when `use_zero` is not 0.
    # This option controls the granularity of sharding parameters in ZeRO.
    # If set to True, gradients/parameters/optimizer states will be sharded at parameter level.
    # If set to False, they will be sharded at element level.
    # NOTE: parameter level sharding may introduce paddings
    # to make sure all devices have the same size of tensor, which may waste some memory.

    # You must set it to True when Muon optimizer is used.
    zero_param_level_sharding: bool = False

    # whether the generated code is for inference only
    inference_only: bool = False

    # end2end means,
    #  1. the first argument of `module.forward` must be the data sample
    #  2. the first return value of `module.forward` must be the loss
    #  which must be a scalar tensor
    use_end2end: bool = False
    # whether to use FBW schedules or FB schedules. Default is False (FB schedules).
    # only effective when `use_end2end` is True and `inference_only` is False.
    # Only useful for pipeline training with multi-stream scheduling or `use_async_common` is True.
    # This flag is not necessary when you explicitly use FBW-aware schedulers (e.g. zero_bubble).
    # Not supported together with ZeRO-3.
    use_fbw: bool = False
    # whether to use async communication for cross-stage collective operations.
    # This option only works for pipeline.
    use_async_comm: bool = False
    # whether to free a pipeline stage output's storage once it has been sent to the
    # next stage. The tensor stays alive only as a backward root, so this saves one
    # boundary activation per in-flight micro-batch.
    # This option only works for pipeline.
    pipeline_deallocate_outputs: bool = True

    # whether to use async reducer
    # if True, the gradient all-reduce will be async,
    # This only works when the `use_end2end` is `True` for now.
    use_async_reducer: bool = False
    # the maximal reducer weight bytes for one allreduce in megabytes
    # It is also effective for sync reducer.
    # None/0 means using the default value. (25MB for async, no limit for sync)
    reducer_bucket_cap_mb: Optional[float] = None
    # whether to generate weight reducers for replicated weights.
    # When True, replicated weights will also go through all-reduce (with nreplicas division),
    # ensuring gradient consistency across ranks. Default is False.
    reducer_replicated_params: bool = False
    # whether to use None grad for parameters that are not used in the current iteration.
    # This is useful for models with dynamic control flow, where some parameters may not be used
    # in certain iterations.
    # Note: in current implementation, the parameters are grouped into buckets,
    # so if you want to set this flag to True,
    # you must make sure that all parameters in the same bucket are used in the same iteration,
    # otherwise, errors will be raised.
    # Note2: This doesn't make async/zero3 work with dynamic control flow,
    # because the async/zero3 reducer will always assume all parameters are used in the current iteration.
    reducer_none_grad: bool = False

    # PAS policy settings
    # you can also put any other settings that can affect code generation here.
    # but please prefix the keys with `_` to avoid conflicts with predefined keys.
    pas_config: Dict[str, Any] = field(default_factory=dict)
    # the customized configs from user that can affect the graph and code generation.
    # you should put any configuration that may affect the traced graph here.
    # So we can track the changes and make sure the generated code is correct.
    # Example 1: save module configuration
    # ```python
    # class MyModule(torch.nn.Module):
    #   def __init__(self):
    #     super().__init__()
    #   def forward(self, x):
    #     ...
    #     if module_config.use_3d:
    #       ...
    # ```
    # here we can set `graph={'use_3d': module_config.use_3d}`,
    # and we can be sure different use_3d will never use the same generated code.
    # Example 2: save file stats
    # If you want to track all related file stats (just like traditional compilers do),
    # you can save the md5 of the files to save some bytes:
    # ```python
    # import hashlib
    # h = hashlib.md5()
    # for f in Path('./src').glob('**/*.py'):
    #   with open(f, 'rb') as f:
    #     h.update(f.read())
    # graph = {
    #   'files_md5': h.hexdigest()
    # }
    # ```
    user_config: Dict[str, Any] = field(default_factory=dict)

    # Parameter initialization settings
    param_init_strategy: str = ParamInitStrategy.FILE
    # the seed used for parameter initialization
    param_init_seed: int = 1234

    def __post_init__(self):
        strategies = (ParamInitStrategy.FILE, ParamInitStrategy.FULL, ParamInitStrategy.SHARD)
        if self.param_init_strategy not in strategies:
            raise ValueError(f"param_init_strategy must be one of {strategies}.")
        trace_strategy_class(self.trace_strategy)
        if self.trace_strategy == 'meta' and self.param_init_strategy != ParamInitStrategy.SHARD:
            raise ValueError(
                "trace_strategy='meta' requires param_init_strategy='shard': the model is not materialized "
                "at compile time, so there are no weights to save for 'file' or 'full'."
            )
        if type(self.param_init_seed) is not int or not 0 <= self.param_init_seed < 2 ** 32:
            raise ValueError("param_init_seed must be an integer in [0, 2**32).")
        if self.plan_ngpus <= 0:
            raise ValueError(f"plan_ngpus {self.plan_ngpus} must be > 0")
        if self.runtime_ngpus is None:
            super().__setattr__('runtime_ngpus', int(os.environ.get('WORLD_SIZE', 0)))
            if not self.runtime_ngpus:
                raise ValueError(f"runtime_ngpus is not set and WORLD_SIZE is not set.")
        if self.runtime_ngpus <= 0:
            raise ValueError(f"runtime_ngpus {self.runtime_ngpus} must be > 0")
        if self.runtime_ngpus % self.plan_ngpus != 0:
            raise ValueError(f"runtime_ngpus {self.runtime_ngpus} must be a multiple of plan_ngpus {self.plan_ngpus}")

        if self.reducer_bucket_cap_mb and self.reducer_bucket_cap_mb < 0:
            raise ValueError(f"reducer_bucket_cap_mb {self.reducer_bucket_cap_mb} should not be negative.")

        # for backward compatibility, convert bool to int
        super().__setattr__('use_zero', int(self.use_zero))
        if self.use_zero not in (0, 1, 2, 3):
            raise ValueError(f"use_zero {self.use_zero} must be 0, 1, 2 or 3.")
        if self.use_zero == 2:
            logger.warning("use_zero=2 is not supported. ZeRO stage 3 will be used instead.")
            super().__setattr__('use_zero', 3)

        num_scale_units = self.num_scale_units
        if self.use_zero:
            if num_scale_units % self.zero_ngroups != 0:
                raise ValueError(f"zero_ngroups {self.zero_ngroups} must be a divisor of runtime_ngpus/plan_ngpus {num_scale_units}.")
            # NOTE:
            # we can't disable zero optimization when num_scale_units == zero_ngroups here
            # because some ops are replicated inside a scale unit,
            # and those ops can still utilize zero optimization.
            # if num_scale_units == self.zero_ngroups:
            #     logger.warning(f"zero_ngroups {self.zero_ngroups} equals to runtime_ngpus/plan_ngpus {num_scale_units}. Zero optimization is disabled.")
            #     super().__setattr__('use_zero', 0)

        if self.use_zero and self.zero_ngroups <= 0:
            raise ValueError(f"zero_ngroups {self.zero_ngroups} must be > 0")

        if not self.use_zero and self.zero_ngroups != 1:
            logger.warning(f"use_zero is False, but zero_ngroups is {self.zero_ngroups}. Will set zero_ngroups to 1.")
            # have to use __setattr__ for frozen dataclass
            super().__setattr__('zero_ngroups', 1)

        # TODO: Please note in current implementation of Bucket,
        # zero_use_reduce_scatter still works when zero_ngroups > 1 in sync mode
        # Let's hide this feature for now for consistency.
        if self.use_zero and self.zero_use_reduce_scatter and self.zero_ngroups != 1:
            raise ValueError("zero_use_reduce_scatter is only supported when zero_ngroups is 1.")

        if self.use_fbw:
            if not self.use_end2end:
                raise ValueError("use_fbw is only supported in end2end mode.")
            if self.inference_only:
                raise ValueError("use_fbw is not supported in inference mode.")
            if self.use_zero > 1:
                raise ValueError(_ZERO3_FBW_UNSUPPORTED)

    def apply_pipeline_scheduler(
            self,
            graph: IRGraph,
            pipeline_nstages: int,
            pipeline_nmicros: Union[int, List[int]],
            pipeline_scheduler: Union[str, Callable[[IRGraph, int, int], SchedulePlan]]
    ) -> Optional[Union[SchedulePlan, Dict[int, SchedulePlan]]]:
        """
        Apply the pipeline scheduler to the graph.
        """
        if not self.use_end2end:
            raise ValueError("pipeline is only supported in end2end mode")
        if (isinstance(pipeline_nmicros, int) and pipeline_nmicros <= 0) or (
            isinstance(pipeline_nmicros, (list, tuple)) and any(n <= 0 for n in pipeline_nmicros)
        ):
            raise ValueError(f"pipeline_nmicros {pipeline_nmicros} must be > 0.")
        if isinstance(pipeline_nmicros, (list, tuple))and len(pipeline_nmicros) == 0:
            raise ValueError(f"pipeline_nmicros {pipeline_nmicros} must not be empty.")
        if pipeline_nstages <= 0:
            raise ValueError(f"pipeline_nstages {pipeline_nstages} must be > 0.")
        if self.inference_only and pipeline_scheduler not in _PREDEFINED_INFERENCE_SCHEDS:
            raise ValueError(f"pipeline_scheduler {pipeline_scheduler} is not supported in inference mode. "
                             f"Supported schedulers are {_PREDEFINED_INFERENCE_SCHEDS}")
        if not self.inference_only and pipeline_scheduler in _PREDEFINED_INFERENCE_SCHEDS:
            raise ValueError(f"pipeline_scheduler {pipeline_scheduler} is not supported in training mode.")

        if pipeline_scheduler in _PREDEFINE_SCHEDS:
            sched = _PREDEFINE_SCHEDS[pipeline_scheduler]
        elif isinstance(pipeline_scheduler, str):
            try:
                sched = load_type(pipeline_scheduler)
            except Exception as e:
                raise ValueError(
                    f"Failed to load pipeline_scheduler {pipeline_scheduler}. "
                    f"Make sure it is a valid predefined scheduler name or a valid import path of a callable object."
                ) from e
        else:
            if not callable(pipeline_scheduler):
                raise ValueError(f"pipeline_scheduler {pipeline_scheduler} is not str nor callable.")
            sched = pipeline_scheduler

        if isinstance(pipeline_nmicros, (list, tuple)) and len(pipeline_nmicros) == 1:
            pipeline_nmicros = pipeline_nmicros[0]

        if isinstance(pipeline_nmicros, int):
            graph.bind_schedule(sched(graph, pipeline_nmicros, pipeline_nstages))
        else:
            scheds = {}
            for num_micro in pipeline_nmicros:
                scheds[num_micro] = sched(graph, num_micro, pipeline_nstages)
            graph.bind_schedule(scheds)

        return graph.sched

    @property
    def gpu_config(self) -> Dict[str, int]:
        return {
            'plan_ngpus': self.plan_ngpus,
            'runtime_ngpus': self.runtime_ngpus,
        }

    @property
    def graph_config(self) -> Dict[str, Any]:
      return {
            'constant_folding': self.constant_folding,
            'user_config': self.user_config,
            'inference_only': self.inference_only, # there will be no backward nodes in the graph in inference mode
            'end2end_mode': self.use_end2end,  # end2end_mode can affect the graph generation.
            'trace_strategy': self.trace_strategy,  # different strategy might lead to different graph
            # we will retrace the graph on fullmodel.pt file requirement change.
            'param_init': self.param_init_strategy != ParamInitStrategy.FILE,
            # Constructor randomness can affect graph structure as well as weights.
            'param_init_seed': self.param_init_seed,
        }

    @property
    def module_dedup_group_size(self) -> int:
        """
        Get the size of the deduplication group of the model state dict, which is `plan_ngpus`.
        """
        if self.use_zero > 1:
            # for zero3
            return self.runtime_ngpus // self.zero_ngroups
        else:
            return self.plan_ngpus

    @property
    def optimizer_dedup_group_size(self) -> int:
        """
        Get the size of the deduplication group of the optimizer state dict.

        Nonzero mode: the group size is the same with plan_ngpus
        Zero mode: the group size is `zero_group`, which equals `runtime_ngpus//zero_ngroups`
        """

        if self.use_zero:
            return self.runtime_ngpus // self.zero_ngroups
        else:
            return self.plan_ngpus

    @property
    def max_bucket_size_bytes(self) -> Optional[int]:
        return int(self.reducer_bucket_cap_mb * 1024 * 1024) \
            if self.reducer_bucket_cap_mb \
            else None

    @property
    def num_scale_units(self) -> int:
        """
        Get the number of scale units, which is `runtime_ngpus // plan_ngpus`.
        """
        return self.runtime_ngpus // self.plan_ngpus

    def get_sync_group(self) -> Tuple[List[int], torch.distributed.ProcessGroup]:
        """
        Get sync group for the current rank.
        The sync group is a group of ranks that have exactly the same weights, but different inputs,
        so they should synchronize with each other to get the whole gradients/loss/etc.

        Please note if sync groups haven't been created, it will create them.
        So it will deadlock if only some of ranks call this function.

        Returns:
            Tuple[List[int], torch.distributed.ProcessGroup]: return the rank list of the group and its torch.distributed group
        """
        rank = torch.distributed.get_rank()
        # create all groups
        plan_ngpus = self.plan_ngpus
        runtime_ngpus = self.runtime_ngpus
        DeviceGroup().get_groups([
            list(range(i, runtime_ngpus, plan_ngpus)) for i in range(plan_ngpus)
        ])
        rank_list = list(range(rank % plan_ngpus, runtime_ngpus, plan_ngpus))
        return rank_list, DeviceGroup().get_group(rank_list)

    @classmethod
    def safe_dump_to_file(cls, cfg: 'ComputeConfig', file: Union[str, Path]) -> None:
        """
        torch.save(cfg) is not safe when we change the fields of ComputeConfig.
        So we should use this method to save the config.
        """
        torch.save(asdict(cfg), file)

    @classmethod
    def safe_load_from_file(cls, file: Union[str, Path], return_none_on_error=True) -> Optional['ComputeConfig']:
        """
        Load the config from file.
        `return_none_on_error` controls the behaivor when the file not exists or failed to load.
        If `return_none_on_error` is True, will return None when failed to load.
        If `return_none_on_error` is False, will raise when failed to load.
        """
        if Path(file).exists():
            try:
                cfg = torch.load(file, weights_only=False)
                if isinstance(cfg, dict): # in old version, we save the object directly (not save as dict)
                    # this can raise if cfg has extra keys.
                    # which means some fields of ComputeConfig has been removed(we should avoid this).
                    # in this case, we just return None.
                    return cls(**cfg)
                return cfg
            except Exception as e:
                if not return_none_on_error:
                    raise
                logger.warning(f"Failed to load ComputeConfig with error {str(e)}.")
        elif not return_none_on_error:
            raise FileNotFoundError(f"Failed to load compute config from {file}. File not found.")
        return None

    @classmethod
    def safe_equals(cls, a: Optional['ComputeConfig'], b: Optional['ComputeConfig']) -> bool:
        """
        Return False if a and b are from incompatible version of ComputeConfig
        This is only for backward compatibility, and will be removed in future
        and can use `==` when we save dict version of ComputeConfig to file.
        """
        try:
            return a == b
        except AttributeError:
            logger.warning("Failed to compare ComputeConfig. They are incompatible.")
            return False


@contextmanager
def _flags(flags, /, **kwargs):
    old_flags = {}
    for k, v in kwargs.items():
        old_flags[k] = getattr(flags, k)
        setattr(flags, k, v)
    try:
        yield
    finally:
        for k, v in old_flags.items():
            setattr(flags, k, v)


def _compile_flags(compute_config: ComputeConfig):
    return _flags(
        CompileFlag,
        async_reducer=compute_config.use_async_reducer, reducer_op='sum',
        max_reducer_bucket=compute_config.max_bucket_size_bytes,
        async_comm=compute_config.use_async_comm,
        pipeline_deallocate_outputs=compute_config.pipeline_deallocate_outputs,
        use_zero=compute_config.use_zero,
        zero_ngroups=compute_config.zero_ngroups,
        zero_use_reduce_scatter=compute_config.zero_use_reduce_scatter,
        trace_strategy=compute_config.trace_strategy,
        zero_param_level_sharding=compute_config.zero_param_level_sharding,
        reducer_replicated_params=compute_config.reducer_replicated_params,
        reducer_none_grad=compute_config.reducer_none_grad,
        use_fbw=compute_config.use_fbw,
    )


def _runtime_flags(**kwargs):
    return _flags(RuntimeFlag, **kwargs)


def _to_cpu(val: Any, requires_grad: Optional[bool] = None) -> Any:
    """
    Complex to CPU
    Recursively move the input to CPU.
    Args:
        val (Any): the input value
        requires_grad (Optional[bool]): whether the returned tensor requires grad.
            If it is None, will keep the same as the input tensor.
    """
    if isinstance(val, tuple):
        return tuple(_to_cpu(t, requires_grad) for t in val)
    if isinstance(val, list):
        return list(_to_cpu(t, requires_grad) for t in val)
    if isinstance(val, dict):
        return {_to_cpu(key, requires_grad):_to_cpu(val, requires_grad) for key, val in val.items()}
    if isinstance(val, set):
        return {_to_cpu(t, requires_grad) for t in val}
    if isinstance(val, torch.Tensor):
        if requires_grad is None:
            requires_grad = val.requires_grad
        else:
            requires_grad = requires_grad and (val.is_floating_point() or val.is_complex())
        return copy_dynamic(val, val.detach().clone().cpu().requires_grad_(requires_grad))
    return val


def _contains_uncommutable_data(ir_outputs: Any):
    """
    only IRObject (but not IRTensor) is not commutable between gpus.
    """
    if isinstance(ir_outputs, (tuple, list)):
        return any(_contains_uncommutable_data(t) for t in ir_outputs)
    elif isinstance(ir_outputs, dict):
        return any(_contains_uncommutable_data(k) or _contains_uncommutable_data(v) for k, v in ir_outputs.items())
    elif isinstance(ir_outputs, IRTensor):
        return False
    elif isinstance(ir_outputs, IRObject):
        return True
    return False


def _get_full_qualified_name(obj: Any) -> str:
    """Get full qualified name of an object"""
    if inspect.isclass(obj):
        return obj.__module__ + '.' + obj.__qualname__
    return obj.__module__ + '.' + obj.__class__.__qualname__


def _add_gen_savedir_to_syspath(gen_savedir: str) -> Path:
    gen_savedir = Path(gen_savedir).resolve()
    gen_savedir.mkdir(parents=True, exist_ok=True)
    if str(gen_savedir) not in sys.path:
        sys.path.insert(0, str(gen_savedir))
    return gen_savedir


def _is_any_gencode_loaded(namespace: str) -> bool:
    """Check if a module is loaded"""
    for m in list(sys.modules.values()):  # list() to avoid mulitple thread confliction
        # m.__name__ doesn't always work as some module doesn't have __name__ attribute.
        if getattr(m, '__name__', '').startswith(namespace + '.' + _GENCODE_FILE_PREFIX):
            return True
    return False


def _get_arg_default_values(fn) -> Dict[str, Any]:
    args = inspect.signature(inspect.unwrap(fn))
    return {k: v.default for k, v in args.parameters.items()}


def _clean_files(_dir: Path, pattern = '*') -> None:
    """
    Clean files of a directory. No directories will be removed.
    """
    for f in _dir.glob(pattern):
        if f.is_file():
            f.unlink()


def _broadcast_single_value(src_rank, group, obj=None):
    sent_obj = [obj]
    torch.distributed.broadcast_object_list(
        sent_obj,
        src=src_rank,
        group=group,
    )
    return sent_obj[0]


_DEFAULT_INSTANCE_NAME = '_'
_GENCODE_FILE_PREFIX = 'gencode'
_GENCODE_FILE_TEMPLATE = _GENCODE_FILE_PREFIX + '{}.py'  # 'gencode{}.py'
_PARALLEL_MODULE_NAMESPACE = '_parallel_modules'
_GRAPH_DUMP_FILE = 'graph.ckp'
_FORWARD_ARGS_DUMP_FILE = 'forward_args.pkl'


class ReuseType(Enum):
    """The reuse type"""
    MATCH = 'match'        # reuse if present and match, error if present but not match, generate if not present.
    OVERRIDE = 'override'  # no reuse, everything will be regenerated.
    MOO = 'moo'            # (short for match or override)reuse if present and match, generate if not match or not present.
    GRAPH = 'graph'        # reuse graph only if present and match, generate otherwise.


class BroadcastGenFilesStrategy(Enum):
    """
    The broadcast strategy for generated files.
    Only new generated files can be broadcasted.
    The files includes:

    1. config file: compute config (compute_config.pt)
    2. trace files: graph dump (graph.ckp), forward args dump(forward_args.pkl),
       origin module metadata (origin_module_metadata.pt), init weights file(fullmodel.pt.*),
       non-persistent buffer file (npbuffer.pt),
       param name mapping (dist_param_map.pt)
    3. code: generated code files (gencode*.py)

    Reused files will not be broadcasted with any of the following options.
    """

    # nothing will be broadcasted.
    # You need to do it by yourself or the generated files are saved in a shared directory (like azure blob).
    NONE = 'none'

    # broadcast all new generated files to all nodes.
    # This is useful when you want to run the same code on all nodes.
    # please note the init weight files can be huge.
    ALL = 'all'

    # broadcast all new generated files except init weights (fullmodel.pt.*, npbuffer.pt).
    # Without weights,
    # you can only construct parallel modules that have no non-persistent buffers with `init_params=False`.
    # Non-persistent buffers (npbuffer.pt) are also excluded because they are
    # part of the model weights. You can then
    # 1. Load the weights from a checkpoint file with `module.load_state_dict` or `load_merged_state_dict`
    # 2. Or you can use `broadcast_weights` to get the weights from the workers in node0.
    #    (local world size should be bigger than plan_ngpus)
    #    `broadcast_weights` will also broadcast non-persistent buffers and mark them as initialized.
    NO_WEIGHTS = 'no_weights'

    # broadcast the new generated code (gencode*.py) and compute_config.pt only.
    # It's your responsibility to make sure other necessary files are available on all nodes.
    CODE = 'code'


class RegenStatus(Enum):
    NONE = 'none'   # nothing is regenerated.
    ALL = 'all'     # everything is regenerated, including graph and code
    CODE = 'code'   # only code is regenerated.
    ERROR = 'error' # error occurs during generation.


def _prepare_namespace(
        gen_savedir: str,
        module_or_module_class: Union[Type[torch.nn.Module], torch.nn.Module],
        instance_name: Optional[str] = None,
) -> Tuple[str, Path]:
    gen_savedir = _add_gen_savedir_to_syspath(gen_savedir)

    instance_name = instance_name or _DEFAULT_INSTANCE_NAME
    instance_name = instance_name.strip('.') if instance_name else ''
    instance_namespace = f'.{instance_name}' if instance_name else ''
    namespace = f'{_PARALLEL_MODULE_NAMESPACE}.{_get_full_qualified_name(module_or_module_class)}{instance_namespace}'

    outdir = gen_savedir / Path(namespace.replace('.', '/').strip('/'))
    outdir.mkdir(parents=True, exist_ok=True)

    return namespace, outdir


def _prepare_and_check_reusable(
        gen_savedir: str,
        module_or_module_class: Union[Type[torch.nn.Module], torch.nn.Module],
        compute_config: ComputeConfig,
        instance_name: Optional[str] = None,
        reuse: ReuseType = ReuseType.MATCH,
    ) -> Tuple[str, bool]:
    """
    Prepare the output directory for code generation, and also check if the existing code is reusable.

    Args:
        gen_savedir (str): the directory to save generated code
        module_or_module_class (Union[Type[torch.nn.Module], torch.nn.Module]): the original module or module class
        compute_config (ComputeConfig): the environment resource
        instance_name (Optional[str]): the instance name of the generated module. If it is None, will use the default name.
        reuse (ReuseType): specify which part can be reused.

    Returns:
        Tuple[str, bool]: the output directory and whether the existing code is reusable.

    Raises:
        RuntimeError: if the existing code is not reusable,
            will raise RuntimeError if the code is not reusable but the module is already loaded.
    """
    namespace, outdir = _prepare_namespace(gen_savedir, module_or_module_class, instance_name)

    # decision matrix for code generation
    # reuse flag | dir condition(imported, empty, match, unmatched) | action
    # ---------------------------------------------------------
    #   OVERRIDE   | empty           | generate
    #   OVERRIDE   | imported        | raise error
    #   OVERRIDE   | whatever match  | generate
    #   OVERRIDE   | unmatch         | generate
    #   GRAPH      | empty           | generate
    #   GRAPH      | imported        | raise error
    #   GRAPH      | graph match     | reuse graph, and regenerate code
    #   GRAPH      | all match       | reuse graph, and regenerate code
    #   GRAPH      | unmatch         | generate
    #   MATCH      | empty           | generate
    #   MATCH      | match           | reuse(do nothing)
    #   MATCH*     | whatever unmatch| raise error (except when there's no python source code, see below)
    #   MATCH      | imported        | doesn't matter
    #   MOO        | empty           | generate
    #   MOO        | match           | reuse(do nothing)
    #   MOO        | match graph     | reuse graph, and regenerate code
    #   MOO        | imported        | raise error if whatever unmatch
    #  *: The precondition for `except` part is the compute config should match.
    #     you can take it as a continous operation after a failed generation.
    reusable = False
    config_file = outdir / ParallelModule.COMPUTE_CONFIG_FILE
    old_config: Optional[ComputeConfig] = ComputeConfig.safe_load_from_file(config_file)
    is_config_match = ComputeConfig.safe_equals(old_config, compute_config)
    is_graph_config_match = old_config is not None and old_config.graph_config == compute_config.graph_config
    trace_meta_files = [outdir / FxModuleParser.ATTR_MAP_FILE]
    if compute_config.param_init_strategy == ParamInitStrategy.FILE:
        trace_meta_files.append(outdir / FxModuleParser.ATTR_CONTENT_FILE_0)
    if compute_config.param_init_strategy != ParamInitStrategy.SHARD:
        trace_meta_files.append(outdir / FxModuleParser.NON_PERSISTENT_BUFFER_FILE)

    def _clean_old_attr_map_files() -> None:
        _clean_files(outdir, f'{ParallelModule.ATTR_META_FILE_PREFIX}[0-9]*.pkl')

    if reuse == ReuseType.MATCH or reuse == ReuseType.MOO:
        # check if the module is already generated
        # The code is complete either as one file per runtime rank, or as one file per plan device
        # shared by all scale units (see `_gencode`).
        existing_gencode_files = set(outdir.glob(f'{_GENCODE_FILE_PREFIX}[0-9]*.py'))
        is_gencode_complete = existing_gencode_files in (
            {outdir / _GENCODE_FILE_TEMPLATE.format(rank) for rank in range(compute_config.runtime_ngpus)},
            {outdir / _GENCODE_FILE_TEMPLATE.format(rank) for rank in range(compute_config.plan_ngpus)},
        )
        expected_output_files = list(trace_meta_files)
        expected_output_files.append(config_file)
        expected_output_files.append(outdir / _GRAPH_DUMP_FILE)
        expected_output_files.append(outdir / _FORWARD_ARGS_DUMP_FILE)
        expected_output_files.append(outdir / ParallelModule.ORIGIN_MODULE_METADATA_FILE)
        index_file = outdir / FxModuleParser.ATTR_CONTENT_INDEX_FILE
        if index_file.exists():
            expected_output_files.append(index_file)

        existing_attr_map_files = set(outdir.glob(f'{ParallelModule.ATTR_META_FILE_PREFIX}*.pkl'))

        def _has_attr_map_file() -> bool:
            deprecated_attr_map_files = [
                outdir / ParallelModule.ATTR_META_FILE_TEMPLATE.format(rank)
                for rank in range(compute_config.runtime_ngpus)
            ]
            new_attr_map_file = outdir / ParallelModule.ATTR_META_MERGED_FILE
            return (
                    len(existing_attr_map_files) == 1
                    and new_attr_map_file.exists()
                ) or (
                    len(existing_attr_map_files) == len(deprecated_attr_map_files)
                    and all(f.exists() for f in deprecated_attr_map_files)
                )

        existing_output_files = [
            f for f in outdir.glob('*')
            if f.is_file() and (  # just take fullmodel.pt.0 to compare
                not f.name.startswith(FxModuleParser.ATTR_CONTENT_FILE_STEM)
                or f.name in (
                    FxModuleParser.ATTR_CONTENT_FILE_0,
                    FxModuleParser.ATTR_CONTENT_INDEX_FILE,
                )
            ) and f not in existing_attr_map_files  # will manually check the attr map files
        ]

        if existing_output_files:
            if is_config_match \
                and is_gencode_complete \
                and all([output_file.exists() for output_file in expected_output_files]) \
                and len(existing_output_files) == len(expected_output_files) + len(existing_gencode_files) \
                and _has_attr_map_file():
                reusable = True  # everything is matched.
            elif is_config_match \
                and all(f.suffix != '.py'  for f in existing_output_files):
                # No python source code is generated.
                # which means its last generation failed.
                # in this case, we can reuse the same directory safely.
                logger.info(f'Output directory {outdir} is not empty. '
                            f'But no python source code is present. '
                            f'Will reuse the directory and the graph dump if present.')
                _clean_old_attr_map_files()
                # we have to trace the graph again if not all meta files are present.
                if not all([meta_file.exists() for meta_file in trace_meta_files]):
                    _clean_files(outdir)
            elif reuse == ReuseType.MATCH:
                raise RuntimeError(f'Output directory {outdir} is not empty. '
                                   f'And the existing files do not match with current config. '
                                   f'You can remove the directory and try again, '
                                   f'or set reuse to ReuseType.NONE/ReuseType.OVERRIDE to regenerate the code.')
            else:
                assert reuse == ReuseType.MOO
                if _is_any_gencode_loaded(namespace):
                    raise RuntimeError(f'Output directory {outdir} is already loaded. '
                                       f'You can not override a loaded module.')
                elif is_graph_config_match and all(meta_file.exists() for meta_file in trace_meta_files):
                    # reuse the graph dump
                    _clean_files(outdir, '*.py')
                    _clean_old_attr_map_files()
                else:
                    _clean_files(outdir)
    else:
        # check if the module is already loaded
        if _is_any_gencode_loaded(namespace):
            raise RuntimeError(f'Output directory {outdir} is already loaded. '
                               f'You can not override a loaded module.')
        # clear existing generated files
        if reuse == ReuseType.OVERRIDE \
            or not is_graph_config_match \
            or not all([meta_file.exists() for meta_file in trace_meta_files]):
            # we have to trace the graph again if not all meta files are present even when reuse=graph.
            _clean_files(outdir)
        else:
            # graph dumps are not deleted.
            _clean_files(outdir, '*.py')
            _clean_old_attr_map_files()

    if not reusable and compute_config.param_init_strategy == ParamInitStrategy.SHARD:
        _clean_files(outdir, FxModuleParser.NON_PERSISTENT_BUFFER_FILE)
    return outdir, reusable


def _gen_graph(
    module: torch.nn.Module,
    dummy_forward_args: dict,
    outdir: Path,
    constant_folding: bool,
    end2end_mode: bool = False,
    inference_only: bool = False,
    autoset_requires_grad: bool = True,
    save_level: parser.AttrSaveLevel = parser.AttrSaveLevel.ALL,
):
    # reset environment
    IDGenerator().clear()
    disable_global_graph()

    # only move real parameters to CPU, meta parameters remain as they are
    place_real_tensors_to_cpu(module)
    forward_args_default = _get_arg_default_values(module.forward)
    for v in forward_args_default.values():
        if v is not inspect.Parameter.empty and not isinstance(v, (int, str, float, bool, type(None))):
            raise ValueError(f"Default value type {type(v)} of forward args is not supported.")

    # generate fx graph
    dummy_forward_args = _to_cpu(
        dummy_forward_args,
        # in end2end mode, we don't need gradients for inputs
        # in normal mode, we assume all inputs require gradients
        # so it can connect to other parts of the graph correctly
        requires_grad=not end2end_mode if autoset_requires_grad else None
    )
    fx_graph = parser.to_fx_graph(module, dummy_forward_args)

    # generate ir logic graph
    graph = parser.to_ir_graph(
        fx_graph, dummy_forward_args, outdir, constant_folding,
        save_level=save_level,
    )

    # generate dummy inputs for logic graph
    # that is, generate IRObject/IRFullTensor for fx graph dummy input
    fx_input_nodes = [node for node in fx_graph.graph.nodes if node.op == 'placeholder']
    # the inputs of graph is different with original forward args
    # so we get the real forward args from fx inputs
    forward_args = {
        node.target: forward_args_default.get(node.target, inspect.Parameter.empty)
        for node in fx_input_nodes
    }

    if end2end_mode:
        # in end2end mode, we must use dataloader as the first argument of forward
        # we assume the first argument of forward is the data sample (which is a requirement in our doc)
        graph.use_dataloader_input()

        # we require the first output is the loss
        ir_loss = graph.output(0)
        if not isinstance(ir_loss, IRTensor) or ir_loss.shape != (1,):
            # internally scalar tensor will be reshaped to (1,) in IRGraph
            raise RuntimeError(f"Loss can only be scalar tensor but got {ir_loss.shape if isinstance(ir_loss, IRTensor) else ir_loss}")
    else:
        ir_loss = None

    # we generate backward nodes and setup gradient tensors here
    # forward nodes are done when we trace the model
    if not inference_only:
        graph.backward(ir_loss)
    else:
        graph.no_backward()

    return graph, forward_args


def _gen_rank_code(
    mgener: ModuleCodeGen,
    sgener: Optional[ScheduleCodeGen],
    compute_config: ComputeConfig,
    forward_args: Dict[str, Any],
    compile_flags: Dict[str, Any],
    rank: int,
    outfile: str,
) -> Tuple[int, Dict[str, Any]]:
    attr_meta_map = {}
    with _flags(CompileFlag, **compile_flags):
        mgener.gen(
            rank,
            forward_args=forward_args,
            outfile=outfile,
            attach=False,
            as_parallel_module=True,
            end2end_mode=compute_config.use_end2end,
            out_attr_meta_map=attr_meta_map,
        )
        if sgener is not None:
            sgener.gen(
                device=rank,
                outfile=outfile,
                attach=True,
            )
    return rank, attr_meta_map[rank]


_GenRankCodeArgs = Tuple[
    ModuleCodeGen,
    Optional[ScheduleCodeGen],
    ComputeConfig,
    Dict[str, Any],
    Dict[str, Any],
]
_gen_rank_code_worker_args: Optional[_GenRankCodeArgs] = None


def _init_gen_rank_code_worker(dilled_codegen: bytes) -> None:
    global _gen_rank_code_worker_args
    with recursion_limit(DILL_RECURSION_LIMIT, increase_only=True):
        _gen_rank_code_worker_args = IR.loads(dilled_codegen)


def _gen_rank_code_worker(
        rank: int,
        outfile: str,
) -> bytes:
    if _gen_rank_code_worker_args is None:
        raise RuntimeError('Code generation worker is not initialized')
    with recursion_limit(DILL_RECURSION_LIMIT, increase_only=True):
        return dill.dumps(_gen_rank_code(*_gen_rank_code_worker_args, rank, outfile))


def _gencode(
        module_or_module_class: torch.nn.Module,
        dummy_forward_args: Dict[str, Any],
        pas_policy: Callable[[IRGraph, ComputeConfig], IRGraph],
        compute_config: ComputeConfig,
        outdir: Path,
        *,
        module_dtype:  Optional[torch.dtype] = None,
        module_fn: Optional[Callable[[], torch.nn.Module]] = None,
        autoset_requires_grad: bool = True,
        max_workers: int = 1,
    ) -> RegenStatus:
    """
    Generate parallel module source code from a torch module, and save it to file.
    Generated module will be save according to its full qualified name.

    If you want to save multiple instances of the same module,
    you can specify the instance_name to distingish them.

    For example, if the module is `torchscale.x.y`, then the generated module will be save to
    `gen_savedir/_parallel_modules/torchscale/x/y/instance_name`.

    Args:
        module (torch.nn.Module): the module to be compiled
        dummy_forward_args (Dict[str, Any]): the dummy input for the module forward
        pas_policy (Callable[[IRGraph, ComputeConfig], IRGraph]): the pas policy
        compute_config (ComputeConfig): the environment resource
        outdir (Path): the directory to save generated code
        module_dtype (Optional[torch.dtype]): the dtype of the module. Keep as it is when it is None.
        module_fn (Optional[Callable[[], torch.nn.Module]]): the function to create the module. Will use __init__ if it is None.
        autoset_requires_grad (bool): whether to automatically set the requires_grad of input tensors.
        max_workers (int): the maximum number of worker processes to use.
            When max_workers is 1, code generation will be done in the main process.
            When max_workers is greater than 1, the caller must use an import-safe entry
            point guarded by ``if __name__ == '__main__':`` because workers use spawn.
    Returns:
        RegenStatus: which part is regenerated.
    """

    if not isinstance(max_workers, int):
        raise TypeError(f"max_workers must be an int, but got {type(max_workers).__name__}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, but got {max_workers}")

    graph_ckp = outdir / _GRAPH_DUMP_FILE
    forward_args_ckp = outdir / _FORWARD_ARGS_DUMP_FILE
    origin_module_metadata_ckp = outdir / ParallelModule.ORIGIN_MODULE_METADATA_FILE
    ret = RegenStatus.NONE
    if not graph_ckp.exists() or not forward_args_ckp.exists() or not origin_module_metadata_ckp.exists():
        is_module_class = inspect.isclass(module_or_module_class)
        ret = RegenStatus.ALL
        if is_module_class:
            try:
                if module_fn is None:
                    # it should only have 1 `self` parameter
                    if len(inspect.signature(module_or_module_class.__init__).parameters) > 1:
                        raise ValueError("Module class __init__ should be parameter-free.")
                if compute_config.trace_strategy == 'meta':
                    # Capture the construction instead of running it: parameters and buffers come out
                    # as meta tensors, so tracing never materializes the full model. Shard initialization
                    # (required by the meta strategy) replays the same construction per rank at runtime,
                    # so the concrete values are not needed here. The capture replays the few constructor
                    # operations that need real data on cpu, the device the tracing stage constructs on,
                    # so compilation works without a GPU.
                    with DeferredInitialization(device='cpu'):
                        module = create_init_module(
                            module_or_module_class, module_fn, module_dtype,
                            seed=compute_config.param_init_seed,
                        )
                else:
                    with torch.device('cpu'):
                        module = create_init_module(
                            module_or_module_class, module_fn, module_dtype,
                            seed=compute_config.param_init_seed,
                        )
            except Exception as e:
                raise RuntimeError(f"Error when creating module instance.") from e
        else:
            module = module_or_module_class
            if module_dtype is not None:
                module = module.to(dtype=module_dtype)

        if any(isinstance(m, CubeModule) for m in module.modules()):
            raise RuntimeError('Parallel modules can not be nested.')

        if has_meta_tensors(module):
            if not is_module_class:
                # a supplied instance is the weight source at runtime; a meta instance has no values
                raise ValueError(
                    "A module instance on the meta device has no weight values. Pass the module class "
                    "(or module_fn) so it is constructed under capture, or an instance with real weights."
                )
            # only the meta trace strategy can execute a meta module (and it implies shard initialization,
            # the only one that needs no weight values at compile time, see ComputeConfig)
            if compute_config.trace_strategy != 'meta':
                raise ValueError(
                    f"A module on the meta device requires trace_strategy='meta', got {compute_config.trace_strategy!r}."
                )

        # save origin module metadata
        meta_info = OriginModuleMetadata(
            origin_param_names=[name for name, _ in module.named_parameters()],
            origin_state_dict_names=list(module.state_dict().keys()),
            origin_shared_param_names=get_shared_params(module),
        )
        torch.save(meta_info, origin_module_metadata_ckp)

        with wrapnn(module, restore=not is_module_class) as wrapped_module:
            graph, forward_args = _gen_graph(
                wrapped_module, dummy_forward_args, outdir,
                constant_folding=compute_config.constant_folding, end2end_mode=compute_config.use_end2end,
                inference_only=compute_config.inference_only,
                autoset_requires_grad=autoset_requires_grad,
                save_level={
                    ParamInitStrategy.FILE: parser.AttrSaveLevel.ALL,
                    ParamInitStrategy.FULL: parser.AttrSaveLevel.MN,
                    ParamInitStrategy.SHARD: parser.AttrSaveLevel.M,
                }[compute_config.param_init_strategy],
            )

        graph.dump(graph_ckp)
        torch.save(forward_args, forward_args_ckp)

        if is_module_class:
            del module
    else:
        ret = RegenStatus.CODE
        logger.info(f"Reuse graph dump in {outdir}")
        graph = IRGraph.load(graph_ckp)
        forward_args = torch.load(forward_args_ckp, weights_only=False)

    graph = pas_policy(graph, compute_config)
    if not isinstance(graph, IRGraph):
        raise RuntimeError("Expected policy return IRGraph")
    _check_zero3_schedule(graph, compute_config)

    # check assignment
    for node in graph.nodes(flatten=True):
        # skip graph anchor: will be removed
        # skip multiref and IRPyFunc: they will be managed by system
        if isinstance(node, IRGraphAnchor) or node.name == 'multiref':
            continue
        if isinstance(node, IRPyFunc):
            continue
        if isinstance(node, IRBpOperation) and node.mirror.name == 'multiref':
            continue
        if len(node.device) == 0:
            raise RuntimeError(f"Node {node} device is not set")
    # anchor node removed in gener
    graph = IRAdapterGener.gen(graph, cost_fn=None)
    # `graph.sched` can be a single `SchedulePlan` or a `Dict[int, SchedulePlan]`
    # (one plan per number of micro-batches) when multiple schedulers are enabled.
    if graph.sched is not None:
        for sched_plan in (
            [graph.sched] if not isinstance(graph.sched, dict) else graph.sched.values()
        ):
            sched_plan.apply()

    if isinstance(graph.sched, SchedulePlan):
        execplan = ExecutionPlan.from_schedplan(graph.sched)
    elif isinstance(graph.sched, dict):
        # generate an independent execution plan for each schedule plan.
        # `from_schedplan` does not mutate the shared graph, so this is safe.
        execplan = {
            nmicros: ExecutionPlan.from_schedplan(sched_plan)
            for nmicros, sched_plan in graph.sched.items()
        }
    else:
        execplan = ExecutionPlan.from_graph(graph)

    execplan = DiffFusion.apply(execplan)
    # plan pass for computation grouping
    if not graph.sched:
        execplan = Grouping.apply(execplan)

    # for a dict of execution plans (multiple schedulers), the module (non-schedule)
    # code is identical across plans because they share the same graph, so we use a
    # representative execution plan to generate the module code.
    repr_execplan = first(execplan.values()) if isinstance(execplan, dict) else execplan

    # code generation
    if compute_config.use_end2end and len(repr_execplan.graph.device) != compute_config.plan_ngpus:
        raise ValueError("End-to-end schedules require all plan ranks to be active")

    # Ranks at the same position of different scale units run the same code up to a rank
    # offset, so one file is generated per plan device and shared by all scale units
    # (`_load_parallel_module_class` maps a rank to its file), unless the graph uses a
    # legacy `emit_fn` that hard-codes runtime ranks.
    legacy_signatures = graph.legacy_emit_signatures()
    share_scale_unit_code = not legacy_signatures
    if legacy_signatures:
        logger.warning(
            f"Operators {legacy_signatures} are registered with an emit_fn of the legacy signature "
            f"(node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs), which hard-codes runtime ranks. "
            f"Module code will be generated for each of the {compute_config.runtime_ngpus} ranks instead of "
            f"being shared across scale units. Switch the emit_fn to (node, args, kwargs, ctx: EmitContext) "
            f"to speed up code generation."
        )
    mgener = ModuleCodeGen(
        repr_execplan, compute_config.runtime_ngpus,
        plan_ndevs=compute_config.plan_ngpus,
        share_scale_unit_code=share_scale_unit_code,
    )
    gen_ngpus = compute_config.plan_ngpus if share_scale_unit_code else compute_config.runtime_ngpus
    sgener = None
    attr_merged_meta_map = {}
    if compute_config.use_end2end:
        sgener = ScheduleCodeGen(execplan, compute_config.runtime_ngpus)

    # this is necessary because we are using `spawn`,
    # and need to pass the compile flags to the child processes
    # Currently we assume only two global configs are needed in codegen:
    # 1. CompileFlag (passed explicitly to _gen_rank_code)
    # 2. CustomizedOps.kOpEmit (is cached in nnscaler.codegen.frontend_mapping.Sign2EmitRule)
    # IDGenerator state is ignored,because it doesn't affect codegen
    # TODO: Are there more global configs?
    #      `fork` can keep all global state, but python doesn't recommend it for CUDA/PyTorch,
    #       and `spawn` is more robust.
    compile_flags = {
        name: value
        for name, value in vars(CompileFlag).items()
        if not name.startswith('_')
    }

    codegen_args = (mgener, sgener, compute_config, forward_args, compile_flags)
    rank_args = [
        (rank, str(outdir / _GENCODE_FILE_TEMPLATE.format(rank)))
        for rank in range(gen_ngpus)
    ]
    if max_workers == 1 or gen_ngpus == 1:
        rank_results = [_gen_rank_code(*codegen_args, *rank_arg) for rank_arg in rank_args]
    else:
        # pickle doesn't work for graph/codegen objects, so use dill for worker payloads.
        # ExecutePlan is too complex. default recursion limit is too low for dill to serialize it.
        # Codegen reads `IRObject.device`, which comes from `IRObject.cell`, so the cells are kept.
        with recursion_limit(DILL_RECURSION_LIMIT, increase_only=True):
            dilled_codegen = IR.dumps(codegen_args)
        # Avoid inheriting parent CUDA/PyTorch runtime state through fork.
        mp_context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp_context,
            initializer=_init_gen_rank_code_worker,
            initargs=(dilled_codegen,),
        ) as executor:
            futures = [
                executor.submit(_gen_rank_code_worker, *rank_arg)
                for rank_arg in rank_args
            ]
            rank_results = [dill.loads(future.result()) for future in futures]

    attr_merged_meta_map.update(rank_results)

    for rank in range(compute_config.plan_ngpus, gen_ngpus):
        assert attr_merged_meta_map[rank] == attr_merged_meta_map[rank % compute_config.plan_ngpus], \
            f"Rank {rank} and rank {rank % compute_config.plan_ngpus} " \
            f"should have the same attribute map, " \
            f"but got {attr_merged_meta_map[rank]} and {attr_merged_meta_map[rank % compute_config.plan_ngpus]}."

    with open(outdir / ParallelModule.ATTR_META_MERGED_FILE, 'wb') as f:
        pickle.dump([attr_merged_meta_map[rank] for rank in range(compute_config.plan_ngpus)], f)

    return ret


def _load_parallel_module_class(
    module_class: Type[torch.nn.Module],
    *,
    gen_savedir: Union[str, Path] = './.nnscaler',
    instance_name: Optional[str] = None,
    rank: Optional[int] = None,
    compute_config: Optional[ComputeConfig] = None,
) -> Type[ParallelModule]:
    """
    Load the generated parallel module class, with train_step and infer_step assigned as member function..


    Please note that the parallel module class should be generated beforehand by _gencode().

    Args:
        module_class (Type[torch.nn.Module]): the original module class
        gen_savedir (Union[str, Path]): the directory to load generated code
        instance_name (Optional[str]): the instance name of the generated module. If it is None, will use the default name.
        rank (Optional[int]): the rank of the module. If it is None, will get the rank from torch.distributed.get_rank().
            This option is only useful for debugging or writing pre/post-processing tools.
            when you need to load the generated module in a non-torchrun environment.
        compute_config (Optional[ComputeConfig]): the compute config the module was generated with.
            If it is None, will load it from the generated directory.
    Returns:
        Type[ParallelModule]: the generated module class
    """
    rank = torch.distributed.get_rank() if rank is None else rank
    namespace, outdir = _prepare_namespace(gen_savedir, module_class, instance_name)
    module_name = f'{namespace}.{Path(_GENCODE_FILE_TEMPLATE.format(rank)).stem}'
    if (outdir / _GENCODE_FILE_TEMPLATE.format(rank)).exists():
        gen_imported = importlib.import_module(module_name)
    else:
        # The code is shared by all scale units: rank `r` runs the file of plan device
        # `r % plan_ngpus`. It is loaded under the rank's own module name so that every
        # rank gets a distinct class (several ranks may be loaded in one process, e.g. in tests).
        gen_imported = sys.modules.get(module_name)
        if gen_imported is None:
            if compute_config is None:
                compute_config = ComputeConfig.safe_load_from_file(
                    outdir / ParallelModule.COMPUTE_CONFIG_FILE, return_none_on_error=False
                )
            shared_file = outdir / _GENCODE_FILE_TEMPLATE.format(rank % compute_config.plan_ngpus)
            if not shared_file.is_file():
                raise FileNotFoundError(f"Generated code for rank {rank} is not found in {outdir}")
            spec = importlib.util.spec_from_file_location(module_name, shared_file)
            gen_imported = importlib.util.module_from_spec(spec)
            # Mock the module name in sys.modules
            # So every rank gets a distinct module in sys.modules,
            # even if they share the same file.
            sys.modules[module_name] = gen_imported
            try:
                spec.loader.exec_module(gen_imported)
            except BaseException:
                # like the import machinery, don't leave a half-initialized module behind
                sys.modules.pop(module_name, None)
                raise
        # A shared file leaves `rank` as None.
        # A file that bakes in another rank belongs to an incomplete per-rank layout
        # (e.g. some files were removed by hand), and its hard-coded communication ranks
        # would be wrong for this rank.
        baked_rank = gen_imported.GenModel.rank
        if baked_rank is not None and baked_rank != rank:
            sys.modules.pop(module_name, None)
            raise RuntimeError(
                f"Generated code in {outdir} is incomplete: rank {rank} would run the code generated "
                f"for rank {baked_rank}. Please regenerate it with reuse='override'."
            )

    parallel_module_class = gen_imported.GenModel
    parallel_module_class.rank = rank
    # rewrite class name and module name
    parallel_module_class.__name__ = module_class.__name__
    parallel_module_class.__qualname__ = module_class.__qualname__
    # parallel_module_class.__module__ = module_class.__module__
    parallel_module_class.__orig_module_class__ = module_class  # save the original module class
    # override train_step and infer_step only if they are defined in the generated module (end2end module only)
    parallel_module_class.runtime_version = getattr(gen_imported, 'runtime_version', None)
    parallel_module_class._train_step = getattr(gen_imported, '_train_step', parallel_module_class._train_step)
    parallel_module_class._infer_step = getattr(gen_imported, '_infer_step', parallel_module_class._infer_step)
    return parallel_module_class


def parallelize(
    module_or_module_class: Union[torch.nn.Module, Type[torch.nn.Module]],
    dummy_forward_args: Dict[str, Any],
    pas_policy: Union[
        str,
        os.PathLike,
        Callable[[IRGraph, ComputeConfig], IRGraph],
        Callable[[IRGraph, ComputeConfig], Iterable[policies.OpPlan]]
    ],
    compute_config: ComputeConfig,
    *,
    gen_savedir: Union[str, Path] = './.nnscaler',
    reuse: Union[ReuseType, str] = ReuseType.MATCH,
    instance_name: Optional[str] = None,
    load_module: bool = True,
    module_dtype:  Optional[torch.dtype] = None,
    module_fn: Optional[Callable[[], torch.nn.Module]] = None,
    init_module_params: bool = True,
    build_module_buckets: bool = True,
    broadcast_strategy: Union[str, BroadcastGenFilesStrategy] = 'none',
    autoset_requires_grad: bool = True,
    max_workers: int = 1,
) -> Union[None, ParallelModule, Type[ParallelModule]]:
    """
    Convert a torch.nn.Module object or class to ParallelModule object or class.

    If you want to save multiple instances of the same module,
    you can specify the instance_name to distinguish them.

    Currently you must use a shared file system to share the generated files (like mounted Azure Blob)
    Or you can unset load_module flag, and manually copy the generated files to other nodes.
    After all nodes have the generated files, you can call parallelize() again with load_module flag set.

    Note: if reuse is not set to ReuseType.MATCH,
    the generated code in outdir will be removed EVEN IF the code generation fails in this call.

    if the input is a module object.
    * The module object will be copied to cpu to handle possible insufficient gpu memory.
    * The training flag will be the same as the original module
    * The generated module's parameters and buffers are constructed directly on the current CUDA
      device, even when build_module_buckets is false. Tracing retains its configured device.

    This function can be used to convert both module object and module class to parallel module or parallel module class.
    Among key-value arguments,
    module_fn and module_dtype control how to create the module object.
    whereas init_module_params controls how to load parallel module object after conversion is done.

    1. If the input is a module object, it will return a ParallelModule object if load_module is True.
       This is useful when the module is created by a factory function.

       a. module_fn is ignored.
       b. module_dtype is used to control the dtype of the input module.
       c. init_module_params is used to control whether to initialize the parallel module parameters when load it.

    2. If the input is a module class, it will return a ParallelModule sub class if load_module is True.

       a. module_fn is used to create the module object, or module's__init__ if not prent.
       b. module_dtype is used to control the dtype of the created module (by constructor or module_fn).
          Of course, it can be merged into module_fn.
       c. init_module_params is ignored.

    After the module is converted, you can use it to create module object by calling it like a module class.
    The module class is defined like:

    ::

        class GenModule(nnscaler.runtime.module.ParallelModule):
            def __init__(self, init_params=True):
                super().__init__()
                ...
            ...

    So you can use `init_params` in `__init__` to control whether to initialize the module parameters.
    For example, if you don't want to initialize module params:

    ::

        module = GenModule(init_params=False)

    Args:
        module_or_module_class (Union[torch.nn.Module, Type[torch.nn.Module]]): the module or module class to be compiled
        dummy_forward_args (Dict[str, Any]): the dummy input for the module forward
        pas_policy (Union[str, os.PathLike,
            Callable[[IRGraph, ComputeConfig], IRGraph],
            Callable[[IRGraph, ComputeConfig], Iterable[policies.OpPlan]]
        ]): the pas policy,
            it can be a name of builtin policies, a ``.yaml``/``.yml`` policy file path (or ``os.PathLike``),
            or a custom policy function.
        compute_config (ComputeConfig): the environment resource
        reuse (ReuseType): specify which part can be reused.
        gen_savedir (Union[str, Path]): the directory to save generated code
        instance_name (Optional[str]): the instance name of the generated module. If it is None, will use the default name.
        load_module (bool): whether to load the generated module or module class after conversion is done.
        init_module_params (bool): If true, initialize parameters using compute_config.param_init_strategy.
            Otherwise, they will be empty tensor.
            This parameter will be passed to the module constructor,
            so it is only used when module_or_module_class is a module object, and load_module is true.
        build_module_buckets (bool): For parallel module, parameters that needs to synchronize will be grouped into buckets for more efficient communication.
            If true, grouping process will be done in `__init__`
            If false, you should do this by yourself.
            This parameter will be passed to the module constructor,
            so it is only used when module_or_module_class is a module object, and load_module is true.
            Please leave it to true until you have a good reason to change it.
        module_dtype (Optional[torch.dtype]): the dtype of the module. Keep the module as it is if it is None.
        module_fn (Optional[Callable[[], torch.nn.Module]]): the function to create the module. Will use __init__ if it is None.
        broadcast_strategy (Union[str, BroadcastGenFilesStrategy]): the broadcast strategy for generated files.
            Please note that the broadcasting will only be done in torchrun environment,
            and will throw an error if torch.distributed is not initialized and broadcast_strategy is not NONE.
        autoset_requires_grad (bool):
            whether to automatically set the requires_grad attribute of the dummy forward arguments.
            If false, we will retain the requires_grad attribute of the dummy forward arguments.
            If true, we will automatically set requires_grad according to compute_config and tensor dtypes.
            Note set requires_grad to True for end2end module is not useful,
            and this argument is mainly for non-end2end module.
        max_workers (int): the maximum number of worker processes to use for code generation.
            When max_workers is 1, code generation will be done in the main process.
            When max_workers is greater than 1, the caller must use an import-safe entry
            point guarded by ``if __name__ == '__main__':`` because workers use spawn.
    Returns:
        Union[ParallelModule, Type[ParallelModule], None]:
            if load_module flag is set, return the converted ParallelModule object or class
            if load_module flag is not set, return None
    """
    if (
        isinstance(module_or_module_class, ParallelModule) or
        (inspect.isclass(module_or_module_class) and issubclass(module_or_module_class, ParallelModule))
    ):
        # already done
        return module_or_module_class if load_module else None

    if (
        isinstance(module_or_module_class, CubeModule) or
        (inspect.isclass(module_or_module_class) and issubclass(module_or_module_class, CubeModule))
    ):
        raise RuntimeError("Old style CubeModule is not supported")

    if not isinstance(max_workers, int):
        raise TypeError(f"max_workers must be an int, but got {type(max_workers).__name__}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, but got {max_workers}")

    if isinstance(pas_policy, str):
        if pas_policy in _PREDEFINED_POLICIES:
            pas_policy = partial(policies.fn, policy=_PREDEFINED_POLICIES[pas_policy])
        elif pas_policy.endswith(('.yaml', '.yml')):
            pas_policy = partial(policies.fn, policy=pas_policy)
        else:
            raise ValueError(f"Invalid pas_policy: {pas_policy}")
    elif isinstance(pas_policy, os.PathLike):
        pas_policy = partial(policies.fn, policy=pas_policy)
    else:
        if not callable(pas_policy):
            raise ValueError("pas_policy should be a callable, a predefined policy name, or a YAML file path")
        pas_policy = partial(policies.fn, policy=pas_policy)

    is_module_class = inspect.isclass(module_or_module_class)
    module_class = module_or_module_class if is_module_class else module_or_module_class.__class__

    has_shard_initializer = hasattr(module_class, '__shard__init__')
    if compute_config.param_init_strategy == ParamInitStrategy.SHARD and has_shard_initializer:
        callback = getattr(module_class, '__shard__init__')
        descriptor = inspect.getattr_static(module_class, '__shard__init__')
        if not callable(callback) or not isinstance(descriptor, (staticmethod, classmethod)):
            raise ValueError(
                "shard param_init_strategy requires __shard__init__(attr_meta_map) "
                "to be a callable staticmethod or classmethod on the original module class."
            )
        try:
            inspect.signature(callback).bind({})
        except TypeError:
            raise ValueError("__shard__init__ must support a call with one positional attr_meta_map argument.")

    reuse = ReuseType(reuse) if isinstance(reuse, str) else reuse
    broadcast_strategy = BroadcastGenFilesStrategy(broadcast_strategy) if isinstance(broadcast_strategy, str) else broadcast_strategy

    # Call it here just to ensure the device group is initialized.
    # If the user initializes torch.distributed
    #     and doesn't call `nnscaler.init()` before calling this function, this is necessary.
    if torch.distributed.is_initialized():
        _ = DeviceGroup()

    # try...finally to ensure the barrier is called
    # even if an exception is raised in the middle of the code generation.
    try:
        # generate code only in node0
        # if it is not in a torchrun environment, just generate.
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            outdir, reusable = _prepare_and_check_reusable(gen_savedir, module_class, compute_config, instance_name, reuse)
            if not reusable:
                config_file = outdir / ParallelModule.COMPUTE_CONFIG_FILE
                ComputeConfig.safe_dump_to_file(compute_config, config_file)  # always refresh compute config
                # Deep copy the compute config to avoid modifying the original one during code generation.
                gencode_compute_config = copy.deepcopy(compute_config)
                with _compile_flags(gencode_compute_config):
                    regen_status = _gencode(
                        module_or_module_class,
                        dummy_forward_args,
                        pas_policy,
                        gencode_compute_config,
                        outdir,
                        module_dtype=module_dtype,
                        module_fn=module_fn,
                        autoset_requires_grad=autoset_requires_grad,
                        max_workers=max_workers
                    )
            else:
                regen_status = RegenStatus.NONE
                logger.info(f"Reuse generated code in {outdir}")
    except Exception as e:
        logger.exception(f"Error during code generation: {e}")
        regen_status = RegenStatus.ERROR
        regen_exception = e
    else:
        # if the code generation is successful, set `regen_exception` to `None` in all nodes
        # If the code generation is failed, `regen_exception` will be set to `None` in non-zero rank nodes.
        # Please note exception is not broadcasted to other nodes
        # because it may contain unpicklable objects.
        regen_exception = None

    if torch.distributed.is_initialized():
        # code generation can take very long time (for example, over 1 hour)
        # It is not always OK to use torch.distributed.barrier() directly.
        # because the default timeout for nccl is 30 minutes
        # (we can't control the timeout setting if torch.distributed is not initialized by us)
        DeviceGroup().long_barrier()
        # sync regen_status
        curr_rank = torch.distributed.get_rank()
        if curr_rank == 0:
            sent_obj = [regen_status]
        else:
            sent_obj = [None]
        torch.distributed.broadcast_object_list(
            sent_obj,
            src=0,
        )
        if curr_rank != 0:
            regen_status = sent_obj[0]

    # all nodes will raise an exception if the code generation is failed.
    if regen_status == RegenStatus.ERROR:
        raise RuntimeError("Code generation failed.") from regen_exception

    if broadcast_strategy != BroadcastGenFilesStrategy.NONE:
        if not torch.distributed.is_initialized(): # we only support loading in torchrun environment
            raise RuntimeError("Broadcast generated files failed: torch.distributed is not initialized.")
        torch.distributed.barrier()

         # narrow down broadcast_strategy according to regen_status
        if regen_status == RegenStatus.NONE:
            # we don't need to broadcast anything
            broadcast_strategy = BroadcastGenFilesStrategy.NONE
        elif regen_status == RegenStatus.CODE:
            # narrow ALL/NO_WEIGHTS down to code
            broadcast_strategy = BroadcastGenFilesStrategy.CODE
        else:
            # we don't need to narrow broadcast_strategy in this case
            # keep the original broadcast_strategy
            assert regen_status == RegenStatus.ALL

        # broadcast generated files according to regen_status
        if broadcast_strategy != BroadcastGenFilesStrategy.NONE:
            _broadcast_gen_files(
                module_class,
                gen_savedir=gen_savedir,
                instance_name=instance_name,
                broadcast_strategy=broadcast_strategy,
            )

    if load_module:
        if not torch.distributed.is_initialized(): # we only support loading in torchrun environment
            raise RuntimeError("Load ParallelModule failed: torch.distributed is not initialized.")
        torch.distributed.barrier()
        parallel_module_class = _load_parallel_module_class(
            module_class,
            gen_savedir=gen_savedir,
            instance_name=instance_name,
            compute_config=compute_config,
        )
        parallel_module_class._shard_init_fn = None
        parallel_module_class._init_module_fn = None
        if compute_config.param_init_strategy == ParamInitStrategy.SHARD and has_shard_initializer:
            parallel_module_class._shard_init_fn = staticmethod(partial(
                create_shard_init_weights, module_class, seed=compute_config.param_init_seed,
            ))
        elif compute_config.param_init_strategy != ParamInitStrategy.FILE:
            parallel_module_class._init_module_fn = staticmethod(partial(
                create_init_module, module_class, module_fn, module_dtype,
                seed=compute_config.param_init_seed,
            ))
        if is_module_class:
            return parallel_module_class
        else:
            init_kwargs = (
                {'init_module': module_or_module_class}
                if compute_config.param_init_strategy != ParamInitStrategy.FILE else {}
            )
            if compute_config.param_init_strategy != ParamInitStrategy.FILE and module_dtype is not None:
                module_or_module_class.to(dtype=module_dtype)
            with torch.device('cuda'):
                parallel_module = parallel_module_class(init_module_params, build_module_buckets, **init_kwargs)
            parallel_module.train(module_or_module_class.training)  # set training state to the same as original module
            return parallel_module


@dataclass(unsafe_hash=True)
class ModuleParameterLocation:
    """
    the location of the parameters of a module in optimizer.param_groups[0]['params']
    [offset, offset + count) is the range of the parameters in optimizer.param_groups[0]['params']

    Args:
        offset: the first parameter's index in optimizer.state
        count: represents the number of parameters within this module.
    """
    offset: int
    count: int


@dataclass
class OptimizerExtraState:
    """
    Args:
        rank: the rank of the worker in torchrun
        name: the name of the optimizer type
        parallel_module_locs: the locations of the parameters of the parallelized module.
            the key is the module prefix of the parallel module.
            A module prefix is the same prefix used when you call `module.state_dict()` without the ending dot.
            For example, if you have a module

            ::

                module
                    submodule1_1
                        submodule2_1
                    submodule1_2

            then the prefix of `module` itself is `` (empty str).
            the prefix of `submodule1_1` is `submodule1_1`.
            the prefix of `submodule2_1` is `submodule1_1.submodule2_1`.
            etc.
        parallel_module_configs: the compute config for each parallel module, which will be used when loading state dict to determine whether the state dict is compatible with current module.
            the key is the same module prefix as parallel_module_locs.

        NOTE: when zero is used for non-parallel parameters,
        non_parallel parameters will become a virtual ParallelModule,
        and its information will also be saved in `parallel_module_locs` and `parallel_module_configs`

        non_parallel_extra_state: extra state of the virtual ParallelModule that wraps the
            trainable non-parallel parameters when ZeRO is applied to them (an `ExtraState`,
            the same content a ParallelModule stores under `ParallelModule.EXTRA_STATE_KEY`).
        non_parallel_param_locs: indices of the trainable non-parallel parameters in
            `module.parameters()` order, i.e. their positions in the merged (non-ZeRO) optimizer state.

        Both are None unless ZeRO is applied to non-parallel parameters, which requires
        `compute_config.use_zero`, `plan_ngpus != runtime_ngpus`, and at least one non-empty
        non-parallel parameter. Non-parallel parameters only use ZeRO-1.
    """
    rank: int
    name: str
    parallel_module_locs: Dict[str, ModuleParameterLocation]
    parallel_module_configs: Dict[str, ComputeConfig]
    non_parallel_extra_state: Optional[ExtraState] = None
    non_parallel_param_locs: Optional[List[int]] = None

    def __post_init__(self):
        self.parallel_module_locs = {
            k: ModuleParameterLocation(**v) if isinstance(v, dict) else v
            for k, v in self.parallel_module_locs.items()
        }
        self.parallel_module_configs = {
            k: ComputeConfig(**v) if isinstance(v, dict) else v
            for k, v in self.parallel_module_configs.items()
        }
        if self.non_parallel_extra_state is not None and isinstance(self.non_parallel_extra_state, dict):
            self.non_parallel_extra_state = ExtraState(**self.non_parallel_extra_state)


class ParallelOptimizer(torch.optim.Optimizer):
    """
    A optimizer stub to support parallelized module.
    The returned optimizer of build_optimizer() will have the same methods in this class.
    """

    # this is a reducer for non-parallel modules
    _non_parallel_module_reducer: Optional[Reducer] = None
    # the extra state that will be used when loading state dict.
    _extra_state: Optional[OptimizerExtraState] = None

    def sync_shard_grad(self):
        """
        Sync the shard gradients of the module from nodes with same shard to the optimizer.
        Please note this is called automatically in optimizer.step().
        But If you want to access the gradients before optimizer.step(),
        you need to call this function manually.
        """
        ...

    def clip_gnorm(self, max_norm: Optional[float] = None) -> torch.Tensor:
        """
        Clip the gradients with global norm, and return the global gnorm value.

        Args:
            max_norm (Optional[float]): the max global norm. If it is None, no clipping will be applied.

        Returns:
            torch.Tensor: the gradient norm.
        """
        ...

    def scale_grads(self, scale: float) -> None:
        """
        Scale the gradients of the module.

        Please note
        1. you can only call this function **after** `sync_shard_grad`,
        because the gradients are `None` until `sync_shard_grad` is called.
        2. Only the gradients of parameters in this optimizer be multiplied by this factor,
        (When ZERO is on, not all parameters of the module are added to the optimizer).

        Args:
            scale (float): the scale factor. Gradients will be multiplied by this factor.
        """
        ...

    def register_reducer_pre_hook(self, fn: Callable[[Reducer, torch.Tensor], None]):
        """
        Register pre hooks to reducers which will be applied before gradient synchronization.

        The pre-hooks will be applied one by one following the order of registration.

        Args:
            fn (Callable[[Reducer, torch.Tensor], None]): a callable function that takes a reducer and a gradient as input and optionally updates the gradient.
        """
        ...

    def register_reducer_post_hook(self, fn: Callable[[Reducer, torch.Tensor], None]):
        """
        Register post hooks to reducers which will be applied after gradient synchronization.

        The post-hooks will be applied one by one following the order of registration.

        Args:
            fn (Callable[[Reducer, torch.Tensor], None]): a callable function that takes a reducer and a gradient as input and optionally updates the gradient.
        """
        ...


OptimizerT = TypeVar('OptimizerT', bound=torch.optim.Optimizer)
HybridOptimizerT = TypeVar('HybridOptimizer', bound=torch.optim.Optimizer)
PARAM_CLASS_TYPE = Union[
    # for hybrid optimizer, param_clss can be:
    Tuple[int, int],  # (optimizer_index, param_group_index)
    Tuple[int, int, ParamBucketConfig],  # (optimizer_index, param_group_index, extra_info)
    Tuple[int, int, dict[str, Any]],  # (optimizer_index, param_group_index, extra_info as dict)
    # for non-hybrid optimizer with param zero, param_clss can be:
    Tuple[int, ParamBucketConfig],      # (reducer_bucket_sort, extra_info)
    Tuple[int, dict[str, Any]],       # (reducer_bucket_sort, extra_info as dict)
    Tuple[ParamBucketConfig],           # (extra_info)
    Tuple[dict[str, Any]],            # (extra_info as dict)
    int,                              # reducer_bucket_sort
    ParamBucketConfig,                  # extra_info
    dict[str, Any],                   # extra_info as dict
]


def hybrid(
    params: list[torch.nn.Parameter],
    param_clss: dict[torch.nn.Parameter, PARAM_CLASS_TYPE],
    **kwargs,
) -> HybridOptimizerT:
    """
    Stub for hybrid optimizer creation.
    Signature of Hybrid optimizer constructor:
    ```
    def __init__(self, params, param_clss, **kwargs):
       ...
    ```
    When you pass arguments to `build_optimizer`
    You must pass `param_clss_fn`,
    and `build_optimizer` will automatically pass `param_clss` to its constructor.
    """
    ...
hybrid.is_hybrid = True  # mark this function as hybrid optimizer factory

# Attribute names used for zero information for non-parallel modules
# None if there are no non-parallel modules or zero is not used for them.
# It is also the key of `OptimizerExtraState.parallel_module_locs` for non-parallel modules.
_NON_PARALLEL_MODULE_ATTR_NAME = '_nnscaler_non_parallel_module_'
_SYNC_GRAD_REQUIRED_ATTR = '_nnscaler_sync_grad_required'


def _mark_sync_grad_required(module: torch.nn.Module, *_) -> None:
    """Record that ``module`` ran a training step and its grads await sync.

    Used as a forward hook on a mixed root module, and called directly by
    ``mixin_module`` for a root whose custom ``train_step`` never runs the
    root forward.
    """
    if module.training:
        setattr(module, _SYNC_GRAD_REQUIRED_ATTR, True)


def build_optimizer(
    module: torch.nn.Module,
    optimizer_fn: Union[Type[OptimizerT], Callable[..., OptimizerT]],
    compute_config: Optional[ComputeConfig] = None,
    param_clss_fn: Optional[Callable[[str], Any]] = None,
    **kwargs,
) -> Union[OptimizerT, ParallelOptimizer]:
    """
    Build an optimizer for a module.

    To support parallelized module (ParallelModule), we hook 4 places in this function:

    1. optimizer constructor:
       the parameters of optimizer will not be the same with the parameters of the module if we use zero
       so we need to replace the parameters of optimizer with ParallelModule.parameters_for_optimizer
       It is impossible to make this change transparent to end users.
    2. optimizer.step():
       we need to call optimizer.sync_shard_grad() to sync the gradients of the module before optimizer.step().
       In zero mode, we have to call ParallelModule.gather_params() after optimizer.step()
    3. optimizer.zero_grad():
       We need to call ParallelModule.zero_grad() after optimizer.zero_grad()
    4. backward():
       you need to call optimizer.sync_shard_grad() manually if you want to read the gradients of the module before optimizer.step().

    All operations are done in default stream. To support multiple cuda streams,
    The caller is responsible to make sure the synchronization is done in the right way,
    so optimizer can read the correct gradients
    and correct parameters can be correctly read from any streams.

    Non-parallel module (mixed module) is also supported given it contains any sub `ParallelModule`.
    `compute_config` argument is used when we creating the reducer
    for parameters in non-parallel modules.

    When zero1 is used, we will create a mocked parallel module (`NonParallelModule`)
    to simplify state dicts related logic.

    The basic idea is we move all non-parallel parameters (`npp`) to the end of optimizer states,
    Here is an example:

    Before move (0/3/4/6 are npp, 1/2 belong to one parallel module, 5 belongs to another parellel module)
    ---------------------------------------------------------
    name | opt state idx | is npp
    ---------------------------------------------------------
    p0 | 0   | Y
    p1 | 1   | N
    p2 | 2   | N
    p3 | 3   | Y
    p4 | 4   | Y
    p5 | 5   | N
    p6 | 6   | Y
    After Move
    ---------------------------------------------------------
    name | opt state idx | is npp
    ---------------------------------------------------------
    p1 | 0   | N
    p2 | 1   | N
    p5 | 2   | N
    p0 | 3   | Y
    p3 | 4   | Y
    p4 | 5   | Y
    p6 | 6   | Y
    The original locations of npp will be saved in `OptimizerExtraState.non_parallel_param_locs`,
    and the locations of non-parallel parameter reducer will also be saved in `OptimizerExtraState.parallel_module_locs`
    with a special module prefix (`_nnscaler_non_parallel_module_`) to distinguish it from real parallel modules.

    The information will be used when we merge state dict/load merged state dict.

    Args:
        module (torch.nn.Module): the module to be optimized
        optimizer_fn (Union[Type[torch.optim.Optimizer], Callable[..., torch.optim.Optimizer]]):
            It can be the optimizer class or optimizer factory function.
            The first parameter of the optimizer_fn should be the parameters of the module.
        compute_config (Optional[ComputeConfig]):
            The config will be used to generate communication reducer for parameters in non-parallel modules.
            If it is None, Default configuration will be used when creating reducer for non-parallel modules.
        param_clss_fn (Optional[Callable[[str], Any]]):
            A function that maps original full qualified parameter names to their class IDs.
            If you are using a hybrid optimizer,
            you must specify this function
            and the return value of this function must be a tuple[int, int] of (optimizer_index, param_group_index).
        **kwargs: the kwargs for optimizer constructor

    Returns:
        torch.optim.Optimizer: the optimizer you should use to train the module
        The optimizer is created by optimizer_fn,
        and will be patched with the methods in ParallelModule class to support parallelized module.
        Please note the type annotation of the returned optimizer (`Union[OptimizerT, ParallelOptimizer]`) is just for intellisense.
    """
    if isinstance(module, CubeModule) and not isinstance(module, ParallelModule):
        raise RuntimeError("Old style CubeModule is not supported")

    is_hybrid = getattr(optimizer_fn, 'is_hybrid', False)
    if is_hybrid and param_clss_fn is None:
        raise ValueError("param_clss_fn must be provided when using hybrid optimizer")

    RuntimeFlag.skip_reducer = True
    RuntimeFlag.skip_zero_grad = False

    non_parallel_module_reducer: Optional[Reducer] = None
    non_parallel_modules = [m for m in module.modules() if not isinstance(m, ParallelModule)]
    parallel_modules = [m for m in module.modules() if isinstance(m, ParallelModule)]
    parallel_modules_prefix = {prefix: m for prefix, m in module.named_modules() if isinstance(m, ParallelModule)}

    if not parallel_modules:
        raise RuntimeError("No ParallelModule found in the module. Please make sure you have called parallelize() before build_optimizer().")

    non_parallel_parameters_dict = {} # use dict for dedup and order
    for m in non_parallel_modules:
        for param in m.parameters(recurse=False): # only leaf parameters to avoid duplicate
            if param is not None and param.requires_grad:
                non_parallel_parameters_dict[param] = None
    non_parallel_parameters = list(non_parallel_parameters_dict.keys())

    # The locations index the merged optimizer state, which follows `module.parameters()` order
    # but holds only trainable non-parallel parameters,
    # and gives each ParallelModule all of its original parameters however many it holds locally.
    # Local indices would differ across ranks (e.g. on inactive plan ranks)
    # and frozen parameters would shift later states out of range.
    non_parallel_parameter_locs: Dict[torch.nn.Parameter, int] = {}
    idx = 0
    for m in module.modules():
        if isinstance(m, ParallelModule):
            idx += len(m.origin_module_metadata.origin_param_names)
            continue
        for p in m.parameters(recurse=False):
            # `non_parallel_parameters_dict` only holds trainable parameters,
            # so frozen parameters take no location and do not advance `idx`.
            if p in non_parallel_parameters_dict and p not in non_parallel_parameter_locs:
                non_parallel_parameter_locs[p] = idx
                idx += 1

    param_original_names = {}
    for n, p in module.named_parameters():
        nparts = n.split('.')
        module_prefix = '.'.join(nparts[:-1])
        if module_prefix in parallel_modules_prefix:
            name_mapping = parallel_modules_prefix[module_prefix].get_full_map()
            original_name = name_mapping[nparts[-1]].orig_name
            param_original_names[p] = \
                f'{module_prefix}.{original_name}' if module_prefix else original_name
        else:
            param_original_names[p] = n

    if param_clss_fn:
        param_clss = {p: param_clss_fn(n) for p, n in param_original_names.items()}
    else:
        param_clss = {}

    # check if all ParallelModules have the same gpu_config
    compute_configs = [m.compute_config for m in parallel_modules]
    for i in range(1, len(compute_configs)):
        if compute_configs[i].gpu_config != compute_configs[0].gpu_config:
            raise RuntimeError("All ParallelModules should have the same gpu_config.")
    if compute_config and compute_config.gpu_config != compute_configs[0].gpu_config:
        raise RuntimeError("All ParallelModules should have the same gpu_config.")
    plan_ngpus, runtime_ngpus = compute_configs[0].plan_ngpus, compute_configs[0].runtime_ngpus
    non_parallel_module_reducer_config = None

    # we need to add all parameters of non-parallel modules to a reducer to reduce grads
    # if there are non-parallel parameters
    if plan_ngpus != runtime_ngpus and non_parallel_modules and any(p.numel() for m in non_parallel_modules for p in m.parameters(False)):
        # For non-parallel modules, we use a Reducer to reduce the gradients.
        # Please note here we still follow the original compute_config,
        # (NOTE: the following gnorm calculation is using that assumption)
        # although we can use a different compute_config for non-parallel modules.
        # for example, we can always use plan_ngpus=1, and that may lead better gpu memory usage whe zero is ON.
        group, _ = compute_configs[0].get_sync_group()

        if compute_config:
            reducer_config = {
                'async_op': compute_config.use_async_reducer,
                # zero3 can't be used in non-parallel module reducer
                # because we are unable to insert hooks to prefetch/postevict params
                'zero': 1 if compute_config.use_zero else 0,
                'max_bucket_size_bytes': compute_config.max_bucket_size_bytes,
                'zero_use_reduce_scatter': compute_config.zero_use_reduce_scatter,
                'zero_ngroups': compute_config.zero_ngroups,
                'use_none_grad': compute_config.reducer_none_grad,
            }
        else:
            reducer_config = {
                'async_op': False,
                'zero': 0,
                'max_bucket_size_bytes': None,
                'zero_use_reduce_scatter': False,
                'zero_ngroups': 1,
                # TODO: a better default value for use_none_grad?
                # currently let's use the same value as the first parallel module
                'use_none_grad': compute_configs[0].reducer_none_grad,
            }
        non_parallel_module_reducer_config = replace(
            compute_config or compute_configs[0],
            use_zero=reducer_config['zero'],
            use_async_reducer=reducer_config['async_op'],
            reducer_bucket_cap_mb=reducer_config['max_bucket_size_bytes'] / (1024 * 1024)
                if reducer_config['max_bucket_size_bytes'] else None,
            zero_use_reduce_scatter=reducer_config['zero_use_reduce_scatter'],
            zero_ngroups=reducer_config['zero_ngroups'],
            reducer_none_grad=reducer_config['use_none_grad'],
        )
        non_parallel_module_reducer = Reducer(group, **reducer_config)
        for param in non_parallel_parameters:
            non_parallel_module_reducer.add_param(param)
        non_parallel_module_reducer.build_buckets(param_clss=param_clss)

    non_parallel_module_use_zero = non_parallel_module_reducer_config and non_parallel_module_reducer_config.use_zero
    if non_parallel_module_use_zero:
        object.__setattr__(module, _NON_PARALLEL_MODULE_ATTR_NAME, NonParallelModule(
            non_parallel_module_reducer,
            {param_original_names[p]: p for p in non_parallel_parameters},
            non_parallel_module_reducer_config,
            parallel_modules[0],
        ))

    if param_clss_fn:
        for pm in parallel_modules:
            pm.build_buckets(param_clss=param_clss)
            for reducer in pm.reducers:
                param_clss.update(reducer.get_opt_params())
        if non_parallel_module_reducer:
            param_clss.update(non_parallel_module_reducer.get_opt_params())

    opt_module_locs: Dict[str, ModuleParameterLocation] = {}
    parallel_slots = {}
    opt_module_configs = {
        name: m.compute_config
        for name, m in module.named_modules()
        if isinstance(m, ParallelModule)
    }

    def _local_parameters(module: torch.nn.Module):
        offset = 0
        seen = set()
        for name, m in module.named_modules():
            if isinstance(m, ParallelModule):
                params = m.parameters_for_optimizer() if m.compute_config.use_zero else m.parameters()
            elif not non_parallel_module_use_zero:
                params = m._parameters.values()
            else:
                continue  # non-parallel parameters are handled by the reducer below
            start = offset
            slots = []
            filtered = False
            for slot, param in enumerate(params):
                if param is not None and param.requires_grad and param not in seen:
                    seen.add(param)
                    slots.append(slot)
                    offset += 1
                    yield param
                else:
                    filtered = True
            if isinstance(m, ParallelModule):
                # Model metadata numbers all parameters (or all ZeRO slots).
                # The optimizer sees only trainable ones. Record gaps even if
                # the trainable parameter has no optimizer state yet.
                if filtered:
                    parallel_slots[name] = slots
                # A zero-length location still consumes the module's original parameters
                # in a merged checkpoint, but consumes no local optimizer slots.
                opt_module_locs[name] = ModuleParameterLocation(start, offset - start)

        if non_parallel_module_use_zero:
            npp_params = non_parallel_module_reducer.parameters_for_optimizer()
            yield from npp_params
            opt_module_locs[_NON_PARALLEL_MODULE_ATTR_NAME] = ModuleParameterLocation(offset, len(npp_params))
            opt_module_configs[_NON_PARALLEL_MODULE_ATTR_NAME] = non_parallel_module_reducer_config
            offset += len(npp_params)

        # A rank where every ParallelModule is inactive and no other parameter is trainable
        # would otherwise fail inside the optimizer with an opaque empty-parameter-list error.
        if offset == 0:
            raise RuntimeError(
                f"No trainable parameter found for optimizer on rank {torch.distributed.get_rank()}. "
                "Please make sure the module contains parameters that require grad on every rank; "
                "a rank where all ParallelModules are inactive needs at least one other trainable parameter."
            )

    if is_hybrid:
        optimizer = optimizer_fn(_local_parameters(module),
            param_clss,
            **kwargs
        )
        # Resharding changes the local slot IDs. Keep the logical routing that
        # produced them so the rank-file reader can compare by original name.
        optimizer._param_routes = {
            name: tuple(param_clss[p][:2]) for p, name in param_original_names.items() if p.requires_grad
        }
    else:
        optimizer: torch.optim.Optimizer = optimizer_fn(_local_parameters(module), **kwargs)
    if not isinstance(module, ParallelModule):
        object.__setattr__(module, _SYNC_GRAD_REQUIRED_ATTR, False)
        module.register_forward_hook(_mark_sync_grad_required)
    optimizer._non_parallel_module_reducer = non_parallel_module_reducer
    optimizer._non_parallel_param_names = [param_original_names[p] for p in non_parallel_parameters]
    optimizer._merged_non_parallel_locs = list(non_parallel_parameter_locs.values())
    optimizer._parallel_slots = parallel_slots
    optimizer._extra_state = OptimizerExtraState(
            rank=torch.distributed.get_rank(),
            name=type(optimizer).__name__,
            parallel_module_locs=opt_module_locs,
            parallel_module_configs=opt_module_configs,
            non_parallel_extra_state=getattr(
                    module, _NON_PARALLEL_MODULE_ATTR_NAME
                ).get_extra_state() if non_parallel_module_use_zero else None,
            non_parallel_param_locs=
                list(non_parallel_parameter_locs.values())
                    if non_parallel_module_use_zero else None,
    )

    orig_step = optimizer.step
    def _patched_step(self, closure=None):
        # Please note:
        # when closure is used in optimizer.step()
        # the backward is done in closure,
        # and it is useless to sync grad because grad is still unavailable there
        # so you must call sync_shard_grad() manually in this case.
        if closure is None:
            self.sync_shard_grad()
        orig_step(closure=closure)
        for m in parallel_modules:
            m.gather_params()
        if non_parallel_module_reducer:
            non_parallel_module_reducer.gather_params()

    optimizer.step = types.MethodType(_patched_step, optimizer)

    orig_zero_grad = optimizer.zero_grad
    def _patched_zero_grad(self, set_to_none: bool = True):
        orig_zero_grad(set_to_none)
        for m in parallel_modules:
            m.zero_grad()
        if non_parallel_module_reducer:
            non_parallel_module_reducer.zero_grad()
        elif non_parallel_parameters:
            # for the case when non-parallel modules are not managed by a reducer
            for p in non_parallel_parameters:
                # copied from Module.zero_grad()
                if set_to_none:
                    p.grad = None
                else:
                    if p.grad.grad_fn is not None:
                        p.grad.detach_()
                    else:
                        p.grad.requires_grad_(False)
                    p.grad.zero_()

    optimizer.zero_grad = types.MethodType(_patched_zero_grad, optimizer)

    orig_state_dict = optimizer.state_dict
    if optimizer._non_parallel_param_names or parallel_slots:
        orig_state_dict = partial(_preserve_optimizer_slots, orig_state_dict, optimizer)

    def _patched_state_dict(self):
        state_dict = orig_state_dict()
        state_dict[ParallelModule.EXTRA_STATE_KEY] = asdict(optimizer._extra_state)
        return state_dict
    optimizer.state_dict = types.MethodType(_patched_state_dict, optimizer)

    orig_load_state_dict = optimizer.load_state_dict
    def _patched_load_state_dict(self, state_dict):
        if ParallelModule.EXTRA_STATE_KEY in state_dict:
            # Checking the names alone misses an ordinary layer that crossed
            # a parallel one without changing the order of ordinary layers.
            _check_optimizer_layout(self, state_dict, allow_legacy=not is_hybrid)
        else:
            _check_non_parallel_param_order(self, state_dict)
        state_dict = dict(state_dict)
        state_dict.pop(_OPTIMIZER_PARALLEL_SLOTS_KEY, None)
        state_dict.pop(ParallelModule.EXTRA_STATE_KEY, None)
        state_dict.pop(_OPTIMIZER_NON_PARALLEL_NAMES_KEY, None)
        orig_load_state_dict(state_dict)
    optimizer.load_state_dict = types.MethodType(_patched_load_state_dict, optimizer)

    def _sync_grad_required():
        if isinstance(module, ParallelModule):
            return module._sync_grad_required
        return getattr(module, _SYNC_GRAD_REQUIRED_ATTR, False)

    def _sync_shard_grad(self):
        with _runtime_flags(skip_reducer=False):
            if _sync_grad_required():
                if isinstance(module, ParallelModule):
                    # there is no non-parallel module reducer in this case,
                    # so we can just call sync_grad() directly
                    module.sync_grad()
                    return

                setattr(module, _SYNC_GRAD_REQUIRED_ATTR, False) # reentrant safe
                sync_activity = torch.tensor(
                    [m._sync_grad_required for m in parallel_modules],
                    dtype=torch.int32,
                    device=torch.cuda.current_device(),
                )
                torch.distributed.all_reduce(sync_activity, op=torch.distributed.ReduceOp.MAX)

                # TODO: Async reducers and ZeRO-3 issue collectives from backward hooks,
                # before activity can be synchronized here. They still require every
                # parameter to be used on every rank.
                for m, active in zip(parallel_modules, sync_activity.tolist()):
                    m._sync_grad_required = bool(active)
                    m.sync_grad()

                # always sync non-parallel module reducer.
                if non_parallel_module_reducer:
                    non_parallel_module_reducer.sync_grads()

    optimizer.sync_shard_grad = types.MethodType(_sync_shard_grad, optimizer)

    @torch.no_grad()
    def _clip_gnorm(self, max_norm: Optional[float] = None):
        self.sync_shard_grad()
        total_norm_squared = 0.0
        grads: List[torch.Tensor] = []

        for m in parallel_modules:
            mnorm, mgrads = m.clip_gnorm(None)
            total_norm_squared += torch.square(mnorm)
            grads.extend(mgrads)

        if non_parallel_module_reducer:
            # all non parallel module parameters are the same across all ranks
            # but we still need to handle the case when zero is on to get correct gnorm
            params = non_parallel_module_reducer.parameters_for_optimizer()
            mnorm, mgrads = calcuate_gnorm(params)
            mnorm_squared = torch.square(mnorm)
            if non_parallel_module_reducer.zero:
                torch.distributed.all_reduce(mnorm_squared)
                # parameters are duplicated `zero_ngroups * plan_ngpus` times.
                # so we need to divide the norm by `zero_ngroups * plan_ngpus` to get the correct gnorm
                # Reason (also see how non_parallel_module_reducer is constructed above):
                # 1. Ranks in the same scale unit (plan_ngpus) have grads from exactly the same parameters.
                #    because they are in the same position of a zero group.
                # 2. Ranks in the same position of different zero groups have grads from exactly the same parameters
                mnorm_squared.div_(non_parallel_module_reducer.zero_ngroups * plan_ngpus)
            total_norm_squared += mnorm_squared
            grads.extend(mgrads)
        elif non_parallel_parameters:
            # for the case when non-parallel modules are not managed by a reducer
            mnorm, mgrads = calcuate_gnorm(non_parallel_parameters)
            total_norm_squared += torch.square(mnorm)
            grads.extend(mgrads)

        total_norm = torch.sqrt(total_norm_squared)
        if max_norm is not None and max_norm > 0:
            clip_grads(grads, total_norm, max_norm)

        return total_norm

    optimizer.clip_gnorm = types.MethodType(_clip_gnorm, optimizer)

    def _scale_grads(self, scale: float) -> None:
        if _sync_grad_required():
            raise RuntimeError("You can only call scale_grads() after gradients are synchronized.")
        for pg in optimizer.param_groups:
            for p in pg['params']:
                if p.grad is not None:
                    p.grad.mul_(scale)

    optimizer.scale_grads = types.MethodType(_scale_grads, optimizer)

    def _register_reducer_pre_hook(self, fn: Callable[[Reducer, torch.Tensor], None]):
        for m in parallel_modules:
            for reducer in m.reducers:
                reducer.register_pre_hook(partial(fn, reducer))
        if non_parallel_module_reducer:
            non_parallel_module_reducer.register_pre_hook(partial(fn, non_parallel_module_reducer))

    def _register_reducer_post_hook(self, fn: Callable[[Reducer, torch.Tensor], None]):
        for m in parallel_modules:
            for reducer in m.reducers:
                reducer.register_post_hook(partial(fn, reducer))
        if non_parallel_module_reducer:
            non_parallel_module_reducer.register_post_hook(partial(fn, non_parallel_module_reducer))

    optimizer.register_reducer_pre_hook = types.MethodType(_register_reducer_pre_hook, optimizer)
    optimizer.register_reducer_post_hook = types.MethodType(_register_reducer_post_hook, optimizer)

    return optimizer


def _get_parallel_module_state_dict_info(
    model_state_dicts: List[Dict[str, Any]]
) -> Tuple[
    Dict[Tuple[str, ...], List[ExtraState]],    # parallel module extrastate for each rank
    Dict[Tuple[str,...], List[Dict[str, Any]]], # parallel module state dict for each rank
    Dict[str, Any]                              # non-parallel module state dict
]:
    # parted key model state dicts
    pk_model_state_dicts: List[Dict[Tuple[str,...], Any]] = []
    for model_state_dict in model_state_dicts:
        pk_model_state_dicts.append({tuple(k.split('.')): v for k, v in model_state_dict.items()})

    # find all parallel module state keys (whose key ends with ParallelModule.EXTRA_STATE_KEY)
    # key: the module prefix
    # value: the list of extra states from all ranks
    pm_extra_states: Dict[Tuple[str, ...], List[ExtraState]] = {}
    for pk_model_state_dict in pk_model_state_dicts:
        for k in pk_model_state_dict:
            if k[-1] == ParallelModule.EXTRA_STATE_KEY:
                module_prefix = k[:-1]
                if module_prefix not in pm_extra_states:
                    pm_extra_states[module_prefix] = [None] * len(pk_model_state_dicts)
                pm_extra_state = ExtraState(**pk_model_state_dict[k])
                pm_extra_states[module_prefix][pm_extra_state.rank] = pm_extra_state

    # collect ParallelModule state dicts
    # key is the module prefix of the parallel module in state dict
    # value is the list of state dicts of the parallel module from all ranks
    pm_state_dicts: Dict[Tuple[str,...], List[Dict[str, Any]]] = {}
    # non-parallel module state dict
    non_pm_state_dict: Dict[str, Any] = {}
    for pk_model_state_dict in pk_model_state_dicts:
        for k in pk_model_state_dict:
            if k[-1] == ParallelModule.EXTRA_STATE_KEY: # skip extra state, we already have them
                    continue
            module_prefix = k[:-1]
            if module_prefix in pm_extra_states:
                pm_extra_state = ExtraState(**pk_model_state_dict[module_prefix + (ParallelModule.EXTRA_STATE_KEY,)])
                module_dedup_group_size = pm_extra_state.compute_config.module_dedup_group_size
                if module_prefix not in pm_state_dicts:
                    pm_state_dicts[module_prefix] = [dict() for _ in range(module_dedup_group_size)]
                # only collect the state from the first module_dedup_group_size ranks
                if pm_extra_state.rank < module_dedup_group_size:
                    pm_state_dicts[module_prefix][pm_extra_state.rank][k[-1]] = pk_model_state_dict[k]
            else:
                # no further processing
                # here we assume values from all ranks are the same
                non_pm_state_dict['.'.join(k)] = pk_model_state_dict[k]

    for module_prefix, extra_states in pm_extra_states.items():
        if any(e is None for e in extra_states):
            raise ValueError(f"Missing extra state for module {'.'.join(module_prefix)}")
        dedup_group_size = extra_states[0].compute_config.module_dedup_group_size
        if len(extra_states) < dedup_group_size:
            raise ValueError(
                f"Incomplete model checkpoints for module {'.'.join(module_prefix)}: "
                f"expected at least {dedup_group_size} ranks, got {len(extra_states)}"
            )

    return pm_extra_states, pm_state_dicts, non_pm_state_dict


def _is_supported_optimizer(name: str):
    from nnscaler.runtime.hybrid_optimizer import HybridOptimizer
    return ('adam' in name.lower()) \
        or ('muon' in name.lower()) \
        or name == HybridOptimizer.__name__


def _get_optimizer_state_dict_info(
    optimizer_state_dicts: List[Dict[str, Any]]
) -> Tuple[
    List[OptimizerExtraState],
    Dict[str,                     # key: the module prefix
        List[Dict[                 # value: a list of dict from all ranks. The dict is
                str,               # key: the state key `state` (all other keys will be ignored.)
                Dict[              # value: a dict which is the same with opt_state_dict['state'], it is:
                    int,           # key: an integer representing the parameter index
                    Dict[str, Any] # value: a dict contains the parameter related info, the keys include 'step', 'exp_avg', 'exp_avg_sq'.
                ]
            ]
        ]
    ],
    Dict[str, Any]
]:
    """
    Split per-rank optimizer state dicts into the pieces needed for merging.

    Args:
        optimizer_state_dicts: optimizer state dicts of all ranks, each produced by
            `optimizer.state_dict()` of an optimizer built with `build_optimizer`, so each
            contains `ParallelModule.EXTRA_STATE_KEY` with an `OptimizerExtraState`.

    Returns:
        opt_extra_states: `OptimizerExtraState` of every rank, indexed by rank.
        opt_state_dicts: optimizer states of each parallel module, split by module.
            key: module prefix as in `OptimizerExtraState.parallel_module_locs`
                (including `_NON_PARALLEL_MODULE_ATTR_NAME` when ZeRO is applied to
                non-parallel parameters).
            value: a list indexed by rank with `optimizer_dedup_group_size` items of that module;
                only ranks inside the dedup group are filled, the rest stay empty.
                Each item is `{'state': {...}, 'param_groups': [...]}` where `state` maps the
                parameter index *within the module* (global index minus `loc.offset`) to its
                optimizer state, and only parameters with a state are present. `param_groups` is a
                deep copy of the rank's param_groups kept to satisfy the merge helpers; its
                `params` list is not meaningful.
        ret_opt_state_dict: skeleton of the merged optimizer state dict: `{'state': {}}` plus deep
            copies of all other top-level keys (e.g. `param_groups`) from the input state dicts,
            assumed identical across ranks. Non-parallel parameters' states are not collected here;
            callers read them from the input state dicts by index.

    An example of optimizer state dict:
    {
        'state': {
            0: {'step': 10, 'exp_avg': ..., 'exp_avg_sq': ...},
            1: {'step': 10, 'exp_avg': ..., 'exp_avg_sq': ...},
            # no 2 here, because param 2 is not used
            3: {'step': 10, 'exp_avg': ..., 'exp_avg_sq': ...},
            4: {'step': 10, 'exp_avg': ..., 'exp_avg_sq': ...},
            5: {'step': 10, 'exp_avg': ..., 'exp_avg_sq': ...},
            6: {'step': 10, 'exp_avg': ..., 'exp_avg_sq': ...},
            # no 7 here, because param 7 is not used
        },
        'param_groups': [ {  # we only support the case when there is only one param_group
            'lr': ...,
            'betas': ...,
            'eps': ...,
            ...,
            'params': [0, 1, 2, 3, 4, 5, 6, 7]  # all params will be listed here, no matter it is used or not
        }]
    }
    """
    ret_opt_state_dict = {'state': {}}
    # collect optimizer state dicts
    # merge ParallelModule state dicts
    # here we only need to handle `state` key in the optimizer state dict
    # all other keys will be copied to the final state dict
    opt_extra_states: List[OptimizerExtraState] = [None] * len(optimizer_state_dicts)
    opt_state_dicts: Dict[str,     # key: the module prefix
        List[Dict[                 # value: a list of dict from all ranks. The dict is
                str,               # key: the state key `state` (all other keys will be ignored.)
                Dict[              # value: a dict which is the same with opt_state_dict['state'], it is:
                    int,           # key: an integer representing the parameter index
                    Dict[str, Any] # value: a dict contains the parameter related info, the keys include 'step', 'exp_avg', 'exp_avg_sq'.
                ]
            ]
        ]
    ] = {}
    names = optimizer_state_dicts[0].get(_OPTIMIZER_NON_PARALLEL_NAMES_KEY)
    if names is not None and len(set(names)) != len(names):
        raise ValueError('Duplicate non-parallel optimizer parameter names')
    for opt_state_dict in optimizer_state_dicts:
        if opt_state_dict.get(_OPTIMIZER_NON_PARALLEL_NAMES_KEY) != names:
            raise ValueError('Inconsistent non-parallel optimizer parameter names across ranks')
        opt_extra_state = OptimizerExtraState(**opt_state_dict[ParallelModule.EXTRA_STATE_KEY])
        if not _is_supported_optimizer(opt_extra_state.name):
            raise ValueError("Only Adam-like or Muon-like optimizers are supported.")
        opt_extra_states[opt_extra_state.rank] = opt_extra_state

        for module_prefix, loc in opt_extra_state.parallel_module_locs.items():
            opt_dedup_group_size = opt_extra_state.parallel_module_configs[module_prefix].optimizer_dedup_group_size
            if module_prefix not in opt_state_dicts:
                opt_state_dicts[module_prefix] = [dict(state={}, param_groups=[]) for _ in range(opt_dedup_group_size)]
            # only collect the state from the first optimizer_dedup_group_size ranks
            if opt_extra_state.rank < opt_dedup_group_size:
                slots = opt_state_dict.get(_OPTIMIZER_PARALLEL_SLOTS_KEY, {}).get(module_prefix)
                if slots is None:
                    slots = range(loc.count)
                elif len(slots) != loc.count or sorted(set(slots)) != slots or (slots and slots[0] < 0):
                    raise ValueError(f'Invalid parallel optimizer slots for {module_prefix}')
                for i, slot in enumerate(slots, loc.offset):
                    # if the parameter is not used or requires_grad is False, it will not be in the state dict
                    # the state for each parameters is inserted in Adam in a lazy way.
                    # see https://github.com/pytorch/pytorch/blob/dad1b765848c4f52501c4c60b1c3e6fbd3cc8837/torch/optim/adam.py#L103
                    if i in opt_state_dict['state']:
                        opt_state_dicts[module_prefix][opt_extra_state.rank]['state'][slot] = opt_state_dict['state'][i]
                # TODO: inaccurate param_groups, for example, the 'params' in it is not right.
                # we have this to make `ParallelModule.merge_partial_states` happy.
                opt_state_dicts[module_prefix][opt_extra_state.rank]['param_groups'] = copy.deepcopy(opt_state_dict['param_groups'])

        for k, v in opt_state_dict.items():
            if k in (ParallelModule.EXTRA_STATE_KEY, _OPTIMIZER_NON_PARALLEL_NAMES_KEY, _OPTIMIZER_PARALLEL_SLOTS_KEY, 'state'):
                continue
            # no further processing
            # here we assume values from all ranks are the same
            # the value may change, so we deepcopy to make sure the input is not accidentally changed
            # for example, it will updated in `merge_state_dict` function.
            ret_opt_state_dict[k] = copy.deepcopy(v)

    if opt_extra_states:
        for module_prefix, cfg in opt_extra_states[0].parallel_module_configs.items():
            if len(opt_extra_states) < cfg.optimizer_dedup_group_size:
                raise ValueError(
                    f"Incomplete optimizer checkpoints for module {module_prefix}: "
                    f"expected at least {cfg.optimizer_dedup_group_size} ranks, got {len(opt_extra_states)}"
                )

    return opt_extra_states, opt_state_dicts, ret_opt_state_dict


def _get_state_dict_rank(state_dict: Dict[str, Any]) -> int:
    for k in state_dict:
        if k.split('.')[-1] == ParallelModule.EXTRA_STATE_KEY:
            return state_dict[k]['rank']
    raise ValueError("Invalid state dict: no rank found.")


def _sort_state_dicts(state_dicts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sorted_state_dicts =[None] * len(state_dicts)
    for state_dict in state_dicts:
        rank = _get_state_dict_rank(state_dict)
        if rank >= len(state_dicts):
            raise ValueError(f"Invalid rank {rank} in state_dicts with length {len(state_dicts)}.")
        if sorted_state_dicts[rank] is not None:
            raise ValueError(f"Duplicate rank {rank} in state_dicts.")
        sorted_state_dicts[rank] = state_dict
    return sorted_state_dicts


@torch.no_grad()
def merge_state_dicts(
    module_state_dicts: List[Dict[str, Any]],
    optimizer_state_dicts: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Merge a list of shard state dicts (one for each rank) to a single full state dict
    Note: Only Adam-like optimizers are supported for merging

    Please Note:

    We don't garantee the devices of tensors are the same in the merged state dict.
    You can assume the device of the tensors in the merged state dict
    can be 'cpu' or the device of the tensor in the original state dict.

    Quick Explanation:
        In current implementation,
        For non-parallel modules, we directly take the tensor from input state dicts
        For parallel modules, we will create new tensors from cpu, and copy/merge the tensors from input state dicts to it.
            (this may be optimized later as we can avoid copying for replicated tensors.)
        So in summary, the devices of the tensors in output state dicts can be either 'cpu' or the device in original state dict.

    When you load the state dict from file, you can just use `torch.load(..., map_location='...')` to unify the device of the tensors.

    Args:
        model_state_dicts (List[Dict[str, Any]]): the model state dicts from each rank
        optimizer_state_dicts (Optional[List[Dict[str, Any]]]): the optimizer state dicts from each rank

    Returns:
        Tuple[Dict[str, Any], Optional[Dict[str, Any]]]: the merged model state dict and the merged optimizer state dict
    """
    return _merge_state_dicts(module_state_dicts, optimizer_state_dicts, lazy=False)


def _merge_state_dicts(module_state_dicts, optimizer_state_dicts, *, lazy: bool):
    from nnscaler.runtime.checkpoint import _ModuleStateReader

    if not module_state_dicts:
        raise ValueError("model_state_dicts should not be empty.")

    # sort state dicts by rank
    module_state_dicts = _sort_state_dicts(module_state_dicts)

    pm_extra_states, pm_state_dicts, ret_state_dict = _get_parallel_module_state_dict_info(module_state_dicts)
    if optimizer_state_dicts is not None:
        # Save ordinary keys before the parallel modules are merged back in.
        ordinary_keys = tuple(ret_state_dict)
        # sort state dicts by rank
        optimizer_state_dicts = _sort_state_dicts(optimizer_state_dicts)
        opt_extra_states, opt_state_dicts, ret_opt_state_dict = _get_optimizer_state_dict_info(optimizer_state_dicts)
        # the new optimizer state dict for ParallelModules
        # key: the module prefix (multiple empty local shards can have the same location)
        # value: A tuple of
        #    0. the new state values for the parallel module
        #    (index is the parameter index in parallel module)
        #    1. the original parameter names (OriginModuleMetadata.origin_param_names)
        opt_new_pm_states: Dict[str, Tuple[Dict[int, Any], List[str]]] = {}
    else:
        opt_extra_states, opt_state_dicts, ret_opt_state_dict, opt_new_pm_states = None, None, None, None

    # merging parallel module state dicts,
    # non parallel module parts for module state dict have been handled at _get_parallel_module_state_dict_info
    # NOTE: `pm_state_dicts` doesn't contain _NON_PARALLEL_MODULE_ATTR_NAME
    # every loop will merge one ParallelModule
    for k, state_dicts_for_merge in pm_state_dicts.items():
        extra_states = pm_extra_states[k]
        module_prefix = '.'.join(k)
        opt_state_dicts_for_merge = None if opt_state_dicts is None else opt_state_dicts[module_prefix]

        if lazy:
            merged_state_dict, merged_opt_state_dict = _ModuleStateReader(
                extra_states, state_dicts_for_merge, opt_state_dicts_for_merge,
            ).lazy_merge()
        else:
            merge_partial_states_zero_idx_maps = [(e.model_idx2opt_idx, e.opt_idx2ranks, e.zero, e.zero3_param_metadata) for e in extra_states]
            if not extra_states[0].compute_config.use_zero: # all ranks should have the same use_zero
                merge_partial_states_zero_idx_maps = None
            merged_state_dict, merged_opt_state_dict = ParallelModule.merge_state_dicts(
                [e.param_area_map for e in extra_states],
                state_dicts_for_merge,
                opt_state_dicts_for_merge,
                merge_partial_states_zero_idx_maps,
            )

        # merge back module state dict
        # all ranks have the same extra_states
        origin_state_dict_names = extra_states[0].origin_state_dict_names
        shared_param_names = extra_states[0].origin_shared_param_names
        for name in origin_state_dict_names:
            key = name if not module_prefix else f'{module_prefix}.{name}'
            if name in merged_state_dict:
                ret_state_dict[key] = merged_state_dict[name]
            else:
                name_in_merged = _get_valid_name_from_merged_model(name, shared_param_names, merged_state_dict)
                if name_in_merged is not None:
                    ret_state_dict[key] = merged_state_dict[name_in_merged]
                    key_in_merged = name_in_merged if not module_prefix else f'{module_prefix}.{name_in_merged}'
                    logger.warning(
                        f"Missing param/buffer {key} in merged_model_state_dict, "
                        f"safely using its shared param/buffer {key_in_merged} as {key}."
                    )
                else:
                    logger.warning(
                        f"Missing param/buffer {key} in merged_model_state_dict, "
                        f"high likely because {key} is created but not used in your model."
                    )

        # merge back opt state dict
        if opt_state_dicts is not None:
            opt_new_pm_states[module_prefix] = (merged_opt_state_dict['state'], extra_states[0].origin_param_names)

    # `opt_new_pm_states` can be empty even with optimizer states to merge,
    # when no parallel module saves tensors but other layers are trainable.
    if optimizer_state_dicts is not None:
        pm_orig_param_names: Dict[str, List[str]] = {}
        # all original parameter names of every parallel module, including those that save no tensors
        pm_all_orig_param_names: Dict[str, List[str]] = {}
        for k, extra_states in pm_extra_states.items():
            module_prefix = '.'.join(k)
            pm_orig_param_names[module_prefix] = ParallelModule.get_origin_parameter_names([e.param_area_map for e in extra_states])
            pm_all_orig_param_names[module_prefix] = extra_states[0].origin_param_names

        # add non-parallel parameters state dict to opt_new_pm_states
        if _NON_PARALLEL_MODULE_ATTR_NAME in opt_state_dicts:
            assert _NON_PARALLEL_MODULE_ATTR_NAME in opt_extra_states[0].parallel_module_locs

            # we also need to merge the state dict for non-parallel parameters when zero is on
            if lazy:
                _, npp_merged_opt_state_dict = _ModuleStateReader(
                    [e.non_parallel_extra_state for e in opt_extra_states],
                    [],
                    opt_state_dicts[_NON_PARALLEL_MODULE_ATTR_NAME],
                ).lazy_merge()
            else:
                npp_merged_opt_state_dict = ParallelModule.merge_opt_state_dicts(
                    [e.non_parallel_extra_state.param_area_map for e in opt_extra_states],
                    opt_state_dicts[_NON_PARALLEL_MODULE_ATTR_NAME],
                    [
                        (e.non_parallel_extra_state.model_idx2opt_idx,
                        e.non_parallel_extra_state.opt_idx2ranks,
                        e.non_parallel_extra_state.zero,
                        e.non_parallel_extra_state.zero3_param_metadata)
                        for e in opt_extra_states
                    ],
                )

            opt_new_pm_states[_NON_PARALLEL_MODULE_ATTR_NAME] = (
                npp_merged_opt_state_dict['state'],
                opt_extra_states[0].non_parallel_extra_state.origin_param_names,
            )

            pm_orig_param_names[_NON_PARALLEL_MODULE_ATTR_NAME] \
                = ParallelModule.get_origin_parameter_names([
                    e.non_parallel_extra_state.param_area_map
                    for e in opt_extra_states
            ])

        # now we can construct the merged state of optimizer from any rank
        # as said previously, the merge will be based on rank0's data
        orig_states: Dict[int, Any] = optimizer_state_dicts[0]['state']
        ret_states: Dict[int, Any] = {}  # see `_get_optimizer_state_dict_info` for the value structure.
        # At a shared offset, preserve the optimizer's module traversal order.
        sorted_pm_locs = sorted(opt_extra_states[0].parallel_module_locs.items(), key=lambda item: item[1].offset)
        assert len(optimizer_state_dicts[0]['param_groups']) == 1
        orig_effective_state_len = len(optimizer_state_dicts[0]['param_groups'][0]['params'])
        non_parallel_locs = []
        orig_cur_index = 0        # index of orig_states
        ret_states_cur_index = 0  # index of ret_state_dict
        sorted_pm_locs_cur_index = 0 # index of sorted_pm_locs
        while orig_cur_index < orig_effective_state_len or sorted_pm_locs_cur_index < len(sorted_pm_locs):
            if (
                sorted_pm_locs_cur_index >= len(sorted_pm_locs)  # after all parallel module parameters
                or orig_cur_index < sorted_pm_locs[sorted_pm_locs_cur_index][1].offset
            ):
                # Include positions without state, e.g. parameters unused so far.
                non_parallel_locs.append(ret_states_cur_index)
                if orig_cur_index in orig_states:
                    ret_states[ret_states_cur_index] = orig_states[orig_cur_index]
                orig_cur_index += 1
                ret_states_cur_index += 1
            else:
                # parallel module parameters
                module_prefix, pm_loc = sorted_pm_locs[sorted_pm_locs_cur_index]
                if module_prefix in opt_new_pm_states:
                    state, orignal_param_names = opt_new_pm_states[module_prefix]
                else:
                    # A module that saves no tensors (no parameters, or only unused ones) has no states to merge,
                    # but still occupies its original parameters in the merged layout, as loading expects.
                    state, orignal_param_names = {}, pm_all_orig_param_names[module_prefix]
                named_state = {}  #  the state dict with named keys
                for i, v in state.items():
                    named_state[pm_orig_param_names[module_prefix][i]] = v
                # reorder with the order of original param names
                for i, name in enumerate(orignal_param_names):
                    if name in named_state:
                        v = named_state[name]
                        ret_states[ret_states_cur_index + i] = v
                # always increase the index by the count of the original module parameters
                ret_states_cur_index += len(orignal_param_names)
                orig_cur_index += pm_loc.count
                sorted_pm_locs_cur_index += 1

        # reorder non-parallel parameters
        if opt_state_dicts is not None and _NON_PARALLEL_MODULE_ATTR_NAME in opt_state_dicts:
            # all ranks should have the same non_parallel_param_locs
            npp_locs = opt_extra_states[0].non_parallel_param_locs
            non_parallel_locs = npp_locs
            assert all(e.non_parallel_param_locs == npp_locs for e in opt_extra_states), \
                "All ranks should have the same non_parallel_param_locs in optimizer extra state."

            num_npp = len(npp_locs)
            npp_start = ret_states_cur_index - num_npp
            npp_states = {}
            for loc in range(npp_start, ret_states_cur_index):
                if loc in ret_states:
                    npp_states[loc - npp_start] = ret_states.pop(loc)

            # merge back npp_states to ret_states, the location is determined by non_parallel_param_locs
            ret_new_states = {}
            npp_inserted = 0
            for i in range(ret_states_cur_index):
                if npp_inserted < len(npp_locs) and i == npp_locs[npp_inserted]:
                    # the position for non-parallel parameters
                    if npp_inserted in npp_states:
                        ret_new_states[i] = npp_states[npp_inserted]
                    npp_inserted += 1
                elif i - npp_inserted in ret_states:
                    # as `npp_inserted` non-parallel parameters are inserted
                    # we need to add an offset to `ret_states`
                    ret_new_states[i] = ret_states[i - npp_inserted]
            ret_states = ret_new_states

        ret_opt_state_dict['state'] = ret_states
        ret_opt_state_dict['param_groups'][0]['params'] = list(range(ret_states_cur_index))
        _save_merged_optimizer_layout(
            ret_opt_state_dict, non_parallel_locs, optimizer_state_dicts, opt_extra_states, pm_extra_states, ordinary_keys,
        )

    return ret_state_dict, ret_opt_state_dict


_merged_load_lock = threading.RLock()


def _checkpoint_load_num_threads():
    """Bound the restore pool by CPU affinity and visible cgroup-v2 quotas."""
    cpus = (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
            else os.cpu_count() or 1)
    root = Path('/sys/fs/cgroup')
    directories = {root}
    try:
        for entry in Path('/proc/self/cgroup').read_text().splitlines():
            if entry.startswith('0::'):
                group = root / entry[3:].lstrip('/')
                directories.update(p for p in (group, *group.parents)
                                   if p.is_relative_to(root))
    except OSError:
        pass
    # The mount root covers cgroup namespaces; ancestors can impose a tighter
    # quota than the process's own group. Missing quotas leave affinity intact.
    for directory in directories:
        try:
            quota, period = (directory / 'cpu.max').read_text().split()
        except OSError:
            continue
        if quota != 'max':
            cpus = min(cpus, max(1, int(quota) // int(period)))
    local_ranks = max(1, int(os.environ.get('LOCAL_WORLD_SIZE', '1')))
    return max(1, min(8, cpus // local_ranks))


@contextmanager
def _merged_load_cpu_threads():
    # torchrun usually sets one CPU thread. Restoration benefits from a small
    # pool, shared across this node's ranks; training keeps its original pool.
    # Serialize restores within a process because set_num_threads is global.
    with _merged_load_lock:
        requested = _checkpoint_load_num_threads()
        previous = torch.get_num_threads()
        changed = requested != previous
        if changed:
            torch.set_num_threads(requested)
        try:
            yield
        finally:
            if changed:
                torch.set_num_threads(previous)


@torch.no_grad()
@_merged_load_cpu_threads()
def load_merged_state_dict(
    module: torch.nn.Module,
    module_state_dict: Dict[str, Any],
    optimizer: Optional[Union[torch.optim.Optimizer, ParallelOptimizer]] = None,
    optimizer_state_dict: Optional[Dict[str, Any]] = None,
    *,
    device: Union[str, torch.device] = None
):
    """
    Load the merged state dicts to the module, and optionally the optimizer to a specified device.

    Non-parallel parameters and buffers are loaded leniently:
    missing and unexpected keys are ignored, and the module keeps its current values for them.
    Every ParallelModule must find all its parameters and persistent buffers;
    otherwise a RuntimeError is raised.

    Merged checkpoints with non-parallel optimizer names can restore these
    parameters in a different registration order. Older merged checkpoints
    store only positional IDs and require the original registration order.

    Args:
        module (torch.nn.Module): the module to be loaded
        module_state_dict (Dict[str, Any]): the merged model state dict
        optimizer (Optional[torch.optim.Optimizer]): the optimizer to be loaded
        optimizer_state_dict (Optional[Dict[str, Any]]): the merged optimizer state dict
        device (Union[str, torch.device]): the device to put the module and optimizer state dicts.
            Use torch.cuda.current_device() if it is None.

    Returns:
        None
    """
    device = device or torch.cuda.current_device()

    if optimizer is not None and optimizer_state_dict is not None:
        optimizer_state_dict = _align_merged_optimizer_state(optimizer, optimizer_state_dict)

    module.to(device)

    # ParallelModule._load_from_state_dict loads each ParallelModule from the merged keys,
    # so this one call loads the whole module.
    # strict=False keeps the non-parallel part lenient; only the ParallelModules' missing keys raise.
    missing_keys = module.load_state_dict(module_state_dict, strict=False).missing_keys
    parallel_prefixes = [name + '.' if name else '' for name, m in module.named_modules() if isinstance(m, ParallelModule)]
    missing_keys = [key for key in missing_keys if any(key.startswith(p) for p in parallel_prefixes)]
    if missing_keys:
        raise RuntimeError(f'Missing key(s) in state_dict: {missing_keys}.')

    if optimizer is not None and optimizer_state_dict is not None:
        # Direct installation consumes the target layout immediately. Only
        # intermediate shards need a serialized copy for a later layout check.
        new_optimizer_state_dict = _trim_optimizer_merged_state_dict(
            module, optimizer._extra_state, optimizer_state_dict, device='cpu', include_layout=False,
        )
        optimizer.load_state_dict(new_optimizer_state_dict)


def _trim_optimizer_merged_state_dict(
    module: torch.nn.Module,
    opt_extra_state: OptimizerExtraState,
    optimizer_state_dict: Dict[str, Any],
    *,
    device: Union[str, torch.device] = None,
    include_layout: bool = True,
) -> Dict[str, Any]:
    """
    Trim the merged state dict to only keep the states needed for the optimizer.

    Args:
        module (torch.nn.Module): the module to be loaded
        opt_extra_state (OptimizerExtraState): the extra state of the optimizer
        optimizer_state_dict (Dict[str, Any]): the merged optimizer state dict
        device (Union[str, torch.device]): the device to put the optimizer state dict.
        include_layout (bool): include the target layout when returning a shard for later use.

    Returns:
        Dict[str, Any]: the trimmed optimizer state dict
    """
    if not _is_supported_optimizer(opt_extra_state.name):
        raise ValueError("Only Adam-like or Muon-like optimizers are supported.")

    device = device or torch.cuda.current_device()

    # handle non-paralleled module parameters
    # make sure the order of the parameters
    pm_name_locs: Dict[str, ModuleParameterLocation] = dict(sorted(opt_extra_state.parallel_module_locs.items(), key=lambda x: x[1].offset))
    pm_modules: List[ParallelModule] = []
    pm_locs = list(pm_name_locs.values())
    for name in pm_name_locs:
        m = get_member_by_name(module, name)
        if not isinstance(m, ParallelModule):
            raise ValueError(f"Module {name} is not a ParallelModule")
        pm_modules.append(m)

    opt_state_dict = optimizer_state_dict['state']
    if opt_state_dict and _NON_PARALLEL_MODULE_ATTR_NAME in pm_name_locs:
        # it should be the last loc
        assert list(pm_name_locs.keys())[-1] == _NON_PARALLEL_MODULE_ATTR_NAME
        reordered_opt_state_dict = {}
        max_opt_state_idx = max(opt_state_dict.keys())
        npp_removed = 0

        # remove non-parallel parameters
        # then add non-parallel parameters at the end of the state dict
        # 1. remove
        for i in range(max_opt_state_idx + 1):
            if npp_removed < len(opt_extra_state.non_parallel_param_locs) \
                and i == opt_extra_state.non_parallel_param_locs[npp_removed]:
                npp_removed += 1
            elif i in opt_state_dict:
                reordered_opt_state_dict[i - npp_removed] = opt_state_dict[i]

        # 2. append
        # the location of non-parallel parameters in the merged state dict should be after all parallel module parameters
        start_idx = sum(
            len(pmm.origin_module_metadata.origin_param_names)
            for pmm in pm_modules[:-1]  # the last one is non-parallel module
        )
        for i, loc in enumerate(opt_extra_state.non_parallel_param_locs):
            if loc in opt_state_dict:
                reordered_opt_state_dict[i + start_idx] = opt_state_dict[loc]

        opt_state_dict = reordered_opt_state_dict

    merged_cur = 0  # the current index of the merged state dict
    pm_cur = 0      # the current index of the parallel module in pm_locs
    new_states: Dict[int, Dict[str, Any]] = {}
    new_cur = 0     # the current index of the new state dict
    assert len(optimizer_state_dict['param_groups']) == 1
    effective_state_len = len(optimizer_state_dict['param_groups'][0]['params'])
    while merged_cur < effective_state_len:
        # N: non-paralleled module parameters, P: paralleled module (will have multiple parameters)
        # The parameter list would look like: NNPNPPPN
        # []: the current processing parameter
        # <>: the current processing parallel module
        if (
            pm_cur >= len(pm_modules)  # NNPNPPP[N]:  the ending parameters, no current parallel module
            or new_cur < pm_locs[pm_cur].offset  # [N]N<P>NPPPN: other parameters
        ):
            # non-parallel module
            if merged_cur in opt_state_dict:
                new_states[new_cur] = opt_state_dict[merged_cur]
            merged_cur += 1
            new_cur += 1
        else:
            # NNPN<[P]PP>N: the current parallel module
            # parallel module
            pm_param_count = len(pm_modules[pm_cur].origin_module_metadata.origin_param_names)
            # will map `pm_param_count` parameters in merge state dict
            # to `pm_locs[pm_cur].count` in optimizer state.
            cur_states = {}
            for i in range(pm_param_count):
                if merged_cur + i in opt_state_dict:
                    cur_states[i] = opt_state_dict[merged_cur + i]
            pm_new_states = _opt_load_merged_state_dict(pm_modules[pm_cur], cur_states)
            for idx, value in pm_new_states.items():
                new_states[new_cur + idx] = value
            new_cur += pm_locs[pm_cur].count
            merged_cur += pm_param_count
            pm_cur += 1

    # move the new states to the device if needed
    for idx, state in new_states.items():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                new_states[idx][key] = value.to(device)

    new_optimizer_state_dict = {}
    new_optimizer_state_dict['state'] = new_states
    new_optimizer_state_dict['param_groups'] = copy.deepcopy(optimizer_state_dict['param_groups'])
    new_optimizer_state_dict['param_groups'][0]['params'] = list(range(new_cur))
    if not include_layout:
        return new_optimizer_state_dict

    # the sharded loader checks the optimizer layout against it, as optimizer.state_dict() carries it
    new_optimizer_state_dict[ParallelModule.EXTRA_STATE_KEY] = asdict(opt_extra_state)

    return new_optimizer_state_dict


def _opt_load_merged_state_dict(module: ParallelModule, states: Dict[int, Dict[str, Any]]):
    """
    Args:
        module (ParallelModule): the parallel module
        states (Dict[int, Dict[str, Any]]): the merged optimizer state dict for a parallel module
            key: optimizer parameter index in the merged state dict
            value: the state dict for each attribute, e.g. 'step', 'exp_avg', 'exp_avg_sq' are keys
    """
    with torch.no_grad():
        # orig_name -> state
        # state: Dict[str, Any], e.g. 'step', 'exp_avg', 'exp_avg_sq' are keys
        orig_param_dict: Dict[str, Dict[str, Any]] = {}
        cnt = 0
        origin_param_names = module.origin_module_metadata.origin_param_names
        for name in origin_param_names:
            if cnt in states:  # some parameters may not in the sates when it is not used or requires_grad is False in training
                orig_param_dict[name] = states[cnt]
            cnt = cnt + 1

        if not orig_param_dict:
            return {}

        return _construct_optim_state(module, orig_param_dict)


def _construct_optim_state(module: ParallelModule, orig_param_dict: Mapping[str, Dict[str, Any]]):
    if module.compute_config.use_zero == 1:
        states = _construct_optim_state_zero(module, orig_param_dict)
    elif module.compute_config.use_zero > 1:
        states = _construct_optim_state_zero3(module, orig_param_dict)
    else:
        states = _construct_optim_state_nonzero(module, orig_param_dict)
    if states and any(not p.requires_grad for p in module.parameters()):
        # Slice reconstruction uses full parameter/bucket indices. Match the
        # compact optimizer order used by build_optimizer on the destination.
        params = module.parameters_for_optimizer() if module.compute_config.use_zero else module.parameters()
        slots = (i for i, param in enumerate(params) if param.requires_grad)
        return {i: states[slot] for i, slot in enumerate(slots) if slot in states}
    return states


def _construct_optim_state_zero3(
        module: ParallelModule,
        orig_param_dict: Mapping[str, Dict[str, Any]]
):
    # state for each parameter in the parallel module
    new_states = _construct_optim_state_nonzero(module, orig_param_dict)
    param_state_map = {
        p: new_states[idx]
        for idx, p in enumerate(module.parameters())
        if idx in new_states
    }

    state_dict, opt_param_idx = {}, 0
    opt_param = module.parameters_for_optimizer()
    # first load the params' optimizer state for the reducers's flattened params
    for reducer in module.reducers:
        for bucket in reducer.buckets:
            bucket: Bucket
            # one bucket corresponds to one flattened param
            assert len(opt_param[opt_param_idx].shape) == 1
            state_presence = [param in param_state_map for param in bucket.params]
            if not any(state_presence):
                opt_param_idx += 1
                continue
            if not all(state_presence):
                raise ValueError("Inconsistent optimizer state within one reducer bucket")
            chunk_size = bucket._contiguous_params.shape[0]
            first_state = param_state_map[bucket.params[0]]
            for param in bucket.params[1:]:
                _check_optimizer_state(first_state, param_state_map[param], 'within one reducer bucket', same_slot=False)
            opt_states = {}
            for param in bucket.params:
                sliced_new_val = param_state_map[param]
                offset = reducer.get_param_info(param).bucket_param_buffer_start
                # init the optimizer state
                if not opt_states:
                    for key in sliced_new_val.keys():
                        if key == 'step':
                            opt_states[key] = sliced_new_val[key]
                        else:
                            opt_states[key] = torch.zeros(
                                [chunk_size], dtype=sliced_new_val[key].dtype,
                                device='cpu', requires_grad=False
                            )
                # copy the param's slices to the optimizer's chunk
                for key in opt_states.keys():
                    if key == 'step':
                        continue
                    opt_states[key][offset:offset+sliced_new_val[key].numel()] = sliced_new_val[key]

            state_dict[opt_param_idx] = opt_states
            opt_param_idx += 1

    # load the params' optimizer state that are not in reducers
    reducer_pids = set()
    for reducer in module.reducers:
        reducer_pids.update(id(p) for p in reducer.params)
    for param in module.parameters():
        if id(param) not in reducer_pids:
            if param in param_state_map:
                state_dict[opt_param_idx] = param_state_map[param]
            opt_param_idx += 1

    return state_dict


def _copy_optim_state_slice(destination: torch.Tensor, source: torch.Tensor,
                           offset: int, val_chunks: int):
    """Divide a logical flat slice into owned storage without flattening a copy."""
    count = destination.numel()
    if count == 0:
        return
    if offset == 0 and count == source.numel():
        destination = destination.view(source.shape)
    elif source.is_contiguous():
        source = source.view(-1)[offset:offset + count]
    else:
        # Split a strided range into at most two partial edge rows and one
        # complete middle block. All source slices remain views; recursion is
        # needed only at the edges, not once for every row of a large tensor.
        row_size = source.numel() // source.shape[0]
        row, start = divmod(offset, row_size)
        copied = 0
        if start:
            copied = min(row_size - start, count)
            _copy_optim_state_slice(destination[:copied], source[row], start, val_chunks)
            row += 1
        rows, tail = divmod(count - copied, row_size)
        if rows:
            end = copied + rows * row_size
            _copy_optim_state_slice(destination[copied:end], source[row:row + rows], 0, val_chunks)
            copied = end
        if tail:
            _copy_optim_state_slice(destination[copied:], source[row + rows], 0, val_chunks)
        return

    # Keep the original division, including /1. A device/dtype conversion must
    # happen after source arithmetic to preserve its rounding.
    if (source.device == destination.device
            and torch.result_type(source, 1.0) == destination.dtype):
        torch.div(source, val_chunks, out=destination)
    else:
        destination.copy_(source / val_chunks)


def _construct_optim_state_zero(
        module: ParallelModule,
        orig_param_dict: Mapping[str, Dict[str, Any]],
):
    """
    Construct the optimizer state for a ParallelModule with ZeRO optimization.
    Args:
        module (ParallelModule): the parallel module
        orig_param_dict (Dict[str, Dict[str, Any]]): the original parameter optimizer state
            key: original parameter name
            value: the state dict for each attribute, e.g. 'step', 'exp_avg', 'exp_avg_sq' are keys
    """
    # Resolve identity once instead of scanning all parameters for each bucket.
    local_names = {id(param): name for name, param in module.named_parameters()}
    state_dict, opt_param_idx = {}, 0
    opt_param = module.parameters_for_optimizer()
    for reducer in module.reducers:
        rank_idx, sub_ranks = module._get_zero_subranks(reducer)
        for bucket in reducer.buckets:
            assert len(opt_param[opt_param_idx].shape) == 1
            original_names = [module.dist_param_map[local_names[id(p)].rsplit('_', 1)[0]]
                              for p in bucket.params]
            present = [name in orig_param_dict for name in original_names]
            if not any(present):
                opt_param_idx += 1
                continue
            if not all(present):
                raise ValueError('Inconsistent optimizer state within one reducer bucket')
            assert bucket._contiguous_params.shape[0] % len(sub_ranks) == 0
            chunk_size = bucket._contiguous_params.shape[0] // len(sub_ranks)
            chunk_start = rank_idx * chunk_size
            chunk_end = chunk_start + chunk_size
            first_state = orig_param_dict[original_names[0]]
            step = first_state.get('step')
            # A fully covered chunk can use the result of the division as
            # its owned CPU storage. Keep the zero-filled fallback for
            # padding, split buckets, strided sources and lazy rank files.
            whole_chunk = False
            if len(bucket.params) == 1:
                param = bucket.params[0]
                offset = chunk_start - reducer.get_param_info(param).bucket_param_buffer_start
                whole_chunk = 0 <= offset and offset + chunk_size <= param.numel()

            opt_states = {}
            pending = {}
            for key, value in first_state.items():
                if key == 'step':
                    continue
                if whole_chunk and isinstance(value, torch.Tensor) and value.device.type == 'cpu':
                    meta = module.fullmap[local_names[id(param)]]
                    part = value[meta.slicers]
                    if part.is_contiguous() and part.numel() == param.numel():
                        opt_states[key] = part.view(-1).narrow(0, offset, chunk_size) / meta.val_chunks
                        continue
                # True division promotes integer state. Lazy regions expose
                # their dtype without materializing the full source tensor.
                dtype = value.dtype
                if not (dtype.is_floating_point or dtype.is_complex):
                    dtype = torch.get_default_dtype()
                opt_states[key] = pending[key] = torch.zeros(chunk_size, dtype=dtype, device='cpu')

            for param, original_name in zip(bucket.params, original_names):
                meta = module.fullmap[local_names[id(param)]]
                source_state = orig_param_dict[original_name]
                if original_name != original_names[0]:
                    _check_optimizer_state(first_state, source_state, 'within one reducer bucket', same_slot=False)
                param_start = reducer.get_param_info(param).bucket_param_buffer_start
                # Intersect only real parameter data. Padding stays zero, even
                # when this rank's chunk starts or ends entirely inside padding.
                start = max(param_start, chunk_start)
                end = min(param_start + param.numel(), chunk_end)
                if start >= end:
                    continue
                for key, target in pending.items():
                    source = source_state[key]
                    destination = target[start - chunk_start:end - chunk_start]
                    if isinstance(source, torch.Tensor):
                        _copy_optim_state_slice(destination, source[meta.slicers], start - param_start, meta.val_chunks)
                    else:
                        # Read only the requested interval on direct reshard.
                        flat = start - param_start, end - param_start
                        piece = slice_tensor(source, meta.slicers, flat)
                        _copy_optim_state_slice(destination, piece, 0, meta.val_chunks)

            # Preserve the original field order as well as its values.
            if step is not None:
                opt_states['step'] = step
            state_dict[opt_param_idx] = opt_states
            opt_param_idx += 1

    reducer_pids = {id(param) for reducer in module.reducers for param in reducer.params}
    for param in module.parameters():
        if id(param) not in reducer_pids:
            state = _extract_new_state(
                local_names[id(param)], orig_param_dict, module.dist_param_map, module.fullmap)
            if state is not None:
                state_dict[opt_param_idx] = state
            opt_param_idx += 1
    return state_dict


def _construct_optim_state_nonzero(
        module: ParallelModule,
        orig_param_dict: Mapping[str, Dict[str, Any]]
):
    dist_param_map = module.dist_param_map  # name in parallel module (without tid suffix) -> name in origin module
    param_area_map = module.fullmap         # str -> AttrMeta

    new_states: dict[int, dict[str, torch.Tensor]] = {}
    for index, (local_name, _) in enumerate(module.named_parameters()):
        state = _extract_new_state(
            local_name, orig_param_dict, dist_param_map, param_area_map,
            module.get_zero3_attr_meta(local_name)
        )
        if state is not None:
            new_states[index] = state

    param_state_map = {
        param: index in new_states
        for index, param in enumerate(module.parameters())
    }
    for reducer in module.reducers:
        for bucket in reducer.buckets:
            state_presence = [param_state_map[param] for param in bucket.params]
            if any(state_presence) and not all(state_presence):
                raise ValueError("Inconsistent optimizer state within one reducer bucket")

    return new_states


def _extract_new_state(
        local_name: str,
        orig_param_dict: Mapping[str, Dict[str, Any]],
        dist_param_map: Dict[str, str],
        param_area_map: Dict[str, AttrMeta],
        zero3_info: Optional[Zero3AttrMeta] = None,
        flat: Optional[Tuple[int, int]] = None,
    ) -> Optional[Dict[str, torch.Tensor]]:
    """
    `flat` restricts the result to a range of the parameter's flattened local shard, so a lazy
    checkpoint reader assembles only that range. With `zero3_info` the range is its chunk
    instead, so the two are mutually exclusive.
    """
    name = '_'.join(local_name.split('_')[:-1]) # remove the integer suffix
    assert name in dist_param_map
    attr_meta = param_area_map[local_name]
    orig_name = dist_param_map[name]
    if orig_name not in orig_param_dict:
        return None
    new_val = orig_param_dict[orig_name]
    if zero3_info is not None:
        if flat is not None:
            raise ValueError("`flat` and `zero3_info` are mutually exclusive.")
        flat = (min(zero3_info.start, zero3_info.end), zero3_info.end)
    sliced_new_val = {}
    for key in new_val:
        if key in ('step',):
            sliced_new_val[key] = new_val[key]
        else:
            sliced_new_val[key] = slice_tensor(new_val[key], attr_meta.slicers, flat) / attr_meta.val_chunks
            if zero3_info is not None:
                if sliced_new_val[key].numel() < zero3_info.chunk_size:
                    # padding if needed
                    sliced_new_val[key] = torch.nn.functional.pad(
                        sliced_new_val[key].cpu(),
                        (0, zero3_info.chunk_size - sliced_new_val[key].numel()),
                        mode='constant',
                        value=0.0
                    )
    return sliced_new_val


def _get_valid_name_from_merged_model(
        target_name: str,
        shared_param_names: List[List[str]],
        merged_model_state_dict: Dict[str, Any]
) -> Optional[str]:
    """Find target_name in one set of shared_param_names, then find a name in merged_model_state_dict
    that is in the same set as target_name.
    """
    for shared_names in shared_param_names:
        if target_name in shared_names:
            for name in shared_names:
                if name in merged_model_state_dict:
                    return name
            break
    return None


def _broadcast_gen_files(
    module_class: Type[torch.nn.Module],
    *,
    gen_savedir: Union[str, Path] = './.nnscaler',
    instance_name: Optional[str] = None,
    broadcast_strategy: Union[str, BroadcastGenFilesStrategy],
):
    """
    Broadcast new generated files for a module to all nodes.

    Args:
        module_class (Type[torch.nn.Module]): the original torch module class
        gen_savedir (Union[str, Path]): the directory to save generated code
        instance_name (Optional[str]): the instance name of the generated module. If it is None, will use the default name.
        broadcast_strategy (Union[str, BroadcastGenFilesStrategy]): the broadcast strategy for generated files.

    Returns:
        None
    """

    broadcast_strategy = BroadcastGenFilesStrategy(broadcast_strategy) if isinstance(broadcast_strategy, str) else broadcast_strategy
    if broadcast_strategy == BroadcastGenFilesStrategy.NONE:
        return

    world_size = torch.distributed.get_world_size()
    local_world_size = int(os.environ.get('LOCAL_WORLD_SIZE', default=1))
    assert world_size % local_world_size == 0, "world_size should be a multiple of local_world_size"
    nnode = world_size // local_world_size

    if nnode == 1:
        # no need to broadcast generated files
        return

    curr_rank = torch.distributed.get_rank()

    # use all ranks of each node to broadcast
    _, outdir = _prepare_namespace(gen_savedir, module_class, instance_name)
    files: List[str] = []
    # send file list
    if curr_rank == 0:
        for file in outdir.glob('*'):
            if file.is_file() and (
                broadcast_strategy == BroadcastGenFilesStrategy.ALL or
                (
                    # NO_WEIGHTS excludes both fullmodel.pt.* and npbuffer.pt.
                    # Non-persistent buffers will be initialized via `broadcast_weights`.
                    broadcast_strategy == BroadcastGenFilesStrategy.NO_WEIGHTS
                    and not file.name.startswith(FxModuleParser.ATTR_CONTENT_FILE_STEM)
                    and file.name != FxModuleParser.NON_PERSISTENT_BUFFER_FILE
                ) or
                (
                    # broadcast code files and compute config file
                    # please note the compute config file can be updated
                    # even when the graph is reused.
                    broadcast_strategy == BroadcastGenFilesStrategy.CODE
                    and (file.suffix  == '.py' or file.name == ParallelModule.COMPUTE_CONFIG_FILE)
                )
            ):
                files.append(file.name)
        sent_obj = [files]
    else:
        sent_obj = [None]
    torch.distributed.broadcast_object_list(
        sent_obj,
        src=0,
    )
    # get file list
    if curr_rank != 0:
        files = sent_obj[0]
        # Code files of an earlier generation that are not regenerated this time (e.g. the
        # per-rank files replaced by a shared layout) stay on the other nodes, where nothing
        # cleans the directory, and `_load_parallel_module_class` would pick them up.
        if any(f.endswith('.py') for f in files):
            for stale in outdir.glob(f'{_GENCODE_FILE_PREFIX}[0-9]*.py'):
                if stale.name not in files:
                    stale.unlink(missing_ok=True)

    logger.info(f'File list broadcasted ({len(files)} in total).')

    grouped_files = [[]] # 0th groups for small files (attribute content files excluded)
    for fname in files:
        if not fname.startswith(FxModuleParser.ATTR_CONTENT_FILE_STEM):
            grouped_files[0].append(outdir / fname)
        else:
            grouped_files.append([outdir / fname])

    broadcast_files(grouped_files)

    # wait for all nodes to finish
    torch.distributed.barrier()

    logger.info('Files broadcasted.')


def _collect_dedup_info(parallel_modules: Dict[str, ParallelModule]) -> Tuple[
    Dict[int, Dict[str, Dict[str, AttrMeta]]],
    Dict[str, int],
    Dict[int, Dict[str, Dict[str, AttrMeta]]]
]:
    """
    A helper function that computes the deduplicated attribute information from all ranks.
    Note that this function may be removed in the future and dedup information are computed
    directly at the compilation stage.

    Returns:
        A tuple containing:
            - rank2deduped_fullmap: a mapping from rank id to deduplicated attribute information
            - dedup_group_size: the size of the deduplication group for each parallel module
            - global_fullmaps: a mapping from rank id to full attribute information
    """
    dedup_group_size = {}
    for prefix, parallel_module in parallel_modules.items():
        dedup_group_size[prefix] = parallel_module.module_dedup_group_size

    world_size = torch.distributed.get_world_size()
    global_fullmaps: Dict[
        int, # rank id
        Dict[str, # submodule prefix
            Dict[str, # attribute name in parallel module
                AttrMeta]]
    ] = {}
    for rank in range(world_size):
        global_fullmaps[rank] = {}
        for prefix, m in parallel_modules.items():
            global_fullmaps[rank][prefix] = m.get_attr_meta_map(rank)
    # `dedup_attrs` is a deterministic algorithm, so it produces same results across different ranks
    rank2deduped_fullmap = dedup_attrs(global_fullmaps)

    for prefix, group_size in dedup_group_size.items():
        for rank in range(group_size, world_size):
            assert len(rank2deduped_fullmap[rank].get(prefix, {})) == 0, f'Rank {rank} has non-empty deduped_fullmap: {rank2deduped_fullmap[rank]}'

    return rank2deduped_fullmap, dedup_group_size, global_fullmaps


@torch.no_grad()
def deduped_state_dict(
    module: torch.nn.Module,
    optimizer: Optional[Union[torch.optim.Optimizer, ParallelOptimizer]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Return the state dict only for the ranks that is necessary.
    For details, see `ComputeConfig.optimizer_dedup_group_size`
    and `ComputeConfig.module_dedup_group_size`.

    Args:
        module (torch.nn.Module): the module to get state dict
        optimizer (Optional[Union[torch.optim.Optimizer, ParallelOptimizer]]): the optimizer to get state dict

    Returns:
        Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]: the deduped state dict for the module and optimizer
    """

    cur_rank = torch.distributed.get_rank()
    module_state_dict, opt_state_dict = None, None
    parallel_modules = {prefix: m for prefix, m in module.named_modules() if isinstance(m, ParallelModule)}

    rank2deduped_fullmap, _, _ = _collect_dedup_info(parallel_modules)
    cur_deduped_fullmap = rank2deduped_fullmap[cur_rank]

    # The reason we use `Module.state_dict` on the whole to get the complete state dict
    # instead of call `Module.state_dict` on each submodule
    # is to make sure the hooks to state_dict are called.
    module_state_dict = module.state_dict()
    for key in list(module_state_dict.keys()):
        if key.endswith(ParallelModule.EXTRA_STATE_KEY): # never remove extra state
            continue
        split_names = key.split('.')
        prefix = '.'.join(split_names[:-1]) # remove the last part of the key
        if prefix in parallel_modules:
            if parallel_modules[prefix].compute_config.use_zero > 1:
                # for zero3, we don't use advanced deduplication.
                # TODO: handle zero3 case
                if cur_rank >= parallel_modules[prefix].module_dedup_group_size:
                    module_state_dict.pop(key, None)
            elif prefix not in cur_deduped_fullmap or split_names[-1] not in cur_deduped_fullmap[prefix]:
                module_state_dict.pop(key, None)
        # since replicated non-parallel modules, we only keep weights on rank 0
        elif cur_rank >= 1:
            module_state_dict.pop(key, None)

    if optimizer is not None:
        opt_state_dict = optimizer.state_dict()

        # get the locations of non-parallel module parameters
        # by removing the parallel module locations
        non_parallel_module_locs: Set[int] = set(opt_state_dict['param_groups'][0]['params'])
        for pm_loc in optimizer._extra_state.parallel_module_locs.values():
            non_parallel_module_locs.difference_update(range(pm_loc.offset, pm_loc.offset + pm_loc.count))

        # only keep non-parallel module parameters in rank 0
        if cur_rank > 0:
            for idx in non_parallel_module_locs:
                opt_state_dict['state'].pop(idx, None)

        for pm_prefix, pm_loc in optimizer._extra_state.parallel_module_locs.items():
            dedup_group_size = optimizer._extra_state.parallel_module_configs[pm_prefix].optimizer_dedup_group_size
            # only keep the first `dedup_group_size` ranks' state
            if cur_rank >= dedup_group_size:
                for idx in range(pm_loc.offset, pm_loc.offset + pm_loc.count):
                    opt_state_dict['state'].pop(idx, None)

    return module_state_dict, opt_state_dict


@torch.no_grad()
def load_deduped_state_dict(
    module: torch.nn.Module,
    module_state_dict: Dict[str, Any],
    optimizer: Optional[Union[torch.optim.Optimizer, ParallelOptimizer]] = None,
    optimizer_state_dict: Optional[OptStateDict] = None,
    *,
    device: Union[str, torch.device] = None
) -> None:
    """
    Load the deduped state dicts to the module and optionally the optimizer to a specified device.

    Args:
        module (torch.nn.Module): the module to be loaded
        module_state_dict (Dict[str, Any]): the deduped model state dict
        optimizer (Optional[Union[torch.optim.Optimizer, ParallelOptimizer]]): the optimizer to be loaded
        optimizer_state_dict (Optional[Dict[str, Any]]): the deduped optimizer state dict
        device (Union[str, torch.device]): the device to put the module and optimizer state dicts.
            Use torch.cuda.current_device() if it is None.
    Returns:
        None
    """
    module_state_dict = align_state_dict_names(module, module_state_dict, optimizer, optimizer_state_dict)
    if device is None:
        device = 'cpu' if torch.distributed.get_backend() == 'gloo' else torch.cuda.current_device()
    cur_rank = torch.distributed.get_rank()

    module.to(device)

    # step 1: load deduped state dict at each rank
    missing_keys, unexpected_keys = module.load_state_dict(module_state_dict, strict=False)
    torch.distributed.barrier()
    logger.debug(f'At rank {cur_rank}, state_dict keys: {module_state_dict.keys()}.')
    logger.debug(f'At rank {cur_rank}, missing_keys: {missing_keys}, unexpected_keys: {unexpected_keys}.')

    # step 2: broadcast deduped weights inside 1st scale unit for non-zero3 parallel modules
    # for zero3 modules, the weights are already complete after step 1
    # TODO: refine zero3 modules support
    no_zero3_pms = {
        prefix: m
        for prefix, m in module.named_modules()
        if isinstance(m, ParallelModule) and m.compute_config.use_zero <= 1
    }
    if no_zero3_pms:
        rank2deduped_fullmap, dedup_group_size, _ = _collect_dedup_info(no_zero3_pms)
        logger.debug(f'At rank {cur_rank}, dedup_group_size: {dedup_group_size}, rank2deduped_fullmap: {rank2deduped_fullmap}.')

        # collect dedup info from attr meta maps
        # Key: (prefix, local_name)
        # Value: list[rank]: a list of ranks that have the local_name
        local_name2ranks: Dict[tuple[str, str], list[int]] = {}

        for prefix, m in no_zero3_pms.items():
            for rank in range(dedup_group_size[prefix]):
                for local_name, _ in m.get_attr_meta_map(rank).items():
                    key = (prefix, local_name)
                    if key not in local_name2ranks:
                        local_name2ranks[key] = []
                    local_name2ranks[key].append(rank)

        # create process groups for broadcasting
        broadcast_groups = []
        for key, ranks in local_name2ranks.items():
            if len(ranks) <= 1:
                continue
            # should have sorted.
            ranks.sort()
            logger.debug(f'At rank {cur_rank}, create groups for ranks: {ranks}.')
            broadcast_groups.append(ranks)
        DeviceGroup().get_groups(broadcast_groups)

        torch.distributed.barrier()

        # broadcast weights in parallel modules inside dedup group (most time it is the 1st scale unit)
        # Implementation of `deduped_state_dict` can guarantee that the first rank in each rank group always has the weights
        for key_name, ranks in local_name2ranks.items():
            if len(ranks) <= 1:
                continue
            prefix, local_name = key_name
            if cur_rank in ranks:
                key = f'{prefix}.{local_name}' if prefix else local_name
                broadcast_group = DeviceGroup().get_group(ranks)
                assert prefix in no_zero3_pms, f'Prefix {prefix} not found in parallel_modules: {list(no_zero3_pms.keys())}.'
                pm = no_zero3_pms[prefix]
                assert hasattr(pm, local_name), f'Local name {local_name} not found in {pm}.'
                # the shared tensor will always store in the smallest rank in the dedup group
                if cur_rank == ranks[0]:
                    broadcast_tensor = getattr(pm, local_name)
                    logger.info(f'Broadcast: {key} from {cur_rank}.')
                else:
                    existing_tensor = None
                    logger.info(f'At rank {cur_rank}, try to load: {key} from rank {ranks[0]}.')
                    attr = getattr(pm, local_name)

                    broadcast_tensor = attr.data
                    if key in missing_keys:
                        missing_keys.remove(key)
                    else:
                        # the tensor is already loaded, we need to check if they are equal
                        # it should not come here if _collect_dedup_info is strict
                        existing_tensor = broadcast_tensor.cpu()

                logger.debug(f'At rank {cur_rank}, broadcast from {ranks[0]} to {ranks} for `{key}`.')
                torch.distributed.broadcast(broadcast_tensor, src=ranks[0], group=broadcast_group)

                if cur_rank != ranks[0]:
                    # it should not come here if _collect_dedup_info is strict
                    # anyway, we add an assertion here to make sure
                    if existing_tensor is not None:
                        assert torch.equal(existing_tensor, broadcast_tensor.cpu()), \
                                f'At rank {cur_rank}, the attribute {key} is already loaded, ' \
                                f'but not equal to the broadcasted tensor from rank {ranks[0]}.'

            torch.distributed.barrier()

        for key in missing_keys:
            split_names = key.split('.')
            prefix = '.'.join(split_names[:-1]) # remove the last part of the key
            assert prefix not in no_zero3_pms or cur_rank >= dedup_group_size[prefix], f'At rank {cur_rank}, the missing key {key} should be in non-parallel modules.'

    # At this point
    # - All parallel modules in first scale unit should be complete.
    # - Non-parallel modules in rank0 should be complete. The rest ranks will get the weights via broadcast_weights.
    torch.distributed.barrier()

    # step 3:
    # - broadcast non-parallel module weights from 0th rank to other ranks
    # - broadcast parallel modules weights from 1st scale unit to other units
    broadcast_weights(module)

    if optimizer is not None and optimizer_state_dict is not None:
        if not _is_supported_optimizer(optimizer._extra_state.name):
            raise ValueError("Only Adam-like or Muon-like optimizers are supported.")

        # get the locations of non-parallel module parameters
        # by removing the parallel module locations
        non_parallel_module_locs: Set[int] = set(optimizer_state_dict['param_groups'][0]['params'])
        # a list of tuple to track how to broadcast states
        # Tuple:
        #   0: a list of state idx
        #   1: the dedup group size for the state idx's
        opt_broadcast_groups: List[Tuple[List[int], int]] = []
        for prefix, pm_loc in optimizer._extra_state.parallel_module_locs.items():
            state_range = list(range(pm_loc.offset, pm_loc.offset + pm_loc.count))
            opt_broadcast_groups.append((state_range, optimizer._extra_state.parallel_module_configs[prefix].optimizer_dedup_group_size))
            non_parallel_module_locs.difference_update(state_range)
        # append also works
        # but insert to 0 feels better
        # the dedup size for non-parallel module is 1
        if non_parallel_module_locs:
            # sorted, so that the list follows the same parameter order on every rank
            opt_broadcast_groups.insert(0, (sorted(non_parallel_module_locs), 1))

        # Do not replace entries in the caller's CPU checkpoint while restoring.
        optimizer_state_dict = {**optimizer_state_dict, 'state': optimizer_state_dict['state'].copy()}
        for bg in opt_broadcast_groups:
            _broadcast_opt_state(optimizer_state_dict, *bg, device=device)

        optimizer.load_state_dict(optimizer_state_dict)

    torch.distributed.barrier()


def _broadcast_opt_state(
    optimizer_state_dict: OptStateDict, state_indexes: List[int], dedup_group_size: int,
    *, device: Optional[Union[str, torch.device]] = None,
):
    """
    Broadcast optimizer states inside each stride group.

    `state_indexes` are local optimizer indices, in the same parameter order on every rank of the group.
    The local indices of a parameter can differ across ranks
    (e.g. non-parallel parameters after a module that is inactive on some ranks),
    so states are matched by their position in `state_indexes`.
    """
    from nnscaler.runtime.checkpoint_broadcast import broadcast_checkpoint_tensors

    # All ranks participate in group creation and in the trailing world barrier,
    # even if a pipeline stage has no slots on this rank.
    stride = setup_stride_broadcast_group(dedup_group_size)
    if not state_indexes:
        torch.distributed.barrier()
        return

    if device is None:
        device = 'cpu' if torch.distributed.get_backend(stride.group) == 'gloo' else 'cuda'
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    state = optimizer_state_dict['state']
    if len(stride.ranks) == 1:
        for idx in state_indexes:
            if idx in state:
                state[idx] = {key: value.to(device) for key, value in state[idx].items()}
        torch.distributed.barrier()
        return

    source = torch.distributed.get_rank() == stride.src_rank
    metadata = None
    if source:
        # Receivers must use the same collective schedule as the sender.
        # Carry the in-place decision in the existing metadata broadcast.
        metadata = {
            pos: {
                key: (value.shape, value.dtype, value.is_cuda and value.device == device and value.is_contiguous())
                for key, value in state[idx].items()
            }
            for pos, idx in enumerate(state_indexes) if idx in state
        }
    metadata = _broadcast_single_value(stride.src_rank, stride.group, metadata)
    if metadata and max(metadata) >= len(state_indexes):
        raise RuntimeError('Broadcast source has more optimizer states than this rank can load')

    # Preserve local IDs and dictionary order, including empty states. Pack
    # scalar step counters separately so many AdamW slots need one collective.
    restored = {}
    steps = defaultdict(list)
    entries = []
    for pos, fields in metadata.items():
        idx = state_indexes[pos]
        restored[idx] = dict.fromkeys(fields)
        for key, (shape, dtype, direct) in fields.items():
            if key == 'step' and shape.numel() == 1:
                steps[shape, dtype].append(idx)
            else:
                entries.append((idx, key, shape, dtype, direct))

    for (shape, dtype), indices in steps.items():
        if source:
            values = [state[idx]['step'] for idx in indices]
            if any(v.device != values[0].device for v in values):
                values = [v.to(device) for v in values]
            stacked = torch.stack(values).to(device)
        else:
            stacked = torch.empty((len(indices), *shape), dtype=dtype, device=device)
        torch.distributed.broadcast(stacked, src=stride.src_rank, group=stride.group)
        for idx, step in zip(indices, stacked):
            restored[idx]['step'] = step.clone()

    if entries:
        values = broadcast_checkpoint_tensors(
            [state[idx][key] for idx, key, _, _, _ in entries] if source else None,
            [(shape, dtype) for _, _, shape, dtype, _ in entries],
            direct_cuda=[direct for _, _, _, _, direct in entries],
            src=stride.src_rank, group=stride.group, device=device,
        )
        for (idx, key, _, _, _), value in zip(entries, values):
            restored[idx][key] = value
    state.update(restored)
    torch.distributed.barrier()


def broadcast_weights(module: torch.nn.Module, stride_size: Optional[int] = None):
    """
    Broadcast the weights of the module from the ranks in dedup group to all ranks.

    When you load the deduped state dict to broadcast the weights, you don't need to specify the `stride_size`.

    Args:
        module (torch.nn.Module): the module to be broadcasted
        stride_size (Optional[int]): the stride size for broadcast.
            If it is None, will use the dedup group size of each submodule.
    Returns:
        None
    """
    parallel_modules = {prefix: m for prefix, m in module.named_modules() if isinstance(m, ParallelModule)}

    for prefix, m in module.named_modules():
        if stride_size is not None:
            stride = stride_size
        elif prefix not in parallel_modules:
            stride = 1
        else:
            stride = parallel_modules[prefix].module_dedup_group_size
        _broadcast_weights(m, stride)


def _broadcast_weights(module: torch.nn.Module, stride_size: int):
    broadcast_group = setup_stride_broadcast_group(stride_size)
    rank = torch.distributed.get_rank()
    src_rank, curr_parallel_group, curr_parallel_group_ranks = broadcast_group.src_rank, broadcast_group.group, broadcast_group.ranks
    logger.info(f'Rank-{rank} is broadcasting weights of {module.__class__.__name__} to ranks {curr_parallel_group_ranks}, broadcast source: {src_rank}...')

    if isinstance(module, ParallelModule):
        if not _broadcast_single_value(src_rank, curr_parallel_group, module.non_presistent_buffers_inited):
            module._warn_uninitialized_non_persistent_buffers(raise_error=True)

    # we have a special optimization for ParallelModule
    params = module.parameters_for_broadcast() if isinstance(module, ParallelModule) else list(module.parameters(False))
    logger.info(f'Inplace broadcasting {len(params)} parameters...')
    for i, param in enumerate(params):
        torch.distributed.broadcast(param.data, src=src_rank, group=curr_parallel_group)
        logger.info(f'Inplace broadcasted {i+1}/{len(params)} parameters')

    # NOTE: may batch buffers for efficient broadcast,
    # current implementation is the most memory efficient way.
    buffers = list(module.buffers(False))
    logger.info(f'Inplace broadcasting {len(buffers)} buffers...')
    for buffer in buffers:
        torch.distributed.broadcast(buffer.data, src=src_rank, group=curr_parallel_group)

    if isinstance(module, ParallelModule):
        module.mark_non_persistent_buffers_inited()

    torch.distributed.barrier()


@torch.no_grad()
def load_sharded_state_dict(
    module: torch.nn.Module,
    module_state_dict: Dict[str, Any],
    optimizer: Optional[Union[torch.optim.Optimizer, ParallelOptimizer]] = None,
    optimizer_state_dict: Optional[Dict[str, Any]] = None,
    *,
    device: Union[str, torch.device] = None
):
    """
    Load the sharded state dicts to the module, and optionally the optimizer to a specified device.

    Args:
        module (torch.nn.Module): the module to be loaded
        module_state_dict (Dict[str, Any]): the sharded model state dict
        optimizer (Optional[torch.optim.Optimizer]): the optimizer to be loaded
        optimizer_state_dict (Optional[Dict[str, Any]]): the sharded optimizer state dict
        device (Union[str, torch.device]): the device to put the module and optimizer state dicts.
            Use torch.cuda.current_device() if it is None.

    Returns:
        None
    """

    module_state_dict = align_state_dict_names(module, module_state_dict, optimizer, optimizer_state_dict)
    device = device or torch.cuda.current_device()
    module.to(device)

    module.load_state_dict(module_state_dict)
    if optimizer and optimizer_state_dict:
        optimizer.load_state_dict(optimizer_state_dict)


def sync_grad_when(cond: bool):
    """
    Context manager to enable/disable gradient synchronizations across workers.

    Within this context, gradients will be accumulated
    only when `cond` is True.

    This is needed when

    1. The mode is not end2end model.
       For end2end model, gradients are synchronized across workers automatically.

    2. async is enabled (`compute_config.use_async_reducer` is `True`).

    If both conditions are not satisfied, this function has no effect.

    Example:
        >>> model = parallelize(model, ...)
        >>> accum_steps = ...
        >>> for step in range(accum_steps)
        >>>     with sync_grad_when(step == accum_steps - 1):
        >>>         loss = ...
        >>>         loss.backward()
        >>> optimizer.step()
        >>> optimizer.zero_grad()

    Args:
        cond (bool): whether to synchronize gradients.
    """
    return _runtime_flags(skip_reducer=not cond)


def _construct_parallel_module_stub(metadata):
    pmodules = {
        prefix:
            ParallelModule._unpack(minfo) if prefix != _NON_PARALLEL_MODULE_ATTR_NAME
            else NonParallelModule._unpack(minfo)
        for prefix, minfo in metadata.items()
    }
    real_pmodules = {prefix: m for prefix, m in pmodules.items() if prefix != _NON_PARALLEL_MODULE_ATTR_NAME}

    # whole parallel module
    if len(pmodules) == 1 and list(pmodules.keys())[0] == '':
        module = pmodules['']
    else:
        module = torch.nn.Module()
        for prefix, pmodule in pmodules.items():
            # will also set NonParallelModule
            set_member_by_name(module, prefix, pmodule)

    # mock `named_modules` to list parallel modules in stub module
    def named_modules(
        memo=None,
        prefix: str = "",
        remove_duplicate: bool = True,
    ):
        assert memo is None and prefix == '' and remove_duplicate is True, \
            "Only support default arguments"
        return real_pmodules.items()

    module.named_modules = named_modules

    return module


def _trim_module_merged_state_dict(
    module: torch.nn.Module,
    module_state_dict: Dict[str, Any],
    *,
    device: Union[str, torch.device] = None,
):
    device = device or torch.cuda.current_device()

    parallel_modules = {module_path: m for module_path, m in module.named_modules() if isinstance(m, ParallelModule)}

    trimmed_state_dict = {}
    # collect non-parallel module parameters
    for key, tensor in module_state_dict.items():
        parts = key.split('.')
        if not any('.'.join(parts[:i]) in parallel_modules for i in range(0, len(parts))):
            trimmed_state_dict[key] = tensor.to(device)

    for module_path, pmodule in parallel_modules.items():
        prefix = module_path + '.' if module_path else ''
        trimmed_state_dict.update(
            pmodule.trim_merged_state_dict(
                module_state_dict, prefix=prefix,
                device=device
            )
        )
    return trimmed_state_dict


def _send_trimmed_module_state_dict(
    trimmed_state_dict: Dict[str, torch.Tensor],
    group: torch.distributed.ProcessGroup,
    dst_rank: int,
):
    """
    Send the trimmed state dict to the specified destination rank.

    Args:
        trimmed_state_dict (Dict[str, torch.Tensor]): the trimmed state dict to send.
        dst_rank (int): the destination rank to send the state dict to.
    """
    # send trimmed state dict to rank
    # one tensor each time
    keys = list(trimmed_state_dict.keys())
    shape_dtypes = [(tensor.shape, tensor.dtype) for tensor in trimmed_state_dict.values()]
    torch.distributed.send_object_list([keys, shape_dtypes], group=group, dst=dst_rank)
    for key in keys:
        tensor = trimmed_state_dict[key]
        # NOTE: send is broken if the tensor is not contiguous
        torch.distributed.send(tensor.cuda().contiguous(), group=group, dst=dst_rank)


def _receive_trimmed_module_state_dict(
    src_rank: int,
    group: torch.distributed.ProcessGroup,
    device: Union[str, torch.device] = None,
):
    """
    Receive the trimmed state dict from the specified source rank.

    Args:
        src_rank (int): the source rank to receive the state dict from.
    """
    device = device or torch.cuda.current_device()

    # receive trimmed state dict from rank
    # one at a time
    keys_shape_dtypes=[None, None]
    torch.distributed.recv_object_list(keys_shape_dtypes, group=group, src=src_rank)
    keys: list[str] = keys_shape_dtypes[0]
    shape_dtypes: list[tuple[torch.Size, torch.dtype]] = keys_shape_dtypes[1]

    trimmed_state_dict = {}
    for key, shape_dtype in zip(keys, shape_dtypes):
        tensor = torch.zeros(shape_dtype[0], dtype=shape_dtype[1], device='cuda')
        torch.distributed.recv(tensor, group=group, src=src_rank)
        trimmed_state_dict[key] = tensor.to(device)
    return trimmed_state_dict


def _send_trimmed_opt_state_dict(
    trimmed_opt_state_dict: OptStateDict,
    group: torch.distributed.ProcessGroup,
    dst_rank: int,
):
    """
    Send the trimmed optimizer state dict to the specified destination rank.

    Args:
        trimmed_opt_state_dict (OptStateDict): the trimmed optimizer state dict to send.
        dst_rank (int): the destination rank to send the state dict to.
    """
    # send trimmed optimizer state dict to rank
    # one tensor each time

    # broadcast param groups and state keys/shapes/dtypes via broadcast_object_list
    state_info = {}
    state_keys = list(trimmed_opt_state_dict['state'].keys())
    param_group = trimmed_opt_state_dict['param_groups']
    for idx in state_keys:
        state_info[idx] = {key: (value.shape, value.dtype) for key, value in trimmed_opt_state_dict['state'][idx].items()}
    sent = [state_keys, state_info, param_group]
    torch.distributed.send_object_list(sent, group=group, dst=dst_rank)

    # broadcast step in stack
    step_state_keys = [k for k in state_keys if 'step' in trimmed_opt_state_dict['state'][k]]
    if step_state_keys:
        assert all(
            trimmed_opt_state_dict['state'][k]['step'].dtype ==
            trimmed_opt_state_dict['state'][step_state_keys[0]]['step'].dtype and
            trimmed_opt_state_dict['state'][k]['step'].shape ==
            trimmed_opt_state_dict['state'][step_state_keys[0]]['step'].shape
            for k in step_state_keys
        )
        step_stack = torch.stack(
            [trimmed_opt_state_dict['state'][k]['step'] for k in step_state_keys]
        )
        torch.distributed.send(step_stack.cuda(), group=group, dst=dst_rank)

    # broadcast other states
    # TODO: can be slow?
    for k in state_keys:
        keys = sorted(trimmed_opt_state_dict['state'][k].keys())
        if 'step' in keys:
            keys.remove('step')  # we have done step in previous.
        for key in keys:
            value = trimmed_opt_state_dict['state'][k][key]
            torch.distributed.send(value.data.cuda(), group=group, dst=dst_rank)


def _receive_trimmed_opt_state_dict(
    src_rank: int,
    group: torch.distributed.ProcessGroup,
    device: Union[str, torch.device] = None,
 ) -> OptStateDict:
    """
    Receive the trimmed optimizer state dict from the specified source rank.

    Args:
        src_rank (int): the source rank to receive the state dict from.
    """
    device = device or torch.cuda.current_device()

    # receive trimmed optimizer state dict from rank
    # one at a time
    state_dict_info = [None, None, None]
    torch.distributed.recv_object_list(state_dict_info, group=group, src=src_rank)
    state_keys: list[str] = state_dict_info[0]
    state_info: list[tuple[torch.Size, torch.dtype]] = state_dict_info[1]
    param_group = state_dict_info[2]

    trimmed_opt_state_dict = {
        'state': {},
        'param_groups': param_group
    }
    for key in state_keys:
        trimmed_opt_state_dict['state'][key] = {
            k: torch.zeros(v[0], dtype=v[1], device=device)
            for k, v in state_info[key].items()
        }

    # receive steps
    step_state_keys = [k for k in state_keys if 'step' in trimmed_opt_state_dict['state'][k]]
    if step_state_keys:
        assert all(
            trimmed_opt_state_dict['state'][k]['step'].dtype ==
            trimmed_opt_state_dict['state'][step_state_keys[0]]['step'].dtype and
            trimmed_opt_state_dict['state'][k]['step'].shape ==
            trimmed_opt_state_dict['state'][step_state_keys[0]]['step'].shape
            for k in step_state_keys
        )
        step_stack = torch.zeros(
            len(step_state_keys),
            dtype=trimmed_opt_state_dict['state'][step_state_keys[0]]['step'].dtype,
            device='cuda'
        )
        torch.distributed.recv(step_stack, group=group, src=src_rank)
        for k, v in zip(step_state_keys, step_stack):
            trimmed_opt_state_dict['state'][k]['step'].copy_(v)

    # receive other states
    for k in state_keys:
        keys = sorted(trimmed_opt_state_dict['state'][k].keys())
        if 'step' in keys:
            keys.remove('step')  # we have done step in previous.
        for key in keys:
            value = trimmed_opt_state_dict['state'][k][key].cuda()
            torch.distributed.recv(value, group=group, src=src_rank)
            trimmed_opt_state_dict['state'][k][key] = value.to(device)

    return trimmed_opt_state_dict


def trimmed_broadcast_merged_state_dict(
    module: torch.nn.Module,
    module_state_dict: Optional[Dict[str, Any]] = None,
    optimizer: Optional[Union[torch.optim.Optimizer, ParallelOptimizer]] = None,
    optimizer_state_dict: Optional[Dict[str, Any]] = None,
    *,
    src_rank: int = 0,
    dst_ranks: Optional[list[int]] = None,
    device: Union[str, torch.device] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    trim merged state dict and broadcast to each rank.

    Args:
        module (torch.nn.Module): the module to be loaded
        module_state_dict (Dict[str, Any]): the merged model state dict
        optimizer (Optional[torch.optim.Optimizer]): the optimizer to be loaded
        optimizer_state_dict (Optional[Dict[str, Any]]): the merged optimizer state dict
        device (Union[str, torch.device]): the device to put the module and optimizer state dicts.
            Use torch.cuda.current_device() if it is None.
        src_rank (int): the source rank to load the merged state dict from.
        dst_ranks (Optional[list[int]]): the destination ranks to load the merged state dict to.

    Returns:
        Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
            the trimmed state dicts for the module and optimizer
    """
    device = device or torch.cuda.current_device()
    world_size = torch.distributed.get_world_size()
    dst_ranks = dst_ranks or list(range(world_size))
    if dst_ranks != sorted(set(dst_ranks)):
        raise ValueError(f"Invalid destination ranks: {dst_ranks}. They must be unique and sorted.")
    cur_rank = torch.distributed.get_rank()

    if cur_rank not in dst_ranks or src_rank not in dst_ranks:
        raise ValueError(
            f"Invalid rank configuration. Both current rank ({cur_rank}) and source rank ({src_rank}) "
            f"must be in the destination ranks {dst_ranks}."
        )

    pg = DeviceGroup().get_group(dst_ranks)

    if cur_rank != src_rank and (optimizer_state_dict or module_state_dict):
        raise ValueError("Only the source rank can provide the merged state dicts.")

    rank_metadata = (
        {module_path: m._pack() for module_path, m in module.named_modules() if isinstance(m, ParallelModule)},
        optimizer._extra_state if optimizer else None,
        getattr(optimizer, '_param_routes', None),
        (optimizer._non_parallel_param_names, optimizer._merged_non_parallel_locs) if optimizer else None,
    )
    if hasattr(module, _NON_PARALLEL_MODULE_ATTR_NAME):
        rank_metadata[0][_NON_PARALLEL_MODULE_ATTR_NAME] = getattr(module, _NON_PARALLEL_MODULE_ATTR_NAME)._pack()

    rank_metadatas = [None] * len(dst_ranks) if cur_rank == src_rank else None
    torch.distributed.gather_object(rank_metadata, rank_metadatas, group=pg, dst=src_rank)

    # A pipeline sender may own none of the parameters whose classification
    # changed. Report validation failures through the existing collective so
    # no receiver blocks in recv while the sender raises.
    decision = [optimizer_state_dict is not None, None]
    if cur_rank == src_rank and optimizer_state_dict is not None:
        try:
            _validate_broadcast_layouts(optimizer_state_dict, rank_metadatas)
            optimizer_state_dict = _align_merged_optimizer_state(optimizer, optimizer_state_dict)
        except ValueError as exc:
            decision[1] = str(exc)
    torch.distributed.broadcast_object_list(decision, group=pg, src=src_rank)
    will_load_opt_state, error = decision
    if error is not None:
        raise ValueError(error)

    ret = None

    if cur_rank == src_rank:
        pmodule_stubs = {rank : _construct_parallel_module_stub(r[0]) for rank, r in zip(dst_ranks, rank_metadatas)}
        opt_extra_states = {rank : r[1] for rank, r in zip(dst_ranks, rank_metadatas)}
        for rank in dst_ranks:
            if rank != cur_rank:
                logger.info(f'At rank {src_rank}: Trimming module state dict for rank {rank}')
                trimmed_module_state_dict = _trim_module_merged_state_dict(
                    pmodule_stubs[rank],
                    module_state_dict,
                    device=device,
                )
                logger.info(f'At rank {src_rank}: Sending trimmed module state dict for rank {rank}')
                _send_trimmed_module_state_dict(trimmed_module_state_dict, dst_rank=rank, group=pg)
                del trimmed_module_state_dict

                if will_load_opt_state:
                    logger.info(f'At rank {src_rank}: Trimming optimizer state dict for rank {rank}')
                    trimmed_opt_state_dict = _trim_optimizer_merged_state_dict(
                        pmodule_stubs[rank],
                        opt_extra_states[rank],
                        optimizer_state_dict,
                        device=device,
                    )
                    logger.info(f'At rank {src_rank}: Sending trimmed optimizer state dict for rank {rank}')
                    _send_trimmed_opt_state_dict(trimmed_opt_state_dict, dst_rank=rank, group=pg)
                    del trimmed_opt_state_dict

            torch.distributed.barrier(group=pg)

        # load for self after state dict for all other ranks are sent
        # this can lower gpu memory peak
        logger.info(f'At rank {src_rank}: Trimming module state dict for self rank {cur_rank}')
        trimmed_module_state_dict = _trim_module_merged_state_dict(
                pmodule_stubs[cur_rank],
                module_state_dict,
                device=device,
            )
        if will_load_opt_state:
            logger.info(f'At rank {src_rank}: Trimming optimizer state dict for self rank {cur_rank}')
            trimmed_opt_state_dict = _trim_optimizer_merged_state_dict(
                pmodule_stubs[cur_rank],
                opt_extra_states[cur_rank],
                optimizer_state_dict,
                device=device,
            )
        else:
            trimmed_opt_state_dict = None
        ret = (trimmed_module_state_dict, trimmed_opt_state_dict)
    else:
        for rank in dst_ranks:
            if rank == cur_rank:
                # receive state dict from src_rank
                logger.info(f'At rank {cur_rank}: Receiving trimmed module state dict from rank {src_rank}')
                trimmed_module_state_dict = _receive_trimmed_module_state_dict(src_rank, group=pg)

                if will_load_opt_state:
                    logger.info(f'At rank {cur_rank}: Receiving trimmed optimizer state dict from rank {src_rank}')
                    trimmed_opt_state_dict = _receive_trimmed_opt_state_dict(src_rank, group=pg)
                    # only states and param groups are transferred; restore the extra state like
                    # _trim_optimizer_merged_state_dict does on the source rank
                    trimmed_opt_state_dict[ParallelModule.EXTRA_STATE_KEY] = asdict(optimizer._extra_state)
                else:
                    trimmed_opt_state_dict = None

                ret = (trimmed_module_state_dict, trimmed_opt_state_dict)

            torch.distributed.barrier(group=pg)

    assert ret is not None
    # make it a sharded state dict.
    for module_path, m in module.named_modules():
        prefix = module_path + '.' if module_path else ''
        if isinstance(m, ParallelModule):
            m._add_extra_state(ret[0], prefix)
    if ret[1] is not None:
        _finalize_optimizer_layout(optimizer, ret[1])
    return ret


def load_merged_state_dict_from_rank(
    module: torch.nn.Module,
    module_state_dict: Optional[Dict[str, Any]] = None,
    optimizer: Optional[Union[torch.optim.Optimizer, ParallelOptimizer]] = None,
    optimizer_state_dict: Optional[Dict[str, Any]] = None,
    *,
    src_rank: int = 0,
    dst_ranks: Optional[list[int]] = None,
    device: Union[str, torch.device] = None,
):
    """
    load the merged state dict from rank.

    Only src_rank will load merged state dict to memory (for saving memory),
    and dst_ranks will receive the sharded state dict from src_rank via communication.

    Args:
        module (torch.nn.Module): the module to be loaded
        module_state_dict (Dict[str, Any]): the merged model state dict
        optimizer (Optional[torch.optim.Optimizer]): the optimizer to be loaded
        optimizer_state_dict (Optional[Dict[str, Any]]): the merged optimizer state dict
        device (Union[str, torch.device]): the device to put the module and optimizer state dicts.
            Use torch.cuda.current_device() if it is None.
        src_rank (int): the source rank to load the merged state dict from.
        dst_ranks (Optional[list[int]]): the destination ranks to load the merged state dict to.

    Returns:
        None
    """
    device = device or torch.cuda.current_device()
    module.to(device)
    trimmed_module_state_dict, trimmed_opt_state_dict = trimmed_broadcast_merged_state_dict(
        module,
        module_state_dict,
        optimizer,
        optimizer_state_dict,
        device='cpu',
        src_rank=src_rank,
        dst_ranks=dst_ranks,
    )
    module.load_state_dict(trimmed_module_state_dict)
    if trimmed_opt_state_dict:
        optimizer.load_state_dict(trimmed_opt_state_dict)


@torch.no_grad()
def gather_full_model_state_dict(
    model: torch.nn.Module,
    *,
    device: Union[str, torch.device] = None,
) -> Dict[str, Any]:
    """
    Gather model state dicts from all ranks for all ranks.
    It will firstly try to use a fast way (only support tp with zero0/zero1)
        to gather the state dicts,
        and if it fails, it will fallback to the naive gather/merge/broadcast approach.

    Args:
        model (torch.nn.Module): the module to gather state dicts from
        device: the device to put the merged state dict.
            Use torch.cuda.current_device() if it is None.

    Returns:
        Dict[str, Any]: the merged model state dict
    """
    device = device or torch.cuda.current_device()

    def _state_dict(module: torch.nn.Module, prefix: str):
        state_dict = {}
        if isinstance(module, ParallelModule):
            pm_state_dict = module.gather_state_dict(device=device)
            for key, value in pm_state_dict.items():
                state_dict[f'{prefix}{key}'] = value
            return state_dict
        else:
            # contain the state of the module, but not its descendants
            module._save_to_state_dict(state_dict, prefix, False)
            # recursively save all states in its descendants.
            for name, m in module._modules.items():
                state_dict.update(_state_dict(m, f'{prefix}{name}.'))
            return state_dict

    merged_state_dict = _state_dict(model, '')
    for key in merged_state_dict:
        merged_state_dict[key] = merged_state_dict[key].to(device, non_blocking=True)

    torch.cuda.synchronize()
    torch.distributed.barrier()

    return merged_state_dict
