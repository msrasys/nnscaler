#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from enum import Enum
from functools import partial
import types
from typing import Callable, Any, Dict, Iterable, Optional, Tuple, Type, Union, TypeVar, List, Set, Literal
from pathlib import Path
import inspect
import itertools
import sys
import importlib
from dataclasses import dataclass, asdict, field, replace
from contextlib import contextmanager
import logging
import copy
import os
import shutil
import subprocess
import tempfile
import threading
import time
import warnings
from collections import OrderedDict, defaultdict

import torch
import torch.distributed

from nnscaler.codegen import ModuleCodeGen
from nnscaler.codegen.metadata import compact_metadata_payloads, compact_worker_metadata, worker_metadata_filename
from nnscaler.codegen.serialization import dump_codegen_payload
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
from nnscaler.graph.schedule.predefined import PredefinedSched
from nnscaler.graph.schedule.schedplan import SchedulePlan
from nnscaler.graph.schedule.module_streams import (
    ModuleStreamRule, module_stream_rules_from_env, normalize_module_stream_rules,
    multi_stream_ops_from_env, normalize_multi_stream_ops,
)

from nnscaler.ir.cten import IRObject, IRTensor, IR
from nnscaler.ir.operator import IRBpOperation, IRDataOperation
from nnscaler.ir.tensor import IRFullTensor
from nnscaler.ir.unique import IDGenerator

from nnscaler.runtime.adapter.reducer import Bucket, Reducer, ParamZeroConfig
from nnscaler.runtime.device import DeviceGroup
from nnscaler.runtime.cpu_offloading import CPUOffloadConfig
from nnscaler.runtime.checkpoint_broadcast import broadcast_checkpoint_tensors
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
    merged_load_session,
    load_merged_module,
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
    broadcast_mixed_data,
    gather_mixed_data,
)

logger = logging.getLogger(__name__)

# Metadata emitted by this compiler, independently of a caller's saved config.
_TRACE_METADATA_VERSION = 7


_PREDEFINE_SCHEDS: Dict[str, Callable[[IRGraph, int, int], SchedulePlan]] = {}
_PREDEFINED_INFERENCE_SCHEDS = ['infer_pipe']
_PREDEFINE_SCHED_NAME_PREFIX = 'sched_'
for k, v in PredefinedSched.__dict__.items():
    if isinstance(v, staticmethod) and k.startswith(_PREDEFINE_SCHED_NAME_PREFIX):
        _PREDEFINE_SCHEDS[k[len(_PREDEFINE_SCHED_NAME_PREFIX):]] = getattr(PredefinedSched, k)  # be compatible with python 3.8

_PREDEFINED_POLICIES: Dict[str, Callable[[IRGraph, 'ComputeConfig'], IRGraph]] = {}
_PREDEFINED_POLICIES_NAME_PREFIX = 'pas_'
for k, v in policies.__dict__.items():
    if callable(v) and k.startswith(_PREDEFINED_POLICIES_NAME_PREFIX):
        _PREDEFINED_POLICIES[k[len(_PREDEFINED_POLICIES_NAME_PREFIX):]] = v


def _user_config_for_reuse(user_config: Dict[str, Any]) -> Dict[str, Any]:
    """Ignore the VL checkpoint's location, preserving its model configuration.

    Training can stage the same Vision weights in a per-job local directory.
    Normalize both saved and current configs so existing packages remain usable.
    Copy only the dictionaries on this path; never change runtime model args or
    the saved config, and do not ignore similarly named keys elsewhere.
    """
    result = user_config.copy()
    current = result
    for key in ('__from_trainer_args', 'model_args', 'model_args'):
        child = current.get(key)
        if not isinstance(child, dict):
            return user_config
        current[key] = child.copy()
        current = current[key]
    current.pop('vision_encoder_path', None)
    return result


@dataclass(frozen=True)
class ComputeConfig:
    plan_ngpus: int
    runtime_ngpus: Optional[int] = None

    # whether to fold constant when generating code
    constant_folding: bool = False

    # how to execute the functions during trace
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
    use_fbw: bool = False
    # whether to use async communication for cross-stage collective operations.
    # This option only works for pipeline.
    use_async_comm: bool = False

    # Independent module branches executed on named CUDA streams. Environment
    # defaults are resolved here and serialized, so code reuse is configuration safe.
    module_streams: Tuple[ModuleStreamRule, ...] = field(default_factory=module_stream_rules_from_env)
    # Custom operators with internal side streams need scheduled input lifetime
    # tracking even when no module is moved by the compiler.
    multi_stream_ops: Tuple[str, ...] = field(default_factory=multi_stream_ops_from_env)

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

    # A dict is accepted to support dataclasses.asdict serialization.
    cpu_offload: Optional[CPUOffloadConfig] = None
    # Pipeline input lifetime is independent of where saved activations live.
    # None is an initialization sentinel for the deprecated cpu_offload alias;
    # __post_init__ resolves it to a bool (False by default).
    release_pipeline_inputs: Optional[bool] = None
    # Keep non-scalar pipeline backward roots as gradient edges after their
    # final data read. Independent of activation offload and input-gradient slots.
    release_pipeline_outputs: bool = False

    # Version of metadata recorded in the serialized forward trace. Increment
    # when old graph dumps lack facts needed by current graph transformations.
    # Append it to preserve existing positional arguments (including Python 3.9).
    _trace_metadata_version: int = _TRACE_METADATA_VERSION

    # Compose selected checkpoint regions in OpPlan policies after resolution.
    recompute_merge_adjacent: bool = False
    # Keep the deployed PAS behavior unless single-op checkpoints are selected.
    recompute_single_ops: bool = False

    # Bound CPU submission ahead of completed CUDA backwards; zero is unlimited.
    max_pending_backward_tasks: int = field(
        default_factory=lambda: int(os.environ.get('NNSCALER_MAX_PENDING_BACKWARD_TASKS', '0')))

    def __post_init__(self):
        if type(self._trace_metadata_version) is not int or self._trace_metadata_version < 0:
            raise ValueError('_trace_metadata_version must be a nonnegative integer')
        if type(self.recompute_merge_adjacent) is not bool:
            raise ValueError('recompute_merge_adjacent must be a bool')
        if type(self.recompute_single_ops) is not bool:
            raise ValueError('recompute_single_ops must be a bool')
        if isinstance(self.cpu_offload, dict):
            super().__setattr__('cpu_offload', CPUOffloadConfig(**self.cpu_offload))
        elif self.cpu_offload is not None and not isinstance(self.cpu_offload, CPUOffloadConfig):
            raise TypeError('cpu_offload must be CPUOffloadConfig or a dictionary')
        release_inputs = self.release_pipeline_inputs
        if release_inputs is not None and not isinstance(release_inputs, bool):
            raise ValueError('release_pipeline_inputs must be a bool')
        if not isinstance(self.release_pipeline_outputs, bool):
            raise ValueError('release_pipeline_outputs must be a bool')
        legacy_release = bool(self.cpu_offload and self.cpu_offload.release_pipeline_inputs)
        if legacy_release:
            warnings.warn(
                'CPUOffloadConfig.release_pipeline_inputs is deprecated; use '
                'ComputeConfig.release_pipeline_inputs. An explicit top-level value takes precedence.',
                DeprecationWarning, stacklevel=2,
            )
            super().__setattr__('cpu_offload', replace(self.cpu_offload, release_pipeline_inputs=False))
        super().__setattr__('release_pipeline_inputs', legacy_release if release_inputs is None else release_inputs)
        super().__setattr__('module_streams', normalize_module_stream_rules(self.module_streams))
        super().__setattr__('multi_stream_ops', normalize_multi_stream_ops(self.multi_stream_ops))
        if type(self.max_pending_backward_tasks) is not int or self.max_pending_backward_tasks < 0:
            raise ValueError('max_pending_backward_tasks must be a nonnegative integer')
        if self.max_pending_backward_tasks and self.use_fbw:
            raise ValueError('max_pending_backward_tasks requires complete backward tasks, not use_fbw')
        if self.module_streams and self.use_zero > 1:
            raise ValueError('module_streams currently supports ZeRO 0/1 only')
        if self.multi_stream_ops and self.use_zero > 1:
            raise ValueError('multi_stream_ops currently supports ZeRO 0/1 only')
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

        num_scale_units = self.runtime_ngpus // self.plan_ngpus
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
            if self.release_pipeline_inputs or self.release_pipeline_outputs:
                raise ValueError('Pipeline input/output release is not supported with split backward')
            if not self.use_end2end:
                raise ValueError("use_fbw is only supported in end2end mode.")
            if self.inference_only:
                raise ValueError("use_fbw is not supported in inference mode.")

            from nnscaler.runtime._patch_torch import FBW_SUPPORTED
            if not FBW_SUPPORTED:
                raise ValueError(
                    "fbw is not supported in the current environment. "
                    "Please update pytorch(2.5.0+) and/or python(3.10+) to a higher version."
                )

    def apply_pipeline_scheduler(
            self,
            graph: IRGraph,
            pipeline_nstages: int,
            pipeline_nmicros: int,
            pipeline_scheduler: Union[str, Callable[[IRGraph, int, int], SchedulePlan]]
    ) -> Optional[SchedulePlan]:
        """
        Apply the pipeline scheduler to the graph.
        """
        if not self.use_end2end:
            raise ValueError("pipeline is only supported in end2end mode")
        if pipeline_nmicros <= 0:
            raise ValueError(f"pipeline_nmicros {pipeline_nmicros} must be > 0.")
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
        return sched(graph, pipeline_nmicros, pipeline_nstages)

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
            'user_config': _user_config_for_reuse(self.user_config),
            'inference_only': self.inference_only, # there will be no backward nodes in the graph in inference mode
            'end2end_mode': self.use_end2end,  # end2end_mode can affect the graph generation.
            'trace_strategy': self.trace_strategy,  # different strategy might lead to different graph
            '_trace_metadata_version': vars(self).get('_trace_metadata_version', 0),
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
        return DeviceGroup().get_sync_group(self.plan_ngpus, self.runtime_ngpus)

    def __setstate__(self, state):
        # Legacy pickled objects have no instance value for these default_factory fields.
        self.__dict__.update(module_streams=(), multi_stream_ops=(), max_pending_backward_tasks=0)
        self.__dict__.update(state)

    @classmethod
    def from_checkpoint_dict(cls, config):
        # Missing fields describe a checkpoint produced before these scheduling options.
        # A current process's environment defaults are only for new compilations.
        return cls(**{'module_streams': (), 'multi_stream_ops': (), 'max_pending_backward_tasks': 0, **config})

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
                # A legacy object can see the new dataclass default through
                # attribute lookup/asdict even though it never saved this field.
                raw_fields = vars(cfg) if isinstance(cfg, cls) else cfg
                legacy_trace_metadata = (isinstance(raw_fields, dict)
                                         and '_trace_metadata_version' not in raw_fields)
                raw_cpu = cfg.cpu_offload if isinstance(cfg, cls) else cfg.get('cpu_offload') if isinstance(cfg, dict) else None
                legacy_activation_schedule = (raw_cpu is not None and '_schedule_version' not in
                                              (raw_cpu if isinstance(raw_cpu, dict) else vars(raw_cpu)))
                if isinstance(cfg, cls):
                    cfg = asdict(cfg)
                if isinstance(cfg, dict): # in old version, we save the object directly (not save as dict)
                    if legacy_trace_metadata:
                        cfg['_trace_metadata_version'] = 0
                    if legacy_activation_schedule:
                        cpu_fields = cfg['cpu_offload']
                        if not isinstance(cpu_fields, dict):
                            cpu_fields = asdict(cpu_fields)
                        cfg['cpu_offload'] = dict(cpu_fields, _schedule_version=0)
                    # this can raise if cfg has extra keys.
                    # which means some fields of ComputeConfig has been removed(we should avoid this).
                    # in this case, we just return None.
                    # Loading a saved config must preserve the compiler ABI
                    # that actually produced its code. Normal construction
                    # intentionally normalizes user/YAML rules to today's ABI.
                    result = cls.from_checkpoint_dict(cfg)
                    for saved, rule in zip(cfg.get('module_streams', ()), result.module_streams):
                        version = (saved.get('_codegen_version') if isinstance(saved, dict)
                                   else getattr(saved, '_codegen_version', None))
                        object.__setattr__(rule, '_codegen_version', version)
                    return result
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
        Compare configs for reuse, allowing the VL checkpoint path to change.
        Return False for incompatible versions of ComputeConfig.
        """
        try:
            if isinstance(a, cls) and isinstance(b, cls):
                a = replace(a, user_config=_user_config_for_reuse(a.user_config),
                            _trace_metadata_version=vars(a).get('_trace_metadata_version', 0))
                b = replace(b, user_config=_user_config_for_reuse(b.user_config),
                            _trace_metadata_version=vars(b).get('_trace_metadata_version', 0))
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
        use_zero=compute_config.use_zero,
        zero_ngroups=compute_config.zero_ngroups,
        zero_use_reduce_scatter=compute_config.zero_use_reduce_scatter,
        trace_strategy=compute_config.trace_strategy,
        zero_param_level_sharding=compute_config.zero_param_level_sharding,
        reducer_replicated_params=compute_config.reducer_replicated_params,
        use_fbw=compute_config.use_fbw,
        checkpoint_input_aliases=(compute_config.cpu_offload is not None
                                  or compute_config.recompute_merge_adjacent
                                  or compute_config.recompute_single_ops),
        module_streams=compute_config.module_streams,
        multi_stream_ops=compute_config.multi_stream_ops,
        max_pending_backward_tasks=compute_config.max_pending_backward_tasks,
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


class _CodegenWorkerError(RuntimeError):
    """A local codegen subprocess failed and its captured logs are available."""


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
       legacy non-persistent buffer file (npbuffer.pt), if present,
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

    # broadcast all new generated files except init weights (fullmodel.pt.*, legacy npbuffer.pt).
    # Without weights,
    # you can only construct parallel modules that have no non-persistent buffers with `init_params=False`.
    # Non-persistent buffers (including legacy npbuffer.pt) are also excluded because they are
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


def _config_difference_paths(saved, current, prefix=''):
    """Report differing keys without logging arbitrary user-config values."""
    if isinstance(saved, dict) and isinstance(current, dict):
        for key in sorted(saved.keys() | current.keys(), key=str):
            path = f'{prefix}.{key}' if prefix else str(key)
            if key not in saved or key not in current:
                yield path
            else:
                yield from _config_difference_paths(saved[key], current[key], path)
    elif saved != current:
        yield prefix


def _reuse_mismatch_details(old_config, compute_config, is_config_match,
                            existing_files, expected_candidates):
    details = [f'ComputeConfig match: {is_config_match}.']
    if not is_config_match:
        if old_config is None:
            details.append('Saved compute_config.pt is missing or could not be loaded.')
        else:
            try:
                saved, current = asdict(old_config), asdict(compute_config)
                for config in (saved, current):
                    config['user_config'] = _user_config_for_reuse(config['user_config'])
                paths = list(itertools.islice(_config_difference_paths(
                    saved, current), 21))
                details.append('Differing config fields: ' + ', '.join(paths[:20])
                               + (', ...' if len(paths) > 20 else '') + '.')
            except Exception:
                details.append('Saved and current ComputeConfig could not be inspected.')
    existing = set(existing_files)
    expected = min((set(files) for files in expected_candidates),
                   key=lambda files: len(files ^ existing))
    for label, files in (('Missing files', expected - existing),
                         ('Unexpected files', existing - expected)):
        names = sorted(path.name for path in files)
        if names:
            details.append(f'{label}: ' + ', '.join(names[:20])
                           + (', ...' if len(names) > 20 else '') + '.')
    return ' '.join(details)


def _prepare_and_check_reusable(
        gen_savedir: str,
        module_or_module_class: Union[Type[torch.nn.Module], torch.nn.Module],
        compute_config: ComputeConfig,
        instance_name: Optional[str] = None,
        reuse: ReuseType = ReuseType.MATCH,
        allow_missing_init_weights: bool = False,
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
    current_trace_metadata = (old_config is not None
                              and old_config._trace_metadata_version == _TRACE_METADATA_VERSION)
    is_config_match = current_trace_metadata and ComputeConfig.safe_equals(old_config, compute_config)
    is_graph_config_match = current_trace_metadata and old_config.graph_config == compute_config.graph_config
    trace_meta_files = [
        outdir / FxModuleParser.ATTR_CONTENT_FILE_0,  # just check the first is good enough
        outdir / FxModuleParser.ATTR_MAP_FILE,
    ]

    if reuse == ReuseType.MATCH or reuse == ReuseType.MOO:
        # check if the module is already generated
        expected_output_files = [outdir / _GENCODE_FILE_TEMPLATE.format(rank) for rank in range(compute_config.runtime_ngpus)]
        expected_output_files.extend(trace_meta_files)
        attr_index = outdir / FxModuleParser.ATTR_CONTENT_INDEX_FILE
        legacy_buffers = outdir / FxModuleParser.NON_PERSISTENT_BUFFER_FILE
        # New packages use the attribute index for buffers too. Old packages
        # can instead carry a standalone buffer sidecar, with or without an index.
        if attr_index.exists() or not legacy_buffers.exists():
            expected_output_files.append(attr_index)
        expected_output_files.append(config_file)
        expected_output_files.append(outdir / _GRAPH_DUMP_FILE)
        expected_output_files.append(outdir / _FORWARD_ARGS_DUMP_FILE)
        expected_output_files.append(outdir / ParallelModule.ORIGIN_MODULE_METADATA_FILE)
        if legacy_buffers.exists():
            expected_output_files.append(legacy_buffers)
        # A resume-only staged package can omit initial weights, which would
        # be overwritten by the checkpoint. All code, configuration, mapping,
        # graph metadata, and non-persistent buffers are still mandatory.
        if allow_missing_init_weights and not (outdir / FxModuleParser.ATTR_CONTENT_FILE_0).exists():
            expected_output_files.remove(outdir / FxModuleParser.ATTR_CONTENT_FILE_0)
        compact_expected_output_files = expected_output_files + [outdir / ParallelModule.ATTR_META_FILE]
        legacy_expected_output_files = expected_output_files + [
            outdir / ParallelModule.ATTR_META_FILE_TEMPLATE.format(rank)
            for rank in range(compute_config.runtime_ngpus)
        ]
        existing_output_files = [
            f for f in outdir.glob('*')
            if f.is_file() and (  # just take fullmodel.pt.0 to compare
                not f.name.startswith(FxModuleParser.ATTR_CONTENT_FILE_STEM)
                or f.name in (
                    FxModuleParser.ATTR_CONTENT_FILE_0,
                    FxModuleParser.ATTR_CONTENT_INDEX_FILE,
                )
            )
        ]
        if existing_output_files:
            output_files_match = any(
                all(output_file.exists() for output_file in candidate)
                and len(existing_output_files) == len(candidate)
                for candidate in (compact_expected_output_files, legacy_expected_output_files)
            )
            if is_config_match and output_files_match:
                reusable = True  # everything is matched.
            elif is_config_match \
                and all(f.suffix != '.py'  for f in existing_output_files):
                # No python source code is generated.
                # which means its last generation failed.
                # in this case, we can reuse the same directory safely.
                logger.info(f'Output directory {outdir} is not empty. '
                            f'But no python source code is present. '
                            f'Will reuse the directory and the graph dump if present.')
                # we have to trace the graph again if not all meta files are present.
                if not all([meta_file.exists() for meta_file in trace_meta_files]):
                    _clean_files(outdir)
            elif reuse == ReuseType.MATCH:
                details = _reuse_mismatch_details(
                    old_config, compute_config, is_config_match,
                    existing_output_files,
                    (compact_expected_output_files, legacy_expected_output_files))
                raise RuntimeError(f'Output directory {outdir} is not empty. '
                                   f'And the existing files do not match with current config. '
                                   f'{details} '
                                   f'Check the source revision, launch arguments, and staged files. '
                                   f'If regeneration is needed, regenerate the canonical package '
                                   f'with the intended config and stage it again.')
            else:
                assert reuse == ReuseType.MOO
                if _is_any_gencode_loaded(namespace):
                    raise RuntimeError(f'Output directory {outdir} is already loaded. '
                                       f'You can not override a loaded module.')
                elif is_graph_config_match:
                    # reuse the graph dump
                    _clean_files(outdir, '*.py')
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
            glob_pattern = '*'
        else:
            glob_pattern = '*.py'  # so we can keep graph dumps.
        _clean_files(outdir, glob_pattern)

    return outdir, reusable


def _gen_graph(
    module: torch.nn.Module,
    dummy_forward_args: dict,
    outdir: Path,
    constant_folding: bool,
    end2end_mode: bool = False,
    inference_only: bool = False,
    autoset_requires_grad: bool = True,
):
    # reset environment
    IDGenerator().clear()
    disable_global_graph()

    module.cpu()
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
        fx_graph, dummy_forward_args, outdir, constant_folding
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
        codegen_workers: int = 1,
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
        codegen_workers (int): number of local subprocesses used for per-rank code generation.
    Returns:
        RegenStatus: which part is regenerated.
    """
    if isinstance(codegen_workers, bool) or not isinstance(codegen_workers, int) or codegen_workers < 1:
        raise ValueError(f'codegen_workers must be a positive integer, got {codegen_workers!r}')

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
                    module = module_or_module_class()
                else:
                    module = module_fn()
                    if type(module) != module_or_module_class:
                        raise ValueError(f"module_fn should return a {module_or_module_class} instance.")
            except Exception as e:
                raise RuntimeError(f"Error when creating module instance.") from e
        else:
            module = module_or_module_class

        if module_dtype is not None:
            module = module.to(dtype=module_dtype)

        if any(isinstance(m, CubeModule) for m in module.modules()):
            raise RuntimeError('Parallel modules can not be nested.')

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
            )

        # Attribute serialization is complete and the IR carries metadata,
        # not live weights. The context-manager alias otherwise retains the
        # entire temporary model throughout partitioning and rank codegen,
        # even after deleting `module` below.
        del wrapped_module
        if is_module_class:
            del module

        graph.dump(graph_ckp)
        torch.save(forward_args, forward_args_ckp)
    else:
        ret = RegenStatus.CODE
        logger.info(f"Reuse graph dump in {outdir}")
        graph = IRGraph.load(graph_ckp)
        forward_args = torch.load(forward_args_ckp, weights_only=False)

    graph = pas_policy(graph, compute_config)
    if not isinstance(graph, IRGraph):
        raise RuntimeError("Expected policy return IRGraph")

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
    if graph.sched is not None:
        graph.sched.apply()

    if isinstance(graph.sched, SchedulePlan):
        execplan = ExecutionPlan.from_schedplan(graph.sched)
    else:
        execplan = ExecutionPlan.from_graph(graph)

    execplan = DiffFusion.apply(execplan)
    # plan pass for computation grouping
    if not graph.sched:
        execplan = Grouping.apply(execplan)

    # code generation
    if (
        not execplan.graph.device
        or min(execplan.graph.device) < 0
        or max(execplan.graph.device) >= compute_config.plan_ngpus
    ):
        raise RuntimeError(
            "Graph devices must be a non-empty subset of the NNScaler plan: "
            f"devices={execplan.graph.device} plan_ngpus={compute_config.plan_ngpus}"
        )
    mgener = ModuleCodeGen(
        execplan,
        compute_config.runtime_ngpus,
        plan_ndevs=compute_config.plan_ngpus,
    )
    sgener = None
    if compute_config.use_end2end:
        sgener = ScheduleCodeGen(
            execplan, compute_config.runtime_ngpus,
            release_pipeline_inputs=compute_config.release_pipeline_inputs,
            release_pipeline_outputs=compute_config.release_pipeline_outputs,
        )

    actual_codegen_workers = min(codegen_workers, compute_config.runtime_ngpus)
    if actual_codegen_workers > 1:
        _gencode_in_subprocesses(
            mgener,
            sgener,
            forward_args,
            compute_config,
            outdir,
            actual_codegen_workers,
        )
        return ret

    staging_dir = Path(tempfile.mkdtemp(prefix='.nnscaler-codegen-', dir=outdir))
    try:
        for rank in range(compute_config.runtime_ngpus):
            fname = staging_dir / _GENCODE_FILE_TEMPLATE.format(rank)
            attr_meta_map_fname = staging_dir / ParallelModule.ATTR_META_FILE_TEMPLATE.format(rank)
            mgener.gen(rank,
                forward_args=forward_args,
                outfile=fname,
                attach=False,
                as_parallel_module=True,
                end2end_mode=compute_config.use_end2end,
                outfile_attr_meta_map=attr_meta_map_fname
            )
            # generate temporal schedule code only for end2end module
            # because the code generated is wrong for non-end2end module.
            if compute_config.use_end2end:
                sgener.gen(
                    device=rank,
                    outfile=fname,
                    attach=True
                )
        _compact_attr_meta_files(staging_dir, compute_config.runtime_ngpus)
        _promote_codegen_outputs(staging_dir, outdir, compute_config.runtime_ngpus)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    return ret


def _compact_attr_meta_files(staging_dir: Path, runtime_ngpus: int) -> int:
    """Deduplicate staged per-rank pickle payloads into one versioned metadata file."""
    count = compact_metadata_payloads(staging_dir, (
        (staging_dir / ParallelModule.ATTR_META_FILE_TEMPLATE.format(rank)).read_bytes()
        for rank in range(runtime_ngpus)
    ))
    logger.info(
        'Compacted %d per-rank attribute metadata files into %d unique variants',
        runtime_ngpus,
        count,
    )
    return count


def _remove_legacy_attr_meta_files(outdir: Path) -> None:
    for path in outdir.glob(f'{ParallelModule.ATTR_META_FILE_PREFIX}*.pkl'):
        rank = path.stem[len(ParallelModule.ATTR_META_FILE_PREFIX):]
        if rank.isdigit():
            path.unlink(missing_ok=True)


def _promote_codegen_outputs(staging_dir: Path, outdir: Path, runtime_ngpus: int) -> None:
    for rank in range(runtime_ngpus):
        filename = _GENCODE_FILE_TEMPLATE.format(rank)
        os.replace(staging_dir / filename, outdir / filename)
    os.replace(
        staging_dir / ParallelModule.ATTR_META_FILE,
        outdir / ParallelModule.ATTR_META_FILE,
    )
    _remove_legacy_attr_meta_files(outdir)


def _partition_codegen_ranks(runtime_ngpus: int, codegen_workers: int) -> list[tuple[int, int]]:
    ranks_per_worker, extra_ranks = divmod(runtime_ngpus, codegen_workers)
    ranges = []
    rank_start = 0
    for worker_id in range(codegen_workers):
        rank_end = rank_start + ranks_per_worker + (worker_id < extra_ranks)
        ranges.append((rank_start, rank_end))
        rank_start = rank_end
    return ranges


def _compile_flag_snapshot() -> dict[str, object]:
    return {
        name: value
        for name, value in vars(CompileFlag).items()
        if not name.startswith('__') and not callable(value)
    }


def _worker_log_text(worker_records: list[dict[str, Any]]) -> str:
    log_sections = []
    for record in worker_records:
        log_file = record['log_file']
        try:
            log_text = log_file.read_text(encoding='utf-8', errors='replace')
        except OSError as exc:
            log_text = f'<failed to read worker log: {exc}>'
        # Bound the exception size while retaining the traceback at the end of each log.
        if len(log_text) > 64 * 1024:
            log_text = '<log truncated>\n' + log_text[-64 * 1024:]
        rank_start, rank_end = record['rank_range']
        log_sections.append(
            f"worker {record['worker_id']} ranks [{rank_start}, {rank_end}) "
            f"exit code {record['process'].poll()}:\n{log_text}"
        )
    return '\n\n'.join(log_sections)


def _terminate_codegen_workers(worker_records: list[dict[str, Any]]) -> None:
    for record in worker_records:
        process = record['process']
        if process.poll() is None:
            process.terminate()
    for record in worker_records:
        process = record['process']
        if process.poll() is None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
    for record in worker_records:
        record['process'].wait()


def _gencode_in_subprocesses(
        module_codegen: ModuleCodeGen,
        schedule_codegen: Optional[ScheduleCodeGen],
        forward_args: Dict[str, Any],
        compute_config: ComputeConfig,
        outdir: Path,
        codegen_workers: int,
    ) -> None:
    from nnscaler.graph.parser.register import CustomizedOps

    rank_ranges = _partition_codegen_ranks(compute_config.runtime_ngpus, codegen_workers)
    logger.info(
        'Starting multi-process codegen for %d ranks with %d workers: %s',
        compute_config.runtime_ngpus,
        codegen_workers,
        ', '.join(f'[{start}, {end})' for start, end in rank_ranges),
    )
    started_at = time.monotonic()
    staging_dir = Path(tempfile.mkdtemp(prefix='.nnscaler-codegen-', dir=outdir))
    payload_file = None
    worker_records: list[dict[str, Any]] = []
    try:
        payload = {
            'module_codegen': module_codegen,
            'schedule_codegen': schedule_codegen,
            'forward_args': forward_args,
            'end2end_mode': compute_config.use_end2end,
            'gencode_file_template': _GENCODE_FILE_TEMPLATE,
            'compile_flags': _compile_flag_snapshot(),
            'custom_op_emit_registry': dict(CustomizedOps.kOpEmit),
        }
        serialization_started = time.monotonic()
        with tempfile.NamedTemporaryFile(prefix='nnscaler-codegen-', suffix='.pkl', delete=False) as stream:
            payload_file = Path(stream.name)
            serializer = dump_codegen_payload(payload, stream)
            payload_bytes = stream.tell()
        logger.info(
            'Serialized codegen payload with %s: %.2f MiB in %.2f seconds',
            serializer,
            payload_bytes / (1024 * 1024),
            time.monotonic() - serialization_started,
        )

        for worker_id, (rank_start, rank_end) in enumerate(rank_ranges):
            log_file = staging_dir / f'worker{worker_id}.log'
            log_stream = log_file.open('w', encoding='utf-8')
            command = [
                sys.executable,
                '-m',
                'nnscaler.codegen.worker',
                '--payload',
                str(payload_file),
                '--outdir',
                str(staging_dir),
                '--rank-start',
                str(rank_start),
                '--rank-end',
                str(rank_end),
                '--worker-id',
                str(worker_id),
            ]
            try:
                process = subprocess.Popen(
                    command,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, 'OMP_NUM_THREADS': '1',
                         'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
                )
            except Exception:
                log_stream.close()
                raise
            worker_records.append({
                'worker_id': worker_id,
                'rank_range': (rank_start, rank_end),
                'process': process,
                'log_file': log_file,
                'log_stream': log_stream,
                'started_at': time.monotonic(),
            })

        pending_worker_ids = set(range(codegen_workers))
        failed_record = None
        while pending_worker_ids and failed_record is None:
            for worker_id in tuple(pending_worker_ids):
                record = worker_records[worker_id]
                return_code = record['process'].poll()
                if return_code is None:
                    continue
                pending_worker_ids.remove(worker_id)
                record['log_stream'].close()
                if return_code != 0:
                    failed_record = record
                    break
                rank_start, rank_end = record['rank_range']
                logger.info(
                    'Codegen worker %d completed ranks [%d, %d) in %.2f seconds',
                    worker_id,
                    rank_start,
                    rank_end,
                    time.monotonic() - record['started_at'],
                )
            if pending_worker_ids and failed_record is None:
                time.sleep(0.05)

        if failed_record is not None:
            _terminate_codegen_workers(worker_records)
            for record in worker_records:
                if not record['log_stream'].closed:
                    record['log_stream'].close()
            raise _CodegenWorkerError(
                f"Codegen worker {failed_record['worker_id']} failed; all worker logs follow:\n"
                f'{_worker_log_text(worker_records)}'
            )

        missing_files = []
        for rank in range(compute_config.runtime_ngpus):
            filename = _GENCODE_FILE_TEMPLATE.format(rank)
            if not (staging_dir / filename).is_file():
                missing_files.append(filename)
        for rank_start, rank_end in rank_ranges:
            filename = worker_metadata_filename(rank_start, rank_end)
            if not (staging_dir / filename).is_file():
                missing_files.append(filename)
        if missing_files:
            raise _CodegenWorkerError(
                f'Multi-process codegen did not produce expected files: {missing_files}; '
                f'all worker logs follow:\n{_worker_log_text(worker_records)}'
            )

        metadata_started = time.monotonic()
        variants = compact_worker_metadata(staging_dir, rank_ranges, compute_config.runtime_ngpus)
        logger.info('Compacted %d worker metadata bundles covering %d ranks into %d unique variants in %.2f seconds',
                    len(rank_ranges), compute_config.runtime_ngpus, variants, time.monotonic() - metadata_started)
        _promote_codegen_outputs(staging_dir, outdir, compute_config.runtime_ngpus)
        logger.info(
            'Multi-process codegen completed %d ranks with %d workers in %.2f seconds',
            compute_config.runtime_ngpus,
            codegen_workers,
            time.monotonic() - started_at,
        )
    except BaseException:
        _terminate_codegen_workers(worker_records)
        for record in worker_records:
            if not record['log_stream'].closed:
                record['log_stream'].close()
        raise
    finally:
        if payload_file is not None:
            payload_file.unlink(missing_ok=True)
        shutil.rmtree(staging_dir, ignore_errors=True)


def _load_parallel_module_class(
    module_class: Type[torch.nn.Module],
    *,
    gen_savedir: Union[str, Path] = './.nnscaler',
    instance_name: Optional[str] = None,
    rank: Optional[int] = None,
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
    Returns:
        Type[ParallelModule]: the generated module class
    """
    rank = torch.distributed.get_rank() if rank is None else rank
    namespace, _ = _prepare_namespace(gen_savedir, module_class, instance_name)
    gen_imported = importlib.import_module(
        f'{namespace}.{Path(_GENCODE_FILE_TEMPLATE.format(rank)).stem}'
    )
    parallel_module_class = gen_imported.GenModel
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
    allow_missing_init_weights: bool = False,
    build_module_buckets: bool = True,
    broadcast_strategy: Union[str, BroadcastGenFilesStrategy] = 'none',
    autoset_requires_grad: bool = True,
    codegen_workers: int = 1,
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
        pas_policy (Union[str,
            Callable[[IRGraph, ComputeConfig], IRGraph],
            Callable[[IRGraph, ComputeConfig], Iterable[policies.OpPlan]]
        ]): the pas policy,
            it can be a name of builtin policies, or a custom policy function.
        compute_config (ComputeConfig): the environment resource
        reuse (ReuseType): specify which part can be reused.
        gen_savedir (Union[str, Path]): the directory to save generated code
        instance_name (Optional[str]): the instance name of the generated module. If it is None, will use the default name.
        load_module (bool): whether to load the generated module or module class after conversion is done.
        init_module_params (bool): If true, when we construct the module, all its parameters are initialized with the same value with when we traced.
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
        allow_missing_init_weights (bool): accept a resume-only generated package without
            initial fullmodel.pt.<n> shards. Code, compute configuration, attribute metadata
            and non-persistent buffers are still checked. The caller must construct the
            generated class with init_params=False and restore its weights before use.
            This does not skip initialization or relax checkpoint validation by itself.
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
        codegen_workers (int): number of local subprocesses used for per-rank code generation.
            The actual number is capped at ``compute_config.runtime_ngpus``. A value of 1 keeps
            code generation in the current process.
    Returns:
        Union[ParallelModule, Type[ParallelModule], None]:
            if load_module flag is set, return the converted ParallelModule object or class
            if load_module flag is not set, return None
    """
    if isinstance(codegen_workers, bool) or not isinstance(codegen_workers, int) or codegen_workers < 1:
        raise ValueError(f'codegen_workers must be a positive integer, got {codegen_workers!r}')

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

    # This version describes this compiler's output, not a user setting. A
    # loaded legacy config must retrace once, then save a reusable current graph.
    if vars(compute_config).get('_trace_metadata_version', 0) != _TRACE_METADATA_VERSION:
        compute_config = replace(compute_config, _trace_metadata_version=_TRACE_METADATA_VERSION)

    if isinstance(pas_policy, str):
        if not pas_policy in _PREDEFINED_POLICIES:
            raise ValueError(f"Invalid pas_policy: {pas_policy}")
        pas_policy = partial(policies.fn, policy=_PREDEFINED_POLICIES[pas_policy])
    else:
        if not callable(pas_policy):
            raise ValueError("pas_policy should be a callable or a predefined policy name")
        pas_policy = partial(policies.fn, policy=pas_policy)

    is_module_class = inspect.isclass(module_or_module_class)
    module_class = module_or_module_class if is_module_class else module_or_module_class.__class__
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
            outdir, reusable = _prepare_and_check_reusable(
                gen_savedir, module_class, compute_config, instance_name, reuse,
                allow_missing_init_weights=allow_missing_init_weights)
            if not reusable:
                config_file = outdir / ParallelModule.COMPUTE_CONFIG_FILE
                ComputeConfig.safe_dump_to_file(compute_config, config_file)  # always refresh compute config
                with _compile_flags(compute_config):
                    regen_status = _gencode(
                        module_or_module_class,
                        dummy_forward_args,
                        pas_policy,
                        compute_config,
                        outdir,
                        module_dtype=module_dtype,
                        module_fn=module_fn,
                        autoset_requires_grad=autoset_requires_grad,
                        codegen_workers=codegen_workers,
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
        if isinstance(regen_exception, _CodegenWorkerError):
            raise regen_exception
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
        )
        if is_module_class:
            return parallel_module_class
        else:
            parallel_module = parallel_module_class(init_module_params, build_module_buckets)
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

        non_parallel_extra_state: the extra state for non-parallel modules
            (equivalent to the data saved as key `ParallelModule.EXTRA_STATE_KEY` in state dict)
        non_parallel_param_locs: the parameter locations for non-parallel parameters.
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
            k: ComputeConfig.from_checkpoint_dict(v) if isinstance(v, dict) else v
            for k, v in self.parallel_module_configs.items()
        }
        if self.non_parallel_extra_state is not None and isinstance(self.non_parallel_extra_state, dict):
            self.non_parallel_extra_state = ExtraState(**self.non_parallel_extra_state)


def _complete_vision_optimizer_locs(extra: OptimizerExtraState) -> None:
    """Represent llm-train first-stage ViT's empty ranks explicitly.

    The VL wrapper appends Vision after the language ParallelModule. Its
    first-stage policy assigns Vision to range(vision_worker_size) per plan;
    full-plan Vision already has optimizer locations on every worker.
    """
    for name, config in extra.parallel_module_configs.items():
        workers = config.user_config.get('vision_worker_size')
        if workers is None or workers == config.plan_ngpus or name in extra.parallel_module_locs:
            continue
        if not 0 < workers < config.plan_ngpus or extra.rank % config.plan_ngpus < workers:
            raise ValueError(f"Missing optimizer parameters on an active Vision worker: {name}, rank {extra.rank}.")
        if name != next(reversed(extra.parallel_module_configs)):
            raise ValueError("First-stage Vision must be the last parallel module in the VL optimizer.")
        end = max((loc.offset + loc.count for loc in extra.parallel_module_locs.values()), default=0)
        extra.parallel_module_locs[name] = ModuleParameterLocation(end, 0)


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
    Tuple[int, int, ParamZeroConfig],  # (optimizer_index, param_group_index, extra_info)
    Tuple[int, int, dict[str, Any]],  # (optimizer_index, param_group_index, extra_info as dict)
    # for non-hybrid optimizer with param zero, param_clss can be:
    Tuple[int, ParamZeroConfig],      # (reducer_bucket_sort, extra_info)
    Tuple[int, dict[str, Any]],       # (reducer_bucket_sort, extra_info as dict)
    Tuple[ParamZeroConfig],           # (extra_info)
    Tuple[dict[str, Any]],            # (extra_info as dict)
    int,                              # reducer_bucket_sort
    ParamZeroConfig,                  # extra_info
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


_NON_PARALLEL_MODULE_ATTR_NAME = '_nnscaler_non_parallel_module_'
_SYNC_GRAD_REQUIRED_ATTR = '_nnscaler_sync_grad_required'
# Keep optional identity metadata outside the strict OptimizerExtraState
# schema: older readers ignore/copy unknown optimizer top-level keys.
_OPTIMIZER_NON_PARALLEL_NAMES_KEY = '_nnscaler_non_parallel_param_names'


def _mark_sync_grad_required(module: torch.nn.Module, inputs, output) -> None:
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

    # End-to-end submodules need an outer wrapper that delegates train_step and
    # handles gradients crossing the submodule boundary explicitly.
    nested_end2end = [
        m for m in module.modules()
        if m is not module and isinstance(m, ParallelModule)
        and m.compute_config.use_end2end
    ]
    if nested_end2end and not getattr(module, 'supports_nested_end2end', False):
        raise RuntimeError("End2End module cannot be nested in another module")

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

    non_parallel_parameter_locs: Dict[torch.nn.Parameter, int] = {}
    for idx, p in enumerate(module.parameters()):
        # the order of parameters in module.parameters() is the same
        # with the order of parameters in optimizer.param_groups[0]['params']
        # NOTE: the parameter dedup is done in `module.parameters()`
        if p in non_parallel_parameters_dict:
            non_parallel_parameter_locs[p] = idx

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
            }
        else:
            reducer_config = {
                'async_op': False,
                'zero': 0,
                'max_bucket_size_bytes': None,
                'zero_use_reduce_scatter': False,
                'zero_ngroups': 1,
            }
        non_parallel_module_reducer_config = replace(
            compute_config or compute_configs[0],
            use_zero=reducer_config['zero'],
            use_async_reducer=reducer_config['async_op'],
            reducer_bucket_cap_mb=reducer_config['max_bucket_size_bytes'] / (1024 * 1024)
                if reducer_config['max_bucket_size_bytes'] else None,
            zero_use_reduce_scatter=reducer_config['zero_use_reduce_scatter'],
            zero_ngroups=reducer_config['zero_ngroups'],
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
    opt_module_configs = {
        name: m.compute_config
        for name, m in module.named_modules()
        if isinstance(m, ParallelModule)
    }

    def _local_parameters(module: torch.nn.Module):
        pm_suffix = "_PARALLEL_MODULE_PARAM_SUFFIX"
        def _p_gen(m: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
            if isinstance(m, ParallelModule):
                return [
                    (pm_suffix, p)  # (pm_suffix, p) to meet _named_members requirement
                    for p in (
                        m.parameters_for_optimizer() if m.compute_config.use_zero
                        else m.parameters() # `ParallelModule.merge_partial_states` supports parameters_for_optimizer() only in zero mode
                    )
                    if p is not None and p.requires_grad
                ]
            if not non_parallel_module_use_zero:
                return [
                    (name, p)
                    for name, p in m._parameters.items()
                    if p is not None and p.requires_grad
                ]
            # will handle non-parallel parameters with reducer later
            return []

        gen = module._named_members(_p_gen)

        for idx, (name, param) in enumerate(gen):
            if name.endswith(pm_suffix):  # is a parameter of ParallelModule
                # -1 for removing the dot
                # please note when the whole module is a ParallelModule,
                # the name will be empty after removing the suffix
                name = name[:-len(pm_suffix) - 1]
                if name not in opt_module_locs:
                    opt_module_locs[name] = ModuleParameterLocation(idx, 1)
                else:
                    opt_module_locs[name].count += 1
            yield param

        if not opt_module_locs:
            raise RuntimeError(
                "No parameter found from ParallelModule for optimizer. Please make sure the module contains parameters and they require grad."
            )

        if non_parallel_module_use_zero:
            for param in non_parallel_module_reducer.parameters_for_optimizer():
                yield param
            opt_module_locs[_NON_PARALLEL_MODULE_ATTR_NAME] = ModuleParameterLocation(
                idx + 1,
                len(non_parallel_module_reducer.parameters_for_optimizer())
            )
            opt_module_configs[_NON_PARALLEL_MODULE_ATTR_NAME] = non_parallel_module_reducer_config

    if is_hybrid:
        optimizer = optimizer_fn(_local_parameters(module),
            param_clss,
            **kwargs
        )
    else:
        optimizer: torch.optim.Optimizer = optimizer_fn(_local_parameters(module), **kwargs)
    if not isinstance(module, ParallelModule):
        object.__setattr__(module, _SYNC_GRAD_REQUIRED_ATTR, False)
        module.register_forward_hook(_mark_sync_grad_required)
    optimizer._non_parallel_module_reducer = non_parallel_module_reducer
    optimizer._non_parallel_param_names = [param_original_names[p] for p in non_parallel_parameters]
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

    _complete_vision_optimizer_locs(optimizer._extra_state)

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

    module_graphs_enabled = any(
        rule.cuda_graph for pm in parallel_modules for rule in pm.compute_config.module_streams
    )
    module_graphs_prepared = False
    orig_zero_grad = optimizer.zero_grad
    def _patched_zero_grad(self, set_to_none: bool = True):
        nonlocal module_graphs_prepared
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
        if module_graphs_enabled and not module_graphs_prepared:
            from nnscaler.runtime.module_graph import prepare_module_graphs
            module_graphs_prepared = prepare_module_graphs(module, synchronize=True)

    optimizer.zero_grad = types.MethodType(_patched_zero_grad, optimizer)

    orig_state_dict = optimizer.state_dict
    def _patched_state_dict(self):
        state_dict = orig_state_dict()
        state_dict[ParallelModule.EXTRA_STATE_KEY] = asdict(optimizer._extra_state)
        if self._non_parallel_param_names:
            state_dict[_OPTIMIZER_NON_PARALLEL_NAMES_KEY] = list(self._non_parallel_param_names)
        return state_dict
    optimizer.state_dict = types.MethodType(_patched_state_dict, optimizer)

    orig_load_state_dict = optimizer.load_state_dict
    def _patched_load_state_dict(self, state_dict):
        state_dict.pop(ParallelModule.EXTRA_STATE_KEY, None)
        state_dict.pop(_OPTIMIZER_NON_PARALLEL_NAMES_KEY, None)
        orig_load_state_dict(state_dict)
    optimizer.load_state_dict = types.MethodType(_patched_load_state_dict, optimizer)

    def _sync_grad_required():
        if isinstance(module, ParallelModule):
            return module._sync_grad_required
        return getattr(module, _SYNC_GRAD_REQUIRED_ATTR, False)

    def _reset_sync_grad_required():
        if not isinstance(module, ParallelModule):
            setattr(module, _SYNC_GRAD_REQUIRED_ATTR, False)

    def _sync_shard_grad(self):
        with _runtime_flags(skip_reducer=False):
            if _sync_grad_required():
                _reset_sync_grad_required()  # reentrant safe
                for m in parallel_modules:
                    m.sync_grad()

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
    for opt_state_dict in optimizer_state_dicts:
        opt_extra_state = OptimizerExtraState(**opt_state_dict[ParallelModule.EXTRA_STATE_KEY])
        # Also accept checkpoints saved before empty Vision locations were recorded.
        _complete_vision_optimizer_locs(opt_extra_state)
        if not _is_supported_optimizer(opt_extra_state.name):
            raise ValueError("Only Adam-like or Muon-like optimizers are supported.")
        opt_extra_states[opt_extra_state.rank] = opt_extra_state

        for module_prefix, loc in opt_extra_state.parallel_module_locs.items():
            opt_dedup_group_size = opt_extra_state.parallel_module_configs[module_prefix].optimizer_dedup_group_size
            if module_prefix not in opt_state_dicts:
                opt_state_dicts[module_prefix] = [dict(state={}, param_groups=[]) for _ in range(opt_dedup_group_size)]
            # only collect the state from the first optimizer_dedup_group_size ranks
            if opt_extra_state.rank < opt_dedup_group_size:
                for i in range(loc.offset, loc.offset + loc.count):
                    # if the parameter is not used or requires_grad is False, it will not be in the state dict
                    # the state for each parameters is inserted in Adam in a lazy way.
                    # see https://github.com/pytorch/pytorch/blob/dad1b765848c4f52501c4c60b1c3e6fbd3cc8837/torch/optim/adam.py#L103
                    if i in opt_state_dict['state']:
                        opt_state_dicts[module_prefix][opt_extra_state.rank]['state'][i - loc.offset] = opt_state_dict['state'][i]
                # TODO: inaccurate param_groups, for example, the 'params' in it is not right.
                # we have this to make `ParallelModule.merge_partial_states` happy.
                opt_state_dicts[module_prefix][opt_extra_state.rank]['param_groups'] = copy.deepcopy(opt_state_dict['param_groups'])

        for k, v in opt_state_dict.items():
            if k in (ParallelModule.EXTRA_STATE_KEY, _OPTIMIZER_NON_PARALLEL_NAMES_KEY, 'state'):
                continue
            # no further processing
            # here we assume values from all ranks are the same
            # the value may change, so we deepcopy to make sure the input is not accidentally changed
            # for example, it will updated in `merge_state_dict` function.
            ret_opt_state_dict[k] = copy.deepcopy(v)

    return opt_extra_states, opt_state_dicts, ret_opt_state_dict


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
    if not module_state_dicts:
        raise ValueError("model_state_dicts should not be empty.")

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

    # sort state dicts by rank
    module_state_dicts = _sort_state_dicts(module_state_dicts)

    pm_extra_states, pm_state_dicts, ret_state_dict = _get_parallel_module_state_dict_info(module_state_dicts)
    if optimizer_state_dicts is not None:
        # sort state dicts by rank
        optimizer_state_dicts = _sort_state_dicts(optimizer_state_dicts)
        opt_extra_states, opt_state_dicts, ret_opt_state_dict = _get_optimizer_state_dict_info(optimizer_state_dicts)
        # the new optimizer state dict for ParallelModules
        # key: the parallel module location in the optimizer state
        # value: A tuple of
        #    0. the new state values for the parallel module
        #    (index is the parameter index in parallel module)
        #    1. the module prefix
        #    2. the original parameter names (OriginModuleMetadata.origin_param_names)
        opt_new_pm_states: Dict[ModuleParameterLocation, Tuple[Dict[int, Any], str, List[str]]] = {}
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
            opt_module_locs = [opt_extra_states[i].parallel_module_locs[module_prefix] for i in range(len(opt_extra_states))]

            # We can't assume all ranks have the same opt_module_locs (offset and count)
            # when we use pipeline parallelism, different ranks may have different opt_module_locs
            # fortunately, we can use the location information from any rank to do the merging in following
            # here we always use the location information from rank 0
            # for i in range(1, len(opt_module_locs)):
            #     assert opt_module_locs[i] == opt_module_locs[0]
            opt_new_pm_states[opt_module_locs[0]] = (merged_opt_state_dict['state'], module_prefix, extra_states[0].origin_param_names)

    if opt_new_pm_states:
        pm_orig_param_names: Dict[str, List[str]] = {}
        for k, extra_states in pm_extra_states.items():
            module_prefix = '.'.join(k)
            pm_orig_param_names[module_prefix] = ParallelModule.get_origin_parameter_names([e.param_area_map for e in extra_states])

        # add non-parallel parameters state dict to opt_new_pm_states
        if _NON_PARALLEL_MODULE_ATTR_NAME in opt_state_dicts:
            assert _NON_PARALLEL_MODULE_ATTR_NAME in opt_extra_states[0].parallel_module_locs

            # we also need to merge the state dict for non-parallel parameters when zero is on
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

            opt_new_pm_states[
                opt_extra_states[0].parallel_module_locs[_NON_PARALLEL_MODULE_ATTR_NAME]
            ] = (
                npp_merged_opt_state_dict['state'],
                _NON_PARALLEL_MODULE_ATTR_NAME,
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
        sorted_pm_locs = sorted(opt_new_pm_states.keys(), key=lambda x: x.offset)
        assert len(optimizer_state_dicts[0]['param_groups']) == 1
        orig_effective_state_len = len(optimizer_state_dicts[0]['param_groups'][0]['params'])
        orig_cur_index = 0        # index of orig_states
        ret_states_cur_index = 0  # index of ret_state_dict
        sorted_pm_locs_cur_index = 0 # index of sorted_pm_locs
        while orig_cur_index < orig_effective_state_len:
            if (
                sorted_pm_locs_cur_index >= len(sorted_pm_locs)  # after all parallel module parameters
                or orig_cur_index < sorted_pm_locs[sorted_pm_locs_cur_index].offset  # not in the range of current parallel module
            ):
                # non parallel module paramters
                if orig_cur_index in orig_states:
                    ret_states[ret_states_cur_index] = orig_states[orig_cur_index]
                orig_cur_index += 1
                ret_states_cur_index += 1
            else:
                # parallel module parameters
                pm_loc = sorted_pm_locs[sorted_pm_locs_cur_index]
                state, module_prefix, orignal_param_names = opt_new_pm_states[pm_loc]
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

    module.to(device)

    # non ParallelModule parameters will be loaded here
    # there will be mismatched keys if the module is a ParallelModule or contains ParallelModule
    # so we need to ignore the mismatched keys
    parallel_modules = [
        (name + '.' if name else '', child)
        for name, child in module.named_modules() if isinstance(child, ParallelModule)
    ]
    # Keep the explicit pass for custom/legacy handlers that do not load merged
    # parameters recursively. Completed loads are recorded only for this call;
    # the explicit pass still checks missing keys without copying values twice.
    with merged_load_session(module):
        module.load_state_dict(module_state_dict, strict=False)
        for prefix, child_module in parallel_modules:
            load_merged_module(child_module, module_state_dict, prefix=prefix)

    if optimizer is not None and optimizer_state_dict is not None:
        new_optimizer_state_dict = _trim_optimizer_merged_state_dict(module, optimizer._extra_state, optimizer_state_dict, device='cpu')
        optimizer.load_state_dict(new_optimizer_state_dict)


def _trim_optimizer_merged_state_dict(
    module: torch.nn.Module,
    opt_extra_state: OptimizerExtraState,
    optimizer_state_dict: Dict[str, Any],
    *,
    device: Union[str, torch.device] = None
) -> Dict[str, Any]:
    """
    Trim the merged state dict to only keep the states needed for the optimizer.

    Args:
        module (torch.nn.Module): the module to be loaded
        opt_extra_state (OptimizerExtraState): the extra state of the optimizer
        optimizer_state_dict (Dict[str, Any]): the merged optimizer state dict
        device (Union[str, torch.device]): the device to put the optimizer state dict.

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

        if module.compute_config.use_zero == 1:
            return _construct_optim_state_zero(module, orig_param_dict)
        elif module.compute_config.use_zero > 1:
            return _construct_optim_state_zero3(module, orig_param_dict)
        else:
            return _construct_optim_state_nonzero(module, orig_param_dict)


def _construct_optim_state_zero3(
        module: ParallelModule,
        orig_param_dict: Dict[str, Dict[str, Any]]
):
    # state for each parameter in the parallel module
    new_states = _construct_optim_state_nonzero(module, orig_param_dict)
    param_state_map = {p: new_states[idx] for idx, p in enumerate(module.parameters()) if idx in new_states}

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
                raise ValueError('Inconsistent optimizer state within one reducer bucket')
            chunk_size = bucket._contiguous_params.shape[0]
            opt_states = {}
            for param in bucket.params:
                sliced_new_val = param_state_map[param]
                offset = reducer.get_param_info(param).bucket_param_buffer_start
                if opt_states:
                    if opt_states.keys() != sliced_new_val.keys():
                        raise ValueError('Inconsistent optimizer state keys within one reducer bucket')
                    if 'step' in opt_states and not ParallelModule._safe_tensor_equal(
                            opt_states['step'], sliced_new_val['step']):
                        raise ValueError('Conflicting optimizer state step within one reducer bucket')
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
        orig_param_dict: Dict[str, Dict[str, Any]],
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
            state_presence = [bool(orig_param_dict.get(name)) for name in original_names]
            if not any(state_presence):
                opt_param_idx += 1
                continue
            if not all(state_presence):
                raise ValueError('Inconsistent optimizer state within one reducer bucket')
            assert bucket._contiguous_params.shape[0] % len(sub_ranks) == 0
            chunk_size = bucket._contiguous_params.shape[0] // len(sub_ranks)
            chunk_start = rank_idx * chunk_size
            chunk_end = chunk_start + chunk_size
            opt_states, state_keys, step = {}, None, None
            for param in bucket.params:
                local_name = local_names[id(param)]
                meta = module.fullmap[local_name]
                original_name = module.dist_param_map[local_name.rsplit('_', 1)[0]]
                source_state = orig_param_dict[original_name]
                if state_keys is not None:
                    if set(state_keys) != source_state.keys() - {'step'}:
                        raise ValueError('Inconsistent optimizer state keys within one reducer bucket')
                    if not ParallelModule._safe_tensor_equal(step, source_state.get('step')):
                        raise ValueError('Conflicting optimizer state step within one reducer bucket')
                if state_keys is None:
                    state_keys = [key for key in source_state if key != 'step']
                    step = source_state.get('step')
                    for key in state_keys:
                        # Match true division's dtype, including integer states.
                        dtype = torch.result_type(source_state[key], 1.0)
                        opt_states[key] = torch.zeros(chunk_size, dtype=dtype, device='cpu')

                param_start = reducer.get_param_info(param).bucket_param_buffer_start
                # Intersect only real parameter data. Padding stays zero, even
                # when this rank's chunk starts or ends entirely inside padding.
                start = max(param_start, chunk_start)
                end = min(param_start + param.numel(), chunk_end)
                if start >= end:
                    continue
                for key in state_keys:
                    source = source_state[key][meta.slicers]
                    destination = opt_states[key][start - chunk_start:end - chunk_start]
                    _copy_optim_state_slice(destination, source, start - param_start, meta.val_chunks)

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
        orig_param_dict: Dict[str, Dict[str, Any]]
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

    state_presence = {param: index in new_states for index, param in enumerate(module.parameters())}
    for reducer in module.reducers:
        for bucket in reducer.buckets:
            present = [state_presence[param] for param in bucket.params]
            if any(present) and not all(present):
                raise ValueError('Inconsistent optimizer state within one reducer bucket')

    return new_states


def _extract_new_state(
        local_name: str,
        orig_param_dict: Dict[str, Dict[str, Any]],
        dist_param_map: Dict[str, str],
        param_area_map: Dict[str, AttrMeta],
        zero3_info: Optional[Zero3AttrMeta] = None
) -> Optional[Dict[str, torch.Tensor]]:
    name = '_'.join(local_name.split('_')[:-1]) # remove the integer suffix
    assert name in dist_param_map
    attr_meta = param_area_map[local_name]
    new_val = orig_param_dict.get(dist_param_map[name])
    if not new_val:
        return None
    sliced_new_val = {}
    for key in new_val:
        if key in ('step',):
            sliced_new_val[key] = new_val[key]
        else:
            sliced_new_val[key] = new_val[key][attr_meta.slicers] / attr_meta.val_chunks
            if zero3_info is not None:
                sliced_new_val[key] = sliced_new_val[key].view(-1)[zero3_info.start:zero3_info.end]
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
    if optimizer is not None and optimizer_state_dict is not None and not isinstance(
            getattr(optimizer, '_extra_state', None), OptimizerExtraState):
        raise ValueError('Deduped optimizer loading requires build_optimizer layout metadata')
    module_state_dict = align_state_dict_names(
        module, module_state_dict, optimizer=optimizer, optimizer_state_dict=optimizer_state_dict,
    )
    if optimizer_state_dict is not None:
        optimizer_state_dict = _copy_optimizer_state_metadata(optimizer_state_dict)
    device = device or torch.cuda.current_device()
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

        # Restore one membership at a time in a deterministic global order.
        # Only members synchronize between batches; nonmembers no longer enter
        # a world barrier for every individual parameter. The world barrier at
        # the end of this phase still precedes cross-scale-unit propagation.
        group_keys = defaultdict(list)
        for key_name, ranks in local_name2ranks.items():
            if len(ranks) <= 1:
                continue
            group_keys[tuple(ranks)].append(key_name)
        for ranks, keys in sorted(group_keys.items()):
            if cur_rank not in ranks:
                continue
            broadcast_group = DeviceGroup().get_group(ranks)
            for prefix, local_name in keys:
                key = f'{prefix}.{local_name}' if prefix else local_name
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

            torch.distributed.barrier(group=broadcast_group)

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
            opt_broadcast_groups.insert(0, (list(non_parallel_module_locs), 1))

        for bg in opt_broadcast_groups:
            _broadcast_opt_state(optimizer_state_dict, *bg)

        optimizer.load_state_dict(optimizer_state_dict)

    torch.distributed.barrier()


def _broadcast_opt_state(optimizer_state_dict: OptStateDict, state_indexes: List[int], dedup_group_size: int):
    if not state_indexes:
        return

    rank = torch.distributed.get_rank()
    broadcast_group = setup_stride_broadcast_group(dedup_group_size)
    src_rank, curr_parallel_group, curr_parallel_group_ranks = broadcast_group.src_rank, broadcast_group.group, broadcast_group.ranks

    logger.info(f'Rank-{rank} is broadcasting optimizer states to ranks {curr_parallel_group_ranks}, broadcast source: {src_rank}...')

    # broadcast param groups and state keys/shapes/dtypes via broadcast_object_list
    if rank == src_rank:
        state_info = {}
        for idx in state_indexes:
            if idx in optimizer_state_dict['state']:
                state_info[idx] = {
                    key: (value.shape, value.dtype)
                    for key, value in optimizer_state_dict['state'][idx].items()
                }
        sent = [state_info]
    else:
        sent = [None]
    torch.distributed.broadcast_object_list(
            sent,
            src=src_rank,
            group=curr_parallel_group,
    )
    # Preserve checkpoint dictionary order: optimizer state restoration and
    # subsequent allocation order must not change just to pipeline transfers.
    entries = [(idx, key, shape, dtype)
               for idx, fields in sent[0].items()
               for key, (shape, dtype) in fields.items() if key != 'step']
    step_indices = [idx for idx, fields in sent[0].items() if 'step' in fields]
    step_values = {}
    device = torch.device('cuda', torch.cuda.current_device())
    if step_indices:
        shape, dtype = sent[0][step_indices[0]]['step']
        if any(sent[0][idx]['step'] != (shape, dtype) for idx in step_indices):
            raise ValueError('Optimizer step tensors must have matching shapes and dtypes')
        stacked = (torch.stack([optimizer_state_dict['state'][idx]['step'].to(device)
                                for idx in step_indices]) if rank == src_rank else None)
        step_stack, = broadcast_checkpoint_tensors(
            [stacked] if stacked is not None else None,
            [(tuple([len(step_indices), *shape]), dtype)],
            src=src_rank, group=curr_parallel_group, device=device,
        )
        step_values = {idx: value.clone() for idx, value in zip(step_indices, step_stack)}
    values = ([optimizer_state_dict['state'][idx][key] for idx, key, _, _ in entries]
              if rank == src_rank else None)
    restored = broadcast_checkpoint_tensors(
        values, [(shape, dtype) for _, _, shape, dtype in entries],
        src=src_rank, group=curr_parallel_group,
        device=device,
    )
    values_by_key = {(idx, key): value for (idx, key, _, _), value in zip(entries, restored)}
    for idx, fields in sent[0].items():
        optimizer_state_dict['state'][idx] = {
            key: step_values[idx] if key == 'step' else values_by_key[idx, key]
            for key in fields
        }

    # Partial-ownership modules (first-stage ViT) are absent on other PP ranks.
    # Only the ranks participating in this broadcast must synchronize here.
    torch.distributed.barrier(group=curr_parallel_group)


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
def align_state_dict_names(
    module: torch.nn.Module,
    module_state_dict: Dict[str, Any],
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    optimizer_state_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Align generated ParallelModule parameter/buffer names in a per-rank checkpoint.

    Match by original name and shard metadata, ignoring generated names and tensor
    IDs. Return a shallow copy without copying tensors or modifying the input.
    Module prefixes, original names, partitioning and optimizer parameter order
    must be unchanged. Missing metadata or ambiguous/incompatible matches raise
    ValueError. This adapter is for sharded/deduped, not merged, state dicts.
    When restoring an optimizer, also validate its global module locations or
    saved param_names before loading any weights. Model key order is not an
    optimizer ordering contract.
    """
    def attr_meta_identity(meta: AttrMeta) -> tuple:
        key = asdict(meta)
        # Remove tensor ID from the key as it is not used for identity
        key.pop('tid', None)
        # slice is not hashable in old versions of Python
        key['slicers'] = tuple((s.start, s.stop, s.step) for s in meta.slicers)
        return tuple(key.values())

    def zero3_attr_meta_identity(meta: Union[Zero3AttrMeta, dict]) -> tuple:
        # Keep vl_pp metadata storage unchanged; accept both persisted forms.
        key = asdict(Zero3AttrMeta(**meta)) if isinstance(meta, dict) else asdict(meta)
        key.pop('attr_name', None)
        return tuple(key.values())

    key_map: Dict[str, str] = {}
    extra_states: Dict[str, Any] = {}
    for prefix, pm in module.named_modules():
        if not isinstance(pm, ParallelModule):
            continue
        prefix = f'{prefix}.' if prefix else ''
        extra_key = f'{prefix}{ParallelModule.EXTRA_STATE_KEY}'
        if extra_key not in module_state_dict:
            raise ValueError(f"Cannot align checkpoint names: missing {extra_key}")
        old = ExtraState(**module_state_dict[extra_key])
        current_state: Dict[str, Any] = {}
        pm._add_extra_state(current_state, prefix)
        current = ExtraState(**current_state[extra_key])

        if old.rank != current.rank:
            raise ValueError(f"Cannot align {extra_key}: checkpoint rank changed")

        for field_name in ('plan_ngpus', 'runtime_ngpus', 'use_zero', 'zero_ngroups'):
            if getattr(old.compute_config, field_name) != getattr(current.compute_config, field_name):
                raise ValueError(f"Cannot align {extra_key}: {field_name} changed; load a merged checkpoint instead")

        for field_name in ('origin_param_names', 'origin_state_dict_names', 'origin_shared_param_names'):
            if getattr(old, field_name) != getattr(current, field_name):
                raise ValueError(f"Cannot align {extra_key}: original model metadata {field_name} changed; load a merged checkpoint instead")

        candidates: Dict[tuple, str] = {
            attr_meta_identity(meta): name
            for name, meta in current.param_area_map.items()
        }
        if len(candidates) != len(current.param_area_map):
            raise ValueError(f"Cannot align {extra_key}: ambiguous shard metadata in module param_area_map")

        # Map old parameter names to new parameter names
        name_map: Dict[str, str] = {}

        for old_name, meta in old.param_area_map.items():
            # Consume each match once to keep the old and new shard names in one-to-one correspondence.
            match = candidates.pop(attr_meta_identity(meta), None)
            if match is None:
                raise ValueError(
                    f"Cannot align {prefix}{old_name}: expected one match for "
                    f"{meta.orig_name} with the same shard metadata, found {match}"
                )
            name_map[old_name] = match

        if candidates:
            raise ValueError(f"Cannot align {extra_key}: parameter names are missing from shard metadata")

        # Optimizer state uses positional IDs (or bucket offsets), not model keys.
        if any(name not in name_map for name in old.cube_param_names):
            raise ValueError(f"Cannot align {extra_key}: optimizer parameter names are missing from shard metadata")
        if [name_map[name] for name in old.cube_param_names] != current.cube_param_names:
            raise ValueError(f"Cannot align {extra_key}: optimizer parameter order changed")
        for field_name in ('zero', 'model_idx2opt_idx', 'opt_idx2ranks'):
            if getattr(old, field_name) != getattr(current, field_name):
                raise ValueError(f"Cannot align {extra_key}: optimizer layout {field_name} changed")

        # zero3 config
        if any(name not in name_map for name, meta in (old.zero3_param_metadata or {}).items() if meta is not None):
            raise ValueError(f'Cannot align {extra_key}: ZeRO-3 names are missing from shard metadata')
        old_zero3 = {
            name_map[name]: zero3_attr_meta_identity(meta)
            for name, meta in old.zero3_param_metadata.items() if meta is not None
        } if old.zero3_param_metadata else {}
        new_zero3 = {
            name: zero3_attr_meta_identity(meta)
            for name, meta in current.zero3_param_metadata.items() if meta is not None
        } if current.zero3_param_metadata else {}
        if old_zero3 != new_zero3:
            raise ValueError(f"Cannot align {extra_key}: ZeRO-3 parameter layout changed")

        for name, meta in old.param_area_map.items():
            # Deduped checkpoints legitimately omit tensors, but any payload
            # that is present must agree with the metadata being aligned.
            if f'{prefix}{name}' not in module_state_dict:
                continue
            value = module_state_dict[f'{prefix}{name}']
            zero3_meta = (old.zero3_param_metadata or {}).get(name)
            if isinstance(zero3_meta, dict):
                zero3_meta = Zero3AttrMeta(**zero3_meta)
            expected_shape = (zero3_meta.chunk_size,) if zero3_meta is not None else tuple(meta.sub_shape)
            if not isinstance(value, torch.Tensor) or value.dtype != meta.dtype or tuple(value.shape) != expected_shape:
                raise ValueError(f'Cannot align {prefix}{name}: tensor dtype or shape does not match shard metadata')

        key_map.update({f'{prefix}{old_name}': f'{prefix}{new_name}' for old_name, new_name in name_map.items()})
        extra_states[extra_key] = current_state[extra_key]

    if optimizer is not None and optimizer_state_dict is not None and extra_states:
        _validate_optimizer_checkpoint_layout(module, optimizer, optimizer_state_dict, key_map)

    # create a new adapted state dict with the same type of original state dict
    # And this can also keep the `_metadata` attached to the dict if it exists
    adapted = copy.copy(module_state_dict)
    adapted.clear()
    for key, value in module_state_dict.items():
        new_key = key_map.get(key, key)
        if new_key in adapted:
            raise ValueError(f"Cannot align checkpoint names: key collision at {new_key}")
        adapted[new_key] = extra_states.get(key, value)
    logger.info("Aligned %s checkpoint parameter/buffer names", sum(k != v for k, v in key_map.items()))
    return adapted


def _validate_optimizer_checkpoint_layout(module, optimizer, state_dict, name_map):
    """Validate positional optimizer IDs independently of model dictionary order."""
    current = getattr(optimizer, '_extra_state', None)
    if isinstance(current, OptimizerExtraState):
        metadata = state_dict.get(ParallelModule.EXTRA_STATE_KEY)
        if metadata is None:
            raise ValueError('Cannot verify optimizer parameter order: checkpoint is missing optimizer layout metadata')
        old = OptimizerExtraState(**metadata)
        for field in ('rank', 'name', 'parallel_module_locs', 'non_parallel_param_locs'):
            if getattr(old, field) != getattr(current, field):
                raise ValueError(f'Cannot load optimizer: global parameter layout {field} changed')
        if old.parallel_module_configs.keys() != current.parallel_module_configs.keys():
            raise ValueError('Cannot load optimizer: parallel module locations changed')
        old_nonparallel = old.non_parallel_extra_state
        current_nonparallel = current.non_parallel_extra_state
        if (old_nonparallel is None) != (current_nonparallel is None):
            raise ValueError('Cannot load optimizer: non-parallel reducer layout changed')
        if old_nonparallel is not None:
            for field in ('zero', 'model_idx2opt_idx', 'opt_idx2ranks', 'cube_param_names',
                          'origin_param_names', 'origin_shared_param_names'):
                if getattr(old_nonparallel, field) != getattr(current_nonparallel, field):
                    raise ValueError(f'Cannot load optimizer: non-parallel reducer layout {field} changed')
            old_map = {name: replace(meta, tid=0) for name, meta in old_nonparallel.param_area_map.items()}
            current_map = {name: replace(meta, tid=0) for name, meta in current_nonparallel.param_area_map.items()}
            if old_map != current_map:
                raise ValueError('Cannot load optimizer: non-parallel reducer shard layout changed')
        old_names = state_dict.get(_OPTIMIZER_NON_PARALLEL_NAMES_KEY)
        if old_names is None and old.non_parallel_extra_state is not None:
            old_names = old.non_parallel_extra_state.origin_param_names
        current_names = getattr(optimizer, '_non_parallel_param_names', None)
        if current_names is None and current.non_parallel_extra_state is not None:
            current_names = current.non_parallel_extra_state.origin_param_names
        if old_names is None:
            if current_names:
                raise ValueError('Cannot verify optimizer parameter order for legacy non-parallel parameters; '
                                 'load a merged checkpoint instead')
            old_names = []
        if old_names != (current_names or []):
            raise ValueError('Cannot load optimizer: non-parallel parameter order changed')
        current_groups = optimizer.state_dict()['param_groups']
        saved_groups = state_dict['param_groups']
        if ([group['params'] for group in saved_groups]
                != [group['params'] for group in current_groups]):
            raise ValueError('Cannot load optimizer: positional parameter-group layout changed')
        for saved, current_group in zip(saved_groups, current_groups):
            if 'children' in saved or 'children' in current_group:
                if _hybrid_optimizer_group_layout(saved) != _hybrid_optimizer_group_layout(current_group):
                    raise ValueError('Cannot load optimizer: Hybrid parameter-group layout changed')
        return

    # Raw PyTorch optimizer IDs have no parameter identity. A model state_dict
    # may be reordered, and its order need not match optimizer construction.
    # Require explicit saved names rather than guessing which momentum belongs
    # to a parameter. Names map through the same checked shard-name alignment.
    aliases = defaultdict(set)
    for name, param in module.named_parameters(remove_duplicate=False):
        aliases[id(param)].add(name)
    saved_groups = state_dict.get('param_groups', [])
    if len(saved_groups) != len(optimizer.param_groups):
        raise ValueError('Cannot load optimizer: parameter-group layout changed')
    for saved, current_group in zip(saved_groups, optimizer.param_groups):
        names = saved.get('param_names')
        if names is None:
            raise ValueError('Cannot verify raw optimizer parameter order without saved param_names; '
                             'use build_optimizer or a checkpoint with explicit parameter names')
        if len(names) != len(saved['params']) or len(names) != len(current_group['params']):
            raise ValueError('Cannot load optimizer: named parameter-group layout changed')
        for name, param in zip(names, current_group['params']):
            if not isinstance(name, str):
                raise ValueError('Cannot verify raw optimizer parameter order: param_names must be strings')
            if name_map.get(name, name) not in aliases[id(param)]:
                raise ValueError('Cannot load optimizer: global named parameter order changed')


def _copy_optimizer_state_metadata(state_dict, module=None, optimizer=None):
    # The wrapped optimizer removes its extra state on load; hybrid optimizers
    # also replace nested param-group IDs. Preserve caller-owned metadata while
    # retaining tensor storage and bounded restore memory.
    result = copy.copy(state_dict)
    result['param_groups'] = copy.deepcopy(state_dict['param_groups'])
    result['state'] = {index: copy.copy(state) for index, state in state_dict['state'].items()}
    if module is not None and optimizer is not None and not isinstance(
            getattr(optimizer, '_extra_state', None), OptimizerExtraState):
        names = {id(param): name for name, param in module.named_parameters()}
        for saved, current in zip(result['param_groups'], optimizer.param_groups):
            if 'param_names' in saved:
                # Subsequent raw-optimizer saves must refer to the newly
                # generated names rather than stale checkpoint tensor IDs.
                saved['param_names'] = [names[id(param)] for param in current['params']]
    return result


def _hybrid_optimizer_group_layout(group):
    return (group.get('param_map'), group.get('reverse_param_map'),
            {index: [child.get('params') for child in children]
             for index, children in group.get('children', {}).items()})


def _finalize_sharded_optimizer_state_dict(optimizer, state_dict):
    """Record the destination layout after a trusted merged-to-sharded conversion.

    Call only at conversion writers, after trimming by the destination module's
    metadata. Ordinary sharded loaders must validate the saved identity instead
    of regenerating it from whichever optimizer is loading the checkpoint.
    """
    result = _copy_optimizer_state_metadata(state_dict)
    current = optimizer.state_dict()
    if ([group['params'] for group in result['param_groups']]
            != [group['params'] for group in current['param_groups']]):
        raise ValueError('Trimmed optimizer does not match the destination parameter layout')
    for saved, target in zip(result['param_groups'], current['param_groups']):
        if 'children' in target:
            if (saved.get('children', {}).keys() != target['children'].keys()
                    or any(len(saved['children'][index]) != len(children)
                           for index, children in target['children'].items())):
                raise ValueError('Cannot redistribute a different Hybrid optimizer group structure')
            # Keep saved options (learning rate, decay, etc.), while recording
            # the new local parameter/bucket membership used by Hybrid's loader.
            for index, children in target['children'].items():
                for source_child, target_child in zip(saved['children'][index], children):
                    source_child['params'] = list(target_child['params'])
            for key in ('param_map', 'reverse_param_map'):
                saved[key] = copy.deepcopy(target[key])
    result[ParallelModule.EXTRA_STATE_KEY] = asdict(optimizer._extra_state)
    result.pop(_OPTIMIZER_NON_PARALLEL_NAMES_KEY, None)
    if optimizer._non_parallel_param_names:
        result[_OPTIMIZER_NON_PARALLEL_NAMES_KEY] = list(optimizer._non_parallel_param_names)
    return result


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
    module_state_dict = align_state_dict_names(
        module, module_state_dict, optimizer=optimizer, optimizer_state_dict=optimizer_state_dict,
    )

    device = device or torch.cuda.current_device()
    module.to(device)

    module.load_state_dict(module_state_dict)
    if optimizer and optimizer_state_dict:
        optimizer.load_state_dict(_copy_optimizer_state_metadata(optimizer_state_dict, module, optimizer))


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

    if cur_rank == src_rank:
        if optimizer_state_dict and not optimizer:
            raise ValueError("Optimizer must be provided when loading optimizer state dict.")
    else:
        if optimizer_state_dict or module_state_dict:
            raise ValueError("Only the source rank can provide the merged state dicts.")

    rank_metadata = (
        {module_path: m._pack() for module_path, m in module.named_modules() if isinstance(m, ParallelModule)},
        optimizer._extra_state if optimizer else None,
    )
    if hasattr(module, _NON_PARALLEL_MODULE_ATTR_NAME):
        rank_metadata[0][_NON_PARALLEL_MODULE_ATTR_NAME] = getattr(module, _NON_PARALLEL_MODULE_ATTR_NAME)._pack()

    rank_metadatas = [None] * len(dst_ranks) if cur_rank == src_rank else None
    torch.distributed.gather_object(rank_metadata, rank_metadatas, group=pg, dst=src_rank)

    if cur_rank == src_rank:
        will_load_opt_state = [optimizer_state_dict is not None]
    else:
        will_load_opt_state = [None]
    torch.distributed.broadcast_object_list(will_load_opt_state, group=pg, src=src_rank)
    will_load_opt_state = will_load_opt_state[0]
    if will_load_opt_state and not optimizer:
        raise ValueError("Optimizer must be provided when loading optimizer state dict.")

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
        ret = ret[0], _finalize_sharded_optimizer_state_dict(optimizer, ret[1])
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
