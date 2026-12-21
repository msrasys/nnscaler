#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""
Policy Writing Guidelines

Users can write the policy following the steps:

1. Apply multiref
    If all consumers of a full tensor consume the same subtensor (the partitions are exactly the same), we can skip this step.
2. Apply recompute (if needed)
3. Graph staging (pipeline only)
4. Graph partition & assign
5. Apply schedule (pipeline only)

Note the steps 1, 2, 3 must be finished before any graph partition.

IRDataOperation is recommended to be replicated to all devices.
"""

import ast
from dataclasses import dataclass, field
import logging
from typing import Any, List, Literal, Optional, TYPE_CHECKING, Callable, Iterable, Union
import random

import torch
import more_itertools as mitr

from nnscaler.autodist.apis import parallelize_graph
from nnscaler.autodist.autodist_config import AutoDistConfig
from nnscaler.graph import IRGraph
from nnscaler.graph.function.anchor import IRGraphAnchor
from nnscaler.graph.function.dimops import IRDimops
from nnscaler.graph.function.pyfunc import IRPyFunc
from nnscaler.graph.segment import IRSegment
from nnscaler.ir.operator import IRBpOperation, IRDataOperation, IRFwOperation
from nnscaler.ir import IRCell, IRSubTensor, IRFullTensor
from nnscaler.ir.cten import IR, IRObject
from nnscaler.ir.unique import IDGenerator
from nnscaler.runtime.function import identity, multiref
from nnscaler.utils import load_type


if TYPE_CHECKING:
    from nnscaler.parallel import ComputeConfig, ParallelModule


_logger = logging.getLogger(__name__)


def _tp(graph: IRGraph, node: IRDimops, devs: List[int], idx: int, dim: int):
    if len(devs) > 1:
        sub_nodes = graph.partition(
            node, node.algorithm('dim'), idx=idx, dim=dim, num=len(devs))
    else:
        sub_nodes = [node]
    for devid, sub_node in zip(devs, sub_nodes):
        graph.assign(sub_node, devid)
    return sub_nodes


def _replica(graph: IRGraph, node, devs: List[int]):
    sub_nodes = graph.replicate(node, times=len(devs))
    for devid, sub_node in zip(devs, sub_nodes):
        graph.assign(sub_node, devid)
    return sub_nodes


def is_tensor_in_output(t: IRFullTensor, graph: IRSegment) -> bool:
    for output in IRCell.get_objects_from_complex(graph.outputs()):
        if isinstance(output, IRSubTensor) and output.parent == t:
            return True
    return False


def auto_multiref(graph: IRGraph):
    for ftensor in graph.full_tensors():
        if ftensor.is_grad(): continue
        in_output = int(is_tensor_in_output(ftensor, graph))
        if len(graph.consumers(ftensor)) + in_output > 1:
            graph.multiref(ftensor, comment='auto_multiref')


def pas_dp(graph: IRGraph, cfg: 'ComputeConfig'):
    """
    pure data parallelism policy
    """
    ngpus = cfg.plan_ngpus
    if ngpus != 1:
        raise ValueError("Data parallelism only supports 1 plan GPU")

    # no partition is done, so we can skip multiref safely
    for node in graph.select(ntype=(IRFwOperation, IRDataOperation)):
        _replica(graph, node, [0])
    return graph


def pas_tp(graph: IRGraph, cfg: 'ComputeConfig'):
    """
    random tensor parallelism inside a scale unit, and dp across scale units
    """
    ngpus = cfg.plan_ngpus
    pas_cfg = cfg.pas_config
    enable_random_replicated = pas_cfg.get('enable_random_replicated', False)
    # get the current random state
    state = random.getstate()

    seed = cfg.pas_config.get('seed', 1)  # by default we fix the seed for test reproducibility
    random.seed(seed)
    devs = list(range(ngpus))

    auto_multiref(graph)

    for node in graph.select(ntype=(IRFwOperation, IRDataOperation)):
        if node.name == 'multiref' or isinstance(node, IRGraphAnchor):
            continue
        if isinstance(node, IRDimops):
            configs = node.transform_space()
            if len(configs) == 0 or (enable_random_replicated and random.random() < 0.5):
                _replica(graph, node, devs)
            else:
                configs = sorted(configs, reverse=True,
                                key=lambda config: node.input(config[0]).shape[config[1]])
                random.shuffle(configs)
                for (idx, dim) in configs:
                    if node.input(idx).shape[dim] % len(devs) != 0: continue
                    # only partition when all input tensors are constant on this dim
                    if not node.input(idx).dim_tracks[dim].is_constant: continue
                    if node.algorithm('dim').satisfy(idx=idx, dim=dim, num=len(devs)):
                        _tp(graph, node, devs, idx, dim)
                        break
                else:
                    _replica(graph, node, devs)
        else:
            _replica(graph, node, devs)

    # restore the random state
    random.setstate(state)
    return graph


def pas_pp(graph: IRGraph, cfg: 'ComputeConfig'):
    """
    pipeline parallelism inside a scale unit, and dp across scale units
    """
    nstages = cfg.pas_config.get('pipeline_nstages', 'auto')
    if nstages != 'auto' and nstages != cfg.plan_ngpus:
        raise ValueError("pas_pp requires pipeline_nstages == plan_ngpus")
    return pas_hybrid(graph, cfg)


def pas_data(graph: IRGraph, env_resource: 'ComputeConfig'):
    """
    tensor partition on batch dimension inside a scale unit, and dp across scale units
    """
    ngpus = env_resource.plan_ngpus
    auto_multiref(graph)

    batch_dim = 0
    for dl in graph.select(ntype=IRDataOperation):
        _replica(graph, dl, list(range(ngpus)))

    for node in graph.nodes():
        if isinstance(node, IRFwOperation):
            try:
                algo = node.algorithm('dim')
                idx = 0
                sub_nodes = graph.partition(
                    node, algo, idx=idx, dim=batch_dim, num=ngpus)
            except Exception:
                sub_nodes = graph.replicate(node, ngpus)

            for idx, node in enumerate(sub_nodes):
                graph.assign(node, idx)
    return graph


def pas_hybrid(graph: IRGraph, cfg: 'ComputeConfig'):
    """
    pipeline and tensor parallelism inside a scale unit, and dp across scale units
    """
    if not cfg.use_end2end:
        raise ValueError("Hybrid policy only supports end2end module")

    ngpus: int = cfg.plan_ngpus
    nstages = cfg.pas_config.get('pipeline_nstages', 'auto')
    if nstages == 'auto':
        nstages = cfg.plan_ngpus
    nmicros = cfg.pas_config['pipeline_nmicros']
    scheduler = cfg.pas_config.get('pipeline_scheduler', '1f1b')
    pp_size = cfg.pas_config.get('pipeline_size', nstages)

    if pp_size < 1:
        raise ValueError('pipeline_size must be >= 1 when set')

    if nstages % pp_size != 0:
        raise ValueError(f'invalid pipeline_size {pp_size} for nstages {nstages}')
    if ngpus % pp_size != 0:
        raise ValueError(f'invalid pipeline_size {pp_size} for ngpus {ngpus}')
    tp_size = ngpus // pp_size


    auto_multiref(graph)
    fnodes = graph.select(ntype=IRFwOperation)
    stages = mitr.divide(nstages, fnodes)
    stages = [list(s) for s in stages]
    for idx, stage in enumerate(stages):
        _logger.info(f'> stage {idx}: {stage[0]}')
    graph.staging([s[0] for s in stages])

    stages: List[IRSegment] = graph.select(ntype=IRSegment, flatten=False)
    stages = [s for s in stages if s.isfw()]
    assert len(stages) == nstages, "Internal Error"

    # stage-wise tensor parallelism
    curr_devices = list(range(ngpus))
    for idx, stage in enumerate(stages):
        idx = idx % pp_size
        devs = curr_devices[idx * tp_size: (idx + 1)* tp_size]
        for node in stage.nodes():
            try:
                _tp(graph, node, devs, idx=0, dim=0)
            except Exception as e:
                _replica(graph, node, devs)

    # replicate dataloader
    for dl in graph.select(ntype=IRDataOperation):
        _replica(graph, dl, devs=list(range(ngpus)))

    cfg.apply_pipeline_scheduler(graph, nstages, nmicros, scheduler)
    return graph


def pas_autodist(graph: IRGraph, cfg: 'ComputeConfig') -> Union[IRGraph, Iterable['OpPlan']]:
    from nnscaler.autodist.util import get_default_profile_path

    pas_cfg = cfg.pas_config

    update_freq_config = pas_cfg.get('update_freq', 1)
    if isinstance(update_freq_config, dict):
        update_freqs = update_freq_config.values()
    elif isinstance(update_freq_config, (tuple, list)):
        update_freqs = update_freq_config
    else:
        update_freqs = [update_freq_config]

    if not all(isinstance(freq, int) or (isinstance(freq, str) and freq.isdigit()) for freq in update_freqs):
        raise ValueError(f'update_freq must be int, but got {update_freq_config}')

    update_freqs = set(int(freq) for freq in update_freqs)

    if len(update_freqs) != 1:
        raise ValueError(
            f'autodist only supports a single update_freq, but got {update_freq_config}'
        )
    update_freq = update_freqs.pop()
    if update_freq <= 0:
        raise ValueError(f'update_freq must be positive, but got {update_freq}')

    # optional parameters

    # Note we don't directly pass pipeline_nstages to autodist.
    # when `pipeline_nstages == 'auto'`, we will check if there are options incompatible with pipeline.
    # if we find incompabible options (here use_async_reducer and pipeline_pivots),
    # we will disable pipeline effectively by setting it to 1.
    pipeline_nstages = pas_cfg.get('pipeline_nstages', 'auto')

    if pipeline_nstages == 'auto':
        if cfg.inference_only:
            # Currently we don't support pipeline, so disable pipeline for inference.
            pipeline_nstages = 1
        if not pas_cfg.get('pipeline_pivots'):
            pipeline_nstages = 1
        if not cfg.use_end2end or cfg.use_async_reducer:
            pipeline_nstages = 1
    elif pipeline_nstages > 1:
        if cfg.inference_only:
            raise ValueError("pipeline_nstages > 1 is not supported for inference")
        # the user manually enabled pipeline, should not disable, so raise
        if not pas_cfg.get('pipeline_pivots'):
            raise ValueError("pipeline_pivots must be set to enable pipeline")
        if not cfg.use_end2end:
            raise ValueError("pipeline cannot be enabled if use_end2end is False")
        if cfg.use_async_reducer:
            raise ValueError("pipeline cannot be enabled if use_async_reducer is True")
    else:
        if pipeline_nstages != 1:
            raise ValueError(f"pipeline_nstages must be 1 or 'auto' or >1, but got {pipeline_nstages}")
        if pas_cfg.get('pipeline_pivots'):
            raise ValueError("pipeline_pivots must not be set because pipeline is disabled by pipeline_nstages<=1")

    pipeline_scheduler = pas_cfg.get('pipeline_scheduler', '1f1b')
    if pipeline_scheduler != '1f1b':
        raise ValueError(f"Only 1f1b scheduler is supported in autodist.")

    mesh_col = pas_cfg.get('max_partition_degree', cfg.plan_ngpus)
    if cfg.plan_ngpus % mesh_col != 0:
        raise ValueError(f"plan_ngpus {cfg.plan_ngpus} should be divisible by max_partition_degree {mesh_col}")
    mesh_row = cfg.plan_ngpus // mesh_col
    if pipeline_nstages == 1 and mesh_row != 1:
        raise ValueError("mesh_row should be 1 if pipeline is not enabled")
    memory_constraint = pas_cfg.get('mem_constraint', -1)
    task_name = pas_cfg.get('task_name', '_')
    use_memory_efficient_fp16 = pas_cfg.get('use_memory_efficient_fp16', False)
    use_memory_efficient_bf16 = pas_cfg.get('use_memory_efficient_bf16', False)
    use_fp16 = pas_cfg.get('use_fp16', use_memory_efficient_fp16)
    use_bf16 = pas_cfg.get('use_bf16', use_memory_efficient_bf16)
    profile_dir = pas_cfg.get('profile_dir', None)
    if profile_dir is None:
        profile_dir = get_default_profile_path()
    re_profile = pas_cfg.get('re_profile', False)
    verbose = pas_cfg.get('verbose', False)
    load_plan_path = pas_cfg.get('load_plan_path', None)
    save_plan_path = pas_cfg.get('save_plan_path', None)
    partition_constraints_path = pas_cfg.get('partition_constraints_path', '')
    recompute_modules = pas_cfg.get('recompute_modules', '')
    recompute_ratio = pas_cfg.get('recompute_ratio', 1.0)
    pipeline_pivots = pas_cfg.get('pipeline_pivots', '')
    max_pipeline_bubble_ratio = pas_cfg.get('max_pipeline_bubble_ratio', 0.2)
    max_pipeline_unbalance_ratio = pas_cfg.get('max_pipeline_unbalance_ratio', 0.5)
    use_apex_fused_adam_v2 = pas_cfg.get('use_apex_fused_adam_v2', False)
    parallel_profile = pas_cfg.get('parallel_profile', True)
    transient_mem_coef = pas_cfg.get('transient_mem_coef', 2)
    disable_shared_param_constraint = pas_cfg.get('disable_shared_param_constraint', False)
    solver = pas_cfg.get('solver', 'dp')
    legacy = pas_cfg.get('legacy', True)

    task_name = f'{task_name}_{cfg.plan_ngpus}gpus_{update_freq}update_freq'
    if memory_constraint == -1:
        # consider memory fragmentation and other buffers, use 80% of the memory
        memory_constraint = int(0.8 * torch.cuda.mem_get_info()[1] / 1024 /
                                1024 / 1024)
    if cfg.use_zero:
        if cfg.use_zero > 1:
            raise ValueError(f"autodist only supports zero_stage 1, but got {cfg.use_zero}")
        zero_stage = 1
        zero_ngroups = cfg.zero_ngroups
    else:
        zero_stage = 0
        zero_ngroups = 1
    if use_fp16 or use_bf16:
        support_inkernel_cast = use_apex_fused_adam_v2
        if use_memory_efficient_fp16 or use_memory_efficient_bf16:
            # Check fairseq/optim/fused_adam.py
            # If memory efficient:
            # Considered in opt_resident_mem: fp32 moment1, fp32 moment2.
            # Considered in opt_transient_mem: fp32 weight, fp32 gradient,
            # because fp16 weight and gradient are casted to fp32.
            # Here weight_mem is in fp16, so multiply by (2+2).
            opt_resident_coef = 4
            opt_transient_coef = 0 if support_inkernel_cast else 4
        else:
            # If not memory efficient:
            # Considered in opt_resident_mem: fp32 moment1, fp32 moment2, fp32 weight.
            # Considered in opt_transient_mem: fp32 gradient,
            # because fp16 gradient are casted to fp32.
            # Here weight_mem is in fp16, so multiply by (2+2+2).
            opt_resident_coef = 6
            # inkernel cast between fp32 weight and fp16 grad has not support
            opt_transient_coef = 2 if support_inkernel_cast else 2
    else:
        # Considered in opt_resident_mem: fp32 moment1, fp32 moment2
        # Considered in opt_transient_mem: 0
        # Here weight_mem is in fp32, so multiply by (1+1).
        opt_resident_coef = 2
        opt_transient_coef = 0

    autodist_cfg = AutoDistConfig(
        mesh_row=mesh_row,
        mesh_col=mesh_col,
        update_freq=update_freq,
        task_name=task_name,
        is_train=not cfg.inference_only,
        ignore_small_tensor_threshold=524288,  # 0.5 MB is a good threshold to reduce search time and make the result correct, will refine later
        memory_granularity=524288,             # 0.5 MB is a good threshold to reduce search time and make the result correct, will refine later
        consider_mem=True,
        partition_constraints_path=partition_constraints_path,
        memory_constraint=memory_constraint,
        opt_resident_coef=opt_resident_coef,
        opt_transient_coef=opt_transient_coef,
        verbose=verbose,
        re_profile=re_profile,
        profile_dir=profile_dir,
        world_size=cfg.runtime_ngpus,
        recompute_modules=recompute_modules,
        recompute_ratio=recompute_ratio,
        zero_stage=zero_stage,
        zero_ngroups=zero_ngroups,
        load_plan_path=load_plan_path,
        save_plan_path=save_plan_path,
        pipeline_pivots=pipeline_pivots,
        pipeline_nstages=pipeline_nstages,
        max_pipeline_bubble_ratio=max_pipeline_bubble_ratio,
        max_pipeline_unbalance_ratio=max_pipeline_unbalance_ratio,
        parallel_profile=parallel_profile,
        transient_mem_coef=transient_mem_coef,
        disable_shared_param_constraint=disable_shared_param_constraint,
        solver=solver,
        legacy=legacy,
    )

    result = parallelize_graph(graph, autodist_cfg)
    pas_cfg['pipeline_nmicros'] = update_freq
    return result


@dataclass(unsafe_hash=True, frozen=True)
class OpPartition:
    """
    OpPartition represents a partition plan for an operator dimension.
    """
    input: int
    dim: int


@dataclass
class OpPlan:
    """
    OpPlan represents the distributed plan for an operator.
    """
    op: IRFwOperation
    recompute_id: int = -1   # -1 means no recompute
    offload_id: int = -1     # -1 means no saved-tensor CPU offload
    stage_id: int = -1       # pipeline stage id, -1 means following the previous op's stage

    # user defined meta data for hooks
    # which will be passed to the pre_hook and post_hook functions
    # Note: Only types that can be safely `repr`-ed can be used here. (e.g., str, int, float, tuple, list, dict)
    hook_meta: Any = None

    # function to be called before the op is executed
    # which will be inserted in the runtime code before the op call.
    # op's inputs will be passed to the hook.
    # The signature will be like
    # def pre_hook(module: ParallelModule, meta: Any, inputs: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
    # A hooked dataloader lookup is never recomputed in other pipeline stages
    # (see `_duplicate_dataloader_index_ops_per_stage`), so the hook runs once.
    pre_hook: Optional[Callable[['ParallelModule', Any, tuple[Any, ...], dict[str, Any]], None]] = None

    # function to be called after the op is executed
    # which will be inserted in the runtime code after the op call.
    # op's inputs and outputs will be passed to the hook.
    # the signature will be like
    # def post_hook(module: ParallelModule, meta: Any, inputs: Tuple[Any, ...], kwargs: Dict[str, Any], output: Any) -> None:
    # A hooked dataloader lookup is never recomputed in other pipeline stages
    # (see `_duplicate_dataloader_index_ops_per_stage`), so the hook runs once.
    post_hook: Optional[Callable[['ParallelModule', Any, tuple[Any, ...], dict[str, Any], Any], None]] = None

    # OpPartition: user specified partition plan
    #   You only need to specify one partition plan here.
    #   For example, torch.matmul has annotation of `m k+, k+ n -> m n`,
    #   If you want to partition the matmul on the k dimension,
    #   you can set OpPartition(input=0, dim=1) or OpPartition(input=1, dim=0).
    #   They are equivalent.
    # None: replicated
    # 'auto': auto partition based on the input tensor partition info
    #   1. if any of the input tensors is value partitioned, we replicate the op
    #      TODO: is it too strict?
    #   2. if any of the input tensors is partitioned on a dim,
    #      we will try to partition the op on the same dim first,
    #      if the partition is invalid, we replicate the op
    #   3. if all the input tensor is replicated, we replicate the op
    partition: OpPartition | None | Literal['auto'] = None  # partition plan
    # for future extension
    # don't use it now.
    partitions: List[OpPartition | None] = field(default_factory=list)  # multiple partition plans

    def __post_init__(self):
        if self.recompute_id < -1:
            raise ValueError("recompute_id must be -1 or non-negative")
        if self.offload_id < -1:
            raise ValueError("offload_id must be -1 or non-negative")
        if self.stage_id < -1:
            raise ValueError("stage_id must be -1 or non-negative")

        if self.recompute_id >= 0 and self.offload_id >= 0:
            raise ValueError("recompute_id and offload_id cannot both be set for the same operator")

        if self.partition is not None and len(self.partitions) > 0:
            raise ValueError("Only one of partition and partitions can be set")

        if len(self.partitions) > 1:
            raise NotImplementedError("Multiple partitions are not supported yet")

        if len(self.partitions) == 1:
            self.partition = self.partitions[0]
            self.partitions = []


def group_nodes_by_modules(
    graph: IRGraph,
    module_types: Union[type[torch.nn.Module], Iterable[type[torch.nn.Module]]],
) -> list[list[IRFwOperation]]:
    """Group forward operators by each invocation of the given module types.

    Each group holds the consecutive operators of one call to a module of `module_types`,
    so a module instance called several times in a row gives one group per call.
    An operator belongs to the outermost matching module in its `module_stack`,
    so nested matches (e.g. both a layer and its attention are given) never split the outer call.
    Calls are told apart by module FQN and traced invocation id (`node.module_call_stack`).
    Graphs traced before invocation ids existed fall back to grouping consecutive operators by FQN.
    An operator outside `module_types` ends the current group.

    A typical use in an `fn` policy is module-based recompute or CPU offload:

        def policy(graph, cfg):
            plans = {op: OpPlan(op) for op in get_pas_ops(graph)}
            for group_id, group in enumerate(group_nodes_by_modules(graph, TransformerLayer)):
                for node in group:
                    plans[node].recompute_id = group_id  # or offload_id
            return plans.values()

    The groups only follow module boundaries.
    Constraints of the recompute/offload group itself still apply,
    e.g. all operators of a group must be in the same pipeline stage,
    and an operator with a hook should not be recomputed, otherwise its hook runs twice.

    Returns:
        the groups, in graph order.
    """
    if isinstance(module_types, type):
        module_types = (module_types,)
    else:
        module_types = tuple(module_types)
    if not all(
        isinstance(module_type, type) and issubclass(module_type, torch.nn.Module)
        for module_type in module_types
    ):
        raise TypeError("module_types must contain torch.nn.Module classes")

    groups: list[list[IRFwOperation]] = []
    current_key = None
    for node in graph.select(ntype=IRFwOperation):
        # module_stack is ordered from the outermost module inwards.
        fqn = next(
            (fqn for fqn, mod_cls in (node.module_stack or {}).items() if mod_cls in module_types),
            None,
        )
        if fqn is None:
            current_key = None
            continue
        calls = node.module_call_stack or {}
        # (FQN, invocation id) identifies one module call.
        # An invocation id is unique within a trace, so it alone is enough when present;
        # FQN is kept for graphs traced without ids, whose ids are all None.
        key = (fqn, calls.get(fqn))
        if key != current_key:
            groups.append([])
            current_key = key
        groups[-1].append(node)
    return groups


@dataclass(frozen=True)
class ModuleRecomputeResult:
    """Result of applying recompute to traced module invocations."""

    planned_groups: tuple[tuple[IRFwOperation, ...], ...]
    applied_nodes: tuple[IRFwOperation, ...]
    skipped_hook_ops: int = 0

    @property
    def planned_group_count(self) -> int:
        return len(self.planned_groups)

    @property
    def planned_op_count(self) -> int:
        return sum(len(group) for group in self.planned_groups)

    @property
    def applied_group_count(self) -> int:
        return len({node.recompute for node in self.applied_nodes})

    @property
    def applied_op_count(self) -> int:
        return len(self.applied_nodes)


def apply_module_recompute(
    graph: IRGraph,
    module_types: Union[type[torch.nn.Module], Iterable[type[torch.nn.Module]]],
    *,
    op_plans: Optional[Iterable[OpPlan]] = None,
) -> ModuleRecomputeResult:
    """Recompute each consecutive invocation of the requested module types.

    The outermost matching module in the trace determines the group,
    independent of the order of ``module_types``. Group boundaries follow
    the module FQN and traced invocation ID. Legacy traces without call IDs
    use contiguous FQN groups. Retrace them to distinguish adjacent calls
    to the same module. A non-matching or hooked operator terminates the
    current group, so a group never spans unrelated work or an operator
    that cannot be replayed.

    This function must be called before graph partition or replication.
    ``IRGraph.recompute`` may trim operators that do not participate in a
    backward graph; ``applied_nodes`` reports what actually remains marked.

    With an ``fn`` policy, construct all ``OpPlan`` objects and their hooks
    first, then pass that sequence as ``op_plans`` before returning it. Planned
    hooks have not yet been attached to IR nodes and must be checked here.
    Do not add hooks to selected nodes/plans after applying this helper.
    """
    if isinstance(module_types, type):
        module_types = (module_types,)
    else:
        module_types = tuple(module_types)
    if not all(
        isinstance(module_type, type)
        and issubclass(module_type, torch.nn.Module)
        for module_type in module_types
    ):
        raise TypeError("module_types must contain torch.nn.Module classes")

    plans = {} if op_plans is None else {plan.op: plan for plan in op_plans}
    groups: list[list[IRFwOperation]] = []
    current_key = None
    skipped_hook_ops = 0
    for node in graph.select(ntype=IRFwOperation):
        matched_type = next(
            (
                module_type
                for module_type in node.module_class_chain
                if module_type in module_types
            ),
            None,
        )
        if matched_type is None:
            current_key = None
            continue
        plan = plans.get(node)
        if (
            getattr(node, "pre_hook", None) is not None
            or getattr(node, "post_hook", None) is not None
            or (plan is not None and (plan.pre_hook is not None or plan.post_hook is not None))
        ):
            skipped_hook_ops += 1
            current_key = None
            continue

        fqn = node.get_module_fqn(matched_type)
        calls = getattr(node, 'module_call_stack', None) or {}
        key = (matched_type, fqn, calls.get(fqn))
        if key != current_key:
            groups.append([])
            current_key = key
        groups[-1].append(node)

    planned_groups = tuple(
        tuple(group) for group in groups if len(group) > 1
    )
    for group in planned_groups:
        graph.recompute(list(group))

    applied_nodes = tuple(
        node
        for group in planned_groups
        for node in group
        if node.recompute is not None
    )
    for node in applied_nodes:
        node._module_recompute_planned = True
    return ModuleRecomputeResult(
        planned_groups=planned_groups,
        applied_nodes=applied_nodes,
        skipped_hook_ops=skipped_hook_ops,
    )


def get_layer_index(fqn: str) -> int:
    """
    Extract the layer index from full qualified name.
    If there are multiple integers in the name, raise ValueError.
    """
    nums = [int(s) for s in fqn.split(".") if s.isdigit()]
    if len(nums) != 1:
        raise ValueError(f"Name {fqn} should only contain one integer")
    return nums[0]


def get_called_self_module_name(node_call_expr: str) -> str:
    """
    Get the called module name from the node's call expr by ast.
    For example:
    self.up_proj(x) -> up_proj
    self.act_fn(self.gate_proj(x)) -> act_fn
    self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x)) -> down_proj
    torch.tanh(x) -> ''  # because it's not called from self
    self.up_proj(x).transpose() -> '' # because it's an attribute call

    Other cases return empty string.

    NOTE: regex is not easy to make it work

    """

    if not node_call_expr:
        return ''
    call_expr: ast.Call = ast.parse(node_call_expr, mode='eval').body  # type: ignore
    if isinstance(call_expr, ast.Call):  # self.up_proj(x)
        if isinstance(call_expr.func, ast.Attribute):  # self.up_proj
            if isinstance(call_expr.func.value, ast.Name) and call_expr.func.value.id == 'self':
                return call_expr.func.attr  # up_proj
    return ''


def get_pas_ops(graph: IRGraph) -> List[IRFwOperation]:
    """
    Get all operators in the graph that can set operator plan.
    When we write a policy, only ops returned from this function need to be considered.

    Args:
        graph: the input IRGraph

    Returns:
        List[IRFwOperation]: list of IRFwOperation nodes
    """
    return graph.select(ntype=IRFwOperation)


def _move_tensor_splits(
    tensor_splits: dict,
    old_ftensor: IRFullTensor,
    new_ftensor: IRFullTensor,
    stage_id: int,
) -> None:
    """
    Move the per-stage split info of ``old_ftensor`` that belongs to stages
    *after* ``stage_id`` onto ``new_ftensor``.

    This is used when an ``identity`` op renames a tensor at (or after) a stage
    boundary: the original tensor ``old_ftensor`` is only visible up to
    ``stage_id``, while the following stages consume the identity output
    ``new_ftensor`` instead. The split info collected on ``old_ftensor`` during
    op-plan processing (when all consumers still referenced ``old_ftensor``)
    must therefore be re-attributed to ``new_ftensor`` for the following stages,
    otherwise the later activation-multiref decision would be made against a
    tensor that no longer lives in that stage.
    """
    old_stage_info = tensor_splits.setdefault(old_ftensor, {})
    new_stage_info = tensor_splits.setdefault(new_ftensor, {})
    for following_stage_id, splits in list(old_stage_info.items()):
        if following_stage_id <= stage_id:
            continue
        new_stage_info.setdefault(following_stage_id, set()).update(splits)
        del old_stage_info[following_stage_id]


def _get_new_node_outputs_splits(node: IRFwOperation, stage: IRSegment, op_plans: dict, op_partition_maps: dict):
    new_node_splits = {}
    for new_output in node.outputs():
        if not isinstance(new_output, IRSubTensor):
            continue

        for consumer in stage.consumers(new_output.parent):
            if consumer.fn == multiref:
                continue # skip multiref nodes

            tensor_idx = IR.index_with_same_parent(new_output.parent, consumer.inputs())
            op_partition_map = op_partition_maps.get(consumer, {})
            stage_id = op_plans[consumer].stage_id

            if not op_partition_map or tensor_idx is None:
                # `tensor_idx is None`: the tensor sits inside a container input
                # (e.g. the dict default of `dict.get`), which only non-differentiable
                # IRPyFunc ops have; no gradient flows back through it, so the op's
                # own partition map cannot say anything about it: replicated, no reduce.
                tensor_split = 'rn'
            else:
                assert tensor_idx in op_partition_map, "Internal Error: tensor_idx should be in op_partition_map"
                tensor_split = op_partition_map[tensor_idx]

            new_node_splits.setdefault(new_output.parent, {}).setdefault(stage_id, set()).add(tensor_split)

    return new_node_splits


def _refresh_grads(segment: IRSegment, tensor: IRSubTensor):
    # A no-grad replacement still needs its consumers' old gradient outputs removed.
    # so we need to refresh the gradients even if the tensor itself has no grad.

    consumers = segment.consumers(tensor.parent)
    if not consumers:
        return

    segment.infer_grad(tensor.parent)

    for fwop in consumers:
        if fwop.fn == multiref or not fwop.mirror:
            continue # skip multiref nodes
        fins = [t for t in fwop.iobjs() if isinstance(t, IRSubTensor)]
        igrads = [t.grad for t in fins if t.grad is not None]
        with segment.mirror.update(fwop.mirror):
            fwop.mirror.reset_outputs(len(igrads))
            for i, igrad in enumerate(igrads):
                fwop.mirror.set_output(i, igrad)


def _pp_get_aux_outputs(
    graph: IRGraph, op_plans: dict[IRFwOperation, OpPlan],
) -> tuple[
    dict[IRSubTensor, tuple[Optional[IRFwOperation], int, int, tuple[IRFwOperation, ...]]],
    dict[IRFullTensor, IRFwOperation],
]:
    """Resolve output and boundary detach sites without editing the original graph.

    Args:
        graph: The untransformed graph, before staging or TP.
        op_plans: Operator plans with resolved stage IDs.

    Returns:
        ``(sites, aux_param_uses)``.

        ``aux_param_uses`` maps a parameter to one consumer that uses it only for
        an auxiliary value in a stage other than its first consumer stage. Such a
        use is harmless while every stage holds the parameter, but breaks once
        shared-parameter multiref turns it into a per-consumer activation, so the
        caller rejects it at that decision. See the TODO in the attribute branch.

        ``sites`` is a dict mapping each source tensor to
        ``(producer, stage_id, position, consumers)``:

        * producer: The source's forward producer, or None for attributes.
        * stage_id: The insertion stage, not necessarily the producer's stage.
          Activations stay differentiable through their last loss-dependent
          stage (at least their producer's stage); attributes use their earliest
          consumer stage.
        * position: Zero-based index of that stage's last op in graph.nodes().
          The detach is inserted after this op.
        * consumers: Only the operators whose source inputs must be rewired to
          the detached view; other consumers keep the differentiable source.
          An empty tuple means only a graph output needs detaching. A source
          that is also a graph output must have that output replaced as well.

        Both are empty when the loss has no gradient.
    """
    loss = graph.output(0)
    if loss.grad is None:
        return {}, {}  # don't need to update the graph if loss has no gradient (inference mode)

    # Graph outputs that still carry a gradient and must be replaced by detached views.
    # Do not return early when this set is empty: it only covers returned values,
    # not stage boundaries.
    aux_outputs = {
        tensor for tensor in graph.oobjs()
        if isinstance(tensor, IRSubTensor) and not tensor.is_loss() and tensor.requires_grad
    }

    # get all nodes that are live for backward tracking
    live = {loss.grad.parent}  # set of live tensor parents for backward tracking
    live_nodes = set()
    # A single pass is enough because this runs on the untransformed graph, whose
    # node list is the execution order: `IRGraph.backward` appends backward ops in
    # reverse forward order, so every gradient is produced before it is consumed.
    for node in graph.select(ntype=IRBpOperation):
        if any(tensor.parent in live for tensor in node.inputs()):
            live_nodes.add(node.mirror)
            live.update(tensor.parent for tensor in node.outputs())

    # Position of each stage's last forward op in graph.nodes(). Later entries
    # overwrite earlier ones with the same stage_id, which gives the last op only
    # because graph.nodes() is the execution order and `fn` has already checked
    # that the ops of a stage are contiguous.
    stage_ends = {
        op_plans[node].stage_id: position
        for position, node in enumerate(graph.nodes()) if node in op_plans
    }
    expanded = {}
    aux_param_uses: dict[IRFullTensor, IRFwOperation] = {}
    for tensor in graph.full_tensors():
        if tensor.is_grad() or not tensor.requires_grad or tensor.is_loss():
            continue
        consumers = graph.consumers(tensor)
        if tensor.is_attr():
            # A directly returned attribute can be in the graph without any operator consumer.
            if not consumers:
                # example of this case:
                # loss = self.linear(x).sum()
                # return loss, self.unused_weight
                raise RuntimeError(
                    f"Cannot return weight {tensor} with no consumers as a graph output: "
                    "its pipeline stage cannot be determined."
                )

            producer = None
            detach_stage = min(op_plans[node].stage_id for node in consumers)
            # TODO: auxiliary-only uses of a parameter in a later stage are not cut here.
            # A handwritten `op(param.detach())` is needed for auxiliary-only uses in later stages.
            detached_consumers = []
            for node in consumers:
                if node in live_nodes or op_plans[node].stage_id == detach_stage:
                    continue
                if any(t.grad is not None for t in node.inputs()
                       if isinstance(t, IRSubTensor) and t.parent == tensor):
                    aux_param_uses.setdefault(tensor, node)
        else:
            producers = graph.producers(tensor)
            if not producers or not isinstance(producers[0], IRFwOperation):
                continue
            producer = producers[0]

            detach_stage = max(
                [op_plans[producer].stage_id] +
                [op_plans[node].stage_id for node in consumers if node in live_nodes] # can be empty
            )
            detached_consumers = [node for node in consumers if op_plans[node].stage_id > detach_stage]

        tensor_sub = tensor.tosub()
        if tensor_sub in aux_outputs or detached_consumers:
            expanded[tensor_sub] = (producer, detach_stage, stage_ends[detach_stage], tuple(detached_consumers))
    return expanded, aux_param_uses


def _pp_detach_aux_outputs(
    graph: IRGraph, op_plans: dict[IRFwOperation, OpPlan]
) -> tuple[dict[IRFullTensor, IRFwOperation], list[IRFwOperation]]:
    """
    Insert boundary/output detaches and update affected backward outputs.

    Returns the auxiliary-only parameter uses that shared-parameter multiref would
    break (see `_pp_get_aux_outputs`) and the inserted detach nodes.

    Only the first output (loss) seeds backward. Other outputs are values
    to return, not additional backward roots.
    If we don't purge these auxiliary outputs, the backward will fail.

    Examples:
    1. Return an intermediate activation without detaching the loss path.
        Before:
            h = encoder(x)                  # stage 0
            loss = head(h).sum()            # stage 1
            return loss, h

        After:
            h = encoder(x)                  # stage 0
            loss = head(h).sum()            # stage 1
            returned_h = h.detach()         # end of stage 1
            return loss, returned_h

        head still consumes the original h, so loss still updates encoder.
        Only the returned view is detached.

        The backward of the last stage will fail if we don't detach the auxiliary outputs.

    2. Cut a cross-stage input used only by an auxiliary branch.

        Before:
            h = encoder(x)                  # stage 0
            y = middle(h)                   # stage 1
            aux = aux_head(h)               # stage 2
            loss = loss_head(y).sum()       # stage 2
            return loss, aux.data

        After:
            h = encoder(x)                  # stage 0
            y = middle(h)                   # stage 1
            aux_input = h.detach()          # end of stage 1
            aux = aux_head(aux_input)       # stage 2
            loss = loss_head(y).sum()       # stage 2
            return loss, aux.data

        Returning aux.data already detaches the output, but stage 2 still
        declares h as a backward input even though its loss uses only y.
        Detaching that input avoids a missing gradient from stage 2.
        The cut is after middle(h), preserving the loss path through stage 1.

        Stage 1 will fail if we don't detach the cross-stage input used only by the auxiliary branch.
    """
    from nnscaler.graph.function.function import Detach
    sites, aux_param_uses = _pp_get_aux_outputs(graph, op_plans)
    detaches: list[IRFwOperation] = []
    if not sites:
        return aux_param_uses, detaches

    # Sort the sites by their position in descending order
    # to ensure that insertions do not affect subsequent positions.
    # Note it is not a problem if multiple detach nodes are inserted at the same position
    sorted_sites = sorted(sites.items(), key=lambda x: x[1][2], reverse=True)
    for source, (_, stage_id, position, consumers) in sorted_sites:
        detach = Detach(source)
        detach.comment = 'fn detached pipeline output'
        output = source.parent.like()
        output.requires_grad = False
        detach.set_output(0, output.tosub())
        # get the plan for the operation currently at the insertion position.
        # the detach node will follow the OpPlan of the operation at the insertion position.
        plan = op_plans[graph._nodes[position]]
        graph.insert(detach, position + 1)
        # `fn` first lets the detach follow the layout this stage's other consumers
        # of the source already need; only without such a layout does 'auto'
        # infer the detach partition from its input, keeping the memory region.
        # Note if the input is value partitioned, the replicated detach consumes
        # the full value inside this stage, so the expander keeps the segment
        # output un-narrowed and an all-reduce is inserted anyway; the detach
        # adds no extra communication.
        op_plans[detach] = OpPlan(
            detach, stage_id=stage_id, partition='auto',
            recompute_id=plan.recompute_id, offload_id=plan.offload_id,
        )
        detaches.append(detach)
        for consumer in consumers:
            with graph.update(consumer):
                consumer.replace_input(source, detach.output(0))
        graph.replace_output(source, detach.output(0))
        # Source consumers need new value maps; detached consumers must drop old gradients.
        # Note here, the `IRTensor.requires_grad` isn't automatically updated
        # for the nodes affected directly or indirectly by the detach insertion
        # This will not affect the correctness/speed of the gradient computation.
        # so we skip this part.
        #
        # Example: h and aux require grad in the original trace.
        #
        # Before:
        #     h = encoder(x)                  # stage 0
        #     y = middle(h)                   # stage 1
        #     loss = head(y).sum()            # stage 2
        #     aux = h.sin()                   # stage 2
        #     return loss, aux
        #
        # After:
        #     h = encoder(x)                  # stage 0
        #     y = middle(h)                   # stage 1
        #     h_aux = h.detach()              # end of stage 1; requires_grad=False
        #     loss = head(y).sum()            # stage 2
        #     aux = h_aux.sin()               # runtime: False; IR still says True
        #     returned_aux = aux.detach()     # end of stage 2; requires_grad=False
        #     return loss, returned_aux
        #
        # aux.requires_grad would be False if we retraced this rewritten code.
        # We keep its original True in IR: the detached input/output already
        # isolate this branch, while the loss path through h and y stays intact.
        _refresh_grads(graph, source)
        _refresh_grads(graph, detach.output(0))
    return aux_param_uses, detaches


def _identity_segment_output(graph: IRGraph, tensor: IRSubTensor, segment: IRSegment, all_segments: List[IRSegment]) -> IRFwOperation:
    """
    Insert an identity operator for the segment output tensor to make it easier to handle in policy.
    After the insertion, the original output tensor will be replaced by the identity operator's output tensor in the graph.
    The effect of this function is like:
    Before:
    ```
    x = op1(...)
    y = op2(x, ...)
    return x, y
    ```
    After:
    ```
    x = op1(...)
    y = op2(x, ...)
    z = identity(x)
    return z, y
    ```
    In other words, the segment output will never be inputs to any operators.

    """
    from nnscaler.graph.function.function import Identity

    last_fwop_idx = -1
    for idx, node in enumerate(segment._nodes):
        if isinstance(node, IRFwOperation):
            last_fwop_idx = idx
    insert_idx = last_fwop_idx + 1

    fwop = Identity(tensor)
    fwop.comment = 'fn identity for segment output'
    output = tensor.parent.like().tosub()
    fwop.set_output(0, output)
    fwop.device = segment.device
    if tensor.requires_grad:
        # set input grad
        igrad = tensor.parent.grad.select(tensor.indmap, tensor.valmap)
        fwop.input(0).grad = igrad
        # set output grad
        otensor = fwop.output(0).parent
        ograd = otensor.grad.select(tensor.indmap, (0,1))
        fwop.output(0).grad = ograd
        # insert identity
        segment.finsert(fwop, insert_idx)
    else:
        segment.insert(fwop, insert_idx)

    # replace the original output tensor with the identity output tensor in the entire graph
    # this includes:
    # 1. forward output
    # 2. backward grad input (if the tensor requires grad)
    # 3. graph output (if the original output tensor is also a graph output)
    # 4. graph mirror input (if the tensor requires grad and graph has mirror)
    # 5. following segments' forward input
    # 6. Nodes in the following segments that consume the original output tensor (if any)
    # 7. following segments' backward grad input (if the tensor requires grad)
    # 8. Nodes in the following segments that produce the original output tensor's grad (if any)

    # forward output
    segment.replace_output(tensor, fwop.output(0))
    # backward grad input
    if tensor.grad and segment.mirror:
        segment.mirror.replace_input(tensor.grad, fwop.output(0).grad)

    # replace the original output tensor with the identity output tensor in the entire graph
    if graph != segment:
        if tensor in IRCell.get_objects_from_complex(graph.oobjs()):
            graph.replace_output(tensor, fwop.output(0))
        # should never goes here.
        # in current implementation, the graph mirror is the graph itself
        # (graph contains both forward and backward nodes)
        # so the following check will never be true.
        if tensor.grad and graph.mirror and tensor.grad in IRCell.get_objects_from_complex(graph.mirror.iobjs()):
            graph.mirror.replace_input(tensor.grad, fwop.output(0).grad)

    # replace the original output tensor with the identity output tensor
    # in the following segments
    for s in all_segments:
        if s == segment:
            continue

        # forward
        if tensor in IRCell.get_objects_from_complex(s.iobjs()):
            s.replace_input(tensor, fwop.output(0))
            consumers = s.consumers(tensor.parent)
            # only Identity operator can consume the segment output tensor in the following segments
            assert len(consumers) <= 1, "Internal Error: there should be zero or one consumer for the segment input tensor"
            for consumer in consumers:
                with s.update(consumer):
                    # grad.valmap is (0, 1)
                    consumer.replace_input(tensor, fwop.output(0))

        # backward grad
        if tensor.grad and s.mirror and tensor.grad in IRCell.get_objects_from_complex(s.mirror.oobjs()):
            s.mirror.replace_output(tensor.grad, fwop.output(0).grad)
            producers = s.mirror.producers(tensor.grad.parent)
            # only Identity operator can produce the segment grad output tensor in the following segments
            assert len(producers) <= 1, "Internal Error: there should be zero or one producer for the segment grad output tensor"
            for producer in producers:
                with s.mirror.update(producer):
                    # valmap is (0, 1)
                    producer.replace_output(tensor.grad, fwop.output(0).grad)

    _refresh_grads(segment, tensor)
    # The replacements above also change other segments' forward/backward interfaces.
    graph._reorder_producer_consumer()

    return fwop


# signatures of cheap, deterministic, non-differentiable lookup ops that are safe
# to recompute per stage (e.g. `data['loss']` -> `_operator.getitem`,
# `data['meta'].get('scale', 1)` -> `builtins.dict.get`). Recomputing them locally
# avoids a cross-stage object transfer for every microbatch.
_SINKABLE_INDEX_SIGNATURES = ('_operator.getitem', 'builtins.dict.get')


def _duplicate_dataloader_index_ops_per_stage(graph: IRGraph, op_plans: dict) -> None:
    """
    Duplicate cheap dataloader-derived indexing ops (e.g. ``data['loss']``) into
    every consumer stage so that a stage which only needs an indexed piece of the
    dataloader input computes it locally, instead of receiving it from an earlier
    stage through a cross-stage adapter.

    Motivation:
    The dataloader operation is replicated to all devices (see the end of ``fn``),
    hence its raw output is available in every pipeline stage. A lookup op
    (``getitem`` / ``dict.get``) on that output is non-differentiable and cheap, so
    recomputing it per stage is strictly better than transferring its result.

    Consider::

        data_loss = data['loss']   # placed in stage 0 by op order
        ...                        # stages 0..n-1
        loss = (x + data_loss).sum()  # consumed only in the last stage

    Without this pass, ``data['loss']`` is computed in stage 0 and moved to the
    last stage via an adapter. With this pass, a copy of the ``getitem`` is placed
    in the last stage which reads ``data`` from its local dataloader directly.

    The original op is kept in its own stage (that stage may still need it). If the
    original becomes dead (no remaining consumer and not a graph output), it is
    removed.

    Ops that are not sinkable stay in their assigned stage and their results are
    forwarded through adapters as before: lookups whose inputs are not all
    dataloader-derived (parameters, buffers, activations, also when nested in a
    container default), lookups whose output requires grad, and lookups with a
    ``pre_hook`` or ``post_hook``. A hook is bound to the op in its assigned stage
    and must run exactly once per microbatch; a copy in another stage would either
    drop it or run it once more per consuming stage.

    This must be called before ``graph.staging`` (i.e. before any partition), while
    all forward ops still live at the top level of the graph and stage ids are known
    from ``op_plans``.
    """
    # tids of dataloader outputs: available in every stage
    dataloader_output_tids = set()
    for dl in graph.select(ntype=IRDataOperation):
        for out in dl.oobjs():
            dataloader_output_tids.add(out.tid)
    if not dataloader_output_tids:
        return
    # graph outputs are not consumers, so a sinkable op that only feeds a graph
    # output looks dead after sinking; it must stay in its own stage to keep
    # the output defined.
    graph_output_tids = {
        out.tid for out in IRCell.get_objects_from_complex(graph.outputs())
    }

    def _get_node_stage(node) -> Optional[int]:
        plan = op_plans.get(node)
        if plan is None or plan.stage_id == -1:
            return 0
        return plan.stage_id

    def _is_index_op(node) -> bool:
        return isinstance(node, IRPyFunc) and node.signature in _SINKABLE_INDEX_SIGNATURES

    def _is_sinkable(node) -> bool:
        """A node is sinkable if it is a non-grad index/attr op whose tensor/object
        inputs are all either dataloader outputs or outputs of other sinkable ops."""

        assert not isinstance(node, IRDataOperation), "Internal Error: dataloader ops should be handled earlier"

        if node.cid in node_sinkable_cache:
            return node_sinkable_cache[node.cid]

        if not _is_index_op(node):
            node_sinkable_cache[node.cid] = False
            return False

        # index op output must not require grad (duplicating a grad producer
        # would create multiple gradient sources for the same value)
        if any(isinstance(oobj, IRSubTensor) and oobj.requires_grad for oobj in node.oobjs()):
            node_sinkable_cache[node.cid] = False
            return False

        # hooks are bound to this op in its assigned stage; a copy in another
        # stage would either drop them or run them once more per stage
        plan = op_plans.get(node)
        if plan is not None and (plan.pre_hook is not None or plan.post_hook is not None):
            node_sinkable_cache[node.cid] = False
            return False

        for inp in node.iobjs():
            if inp.tid in dataloader_output_tids:
                continue
            prods = graph.producers(inp.parent)
            if not prods:
                # parameters, buffers and other producer-less values are not
                # available in every stage, so the lookup must stay where it is
                node_sinkable_cache[node.cid] = False
                return False
            assert len(prods) == 1, "Internal Error: call this before graph partitioning, each tensor/object should have a single producer"
            if _is_sinkable(prods[0]):
                continue

            node_sinkable_cache[node.cid] = False
            return False

        node_sinkable_cache[node.cid] = True
        return True

    # cache of sinkable status for each node, keyed by node.cid
    node_sinkable_cache: dict[int, bool] = {}
    sinkable_obj_memo: dict[tuple[IRObject, int], IRObject] = {}
    # stage_id -> position where copies sunk into that stage are inserted. It
    # starts at the stage's first forward op and is advanced past each inserted
    # copy, so later copies follow the ones they may reuse through
    # `sinkable_obj_memo` while still preceding every consumer in the stage.
    stage_starts: dict[int, int] = {}
    for pos, node in enumerate(graph.nodes()):
        if not isinstance(node, IRFwOperation):
            continue
        stage_id = _get_node_stage(node)
        stage_starts.setdefault(stage_id, pos)
        if _is_sinkable(node):  # also populate node_sinkable_cache
            for out in node.oobjs():
                sinkable_obj_memo[(out, stage_id)] = out

    def _fresh_output(out):
        if isinstance(out, IRSubTensor):
            return out.parent.like().tosub()
        if isinstance(out, IRObject):
            return out.like()
        return out  # static / constant output: reuse as-is

    def _resolve(node: IRFwOperation, stage: int, pos: int) -> int:
        """Copy `node` (and, recursively, its sinkable producers) into `stage`,
        inserting the copies in dependency order starting at `pos`.
        Returns the position right after the inserted copies."""
        assert _is_sinkable(node), "Internal Error: only sinkable nodes can be resolved"

        # already available in `stage`: either the node lives there, or a copy was
        # made earlier while resolving one of its consumers into the same stage
        if all((out, stage) in sinkable_obj_memo for out in node.oobjs()):
            return pos

        copy_node = node.replicate()
        copy_node._id = IDGenerator().gen_cell_id()  # a distinct op, not a device replica
        copy_node._device = ()
        copy_node._mirror = None
        copy_node.recompute = None
        copy_node.offload = None
        copy_node.comment = 'fn: clone dataloader index op in consumer stage'

        # rewire inputs: recurse into sinkable inputs, keep dataloader/constant inputs
        for inp in copy_node.iobjs():
            resolved = inp
            if isinstance(inp, (IRSubTensor, IRObject)) and inp.tid not in dataloader_output_tids:
                if (inp, stage) not in sinkable_obj_memo:
                    prods = graph.producers(inp.parent)
                    assert len(prods) == 1, "Internal Error: call this before graph partitioning, each tensor/object should have a single producer"
                    assert _is_sinkable(prods[0]), "Internal Error: only sinkable nodes can be resolved"

                    pos = _resolve(prods[0], stage, pos)

                resolved = sinkable_obj_memo[(inp, stage)]
                copy_node.replace(inp, resolved)

        # fresh output so the copy is a distinct value produced inside `stage`
        for out in copy_node.oobjs():
            new_out = _fresh_output(out)
            copy_node.replace(out, new_out)
            sinkable_obj_memo[(out, stage)] = new_out

        graph.insert(copy_node, pos)
        op_plans[copy_node] = OpPlan(op=copy_node, stage_id=stage, partition=None)
        return pos + 1

    # try to sink each sinkable node into its consumer stages, creating copies as needed
    # Note that we iterate in reverse topological order
    # so we have better chance to remove dead sinkable nodes after the sinking.
    # Dead nodes are removed after the loop so that `stage_starts` stays valid;
    # they are skipped as consumers so their producers are not kept alive or
    # copied for them.
    dead: dict[IRFwOperation, None] = {}  # insertion-ordered set
    for node in reversed(graph.select(ntype=IRFwOperation)):
        if not _is_sinkable(node):
            continue
        # group consumers by their (foreign) stage
        foreign: dict[int, list[IRFwOperation]] = {}

        node_stage = _get_node_stage(node)
        found_consumer_in_current_stage = False
        for oobj in node.oobjs():
            for consumer in graph.consumers(oobj.parent):
                if consumer in dead:
                    continue
                cs = _get_node_stage(consumer)
                if cs != node_stage:
                    foreign.setdefault(cs, []).append(consumer)
                else:
                    found_consumer_in_current_stage = True

        for stage, consumers in foreign.items():
            # recursively resolve the node in the consumer stage, creating a copy if needed
            pos = stage_starts[stage]
            inserted = _resolve(node, stage, pos) - pos
            if inserted:
                for sid in stage_starts:
                    if stage_starts[sid] >= pos:
                        stage_starts[sid] += inserted

            for consumer in consumers:
                with graph.update(consumer):
                    for iobj in consumer.iobjs():
                        if isinstance(iobj, (IRSubTensor, IRObject)) and (iobj, stage) in sinkable_obj_memo:
                            new_iobj = sinkable_obj_memo[(iobj, stage)]
                            consumer.replace(iobj, new_iobj)

        # dead sinkable nodes that are not needed in their own stage can be removed
        is_graph_output = any(out.tid in graph_output_tids for out in node.oobjs())
        if not found_consumer_in_current_stage and not is_graph_output:
            dead[node] = None

    for node in dead:
        graph.remove(node)
        op_plans.pop(node, None)


def fn(
        graph: IRGraph, cfg: 'ComputeConfig',
        policy: Union[
            Callable[[IRGraph, 'ComputeConfig'], IRGraph],
            Callable[[IRGraph, 'ComputeConfig'], Iterable[OpPlan]],
        ]
) -> IRGraph:
    """
    General policy function based on user-defined policy.
    The user-defined policy can either return the final IRGraph, or
    return a list of OpPlan to describe the distributed plan for each operator.

    To write a new-style policy, the most important part is to locate the operator node in the graph.
    Here are some tips:
    1. use `node.name` to get the operator name.
    2. use `node.fn` to get the operator function.
    3. use `node.module_stack` to get the module stack info.
    4. use `node.module_class_chain` to get the module class chain.
    5. use `node.module_call_stack` to get the traced invocation id of each module in `node.module_stack`.
        It distinguishes repeated calls to the same module instance (e.g., a shared block called in a loop),
        which have identical `module_stack`.
        To get the operators of each module call directly (e.g., for module-based recompute or offload),
        use `group_nodes_by_modules`.
    6. use `node.call_expr` to get the call expression string. And you can user `ast.parse` to parse it.
    7. use `get_layer_index` to get the layer index in a torch.nn.ModuleList.
    8. use `get_called_self_module_name` to get the called self module name from the call expression.
    9. use `node.inputs()` the get the input tensors of the operator.
        We can further check whether the input tensor is a parameter by `tensor.is_param`,
        or get the full name of the parameter by `tensor.name`, etc.
    10. insert anchors in code with `nnscaler.anchor` to help locate the operator (intrusive way).

    A good way to locate the operator will be like:
    1. Locate the module first by module_class_chain (`target_module in node.module_class_chain`)
    2. If the module are used multiple times (e.g., in ModuleList),
       locate further by layer index (`get_layer_index`) or `node.fqn`.
    3. Once the module is located,
       we can further locate the operator by
       `node.name`,`node.call_expr`, `node.fn`, `node.inputs()` (especially the `is_param`/`name` of input)
       or other properties.

    cfg.pas_config['pipeline_multiref_replicated_params'] controls shared replicated
    parameters across stages. True inserts multiref; False skips it.
    None (the default) decides per parameter: skip multiref when the sharing stages
    use the same layout and physical device group, otherwise insert it.
    Mixed layouts always require multiref regardless of this option.

    Args:
        graph: the input IRGraph
        cfg: the compute config
        policy: the user-defined policy function. It can either return the final IRGraph,
                or return an iterable of OpPlan for each operator.

    Returns:
        the distributed IRGraph
    """
    result = policy(graph, cfg)
    if isinstance(result, IRGraph):  # traditional policy
        return result

    op_plans = {r.op: r for r in result}

    # fill in
    # 1. missing op_plans for ops that don't have it set, with default values
    # 2. missing stage_id for ops that don't have it set, following the previous op's stage_id
    # 3. check stage_id continuity, raise error if not continuous
    cur_stage_id = 0
    for node in graph.select(ntype=IRFwOperation):
        if node not in op_plans:
            op_plans[node] = OpPlan(op=node) # default: no partition, stage -1, no recompute

        plan = op_plans[node]
        if plan.stage_id < 0:
            plan.stage_id = cur_stage_id
        else:
            if plan.stage_id not in (cur_stage_id, cur_stage_id + 1):
                raise ValueError(f"Pipeline stage ids must be continuous and increase by 1, but got {cur_stage_id} -> {plan.stage_id} for op {node}")
            cur_stage_id = plan.stage_id

    ngpus: int = cfg.plan_ngpus
    stages = set(r.stage_id for r in op_plans.values())
    if stages != set(range(len(stages))):
        raise ValueError(f"Pipeline stage ids must be continuous and start from 0, but got {stages}")

    nstages: int = len(stages)
    pp_enabled = nstages > 1
    nmicros = cfg.pas_config.get('pipeline_nmicros', None)
    # not all schedulers support pp_size < nstages
    pp_size = cfg.pas_config.get('pipeline_size', nstages)
    if pp_enabled:
        if not cfg.use_end2end:
            raise ValueError("Pipeline parallelism requires use_end2end to be True")
        if pp_size < 1:
            # not all schedulers support pp_size == 1
            raise ValueError("pipeline_size must be >= 1 when pipeline is enabled")
        if not nmicros:
            raise ValueError("nmicros must be set when pipeline is enabled")
        if nstages % pp_size != 0:
            raise ValueError(f'invalid pipeline_size {pp_size} for nstages {nstages}')
        if ngpus % pp_size != 0:
            raise ValueError(f'invalid pipeline_size {pp_size} for ngpus {ngpus}')
    else:
        if pp_size != 1:
            raise ValueError("pipeline_size must be 1 when pipeline is disabled")
    tp_size = ngpus // pp_size

    # Plan the inserted nodes together with user operators, before any
    # recompute/offload grouping, tensor-split bookkeeping or graph rewrites.
    aux_param_uses: dict[IRFullTensor, IRFwOperation] = {}
    aux_detaches: list[IRFwOperation] = []
    if nstages > 1:
        aux_param_uses, aux_detaches = _pp_detach_aux_outputs(graph, op_plans)

    recompute_groups: dict[int, list[IRFwOperation]] = {}
    recompute_last_id: int = -1
    recompute_group_stages: dict[int, int] = {}
    offload_groups: dict[int, list[IRFwOperation]] = {}
    offload_last_id: int = -1
    offload_group_stages: dict[int, int] = {}

    pp_stages: list[list[IRFwOperation]] = [[]]
    pp_cur_stage_id = 0

    # key: IRFullTensor
    # value:
    #   key: stage_id
    #   value: set of dims in this stage,
    #       'rr' if the tensor is replicated and grad will be all-reduced:
    #            One case where grad will be all-reduced:
    #            1. op is partitioned on other tensors, and this tensor is not marked as '/'(no-grad-reduce)
    #       'rn' if the tensor is replicated and grad will not be all-reduced.
    #            Two cases where grad will not be all-reduced:
    #            1. op is partitioned on other tensors, and this tensor is marked as '/'(no-grad-reduce)
    #            2. op is replicated
    #       int: the partitioned dim if the tensor is partitioned
    tensor_splits: dict[IRFullTensor, dict[int, set[int | Literal['rr', 'rn']]]] = {}
    # key: IRFwOperation
    # value:
    #   key: input idx
    #   value: partitioned dim if the op is partitioned,
    #     'rn' or 'rr' if the op is replicated, see tensor_splits for their meanings.
    op_partition_maps: dict[IRFwOperation, dict[int, int | Literal['rn', 'rr']]] = {}
    # store the last split info for each tensor to help handle auto partition
    # None: replicated
    # 'value': value partitioned
    # int: the partitioned dim
    output_tensor_last_split: dict[IRFullTensor, int | None | Literal['value']] = {}

    # When pipeline parallelism is enabled, duplicate cheap dataloader-derived
    # indexing ops (e.g. `data['loss']`) into their consumer stages so that a stage
    # reads the indexed piece from its local dataloader instead of receiving it from
    # an earlier stage via a cross-stage adapter. Must run before staging.
    if nstages > 1:
        _duplicate_dataloader_index_ops_per_stage(graph, op_plans)

    fw_nodes = dict.fromkeys(graph.select(ntype=IRFwOperation))

    for node in fw_nodes:
        if (
            getattr(node, '_module_recompute_planned', False)
            and node.recompute is not None
            and (op_plans[node].pre_hook is not None or op_plans[node].post_hook is not None)
        ):
            raise ValueError(
                'Finalize OpPlan hooks and pass op_plans to apply_module_recompute '
                'before returning the plans'
            )
        node.hook_meta = op_plans[node].hook_meta
        node.pre_hook = op_plans[node].pre_hook
        node.post_hook = op_plans[node].post_hook

        op_plan = op_plans[node]

        # currently we only support partition for IRDimops
        if not isinstance(op_plan.op, IRDimops):
            if op_plan.partition == 'auto':
                op_plan.partition = None
            if op_plan.partition is not None:
                raise ValueError("Only IRDimops can be partitioned.")

        if node in aux_detaches:
            # An inserted detach sits after every other op of its stage, so the
            # layouts this stage's other consumers need for its source are already
            # in `tensor_splits`. Reusing a unanimous local layout adds no new
            # layout requirement: no activation multiref, and for a cross-stage
            # source no full-tensor boundary transfer. Otherwise keep 'auto',
            # which follows the producer layout.
            local_splits = tensor_splits.get(node.input(0).parent, {}).get(op_plan.stage_id, set())
            if len(local_splits) == 1:
                local_split = list(local_splits)[0]
                op_plan.partition = OpPartition(input=0, dim=local_split) if isinstance(local_split, int) else None

        # list of partitions for the op
        # [] means no partition(replicated)
        op_partitions = [op_plan.partition] if op_plan.partition is not None else []

        if op_partitions == ['auto']:
            # auto partition based on input tensor partition info
            op_partitions = []  # reset to collect partitions
            for idx, input in enumerate(op_plan.op.inputs()):
                if not isinstance(input, IRSubTensor):
                    continue
                ftensor = input.parent
                last_partition_dim = output_tensor_last_split.get(ftensor, None)
                if last_partition_dim == 'value':
                    # value partitioned input, replicate the op
                    op_partitions = []
                    break
                elif last_partition_dim is not None:
                    op_partitions.append(OpPartition(input=idx, dim=last_partition_dim))

        # final partition plan for the op
        # key: input idx, value: partitioned dim
        op_partition_map: dict[int, int | Literal['rn', 'rr']] = {}
        if op_partitions:
            # we partition the op based on the first partition plan
            # and then check the rest partitions are satisfied or not
            op_first_partition = op_partitions[0]
            partitioned_nodes = op_plan.op.algorithm('dim')\
                .instantiate(idx=op_first_partition.input, dim=op_first_partition.dim, num=tp_size)
            if not partitioned_nodes:
                raise RuntimeError(f"Failed to partition the operator {op_plan.op} with {op_first_partition}/{tp_size}, please check the partition plan.")
            subnode = partitioned_nodes[0]  # first subnode carries all necessary partition info
            assert isinstance(subnode, IRDimops), "Internal Error: partitioned node should be IRDimops"

            # collect input partition info
            # key: input idx, value: partitioned dim
            result_partitions: dict[int, int | Literal['rn', 'rr']] = {}
            for idx, input in enumerate(subnode.inputs()):
                if not isinstance(input, IRSubTensor):
                    continue
                split_dims = input.splitdims()
                assert len(split_dims) <= 1, "Internal Error: multiple splitdims in one input"
                if split_dims:
                    result_partitions[idx] = split_dims[0]
                else:
                    result_partitions[idx] = 'rn' if subnode.ignore_grad_reduce(input_idx=idx) else 'rr'

            # check the rest partitions
            # Note if we only have one partition plan, the check is skipped, we can always partition it
            # In fact, if `auto` is not specified, we always have at most one partition plan
            for op_partition in op_partitions[1:]:
                if op_partition.input not in result_partitions or \
                        result_partitions[op_partition.input] != op_partition.dim:
                    _logger.warning(
                        f"Operator {op_plan.op} cannot be partitioned as specified: {op_partition}"
                        f", replicate it instead."
                    )
                    op_partitions = []
                    op_partition_map = {}
                    break
            else:
                # all partitions are satisfied
                # then we can update input/output partition info

                # make sure the first item in op_partition_map is the first partition plan
                if result_partitions:
                    op_partition_map[op_first_partition.input] = op_first_partition.dim
                    op_partition_map.update(result_partitions)

                for output in subnode.outputs():
                    if not isinstance(output, IRSubTensor):
                        continue
                    ftensor = output.parent
                    if output.valmap != (0, 1):
                        output_tensor_last_split[ftensor] = 'value'
                    else:
                        split_dims = output.splitdims()
                        assert len(split_dims) <= 1, "Internal Error: multiple splitdims in one output"
                        if split_dims:
                            output_tensor_last_split[ftensor] = split_dims[0]

        if op_plan.partition == 'auto':
            if not op_partition_map:
                op_plan.partition = None
            else:
                # use the first partition plan,
                # which is consistent with the logic above
                first_input_idx = list(op_partition_map.keys())[0]
                op_plan.partition = OpPartition(
                    input=first_input_idx,
                    dim=op_partition_map[first_input_idx]
                )

        op_partition_maps[op_plan.op] = op_partition_map
        # update tensor_splits for input tensors
        for idx, input in enumerate(op_plan.op.inputs()):
            if not isinstance(input, IRSubTensor):
                continue
            ftensor = input.parent
            if ftensor not in tensor_splits:
                tensor_splits[ftensor] = {}
            if idx not in op_partition_map:
                assert not op_partition_map, "Internal Error: if op_partition_map is not empty, all input should have partition info"
                # if the op is not partitioned,
                # all inputs should be replicated, and no grad accumulation is needed
                tensor_splits[ftensor].setdefault(op_plan.stage_id, set()).add('rn')
            else:
                tensor_splits[ftensor].setdefault(op_plan.stage_id, set()).add(op_partition_map[idx])

        if op_plan.recompute_id != -1:
            if op_plan.recompute_id in recompute_group_stages:
                if recompute_group_stages[op_plan.recompute_id] != op_plan.stage_id:
                    raise ValueError("All ops in a recompute group must be in the same stage")
            else:
                recompute_group_stages[op_plan.recompute_id] = op_plan.stage_id

            if op_plan.recompute_id != recompute_last_id and op_plan.recompute_id in recompute_groups:
                raise ValueError("Nodes in a recompute group must be continuous.")

            recompute_groups.setdefault(op_plan.recompute_id, []).append(op_plan.op)

        recompute_last_id = op_plan.recompute_id

        if op_plan.offload_id != -1:
            if op_plan.offload_id in offload_group_stages:
                if offload_group_stages[op_plan.offload_id] != op_plan.stage_id:
                    raise ValueError("All ops in an offload group must be in the same stage")
            else:
                offload_group_stages[op_plan.offload_id] = op_plan.stage_id

            if op_plan.offload_id != offload_last_id and op_plan.offload_id in offload_groups:
                raise ValueError("Nodes in an offload group must be continuous.")

            offload_groups.setdefault(op_plan.offload_id, []).append(op_plan.op)

        offload_last_id = op_plan.offload_id

        # update pipeline stages
        if op_plan.stage_id == pp_cur_stage_id:
            pp_stages[pp_cur_stage_id].append(op_plan.op)
        elif op_plan.stage_id == pp_cur_stage_id + 1:
            pp_cur_stage_id += 1
            pp_stages.append([op_plan.op])
        else:
            raise ValueError("Pipeline stage ids must be continuous integers starting from 0")

    if len(op_plans) != len(fw_nodes):
        assert len(op_plans) > len(fw_nodes)
        for op_plan in op_plans.values():
            if op_plan.op not in fw_nodes:
                raise ValueError(f"OpPlan contains operator {op_plan.op} not in the graph or not a forward operator")

    pp_segs = [graph]
    assert nstages == len(pp_stages), "Internal Error: nstages should be equal to the number of pipeline stages"
    scheduler = cfg.pas_config.get('pipeline_scheduler', '1f1b')
    pp_multiref_replicated_params = \
        cfg.pas_config.get('pipeline_multiref_replicated_params', None)

    # set recompute groups
    for group in recompute_groups.values():
        if len(group) <= 1:
            continue
        graph.recompute(group)

    for group in offload_groups.values():
        graph.offload(group)

    # add multiref for shared parameters across stages
    # note that we have constrained that shared parameters cannot be partitioned in SPMDSolver, other input tensors
    # belonging to the same operator can be partitioned. For example, in some LLMs, the embedding matrix is shared
    # with the output layer. In this case, the batch dim / seq dim of the activation tensor can be partitioned.
    new_tensor_splits = {}
    for ftensor, stage_info in tensor_splits.items():
        if not ftensor.is_param():
            continue
        splits = set(k for v in stage_info.values() for k in v)
        find_replicated = 'rr' in splits or 'rn' in splits
        multiref_replicated_param = pp_multiref_replicated_params
        if multiref_replicated_param is None:
            # Same-layout uses in stages on one physical device group can keep the parameter local.
            is_colocated_param = (
                nstages > pp_size and len(stage_info) > 1
                # all uses are colocated on the same physical device group
                and len({stage_id % pp_size for stage_id in stage_info}) == 1
                and len(splits) == 1
            )
            multiref_replicated_param = not is_colocated_param
        splits = list(splits)
        # Unless colocated uses are retained, add multiref for shared replicated parameters.
        # The reason is that stages may have different number of devices, it is hard to synchronize gradients directly
        # by inserting reducers although weights are all REPLICAED.

        # The effect is that the parameter will be converted to a normal tensor
        # and will be passed to the next stages.
        # So only the first stage will have the parameter as a parameter,
        # and the later stages will have it as an activation tensor.

        # A further explanation:
        # 1. len(splits) > 1: the param is partitioned in different ways in its different consumers.
        #    this can also happen when pipeline parallelism is not used
        #    this `multiref` is necessary to make gen_weight happy (see `IRAdapterGener.gen_weight` in `nnscaler/graph/gener/gen.py`)
        # 2. len(stage_info) > 1: the param is shared across stages
        # 3. find_replicated: is replicated in at least one stage.
        # 4. (2) and (3): if the param is shared across stages and is replicated in at least one stage.
        #    Note: the case when some is replicated and some is partitioned is handled by (1).

        # TODO: `graph.multiref` creates one alias per consumer, so a stage that uses a
        # shared parameter several times with the same partition receives one copy per
        # consumer and returns one gradient per copy.
        # It is a waste. Should create multiref per (stage, partition) instead of per consumer.
        if len(splits) > 1 or (multiref_replicated_param and len(stage_info) > 1 and find_replicated):
            if ftensor in aux_param_uses:
                # Only the first consumer stage keeps the parameter; every other
                # consumer gets its own alias as an activation and declares a gradient
                # for it that an auxiliary-only consumer never produces.
                node = aux_param_uses[ftensor]
                raise RuntimeError(
                    f"Parameter {ftensor.name} is used by {node.signature} in pipeline stage "
                    f"{op_plans[node].stage_id} only for an auxiliary output, but that stage "
                    "receives it as an activation from stage "
                    f"{min(stage_info)} and would declare a gradient the loss never produces. "
                    "Detach it at the use site, e.g. `op(param.detach())`, or set "
                    "pas_config['pipeline_multiref_replicated_params'] to False when every "
                    "stage can hold the parameter."
                )
            _logger.info(f'add multiref for shared param {ftensor}')
            consumers = graph.consumers(ftensor)
            multiref_node = graph.multiref(ftensor, comment='shared param')
            min_stage_id = min(stage_info.keys())
            # the first stage will have the multiref node
            stage_info[min_stage_id] = set(['rn'])
            # clear the stage info for the later stages
            other_stage_ids = [s for s in stage_info.keys() if s != min_stage_id]
            for stage_id in other_stage_ids:
                stage_info.pop(stage_id)

            # update tensor_splits for new multiref tensors
            # we can't use `_move_tensor_splits` here
            # because we can't distinguish each output of multiref tensor
            assert len(multiref_node.outputs()) == len(consumers), "Internal Error: multiref outputs should match the number of consumers"
            new_tensor_splits.update(_get_new_node_outputs_splits(multiref_node, graph, op_plans, op_partition_maps))

    tensor_splits.update(new_tensor_splits)

    # set pipeline stages
    # Note we must stage graph before any transformation to the graph,
    #      which is required by graph.group and graph.create_segment to work correctly.
    # The consequence is that the inputs and outputs of the segment will always be complete tensors.
    # For example:
    # If the output subtensor of last operator in stage 0 can
    # exactly fit into the input subtensor of the first operator in stage 1,
    # we still need to insert adapters to
    # collect the subtensors into a complete tensor as the output of stage 0,
    # and then split it again as the input of stage 1.
    if pp_enabled:
        graph.staging([s[0] for s in pp_stages])
        pp_segs: list[IRSegment] = graph.select(ntype=IRSegment, flatten=False)

        for stage_id, stage in enumerate(pp_segs):
            for node in stage.select(ntype=IRFwOperation):
                if node in fw_nodes:
                    continue
                if node.fn == multiref: # skip multiref nodes
                    continue
                assert node.fn == identity, "Internal Error: non-identity node added in staging"
                # force identity nodes to be replicated
                # these nodes are usually added for data transfer between stages in graph.staging
                # TODO: is it possible to have TP here?
                op_plans[node] = OpPlan(op=node, stage_id=stage_id, partition=None)
                assert len(stage.consumers(node.input(0).parent)) == 1, "Internal Error: identity node input should only be consumed by identity node itself    ."
                # only real tensors participate in tensor_splits bookkeeping;
                # identity nodes added for non-tensor IRObject transfer have no splits.
                if isinstance(node.input(0), IRSubTensor):
                    assert isinstance(node.output(0), IRSubTensor)
                    # 'rn' means `identity` is replicated
                    tensor_splits[node.input(0).parent][stage_id] = set(['rn'])
                    tensor_splits.update(
                        _get_new_node_outputs_splits(node, stage, op_plans, op_partition_maps)
                    )

                    # If the tensor is a segment output,
                    # we need to move the split info in the following stages.
                    _move_tensor_splits(
                        tensor_splits,
                        old_ftensor=node.input(0).parent,
                        new_ftensor=node.output(0).parent,
                        stage_id=stage_id,
                    )

    for stage_id, seg in enumerate(pp_segs):
        for sub_tensor in IR.get_objects(seg.outputs()):
            if not isinstance(sub_tensor, IRSubTensor):
                continue
            if seg.consumers(sub_tensor.parent):
                output_dim = None
                consumer_splits = tensor_splits[sub_tensor.parent].get(stage_id, set())
                # Final graph outputs and incompatible layouts must stay replicated.
                # Intermediate outputs can share the layout required by all local consumers.
                # we will keep the consumer layout (the communication will definitely satisfy the existing consumer layout requirement)
                # so we have more chance to optimize the compute graph in later stages.
                # Communication will be generated correctly later no matter what the Identity layout is.
                if pp_enabled and not is_tensor_in_output(sub_tensor.parent, graph) and len(consumer_splits) == 1:
                    split = list(consumer_splits)[0]
                    if isinstance(split, int):
                        output_dim = split

                ident_op = _identity_segment_output(graph, sub_tensor, seg, pp_segs)
                partition = OpPartition(input=0, dim=output_dim) if output_dim is not None else None
                op_plans[ident_op] = OpPlan(op=ident_op, stage_id=stage_id, partition=partition)
                tensor_splits[sub_tensor.parent].setdefault(stage_id, set()).add(
                    output_dim if output_dim is not None else 'rn'
                )
                op_partition_maps[ident_op] = {0: output_dim} if output_dim is not None else {}

                # the tensor is a segment output,
                # we have replaced the original output tensor with the identity output tensor
                # in `_identity_segment_output`,
                # but we still need to move the split info in the following stages.
                _move_tensor_splits(
                    tensor_splits,
                    old_ftensor=ident_op.input(0).parent,
                    new_ftensor=ident_op.output(0).parent,
                    stage_id=stage_id,
                )

    # add multiref to an activation tensor when the states of the tensor and its grad are different
    # among consumers and current segment's outputs
    for ftensor, stage_info in tensor_splits.items():
        # Parameter are already handled above
        if ftensor.is_grad() or ftensor.is_param():
            continue

        # check if this tensor is in the output of each stage
        is_seg_output: dict[int, bool] = {}
        for idx, stage in enumerate(pp_segs):
            is_seg_output[idx] = IR.contains_object(
                stage.outputs(),
                lambda x: isinstance(x, IRSubTensor) and x.parent == ftensor
            )
            assert not is_seg_output[idx] or not stage.consumers(ftensor)

        for idx, splits in stage_info.items():
            stage = pp_segs[idx]
            split_list = list(splits)
            if len(split_list) > 1:
                _logger.debug(f'add multiref for {ftensor} in stage {stage}')
                stage.multiref(ftensor, comment='fn activation')

    # stage-wise tensor parallelism
    curr_devices = list(range(ngpus))
    for op_plan in op_plans.values():
        idx = op_plan.stage_id % pp_size
        devs = curr_devices[idx * tp_size: (idx + 1)* tp_size]
        if op_plan.partition is not None:
            _tp(graph, op_plan.op, devs, idx=op_plan.partition.input, dim=op_plan.partition.dim)
        else:
            _replica(graph, op_plan.op, devs)

    # replicate dataloader
    for dl in graph.select(ntype=IRDataOperation):
        _replica(graph, dl, devs=list(range(ngpus)))

    if pp_enabled:
        cfg.apply_pipeline_scheduler(graph, nstages, nmicros, scheduler)

    return graph


def pas_fsdp(graph, cfg: 'ComputeConfig'):
    """
    A simple FSDP policy:
    1. all operators are replicated
    2. user specified modules with `cfg.pas_config.recompute_modules` are recomputed
    3. shard policy is configured in cfg.use_zero and cfg.zero_ngroups
    4. CPU offload is not supported
    """
    if cfg.plan_ngpus != 1:
        raise ValueError("FSDP policy only supports 1 plan GPU")
    if not cfg.use_zero:
        raise ValueError("FSDP policy requires use_zero to be 1/3")
    # use 'recomputes' instead of 'recompute_modules'
    # to avoid confliction with autodist config
    recompute_modules = cfg.pas_config.get('recomputes', '')
    # parse recompute_modules
    # user can also provide a list of Module classes.
    if isinstance(recompute_modules, str):
        recompute_modules = recompute_modules.strip()
        if not recompute_modules:
            recompute_modules = []
        else:
            recompute_modules = [m.strip() for m in recompute_modules.split(',')]

    if recompute_modules:
        recompute_modules = [load_type(rm) for rm in recompute_modules]
    else:
        recompute_modules = []

    cur_recompute_id = -1
    cur_recompute_module_fqn = None
    for node in get_pas_ops(graph):
        recompute_module: torch.nn.Module
        for rm in recompute_modules:
            if rm in node.module_class_chain:
                recompute_module = rm
                break
        else:
            cur_recompute_module_fqn = None
            continue

        mod_fqn = node.get_module_fqn(recompute_module)
        if cur_recompute_module_fqn is None or cur_recompute_module_fqn != mod_fqn:
            cur_recompute_id += 1
            cur_recompute_module_fqn = mod_fqn
        yield OpPlan(node, recompute_id=cur_recompute_id)
