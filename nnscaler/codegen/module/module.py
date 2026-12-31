#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from typing import List, Optional, Tuple, Dict, Any, Literal
import more_itertools
import logging
import copy
import torch
import numpy as np
import inspect
import pickle

from nnscaler.ir.cten import IRCell, IRTensor
from nnscaler.ir.tensor import IRFullTensor, IRSubTensor
from nnscaler.ir.operator import IRBpOperation, IRDataOperation, IRFwOperation
from nnscaler.ir.adapter import IRWeightReducer, IRAdapter
from nnscaler.ir.adapter.prim import (
    CollectivePrim, MovePrim, ObjectMovePrim, RDScatterPrim, RDGatherPrim,
    dynamic_shape_template,
)

from nnscaler.graph.graph import IRSegment
from nnscaler.graph.parser.register import CustomizedOps
from nnscaler.graph.tracer.metadata import AutocastInfo, GradMode

from nnscaler.execplan import ExecutionPlan
from nnscaler.execplan.execplan import ExeReuseCell

from nnscaler.codegen.syntax.symtable import SymbolTable
from nnscaler.codegen.syntax.blocks import ClassBlock, ForBlock, FunctionBlock, Block

from nnscaler.codegen.emit import FuncEmission, IRValue
from nnscaler.codegen.module.autograd import AutogradAdapterCodeGen
from nnscaler.codegen.lifecycle import LifeCycle

from nnscaler.flags import CompileFlag
from nnscaler.utils import fields
from nnscaler import __version__ as runtime_version


_logger = logging.getLogger(__name__)


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A553 [violated] Every module referenced by an emitted IRPyFunc signature is imported in the
#   generated code
# - A596 [violated] Every module referenced by an emitted IRPyFunc signature is imported in the
#   generated file
class ModuleCodeGen(FuncEmission):
    """
    Generate module code

    `ModuleCodeGen` traverses all IR nodes and categorizes their intermediately generated
    codes into different parts,
    then reorders and concatenates these parts into the final code for PyTorch to run.

    These parts are progressively stored into fields of `ModelCodeGen`

    - `init_code : List[str]`
        Statements like `import torch`

    - `model_init_statements : List[str]`
        Statements of the `__init__` constructor of the final `nn.Module` in codegen,

        E.g. (lines are split into `List[str]`)
        ```python
        self.init_group(ranks=[0, 1, 2, 3])
        self.weight_63 = torch.nn.Parameter(torch.empty((2048, 8192), dtype=torch.float32, device='cuda'))
        self.add_full_map('weight_63', 3, (slice(0, 2048, None), slice(0, 8192, None)), 1)
        ```

        including:
        -- initialization of model weights, which are class fields;

    - `model_methods_bodies : List[List[str]]`
        Definitions of the Python code for forward computations like Segments or Adapters

        Note that codes within this field haven't been organized into valid Python methods,
        namely without signatures and return statements, both of which will be extracted
        from corresponding IRSegment/IRAdapter in later processes.
        E.g.
        ```
        [
            # intermediate codes for 'segment123(self, tensor_2222)'
            [
                'tensor_3333 = torch.view(tensor_2222, [1,2,3,4])'
            ]

            # intermediate codes for 'adapter456(self, tensor_4444)'
            [
                'tensor_5555 = nnscaler.runtime.adapter.all_reduce(tensor_4444, ranks=[0,1,2,3])'
            ]
        ]
        ```
    """

    # name of the argument carrying the scale unit index into generated
    # `torch.autograd.Function` adapters, which have no `self`.
    AUTOGRAD_SCALE_UNIT_INDEX_ARG = 'scale_unit_index'

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A184 [violated] Every leading module name of an emitted IRPyFunc signature is imported by
    #   the gencode
    # - A610 [violated] Every module prefix of an emitted IRPyFunc signature (math., numpy.) is
    #   imported in the generated module
    def __init__(
        self,
        execplan: ExecutionPlan,
        runtime_ndevs: Optional[int] = None,
        *,
        scale_ndevs: Optional[int] = None,
        plan_ndevs: Optional[int] = None,
        share_scale_unit_code: bool = False,
    ) -> None:
        """
        Create Module code generator

        Args:
            execplan (ExecutionPlan): execution plan
            runtime_ndevs (Optional[int]): the number of devices in runtime
            scale_ndevs (Optional[int]): Deprecated. Use `runtime_ndevs` instead
            plan_ndevs (Optional[int]): Devices per replica, including ranks unused by this module.
            share_scale_unit_code (bool): generate the parallel module code once per plan device
                and share it across scale units: ranks of communication groups are shifted at
                runtime by `self.scale_unit_index`, the class leaves `rank` to be assigned at load
                time, and `gen()` is called with plan devices only.
                It is rejected when the graph uses a customized `emit_fn` with the legacy signature,
                because such a function hard-codes runtime ranks; use
                `IRGraph.legacy_emit_signatures()` to check beforehand. Only parallel modules
                support it (`CubeModule` has no scale unit index), so it is off by default and
                `parallelize` turns it on.
        """
        super().__init__()
        self.execplan: ExecutionPlan = execplan
        self.devices: Tuple[int] = tuple(sorted(execplan.graph.device))
        nactive = len(self.devices)
        self.plan_ndevs = nactive if plan_ndevs is None else plan_ndevs
        if not 0 < nactive <= self.plan_ndevs or self.devices != tuple(range(nactive)):
            raise ValueError(
                f'Graph devices {self.devices} must be a non-empty prefix of range({self.plan_ndevs})'
            )

        if scale_ndevs is not None:
            _logger.warning("scale_ndevs is deprecated, please use runtime_ndevs instead")
            if runtime_ndevs is not None:
                raise ValueError("You cannot use runtime_ndevs and scale_ndevs at the same time")
        self.runtime_ndevs: int = runtime_ndevs or scale_ndevs or self.plan_ndevs
        # we will scale the graph as data parallelism
        # when we have more devices than the size of one full plan
        # we need to do two things:
        # 1. update execplan with dp reducers (via add_scale_reducers)
        # 2. update node devices when emitting code (via scale)
        # TODO: Move the logic of scaling to a separate class (Maybe as a PlanPass?)
        #   It is too bad to put the scaling logic in the codegen
        if self.runtime_ndevs % self.plan_ndevs != 0:
            raise ValueError(f'runtime_ndevs must be a multiple of {self.plan_ndevs}')
        self.enable_dp = self.runtime_ndevs > self.plan_ndevs
        self.share_scale_unit_code: bool = share_scale_unit_code

        self.init_code: List[str] = [
            '########## Generated Model Code ###########',
            'from typing import *',
            'from pathlib import Path',
            'import torch',
            'import nnscaler', 'import nnscaler.flags',
            'import nnscaler.runtime.function',
            'import nnscaler.runtime.device',
            'import _operator', 'from numpy import inf', 'import builtins', '',
            f'runtime_version = {runtime_version!r}', '', ''
        ]

        if CompileFlag.use_nnfusion:
            self.init_code.extend(['import nnfusion', ''])

        # customized op code
        for op_impl in set(CustomizedOps.kOpCodeDef.values()):
            if not op_impl:
                continue
            # self.init_code.append('@torch.jit.script')
            self.init_code.append(op_impl)
            self.init_code += ['']

        # hooks
        hook_imports = set()
        for node in execplan.graph.select(ntype=IRFwOperation):
            if node.pre_hook is not None:
                hook_imports.add(inspect.getmodule(node.pre_hook).__name__)
            if node.post_hook is not None:
                hook_imports.add(inspect.getmodule(node.post_hook).__name__)
        for segment in execplan.graph.select(ntype=IRSegment):
            if segment.pre_hook is not None:
                hook_imports.add(inspect.getmodule(segment.pre_hook).__name__)
            if segment.post_hook is not None:
                hook_imports.add(inspect.getmodule(segment.post_hook).__name__)
        for modname in hook_imports:
            self.init_code.append(f'import {modname}')
            self.init_code += ['']

        # module init code
        self.model_init_statements: List[str] = list()
        # module method bodies for forward computations, e.g. Segments, Adapters.
        self.model_methods_bodies: List[List[str]] = list()
        # module member name
        self.symbols = SymbolTable()
        # ref module to check shared variables
        self._ref_module = torch.nn.Module()
        # batch size
        self.batch_size = None
        # communication groups
        self.comm_groups: List[Tuple[int]] = self.get_comm_groups()
        self.add_scale_reducers()

        if self.share_scale_unit_code:
            legacy_signatures = self.execplan.graph.legacy_emit_signatures()
            if legacy_signatures:
                raise ValueError(
                    f"Code cannot be shared across scale units: operators {legacy_signatures} are "
                    f"registered with an emit_fn of the legacy signature "
                    f"(node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs), which hard-codes runtime ranks."
                )

    @property
    def _autograd_extra_args(self) -> Optional[List[str]]:
        """Leading arguments of custom autograd adapter calls (see `scale`)."""
        return ['self.scale_unit_index'] if self.share_scale_unit_code else None

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A32 [violated] Every per-nmicros execution plan of a multi-scheduler module contains the
    #   same weight reducers (intra-graph and scale-unit).
    # - A48 [violated] All weights put into one DP rest-reducer have the same replication count
    #   across the scale unit (assumed by gnorm's per-seq nreplicas).
    # - A78 [held] The known multi-sched DP bug needs parameters that are outside graph reducers
    # - A123 [held] DP peers of one plan device run identical code, so the order of their
    #   add_scale_reducers reducer params is identical.
    def add_scale_reducers(self):
        """
        Insert reducers to for scale scenario
        """
        if not self.enable_dp:
            return
        graph = self.execplan.graph
        # for each device, collect parameters in the all reducers and create a reducer for the rest
        for device in self.devices:
            # collect parameters in the all reducers belonging to this device
            all_params = set()
            for reducer in graph.select(ntype=IRWeightReducer):
                if device not in reducer.device: continue
                for param in reducer.inputs():
                    assert param not in all_params, \
                        f'detected a parameter {param} in multiple reducers on device {device}'
                all_params.update(reducer.inputs())
            # create reducers for the rest parameters used for this device
            # nnscaler's weights are either fully replicated or partitioned, which has been checked
            # at graph/gener/gen.py/gen_weights.
            # We decouple the replicated and partitioned weights to align with the calculation of
            # gradient norm which uses the replicated number of each weight to make the global value
            # correct.
            rest_params_replicated = []
            rest_params_partitioned = []

            def collect_rest_params(segment: IRSegment):
                """Resursively collect parameters. Note parameters can be in sub-segments,
                which is invisible to its top-level segment."""
                for param in segment.attributes():
                    if not param.is_param(): continue
                    for ctensor in segment.ctensors(param):
                        if ctensor.grad is None: continue  # consumer is in `torch.no_grad()` scope
                        if device not in ctensor.device: continue
                        if ctensor not in all_params:
                            # a same parameter can be consumed multiple times by different operators
                            if ctensor.shape == ctensor.parent.shape:
                                if ctensor not in rest_params_replicated:
                                    rest_params_replicated.append(ctensor)
                            else:
                                if ctensor not in rest_params_partitioned:
                                    rest_params_partitioned.append(ctensor)
                for seg in segment.select(ntype=IRSegment, flatten=False):
                    collect_rest_params(seg)

            collect_rest_params(graph)
            # create reducer and append to the execution
            # device will be scaled in `self.scale`
            for reducer in IRWeightReducer.from_weights(rest_params_replicated, device):
                self.execplan.at(device).append(reducer)
            for reducer in IRWeightReducer.from_weights(rest_params_partitioned, device):
                self.execplan.at(device).append(reducer)

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A138 [held] Every process group that wrap_batchnorm2d_func asks for at runtime has been
    #   created on all ranks by init_groups.
    # - A457 [held] All reducer, ZeRO sub/cross, adapter and singleton groups used at runtime by a
    #   generated module are created up front on every rank in init_groups.
    # - A469 [held] Every non-WORLD group that wrap_batchnorm2d_func requests at runtime is in
    #   comm_groups.
    def get_comm_groups(self):
        """
        Scale the communication groups to multiple devices
        using data parallelism.

        @warn this requires user side to setup dataloader
            for different GPUs
        """
        def _add_comm_for_group_zero(ranks):
            zero_comm_groups = []
            # Create communication group for each zero subgroup
            for i in range(CompileFlag.zero_ngroups):
                assert len(ranks) % CompileFlag.zero_ngroups == 0
                ranks_per_group = len(ranks) // CompileFlag.zero_ngroups
                zero_subgroup = tuple(ranks[i * ranks_per_group : (i + 1) * ranks_per_group])
                if len(zero_subgroup) > 1 and len(zero_subgroup) < len(ranks):
                    zero_comm_groups.append(zero_subgroup)
            # Create communication groups for cross group allreduce.
            # Note that this is only for the enabled reduce scatter of ZeRO.
            # For example, there are two ZeRO groups [0,1,2,3] and [4,5,6,7],
            # then we will create communication groups (0,4), (1,5), (2,6), (3,7).
            ranks_per_group = len(ranks) // CompileFlag.zero_ngroups
            for i in range(ranks_per_group):
                zero_crossgroup = tuple(ranks[i::ranks_per_group])
                if len(zero_crossgroup) > 1 and len(zero_crossgroup) < len(ranks):
                    zero_comm_groups.append(zero_crossgroup)
            return zero_comm_groups

        nreplica = self.runtime_ndevs // self.plan_ndevs
        # scale communication groups
        graph = self.execplan.graph
        comm_groups = []
        # communication groups for parameters that are in reducers
        reducers: List[IRWeightReducer] = graph.select(ntype=IRWeightReducer)
        for reducer in reducers:
            ranks = more_itertools.flatten(list(range(device, self.runtime_ndevs, self.plan_ndevs)) \
                                           for device in reducer.device)
            ranks = tuple(sorted(ranks))
            comm_groups.append(ranks)
            # add comm groups for group ZeRO
            comm_groups.extend(_add_comm_for_group_zero(ranks))
        # communication groups for parameters that are outside reducers.
        # Cover every plan rank, including those where this module is inactive:
        # checkpoint loading broadcasts optimizer states in these groups (e.g. ZeRO cross groups) on all ranks,
        # and creating a group that no generated code declares is a world-wide collective.
        for device in range(self.plan_ndevs):
            ranks = list(range(device, self.runtime_ndevs, self.plan_ndevs))
            if len(ranks) > 1:
                comm_groups.append(ranks)
                # add comm groups for group ZeRO
                comm_groups.extend(_add_comm_for_group_zero(ranks))
        # communication groups for activations
        adapters = graph.select(ntype=IRAdapter)
        for adapter in adapters:
            for prim in adapter.prims:
                if isinstance(prim, CollectivePrim):
                    groups = [prim.kwargs['ranks']]
                elif isinstance(prim, (MovePrim, ObjectMovePrim)):
                    groups = [[prim.kwargs['src'], prim.kwargs['dst']]]
                elif isinstance(prim, RDScatterPrim):
                    groups = [[prim.kwargs['src'], dst] for dst in prim.kwargs['dsts']]
                elif isinstance(prim, RDGatherPrim):
                    groups = [[src, prim.kwargs['dst']] for src in prim.kwargs['srcs']]
                else:
                    continue
                for ranks in groups:
                    ranks = np.array(tuple(sorted(ranks)), dtype=int)
                    for i in range(nreplica):
                        shifted_ranks = tuple(ranks + i * self.plan_ndevs)
                        shifted_ranks = tuple(int(rank) for rank in shifted_ranks)
                        if shifted_ranks not in comm_groups:
                            comm_groups.append(shifted_ranks)
        return comm_groups

    def scale(self, node: IRCell, device: int) -> IRCell:
        """
        Turn a plan-level node into the node executed by runtime device `device`.

        The plan is replicated over scale units, so the communication ranks of an adapter
        are the plan ranks shifted by the offset of the scale unit. With `share_scale_unit_code`,
        `device` is a plan device and the shift is emitted as an expression of the scale unit
        index evaluated at runtime, so that one file serves all scale units.
        """
        if not self.enable_dp:
            return node
        plan_ndevs = self.plan_ndevs
        shift = None if self.share_scale_unit_code else (device // plan_ndevs) * plan_ndevs
        if isinstance(node, IRAdapter):
            # custom differentiable adapters are emitted as `torch.autograd.Function` classes
            # without `self`, so they get the scale unit index as a forward argument instead.
            index_expr = (
                self.AUTOGRAD_SCALE_UNIT_INDEX_ARG if node.is_custom_autograd
                else 'self.scale_unit_index'
            )
            offset_expr = f'{index_expr} * {plan_ndevs}'

            def shift_rank(rank: int):
                if shift is not None:
                    return rank + shift
                return IRValue(f'{int(rank)} + {offset_expr}')

            def shift_ranks(ranks: List[int]):
                if shift is not None:
                    return [rank + shift for rank in ranks]
                return IRValue(f'[r + {offset_expr} for r in {[int(rank) for rank in ranks]!r}]')

            adapter = copy.copy(node)
            adapter._id = node.cid
            adapter.kwargs.update(node.kwargs)
            prims = []
            for prim in adapter.prims:
                p = copy.copy(prim)
                p.kwargs = dict(**prim.kwargs)
                for key in ('ranks', 'srcs', 'dsts'):
                    if key in prim.kwargs:
                        p.kwargs[key] = shift_ranks(prim.kwargs[key])
                for key in ('src', 'dst'):
                    if key in prim.kwargs:
                        p.kwargs[key] = shift_rank(prim.kwargs[key])
                prims.append(p)
            adapter.prims = prims
            if node.isfw() and node.is_custom_autograd:
                badapter = self.scale(node.mirror, device)
                IRCell.make_pair(adapter, badapter)
            return adapter
        if isinstance(node, IRWeightReducer):
            reducer = IRWeightReducer(node.inputs(), name=node.name, nreplicas=node.nreplicas)
            reducer._id = node.cid
            ranks = list(node.device)
            scale_ranks = []
            for rank in ranks:
                scale_ranks += list(range(rank, self.runtime_ndevs, self.plan_ndevs))
            reducer.device = sorted(scale_ranks)
            return reducer
        if isinstance(node, IRSegment) and node.isfw():
            # TODO: where is the backward segment? Do we need to scale it as well?
            nodes = [self.scale(n, device) for n in node.nodes()]
            segment = IRSegment(nodes, node.inputs(), node.outputs(), node.name)
            segment._id = node.cid
            segment._op_context = node._op_context
            return segment
        return node

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A74 [held] The deduplicated node sequence of repr_execplan has every segment/adapter/reducer
    #   that any other plan's schedule code calls
    # - A77 [inconclusive] use_multi_streams / cuda_sync_required from repr_execplan hold for all
    #   plans
    def gen(
        self,
        device: int,
        outfile: str = None,
        attach: bool = False,
        *,
        as_parallel_module: bool = False,
        end2end_mode: bool = False,
        forward_args: Optional[Dict[str, Any]] = None,
        outfile_attr_meta_map: Optional[str] = None,
        out_attr_meta_map: Optional[Dict[int, Dict[str, Dict[str, Any]]]] = None
    ) -> str:
        """
        Generate model implementation code based on the given graph.
        if as_parallel_module is True, we will create a forward method for the module.
        The arguments of the forward method will be same with original forward method with some exceptions:
        1. No positional only argument/keyword only argument support.
            For example
            ```python
            def forward(self, x, y, /, z=None, *, m=1, n=2):
                ...
            ```
            the bevaior of the forward method will be undefined, and should be avoided.
            Also the generated forward method will not have positional only argument/keyword only argument.
        2. *args is not supported, and will trigger runtime error.
           For example:
            ```python
            def forward(self, x, y, *args):
                ...
            ```
            will fail to generate forward method.
        3. **kwargs will be kept as it is.
            For example:
            ```python
            def forward(self, x, y, **kwargs):
                ...
            ```
            the generated forward method will be:
            ```python
            def forward(self, x, y, **kwargs):
                ...
            ```
            But you should not specify any argument in **kwargs when tracing the forward method.
            The behavior will be undefined if you rely on the argument in **kwargs.
        4. If an argument is found not in the traced graph,
            it will have default value None(no matter what the default value is in the original forward method),
            And when calling the generated forward method, you should not specify the argument.
            Otherwise, ValueError will be raised.
            For example:
            ```python
            def forward(self, x, y, z=1):
                ...
            ```
            If y and z are not in the traced graph, the generated forward method will be:
            ```python
            def forward(self, x, y=None, z=None):
                if y is not None: raise ValueError
                if z is not None: raise ValueError
                ...
            ```
        5. If an argument is used in the traced graph, the default value will be kept as it is.
            For example:
            ```python
            def forward(self, x, y, z=1):
                ...
            ```
            if z is used in the traced graph, the generated forward method will be:
            ```python
            def forward(self, x, y, z=1):
                ...
            ```
        6. A special case is, if an argument is after an unused argument, but doesn't have a default value.
           To make python happy, we have to give it a default value None.
            For example:
            ```python
            def forward(self, x, y, z):
                ...
            ```
            if y is not used in the traced graph, the generated forward method will be:
            ```python
            def forward(self, x, y=None, z=None):
                if y is not None: raise ValueError
                ...
            ```
            Please note z has to have default value None, otherwise, python will complain.
        Args:
            device (int): device id
            outfile (str): output file path
            attach (bool): whether to append to the file
            as_parallel_module (bool): whether to generate parallel module, which will
                1. Inherit from ParallelModule
                2. Has forward method
                3. Add more content to constructor
            end2end_mode (bool): whether to generate code for end2end mode.
                If True, a mocked `forward` will be generated which only raises NotImplementedError.
                If False, the real forward function will be generated.
                This is used only in parallel module.
            forward_args (Dict[str, Any]): argument names and their default values of forward function, if None, use node inputs.
                This is used only in parallel module.
            outfile_attr_meta_map (str): output file path for parameter mapping. None if don't save
            out_attr_meta_map (Optional[Dict[int, Dict[str, Dict[str, Any]]]]): output mapping populated with
                each device's attribute metadata map. None if the metadata is not needed by the caller.

        Returns:
            generated code
        """
        gencode = copy.copy(self.init_code)
        node_args: List[List[str]] = list()
        gen_nodes: List[IRCell] = list()

        if self.share_scale_unit_code and not as_parallel_module:
            raise ValueError("Only parallel modules can share code across scale units, "
                             "construct ModuleCodeGen with share_scale_unit_code=False for CubeModule")
        if self.share_scale_unit_code and device >= self.plan_ndevs:
            raise ValueError(
                f"Shared scale unit code is generated for plan devices only, "
                f"but got device {device} >= {self.plan_ndevs}"
            )
        device_map = device % self.plan_ndevs
        sequence = self.execplan.seq(device_map)
        unrolled_seqs = []
        for node in sequence:
            # unwrap from ExeReuseCell
            node = node.cell if isinstance(node, ExeReuseCell) else node
            unrolled_seqs.append(node)
        # we use ordered dict as ordered set
        sequence = tuple(dict.fromkeys(unrolled_seqs))

        # scale to multiple devices
        sequence = [self.scale(node, device) for node in sequence]

        # init customized adapter
        fsegments = [node for node in sequence if isinstance(node, IRSegment) and node.isfw()]
        autograd_adapter_gen = AutogradAdapterCodeGen()
        for seg in fsegments:
            for adapter in seg.select(ntype=IRAdapter):
                if adapter.is_custom_autograd:
                    gencode += autograd_adapter_gen.gen(
                        adapter,
                        [self.AUTOGRAD_SCALE_UNIT_INDEX_ARG] if self.share_scale_unit_code else [],
                    ) + ['', '']
                    adapter.signature = autograd_adapter_gen.name(adapter) + '.apply'

        # initialize communication groups
        self.emit_comm_groups()

        # we can have multiple segments in the graph when pipeline is enabled.
        # Here we don't use tid to sort parameters
        # because that assumption may be not true in the future,
        # and the current implementation is clearer and more robust.
        # key: parameter tensor, value: (segment index, node index)
        param_first_used_pos: Dict[IRFullTensor, Tuple[int, int]] = {}
        param_num_segments: Dict[IRFullTensor, int] = {}
        for i, n in enumerate(sequence):
            if isinstance(n, IRSegment) and n.isfw():
                for k, v in self._get_param_first_used_pos(n).items():
                    if k not in param_first_used_pos:
                        param_first_used_pos[k] = (i, v)
                    # Repeated uses within one backward call share one AccumulateGrad hook.
                    param_num_segments[k] = param_num_segments.get(k, 0) + 1

        attr_meta_map = {}
        # emit code
        for node in sequence:
            if isinstance(node, IRSegment):
                if not node.isfw(): continue  # skip backward segment
                codes = self.emit_segment(node, device)
            elif isinstance(node, IRFwOperation):
                raise RuntimeError(f"Unexcepted global-level op call: {node}")
            elif isinstance(node, IRAdapter):
                codes = self.emit_adapter(
                    node, prefix_attr='self.', async_op=CompileFlag.async_comm,
                    autograd_extra_args=self._autograd_extra_args,
                    use_shape_args=True,
                )
            elif isinstance(node, IRWeightReducer):
                self.init_reducer(node, device, param_first_used_pos, param_num_segments, as_parallel_module)
                codes = self.emit_reducer(node)
            elif isinstance(node, IRBpOperation):
                continue
            elif isinstance(node, IRDataOperation):
                continue
            else:
                raise RuntimeError(f"Un-recognized IRCell type: {type(node)}")

            # emit node tensor declaration into `__init__`
            # typically it's about the `nn.Parameter`
            attr_meta_map.update(self.init_attributes(node))

            # emit node code
            # codes : List[str]
            self.model_methods_bodies.append(codes)
            gen_nodes.append(node)

            args = list()
            for t in node.inputs():
                if isinstance(t, IRSubTensor):
                    if not t.is_attr():
                        args.append(self.tensor_name(t, strip_star=False))
                else:
                    args.append(self.tensor_name(t, strip_star=False))
            if isinstance(node, IRAdapter) and not node.is_custom_autograd:
                args.extend(
                    f'{self.shape_arg_name(i)}={t!r}' for i, p in enumerate(node.prims)
                    if (t := dynamic_shape_template(p)) is not None
                )
            node_args.append(args)

        if outfile_attr_meta_map:
            with open(outfile_attr_meta_map, 'wb') as f:
                pickle.dump(attr_meta_map, f)

        # generate full code
        with ClassBlock(
            class_name='GenModel',
            derived=[f'nnscaler.runtime.module.{"ParallelModule" if as_parallel_module else "CubeModule"}']
        ) as cb:
            graph_sched = self.execplan.graph.sched

            cb.insert_body(f'use_scheduler = {graph_sched is not None}')
            # `graph_sched` can be a single `SchedulePlan` or a `Dict[int, SchedulePlan]`
            # (one plan per number of micro-batches) when multiple schedulers are enabled.
            # `nmicros_per_scheduler_step` is a single int for a single scheduler, and a
            # tuple of the supported micro-batch numbers when multiple schedulers are used.
            if graph_sched is None:
                nmicros_per_scheduler_step = 1
            elif isinstance(graph_sched, dict):
                nmicros_per_scheduler_step = tuple(sorted(graph_sched.keys()))
            else:
                nmicros_per_scheduler_step = graph_sched.nmicros
            cb.insert_body(f'nmicros_per_scheduler_step = {nmicros_per_scheduler_step!r}')
            cb.insert_body(f'use_multi_streams = {self.execplan.use_multi_streams}')
            cb.insert_body(f'cuda_sync_required = {self.execplan.cuda_sync_required}')

            if as_parallel_module:
                if self.share_scale_unit_code:
                    # the loader (`nnscaler.parallel._load_parallel_module_class`) assigns the
                    # rank, because this file serves every rank `r` with `r % plan_ngpus == device`
                    cb.insert_body(f'rank = None  # shared by ranks {device} + k * {self.plan_ndevs}, assigned when loaded')
                else:
                    cb.insert_body(f'rank = {device}')  # save rank in class level
                cb.insert_body(f'world_size = {self.runtime_ndevs}')  # save world size in class level
                # async_op, max_bucket_size_bytes and zero_use_reduce_scatter
                # parameters are for testing purpose
                # and will not expose to user
                with FunctionBlock(func_name='__init__',
                    args=[
                        'self',
                        'init_params=True',
                        'build_buckets=True',
                        '*args',
                        'init_module=None',
                        f'async_op={CompileFlag.async_reducer}',
                        f'max_bucket_size_bytes={CompileFlag.max_reducer_bucket}',
                        f'zero_use_reduce_scatter={CompileFlag.zero_use_reduce_scatter}',
                        f'zero_param_level_sharding={CompileFlag.zero_param_level_sharding}',
                        f'reducer_none_grad={CompileFlag.reducer_none_grad}',
                        f'**kwargs',
                    ]
                ) as ib:
                    ib.insert_body(self.model_init_statements)
                    ib.insert_body('')
                    ib.insert_body('self._post_init(init_params, build_buckets, init_module=init_module)')
            else:
                with FunctionBlock(func_name='__init__', args=['self']) as ib:
                    ib.insert_body(self.model_init_statements)
            cb.insert_body('')
            cb.insert_body(ib.code)
            segment_idxs =[]
            for idx, node in enumerate(gen_nodes):
                name = self.node_name(node)
                input_args = ['self'] + node_args[idx]
                forward_code = self.model_methods_bodies[idx]
                if isinstance(node, IRSegment):
                    segment_idxs.append(idx)

                saved_tensors_hooks_needed = isinstance(node, IRSegment) and CompileFlag.use_zero > 1
                func_name = name + '_impl' if saved_tensors_hooks_needed else name

                with FunctionBlock(func_name=func_name, args=input_args) as fb:
                    fb.insert_body(forward_code)
                    # generate output
                    outputs = [self.tensor_name(t) for t in node.outputs()]
                    return_code = f"return {', '.join(outputs)}"
                    fb.insert_body(return_code)
                cb.insert_body('')
                if CompileFlag.use_nnfusion and name.startswith('segment'):
                    cb.insert_body('@nnfusion.jit')
                if CompileFlag.use_jit and name.startswith('segment'):
                    cb.insert_body('@torch.jit.script_method')
                cb.insert_body(fb.code)

                if saved_tensors_hooks_needed:
                    with FunctionBlock(func_name=name, args=input_args) as fb:
                        # call segment under save_params_hooks context
                        save_context_code = f'with self.save_params_hooks():'
                        with Block(save_context_code) as cblock:
                            cblock.insert_body(f'return self.{func_name}({", ".join(node_args[idx])})')
                        fb.insert_body(cblock.code)
                    cb.insert_body('')
                    cb.insert_body(fb.code)

            if as_parallel_module:
                cb.insert_body('')
                if device_map not in self.devices:
                    cb.insert_body('is_inactive_rank = True')
                    with FunctionBlock(func_name='_forward_impl', args=['self', '*args', '**kwargs']) as fb:
                        fb.insert_body("raise RuntimeError('This ParallelModule rank is inactive')")
                    cb.insert_body(fb.code)
                elif not segment_idxs:
                    raise RuntimeError("The graph has no segment, forward code cannot be generated.")
                elif not end2end_mode:
                    if len(segment_idxs) > 1:
                        raise RuntimeError("The graph has more than one segment, forward code cannot be generated.")
                    segment_idx = segment_idxs[0]
                    node = gen_nodes[segment_idx]
                    cb.insert_body(self._generate_forward(node, forward_args))
                else:
                    msg = "Code of forward is not generated. You should use module.train_step/module.infer_step instead."
                    with FunctionBlock(func_name='_forward_impl', args=['self', '*args', '**kwargs']) as fb:
                        fb.insert_body(f'raise NotImplementedError("{msg}")')
                    cb.insert_body(fb.code)

        gencode += cb.code
        gencode += ['']

        code = '\n'.join(gencode)
        # write to file
        if outfile:
            with open(outfile, 'a' if attach else 'w') as f:
                f.write(code)
        # write attr_meta_map to out_attr_meta_map
        if out_attr_meta_map is not None:
            out_attr_meta_map[device] = attr_meta_map

        # clear used buffer
        self.clear()
        return code

    def _generate_forward(self, node, forward_args):
        # the orignal names of inputs
        inputs = [t.name for t in node.inputs() if not isinstance(t, IRSubTensor) or not t.is_attr()]

        unused_args = []
        forward_arg_resolved = []
        if forward_args:
            # check all inputs are in forward args
            for i in range(len(inputs)):
                if inputs[i] not in forward_args:
                    raise ValueError(f"Forward args mismatch: {inputs[i]} arg needed")

            forward_arg_names = list(forward_args.keys())
            def _get_resolved_arg(arg_name, default_value):
                if default_value is inspect.Parameter.empty:
                    return arg_name
                else:
                    return f'{arg_name}={repr(default_value)}'

            # find the first mismatch
            # here, we will keep the default values of the forward args
            for i in range(len(inputs)):
                if inputs[i] == forward_arg_names[i]:
                    default_value = forward_args[inputs[i]]
                    forward_arg_resolved.append(_get_resolved_arg(inputs[i], default_value))
                else:
                    break

            # check the rest of the forward args
            # if the arg is not in inputs, we will set the default value to None
            #     in runtime, we will make sure the user doesn't specify it.
            # if the arg is in inputs, we will keep the default value
            # Also *args and **kwargs are kept as it is.
            for i in range(len(forward_arg_resolved), len(forward_arg_names)):
                if not forward_arg_names[i].startswith('*'):
                    default_value = forward_args[forward_arg_names[i]]
                    if forward_arg_names[i] not in inputs:
                        unused_args.append(forward_arg_names[i])
                        forward_arg_resolved.append(f'{forward_arg_names[i]}=None')
                        _logger.warning(f'Unused forward argument `{forward_arg_names[i]}`.'
                                        f'The argument value will be ignored when you call module forward')
                    else:
                        forward_arg_resolved.append(
                            _get_resolved_arg(
                                forward_arg_names[i],
                                None if default_value is inspect.Parameter.empty else default_value
                            )
                        )
                else:
                    forward_arg_resolved.append(forward_arg_names[i])
        else:
            forward_arg_resolved = inputs

        with FunctionBlock(func_name='_forward_impl', args=['self'] + forward_arg_resolved) as fb:
            outputs = self.return_name(node.outputs(), skip_attr=True)
            call_code = f'{outputs} = self.{self.node_name(node)}({", ".join(inputs)})'
            # be sure the user doesn't specify unused args.
            # but sometimes this can cause issues
            # (for example, the value is used in an `if` condition in the original forward function),
            # so we disable it for now.
            # for unused_arg in unused_args:
            #     fb.insert_body(f'if {unused_arg} is not None: raise ValueError("{unused_arg} is not used in graph tracing, so it must be None when running forward.")')
            fb.insert_body(call_code)
            return_code = f'return {self.return_name_complex(self.execplan.graph.outputs())}'
            fb.insert_body(return_code)

        return fb.code

    def emit_comm_groups(self):
        """
        Collect groups that all runtime devices initialize through init_groups.

        The fields storing intermediate codes that are populated by this method:
        - `model_init_statements`
        """
        # One statement per group keeps the generated line length bounded for large runtime_ndevs.
        self.model_init_statements.append('# communication groups')
        self.model_init_statements.append('comm_groups = []')
        with ForBlock('rank', f'range({self.runtime_ndevs})') as fb:
            fb.insert_body('comm_groups.append([rank])')
        self.model_init_statements.extend(fb.code)
        for ranks in self.comm_groups:
            self.model_init_statements.append(f'comm_groups.append({list(ranks)})')
        self.model_init_statements.append('self.init_groups(ranks=comm_groups)')
        self.model_init_statements.append(' ')

    def init_attributes(self, node: IRCell) -> dict[str, dict[str, Any]]:
        """
        Emit tensor declaration code

        The fields storing intermediate codes that are populated by this method:
        - `model_init_statements`

        This method also populates `self.symbols : SymbolTable` to record
        the names of the variables for the tensors ever encountered.

        Returns:
            dict[str, dict[str, Any]]: A mapping of tensor names to their attributes.
        """
        attr_meta_map = {}
        self._init_attributes(node, attr_meta_map)
        return attr_meta_map

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A273 [held] Two sub-tensor attributes of one buffer on the same rank are both initialised
    #   and reloaded from a merged checkpoint.
    def _init_attributes(self, node: IRCell, attr_meta_map: Dict[str, Any]):
        psign = (
            "self.register_parameter('{name}', "
            "torch.nn.Parameter(torch.empty({shape}, dtype={dtype}, device='cuda')))"
        )
        bsign = (
            "self.register_buffer('{name}', "
            "torch.empty({shape}, dtype={dtype}, device='cuda'), persistent={persistent})"
        )
        map_sign = "self.add_full_map('{attr}', {tid}, {is_param}, '{orig_name}', {shape}, {slicers}, {val_chunks})"
        if not isinstance(node, IRSegment):
            for itensor in node.inputs():
                name = self.tensor_name(itensor, prefix_attr='self.')
                if isinstance(itensor, IRSubTensor):
                    if itensor.is_attr() and not self.symbols.exist(name):
                        self.symbols.create(name)
                        if itensor.is_param():
                            code = psign.format(
                                name=self.tensor_name(itensor),
                                shape=tuple(itensor.origin_shape),
                                dtype=itensor.dtype
                            )
                        elif itensor.is_buffer():
                            code = bsign.format(
                                name=self.tensor_name(itensor),
                                shape=tuple(itensor.origin_shape),
                                dtype=itensor.dtype,
                                persistent=itensor.is_persistent()
                            )
                        else:
                            raise RuntimeError(f"Unexpected tensor type: {itensor}")
                        self.model_init_statements.append(code)
                        slicers = tuple(slice(start, stop) for (start, stop) in itensor.indmap)
                        if itensor.is_scalar_tensor():
                            assert len(slicers) == 1 and slicers[0] == slice(0, 1), f"Unexpected slicers {slicers} for scalar tensor."
                            slicers = ()
                        val_chunks = itensor.valmap[1]
                        attr_name = self.tensor_name(itensor)
                        attr_props = dict(
                            tid=itensor.parent.tid,
                            is_param=itensor.is_param(),
                            orig_name=itensor.parent.name,
                            shape=tuple(itensor.parent.origin_shape), # full tensor shape
                            slicers=slicers,
                            val_chunks=val_chunks,
                        )
                        attr_meta_map[attr_name] = dict(
                            **attr_props,
                            dtype=itensor.dtype,
                            sub_shape=tuple(itensor.shape)
                        )

                        code = map_sign.format(
                            attr=attr_name,
                            **attr_props
                        )
                        self.model_init_statements.append(code)
                        self.model_init_statements.append('')
                if isinstance(itensor, str):
                    if name.startswith('self.'):
                        if not hasattr(self._ref_module, name[5:]):
                            raise NotImplementedError("member attribute is not added")
            for output in node.outputs():
                self.symbols.create(self.tensor_name(output, prefix_attr='self.'))
        else:
            for sub_node in node.nodes():
                self._init_attributes(sub_node, attr_meta_map)
        return

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A75 [held] The bucket order from param_first_used_pos is the same for every nmicros
    # - A82 [violated] All ranks of one reducer call add_param with the same parameters in the same
    #   order (same flat buffer layout)
    # - A122 [violated] All ranks of one Reducer call add_param in the same order (the bucket layout
    #   must be identical across ranks).
    # - A201 [held] When both ranks use the reducer params in the same first-use order, add_param
    #   order (bucket layout) is identical across ranks.
    def init_reducer(self,
        node: IRWeightReducer,
        device: int,
        param_first_used_pos: Dict[IRFullTensor, Tuple[int, int]],
        param_num_segments: Dict[IRFullTensor, int],
        as_parallel_module: bool = True,
    ) -> None:
        """
        Emit code to initialize involved reducer objects in `__init__`.

        The fields storing intermediate codes that are populated by this method:
        -   `model_init_statements`
        """
        # when parallel module is used,
        # `max_bucket_size_bytes` and `async_op` are passed as arguments
        max_nbytes = CompileFlag.max_reducer_bucket if not as_parallel_module else 'max_bucket_size_bytes'
        async_op = CompileFlag.async_reducer if not as_parallel_module else 'async_op'
        zero_use_reduce_scatter = CompileFlag.zero_use_reduce_scatter if not as_parallel_module else 'zero_use_reduce_scatter'
        zero_param_level_sharding = CompileFlag.zero_param_level_sharding if not as_parallel_module else 'zero_param_level_sharding'
        reducer_none_grad = CompileFlag.reducer_none_grad if not as_parallel_module else 'reducer_none_grad'

        zero = CompileFlag.use_zero
        zero_ngroups = CompileFlag.zero_ngroups
        reduce_op = f"'{CompileFlag.reducer_op}'"
        nreplicas = node.nreplicas
        # reducer init interface
        reducer_init = (
            "{reducer} = nnscaler.runtime.adapter.Reducer("
            "ranks={ranks}, reduce_op={reduce_op}, "
            "async_op={async_op}, zero={zero}, max_bucket_size_bytes={max_nbytes}, "
            "zero_use_reduce_scatter={zero_use_reduce_scatter}, "
            "zero_param_level_sharding={zero_param_level_sharding}, "
            "use_none_grad={reducer_none_grad}, "
            "zero_ngroups={zero_ngroups}, "
            "nreplicas={nreplicas})"
        )
        reducer_add = 'self.add_reducer({reducer})'
        add_param = '{reducer}.add_param({weight}{num_segments})'
        # create reducer in declare region
        weights = node.inputs()
        reducer_name = f'self.wreducer{node._id}'
        self.model_init_statements.append('')
        ranks = list(sorted(node.device))
        init_code = reducer_init.format(
            reducer=reducer_name, ranks=ranks, reduce_op=reduce_op,
            async_op=async_op, zero=zero, max_nbytes=max_nbytes,
            zero_ngroups=zero_ngroups, zero_use_reduce_scatter=zero_use_reduce_scatter,
            zero_param_level_sharding=zero_param_level_sharding,
            reducer_none_grad=reducer_none_grad,
            nreplicas=nreplicas
        )
        self.model_init_statements.append(init_code)
        # sort weights by first used time (which is gradient all-reduce time in reverse order)
        # so that weights with similar gradient all-reduce time are bucketed together
        weights = sorted(weights, key=lambda t: param_first_used_pos[t.parent])
        for weight in weights:
            num_segments = param_num_segments[weight.parent]
            add_param_code = add_param.format(
                reducer=reducer_name, weight=self.tensor_name(weight, prefix_attr='self.'),
                num_segments=f', num_segments={num_segments}' if num_segments > 1 else '',
            )
            self.model_init_statements.append(add_param_code)
        add_code = reducer_add.format(reducer=reducer_name)
        self.model_init_statements.append(add_code)

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A41 [held] After an RC group, only region inputs with lifetime < line of the last region
    #   node are deleted; inputs whose last use is the last region node are never deleted in the
    #   outer scope (memory only, not correctness).
    # - A58 [held] Adapters produced inside a recompute group are emitted inside the same recompute
    #   function
    # - A116 [violated] Every rank taking part in a differentiable collective adapter that sits
    #   inside a recompute checkpoint replays that collective in backward exactly when the other
    #   participating ranks do.
    # - A261 [held] Nodes of a recompute group are emitted in graph order, and a dead in-place node
    #   on a view stays before the base's reader, inside or right after the checkpoint
    def emit_segment(self, segment: IRSegment, runtime_devid: int) -> List[str]:
        """
        Emit IRSegment code.

        The returned `List[str]` will be lines of the statements of the final
        Python method for the targeted Segment.
        The returned lines will not include the signature and the return statement
        of the generated Python method. These lines will be put into `model_methods_bodies`
        and the missing Python-syntactic parts will be injected later on.

        e.g.
        ```
        [
            # no method signature
            'tensor_3333 = torch.view(tensor_2222, [1,2,3,4])',
            'tensor_2222 = None',   # if in dataflow there is no more reference
            'tensor_4444 = torch.sum(tensor_3333)',
            'def recompute(...):',
            '    return ...',
            'tensor_5555 = nnscaler.runtime.function.checkpoint(recompute, tensor_4444)',
            'tensor_4444 = None',   # if in dataflow there is no more reference
            # no return statement
        ]
        ```

        Nodes in the segment will group into recompute and CPU-offload regions.

        The fields storing intermediate codes that are populated by this method:
        - NONE
        """
        nodes : List[IRCell] = segment.nodes()
        lifetime = LifeCycle(nodes, segment.inputs(), segment.outputs())
        groups: List[List[IRCell]] = list(more_itertools.split_when(
            nodes,
            lambda prev, curr: (
                prev.recompute != curr.recompute or prev.offload != curr.offload
            ),
        ))

        codes: List[str] = []
        for group in groups:
            assert len(group) > 0
            rc_gid: Optional[int] = group[0].recompute
            offload_gid: Optional[int] = group[0].offload
            assert rc_gid is None or offload_gid is None, f"Recompute and offload cannot be enabled at the same time: {group}"

            if offload_gid is None and rc_gid is None:
                codes += self._emit_nodes(group, lifetime, runtime_devid)
            elif offload_gid is not None:
                group_codes = self._emit_nodes(group, lifetime, runtime_devid)
                with Block('with self.cpu_offloading_hooks():') as offload_block:
                    offload_block.insert_body(group_codes)
                codes += [''] + offload_block.code + ['']
            else:
                assert rc_gid is not None
                # get recompute excution code
                rc_segment = segment.create_segment(group)
                rc_codes = self._emit_recompute(group,
                    rc_segment.inputs(), rc_segment.outputs(), lifetime, runtime_devid)
                codes += rc_codes
                # release input tensors after exiting a RC group:
                last_node = group[-1]
                line = lifetime.get_line(last_node)
                if last_node != nodes[-1]: # skip if it is the last node
                    inputs_to_rel = [t for t in rc_segment.inputs() if lifetime.releasable_after_line(t, line)]
                    if len(inputs_to_rel) > 0:
                        del_stmt = self.emit_release(inputs_to_rel)
                        codes.append(del_stmt)

        return codes

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A343 [violated] Under ZeRO-3 the output of a param-reading op never aliases the parameter
    #   object, so postevict_param after the op cannot change the output
    # - A348 [violated] The output of an op with param inputs never aliases the parameter object, so
    #   rebinding param.data after the op leaves the output unchanged
    # - A356 [violated] The 'order' passed to backward_prefetch_param / backward_postevict_param is
    #   monotone over the segment
    def _emit_nodes(self, nodes: List[IRCell], lifecycle: LifeCycle, runtime_devid: int) -> List[str]:
        """
        Emit code to invoke operations and adapter,
        e.g. (the lines are split into `List[str]`)

        ```
        tensor_2222 = torch.view(tensor_1111, size=[3,6,9])
        del tensor_1111    # if no more reference
        tensor_3333 = nnscaler.runtime.adapter.allgather_reducescatter(tensor_2222, dim=1, rank=[0,1])
        del tensor_2222    # if no more reference
        ```

        The fields storing intermediate codes that are populated by this method:
        - NONE
        """
        def has_op_context_info(node: IRCell):
            if node.op_context is not None:
                return True
            else:
                # if node is a IRFwOperation convert from fx graph (not create by nnscaler), it should have `op_context` field,
                # otherwise the node is created by nnscaler.
                return False

        def emit_context_manager(node: IRCell):
            # Consider to emit torch.no_grad and torch.autocast context manager.
            #
            # There have two kinds of return values:
            #     1. str, "", an empty str means there is no need to add context manager, current node is under default context.
            #     2. str, "with xxx as yyy, aaa as bbb:", current node is under a specific context, need to add context manager.
            assert node.op_context is not None
            grad_mode = GradMode(**node.op_context["grad_mode"])
            autocast_info = AutocastInfo(**node.op_context["autocast_info"])
            if grad_mode.grad_mode and autocast_info.nesting == 0:
                return ""
            else:
                ctx_managers = []
                if grad_mode.inference_mode:
                    ctx_managers.append("torch.inference_mode()")
                elif grad_mode.no_grad_mode:
                    ctx_managers.append("torch.no_grad()")

                # NOTE: assume all tensor on cuda device, just care about cuda autocast now
                if autocast_info.nesting > 0:
                    ctx_managers.append(f"torch.autocast(device_type='cuda', dtype={autocast_info.cuda_dtype!r}, enabled={autocast_info.cuda_enabled!r}, cache_enabled={autocast_info.cache_enabled!r})")
                else:
                    assert autocast_info.nesting == 0, f'get autocast nesting state: {autocast_info.nesting}'
                code = "with " + ", ".join(ctx_managers) + ":"
                return code

        def emit_node(node, node_idx):
            node_code = []
            # execute
            if isinstance(node, IRFwOperation):
                param_inputs = [
                    self.tensor_name(t, prefix_attr='self.') for t in node.iobjs()
                    if isinstance(t, IRTensor) and t.is_param()
                ]

                # for multiref node under zero3, we need to clone the params to avoid in-place modification issue
                if param_inputs and CompileFlag.use_zero > 1 and node.name == 'multiref':
                    _logger.warning(f'Node {node} is a multiref node with param inputs under ZeRO-3, '
                                    f'we set clone_level=1 to avoid in-place modification issue.')
                    node.kwargs['clone_level'] = 1

                code = self.emit_fnode(
                    node, runtime_devid=runtime_devid, plan_ndevs=self.plan_ndevs, runtime_ndevs=self.runtime_ndevs,
                    prefix_attr='self.', share_scale_unit_code=self.share_scale_unit_code,
                )

                if not param_inputs or CompileFlag.use_zero <= 1:
                    node_code += code
                else:
                    activation_inputs = [
                        self.tensor_name(t) for t in node.iobjs()
                        if isinstance(t, IRTensor) and not t.is_attr() and t.requires_grad
                    ]
                    activation_outputs = [
                        self.tensor_name(t) for t in node.oobjs()
                        if isinstance(t, IRTensor) and t.requires_grad
                    ]

                    # insert param prefetch before each fnode for zero3
                    for t in param_inputs:
                        node_code.append(f'self.prefetch_param({t})')
                        # The backward hook here is not reliable,
                        # 1. there can be no activation input requiring grad,
                        # 2. some inputs may not be used.
                        # so, to maximize the chance of triggering backward hook
                        # let's hook to every input requiring grad
                        # We also add evict logic in AccumulateGrad hook in bucket implementation,
                        # which can make sure params are evicted after backward use.
                        for q in activation_inputs:
                            node_code.append(f'{q} = self.backward_postevict_param({q}, {t}, {node_idx})')

                    node_code += code

                    # insert zero param release after each fnode
                    for t in param_inputs:
                        node_code.append(f'self.postevict_param({t})')

                    # insert backward hook for activation outputs to fetch params in backward
                    for t in activation_outputs:
                        # we don't know which activation output will be used in backward
                        # (DCE may not work 100% correctly),
                        # so we add hook to all activation outputs for all input params
                        for p in param_inputs:
                            node_code.append(
                                f'{t} = self.backward_prefetch_param({t}, {p}, {node_idx})'
                            )

            elif isinstance(node, IRAdapter):
                # for adapters inside an IRSegment, we don't apply async communication to it
                # as it is mostly in critical path.
                code = self.emit_adapter(
                    node, async_op=False, autograd_extra_args=self._autograd_extra_args)
                node_code += code
            else:
                raise RuntimeError(f"unexpected type {type(node)} in IRSegment")
            # release
            tensors_to_del = lifecycle.release_tensors_after_node(node)
            if len(tensors_to_del) > 0:
                node_code.append(self.emit_release(tensors_to_del))
            return node_code

        def insert_codes_under_ctx(ctx_code, codes):
            if ctx_code != "" and codes:
                with Block(ctx_code) as cblock:
                    cblock.insert_body(codes)
                # [''] to make a new line, make the generated code pretty
                return [''] + cblock.code + ['']
            else:
                return codes

        node_codes = []
        current_context_manager_code = ""
        current_codes = []
        for node_idx, node in enumerate(nodes):
            if has_op_context_info(node):
                new_context_manager_code = emit_context_manager(node)
                if current_context_manager_code != new_context_manager_code:
                    node_codes += insert_codes_under_ctx(current_context_manager_code, current_codes)
                    current_codes = emit_node(node, node_idx)
                    current_context_manager_code = new_context_manager_code
                else:
                    current_codes.extend(emit_node(node, node_idx))
            else:
                # Node without op context infortmation means it is inserted by nnscaler, not convert from original fx graph,
                # for example, multiref node and adapter node, currently for nodes inserted by nnscaler we have the following assumption:
                #     - the fx traced graph shows a context manager's impact to tensors,
                #     - the behavior of an inserted node is determined by tensor properties, like data type and requires grad,
                #     - combine the two points together, it is safe to put the inserted node in the default context.
                # Base on this assumption, when we meet a node without op context infortmation, will force break the current code context scope
                # and emit current node code without context managers.
                #
                # Here is an example about the inserted node code generation, the inserted node is a multiref node of y,
                # and all the inserted nodes will under default context (without context managers):
                #     """
                #     # original code
                #     with torch.no_grad():
                #         y = func1(x)
                #         z = func2(x)
                #
                #     # generated code
                #     with torch.no_grad():
                #         y = func1(x)
                #     y_1, y_2 = nnscaler.runtime.function.multiref(y, 2)
                #     with torch.no_grad():
                #         z = func2(x)
                #     """
                #
                # This way have two risks:
                #     1. the assumption is no longer valid in subsequent development.
                #     2. nodes that originally belonged to the same context need to be executed in a continuous context and cannot be interrupted.
                # Fortunately, these two risks have not yet occurred for the current inserted nodes and supported context managers.
                #
                # Please note that if one entire context scope is split to multiple sub-scope, it may introduce additional overhead.
                # Here is an overhead example about torch.autocast:
                #     """
                #     # original code
                #     with torch.autocast(device_type='cuda', dtype=torch.float32, enabled=True, cache_enabled=True):
                #         y = func1(x, a)
                #         z = func2(x, b)
                #
                #     # generated code
                #     with torch.autocast(device_type='cuda', dtype=torch.float32, enabled=True, cache_enabled=True):
                #         y = func1(x, a)
                #     ...
                #     with torch.autocast(device_type='cuda', dtype=torch.float32, enabled=True, cache_enabled=True):
                #         z = func2(x, b)
                #     """
                # In the original code, x might cast to float32 and used by both func1 and func2,
                # but in generated code, because the scope is interrupted, the two new scopes cannot share the x cast result,
                # then there might have a additional cast x to float32 for func2.
                #
                # For torch.no_grad and torch.inference_mode, the overhead is not significant, so we can ignore it.
                #
                # TODO: all inserted nodes should have its op context field.
                node_codes += insert_codes_under_ctx(current_context_manager_code, current_codes)
                node_codes += emit_node(node, node_idx)
                current_codes = []
        node_codes += insert_codes_under_ctx(current_context_manager_code, current_codes)

        return node_codes

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A113 [violated] The backward replay of a recompute group sees the same input values as its
    #   forward execution.
    # - A313 [violated] The module state a recompute region reads at replay time equals its value at
    #   the original forward.
    # - A513 [violated] Every value read by def recompute is either an explicit checkpoint input or
    #   immutable until backward.
    # - A517 [violated] A recompute run emitted for a device has at least one output
    # - A527 [held] A recompute group whose inputs are all attributes is emitted as a valid
    #   zero-argument checkpoint.
    def _emit_recompute(self, nodes: Tuple[IRCell], inputs: List[IRSubTensor], outputs: List[IRSubTensor],
                        lifecycle: LifeCycle, runtime_devid: int) -> List[str]:
        """
        Emit code to define a Python function for Recomputing and invoke it
        e.g. (the lines are split into `List[str]`)

        ```
        def recompute(tensor_2222):
            tensor_3333 = torch.view(tensor_2222, size=[3,6,9])
            tensor_2222 = None      # no more reference
            return tensor_3333
        # nnscaler.runtime.function.checkpoint marks the replay in backward, where hooks are skipped
        tensor_4444 = nnscaler.runtime.function.checkpoint(recompute, tensor_1111)
        ```

        REMARK:
        -   In the example above, 'tensor_2222' can be released within the RC subgraph, which also means that
            the variable for this tensor can also be released within the enclosing graph, after the 'checkpoint' call.
        -   The generated RC subgraph will have no "free variables".
            All involved tensors that are defined outside of the RC group are made explicit inputs;
            All tensors, that are defined within the RC group and are referenced after RC subgraph ends, are made explicit outputs;
            And if a within-RC-group tensors are not used anymore, it's not returned.

        The fields storing intermediate codes that are populated by this method:
        - NONE

        @return codes List[str]
        """
        assert len(nodes) > 0

        inputs = [t for t in inputs if not t.is_attr()]
        input_names = [self.tensor_name(t) for t in inputs]
        input_names_tuple = ', '.join(input_names)
        output_names = [self.tensor_name(t) for t in outputs]
        output_names_tuple = ', '.join(output_names)

        # 'graph.segment(nodes)' ensures that if a tensor is no longer used (in RC group or in later code),
        # it's not included in 'outputs'.
        # And we will not generate 'return' statement for it, since it will cause the error
        # that the variable is not defined (because it has been 'del'-ed).

        with FunctionBlock('recompute', input_names, False) as fb:
            # The nodes to recompute share the same space of line_ids (or "node ids") with non-recomputable nodes.
            # e.g. those ids in subgraphs are not 0-based, and incremented after the preceding non-rc nodes and so on.
            #
            # So within the recomputing subgraph, tensors can be released if they are no longer used
            # i.e. not returned by the 'def recompute(...)'
            # since 'execplan.graph.segment(nodes)' will make all "free variables" as explicit inputs/outputs
            # to that subgraph.

            # for ncode in ModuleCodeGen._emit_nodes(nodes, lifecycle):
            #     fb.insert_body(ncode)
            fb.insert_body(self._emit_nodes(nodes, lifecycle, runtime_devid))
            fb.insert_body(f'return {output_names_tuple}')
        codes = [''] + fb.code + ['']
        codes.append(
            f'{output_names_tuple} = nnscaler.runtime.function.checkpoint(recompute, {input_names_tuple})'
        )

        return codes

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A275 [held] num_segments only counts segments whose use of the param produces a gradient
    #   (detach / no_grad uses excluded)
    # - A276 [violated] An IR param use counted as gradient-producing is reached by runtime autograd
    #   from the segment outputs
    def _get_param_first_used_pos(self, segment: IRSegment) -> Dict[IRFullTensor, int]:
        """
        Get the first gradient-producing use's node index for each parameter.
        """
        # get all the parameters in the segment
        first_used_pos: Dict[IRFullTensor, int] = {}

        for i, node in enumerate(segment.nodes()):
            # parameters are used as inputs of the node
            for tin in IRSegment.get_objects_from_complex(node.inputs()):
                if (
                    isinstance(tin, IRSubTensor) and tin.is_param()
                    and tin.grad is not None and tin.parent not in first_used_pos
                ):
                    first_used_pos[tin.parent] = i

        return first_used_pos

    def clear(self):
        """
        Clear buffer that used for generating code
        """
        # module init code
        self.model_init_statements: List[str] = list()
        # module forward code
        self.model_methods_bodies: List[List[str]] = list()
        # module member name
        self.symbols = SymbolTable()
        # batch size
        self.batch_size = None
