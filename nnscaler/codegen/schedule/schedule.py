#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from collections import defaultdict
from typing import Any, List, Optional, Tuple, Union, Dict
import copy
import inspect
import logging

from nnscaler.ir.cten import IRCell, IRTensor, IR
from nnscaler.ir.operator import IRDataOperation, IRFwOperation
from nnscaler.ir.tensor import IRSubTensor
from nnscaler.ir.adapter import IRWeightReducer, IRAdapter
from nnscaler.ir.adapter.prim import dynamic_shape_template, is_shape_prim_receiver
from nnscaler.graph.graph import IRSegment
from nnscaler.graph.schedule.schedplan import ScheduleAction

from nnscaler.execplan.execplan import ExecutionPlan, ExeReuseCell, ExecutionPlanType

from nnscaler.codegen.emit import FuncEmission, collect_known_vids, resolve_prim_shape_expr
from nnscaler.codegen.syntax.symtable import SymbolTable
from nnscaler.codegen.lifecycle import LifeCycle
from nnscaler.codegen.syntax.blocks import FunctionBlock, Block
from nnscaler.flags import CompileFlag
from nnscaler.utils import first


_logger = logging.getLogger(__name__)


fsign = '{outputs} = nnscaler.runtime.executor.fexecute({name}, {model}, *{inputs}, requires_grad={req_grad})'
asign = '{outputs} = nnscaler.runtime.executor.aexecute({model}, *{inputs}, requires_grad={req_grad})'
bsign = '{input_grads} = nnscaler.runtime.executor.backward({name}, {input_tensors}, {output_tensors}, {output_grads})'
bi_sign = '{input_grads} = nnscaler.runtime.executor.backward_input({name}, {input_tensors}, {output_tensors}, {output_grads}, {weights})'
bw_sign = 'nnscaler.runtime.executor.backward_weight({name}, {weights})'
bw_fn_name = 'nnscaler.runtime.executor.backward_weight'
ssign = '{inputs} = nnscaler.runtime.executor.sync_tensors({inputs})'


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A371 [violated] In end2end mode, every output_grad passed to executor.backward is None (loss) or
#   assigned earlier in _train_step
class ScheduleCodeGen(FuncEmission):

    def __init__(
        self,
        execplan: ExecutionPlanType,
        runtime_ndevs: Optional[int] = None,
        *,
        scale_ndevs: Optional[int] = None,
    ):
        """
        Create a schedule code generator

        Args:
            execplan (ExecutionPlanType): execution plan.
                When multiple schedulers are enabled, a dict mapping the number of
                micro-batches to its corresponding execution plan is given, and one
                train/infer step function is generated for each of them.
            runtime_ndevs (Optional[int]): the number of devices in runtime
            scale_ndevs (Optional[int]): Deprecated. Use `runtime_ndevs` instead
        """
        self.execplans: Dict[int, ExecutionPlan] = execplan if isinstance(execplan, dict) else {0: execplan}
        if len(self.execplans) == 0:
            raise ValueError("Expected at least one execution plan")
        self.graph = first(self.execplans.values()).graph
        self.devices: Tuple[int] = tuple(sorted(self.graph.device))
        if self.devices != tuple(range(len(self.devices))):
            raise ValueError(f'device must be consecutive')

        if scale_ndevs is not None:
            _logger.warning("scale_ndevs is deprecated, please use runtime_ndevs instead")
            if runtime_ndevs is not None:
                raise ValueError("You cannot use runtime_ndevs and scale_ndevs at the same time")
        self.runtime_ndevs: int = runtime_ndevs or scale_ndevs or len(self.devices)
        # we will scale the graph as data parallelism
        # when we have more devices than the number of devices used in the graph
        # here we don't need to do anything as things are already done in ModuleCodeGen.
        if self.runtime_ndevs % len(self.devices) != 0:
            raise ValueError(f'runtime_ndevs must be a multiple of {len(self.devices)}')
        self.enable_dp = self.runtime_ndevs > len(self.devices)

        # model full code
        self.init_code: List[str] = [
            '\n\n########## Generated Schedule Code ###########',
            'import torch', 'import nnscaler', '']
        # module member name
        self.symbols = SymbolTable()
        # Caches populated by `_compute_adapter_shapes`:
        # id(execplan) -> {(plan_devid, line_idx): [shape_arg_expr, ...]}
        self._adapter_shapes_cache: Dict[int, Dict[Tuple[int, int], List[str]]] = {}
        # id(execplan) -> {(plan_devid, produce_line_idx): ['<var>_shape = <var>.shape', ...]}
        # `produce_line_idx == -1` denotes graph inputs saved at the top of `_train_step`/`_infer_step`.
        self._saved_shapes_cache: Dict[int, Dict[Tuple[int, int], List[str]]] = {}

    def gen(self, device: int, outfile=None, attach=None):
        """
        Generate scheduling code on device
        """
        gencode = copy.copy(self.init_code)
        gencode += ['', '']
        if len(self.execplans) == 1:
            train_step_code, infer_step_code = self._gen(first(self.execplans.values()), device)
            gencode += train_step_code
            gencode += ['']
            gencode += infer_step_code
            gencode += ['']
        else:
            # sort by nmicros so the generated code order is deterministic
            sorted_micros = sorted(self.execplans.keys())
            for micros in sorted_micros:
                train_step_code, infer_step_code = self._gen(self.execplans[micros], device, f'_{micros}')
                gencode += train_step_code
                gencode += infer_step_code
                gencode += ['']

            mapping = ', '.join(f'{n}: _train_step_{n}' for n in sorted_micros)
            gencode += [f'_train_steps = {{{mapping}}}']
            mapping = ', '.join(f'{n}: _infer_step_{n}' for n in sorted_micros)
            gencode += [f'_infer_steps = {{{mapping}}}']
            gencode += ['']

            with FunctionBlock(func_name='_train_step', args=['*args']) as tfb, \
                 FunctionBlock(func_name='_infer_step', args=['*args']) as ifb:
                tfb.insert_body(f'return _train_steps[len(args[1])](*args)')
                ifb.insert_body(f'return _infer_steps[len(args[1])](*args)')

            gencode += tfb.code
            gencode += ['', '']
            gencode += ifb.code

        gencode += ['']

        code = '\n'.join(gencode)
        # write to file
        if outfile:
            with open(outfile, 'a' if attach else 'w') as f:
                f.write(code)
        return code

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A274 [held] Per local segment exactly one backward ExeReuseCell (its last W) runs with
    #   skip_reducer=False, so each param fires num_segments counted hooks per step
    # - A395 [violated] In a pipeline schedule every output grad passed to executor.backward is None
    #   (loss) or produced by a recv adapter earlier in _train_step
    # - A429 [held] A hoisted adapter reads only outputs of the pending W node (the I input grads);
    #   recv-only adapters (empty inputs) also pass _depends_totally_on and are hoisted
    # - A430 [held] Hoisting keeps the relative order of all adapters (it only moves a prefix of the
    #   adapters after W ahead of W), so p2p message matching between ranks is unchanged
    def _gen(self, execplan: ExecutionPlan, device: int, fn_name_suffix="") -> Tuple[List[str], List[str]]:
        """
        Generate scheduling code on device
        """
        gencode = []
        device_map = device % len(self.devices)
        device_nodes = execplan.seq(device_map)
        # We will manually set the `skip_reducer` flag and `skip_zero_grad`
        # when we use scheduler (i.e. pipeline parallelism)
        # Otherwise, the caller of `_train_step` will set these flags to support gradient accumulation
        use_scheduler = execplan.graph.sched is not None

        assert all(not isinstance(n, IRFwOperation) for n in device_nodes), \
                "Expected all forward operators have been grouped into IRSegment"
        self._validate_events(execplan, device_nodes)

        lifetime = LifeCycle(device_nodes, [], execplan.outputs())

        args = ['model'] + [self.tensor_name(t) for t in execplan.graph.inputs()]

        last_stream = None
        buffered_codes = []

        def to_tensor_names(val) -> str:
            """
            Return the tensor names in a complex data type.
            Currently support complex data type of Dict, List, Tuple
            """
            objs = IR.get_objects(val)
            return self.tuple_name([obj for obj in objs if isinstance(obj, IRTensor)])

        def _get_codes_with_stream_context(codes: List[str], stream: Optional[str]) -> List[str]:
            if stream is None:
                return codes + ['']
            else:
                with Block(f'with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream({repr(stream)})):' ) as stream_block:
                    stream_block.insert_body(codes)
                return stream_block.code + ['']

        def _append_code(fb: FunctionBlock, code: Union[List[str], str], stream: Optional[str] = None, force_flush=False):
            codes = code if isinstance(code, list) else [code]

            nonlocal last_stream, buffered_codes

            if last_stream == stream:
                buffered_codes.extend(codes)
            else:
                if buffered_codes:
                    fb.insert_body(_get_codes_with_stream_context(buffered_codes, last_stream))

                last_stream = stream
                buffered_codes.clear()
                buffered_codes.extend(codes)

            if force_flush:
                if buffered_codes:
                    fb.insert_body(_get_codes_with_stream_context(buffered_codes, last_stream))
                buffered_codes.clear()
                last_stream = None

        def _split_backward_codes(codes: List[str]) -> Tuple[List[str], List[str]]:
            """
            Split backward codes into two parts: backward_input and backward_weight
            """
            idx_weight = 0
            for idx, code in enumerate(codes):
                if code.strip().startswith(bw_fn_name):
                    idx_weight = idx
                    break
            else:
                raise RuntimeError(f"Expected backward_weight call in backward segment when using FBW schedule")
            return codes[:idx_weight], codes[idx_weight:]

        with FunctionBlock(func_name='_train_step' + fn_name_suffix,
                           args=args) as fb:
            _append_code(fb, '_ = None')

            if use_scheduler:
                _append_code(fb, 'nnscaler.flags.RuntimeFlag.skip_zero_grad = False')
            _append_code(
                fb,
                self._emit_stream_context(execplan.zero_grad_stream_context, ['model.zero_grad()']),
                execplan.zero_grad_stream_context.stream
                    if execplan.zero_grad_stream_context else None
            )

            # body code
            if len(device_nodes) == 0:
                _append_code(fb, 'pass')
            else:
                def _is_backward_segment(node: IRCell) -> bool:
                    node = node.cell if isinstance(node, ExeReuseCell) else node
                    return isinstance(node, IRSegment) and not node.isfw()

                def _is_adapter(node: IRCell) -> bool:
                    node = node.cell if isinstance(node, ExeReuseCell) else node
                    return isinstance(node, IRAdapter)

                def _depends_totally_on(adapter: IRAdapter, node: IRCell) -> bool:
                    """
                    Check if the adapter depends on the node
                    """
                    node_outputs = set(node.outputs())
                    adapter_inputs = set(adapter.inputs())
                    return adapter_inputs.issubset(node_outputs)

                # collect backward segments that needs to reduce gradients
                # which are the last backward segments of every stage.
                # (Every segment will be used multiple times via `ExeReuseCell`)
                last_backward_node_oids = []
                if use_scheduler:
                    # Key: segment id
                    # Value: the last backward ExeReuseCell of the segment
                    last_backwards = {}
                    for node in device_nodes[::-1]:
                        if not _is_backward_segment(node):
                            continue
                        assert isinstance(node, ExeReuseCell), 'Expected ExeReuseCell for backward segment when using scheduler'
                        if node.cell.cid not in last_backwards:
                            last_backwards[node.cell.cid] = node
                    last_backward_node_oids = [id(node) for node in last_backwards.values()]

                def _append_skip_flag(node: IRCell):
                    # when use scheduler, skip reducer if it is not the last backward of same segments
                    if use_scheduler and _is_backward_segment(node):
                        _append_code(fb,
                            f'nnscaler.flags.RuntimeFlag.skip_reducer = '
                            f'{id(node) not in last_backward_node_oids !r}'
                        )

                pending_weight_node = None
                pending_weight_codes = []
                pending_weight_release_codes = []

                # Adapters are moved ahead of a pending W only for asynchronous communication,
                # where the issued transfer can overlap the weight backward.
                allow_adapter_before_weight = CompileFlag.async_comm

                def _adapter_syncs_with_weight(adapter: IRCell, weight_node: IRCell) -> bool:
                    """Whether `adapter` must stay after `weight_node`.

                    Stream waits are not checked here: an adapter only needs the I outputs,
                    and the stream ordering it gives later nodes is restored after W
                    (see `_flush_pending_weight`).
                    Events cannot be restored that way, because an event's coverage is fixed
                    when it is recorded: an adapter that waits on an event W records, or that
                    records an event itself, keeps its place.
                    """
                    actx = self._get_node_stream_context(execplan, adapter)
                    wctx = self._get_node_stream_context(execplan, weight_node)
                    if not actx:
                        return False
                    if actx.wait_events and wctx and wctx.record_events:
                        if set(actx.wait_events) & set(wctx.record_events):
                            return True
                    if actx.record_events:
                        return True
                    # Hoisting is safe only because `_flush_pending_weight` makes the adapter's
                    # stream wait on W's stream again after W.
                    # That wait needs a handle to W's stream, which exists only for a named stream.
                    # When W runs on the ambient stream and the adapter on a named stream there is none,
                    # so the adapter keeps its place.
                    # Nothing is lost: `wait_streams` cannot name the ambient stream, so such a schedule
                    # already races where the adapter reads data produced on the ambient stream.
                    # The other combinations need no handle: an adapter on W's stream follows W anyway,
                    # and an adapter on the ambient stream next to a named W waits via `get_stream`.
                    wstream = wctx.stream if wctx else None
                    return wstream is None and actx.stream is not None

                # Streams of the adapters emitted ahead of the pending W.
                hoisted_streams = []

                def _flush_pending_weight():
                    nonlocal pending_weight_node
                    if pending_weight_node is None:
                        return
                    _append_skip_flag(pending_weight_node)
                    wstream = self._get_node_stream(execplan, pending_weight_node)
                    _append_code(fb, pending_weight_codes, wstream)
                    # A hoisted adapter waited on W's stream before W was enqueued.
                    # Nodes that follow it on the same stream, or that wait on that stream,
                    # inherit that ordering in the original plan, so re-wait on W's stream
                    # here to keep them after W.
                    # `_adapter_syncs_with_weight` keeps adapters off other streams when W
                    # runs on the ambient stream, so `wstream` is named whenever this emits.
                    for stream in dict.fromkeys(hoisted_streams):
                        if stream != wstream:
                            _append_code(
                                fb,
                                'torch.cuda.current_stream().wait_stream('
                                f'nnscaler.runtime.device.DeviceGroup().get_stream({wstream!r}))',
                                stream,
                            )
                    hoisted_streams.clear()
                    if pending_weight_release_codes:
                        _append_code(fb, pending_weight_release_codes)
                    pending_weight_node = None
                    pending_weight_codes.clear()
                    # release code will be deferred.
                    pending_weight_release_codes.clear()

                adapter_shapes, saved_shapes = self._compute_adapter_shapes(execplan)
                if init_saves := saved_shapes.get((device_map, -1)):
                    _append_code(fb, init_saves)
                for line, node in enumerate(device_nodes):
                    codes = self.emit_node(execplan, node, extra_shape_args=adapter_shapes.get((device_map, line)))
                    save_codes = saved_shapes.get((device_map, line), [])
                    tensors = lifetime.release_tensors_after_line(line)
                    release_codes = (
                        [self.emit_release(tensors)]
                        if tensors
                        else []
                    )
                    tensors = lifetime.release_storage_after_line(line)
                    if tensors:
                        release_codes.append(self.emit_release_storage(tensors))
                    # Convert X -> W -> Adapter -> X
                    # To X -> Adapter -> W -> X
                    # This reordering ensures that communication adapters can start
                    # before the weight backward computation, allowing for better
                    # overlap of asynchronous communication and computation.
                    if (
                        use_scheduler
                        and _is_backward_segment(node)
                        and isinstance(node, ExeReuseCell)
                        and node.action == ScheduleAction.BACKWARD
                        and CompileFlag.use_fbw
                    ):
                        # old-fashioned backward handling
                        # when use_fbw is enabled, but no I/W action is specified.
                        _flush_pending_weight()
                        pending_weight_node = node
                        codes_input, codes_weight = _split_backward_codes(codes)
                        pending_weight_codes.extend(codes_weight)
                        pending_weight_release_codes.extend(release_codes)
                        release_codes = []
                        _append_code(fb, codes_input + save_codes, self._get_node_stream(execplan, node))
                    elif (
                        use_scheduler
                        and _is_backward_segment(node)
                        and isinstance(node, ExeReuseCell)
                        and node.action == ScheduleAction.BACKWARD_WEIGHT
                    ):
                        # Let following communication adapters start before W so
                        # asynchronous communication can overlap weight backward.
                        # Releases from W and moved adapters are also deferred so
                        # W post-hooks can still access all of their inputs.
                        _flush_pending_weight()
                        pending_weight_node = node
                        pending_weight_codes.extend(codes)
                        pending_weight_release_codes.extend(release_codes)
                        release_codes = []
                    else:
                        if save_codes:
                            codes = codes + save_codes
                        if pending_weight_node is not None:
                            # Standard pipeline adapters only consume gradients produced by I
                            # and do not require W to finish. Events can still encode a
                            # W-to-adapter dependency, and `_validate_events` checks the
                            # original order, so such adapter runs keep their place.
                            if (
                                allow_adapter_before_weight
                                and _is_adapter(node)
                                and _depends_totally_on(node, pending_weight_node)
                                and not _adapter_syncs_with_weight(node, pending_weight_node)
                            ):
                                # if the next node is an adapter that depends on the last backward,
                                # we need to emit the adapter before the last backward_weight codes
                                # TODO: `_depends_totally_on` looks unnecessary,
                                # we should remove it and always emit adapters before the last backward_weight codes.
                                # All adapters that follow a backward segment should depend on
                                # the outputs of the previous backward/forward segments.
                                # So all adapters should be emitted before the last backward_weight codes.
                                _append_skip_flag(node) # should no-op for adapters.
                                hoisted_streams.append(self._get_node_stream(execplan, node))
                                _append_code(fb, codes, hoisted_streams[-1])
                                pending_weight_release_codes.extend(release_codes)
                                release_codes = []
                            else:
                                # W is emitted here and nothing is pending afterwards,
                                # so the nodes after this one keep their original order.
                                # Only the adapters before the first one that must stay are hoisted.
                                _flush_pending_weight()
                                _append_skip_flag(node)
                                _append_code(fb, codes, self._get_node_stream(execplan, node))
                        else:
                            _append_skip_flag(node)
                            _append_code(fb, codes, self._get_node_stream(execplan, node))

                    # release
                    if release_codes:
                        _append_code(fb, release_codes)

                _flush_pending_weight()

            # return code
            if CompileFlag.async_comm:
                _append_code(fb, 'nnscaler.runtime.executor.AsyncCommHandler().drain_sends()')
                _append_code(fb, ssign.format(inputs=to_tensor_names(execplan.outputs())))
            outputs = self.return_name_complex(execplan.outputs())
            code = f'return {outputs}'
            _append_code(fb, code, force_flush=True)

        gencode += fb.code

        train_step_codes = gencode[:]

        last_stream = None
        buffered_codes.clear()
        gencode.clear()
        # infer code
        if not any(not node.isfw() for node in device_nodes):
            gencode += [f'_infer_step{fn_name_suffix} = _train_step{fn_name_suffix}']
        else:
            with FunctionBlock(func_name='_infer_step' + fn_name_suffix, args=args) as fb:
                _append_code(fb, '_ = None')
                # body code
                if len(device_nodes) == 0:
                    _append_code(fb, 'pass')
                adapter_shapes, saved_shapes = self._compute_adapter_shapes(execplan)
                if init_saves := saved_shapes.get((device_map, -1)):
                    _append_code(fb, init_saves)
                for line, node in enumerate(device_nodes):
                    if not node.isfw(): continue  # skip backward segments and adapters
                    # execute
                    codes = self.emit_node(
                        execplan, node, force_no_grad=True,
                        extra_shape_args=adapter_shapes.get((device_map, line)),
                    )
                    _append_code(fb, codes, self._get_node_stream(execplan, node))
                    # release
                    if save_codes := saved_shapes.get((device_map, line)):
                        _append_code(fb, save_codes)
                    tensors = lifetime.release_tensors_after_line(line)
                    tensors = [t for t in tensors if isinstance(t, IRTensor) and not t.is_grad()]
                    if len(tensors) > 0 : # not necessarily to have one after each line
                        _append_code(fb, self.emit_release(tensors))
                # return code
                if CompileFlag.async_comm:
                    _append_code(fb, 'nnscaler.runtime.executor.AsyncCommHandler().drain_sends()')
                    _append_code(fb, ssign.format(inputs=to_tensor_names(execplan.outputs())))
                outputs = self.return_name_complex(execplan.outputs())
                code = f'return {outputs}'
                _append_code(fb, code, force_flush=True)
            gencode += fb.code

        infer_step_codes = gencode[:]

        return train_step_codes, infer_step_codes

    def _get_node_stream_context(self, execplan: ExecutionPlan, node: IRCell):
        unwrap_node = node.cell if isinstance(node, ExeReuseCell) else node
        stream_context = node.get_op_context('stream_context')

        if not stream_context and isinstance(node, ExeReuseCell):
            stream_context = node.cell.get_op_context('stream_context')

        if not stream_context and isinstance(unwrap_node, IRWeightReducer):
            stream_context = execplan.weight_reducer_stream_context

        return stream_context

    def _get_node_stream(self, execplan: ExecutionPlan, node: IRCell) -> Optional[str]:
        stream_context = self._get_node_stream_context(execplan, node)
        if stream_context:
            return stream_context.stream
        else:
            return None

    def _emit_stream_context(self, stream_context, codes: List[str]) -> List[str]:
        wait_stream_codes = []
        if stream_context and stream_context.wait_streams:
            for wait_stream in stream_context.wait_streams:
                wait_stream_codes.append(f'torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream({repr(wait_stream)}))')

        wait_event_codes = []
        if stream_context and stream_context.wait_events:
            for wait_event in stream_context.wait_events:
                wait_event_codes.append(f'nnscaler.runtime.device.DeviceGroup().get_event({repr(wait_event)}).wait()')

        record_event_codes = []
        if stream_context and stream_context.record_events:
            for record_event in stream_context.record_events:
                record_event_codes.append(f'nnscaler.runtime.device.DeviceGroup().get_event({repr(record_event)}).record()')

        return wait_stream_codes + wait_event_codes + codes + record_event_codes

    def _validate_events(self, execplan: ExecutionPlan, nodes):
        """
        Validate that all events waited by nodes are recorded by some previous nodes in the graph
        """
        events = set()
        for node in nodes:
            stream_context = self._get_node_stream_context(execplan, node)
            if stream_context:
                if stream_context.wait_events:
                    for wait_event in stream_context.wait_events:
                        if wait_event not in events:
                            raise ValueError(f'Event `{wait_event}` is waited but has not been recorded')
                if stream_context.record_events:
                    for record_event in stream_context.record_events:
                        events.add(record_event)

    def _emit_segment_hook_code(
            self, hook, hook_meta,
            inputs_str: str,
            is_pre: bool,
            outputs_str: str = None
        ) -> List[str]:
        """Generate hook call code for a segment.

        Args:
            hook: The hook function.
            hook_meta: Meta data passed to the hook.
            inputs_str: Tuple string of segment inputs.
            is_pre: True for pre-hook, False for post-hook.
            outputs_str: Tuple string of segment outputs (for post-hook).

        Returns:
            List[str]: lines of hook call code.
        """
        module_path = inspect.getmodule(hook).__name__
        fsig = f'{module_path}.{hook.__name__}'
        kwargs = '{}' # always pass empty kwargs for now, can be extended in the future if needed
        # Segment hooks go through call_hook like operator hooks.
        if is_pre:
            return [f'nnscaler.runtime.function.call_hook({fsig}, model, {repr(hook_meta)}, {inputs_str}, {kwargs})']
        else:
            return [
                f'nnscaler.runtime.function.call_hook({fsig}, model, {repr(hook_meta)}, {inputs_str}, {kwargs}, {outputs_str})'
            ]

    def emit_detach(self, tensor: IRTensor) -> str:
        """
        Emit detach code
        """
        return f'{self.tensor_name(tensor)} = {self.tensor_name(tensor)}.detach()'

    def _compute_adapter_shapes(
        self,
        execplan: ExecutionPlan,
    ) -> Tuple[Dict[Tuple[int, int], List[str]], Dict[Tuple[int, int], List[str]]]:
        """Resolve dynamic `SHAPE_COMM_PRIMS` shape arguments symmetrically across all ranks.

        Returns `(adapter_shapes, saved_shapes)` where `saved_shapes[(devid, line)]` lists
        `<var>_shape = <var>.shape` statements emitted right after `<var>` is produced
        (`line == -1` for graph inputs) for tensors whose shape is needed by a later dynamic adapter.
        """
        cache_key = id(execplan)
        if cache_key in self._adapter_shapes_cache:
            return self._adapter_shapes_cache[cache_key], self._saved_shapes_cache[cache_key]

        has_dynamic = any(
            isinstance((u := n.cell if isinstance(n, ExeReuseCell) else n), IRAdapter)
            and not u.is_custom_autograd
            and any(dynamic_shape_template(p) is not None for p in u.prims)
            for d in self.devices
            for n in execplan.seq(d)
        )
        if not has_dynamic:
            self._adapter_shapes_cache[cache_key] = {}
            self._saved_shapes_cache[cache_key] = {}
            return {}, {}

        # prim receiver expressions keyed by (adapter_cid, micro_idx, prim_oid) and receiver devid
        # (adapter_cid, micro_idx, prim_oid) -> {receiver_devid: (resolved_shape_expr_or_None, used_shape_vars)}
        receiver_exprs: Dict[Tuple[int, int, int], Dict[int, Tuple[Optional[str], List[str]]]] = defaultdict(dict)
        # adapter callsites keyed by (plan_devid, line_idx) with details of the prims of an adapter involved
        # (plan_devid, line_idx) -> [(prim_key, is_receiver, fallback_shape_template), ...]
        callsites: Dict[Tuple[int, int], List[Tuple[Tuple[int, int, int], bool, Tuple[Optional[int], ...]]]] = defaultdict(list)
        # plan_devid -> {shape_var_name: (shape_rhs_expr, produce_line_idx)}
        shape_var_origin: Dict[int, Dict[str, Tuple[str, int]]] = defaultdict(dict)

        for devid in self.devices:
            graph_vids: Dict[int, str] = {}
            graph_vid_to_svar: Dict[int, str] = {}
            micro_vids: Dict[int, Dict[int, str]] = defaultdict(dict)
            micro_vid_to_svar: Dict[int, Dict[int, str]] = defaultdict(dict)

            def _record(obj: Any, line_idx: int, target_vids: Dict[int, str], target_svars: Dict[int, str]) -> None:
                new_shapes: Dict[str, str] = {}
                collect_known_vids(self.tensor_name(obj), obj, target_vids, new_shapes, target_svars)
                for svar, rhs in new_shapes.items():
                    shape_var_origin[devid].setdefault(svar, (rhs, line_idx))

            for t in execplan.graph.inputs():
                _record(t, -1, graph_vids, graph_vid_to_svar)

            for line, node in enumerate(execplan.seq(devid)):
                mid = node.micro_idx if isinstance(node, ExeReuseCell) else 0
                unwrap = node.cell if isinstance(node, ExeReuseCell) else node
                if isinstance(unwrap, IRAdapter) and not unwrap.is_custom_autograd:
                    dyn_prims = [
                        (p, tmpl) for p in unwrap.prims
                        if (tmpl := dynamic_shape_template(p)) is not None
                    ]
                    if dyn_prims:
                        known_vids = {**graph_vids, **micro_vids[mid]}
                        vid_to_svar = {**graph_vid_to_svar, **micro_vid_to_svar[mid]}
                        for prim, tmpl in dyn_prims:
                            key = (unwrap.cid, mid, prim.oid)
                            is_recv = is_shape_prim_receiver(prim, devid)
                            if is_recv:
                                used_vids: set = set()
                                expr = resolve_prim_shape_expr(prim, known_vids, used_vids)
                                # exclude value IDs from IRObject
                                used_svars = [vid_to_svar[v] for v in used_vids if v in vid_to_svar]
                                receiver_exprs[key][devid] = (expr, used_svars)
                            callsites[(devid, line)].append((key, is_recv, tmpl))
                # `BACKWARD_WEIGHT` binds no variables; its `outputs()` are already-produced `input_grads`.
                # TODO: this is an inconsistency that may need polishing in future:
                # BACKWARD_WEIGHT nodes do not produce outputs in code
                # but their `outputs()` still return the `input_grads` IR objects
                if not (isinstance(node, ExeReuseCell) and node.action == ScheduleAction.BACKWARD_WEIGHT):
                    for out in node.outputs():
                        _record(out, line, micro_vids[mid], micro_vid_to_svar[mid])

        resolved: Dict[Tuple[int, int], List[str]] = {}
        saved_shapes: Dict[Tuple[int, int], List[str]] = defaultdict(list)
        for (devid, line), entries in callsites.items():
            args: List[str] = []
            # entries: list of prim details in the form of (key, is_recv, tmpl) of an adapter
            for key, is_recv, tmpl in entries:
                recv_map = receiver_exprs.get(key)
                if recv_map and all(expr is not None for expr, _ in recv_map.values()):
                    if is_recv:
                        expr, used_svars = recv_map[devid]
                        args.append(expr)
                        for svar in used_svars:
                            if svar in shape_var_origin[devid]:
                                rhs, prod_line = shape_var_origin[devid].pop(svar)
                                saved_shapes[(devid, prod_line)].append(f'{svar} = {rhs}')
                    else:
                        args.append('()')
                else:
                    args.append(repr(tmpl))
            resolved[(devid, line)] = args

        self._adapter_shapes_cache[cache_key] = resolved
        self._saved_shapes_cache[cache_key] = dict(saved_shapes)
        return resolved, self._saved_shapes_cache[cache_key]

    def emit_node(
        self,
        execplan: ExecutionPlan,
        node: IRCell,
        force_no_grad: bool = False,
        extra_shape_args: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Emit node / subgraph code
        """
        node_inputs, node_outputs = node.inputs(), node.outputs()
        # the real inputs in gencode
        gen_inputs = node_inputs
        req_grad = any(t.requires_grad for t in node.outputs() if isinstance(t, IRTensor))
        req_grad = False if force_no_grad else req_grad

        # handle for forward
        inputs = self.tuple_name(node_inputs, skip_attr=True, prefix_attr='model.')
        outputs = self.return_name(node_outputs, skip_attr=True, prefix_attr='model.')

        unwrap_node = node.cell if isinstance(node, ExeReuseCell) else node
        name = self.node_name(unwrap_node)
        stream_context = self._get_node_stream_context(execplan, node)

        if isinstance(unwrap_node, IRSegment):
            # segment hooks
            pre_hook, post_hook, hook_meta = unwrap_node.pre_hook, unwrap_node.post_hook, unwrap_node.hook_meta
            # emit forward segment
            if node.isfw():
                codes = [fsign.format(
                    outputs = outputs,
                    name = f"'{name}'",
                    model = f'model.{name}',
                    inputs = inputs,
                    req_grad = req_grad
                )]
                if pre_hook:
                    codes = self._emit_segment_hook_code(pre_hook, hook_meta, inputs, is_pre=True) + codes
                if post_hook:
                    codes = codes + self._emit_segment_hook_code(
                        post_hook, hook_meta, inputs, is_pre=False,
                        outputs_str=outputs if len(node_outputs) <= 1 else f'({outputs})'
                    )
            else:
                # node is IRSegment in non-pipeline mode
                # so node.action is undefined, and we need to manually set it to BACKWARD
                action = (
                    node.action
                    if isinstance(node, ExeReuseCell)
                    else ScheduleAction.BACKWARD
                )

                # get gradient computation arguments
                input_tensors, output_tensors, output_grads, input_grads = \
                        self.get_backward_callsite_io_tensors(node)
                # special handle for loss
                for idx, tensor in enumerate(output_grads):
                    if isinstance(tensor, IRSubTensor) and tensor.is_loss():
                        output_grads[idx] = None

                input_grads_str = self.return_name(input_grads)
                input_tensors_str = self.tuple_name(input_tensors, skip_attr=True, prefix_attr='model.')
                output_tensors_str = self.tuple_name(output_tensors, skip_attr=True, prefix_attr='model.')
                output_grads_str = self.tuple_name(output_grads, skip_attr=True, prefix_attr='model.')
                segment_name = f"'{self.node_name(unwrap_node.mirror)}'"

                b_code = bsign.format(
                    name = segment_name,
                    input_grads = input_grads_str,
                    input_tensors = input_tensors_str,
                    output_tensors = output_tensors_str,
                    output_grads = output_grads_str
                )
                bi_code = bi_sign.format(
                    input_grads = input_grads_str,
                    name = segment_name,
                    input_tensors = input_tensors_str,
                    output_tensors = output_tensors_str,
                    output_grads = output_grads_str,
                    weights = 'model.parameters()'
                )
                bw_code = bw_sign.format(
                    name=segment_name,
                    weights='model.parameters()',
                )

                if action == ScheduleAction.BACKWARD_WEIGHT:
                    gen_inputs = (
                        (input_tensors, output_tensors, output_grads, input_grads)
                        if post_hook else ()
                    )
                    codes = [bw_code]
                else:
                    gen_inputs = (input_tensors, output_tensors, output_grads)
                    if action == ScheduleAction.BACKWARD:
                        if CompileFlag.use_fbw:
                            codes = [bi_code, bw_code]
                        else:
                            codes = [b_code]
                    else:
                        assert action == ScheduleAction.BACKWARD_INPUT, "Unexpected action type"
                        codes = [bi_code]

                bwd_input_str = f'({input_tensors_str}, {output_tensors_str}, {output_grads_str})'
                bwd_output_str = input_grads_str if len(input_grads) <= 1 else f'({input_grads_str})'
                if pre_hook and action != ScheduleAction.BACKWARD_WEIGHT:
                    codes = self._emit_segment_hook_code(pre_hook, hook_meta, bwd_input_str, is_pre=True) + codes
                if post_hook and action != ScheduleAction.BACKWARD_INPUT:
                    codes = codes + self._emit_segment_hook_code(post_hook, hook_meta, bwd_input_str, is_pre=False, outputs_str=bwd_output_str)

                """
                In the end2end mode, although the graph's output may contain tensors that requires grad,
                like the loss tensor, the backward pass has been done by the nnscaler runtime by calling
                `nnscaler.runtime.executor.backward` in the generated code. In other words, the returned
                loss cannot be used by `loss.backward()`.
                In pipeline parallelism, loss tensors of micro-batches are generated at the last stage and
                transferred to remaining stages at the end for `_train_step` function. We add the detach
                operation here so that the backward graph's tensors can be deallocated right after the
                backward pass.
                """
                # We don't need to do this in W backward pass,
                # because the `.detach()` operation has already been handled in B or I backward pass.
                if action in (ScheduleAction.BACKWARD, ScheduleAction.BACKWARD_INPUT):
                    plan_outputs = IRCell.get_objects_from_complex(execplan.outputs())
                    for tensor in output_tensors:
                        if not isinstance(tensor, IRTensor):
                            continue
                        if tensor in plan_outputs:
                            codes.append(self.emit_detach(tensor))

        elif isinstance(unwrap_node, IRDataOperation):
            codes = [f'{outputs} = {unwrap_node.signature}(*{inputs})']

        elif isinstance(unwrap_node, IRAdapter):
            adapter_inputs = (
                # -1 to remove the trailing `)`
                f"{inputs[:-1]}{', '.join(extra_shape_args)}, )"
                if extra_shape_args else inputs
            )
            codes = [asign.format(
                outputs = outputs,
                model = f'model.{name}',
                inputs = adapter_inputs,
                req_grad = req_grad
            )]

        elif isinstance(unwrap_node, IRWeightReducer):
            codes = [asign.format(
                outputs = outputs,
                model=f'model.{name}',
                inputs='()',
                req_grad=req_grad
            )]

        else:
            raise RuntimeError(f"Unspported node type: {type(unwrap_node)}")

        if stream_context and stream_context.stream:
            # register all input tensors to the current stream
            # to avoid cross-stream premature deallocation issue
            # see `Tensor.record_stream` in PyTorch for more details

            # NOTE: The dataloader output is not considered here. Two reasons:
            # 1) Dataloader output is wrapped in an IRObject, and internal IRTensors cannot be accessed here easily.
            # 2) Dataloader output is used as input of the first forward segment immediately after data loading
            # 3) Dataloader output is never del'ed. (its lifetime is not managed here due to #1)
            input_tensor_name = [
                self.tensor_name(t) for t in IR.get_objects(gen_inputs)
                if isinstance(t, IRTensor) and not t.is_attr()
            ]
            record_stream_codes = []
            for t in input_tensor_name:
                record_stream_codes.append(f'{t}.record_stream(torch.cuda.current_stream())')

            codes = record_stream_codes + codes

        if CompileFlag.line_timer:
            type_str = type(unwrap_node).__name__
            codes = [f'nnscaler.runtime.function.print_time({repr(type_str)})'] + codes

        return self._emit_stream_context(stream_context, codes)
