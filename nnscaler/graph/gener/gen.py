#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from typing import Dict, List, Optional, Tuple, Callable, Set
import numpy as np
import itertools
import logging
import copy

from nnscaler.graph.function.anchor import IRGraphAnchor
from nnscaler.graph.gener.concurrent import ConcurrentGener
import nnscaler.graph.gener.utils as utils
from nnscaler.graph.graph import IRGraph
from nnscaler.graph.segment import IRSegment, CellPosition
from nnscaler.graph.function.pyfunc import IRPyFunc

from nnscaler.ir.cten import IRCell, IRObject, IR
from nnscaler.ir.tensor import IRFullTensor, IRSubTensor, ValueMap
from nnscaler.ir.operator import IRFwOperation, IRDataOperation

from nnscaler.ir.adapter import IRAdapter, IRWeightReducer
from nnscaler.ir.adapter.prim import IRAdapterPrim, ObjectMovePrim
from nnscaler.graph.function.function import Accum, Cat, MultiRef
from nnscaler.flags import CompileFlag


DeviceID = int

_logger = logging.getLogger(__name__)


def create_dummy(segment: IRSegment, inputs: bool = True, outputs: bool = True):
    """
    Create dummy operators segment inputs and outputs.

    @param segment IRSegment: the target segment
    @param inputs bool: True for creating dummy operators to produce segement's inputs
    @param outputs bool: True for creating dummpy operators to consume segment's outputs

    @return nodes List[IRCell]: the generated operation
    """
    # devices = segment.device
    input_producers: Dict[IRFullTensor, List[IRCell]] = {}
    output_consumers: Dict[IRFullTensor, List[IRCell]] = {}
    devices = segment.device
    # create inputs
    if inputs:
        input_objects = IRGraph.get_objects_from_complex(segment.inputs())
        for tensor in input_objects:
            fwop = utils.DummyInputOuput(tensor, devices, is_output=True, name=f'segment{segment.cid}_input')
            if isinstance(tensor, IRSubTensor):
                assert tensor.valmap == (0, 1), f"valmap != (0, 1):\n{segment.extra_repr()}"
                if tensor.grad is not None:
                    fwop.output(0).grad = tensor.parent.grad.select(tensor.indmap, (0, 1))
                    fwop.output(0).grad.cell = fwop
            input_producers.setdefault(tensor.parent, []).append(fwop)
    # create outputs
    if outputs:
        output_objects = IRGraph.get_objects_from_complex(segment.outputs())
        for tensor in output_objects:
            fwop = utils.DummyInputOuput(tensor, devices, is_input=True, name=f'segment{segment.cid}_output')
            if isinstance(tensor, IRSubTensor):
                assert tensor.valmap == (0, 1), f"valmap != (0, 1):\n{segment.extra_repr()}"
                if tensor.grad is not None:
                    fwop.input(0).grad = tensor.parent.grad.select(tensor.indmap, (0, 1))
                    fwop.input(0).grad.cell = fwop
            output_consumers.setdefault(tensor.parent, []).append(fwop)
    return input_producers, output_consumers


def expand_devices(tensors: List[Optional[IRSubTensor]],
                   producer: bool = False, consumer: bool = False) -> List[IRSubTensor]:
    """
    Scatter a tensor if it is on multiple devices. It produces a tensor list where
    each tensor is attached to one device, with tensor itself is replicated.

    @param tensors List[IRSubTensor]: each tensor can be on multiple devices.
    @param producer bool: if the tensor is producer role
    @param consumer bool: if the tensor is consumer role

    @return dtensors List[IRSubTensor]: each tensor is on one device
    """
    dtensors: Dict[int, List[IRSubTensor]] = {}
    for tensor in tensors:
        if tensor is None: continue
        assert len(tensor.device) > 0, f"find the tensor {tensor} is not assigned by devices"
        for devid in tensor.device:
            if tensor in dtensors.setdefault(devid, []):
                continue
            if producer:
                fwop = utils.DummyInputOuput(tensor, devid, is_output=True, name=tensor.cell.name)
                dtensors[devid].append(fwop.output(0))
            elif consumer:
                fwop = utils.DummyInputOuput(tensor, devid, is_input=True, name=tensor.cell.name)
                dtensors[devid].append(fwop.input(0))
            else:
                raise ValueError("At least one of producer or consumer")
    all_tensors = []
    for device_tensors in dtensors.values():
        all_tensors += device_tensors
    return all_tensors


class IRAdapterGener:

    @staticmethod
    def gen(graph: IRGraph, cost_fn: Optional[Callable] = None) -> IRGraph:
        """
        Generate tensor adapter for both activations and weights
        Note weight reducers are always append to the last.

        Args:
            graph (IRGraph): the graph without adapter
            cost_fn Optional[Callable]: takes an IRAdapterPrim and outputs a cost in float.
            default to be None, which means communication volume is used as cost.

        Returns:
            graph (IRGraph): the graph with adapter inserted
        """
        # reorder producer and consumer ordering
        graph._reorder_producer_consumer()
        _logger.info("finish reordering producer and consumer")
        # remove anchor node
        graph = IRAdapterGener.remove_anchor(graph)
        _logger.info("finish removing anchor nodes")
        # rows reordered by a sequence-partitioned wrap_maybe_shuffle must be restored before the output
        IRAdapterGener.check_zigzag_order(graph)
        # automatic replicate pyfunc
        graph = IRAdapterGener.auto_pyfunc(graph)
        _logger.info("finish replacing auto pyfunc")
        # automatic transform multiref
        graph = IRAdapterGener.autoref(graph)
        _logger.info("finish transforming multiref nodes")
        # shape reads of partitioned tensors read the local shard instead of gathering the tensor
        graph = IRAdapterGener.local_shape_reads(graph)
        # generate adapters for activation
        graph = IRAdapterGener.gen_activation(graph, cost_fn=cost_fn)
        # generate weight reducer
        graph = IRAdapterGener.gen_weight(graph)
        # fuse consecutive non-differentiable adapters into one
        # graph = IRAdapterGener.fusion(graph)
        # print(graph.extra_repr())
        return graph


    @staticmethod
    def remove_anchor(graph: IRSegment):
        for anchor in graph.nodes():
            if isinstance(anchor, IRGraphAnchor):
                graph.remove(anchor)
                if anchor.mirror is not None:
                    graph.mirror.remove(anchor.mirror)
            elif isinstance(anchor, IRSegment):
                IRAdapterGener.remove_anchor(anchor)
        return graph

    @staticmethod
    def check_zigzag_order(graph: IRGraph):
        """Reject plans where rows reordered by wrap_maybe_shuffle are observed in the wrong order.

        When wrap_maybe_shuffle is partitioned along the sequence dimension, each device keeps the
        zigzag chunks of the sequence, so the concatenation of the shards (in device order) is a
        row permutation of the tensor. Its annotation (`l h -> l h`) and the single-device program
        (where the shuffle returns its input) keep the original order. Row-wise operators and
        adapters carry the permutation along consistently, and wrap_maybe_unshuffle undoes it.
        A tensor that still carries the permutation when it reaches the module output, is aligned
        with an unshuffled tensor along the same sequence dimension (e.g. computing loss against
        normal-order targets before unshuffling), or is fed to a sequence-order-sensitive operator
        makes the multi-device result differ from the single-device result, so it is rejected here.

        The order is followed through IRDimops by their annotations (a dimension keeps the order
        if it shares an identifier with an ordered input dimension); reductions over the ordered
        dimension (e.g. sum) end it. For operators without an annotation, every tensor output is
        conservatively treated as still carrying the order.

        Regathering zigzag rows (e.g. for a replicated row-wise operator) and splitting them again
        before wrap_maybe_unshuffle is allowed: the rows stay consistently permuted on every device.
        An unshuffle restores the order if each aligned communicator group reads the same per-rank
        sequence chunks (out of the same number of chunks) as the shuffle, including across pipeline
        stages; otherwise (e.g. a replicated or rank-swapped unshuffle) the rows remain reordered.
        """
        from nnscaler.graph.function.dimops import IRDimops

        def is_sig(op, name):
            return isinstance(getattr(op, 'signature', None), str) and op.signature.endswith(name)

        order_sensitive_ops = {
            'cumsum', 'cumprod', 'cummax', 'cummin', 'tril', 'triu', 'flip', 'roll',
            'conv1d', 'conv2d', 'conv3d',
            'scaled_dot_product_attention', 'flash_attn_func', 'flash_attn_varlen_func',
            'wrap_ring_attn_func', 'wrap_ring_attn_varlen_func', 'wrap_sliding_window_attn_func',
        }

        fops = graph.select(ntype=IRFwOperation, flatten=True)
        consumers: Dict[IRFullTensor, List[Tuple[IRFwOperation, int]]] = {}
        for op in fops:
            for idx, t in enumerate(op.inputs()):
                if isinstance(t, IRSubTensor):
                    consumers.setdefault(t.parent, []).append((op, idx))

        ordered: Dict[IRFullTensor, Set[Optional[int]]] = {}   # full tensor -> dims in zigzag order (None: unknown)
        origin: Dict[IRFullTensor, IRFwOperation] = {}
        frontier: List[Tuple[IRFullTensor, Optional[int]]] = []
        mismatched: List[IRFwOperation] = []

        def group_chunks(pairs) -> Optional[Tuple[Tuple[int, int], ...]]:
            """Per-local-rank (chunk_idx, num_chunks) tuple across emit_ring's aligned process groups,
            or None if not uniformly sequence-partitioned across complete aligned groups."""
            layout: Dict[int, Tuple[int, int]] = {}
            for op, t in pairs:
                start, end = tuple(t.indmap)[0]
                span = end - start
                full = t.parent.shape[0]
                if span <= 0 or full % span != 0 or full // span <= 1:
                    return None
                chunk_info = (start // span, full // span)
                for device in op.device:
                    if device in layout and layout[device] != chunk_info:
                        return None
                    layout[device] = chunk_info
            if not layout:
                return None
            nums = {num for _, num in layout.values()}
            if len(nums) != 1:
                return None
            num = next(iter(nums))
            groups: Dict[int, List[int]] = {}
            for dev in layout:
                groups.setdefault((dev // num) * num, []).append(dev)
            pattern: Optional[Tuple[Tuple[int, int], ...]] = None
            for base, devs in groups.items():
                if set(devs) != set(range(base, base + num)):
                    return None
                cur = tuple(layout[base + r] for r in range(num))
                if pattern is not None and cur != pattern:
                    return None
                pattern = cur
            return pattern

        shuffle_pairs: Dict[IRFullTensor, List[Tuple[IRFwOperation, IRSubTensor]]] = {}
        for op in fops:
            if is_sig(op, 'wrap_maybe_shuffle') and isinstance(op.output(0), IRSubTensor):
                shuffle_pairs.setdefault(op.output(0).parent, []).append((op, op.output(0)))
        shuffle_chunks: Dict[IRFullTensor, Optional[Tuple[Tuple[int, int], ...]]] = {
            ft: group_chunks(pairs) for ft, pairs in shuffle_pairs.items()
        }
        restored: Dict[IRFullTensor, bool] = {}

        def restores(ftensor) -> bool:
            """Whether wrap_maybe_unshuffle partitions reading ftensor undo its zigzag order: in each
            aligned communicator group, local ranks must read the exact same sequence chunks (out of
            the same number of chunks) as the shuffle wrote."""
            if ftensor not in origin:
                return False
            if ftensor not in restored:
                undone = group_chunks(
                    (op, op.input(0)) for op, idx in consumers.get(ftensor, [])
                    if is_sig(op, 'wrap_maybe_unshuffle') and idx == 0 and isinstance(op.input(0), IRSubTensor)
                )
                made = shuffle_chunks.get(origin[ftensor].output(0).parent)
                restored[ftensor] = undone is not None and made is not None and undone == made
            return restored[ftensor]

        def mark(ftensor: IRFullTensor, dim: Optional[int], source: IRFwOperation):
            if dim not in ordered.setdefault(ftensor, set()):
                ordered[ftensor].add(dim)
                origin.setdefault(ftensor, source)
                frontier.append((ftensor, dim))

        for op in fops:
            # enable_ring=False makes the shuffle return its input unchanged
            if (is_sig(op, 'wrap_maybe_shuffle') and isinstance(op.input(0), IRSubTensor)
                    and op.kwargs.get('enable_ring', True) is not False):
                sub = op.input(0)
                if sub.shape[0] != sub.parent.shape[0] and isinstance(op.output(0), IRSubTensor):
                    mark(op.output(0).parent, 0, op)

        while frontier:
            ftensor, dim = frontier.pop()
            for op, idx in consumers.get(ftensor, []):
                if is_sig(op, 'wrap_maybe_unshuffle'):
                    if idx == 0 and restores(ftensor):
                        continue
                    # an unshuffle partitioned differently from the shuffle does not restore the order
                    mismatched.append(op)
                    known = False
                elif is_sig(op, 'wrap_zigzag_allgather_attn_varlen_func') and idx in (1, 2):
                    # K/V inputs to zigzag allgather attention are gathered as sequential keys/values;
                    # they do not legitimately propagate zigzag row order (rejected below).
                    continue
                else:
                    known = (isinstance(op, IRDimops) and dim is not None
                             and idx < len(op.anno.inputs()) and dim < op.anno.input(idx).ndims)
                if not known:
                    # no annotation to follow (or the ordered dimension is unknown): every tensor
                    # output may still carry the zigzag order
                    for out in IRCell.get_objects_from_complex(list(op.outputs())):
                        if isinstance(out, IRSubTensor):
                            mark(out.parent, None, origin[ftensor])
                    continue
                ids = set(op.anno.input(idx)[dim].identifiers)
                for k, out in enumerate(op.outputs()):
                    if not isinstance(out, IRSubTensor) or k >= len(op.anno.outputs()):
                        continue
                    for e, dim_anno in enumerate(op.anno.output(k).dims):
                        if ids & set(dim_anno.identifiers):
                            mark(out.parent, e, origin[ftensor])

        # Once all zigzag-ordered dimensions reach fixed point, reject operators that either:
        # 1) apply sequence-order-sensitive operations (e.g. slice/cumsum/non-zigzag attention) along
        #    a zigzag-reordered dimension, or
        # 2) align a zigzag-reordered dimension with an unshuffled (or differently shuffled) tensor
        #    along the same dimension identifier (e.g. computing loss against normal-order targets
        #    before unshuffling, even when a final .sum() reduces the output to a scalar).
        for op in fops:
            if is_sig(op, 'wrap_maybe_unshuffle') and isinstance(op.input(0), IRSubTensor) and restores(op.input(0).parent):
                continue
            if not isinstance(op, IRDimops):
                continue
            op_tail = op.signature.rsplit('.', 1)[-1] if isinstance(op.signature, str) else ''
            for idx, sub in enumerate(op.inputs()):
                if not isinstance(sub, IRSubTensor) or idx >= len(op.anno.inputs()):
                    continue
                ft = sub.parent
                dims = ordered.get(ft)
                if not dims:
                    continue
                shuffle = origin[ft]
                made = shuffle_chunks.get(shuffle.output(0).parent)
                for dim in dims:
                    if dim is None or dim >= op.anno.input(idx).ndims:
                        continue
                    ids = {
                        ident for ident in op.anno.input(idx)[dim].identifiers
                        if not ident.isdigit() and ident not in ('*', '?', '/')
                    }
                    # Slicing a proper subset along the zigzag sequence dimension selects wrong rows
                    if op.name in ('slice', 'fullslice') or op_tail in ('slice', 'narrow'):
                        for k, out in enumerate(op.outputs()):
                            if (isinstance(out, IRSubTensor) and k < len(op.anno.outputs())
                                    and dim < len(out.parent.shape)
                                    and out.parent.shape[dim] != ft.shape[dim]):
                                raise ValueError(
                                    f"Operator {op.signature} ({op.comment or op}) slices dimension {dim} of "
                                    f"{ft} while its rows are still in the zigzag order made by "
                                    f"{shuffle.signature}. Apply wrap_maybe_unshuffle partitioned like the "
                                    f"shuffle before slicing along the sequence dimension."
                                )
                    if is_sig(op, 'wrap_zigzag_allgather_attn_varlen_func'):
                        if idx in (1, 2) and dim == 0:
                            raise ValueError(
                                f"Operator {op.signature} ({op.comment or op}) expects key/value tensors "
                                f"in sequential row order along dimension 0, but input {idx} ({ft}) is in "
                                f"the zigzag order made by {shuffle.signature}. Apply wrap_maybe_unshuffle "
                                f"partitioned like the shuffle before {op.signature}."
                            )
                        if idx == 0 and dim == 0 and sub.shape[0] != ft.shape[0] and op.kwargs.get('enable_ring', True) is not False:
                            q_pairs = [
                                (peer, peer.input(0))
                                for peer in fops
                                if is_sig(peer, 'wrap_zigzag_allgather_attn_varlen_func')
                                and isinstance(peer.input(0), IRSubTensor)
                                and peer.input(0).parent is ft
                            ]
                            if group_chunks(q_pairs) != made:
                                raise ValueError(
                                    f"Operator {op.signature} ({op.comment or op}) partitions zigzag query {ft} "
                                    f"differently from the wrap_maybe_shuffle ({shuffle.comment or shuffle}) "
                                    f"that produced its zigzag layout."
                                )
                    if op.name in order_sensitive_ops or op_tail in order_sensitive_ops:
                        # For ops like cumsum/flip, check whether the zigzag dim is Frozen ('^') or attention seq dim
                        from nnscaler.graph.function.dimops import DimAnno
                        reduces = op.anno.input(idx)[dim].reduces
                        if DimAnno.ReduceType.Freeze in reduces or 'attn' in op_tail or 'attention' in op_tail:
                            raise ValueError(
                                f"Operator {op.signature} ({op.comment or op}) depends on sequential row order "
                                f"along dimension {dim} of {ft}, which is still in the zigzag order made by "
                                f"{shuffle.signature}. Apply wrap_maybe_unshuffle partitioned like the shuffle "
                                f"before {op.signature}, or use a zigzag-aware operator."
                            )
                    if not ids:
                        continue
                    for j, other_sub in enumerate(op.inputs()):
                        if j == idx or not isinstance(other_sub, IRSubTensor) or j >= len(op.anno.inputs()):
                            continue
                        if is_sig(op, 'wrap_zigzag_allgather_attn_varlen_func') and idx == 0 and dim == 0 and j in (1, 2):
                            # With cp_sharded_kv=True, K/V share sequence partition identifier 'l' with Q so
                            # each CP rank holds its sequential KV shard and gathers full sequential KV inside
                            # the op; K/V are intentionally in sequential (non-zigzag) order.
                            continue
                        other_ft = other_sub.parent
                        for d_j, dim_anno_j in enumerate(op.anno.input(j).dims):
                            if d_j >= len(other_ft.shape) or other_ft.shape[d_j] <= 1:
                                continue
                            if not (ids & set(dim_anno_j.identifiers)):
                                continue
                            other_dims = ordered.get(other_ft, set())
                            other_made = (
                                shuffle_chunks.get(origin[other_ft].output(0).parent)
                                if other_ft in origin else None
                            )
                            if d_j not in other_dims or other_made != made:
                                hint = ''
                                if mismatched:
                                    hint = (
                                        f" The wrap_maybe_unshuffle at {mismatched[0].comment or mismatched[0]} "
                                        f"does not restore it, because it is not partitioned like the shuffle."
                                    )
                                raise ValueError(
                                    f"Operator {op.signature} ({op.comment or op}) aligns {ft} (dimension {dim} "
                                    f"in the zigzag order made by {shuffle.signature}) with {other_ft} "
                                    f"(dimension {d_j} not in that zigzag order).{hint} Apply "
                                    f"wrap_maybe_unshuffle partitioned like the shuffle before combining with "
                                    f"unshuffled tensors, or shuffle both inputs identically."
                                )

        bad = [t for t in IRCell.get_objects_from_complex(graph.outputs())
               if isinstance(t, IRSubTensor) and ordered.get(t.parent)]
        if bad:
            shuffle = origin[bad[0].parent]
            hint = ''
            if mismatched:
                hint = (f" The wrap_maybe_unshuffle at {mismatched[0].comment or mismatched[0]} does not restore it, "
                        f"because it is not partitioned like the shuffle (same number of sequence chunks on "
                        f"aligned communicator ranks).")
            raise ValueError(
                f"The module output {bad[0].parent} still has its rows in the zigzag order made by "
                f"{shuffle.signature} ({shuffle.comment or shuffle}), which is partitioned along the sequence "
                f"dimension in this plan. The single-device program keeps the original row order, so the "
                f"multi-device result would be a row permutation of it.{hint} Apply wrap_maybe_unshuffle "
                f"partitioned like the shuffle before the rows reach the output, or do not partition the "
                f"shuffle along the sequence dimension."
            )

    @staticmethod
    def auto_pyfunc(graph: IRGraph):
        """Transform and assign IRPyFunc.

        Warning:
            Each IRPyFunc will be replicated to all devices of its segment.

            To restrict the replicated devices in pipeline-like scenarios, use `graph.staging`
            to group the operators into segments.

        Args:
            graph (IRGraph): the graph to be transformed

        Returns:
            graph (IRGraph): the transformed graph
        """
        for func in graph.select(ntype=IRPyFunc, flatten=True):
            # get devices it will lowered to
            segment: IRSegment = graph.segment(func)
            devices = set()

            # FIXME: this is temporally disabled as we don't track data dependencies inside
            # operator kwargs. This will be fixed in the future.
            # segment_outputs = IRSegment.get_objects_from_complex(segment.outputs())
            # for t in func.inputs():
            #     if not isinstance(t, IRObject): continue
            #     cells = segment.consumers(t.parent) if t.is_attr() else segment.producers(t.parent)
            #     for cell in cells:
            #         devices.update(cell.device)
            # for t in func.outputs():
            #     if not isinstance(t, IRObject): continue
            #     if t in segment_outputs:
            #         devices.update(segment.device)

            # if a pyfunc doesn't have input, it will be replicated
            # to all devices in its segment.
            if len(devices) == 0:
                devices = set(segment.device)
            # replicate
            pyfuncs = [func.replicate() for _ in devices]
            for devid, pyfunc in zip(sorted(devices), pyfuncs):
                pyfunc.device = devid
            # insert
            position = segment.remove(func)
            for pyfunc in pyfuncs[::-1]:
                segment.insert(pyfunc, position)
        return graph

    @staticmethod
    def local_shape_reads(graph: IRGraph) -> IRGraph:
        """Let each device's replica of `x.shape` / `x.size(d)` / `len(x)` read the shard of `x`
        that is already on that device, so that no communication is generated for it.

        This runs after `auto_pyfunc` (one replica per device) and `autoref` (multiref partitioned),
        when the per-device shards of each tensor are known.
        """
        for func in graph.select(ntype=IRPyFunc, flatten=True):
            if len(func.device) != 1:
                continue
            segment: IRSegment = graph.segment(func)
            local = IRAdapterGener._local_shape_read(segment, func, func.device[0])
            if local is None:
                continue
            local.device = func.device[0]
            position = segment.remove(func)
            segment.insert(local, position)
        return graph

    # shape reads and the runtime functions that rebuild the full shape from a local shard
    _SHAPE_READS = {
        'builtins.getattr': 'nnscaler.runtime.function.full_shape',
        'torch.Tensor.size': 'nnscaler.runtime.function.full_size',
        'builtins.len': 'nnscaler.runtime.function.full_len',
    }

    @staticmethod
    def _is_shape_read(cell: Optional[IRCell]) -> bool:
        if not isinstance(cell, IRPyFunc):
            return False
        inputs = cell.inputs()
        if cell.signature not in IRAdapterGener._SHAPE_READS or not inputs or not isinstance(inputs[0], IRSubTensor):
            return False
        if cell.signature == 'builtins.getattr':
            return len(inputs) == 2 and inputs[1] == 'shape'
        return len(inputs) == 1

    @staticmethod
    def _local_shape_read(segment: IRSegment, func: IRPyFunc, devid: int) -> Optional[IRPyFunc]:
        """Replica of a shape-reading pyfunc on `devid` that reads a shard already on that device.

        `x.shape`, `x.size(d)` and `len(x)` take the whole tensor as input, so a partitioned `x`
        (either spatially partitioned or value-partitioned as a partial sum) would otherwise trigger
        all_gather / all_reduce just to read its shape. If a shard of `x` is already on `devid`
        (produced there, or already consumed there by another operator) and every dimension of `x`
        is an exact multiple of the shard, the replica reads the shard and multiplies by the number
        of shards. Returns None when this does not apply, so the caller keeps the plain replica.
        """
        if not IRAdapterGener._is_shape_read(func):
            return None
        runtime_fn = IRAdapterGener._SHAPE_READS[func.signature]
        tensor: IRSubTensor = func.inputs()[0]
        ftensor = tensor.parent
        if tuple(tensor.shape) != tuple(ftensor.shape) or tensor.valmap != (0, 1):
            return None
        candidates = [t for t in segment.ptensors(ftensor) if tuple(t.device) == (devid,)]
        if not candidates:
            candidates = [
                t for t in segment.ctensors(ftensor)
                if tuple(t.device) == (devid,) and t.cell is not func and not IRAdapterGener._is_shape_read(t.cell)
            ]
        for shard in candidates:
            if shard == tensor or len(shard.shape) != len(ftensor.shape):
                continue
            if any(s == 0 or f % s != 0 for s, f in zip(shard.shape, ftensor.shape)):
                continue
            scale = tuple(f // s for s, f in zip(shard.shape, ftensor.shape))
            pyfunc = func.replicate()
            pyfunc.signature = runtime_fn
            pyfunc.reset_inputs(1)
            local = pyfunc.set_input(0, shard)
            # the shape read is not differentiable: it gives no gradient to the shard
            if isinstance(local, IRSubTensor) and local.requires_grad:
                local.grad = None
            pyfunc.set_kwarg('scale', scale)
            return pyfunc
        return None

    @staticmethod
    def _get_gen_reducer_info(
        sub_weights : Dict[IRFullTensor, List[IRSubTensor]],
        sub_weight_consumers: Dict[IRSubTensor, List[IRFwOperation]],
        sub_weight_devices: Dict[IRSubTensor, Tuple[int,...]],
        consumer_segments: Dict[IRCell, IRSegment],
        reduce_replicated_params: bool
    ):
        """
        Precondition:
            1. Devices of all consumers have been expanded so that each consumer is on one device.
            2. Devices of all weights have been expanded so that each weight is on one device.
            3. All consumers of the same weight tensor should be either all partitioned or all replicated.
            4. Gradient value maps are inferred independently within each consumer segment.

        group devices for pipeline parallelism (PP)
        - TP (partition/replicate): all consumers' outputs are sub-tensors of the same IRFullTensor parent(s),
            because they are partitions/replicas of the same original operator.
        - PP (different ops sharing weight): consumers produce outputs with different IRFullTensor parents,
            because they are fundamentally different operators.

        Understanding of Grad Value Partitioning (Per Stage In PP):
        Note (i, n) is just a notion. In actual implementation, it is more complex.
        But each of valmap is different,
        and the combination of all valmaps will be the full tensor, e.g. (0, 1).

        see `IRGraph.infer_grad` and `utils.flatten_grad` for more details.
        1. Single Consumer: If a weight tensor is only consumed by one operator
            a. Partitioned Consumer: the weight is partitioned by partitioned operators.
                This is TP case, and the gradient is partitioned accordingly.
                Each sub tensor will have valmap == (0, 1)
            b. Replicated + No-Grad-Reduce Consumer:
                Each Sub tensor will have valmap == (0, 1)
            c. Replicated + Grad-Reduce Consumer:
                Each Sub Tensor will have valmap == (i, n) where n is the number of replicas.
        2. Multiple Consumers (take the case of 2 consumers as example):
            If a weight tensor is consumed by multiple operators,
            the gradient partitioning strategy is determined
            by the combination of all consumers.
            a. All Partitioned Consumers: the weight is partitioned by partitioned operators.
               This is TP case, and the gradient is partitioned accordingly.
               Each sub tensor will have valmap == (i, m) where m is the number of consumers.
            b. All Replicated + No-Grad-Reduce Consumers:
                Each Sub tensor will have valmap == (i, m) where m is the number of consumers.
            c. All Replicated + Grad-Reduce Consumers:
                Each Sub Tensor will have valmap == (i, n * m) where n is the number of replicas,
            d. Mixed Consumers (e.g., one partitioned consumer and one replicated consumer):
                This is not supported.
                But it should not be a problem if `multiref` is correctly inserted in pas policy.

        We can say single consumer case is a special case of multiple consumer case where m = 1. But we separate them for better understanding.

        Reducer generation logic:

        1. Non-PP Case:
            a. All Partitioned Weights(TP): weight is partitioned, and each partition is consumed by one device.
                Reducer: No reducer is needed (all consumers are partitioned on weight input)

            b. All Replicated Weights: weight is replicated by replicated operators, and each replica is consumed by one device.
                b.1 All No-Grad-Reduce: the gradient of all replicas are full (valmap == (i, m)).
                    This happens when all consumers are replicated,
                    or are partitioned on non-weight input and the weight is marked as no-grad-reduce by users (e.g., using '/' in annotation)

                    Reducer:
                        CompileFlag.reducer_replicated_params is False:
                            No reducer is needed since the gradient is full,
                        CompileFlag.reducer_replicated_params is True:
                            Reducer is generated to average the full gradients across devices for better convergence.

                b.2 All Grad-Reduce: the gradient of all replicas are value partitioned
                    This happens when all consumers are partitioned on non-weight input
                    and the weight is not marked as no-grad-reduce by users.

                    Reducer: Reducer is generated to sum the partitioned gradients across devices.

                b.3 Inconsistent Grad-Reduce: some replicas have full gradient and some replicas have partitioned gradient (valmap is inconsistent among replicas)
                    ERROR: Not supported since it requires more fine-grained tensor granularity and reducer generation logic.

        2. PP Case (shared weight across pipeline stages):
            a. All Partitioned Weights: Which means all consumers use a un-overlapped partion of weights.
                But the consumers are on different device groups (e.g., pipeline stages),
                which is impossible in real life (each device group should have the full weights.)
            b. All Replicated Weights: the weight is shared by operators on different device groups
                b.1 ALL No-Grad-Reduce: the gradient of all replicas are full (valmap == (i, m)).
                    This happens when all consumers are replicated,
                    or are partitioned on non-weight input
                    and the weight is marked as no-grad-reduce by users (e.g., using '/' in annotation)

                    NOTE: Replicas in each device groups should the same,
                    (ERROR if different)

                    Reducer:
                        CompileFlag.reducer_replicated_params is False:
                            Reducer is generated across device groups
                            for example, device group0 (0, 1) device group1(2, 3)
                            Reducer will be generated for ranks (0, 2) and ranks (1, 3) respectively.

                        CompileFlag.reducer_replicated_params is True:
                            Reducer is generated to average the full gradients across devices for better convergence.
                            for example, device group0 (0, 1) device group1(2, 3)
                            Reducer will be generated for ranks (0, 1, 2, 3) with replicas = 2

                b.2 ALL Grad-Reduce: the gradient of all replicas are value partitioned
                    This happens when all consumers are partitioned on non-weight input
                    and the weight is not marked as no-grad-reduce by users.

                    Reducer: Reducer is generated to sum the partitioned gradients across device groups.
                b.3 Inconsistent Grad-Reduce:
                    ERROR: Not supported since it requires more fine-grained tensor granularity and reducer generation logic.
            c. Inconsistent Partition/Replicated: In some device groups weights are partitioned
                while in other device groups, weights are replicated.
                ERROR: Not supported
            d. Partitioned weights across device groups:
                the full weight is split into several partitions and each partition is not overlapped with other partitions,

                for example, device group0 (0, 1) device group1(2, 3), weights shape (4, 4)
                device 0 and device 2 consume weight[:, :2],
                device 1 and device 3 consume weight[:, 2:],

                Reducer will be generated for ranks (0, 2) and ranks (1, 3) respectively.

        Replica count of shared replicated no-grad-reduce weights (PP case b.1):
            Every consuming segment contributes a full gradient replicated on each of
            its devices. The replica count is the number of devices replicating a
            segment, and every segment must be replicated the same number of times;
            otherwise no single divisor is correct and the placement is rejected
            (e.g. stages on (0, 1), (0, 1) and (0,)). Device-group sizes are not
            used because groups are inferred across all weights, so an unrelated
            consumer on part of a stage splits them. policies.fn always places a
            stage on one device group, so this only matters for custom policies; see
            the ``test_overlapping_stages_*`` tests in tests/graph/gener/test_reducer_gen.py.
        """
        weights_with_outputs: Set[IRFullTensor] = set()
        # key: device id, value: device ids in the same device group
        dev_groups: dict[int, frozenset[int]] = {}
        # key: device id, value: output object parent ids of the consumers
        dev_tids_groups: dict[int, set[int]] = {}
        for subw, consumers in sub_weight_consumers.items():
            for consumer in consumers:
                key = frozenset(obj.parent.tid for obj in IR.get_objects(consumer.outputs()))
                if not key: # unlikely to happen
                    continue
                weights_with_outputs.add(subw.parent)
                for k in key:
                    assert len(consumer.device) == 1, f"Device should have been expanded here"
                    dev_tids_groups.setdefault(consumer.device[0], set()).add(k)

        # each device groups have the same output tensor parents
        tids_devids_map: dict[frozenset[int], set[int]] = {}
        for dev_id, tids in dev_tids_groups.items():
            tids = frozenset(tids)
            tids_devids_map.setdefault(tids, set()).add(dev_id)

        for devids in tids_devids_map.values():
            devids = frozenset(devids)
            for devid in devids:
                dev_groups[devid] = devids

        def _is_pp_shared_weight(weight: IRFullTensor) -> bool:
            sub_ws = sub_weights[weight]
            # consumers are on different device groups
            dgs = [dev_groups[sw.device[0]] for sw in sub_ws]
            return not all(dgs[0] == dg for dg in dgs)

        def _is_grad_complete(sub_ws: List[IRSubTensor], *, per_device: bool = True) -> bool:
            """Check each weight slice's gradient coverage, locally or across devices."""
            value_maps = {}
            for sub in sub_ws:
                grad = sub.grad
                device = sub.device[0] if per_device else None
                # Contributions from different segments have independent value maps.
                key = (consumer_segments[sub.cell], grad.indmap, device)
                value_maps.setdefault(key, []).append(grad.valmap)
            for maps in value_maps.values():
                try:
                    if not ValueMap.is_complete(maps):
                        return False
                except ValueError:
                    # Overlapping or duplicated value maps (e.g. a replicated
                    # no-grad-reduce consumer pooled with partitioned ones) can
                    # never compose a complete gradient. Report incompleteness so
                    # the caller raises its descriptive RuntimeError.
                    return False
            return True

        def _uniform_grad_replica_count(sub_ws: List[IRSubTensor]) -> Optional[int]:
            """Return `k >= 1` when every `(segment, indmap)` scope covers `[0, 1)` uniformly `k` times.

            In 1D SP/CP (`k == 1`), complementary value maps cover `[0, 1)` once.
            In 2D `TP x CP` on weights replicated across `tp_size` and sequence-sharded across `cp_size`
            (e.g. LayerNorm / MoE router weights), each TP replica contributes a complementary `cp_size`
            partition so every sub-interval of `[0, 1)` is covered uniformly `k = tp_size` times, and
            summing across all `tp_size * cp_size` devices with `nreplicas = k` yields the exact gradient.
            Mixed or non-uniform coverage (e.g. `2` on `[0, 1/2)` and `1` on `[1/2, 1)`, or unequal
            replica counts across pipeline segments) returns `None`.
            """
            from math import lcm

            value_maps: Dict[Tuple[Any, Any], List[ValueMap]] = {}
            for sub in sub_ws:
                grad = sub.grad
                key = (consumer_segments[sub.cell], grad.indmap)
                value_maps.setdefault(key, []).append(grad.valmap)
            if not value_maps:
                return None

            scope_counts: Set[int] = set()
            for maps in value_maps.values():
                vms = [vm.weight if isinstance(vm, ValueMap) else vm for vm in maps]
                if not vms:
                    return None
                base = 1
                for _, nchunks in vms:
                    if nchunks <= 0:
                        return None
                    base = lcm(base, nchunks)
                deltas: Dict[int, int] = {}
                boundaries: Set[int] = {0, base}
                for idx, nchunks in vms:
                    if idx < 0 or idx >= nchunks:
                        return None
                    scale = base // nchunks
                    s, e = idx * scale, (idx + 1) * scale
                    deltas[s] = deltas.get(s, 0) + 1
                    deltas[e] = deltas.get(e, 0) - 1
                    boundaries.add(s)
                    boundaries.add(e)
                coords = sorted(boundaries)
                if coords[0] != 0 or coords[-1] != base:
                    return None
                cov = 0
                uniform_k: Optional[int] = None
                for i in range(len(coords) - 1):
                    cov += deltas.get(coords[i], 0)
                    if cov <= 0:
                        return None
                    if uniform_k is None:
                        uniform_k = cov
                    elif cov != uniform_k:
                        return None
                assert uniform_k is not None
                scope_counts.add(uniform_k)

            if len(scope_counts) != 1:
                return None
            return scope_counts.pop()

        reducer_info: List[Tuple[IRSubTensor, list[int], int]] = []
        for weight in sub_weights:
            if weight not in weights_with_outputs:
                # means all consumers have no outputs.
                # unlikely to happen
                continue
            sub_ws = sub_weights[weight]
            deduped_sub_ws = set(sub_ws)

            weight_all_devices = set(sw.device[0] for sw in sub_ws)
            if len(weight_all_devices) == 1:  # single device, no reducer is needed
                continue

            if not _is_pp_shared_weight(weight): # Non-PP case
                if len(deduped_sub_ws) > 1: # all partitioned (1D TP/EP or 2D TP/EP x CP/SP)
                    # for example, 4 gpus, 3 consumers (c0, c1, c2), weights shape (4, 4)
                    # | rank | weight portions | gradient valmap |
                    # |------|-----------------| -----------------|
                    # | 0    | [0:1]           | c0(0/2) c1(2/4) c2(3/4) |
                    # | 1    | [1:2]           | c0(0/2) c1(2/4) c2(3/4) |
                    # | 2    | [2:3]           | c0(0/2) c1(2/4) c2(3/4) |
                    # | 3    | [3:4]           | c0(0/2) c1(2/4) c2(3/4) |
                    # In 1D TP/EP, each weight shard is locally complete on its single device.
                    # In 2D TP/EP x CP/SP, each weight shard is replicated across its CP/SP
                    # subgroup and its gradient is value-partitioned across those devices.
                    if _is_grad_complete(sub_ws):
                        if reduce_replicated_params:
                            for sw in deduped_sub_ws:
                                devices = sub_weight_devices[sw]
                                reducer_info.append((sw, devices, len(devices)))
                    elif (grad_replicas := _uniform_grad_replica_count(sub_ws)) is not None:
                        for sw in deduped_sub_ws:
                            devices = sub_weight_devices[sw]
                            reducer_info.append((sw, devices, grad_replicas))
                    else:
                        raise RuntimeError(f"Incomplete local gradients for weight {weight}")
                elif _is_grad_complete(sub_ws): # replicated + no-grad-reduce
                    # Each device of each segment has the full gradient after local accumulation.
                    # for example, 4 gpus, 3 consumers (c0, c1, c2), weights shape (4, 4)
                    # | rank | weight portions | gradient valmap |
                    # |------|-----------------| -----------------|
                    # | 0    | [0:4]           | c0(0/2) c1(2/4) c2(3/4) |
                    # | 1    | [0:4]           | c0(0/2) c1(2/4) c2(3/4) |
                    # | 2    | [0:4]           | c0(0/2) c1(2/4) c2(3/4) |
                    # | 3    | [0:4]           | c0(0/2) c1(2/4) c2(3/4) |
                    #
                    # Two segments s0/s1 colocated on ranks (0, 1), same full weight:
                    # | rank | s0 gradient valmap | s1 gradient valmap |
                    # |------|--------------------|--------------------|
                    # | 0    | c0(0/1)            | c1(0/2) c2(1/2)    |
                    # | 1    | c0(0/1)            | c1(0/2) c2(1/2)    |
                    # Each segment is locally complete; ranks replicate g_s0 + g_s1.
                    # The segments' value maps are independent, not overlapping
                    # pieces of one gradient. Optional averaging uses replicas=2.
                    assert len(deduped_sub_ws) == 1
                    if reduce_replicated_params:
                        # generate reducer across all replicas for better convergence
                        for sw in deduped_sub_ws:
                            devices = sub_weight_devices[sw]
                            replicas = len(devices)
                            reducer_info.append((sw, devices, replicas))
                    else:
                        # no reducer is needed since the gradient is full
                        pass
                else:  # replicated + grad-reduce (1D SP/CP or 2D TP-replicated x CP/SP)
                    assert len(deduped_sub_ws) == 1
                    grad_replicas = _uniform_grad_replica_count(sub_ws)
                    if grad_replicas is None:
                        raise RuntimeError(f"Incomplete reduced gradients for weight {weight}")
                    # all gradients are partitioned (possibly replicated uniformly across outer TP groups)
                    # generate reducer to sum the partitioned gradients across device groups
                    # and divide by `grad_replicas` (`1` for pure 1D SP/CP, `tp_size` for 2D TP x CP).
                    for sw in deduped_sub_ws:
                        devices = sub_weight_devices[sw]
                        reducer_info.append((sw, devices, grad_replicas))
            elif len(deduped_sub_ws) > 1: # PP + all partitioned
                if not _is_grad_complete(sub_ws, per_device=False):
                    raise RuntimeError(f"Incomplete reduced gradients for weight {weight}")
                # for example, device group0 (0, 1) device group1(2, 3), weights shape (4, 4)
                # device 0 and device 2 consume weight[:, :2],
                # device 1 and device 3 consume weight[:, 2:],
                # Reducer will be generated for ranks (0, 2) and ranks (1, 3) respectively.
                # for example, 6 gpus, device group 0(0, 1) device group 1(2, 3) device group 2(4, 5), weights shape (4, 4)
                # 4 consumers (c0, c1, c2, c3), c0 in dg0, c1/c2 in dg1, c3 in dg2, weights shape (4, 4)
                # |   rank   | weight portions | gradient valmap |
                # |----------|-----------------| -----------------|
                # | 0(dg0)   | [0:2]           | c0(0/1)|
                # | 1(dg0)   | [2:4]           | c0(0/1)|
                # | 2(dg1)   | [0:2]           | c1(0/2) c2(1/2) |
                # | 3(dg1)   | [2:4]           | c1(0/2) c2(1/2) |
                # | 4(dg2)   | [0:2]           | c3(0/1)|
                # | 5(dg2)   | [2:4]           | c3(0/1)|
                for sw in deduped_sub_ws:
                    reducer_info.append((sw, sub_weight_devices[sw], 1))
            elif _is_grad_complete(sub_ws): # PP + all replicated + no-grad-reduce
                assert len(deduped_sub_ws) == 1
                # all device groups should have the same size (same number of replicas)
                # for example, 6 gpus, device group 0(0, 1) device group 1(2, 3) device group 2(4, 5), weights shape (4, 4)
                # 4 consumers (c0, c1, c2, c3), c0 in dg0, c1/c2 in dg1, c3 in dg2, weights shape (4, 4)
                # |   rank   | weight portions | gradient valmap |
                # |----------|-----------------| -----------------|
                # | 0(dg0)   | [0:4]           | c0(0/1)|
                # | 1(dg0)   | [0:4]           | c0(0/1)|
                # | 2(dg1)   | [0:4]           | c1(0/2) c2(1/2) |
                # | 3(dg1)   | [0:4]           | c1(0/2) c2(1/2) |
                # | 4(dg2)   | [0:4]           | c3(0/1)|
                # | 5(dg2)   | [0:4]           | c3(0/1)|
                #
                # Colocated PP segments, same full weight on all four ranks:
                # | ranks | segments and gradient valmaps |
                # |-------|-------------------------------|
                # | 0, 1  | s0: c0(0/1); s2: c2(0/1)     |
                # | 2, 3  | s1: c1(0/1); s3: c3(0/1)     |
                # Every segment's contribution has two replicas. SUM over all
                # ranks divided by replicas=2 yields g_s0 + g_s1 + g_s2 + g_s3.
                # Every segment contributes a full gradient replicated on each device it
                # runs on, so the SUM over all devices is correct only when every segment
                # is replicated the same number of times, and that count is the divisor.
                # Device-group sizes are not used: groups are inferred across all weights,
                # so an unrelated consumer on part of a stage splits them without
                # changing how often this weight's gradients are replicated.
                segment_devices: Dict[IRSegment, Set[int]] = {}
                for sw in sub_ws:
                    segment_devices.setdefault(consumer_segments[sw.cell], set()).add(sw.device[0])
                replica_counts = {len(devs) for devs in segment_devices.values()}
                if len(replica_counts) != 1:
                    detail = ', '.join(
                        f"segment {seg.cid} on {sorted(devs)}" for seg, devs in segment_devices.items()
                    )
                    raise RuntimeError(
                        f"Weight {weight} is shared across pipeline stages whose full gradients are "
                        f"replicated an unequal number of times ({detail}), so no single replica "
                        f"count can average them. Place every consuming stage on the same number "
                        f"of devices or call `graph.multiref(weight)` inside the policy."
                    )
                # always assume reduce_replicated_params=True
                # generate reducer across all replicas for better convergence
                # for example, device group0 (0, 1) device group1(2, 3)
                # Reducer will be generated for ranks (0, 1, 2, 3) with replicas = 2
                replicas = replica_counts.pop()
                for sw in deduped_sub_ws:
                    devices = sub_weight_devices[sw]
                    reducer_info.append((sw, devices, replicas))
            else: # PP + all replicated + grad_reduce
                assert len(deduped_sub_ws) == 1
                if not _is_grad_complete(sub_ws, per_device=False):
                    raise RuntimeError(f"Incomplete reduced gradients for weight {weight}")
                # Contributions across devices must be complementary.
                # generate reducer to sum the partitioned gradients across devices
                # for example, 6 gpus, device group 0(0, 1) device group 1(2, 3) device group 2(4, 5), weights shape (4, 4)
                # 4 consumers (c0, c1, c2, c3), c0 in dg0, c1/c2 in dg1, c3 in dg2, weights shape (4, 4)
                # |   rank   | weight portions | gradient valmap |
                # |----------|-----------------| -----------------|
                # | 0(dg0)   | [0:4]           | c0(0/2)|
                # | 1(dg0)   | [0:4]           | c0(1/2)|
                # | 2(dg1)   | [0:4]           | c1(0/4) c2(2/4) |
                # | 3(dg1)   | [0:4]           | c1(1/4) c2(3/4) |
                # | 4(dg2)   | [0:4]           | c3(0/2)|
                # | 5(dg2)   | [0:4]           | c3(1/2)|
                #
                # Colocated PP segments, same full weight on all four ranks:
                # | rank | segments and gradient valmaps |
                # |------|-------------------------------|
                # | 0    | s0: c0(0/2); s2: c2(1/2)     |
                # | 1    | s0: c0(1/2); s2: c2(0/2)     |
                # | 2    | s1: c1(0/2); s3: c3(1/2)     |
                # | 3    | s1: c1(1/2); s3: c3(0/2)     |
                # Coverage must be complete across ranks separately for s0..s3;
                # SUM with replicas=1 combines all four segment contributions.
                for sw in deduped_sub_ws:
                    devices = sub_weight_devices[sw]
                    reducer_info.append((sw, devices, 1))

        return [(sw, devices, replicas) for sw, devices, replicas in reducer_info if len(devices) > 1]

    @staticmethod
    def gen_weight(graph: IRGraph) -> IRGraph:
        """Generate cross-device weight reducers for gradient accumulation.

        If a weight tensor is replicated across multiple devices by different / partitioned operators,
        the weight tensor is required to accumulate gradients according to chain rules.

        However, if the weight tensor is replicated across devices by replicated operators,
        the weight tensor doesn't need to accumulate gradients.

        Warning:
            1) Each weight tensor's consumers can only be ALL partitioned or ALL replicated.
            2) Weight partitions cannot be partially overlapped.
            3) Limited support for shared weight of multiple operators:
                - If operators are on different device group (e.g. pipeline),
                  operators can only be partitioned.
                - If operators are on same device group,
                  operators can either be all partitioned or all replicated.
        """
        sub_weights : Dict[IRFullTensor, List[IRSubTensor]] = dict()
        sub_weight_consumers: Dict[IRSubTensor, List[IRFwOperation]] = dict()
        consumer_segments: Dict[IRCell, IRSegment] = dict()

        def collect_sub_weight(graph: IRSegment):
            nonlocal sub_weights, sub_weight_consumers
            for ftensor in graph.attributes():
                if not ftensor.is_param(): continue
                for ctensor, consumer in zip(graph.ctensors(ftensor), graph.consumers(ftensor)):
                    if ctensor.grad is None: continue
                    consumer_segments[consumer] = graph
                    sub_weight_consumers.setdefault(ctensor, []).append(consumer)
                    sub_weights.setdefault(ftensor, []).append(ctensor)
            for segment in graph.select(ntype=IRSegment, flatten=False):
                if segment.isfw():
                    collect_sub_weight(segment)

        collect_sub_weight(graph)

        # check consistency in node replicate or node partition
        replicated = set()
        for sub_weight, consumers in sub_weight_consumers.items():
            # suppose a weight is originally shared by 2 operators op1 and op2,
            # each operator is replicated on a same device group (e.g., rank 0 and rank 1).
            # then the device 0 has (op1, op2) and device 1 also has (op1, op2).
            # we don't need to accumulate gradients for the weight in this case.
            # this case can be checked by whether each device has same consumer set.
            dev_cids = dict()
            for consumer in consumers:
                dev_cids.setdefault(consumer.device[0], []).append(consumer.cid)
            dev_cids = [tuple(sorted(cids)) for cids in dev_cids.values()]
            cross_device_replicated = all(cids == dev_cids[0] for cids in dev_cids)

            # otherwise, we only support fully partitioned consumers,
            # the weight's gradient should be accumulated.
            fully_partitioned = len(set(c.cid for c in consumers)) == len(consumers)

            if not (cross_device_replicated or fully_partitioned):
                nl = '\n'
                raise RuntimeError(
                    f"The weight consumers can either be ALL replicated or ALL partitioned. "
                    f"Detected some consumers are replicated and some are partitioned.\n"
                    f"FullTensor weight: {sub_weight.parent}\n"
                    f"Consumers:\n{nl.join([repr(n) for n in consumers])}\n"
                )
            if cross_device_replicated:  # replicated weights
                replicated.add(sub_weight)
        # check consistency in weight partition
        # note we don't support sub-weight tensors with partially shared part.
        # This is because the shared part may require reducer to accumulate gradients only for the
        # shared part, requiring a more fine-grained tensor granularity.
        # However, we don't support such fine-grained accumulation for now, and we only support
        # to either accumulate same sub-weight tensors or not accumulate non-overlapped sub-weight tensors.
        for ftensor, sub_ws in sub_weights.items():
            # all the sub weights can only be
            # 1) replicated (sw1 == sw2) or,
            # 2) partitioned without overlapping (not sw1.overlap(sw2))
            for sw1, sw2 in itertools.combinations(sub_ws, 2):
                if not (sw1 == sw2 or not sw1.overlap(sw2)):
                    nl = '\n'
                    raise RuntimeError(
                        f"Detected a weight is partitioned with partially shared part among its sub-tensors.\n"
                        f"To achieve this, users need to call `graph.multiref(weight)` inside the policy.\n"
                        f"FullTensor weight: {ftensor}\n"
                        f"Consumers:\n{nl.join([repr(w.cell) for w in sub_ws])}\n"
                    )
            # Reducer generation assumes distinct weight shards reside on distinct devices.
            # Reject multiple distinct shards of the same weight on one device
            device_sub_ws: Dict[int, Set[IRSubTensor]] = {}
            for sw in sub_ws:
                device_sub_ws.setdefault(sw.device[0], set()).add(sw)
            for device, sws in device_sub_ws.items():
                if len(sws) > 1:
                    nl = '\n'
                    raise RuntimeError(
                        f"Detected a weight with multiple different sub-tensors on device {device}.\n"
                        f"To achieve this, users need to call `graph.multiref(weight)` inside the policy.\n"
                        f"FullTensor weight: {ftensor}\n"
                        f"Sub-tensors on device {device}:\n{nl.join(repr(sw) for sw in sws)}\n"
                    )

        # record sub-weight consumer devices (reducers are filtered later based on device count)
        sub_weight_devices: Dict[IRSubTensor, Tuple[int,...]] = dict()
        # gather sub weights that are consumed by same device groups
        # For replicated weights, we still create reducers but with nreplicas
        # set to the number of devices so that the summed gradient is averaged.
        for sub_weight, consumers in sub_weight_consumers.items():
            devices = set(consumer.device[0] for consumer in consumers)
            devices = tuple(sorted(devices))
            sub_weight_devices[sub_weight] = devices

        gen_reducer_info = IRAdapterGener._get_gen_reducer_info(
            sub_weights=sub_weights,
            sub_weight_consumers=sub_weight_consumers,
            sub_weight_devices=sub_weight_devices,
            consumer_segments=consumer_segments,
            reduce_replicated_params=CompileFlag.reducer_replicated_params,
        )
        # merge reducers with the same device group/number of grad replicas number/number of weight replicas
        # to reduce the number of reducer nodes
        # this is important for later work (continuous buffer/zero etc.)
        # NOTE: we can't put weights with different number of weight replicas into the same reducer,
        # this is a requirement for current gnorm calculation implementation.
        # for most cases, size of device group is the same with number of weight replicas,
        # but that depends on the implementation of `_get_gen_reducer_info`.
        # In current implementation, we have disabled that case
        # `PP + all replicated + no-grad-reduce + reduce_replicated_params=False`
        subweights_map: Dict[Tuple[Tuple[int,...], int, int], List[IRSubTensor]] = {}
        for sub_weight, devices, replicas in gen_reducer_info:
            subweights_map.setdefault(
                (tuple(devices), replicas, len(sub_weight_devices[sub_weight])), []
            ).append(sub_weight)
        for (devices, replicas, _), sub_ws in subweights_map.items():
            for reducer in IRWeightReducer.from_weights(sub_ws, devices, nreplicas=replicas):
                graph.insert(reducer, graph.nnodes)

        return graph

    @staticmethod
    def _local_optimize(graph: IRSegment):
        # Here are two optimization passes that are applied before generating communication adapters:
        # - local producer fusion: If an operator is partitioned and there are multiple
        #   different sub-tensors on the same device, insert appropriate concat or accumulate
        #   operators to merge the results on the current device before generating communication.
        #   This way, part of the communication between multiple devices can be converted into
        #   local data processing.
        #
        # - local consumer multiref: When a full tensor has multiple consumers and, after partitioning,
        #   there exists a device that contains multiple partitioned consumers (note that this pass assumes
        #   these consumers share a same sub-tensor in the forward graph), a multiref node will be
        #   inserted before these consumers on that device. This way, during the backward pass through
        #   the multiref node, the gradients from the consumers are automatically accumulated together,
        #   avoiding the need for accumulation operations in the backward adapter. Note that to make
        #   this optimization work properly, `flatten_grad` should be called to adjust the valuemap of
        #   the gradient sub-tensors.
        #
        # Apart from the purpose of improving the efficiency of communication adapters, these two passes
        # also reduce the number of sub-tensors that need to be considered when generating adapters, which
        # can help to reduce the complexity of the adapter generation algorithm. More specifically, if the
        # plan of the input graph is SPMD, the local consumer multiref pass will ensure the number of
        # fptensors and bptensors is the same, which raise the possibility of generating high performance
        # collectives, like allgather, allreduce, etc.
        _cnt = 0
        for ftensor in graph.full_tensors():
            # backward adapter will be generated along with the forward adapter
            if ftensor.is_param() or ftensor.is_grad():
                continue
            # flatten gradient
            utils.flatten_grad(graph, ftensor)
            ftensor = IRAdapterGener.local_producer_fusion(graph, ftensor)
            IRAdapterGener.local_consumer_multiref(graph, ftensor)
            _cnt = _cnt + 1
            if _cnt % 100 == 0:
                _logger.info(f'processed local fusion & multiref for {_cnt} tensors')

        _logger.info(f'finish local fusion & multiref for {_cnt} tensors')
        # reorder again since inserted multiref could be mis-ordered
        graph._reorder_producer_consumer()
        _logger.info("finish reordering producer and consumer")

    @staticmethod
    def gen_activation(graph: IRGraph, *, allow_recompute: bool = True, allow_offload: bool = True, cost_fn: Optional[Callable] = None) -> IRGraph:
        """
        Generate adapter for activation tensors.
        The forward/backward adapter is inserted before the first consumers of its full tensor.

        Narrowed segment input/output and communication generation:
            Before generating adapters we call `graph.build_expander()`, which builds the
            per-device input/output of every segment. A segment that runs on multiple devices
            may keep only a slice ("narrowed") of its input/output on each device, instead of
            the full segment tensor. This affects communication generation in two ways:

            - At graph level, the producer/consumer of a segment IO is the segment itself,
              which only owns a per-device slice. `adjust_producer_for_per_device_seg` /
              `adjust_consumer_for_per_device_seg` rewire these to the actual per-device
              sub-tensors so adapters connect the correct shards rather than the full tensor.
            - At segment level, if a tensor is already partitioned on the segment boundary
              (one partition per device), `is_partitioned_segment_io` returns True and adapter
              generation is skipped for it, since the narrowing already places data correctly
              on each device. Communication is then only generated for the remaining tensors.

        Args:
            graph (IRGraph): the graph the requires for adapter.
            allow_recompute (bool): Allow adapter recomputes. If this enables, all adapters will be
                set to the same recompute group with its consumed node.
            allow_offload (bool): Allow adapter offloading. If this enables, adapters may be offloaded
                to CPU to save GPU memory.
            cost_fn (Callable | None): takes an IRAdapterPrim and outputs a cost in float.
                default to be None, which will use communication volume.

        Returns:
            graph (IRGraph): the (inplace) modified graph with activation adapters.
        """
        segments = [seg for seg in graph.nodes() if isinstance(seg, IRSegment) and seg.isfw()]

        # finalize the compute graph
        IRAdapterGener._local_optimize(graph)
        for segment in segments:
            IRAdapterGener._local_optimize(segment)

        # check the possibility of narrowing segment input/output, and build per-device segment input/output
        graph.build_expander()

        # replace the segment input/output with per-device narrowed input/output, if possible.
        graph.expand()

        IRAdapterGener._gen_activation(graph, allow_recompute=allow_recompute, allow_offload=allow_offload, cost_fn=cost_fn)
        # generate adapter for each segment
        for segment in segments:
            IRAdapterGener._gen_activation(segment, allow_recompute=allow_recompute, allow_offload=allow_offload, cost_fn=cost_fn)

        return graph

    @staticmethod
    def _gen_activation(graph: IRSegment, *, allow_recompute: bool = True, allow_offload: bool = True, cost_fn: Optional[Callable] = None) -> IRSegment:
        def skip(ptensors: List[IRSubTensor], ctensors: List[IRSubTensor]) -> bool:
            # e.g., loss or parameter/buffer
            if len(ptensors) == 0 or len(ctensors) == 0:
                return True
            # direct connection
            for ctensor in ctensors:
                if not any(t == ctensor and set(ctensor.device).issubset(set(t.device)) for t in ptensors):
                    return False
            return True

        input_producer, output_consumer = create_dummy(graph, inputs=True, outputs=True)
        bgraph: Optional[IRSegment] = graph.mirror
        ftensors = [t for t in graph.full_tensors() if not t.is_param() and not t.is_grad()]

        # generate adapter for intra-segments
        # FIXME: assume producers and consumers can run in parallel
        _cnt = 0
        for ftensor in ftensors:
            if graph.is_partitioned_segment_io(ftensor):
                # if the tensor is already partitioned on segment input or output,
                # which means in each device, only one unoverlapped partition is produced or consumed,
                # then we can skip generating adapter for it
                continue
            # debug
            # print(f'forward:\n{graph.debug_tensor_map_str(ftensor)}')
            # print(f'backward:\n{graph.mirror.debug_tensor_map_str(ftensor.grad)}')

            # producers can be operators and graph inputs
            fproducers, fptensors = graph.producers(ftensor), graph.ptensors(ftensor)
            if ftensor in input_producer:
                fptensors = fptensors + tuple(fop.output(0) for fop in input_producer[ftensor])
                fproducers = fproducers + tuple(input_producer[ftensor])
            _, fptensors = graph.adjust_producer_for_per_device_seg(fproducers, fptensors)
            fptensors = expand_devices(fptensors, producer=True)
            assert all(len(ptensor.device) == 1 for ptensor in fptensors), "Not support for multi-device"

            # consumers can be operators and graph outputs
            fconsumers, fctensors = graph.consumers(ftensor), graph.ctensors(ftensor)
            _, fctensors = graph.adjust_consumer_for_per_device_seg(fconsumers, fctensors)
            fctensors = expand_devices(fctensors, consumer=True)
            assert all(len(ctensor.device) == 1 for ctensor in fctensors), "Not support for multi-device"

            bproducers, bptensors = [], []
            bconsumers, bctensors = [], []
            if isinstance(ftensor.grad, IRFullTensor):
                bproducers, bptensors = bgraph.producers(ftensor.grad), bgraph.ptensors(ftensor.grad)
                _, bptensors = graph.adjust_producer_for_per_device_seg(bproducers, bptensors)
                bptensors = expand_devices(bptensors, producer=True)

                bconsumers, bctensors = bgraph.consumers(ftensor.grad), bgraph.ctensors(ftensor.grad)
                if ftensor in input_producer:
                    bctensors = bctensors + tuple(fwop.output(0).grad for fwop in input_producer[ftensor])
                    bconsumers = bconsumers + tuple(input_producer[ftensor])
                _, bctensors = graph.adjust_consumer_for_per_device_seg(bconsumers, bctensors)
                bctensors = expand_devices(bctensors, consumer=True)
                assert all(len(ctensor.device) == 1 for ctensor in bctensors), "Not support for multi-device"

            fadapters = []

            # (activation -> activation) generation: generate communication adapters between producer operators
            # and consumer adapters.
            if (not skip(fptensors, fctensors)) or (not skip(bptensors, bctensors)):
                fadapter = ConcurrentGener.gen(fptensors, fctensors, bptensors, bctensors, cost_fn)
                if fadapter is not None:
                    fadapters.append(fadapter)

            # (activation -> graph/segment output) generation: generate communication adapters between
            # producer operators and graph/segment output tensors. Note graph/segment output tensors
            # always require for full-shape/value for output, while producers may partition them. Therefore,
            # we need to additionally generate adapters for this case.
            if ftensor in output_consumer:
                out_fcobjs = tuple(fwop.input(0) for fwop in output_consumer[ftensor])
                out_fcobjs = expand_devices(out_fcobjs, consumer=True)
                out_bptensors = [t.grad for t in out_fcobjs if isinstance(t, IRSubTensor)]
                # skip if the output is same with activation tensor
                if set(out_fcobjs) == set(fctensors) and \
                   set(out_bptensors) == set(bptensors) and \
                   set(t.device[0] for t in out_fcobjs) == set(t.device[0] for t in fctensors):
                    pass
                else:
                    fctensors = out_fcobjs
                    bptensors = []
                    if isinstance(ftensor.grad, IRFullTensor):
                        bptensors = tuple(fwop.input(0).grad for fwop in output_consumer[ftensor])
                        bptensors = expand_devices(bptensors, producer=True)
                    if (not skip(fptensors, fctensors)) or (not skip(bptensors, bctensors)):
                        fadapter = ConcurrentGener.gen(fptensors, fctensors, bptensors, bctensors, cost_fn)
                        if fadapter is not None:
                            fadapters.append(fadapter)

            # insert adapters
            for fadapter in fadapters:
                if not isinstance(graph, IRGraph):
                    if not (fadapter.differentiable or fadapter.mirror is None):
                        raise NotImplementedError(
                            "Require adapter to be differentiable for nested IRAdapter.\n"
                            "Condition to be differentiable: prodcuers have same device set with consumers\n"
                            f"Failed FullTensor: {ftensor}"
                            f"{graph.debug_tensor_map_str(ftensor)}"
                            f"Failed FullTensor.grad: {ftensor.grad}"
                            f"{bgraph.debug_tensor_map_str(ftensor.grad) if ftensor.grad is not None else None}"
                        )

                badapter: Optional[IRAdapter] = fadapter.mirror

                # skip badapter if it doesn't contain any primitives
                if not fadapter.differentiable and (badapter is not None and len(badapter.prims) == 0):
                    badapter = None

                if (badapter is not None and len(fadapter.prims) == 0 and len(badapter.prims) == 0) or \
                   (badapter is None and len(fadapter.prims) == 0):
                    continue

                # insert forward adapter
                # graph.insert(fadapter, max(producers) + 1)
                if len(fconsumers) > 0:
                    fidx = min(graph.multi_index(fconsumers))
                else:
                    # no consumer: find the last forward node
                    for fidx, node in enumerate(graph.nodes()[::-1]):
                        if node.isfw():
                            fidx = CellPosition(tuple([graph.nnodes - fidx]))
                            break
                graph.insert(fadapter, fidx)
                # setup recompute
                if allow_recompute:
                    if fidx > CellPosition(tuple([0])):
                        prev_node = graph.node(fidx-1)
                        if isinstance(prev_node, (IRFwOperation, IRAdapter)):
                            fadapter.recompute = prev_node.recompute
                if allow_offload:
                    if fidx > CellPosition(tuple([0])):
                        prev_node = graph.node(fidx-1)
                        if isinstance(prev_node, (IRFwOperation, IRAdapter)):
                            fadapter.offload = prev_node.offload

                # insert backward adapter
                if badapter is not None:
                    assert isinstance(badapter, IRAdapter)
                    assert isinstance(bgraph, IRSegment)
                    if len(bproducers) > 0:
                        bidx = max(bgraph.multi_index(bproducers)) + 1
                    else:
                        # no producer: find the first backward node
                        for bidx, node in enumerate(bgraph.nodes()):
                            if not node.isfw(): break
                    bgraph.insert(badapter, bidx)
            _cnt = _cnt + 1
            if _cnt % 100 == 0:
                _logger.info(f'generated {_cnt} activation adapters')
        _logger.info(f'finish generating {_cnt} activation adapters')

        # generate adapter for non-tensor IRObjects (inter-device only)
        # Non-tensor objects are always replicated, so only inter-device
        # transfer (producer devices disjoint from consumer devices) is needed.
        # No backward pass is needed for non-tensor objects.
        # TODO: We separately handle non-tensor objects here
        # because the implementation is quite different from tensor objects,
        # and we also want to avoid regression on tensor adapter generation.
        # In the future, we may want to unify the implementation of tensor and non-tensor adapter generation,
        _obj_cnt = 0
        for fobj in graph.full_objects():
            if isinstance(fobj, IRFullTensor):
                continue

            fpobjects = graph.ptensors(fobj)
            if fobj in input_producer:
                fpobjects = fpobjects + tuple(fop.output(0) for fop in input_producer[fobj])
            fpobjects = expand_devices(fpobjects, producer=True)

            fconsumers = graph.consumers(fobj)
            fcobjects = graph.ctensors(fobj)
            fcobjects = expand_devices(fcobjects, consumer=True)
            if fobj in output_consumer:
                out_fcobjs = tuple(fwop.input(0) for fwop in output_consumer[fobj])
                out_fcobjs = expand_devices(out_fcobjs, consumer=True)
            else:
                out_fcobjs = ()

            if not out_fcobjs and all(isinstance(c, IRDataOperation) for c in fconsumers):
                # skip if all consumers are data operation (dataloader), as they will be automatically handled by the adapter of their input tensors.
                continue

            # We create 1-dim fake full tensor and subtensor for non-tensor objects
            # to reuse the existing adapter generation algorithm for tensor objects.
            # The device attribute of the subtensor's dummy cell is used to
            # indicate the device of the non-tensor object
            fake_ftensor = IRFullTensor((1,), name=f'{fobj.name}_fake_ftensor')
            def _get_fake_subtensor(device: Tuple[int,...]) -> IRSubTensor:
                subtensor = fake_ftensor.tosub()
                # create a dummy cell for device assignment.
                # because we can't assign device attribute to an IRObject.
                subtensor.cell = IRCell(
                    name=f'{fobj.name}_fake_subtensor',
                    signature='dummy',
                    input_length=1, output_length=1
                )
                subtensor.cell.device = device
                return subtensor

            def _index_by_device(obj: IRObject, obj_list: List[IRObject]) -> int:
                for idx, o in enumerate(obj_list):
                    if o.device == obj.device:
                        return idx
                raise ValueError(f"Object {obj} not found in list")

            # Convert the generated adapter prims for fake subtensors back to adapter prims for non-tensor objects.
            # The adapter structure (e.g., prims, input/output ordering) is the same
            # with the adapter for fake subtensors,
            # but the tensor objects in the adapter are replaced by non-tensor objects.
            def _fix_prim(pobjs, cobjs, fptensors, fctensors, prim: IRAdapterPrim) -> IRAdapterPrim:
                from nnscaler.ir.adapter.prim import ObjectMovePrim, MovePrim, BroadcastPrim, ObjectBroadcastPrim
                if isinstance(prim, MovePrim):
                    return ObjectMovePrim(
                        [pobjs[_index_by_device(pi, fptensors)] for pi in prim.inputs()],
                        [cobjs[_index_by_device(pi, fctensors)] for pi in prim.outputs()]
                    )
                elif isinstance(prim, BroadcastPrim):
                    source = pobjs[_index_by_device(prim.input(0), fptensors)]
                    # The source participates in the broadcast even when it is not a consumer.
                    return ObjectBroadcastPrim(
                        [source],
                        [source if pi.device == source.device else cobjs[_index_by_device(pi, fctensors)]
                         for pi in prim.outputs()]
                    )
                else:
                    raise ValueError(f"Not support for prim other than MovePrim and BroadcastPrim for non-tensor objects.\n"
                                     f"Failed prim: {prim}")

            def _fix_adapter(pobjs, cobjs, fptensors, fctensors, adapter: IRAdapter) -> IRAdapter:
                new_adapter = IRAdapter(
                    [pobjs[_index_by_device(pi, fptensors)] for pi in adapter.inputs()],
                    [cobjs[_index_by_device(pi, fctensors)] for pi in adapter.outputs()]
                )
                new_adapter.prims = [_fix_prim(pobjs, cobjs, fptensors, fctensors, prim) for prim in adapter.prims]
                return new_adapter

            fptensors = [_get_fake_subtensor(fpobj.device) for fpobj in fpobjects]
            fctensors = [_get_fake_subtensor(fcobj.device) for fcobj in fcobjects]
            fadapters = []

            # (activation -> activation) generation: generate communication adapters
            # between producer operators and consumer adapters.
            if not skip(fptensors, fctensors):
                fadapter = ConcurrentGener.gen(fptensors, fctensors, [], [], cost_fn)
                if fadapter is not None:
                    fadapters.append(_fix_adapter(fpobjects, fcobjects, fptensors, fctensors, fadapter))

            # (activation -> graph/segment output) generation: generate communication adapters between
            # producer operators and graph/segment output tensors.
            if out_fcobjs:
                fctensors = [_get_fake_subtensor(fcobj.device) for fcobj in out_fcobjs]
                # skip if the output is same with activation tensor
                if set(out_fcobjs) == set(fcobjects) and \
                   set(t.device[0] for t in out_fcobjs) == set(t.device[0] for t in fcobjects):
                    pass
                elif not skip(fptensors, fctensors):
                    fadapter = ConcurrentGener.gen(fptensors, fctensors, [], [], cost_fn)
                    if fadapter is not None:
                        fadapters.append(_fix_adapter(fpobjects, out_fcobjs, fptensors, fctensors, fadapter))

            for fadapter in fadapters:
                if len(fconsumers) > 0:
                    fidx = min(graph.multi_index(fconsumers))
                else:
                    for fidx, node in enumerate(graph.nodes()[::-1]):
                        if node.isfw():
                            fidx = CellPosition(tuple([graph.nnodes - fidx]))
                            break
                graph.insert(fadapter, fidx)
                # no recompute for non-tensor object adapter
                # as they are inter-device only and are inserted in execute plan.
                # instead of inside segment.

            _obj_cnt += 1
        _logger.info(f'finish generating adapters for {_obj_cnt} non-tensor objects')

        return graph

    @staticmethod
    def local_producer_fusion(graph: IRSegment, ftensor: IRFullTensor) -> IRFullTensor:
        """
        Fuse the producer tensors using concat and add.
        This will add a new full tensor by chaging from:
            producer --(ftensor)--> consumer
        to:
            producer --(ftensor)--> fused nodes --(new ftensor)--> consumer

        Recompute policy: if all the producers are recomputed in a same
        recompute group, then the additional generated cat/add are also
        apllied with same recompute region. Otherwise no recompute.

        Args:
            graph (IRSegment): the graph that contains the full tensor
            ftensor (IRFullTensor): the full tensor to be manipulated

        Returns:
            new_ftensor IRFullTensor: the new full tensor. If cannot fuse,
            return the original ftensor.
        """
        if not ftensor.requires_grad: return ftensor

        devtensors: Dict[DeviceID, List[IRSubTensor]] = dict()
        devops: Dict[DeviceID, List[IRCell]] = dict()

        # collect producers for each device
        for ptensor, producer in zip(graph.ptensors(ftensor), graph.producers(ftensor)):
            for devid in ptensor.device:
                if devid not in devtensors:
                    devtensors[devid], devops[devid] = [], []
                devtensors[devid].append(ptensor)
                devops[devid].append(producer)

        require_fusion = any(len(set(ts)) > 1 for ts in devtensors.values())
        if not require_fusion: return ftensor

        new_ftensor = ftensor.like()

        # update consumer
        for ctensor, consumer in zip(graph.ctensors(ftensor), graph.consumers(ftensor)):
            itensor = new_ftensor.select(ctensor.indmap, ctensor.valmap)
            igrad = new_ftensor.grad.select(ctensor.grad.indmap, ctensor.grad.valmap)
            with graph.update(consumer) as consumer:
                consumer.replace_input(ctensor, itensor)
            with graph.mirror.update(consumer.mirror) as bconsumer:
                bconsumer.replace_output(ctensor.grad, igrad)

        for devid in devtensors:
            indmaps = [t.indmap for t in devtensors[devid]]
            valmaps = [t.valmap for t in devtensors[devid]]
            split_dim = len(set(indmaps)) > 1
            split_val = len(set(valmaps)) > 1
            assert not (split_dim and split_val), (
                f"Not support for simutaneously partitioning tensor dimension and tensor value.\n"
                f"{graph.debug_tensor_map_str(ftensor)}"
            )

            node = None
            # get recomput group
            rcid = set(producer.recompute for producer in devops[devid])
            rcid = list(rcid)[0] if len(rcid) == 1 else None
            offload_ids = set(producer.offload for producer in devops[devid])
            offload_id = list(offload_ids)[0] if len(offload_ids) == 1 else None

            # split dimension case
            if split_dim:
                catdim: int = None
                for dim in range(len(ftensor.shape)):
                    dim_maps = [ind[dim] for ind in indmaps]
                    if set(len(dim_maps)) != 1:
                        assert catdim is None, (
                            f"Not support for multi-dim partitioning on local producers.\n"
                            f"{graph.debug_tensor_map_str(ftensor)}"
                        )
                        catdim = dim
                assert catdim is not None
                start_idx = np.array([ind[catdim][0] for ind in indmaps])
                indices = np.argsort(start_idx)
                ptensors = [devtensors[devid][idx] for idx in indices]
                try:
                    otensor = ptensors[0]
                    for t in ptensors[1:]:
                        otensor = otensor.concat(t, dim=catdim)
                except Exception as e:
                    raise RuntimeError(
                        f"Device {devid}: Fail to concat local produced tensors on dimension: {catdim}\n"
                        f"Users can try to adjust node ordering to meet with concat order.\n"
                        f"{graph.debug_tensor_map_str(ftensor)}"
                    )
                # set concat input / output
                node = Cat(ptensors, dim=catdim)
                node.set_output(0, new_ftensor.select(otensor.indmap, otensor.valmap))
                # set gradient
                for idx, ptensor in enumerate(ptensors):
                    node.input(idx).grad = ftensor.grad.select(ptensor.indmap, (0,1))
                node.output(0).grad = new_ftensor.grad.select(otensor.indmap, (0,1))

            # split value case
            if split_val:
                # reverse to meet with add order
                ptensors = devtensors[devid]
                try:
                    nchunks = [t.valmap[1] for t in ptensors]
                    if len(set(nchunks)) == 1:
                        otensor = ptensors[0].accum(ptensors[1:])
                    else:
                        # the add order is to adapt with ordering valmap ordering: (3/4) (2/4) (0/2)
                        ptensors = ptensors[::-1]
                        otensor = ptensors[0]
                        for t in ptensors[1:]:
                            otensor = otensor.accum(t)
                except Exception as e:
                    raise RuntimeError(
                        f"Device {devid}: Fail to accum local produced tensors\n"
                        f"Users can try to adjust node ordering to meet with accum order\n"
                        f"{graph.debug_tensor_map_str(ftensor)}"
                    )

                # === Optimization: quick accumulation to early release tensor
                lhs, rhs = ptensors[0], None
                for ptensor in ptensors[1:]:
                    rhs = ptensor
                    output = ftensor.like().select(ptensors[0].indmap, (0,1))
                    node = Accum(lhs, rhs)
                    node.set_output(0, output)
                    node.device = devid
                    node.recompute = rcid
                    node.offload = offload_id
                    graph.insert(node, graph.index(ptensor.cell) + 1)
                    lhs = output
                # remove last node for adaptation
                graph.remove(node)

                # === Orignal way to at alst release tensor
                # node = Accum(*ptensors)
                # # set gradient
                # for idx, ptensor in enumerate(ptensors):
                #     node.input(idx).grad = ftensor.grad.select(ptensor.indmap, (0,1))

                # set output
                node.set_output(0, new_ftensor.select(otensor.indmap, otensor.valmap))
                node.output(0).grad = new_ftensor.grad.select(otensor.indmap, (0,1))

            # no need for fusion, change the producer output to new tensor
            if node is None:
                for ptensor, producer in zip(devtensors[devid], devops[devid]):
                    otensor = new_ftensor.select(ptensor.indmap, ptensor.valmap)
                    ograd = new_ftensor.grad.select(ptensor.grad.indmap, ptensor.grad.valmap)
                    with graph.update(producer):
                        producer.replace_output(ptensor, otensor)
                        for t in producer.find(otensor):
                            t.grad = ograd
                    with graph.mirror.update(producer.mirror) as bproducer:
                        bproducer.replace_input(ptensor.grad, ograd)
            else:
                node.device = devid
                node.recompute = rcid
                node.offload = offload_id
                # insert
                max_fid = max(graph.index(producer) for producer in devops[devid])
                graph.finsert(node, max_fid + 1)

        return new_ftensor

    @staticmethod
    def local_consumer_multiref(graph: IRSegment, ftensor: IRFullTensor):
        """!
        If a device have a same sub-tensor to be consumed multiple times,
        then create a multiref forward node for it to make
        each sub-tensor to be consumed only once in each device.

        producer -> consumers[0,1]

        producer -> multiref -> consumer[0]
                        |-----> consumer[1]

        Args:
            graph (IRSegment): the graph that contains the full tensor
            ftensor (IRFullTensor): the full tensor to be manipulated

        Returns:
            None: the graph is modified inplace.
        """
        if not ftensor.requires_grad: return

        devtensors : Dict[DeviceID, List[IRSubTensor]] = dict()
        devops : Dict[DeviceID, List[IRCell]] = dict()

        # collect consumer of each device
        for ctensor, consumer in zip(graph.ctensors(ftensor), graph.consumers(ftensor)):
            if consumer.mirror is None: continue
            for devid in ctensor.device:
                devtensors.setdefault(devid, []).append(ctensor)
                devops.setdefault(devid, []).append(consumer)
                assert devtensors[devid][0] == ctensor, (
                    f"Detect that a full tensor is partitioned differently on a device.\n"
                    f"To avoid this, need call graph.multiref before graph transformation.\n"
                    f"{graph.debug_tensor_map_str(ftensor)}"
                )

        require_multiref = any(len(ops) > 1 for ops in devops.values())
        if not require_multiref: return

        for devid in devtensors:
            grads: List[IRSubTensor] = [t.grad for t in devtensors[devid]][::-1]
            try:
                nchunks = [grad.valmap[1] for grad in grads]
                if len(set(nchunks)) == 1:
                    accum_grad = grads[0].accum(grads[1:])
                else:
                    # the add order is to adapt with ordering valmap ordering: (3/4) (2/4) (0/2)
                    accum_grad = grads[0]
                    for grad in grads[1:]:
                        accum_grad = accum_grad.accum(grad)
            except Exception as e:
                raise RuntimeError(
                    f"Device {devid}: Fail to accumulate local gradient: {ftensor.grad}\n"
                    f"Error information: {str(e)}\n"
                    f"Users can try:\n"
                    f"  1) Replicate all operators whose inputs have multi-consumed tensors\n"
                    f"  2) Partition all operators whose inputs have multi-consumed tensors\n"
                    f"  3) Call graph.multiref to divide tensors with different partition strategies\n"
                    f"{graph.debug_tensor_map_str(ftensor)}"
                    f"{graph.mirror.debug_tensor_map_str(ftensor.grad)}"
                )

            multiref = MultiRef(devtensors[devid][0], len(grads))
            multiref.comment = 'created at IRAdapterGener:local_consumer_multiref'
            # set input gradient
            multiref.input(0).grad = accum_grad
            # set output and its gradient
            for idx, ctensor in enumerate(devtensors[devid]):
                new_ftensor = ctensor.parent.like()
                otensor = new_ftensor.select(ctensor.indmap, (0,1))
                multiref.set_output(idx, otensor)
                multiref.output(idx).grad = new_ftensor.grad.select(ctensor.indmap, (0,1))
                # set corresponding consumer input and its backward
                consumer = devops[devid][idx]
                with graph.update(consumer):
                    consumer.replace_input(ctensor, otensor)
                    for t in consumer.find(otensor):
                        t.grad = new_ftensor.grad.select(ctensor.indmap, (0,1))
                with graph.mirror.update(consumer.mirror) as bconsumer:
                    bconsumer.replace_output(
                        ctensor.grad, new_ftensor.grad.select(ctensor.indmap, (0,1)))
            # insert multiref
            multiref.device = devid
            min_fidx = min(graph.index(consumer) for consumer in devops[devid])
            # set recompute id
            multiref.recompute = graph.node(min_fidx).recompute
            multiref.offload = graph.node(min_fidx).offload
            graph.finsert(multiref, min_fidx)

    @staticmethod
    def _shape_read_multiref_shards(
        graph: IRSegment, multiref: IRFwOperation
    ) -> List[Tuple[Tuple[int, ...], IRSubTensor]]:
        """When `multiref` has no local producer in `graph` (e.g. a weight/buffer or cross-stage
        segment input) and at least one output is only consumed by shape reads, align `multiref`
        with the per-device shard consumed by its non-shape-read consumers instead of replicating
        the full tensor on every device."""
        ftensor: IRFullTensor = multiref.input(0).parent
        outs = multiref.outputs()
        has_shape_only_out = False
        all_devs: Set[int] = set()
        dev_shards: Dict[int, IRSubTensor] = {}

        for out in outs:
            if not isinstance(out, IRSubTensor):
                return []
            consumers = graph.consumers(out.parent)
            ctensors = graph.ctensors(out.parent)
            if not consumers:
                continue
            if all(IRAdapterGener._is_shape_read(c) for c in consumers):
                has_shape_only_out = True
                for c in consumers:
                    all_devs.update(c.device)
                continue
            for ct, c in zip(ctensors, consumers):
                if IRAdapterGener._is_shape_read(c):
                    all_devs.update(c.device)
                    continue
                if len(ct.device) != 1:
                    return []
                if out.grad is not None and (ct.grad is None or ct.grad.valmap != (0, 1)):
                    return []
                devid = ct.device[0]
                all_devs.add(devid)
                cand = ftensor.select(ct.indmap, ct.valmap)
                if devid in dev_shards and dev_shards[devid] != cand:
                    return []
                dev_shards[devid] = cand

        if not has_shape_only_out or not all_devs or set(dev_shards.keys()) != all_devs:
            return []
        full_sub = ftensor.tosub()
        if all(s == full_sub for s in dev_shards.values()):
            return []
        for s in dev_shards.values():
            if len(s.shape) != len(ftensor.shape) or any(d == 0 or f % d != 0 for d, f in zip(s.shape, ftensor.shape)):
                return []

        in_grad = multiref.input(0).grad
        result: List[Tuple[Tuple[int, ...], IRSubTensor]] = []
        for devid in sorted(all_devs):
            shard = dev_shards[devid]
            if in_grad is not None:
                shard.grad = in_grad.parent.select(shard.indmap, in_grad.valmap)
            result.append(((devid,), shard))
        return result

    @staticmethod
    def autoref(graph: IRSegment) -> IRGraph:
        """
        Automatically transform inserted multiref.
        Multiref is transformed to align with the output tensors on each device.

        Args:
            graph (IRGraph): the graph to be transformed

        Returns:
            graph (IRGraph): the graph with transformed multiref
        """
        for multiref in graph.select(name='multiref', flatten=False):
            # setup recompute
            idx = graph.index(multiref).indices[0]
            recompute = None
            offload = None
            neighbor = graph.node(idx-1) if idx > 0 else graph.node(idx+1)
            if isinstance(neighbor, IRFwOperation):
                recompute = neighbor.recompute
                offload = neighbor.offload

            ftensor: IRFullTensor = multiref.input(0).parent
            multirefs = []
            # by default follow producer transformation strategy
            ptensors = graph.ptensors(ftensor)
            dev_ptensors: List[Tuple[Tuple[int, ...], IRSubTensor]] = [
                (t.device, t) for t in sorted(ptensors, key=lambda t: t.device[0])
            ] if len(ptensors) > 0 else IRAdapterGener._shape_read_multiref_shards(graph, multiref)
            if len(dev_ptensors) > 0:
                # In order to generate correct adapters for multiref, we need to
                # ensure Multirefs below is ordered by devices, which is aligned
                # with consumer operators.
                for dev, tensor in dev_ptensors:
                    mr = MultiRef(tensor, len(multiref.outputs()))
                    mr.comment = f'create at IRAdapterGener:autoref, comment before transformation: {multiref.comment}'
                    mr.input(0).grad = tensor.grad
                    for idx, out in enumerate(multiref.outputs()):
                        output = out.parent.select(tensor.indmap, tensor.valmap)
                        if out.grad is not None:
                            output.grad = out.grad.parent.select(tensor.indmap, (0,1))
                        mr.set_output(idx, output)
                    mr.device = dev
                    mr.recompute = recompute
                    mr.offload = offload
                    multirefs.append(mr)
            # otherwise replicate: usually for weight / graph inputs
            else:
                devices = set()
                for otensor in multiref.outputs():
                    ftensor = otensor.parent
                    for consumer in graph.consumers(ftensor):
                        devices.update(consumer.device)
                devices = sorted(devices)
                for devid in devices:
                    mr = multiref.replicate()
                    mr.device = devid
                    mr.recompute = recompute
                    mr.offload = offload
                    multirefs.append(mr)
            assert len(multirefs) > 0
            # remove original multiref
            fidx = graph.remove(multiref)
            if multiref.mirror is not None:
                graph.mirror.remove(multiref.mirror)
            # insert multirefs
            req_bw = multiref.mirror is not None
            for ofst, multiref in enumerate(multirefs):
                if req_bw:
                    graph.finsert(multiref, fidx + ofst)
                else:
                    graph.insert(multiref, fidx + ofst)
        for segment in graph.select(ntype=IRSegment, flatten=False):
            if not segment.isfw(): continue
            IRAdapterGener.autoref(segment)
        return graph

    @staticmethod
    def fusion(graph: IRSegment) -> IRSegment:
        """
        Fuse consecutive adapters into one
        """
        fadapters, badapters = [], []
        for adapter in graph.nodes():
            if isinstance(adapter, IRAdapter) and adapter.isfw() and not adapter.differentiable:
                fadapters.append(adapter)
                if adapter.mirror is not None:
                    badapters.append(adapter.mirror)
                    # badapters.insert(0, adapter.mirror)
            else:
                if len(fadapters) > 1:
                    # reorder adapter to match output of segment. This is temporally
                    # necessary for pipeline scheduling with multiple output.
                    ftids = np.array([fadapter.input(0).parent.tid for fadapter in fadapters])
                    indices = np.argsort(ftids)
                    fadapters = [fadapters[idx] for idx in indices]
                    if len(badapters) > 0:
                        badapters = [badapters[idx] for idx in indices]
                    # insert fused fadapter
                    fused_fadapter = IRAdapter.merge(fadapters)
                    for adapter in fadapters:
                        idx = graph.remove(adapter)
                    graph.insert(fused_fadapter, idx)
                    # insert fused badapter
                    fused_badapter = IRAdapter.merge(badapters) if len(badapters) > 0 else None
                    for adapter in badapters:
                        idx = graph.remove(adapter)
                    if fused_badapter is not None:
                        graph.insert(fused_badapter, idx)
                    IRCell.make_pair(fused_fadapter, fused_badapter)
                fadapters, badapters = [], []

        for segment in graph.nodes():
            if isinstance(segment, IRSegment) and segment.isfw():
                IRAdapterGener.fusion(segment)

        return graph

    @staticmethod
    def tensor_merge(tensors: List[IRSubTensor], target: Optional[IRSubTensor] = None) -> List[Tuple[str, List, IRSubTensor]]:
        """
        Merge sub-tensors into one tensor or stop right after gets target tensor.

        Merge primtiives:
            "sum: output = sum(inputs)"
            "cat: output = cat(inputs, dim: int)

        @param tensors List[IRSubTensor]: list of tensors
        @param target Optional[IRSubTensor]: the target tensor (default None).

        @return primitives List[Tuple[str, List, IRSubTensor]]:
            List primitives of in forms of (op, inputs, outputs)
        """
        prims = []
        tensors = [t for t in tensors]
        while len(tensors) > 1:
            out = None
            for t1, t2 in itertools.combinations(tensors, 2):
                # try concat
                catdim = t1.catdim(t2)
                if catdim is not None:
                    tensors = [t1, t2] if t1.indmap[catdim][0] < t2.indmap[catdim][0] else [t2, t1]
                    out = tensors[0].concat(tensors[1], dim=catdim)
                    prims.append(('cat', tensors + [catdim], out))
                    break
                # try summation
                if t1.accumable(t2):
                    out = t1.accum(t2)
                    prims.append(('sum', [t1, t2], out))
                    break
            if out is not None:
                tensors.remove(t1)
                tensors.remove(t2)
                tensors.append(out)
                if target is not None and out == target: break
            else:
                remain = '\n\t'.join(t.extra_repr() for t in tensors)
                sprims = '\n\t'.join(repr(p) for p in prims)
                raise RuntimeError(
                    f"Fail to merge tensors into one tensor or cannot match with target.\n"
                    f"Remain Tensor:\n\t{remain}\n"
                    f"Existing primitives:\n\t{sprims}\n"
                )
        return prims
