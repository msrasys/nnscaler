#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from collections import defaultdict
import logging
from typing import Any, Optional
from nnscaler.graph.function.dimops import IRDimops
from nnscaler.graph.function.pyfunc import IRPyFunc
from nnscaler.graph.parser.register import CustomizedOps, apply_shape_fn
from nnscaler.ir.cten import IR, IRObject, IRTensor, ValueTrack, SymExpr
from nnscaler.ir.operator import IRFwOperation


_logger = logging.getLogger(__name__)


# Unregistered functions whose output lengths depend on the input data,
# so their outputs are dynamic even with constant inputs.
# Otherwise e.g. `torch.zeros(torch.unique(x).size(0))` is folded with the traced length,
# while the equivalent registered ops (e.g. `x[x > 0]`, `torch.nonzero`) are handled with '?'.
# TODO: regiseter these functions in `function.py`
_DATA_DEPENDENT_SHAPE_FUNCS = {
    f'{prefix}.{name}'
    for prefix in ('torch', 'torch.Tensor')
    for name in ('masked_select', 'unique', 'unique_consecutive', 'argwhere', 'bincount', 'repeat_interleave')
} | {'torch.functional.unique', 'torch.functional.unique_consecutive'}


class _TensorItem:
    """An item of a tensor in an iteration (see `ValueTracker._track_iteration`)."""
    def __init__(self, tensor: IRTensor):
        self.tensor = tensor


def _shape_source_tracks(obj: IRObject) -> list[ValueTrack]:
    """Tracks that can affect an output shape through `obj` (a tensor or IRObject input).

    1. A tensor gives the tracks of its dims.
    2. A wrapped graph input container (e.g. `batch = {'x': IRTensor, 'n': IRObject}`)
       gives the tracks of its elements instead of the container's own track.
    3. Any leaf IRObject gives its own track.
    """
    if isinstance(obj, IRTensor):
        return list(obj.dim_tracks)
    if IR.contains_object(obj.value):
        return [t for child in IR.get_objects(obj.value) for t in _shape_source_tracks(child)]
    return [obj.value_track]


class ValueTracker:
    """
    Example:
    >>> vt = ValueTracker()
    >>> vt.track_value(input1)
    >>> vt.track_value(input2)
    >>> ...
    >>> vt.track_nodes([node1])
    >>> vt.track_nodes([node2])
    >>> vt.untrack_node(node2)  # when node2 is folded
    >>> vt.track_nodes([node3])
    >>> ...
    >>> vt.complete_tracking([node1, node3, ...])  # pass all tracked nodes here
    """
    def __init__(self):
        # value_id -> ValueTrack
        # Please note some ValueTracks may be merged together (from annotation)
        # So the key can be different from the id of the ValueTrack
        self._vtm: dict[int, ValueTrack] = {}
        self._equiv_value_ids: dict[int, set[int]] = {}
        # store removed value ids
        # used to delay the removal of value tracks in deps
        self._removed_value_ids: set[int] = set()
        # representative value ids of equivalence classes already warned
        # for a dynamic input being equal to a constant
        self._warned_value_ids: set[int] = set()
        # value_id -> {id(obj): obj} for tracked IRObjects currently referencing it,
        # keyed by Python object identity because `IRObject.__hash__` uses `tid`
        # while `IRCell.set_input`/`set_output` create shallow `copy.copy` instances.
        self._objs_by_vid: dict[int, dict[int, IRObject]] = defaultdict(dict)
        # tid of an iterator from `builtins.iter` -> the items not taken by `builtins.next` yet
        self._iter_items: dict[int, list[Any]] = {}

    def is_tracked(self, value_id: int) -> bool:
        return value_id in self._vtm

    def _add_track_value(self, value: ValueTrack):
        if value.value_id not in self._vtm:
            # always use the updated value track in self._vtm
            self._vtm[value.value_id] = value

        if value.value_id not in self._equiv_value_ids:
            self._equiv_value_ids[value.value_id] = {value.value_id}

    def track_values(self, objs: list[Any]) -> set[int]:
        """
        Track the value tracks of the given objects.
        Args:
            objs (list[Any]): the objects to be tracked
        Returns:
            set[int]: the set of value ids tracked
        """
        value_ids = set()
        for obj in objs:
            value_ids.update(self._track_value(obj))
        return value_ids

    def _track_value(self, value: Any):
        for obj in IR.get_objects(value):
            if isinstance(obj, IRTensor):
                for dt in obj.dim_tracks:
                    self._add_track_value(dt)
                    self._objs_by_vid[dt.value_id][id(obj)] = obj
                    yield dt.value_id
            else:
                assert isinstance(obj, IRObject)
                self._add_track_value(obj.value_track)
                self._objs_by_vid[obj.value_track.value_id][id(obj)] = obj
                yield obj.value_track.value_id

    def _update_track_value(self, obj: IRObject):
        if isinstance(obj, IRTensor):
            obj.dim_tracks = [self._remap_sym_expr(self._vtm[dt.value_id]) for dt in obj.dim_tracks]
        else:
            assert isinstance(obj, IRObject)
            obj.value_track = self._remap_sym_expr(self._vtm[obj.value_track.value_id])

    def _remap_sym_expr(self, vt: ValueTrack) -> ValueTrack:
        """Refer to the representatives of merged tracks in `vt.sym_expr`.

        Otherwise the expression no longer matches the tracks of the dims it is equal to,
        which only makes view / reshape more conservative.
        """
        def _remap(e):
            if isinstance(e, str) and e.startswith('#'):
                vid = int(e[1:])
                return f'#{self._vtm[vid].value_id if vid in self._vtm else vid}'
            if isinstance(e, tuple):
                return (e[0], _remap(e[1]), _remap(e[2]))
            return e

        if vt.sym_expr is not None:
            vt.sym_expr = _remap(vt.sym_expr)
        return vt

    def _is_provable_constant(
        self,
        vt: ValueTrack,
        _visiting: Optional[set[int]] = None,
        _proved: Optional[set[int]] = None,
    ) -> bool:
        """Whether `vt` is proved constant: either a root constant (`deps == []`)
        or derived exclusively from provable constants (excluding unresolved `deps is None` defaults).
        """
        if not vt.is_constant or vt.deps is None:
            return False
        if not vt.deps:
            return True
        proved = set() if _proved is None else _proved
        if vt.value_id in proved:
            return True
        visiting = set() if _visiting is None else _visiting
        # detect cycles in the dependency graph to avoid infinite recursion
        # If we encounter a cycle, we cannot prove it constant, so return False immediately.
        if vt.value_id in visiting:
            return False
        visiting.add(vt.value_id)
        try:
            res = all(self._is_provable_constant(self._vtm[d], visiting, proved) for d in vt.deps)
        finally:
            visiting.remove(vt.value_id)
        if res:
            proved.add(vt.value_id)
        return res

    def _update_constness(self, obj: IRObject):
        # A value declared dynamic by a graph input always stays dynamic,
        # even if some code path has set it constant.
        tracks = obj.dim_tracks if isinstance(obj, IRTensor) else [obj.value_track]
        for vt in tracks:
            vt.is_constant = not vt.is_dynamic_input and vt.is_constant \
                and all(self._vtm[dep].is_constant for dep in vt.deps or [])
            if vt.is_constant:
                vt.sym_expr = None

    def track_nodes(self, nodes: list[IRFwOperation]):
        """
        Track the value tracks of the input and output objects in the given nodes.
        Here we assume the nodes are topologically sorted.

        Args:
            nodes (list[IRFwOperation]): the nodes to be tracked
        """
        for node in nodes:
            self._track_node(node)

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A443 [held] No batch-derived output dim of the common shape ops is marked constant
    # - A579 [held] Every output dim whose runtime length follows a mark_dynamic dim is tracked
    #   non-constant (except case-3 IRPyFunc kwargs, already reported)
    def _track_node(self, node: IRFwOperation):
        # collect all involved value ids from node
        node_value_ids = set()
        for obj in node.iobjs():
            node_value_ids.update(self._track_value(obj))
            # Sync fresh `copy.copy` inputs from `self.frame` (e.g. parameters/buffers
            # created in `_parse_prim_get_attr_node` without entering `_objs_by_vid`).
            self._update_track_value(obj)
        if isinstance(node, IRDimops) and node.signature in CustomizedOps.kOpShapeFn:
            apply_shape_fn(CustomizedOps.kOpShapeFn[node.signature], node)
        out_value_ids = set()
        for obj in node.oobjs():
            out_value_ids.update(self._track_value(obj))
        node_value_ids.update(out_value_ids)

        # Collect extra value tracks from dimops,
        # and conservatively mark outputs of unregistered ops as dynamic when any input carries a dynamic track.
        # IRDimops: use annotation
        # IRPyFunc: will maintain the tracks of its non-tensor outputs in function.py,
        #   but its tensor outputs (e.g. from an unregistered python function on tensors) have none,
        #   so they are handled as unregistered ops below.
        #   Otherwise an unregistered op like `torch.linalg.norm(x)` on a tensor with a dynamic dim
        #   gives an output with only constant dims.
        # Others (including unregistered ops) will be tracked conservatively based on its inputs:
        # their outputs are dynamic only when an input is dynamic.
        # Ops whose output shapes depend on input data are dynamic even with constant inputs:
        # known torch functions in `_DATA_DEPENDENT_SHAPE_FUNCS`,
        # and custom ones should be registered with `nnscaler.register_op(..., data_dependent_shape=True)`.
        if self._track_iteration(node):
            pass
        elif isinstance(node, IRDimops):
            self._track_dims(node)
        elif out_tensors := [obj for obj in node.oobjs() if isinstance(obj, IRTensor)]:
            # Non-tensor IRObject outputs maintain their own tracks in `function.py`;
            # only output tensors are tracked conservatively here.
            data_dependent = getattr(node, 'signature', None) in _DATA_DEPENDENT_SHAPE_FUNCS
            in_tracks = self._collect_input_tracks(node)
            dyn_in_ids = list({dt.value_id for dt in in_tracks if not dt.is_constant})
            if dyn_in_ids or data_dependent:
                in_ids = {dt.value_id for dt in in_tracks}
                for t in out_tensors:
                    for dt in t.dim_tracks:
                        self._add_track_value(dt)
                        dt = self._vtm[dt.value_id]
                        # leave tracks shared with inputs unchanged (same as `_mark_unknown_dim`)
                        if dt.deps is None and dt.value_id not in in_ids:
                            dt.deps = list(dyn_in_ids)
                            dt.is_constant = False

        # merge equivalent value tracks together
        done_value_ids = set()
        merged_objs: dict[int, IRObject] = {}
        for value_id in node_value_ids:
            equiv_ids = self._equiv_value_ids[value_id]

            min_value_id = min(equiv_ids)
            if min_value_id in done_value_ids:
                continue
            done_value_ids.add(min_value_id)

            # use the smallest id as the representative
            rep_one = self._vtm[min_value_id]
            # Constness of an equivalence class, in order of precedence:
            # 1. A value declared dynamic by a graph input (`is_dynamic_input`) always stays dynamic,
            #    so the whole class is dynamic.
            # 2. Otherwise, equivalent values are equal at runtime,
            #    so a value equal to a provable constant is constant as well.
            #    A provable constant is either a root constant (`deps == []`:
            #    a static graph input dim, a parameter / buffer dim, or a number in an annotation)
            #    or derived exclusively from provable constants.
            #    A constant with unknown dependencies (`deps is None`) is only a default and does not count.
            #    Without this, one unregistered op (whose outputs are conservatively dynamic)
            #    turns e.g. the hidden dim of the whole residual stream and the weights dynamic,
            #    which blocks partitioning on them.
            # 3. Otherwise, the class is dynamic if any value is dynamic.
            # Equivalence from broadcasting elementwise ops relies on the assumption
            # that a dim traced longer than 1 is not 1 at runtime (see `_broadcast_dim` in function.py).
            # E.g. for `x + table` with an inferred dynamic `x` dim (e.g. from `[:, :-1]`)
            # traced with the same length as a constant `table` dim,
            # both dims share one identifier, and the `x` dim is made constant by rule 2,
            # as it must equal the `table` dim unless it broadcasts as 1.
            # (A dim marked by `mark_dynamic` stays dynamic by rule 1.)
            had_const = any(vid not in out_value_ids and self._vtm[vid].is_constant for vid in equiv_ids)
            has_dynamic_input = any(self._vtm[vid].is_dynamic_input for vid in equiv_ids)
            has_provable_constant = any(self._is_provable_constant(self._vtm[vid]) for vid in equiv_ids)
            for vid in equiv_ids:
                if vid == min_value_id or self._vtm[vid] is rep_one:
                    continue
                # TODO: how we merge dependencies?
                # current we take union (Union may be too strict)
                if rep_one.deps is None:
                    if self._vtm[vid].deps is not None:
                        rep_one.deps = [d for d in self._vtm[vid].deps if d not in equiv_ids]
                elif self._vtm[vid].deps is not None:
                    # deps can still have duplicates here
                    # because merging of the rest value tracks haven't been done yet
                    # NOTE:
                    # 1. this duplication is temporary,
                    # Duplicated value ids will be removed when we touch the same value track again
                    # in future track_nodes call.
                    # 2. duplication is not harmful for correctness
                    rep_one.deps = list(
                        set(rep_one.deps)
                        .union(self._vtm[vid].deps)
                        .difference(self._removed_value_ids)
                        .difference(equiv_ids)
                    )
                rep_one.is_constant = rep_one.is_constant and self._vtm[vid].is_constant
                if rep_one.sym_expr is None and not SymExpr.refers_to(self._vtm[vid].sym_expr, equiv_ids):
                    # An expression of a member referring to the class itself is not a definition of it,
                    # e.g. `conv(x) + x` makes x's dim s equal to the conv output dim with `(s - 1) + 1`.
                    rep_one.sym_expr = self._vtm[vid].sym_expr
                self._vtm[vid] = rep_one
            if has_dynamic_input:
                rep_one.is_dynamic_input = True
                rep_one.is_constant = False
                if has_provable_constant and min_value_id not in self._warned_value_ids:
                    self._warned_value_ids.add(min_value_id)
                    self._warn_dynamic_input_equals_constant([node])
            elif has_provable_constant and not rep_one.is_constant:
                # The dependencies of the dynamic members are dropped,
                # otherwise `_update_constness` would make it dynamic again.
                # when rep_one.is_constant is already True,
                # we assume `deps` are correct, so we don't clear them here.
                # but when rep_one.is_constant is False,
                # but we find it is provably constant,
                # we assume `deps` are incorrect, so we clear them here.
                rep_one.is_constant = True
                rep_one.deps = []
                rep_one.sym_expr = None
            if had_const and not rep_one.is_constant and min_value_id not in self._warned_value_ids:
                self._warned_value_ids.add(min_value_id)
                _logger.warning(
                    f'A previously constant dimension/value became dynamic at:\n'
                    f'  {node.signature}: {node.comment or "<unknown location>"}\n'
                    'Earlier derived tracks or symbolic expressions may be stale. '
                    'Check whether an upstream input or custom op is missing `mark_dynamic` or `data_dependent_shape=True`.'
                )
            for vid in equiv_ids:
                if vid != min_value_id and vid in self._objs_by_vid:
                    objs = self._objs_by_vid.pop(vid)
                    self._objs_by_vid[min_value_id].update(objs)
                    merged_objs.update(objs)

        for obj in merged_objs.values():
            self._update_track_value(obj)

        self._propagate_tracks([node])

    @staticmethod
    def _warn_dynamic_input_equals_constant(nodes: list[IRFwOperation]):
        # The parser tracks one node at a time,
        # so the nodes here are the ones that made the values equivalent.
        locations = '\n'.join(f'  {node.signature}: {node.comment or "<unknown location>"}' for node in nodes)
        _logger.warning(
            'A value declared dynamic (by `mark_dynamic` or as a non-tensor graph input) '
            'is found equal to a constant, e.g. a parameter dimension, at:\n'
            f'{locations}\n'
            'It is kept dynamic, so the equal dimensions (including parameter dimensions) are dynamic as well, '
            'which can restrict partitioning. '
            'Please check whether the value is really dynamic.'
        )

    def untrack_node(self, node: IRFwOperation):
        """
        Untrack the value tracks of output objects in the given node.
        This function is used when we fold a node from the graph.

        Args:
            node (IRFwOperation): the node to be untracked
        """
        input_value_ids = set()

        def _collect(obj):
            if isinstance(obj, IRTensor):
                for dt in obj.dim_tracks:
                    input_value_ids.add(dt.value_id)
            else:
                assert isinstance(obj, IRObject)
                input_value_ids.add(obj.value_track.value_id)
                # Objects held by a wrapped graph input (e.g. `batch['x']` where `batch` is a dict input)
                # are inputs as well: an output can share their tracks,
                # which must not be removed if the node is constant-folded.
                for held in IR.get_objects(obj.value):
                    _collect(held)

        for obj in node.iobjs():
            _collect(obj)

        for obj in node.oobjs():
            # we can only remove value tracks that are not used by inputs
            tracks = obj.dim_tracks if isinstance(obj, IRTensor) else [obj.value_track]
            for vt in tracks:
                if vt.value_id not in input_value_ids:
                    self._removed_value_ids.add(vt.value_id)

    def complete_tracking(self, nodes: list[IRFwOperation]):
        """
        Complete the tracking process.
        Should be called after all nodes are tracked.
        """
        # remove all removed value ids for vtm
        # note we don't remove them from equivalence classes
        for removed_id in self._removed_value_ids:
            if self._vtm[removed_id].value_id == removed_id \
                and (new_equiv_cls := self._equiv_value_ids[removed_id].difference(self._removed_value_ids)):
                # change the representative value id of this equivalence class
                # NOTE:
                # In current usage, code should not reach here.
                # As we remove value tracks only for constant irobjects,
                # and all equivalent value tracks should be removed together.
                self._vtm[removed_id].value_id = min(new_equiv_cls)
            self._vtm.pop(removed_id, None)

        # replace dependencies with their representative value tracks
        # which can introduce some duplicates
        # So we use `set` to further dedup dependencies
        for vt in self._vtm.values():
            if vt.deps is not None:
                vt.deps = list(set(
                    self._vtm[d].value_id for d in vt.deps
                    if d not in self._removed_value_ids
                ))

        self._propagate_tracks(nodes)

    def _propagate_tracks(self, nodes: list[IRFwOperation]):
        """
        Update value tracks and constantness information of the input and output objects
        in the given nodes.
        """
        # propagate the merged value tracks back to nodes
        for node in nodes:
            for obj in node.iobjs():
                self._update_track_value(obj)
            for obj in node.oobjs():
                self._update_track_value(obj)

        # propagate the constantness information back to nodes
        for node in nodes:
            for obj in node.iobjs():
                self._update_constness(obj)
            for obj in node.oobjs():
                self._update_constness(obj)

    def _track_iteration(self, node: IRFwOperation) -> bool:
        """Relate the items taken by `next` from an iterator to the items it iterates.

        A loop like `for t in x.unbind(2)` (or over a tuple input like `past_key_values`,
        a tensor like `for row in x`, or `reversed(...)` of them)
        gives `next` outputs that are new values from tracing, related to nothing,
        and would be taken as constant.
        The items are taken in order, as the loop is unrolled by tracing.
        An item of a tensor is a slice of its first dim, which has the other dims.

        Returns:
            bool: whether the node is tracked here.
        """
        sig = getattr(node, 'signature', None)
        # create iterator via `iter(obj)` or `reversed(obj)`
        if sig in ('builtins.iter', 'builtins.reversed') and len(node.inputs()) == 1 and len(node.outputs()) == 1:
            items = self._iterated_items(node.input(0))
            if items is not None and isinstance(node.output(0), IRObject):
                # an iterator of an iterator (e.g. `iter(reversed(x))`) takes the same items
                self._iter_items[node.output(0).tid] = items[::-1] if sig == 'builtins.reversed' else items
            return True
        if sig != 'builtins.next' or not node.inputs() or len(node.outputs()) != 1:
            return False

        # handle `next(iterator)` to relate the output to the iterated items
        # `it` is the iterator object passed to `next`.
        it = node.input(0)
        items = self._iter_items.get(it.tid) if isinstance(it, IRObject) else None
        if not items:
            return False
        item = items.pop(0)
        if isinstance(item, _TensorItem):
            # the item has the dims of the tensor except the first one
            out = node.output(0)
            # defensively check
            if isinstance(out, IRTensor) and len(out.shape) == len(item.tensor.shape) - 1:
                for sdt, ddt in zip(item.tensor.dim_tracks[1:], out.dim_tracks):
                    self._link_tracks(sdt, ddt)
        else:
            self._link_equal(item, node.output(0))
        return True

    def _iterated_items(self, obj: Any) -> Optional[list[Any]]:
        """The items iterated by `iter(obj)` (or `reversed(obj)`), None if unknown.

        The list is shared with the iterator `obj` itself, which yields the same items.
        """
        if isinstance(obj, IRTensor):
            return [_TensorItem(obj)] * obj.shape[0] if obj.shape else None
        if isinstance(obj, IRObject) and obj.tid in self._iter_items:  # iter of iter (i.e. `reversed(iter(x))`)
            return self._iter_items[obj.tid]
        items = obj.value if isinstance(obj, IRObject) else obj
        return list(items) if isinstance(items, (list, tuple)) else None

    def _link_tracks(self, t1: ValueTrack, t2: ValueTrack):
        self._add_track_value(t1)
        self._add_track_value(t2)
        self._add_equiv_value(t1.value_id, t2.value_id)

    def _link_equal(self, src: Any, dst: Any):
        """Make the tracks of `dst` equivalent to the tracks of `src`, a value with the same structure."""
        if isinstance(src, IRTensor) and isinstance(dst, IRTensor):
            if src.shape == dst.shape:
                for sdt, ddt in zip(src.dim_tracks, dst.dim_tracks):
                    self._link_tracks(sdt, ddt)
            return
        if IR.is_object(src) and IR.is_object(dst):
            self._link_tracks(src.value_track, dst.value_track)
        if IR.is_object(src):
            src = src.value
        if IR.is_object(dst):
            dst = dst.value
        if isinstance(src, (list, tuple)) and isinstance(dst, (list, tuple)) and len(src) == len(dst):
            for s, d in zip(src, dst):
                self._link_equal(s, d)

    def _source_tracks(self, obj: Any) -> list[ValueTrack]:
        """`_shape_source_tracks` of `obj`, tracked by this tracker.

        The tracks of tensors held by an object (e.g. a tuple of tensors) are not tracked with the object,
        but they can become dependencies, which must be tracked.
        """
        tracks = _shape_source_tracks(obj)
        for dt in tracks:
            self._add_track_value(dt)
        return [self._vtm[dt.value_id] for dt in tracks]

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A552 [held] Output dim tracks of unregistered ops depend on kwargs too (iobjs)
    def _collect_input_tracks(self, node: IRFwOperation) -> list[ValueTrack]:
        """Tracks of the inputs (including kwargs) that output shapes can depend on (see `_shape_source_tracks`)."""
        return [dt for obj in node.iobjs() for dt in self._source_tracks(obj)]

    @staticmethod
    def _mark_unknown_dim(dim_track: ValueTrack, in_ids: set[int], data_dependent: bool):
        """Track a dimension annotated with '?', whose length is unknown to the annotation.

        It is taken as derived from the inputs:
        all inputs are recorded as dependencies (unless the op already set more precise ones),
        so it is dynamic only when an input is.
        This keeps a fully static model static, e.g. through a registered op annotated with '? -> ?'.
        A length that depends on input data (e.g. nonzero) is dynamic even with constant inputs;
        such ops are created with `data_dependent_shape=True`.

        A track that belongs to an input is left unchanged:
        some ops (e.g. expand) reuse an input track for an output dimension,
        and changing it here would change the input as well.
        """
        if dim_track.value_id in in_ids:
            return
        if dim_track.deps is None:
            dim_track.deps = list(in_ids)
            if data_dependent:
                dim_track.is_constant = False

    def _track_dims(self, node: IRDimops):
        """
        Track the dimension values of output tensors according to input tensors.
        This function should be called after shape inference.
        """
        # align the dim_ids of output with inputs
        # not-hidden-dimension means the identifier is all for this dimension
        # for example, in `l (2 h) m`,
        # l and m are not-hidden-dimension identifiers, h is hidden-dimension identifier
        #
        # If the annotation is `l (2 h) m -> l h (m 2 h)`
        # We will get the following relations (nhd->not-hidden-dimension, hd->hidden-dimension):
        # 1. for `l`: `input.dim_tracks[0] is output.dim_tracks[0]`                # both nhd, equality
        # 2. for `m`: `input.dim_tracks[2].value_id in output.dim_tracks[2].deps`  # one is hd, depencency
        # 3. for `h`: `input.dim_tracks[1].value_id in output.dim_tracks[2].deps`  # one is hd, depencency
        #             `input.dim_tracks[1] in output.dim_tracks[1].deps`           # one is hd, depencency

        # TODO: We can handle more complex cases in the future if needed.
        # In current version, we don't handle the case like
        # 1. `(2 h) -> (2 h)`: input.dim_tracks[0] should be equal to output.dim_tracks[0]? (2 can be a runtime number, so we cannot be sure)
        # 2. `(l m) -> (l m)`: input.dim_tracks[0] should be equal to output.dim_tracks[0].

        # ivt => identifier_value_track_map
        hidden_ivt: dict[str, set[int]] = defaultdict(set)
        non_hidden_ivt: dict[str, list[ValueTrack]] = defaultdict(list)
        # identifier -> symbolic length expression (int, '#vid', or SymExpr tuple)
        iden_sym: dict[str, Any] = {}
        # Priority key for `iden_sym` matching equivalence-class merging
        # (is_dynamic_input > is_provable_constant > dynamic expr > other).
        iden_prio: dict[str, tuple[bool, bool, bool]] = {}
        # (input_tensor, dim_idx, dim_anno, identifiers) of each hidden input dim
        hidden_dims: list[tuple[IRTensor, int, Any, list[str]]] = []

        for i, input_tensor in enumerate(node.inputs()):
            if not isinstance(input_tensor, IRTensor) or node.ianno(i).ignore:
                continue

            ianno = node.ianno(i)
            for dim_idx, (dim, dim_track) in enumerate(zip(ianno.dims, input_tensor.dim_tracks)):
                identifiers = [x for x in dim.identifiers if not str.isdecimal(x) and x != '?']
                if len(identifiers) == 1 and len(dim.identifiers) == 1:
                    iden = identifiers[0]
                    non_hidden_ivt[iden].append(dim_track)
                    if (expr := SymExpr.dim(input_tensor, dim_idx)) is not None:
                        prio = (not dim_track.is_dynamic_input, not self._is_provable_constant(dim_track), isinstance(expr, int))
                        if iden not in iden_sym or prio < iden_prio[iden]:
                            iden_sym[iden] = expr
                            iden_prio[iden] = prio
                elif not identifiers and len(dim.identifiers) == 1 and dim.identifiers[0] != '?':
                    # Only warn for user-registered custom ops: built-in ops (e.g. `Diag` or broadcast ops
                    # annotating a dynamic dim traced as 1 with `'1'`) deliberately place traced numbers on
                    # non-partitioned input dims while handling output tracks and freezing explicitly.
                    if not dim_track.is_constant and node.signature in CustomizedOps.kOpMap:
                        _logger.warning(
                            f'{node.signature}: input {i} dim {dim_idx} is dynamic, '
                            f'but annotated with constant {dim.identifiers[0]} in {node.anno}'
                        )
                else:
                    for iden in identifiers:
                        hidden_ivt[iden].add(dim_track.value_id)
                    hidden_dims.append((input_tensor, dim_idx, dim, identifiers))

        # Identifiers whose lengths are given by int arguments (see `IRDimops.align`),
        # e.g. n in `a -> a n` or h in `(h a) b -> h (a b)` with the argument `h`.
        # A dim of such an identifier has exactly the length of the argument.
        # An identifier of a non-hidden input dim takes its length from the input,
        # even if an argument has the same name (e.g. `b` from `*`, or `h` for both hidden size and heads),
        # so it is not related to the argument.
        kwarg_ivt: dict[str, ValueTrack] = {
            name: v.value_track for name, v in node.kwargs.items()
            if name not in non_hidden_ivt
            and IR.is_object(v)
            and isinstance(v.value, int) and not isinstance(v.value, bool)
        }
        for vt in kwarg_ivt.values():
            self._add_track_value(vt)
        for name, v in node.kwargs.items():
            if name not in non_hidden_ivt and name not in iden_sym and (sym := SymExpr.value(v)) is not None:
                iden_sym[name] = sym

        def _sym_prod(parts) -> Any:
            prod: Any = 1
            for part in parts:
                prod = SymExpr.op('mul', prod, int(part) if str.isdecimal(part) else iden_sym.get(part))
            return prod

        # A hidden identifier is the input dim divided by the other identifiers of that dim,
        # e.g. a in `(h a)` is `(h * a) // h`,
        # so it also depends on them, e.g. on a dynamic argument h.
        # Otherwise `(h a) b -> h (a b)` with a static input dim takes `(a b)` as constant.
        for input_tensor, dim_idx, dim, identifiers in hidden_dims:
            for iden in identifiers:
                for sibling in identifiers:
                    if sibling == iden:
                        continue
                    hidden_ivt[iden].update(v.value_id for v in non_hidden_ivt.get(sibling, []))
                    hidden_ivt[iden].update(hidden_ivt.get(sibling, ()))
                    if sibling in kwarg_ivt:
                        hidden_ivt[iden].add(kwarg_ivt[sibling].value_id)
            # Infer symbolic expression of a single unknown identifier in a compound input dim,
            # e.g. `(2 h)` -> `h = in_dim // 2` or `(ps w)` with known `ps` -> `w = in_dim // ps`.
            unknowns = [x for x in identifiers if x not in iden_sym]
            if len(unknowns) == 1 and '?' not in dim.identifiers \
                and (in_expr := SymExpr.dim(input_tensor, dim_idx)) is not None:
                known_prod = _sym_prod(p for p in dim.identifiers if p != unknowns[0])
                if known_prod is not None and (not isinstance(known_prod, int) or known_prod > 0):
                    if (sym := SymExpr.op('floordiv', in_expr, known_prod)) is not None:
                        iden_sym[unknowns[0]] = sym

        for iden, iden_infos in non_hidden_ivt.items():
            # merge all not-hidden-dimension infos together
            first = iden_infos[0]
            for info in iden_infos[1:]:
                self._add_equiv_value(first.value_id, info.value_id)

        in_ids = {dt.value_id for dt in self._collect_input_tracks(node)}
        data_dependent = node.data_dependent_shape

        for i, output_tensor in enumerate(node.outputs()):
            nested = [t for t in IR.get_objects(output_tensor) if isinstance(t, IRTensor)] \
                if not isinstance(output_tensor, IRTensor) else []
            if len(nested) == 1:
                # A single tensor in a tuple, e.g. `torch.nonzero(x, as_tuple=True)` of a 1-d x,
                # follows the annotation of the output.
                # for ops that return multiple tensors, they will be in different output slots.
                output_tensor = nested[0]
            if not isinstance(output_tensor, IRTensor):
                if node.oanno(i).ignore:
                    for obj in IR.get_objects(output_tensor):
                        if isinstance(obj, IRTensor):
                            for dim_track in obj.dim_tracks:
                                self._mark_unknown_dim(dim_track, in_ids, data_dependent)
                        elif data_dependent:
                            # e.g. a count returned by a registered op with `data_dependent_shape=True`
                            # this logic is for custom ops only (registered ops with `data_dependent_shape=True`)
                            # builtin ops are already done in op implementation.
                            if obj.value_track.value_id not in in_ids and obj.value_track.deps is None:
                                obj.value_track.is_constant = False
                continue

            oanno = node.oanno(i)
            if oanno.ignore:
                # Tensor-level '?' means every dimension is unknown,
                # so it is handled the same way as a dimension-level '?'.
                for dim_track in output_tensor.dim_tracks:
                    self._mark_unknown_dim(dim_track, in_ids, data_dependent)
                continue

            for dim, dim_track in zip(oanno.dims, output_tensor.dim_tracks):
                if '?' in dim.identifiers:
                    self._mark_unknown_dim(dim_track, in_ids, data_dependent)
                else:
                    # find identifiers that are not numbers
                    identifiers = [i for i in dim.identifiers if not str.isdecimal(i)]
                    if len(identifiers) == 1 and len(dim.identifiers) == 1:
                        ident = identifiers[0]
                        if ident in non_hidden_ivt:
                            first = non_hidden_ivt[ident][0]
                            self._add_equiv_value(first.value_id, dim_track.value_id)
                        elif ident in kwarg_ivt:
                            # exactly the argument, even if it is also a part of an input dim (e.g. `(h w) -> h w`)
                            self._add_equiv_value(kwarg_ivt[ident].value_id, dim_track.value_id)
                        elif dim_track.value_id not in in_ids:
                            # this identifier is used together with other identifiers in the inputs,
                            # so it is just a dependency.
                            dim_track.deps = list(set(dim_track.deps or []).union(hidden_ivt[ident]))
                            if dim_track.sym_expr is None and isinstance(expr := iden_sym.get(ident), (str, tuple)):
                                dim_track.sym_expr = expr
                    elif dim_track.value_id not in in_ids:
                        # If `dim_track.value_id in in_ids`, the op reuses an input track for this output dim
                        # (e.g. eye(n) reuses n's track, view(2, b, 4) reuses b's track),
                        # which is more precise than the annotation, so leave it unchanged.
                        dim_track.deps = dim_track.deps or []
                        for ident in identifiers:
                            if ident in hidden_ivt:
                                dim_track.deps.extend(hidden_ivt[ident])
                            if ident in non_hidden_ivt:
                                dim_track.deps.append(non_hidden_ivt[ident][0].value_id)
                            if ident in kwarg_ivt:
                                dim_track.deps.append(kwarg_ivt[ident].value_id)
                        dim_track.deps = list(set(dim_track.deps))
                        if dim_track.sym_expr is None and len(dim.identifiers) > 1 \
                                and isinstance(prod_expr := _sym_prod(dim.identifiers), (str, tuple)):
                            dim_track.sym_expr = prod_expr

    def _add_equiv_value(self, value_id, other_value_id):
        self._equiv_value_ids[value_id].update(self._equiv_value_ids[other_value_id])
        for vid in self._equiv_value_ids[other_value_id]:
            self._equiv_value_ids[vid] = self._equiv_value_ids[value_id]
