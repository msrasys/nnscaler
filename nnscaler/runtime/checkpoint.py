#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import copy
import logging
import math
from dataclasses import asdict, dataclass
from collections import defaultdict
from collections.abc import Mapping
from functools import partial
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, Tuple, Union, TYPE_CHECKING, runtime_checkable

import torch

from nnscaler.utils import first, first_or, get_member_by_name
from nnscaler.runtime.module import (
    AttrMeta, ExtraState, ParallelModule, Zero3AttrMeta, _check_optimizer_state, _OptimizerBuckets,
)

if TYPE_CHECKING:
    from nnscaler.parallel import ParallelOptimizer

logger = logging.getLogger(__name__)


# Keep this optional rank-local identity metadata outside OptimizerExtraState so
# readers of the earlier dataclass can still deserialize the checkpoint.
_OPTIMIZER_NON_PARALLEL_NAMES_KEY = '_nnscaler_non_parallel_param_names'
_OPTIMIZER_PARALLEL_SLOTS_KEY = '_nnscaler_parallel_optimizer_slots'
_MERGED_NON_PARALLEL_LOCS_KEY = '_nnscaler_non_parallel_param_locs'
_MERGED_HYBRID_ROUTES_KEY = '_nnscaler_hybrid_param_routes'


def _save_optimizer_slots(optimizer, state):
    if optimizer._non_parallel_param_names:
        state[_OPTIMIZER_NON_PARALLEL_NAMES_KEY] = list(optimizer._non_parallel_param_names)
    if optimizer._parallel_slots:
        state[_OPTIMIZER_PARALLEL_SLOTS_KEY] = copy.deepcopy(optimizer._parallel_slots)


def _preserve_optimizer_slots(state_dict_fn, optimizer):
    state = state_dict_fn()
    _save_optimizer_slots(optimizer, state)
    return state


def _save_merged_optimizer_layout(merged, locations, sources, layouts, extras, ordinary_keys):
    names = sources[0].get(_OPTIMIZER_NON_PARALLEL_NAMES_KEY)
    if layouts[0].non_parallel_extra_state is not None:
        # ZeRO stores its original order separately from its flattened slots.
        original = layouts[0].non_parallel_extra_state.origin_param_names
        if names is not None and names != original:
            raise ValueError('Inconsistent non-parallel optimizer parameter names in ZeRO metadata')
        names = original
    if names is None and locations and 'children' in merged['param_groups'][0]:
        names = _legacy_hybrid_names(ordinary_keys, len(locations))
    if names is not None:
        if len(names) != len(locations):
            raise ValueError('Invalid non-parallel optimizer parameter names')
        merged[_OPTIMIZER_NON_PARALLEL_NAMES_KEY] = list(names)
        merged[_MERGED_NON_PARALLEL_LOCS_KEY] = list(locations)
    if 'children' in merged['param_groups'][0]:
        routes = {}
        for source, layout in zip(sources, layouts):
            _collect_hybrid_routes(routes, source, layout, extras, ordinary_keys)
        merged[_MERGED_HYBRID_ROUTES_KEY] = routes


def _align_merged_optimizer_state(optimizer, saved):
    """Reindex sparse slots before trimming them to the target layout."""
    if _MERGED_HYBRID_ROUTES_KEY in saved:
        _check_hybrid_routes(getattr(optimizer, '_param_routes', None), saved[_MERGED_HYBRID_ROUTES_KEY])
    names = saved.get(_OPTIMIZER_NON_PARALLEL_NAMES_KEY)
    if names is None:
        # Old merged files have only positional IDs. Preserve their original convention.
        return saved
    old = saved.get(_MERGED_NON_PARALLEL_LOCS_KEY, [])
    new = optimizer._merged_non_parallel_locs
    target = optimizer._non_parallel_param_names
    count = len(saved['param_groups'][0]['params'])
    if (len(names) != len(old) or len(names) != len(target) or set(names) != set(target)
            or old != sorted(set(old)) or any(i < 0 or i >= count for i in old + new)):
        raise ValueError('Cannot match non-parallel optimizer parameters to the target model')
    if names == target and old == new:
        return saved

    # Parallel layers keep their relative order. Non-parallel slots may move
    # across a layer, including a layer absent from this rank.
    by_name = dict(zip(names, old))
    source_slots = {i: by_name[name] for i, name in zip(new, target)}
    old_slots = set(old)
    parallel = (i for i in range(count) if i not in old_slots)
    states = {}
    for i in range(count):
        src = source_slots[i] if i in source_slots else next(parallel)
        if src in saved['state']:
            states[i] = saved['state'][src]
    return dict(saved, state=states)


def _check_non_parallel_param_order(optimizer, state_dict):
    saved = state_dict.get(_OPTIMIZER_NON_PARALLEL_NAMES_KEY)
    if saved is not None and saved != optimizer._non_parallel_param_names:
        raise ValueError('Cannot load optimizer: non-parallel parameter order changed')


def _finalize_optimizer_layout(optimizer, state_dict, total=None):
    """Set local identities on a newly trimmed shard. Never rewrite an input rank file."""
    _save_optimizer_slots(optimizer, state_dict)
    if not getattr(optimizer, 'is_hybrid', False):
        return

    # The state tensors have already been mapped by name to destination slots.
    # Keep saved group options (e.g. LR), but the source's local IDs no longer apply.
    group, = state_dict['param_groups']
    children = group.get('children', {})
    target = optimizer._child_param_ids
    if total is None:
        total = len(group['params'])
    if (total != len(optimizer._param_map) or children.keys() != target.keys()
            or any(len(children[i]) != len(groups) for i, groups in target.items())):
        raise ValueError('Cannot convert incompatible Hybrid optimizer group layout')
    for i, groups in target.items():
        for child, ids in zip(children[i], groups):
            child['params'] = ids.copy()
    group['param_map'] = optimizer._param_map.copy()
    group['reverse_param_map'] = optimizer._reverse_param_map.copy()


def _validate_broadcast_layouts(saved, metadata):
    """Validate every destination stage on the sender before any peer starts receiving."""
    ordinary = metadata[0][3]
    for _, layout, target_routes, names_and_positions in metadata:
        if layout is None:
            raise ValueError('Optimizer must be provided when loading optimizer state dict.')
        if names_and_positions != ordinary:
            raise ValueError('Non-parallel optimizer layout differs across destination ranks')
        if _MERGED_HYBRID_ROUTES_KEY in saved:
            _check_hybrid_routes(target_routes, saved[_MERGED_HYBRID_ROUTES_KEY])


def _check_hybrid_routes(target_routes, routes):
    if target_routes is None:
        raise ValueError('Cannot load Hybrid optimizer layout into another optimizer type')
    for name, target in target_routes.items():
        route = routes.get(name)
        if route is not None and target != route:
            raise ValueError(f'Hybrid optimizer layout changed for {name}')


def _legacy_hybrid_names(ordinary_keys, count):
    # Old files used model registration order. Buffers or frozen parameters
    # leave more possible names than slots, so ownership cannot be verified.
    if len(ordinary_keys) != count:
        raise ValueError('Cannot verify legacy Hybrid optimizer layout for non-parallel parameters')
    return list(ordinary_keys)


def _collect_hybrid_routes(routes, source, layout, extras, ordinary_keys):
    """Check logical child/group membership even when rank-local IDs must change."""
    from nnscaler.parallel import _NON_PARALLEL_MODULE_ATTR_NAME

    group, = source['param_groups']
    by_slot = {}
    for child, groups in group.get('children', {}).items():
        for pg, params in enumerate(groups):
            for index in params['params']:
                slot = group.get('reverse_param_map', {}).get((child, index))
                if (slot is None or slot in by_slot or group.get('param_map', {}).get(slot) != (child, index)):
                    raise ValueError('Inconsistent Hybrid optimizer layout in source rank checkpoint')
                by_slot[slot] = (child, pg)
    if (sorted(by_slot) != group['params'] or len(by_slot) != len(group.get('param_map', {}))
            or len(by_slot) != len(group.get('reverse_param_map', {}))):
        raise ValueError('Incomplete Hybrid optimizer layout in source rank checkpoint')

    def check(name, slot):
        if slot not in by_slot or routes.setdefault(name, by_slot[slot]) != by_slot[slot]:
            raise ValueError(f'Hybrid optimizer layout changed for {name} on source rank {layout.rank}')

    for prefix, loc in layout.parallel_module_locs.items():
        if not loc.count:
            continue
        slots = source.get(_OPTIMIZER_PARALLEL_SLOTS_KEY, {}).get(prefix)
        if prefix == _NON_PARALLEL_MODULE_ATTR_NAME:
            extra = layout.non_parallel_extra_state
            prefix = ''
        else:
            extra = extras[tuple(prefix.split('.')) if prefix else ()][layout.rank]
        # cube_param_names includes frozen parameters. Only the slots
        # supplied to the optimizer have a child and group assignment.
        active = {slot: i for i, slot in enumerate(slots)} if slots is not None else None
        covered = set()
        for i, name in enumerate(extra.cube_param_names):
            local = extra.model_idx2opt_idx[i] if extra.zero else i
            slot = local if isinstance(local, int) else local[0]
            if active is not None:
                if slot not in active:
                    continue
                slot = active[slot]
            if not 0 <= slot < loc.count:
                raise ValueError(f'Cannot verify Hybrid optimizer layout for {name} on source rank {layout.rank}')
            covered.add(slot)
            original = extra.param_area_map[name].orig_name
            check(f'{prefix}.{original}' if prefix else original, loc.offset + slot)
        if len(covered) != loc.count:
            raise ValueError(f'Incomplete Hybrid optimizer layout for {prefix} on source rank {layout.rank}')

    if layout.non_parallel_extra_state is None:
        parallel = {i for loc in layout.parallel_module_locs.values() for i in range(loc.offset, loc.offset + loc.count)}
        slots = [i for i in group['params'] if i not in parallel]
        names = source.get(_OPTIMIZER_NON_PARALLEL_NAMES_KEY)
        if names is None:
            names = _legacy_hybrid_names(ordinary_keys, len(slots)) if slots else []
        if len(names) != len(slots):
            raise ValueError('Incomplete Hybrid optimizer layout for non-parallel parameters')
        for name, slot in zip(names, slots):
            check(name, slot)


class _LazyStateDict(Mapping[str, Any]):
    """Read values on demand without retaining reconstructed full tensors."""

    def __init__(self, getters: Dict[str, Callable[[], Any]]):
        self.getters = getters

    def __getitem__(self, key: str) -> Any:
        return self.getters[key]()

    def __iter__(self) -> Iterator[str]:
        return iter(self.getters)

    def __len__(self) -> int:
        return len(self.getters)

    def __contains__(self, key: object) -> bool:
        return key in self.getters


@dataclass
class _Shard:
    """
    One shard of an original tensor: full tensor -> box (TP) -> optional flat range
    (ZeRO-3 model shard or ZeRO optimizer bucket chunk) -> data, i.e.
    ``full[box].reshape(-1)[flat[0]:flat[1]] == data``, or ``full[box] == data`` when `flat` is None.
    """
    # the region of the full tensor covered by the TP shard, one slice per dimension
    box: Tuple[slice, ...]
    # the range of the flattened box this shard holds; None means the whole box
    flat: Optional[Tuple[int, int]]
    # box shaped when `flat` is None, otherwise 1D holding at least `flat[1] - flat[0]` elements
    data: torch.Tensor


@dataclass
class _Entry:
    """One local attribute of a rank's parallel module holding part of an original tensor."""
    rank: int
    # attribute name in the generated module
    local_name: str
    # index among the module's parameters, consistent with `ZeroMetadata.model_idx2opt_idx` keys;
    # None for buffers
    param_index: Optional[int]
    meta: AttrMeta

    def in_model_states(self, model_states: List[Dict[str, Any]]) -> bool:
        """Whether the (possibly deduplicated) model states hold this attribute's tensor."""
        return self.rank < len(model_states) and self.local_name in model_states[self.rank]


@dataclass
class _OptimizerSource:
    """
    An optimizer state holding part of a parameter, i.e. for each state key
    ``full[box].reshape(-1)[flat[0]:flat[1]] == state[key][data_slice[0]:data_slice[1]]``.
    """
    # the region of the full parameter covered by the TP shard, one slice per dimension
    box: Tuple[slice, ...]
    # the range of the flattened box held by this source; None means the whole box
    flat: Optional[Tuple[int, int]]
    # the rank's optimizer state for this parameter, or for the whole bucket containing it
    state: Dict[str, Any]
    # where `flat` lives inside each state tensor of a bucket; None when the state tensors are box shaped
    data_slice: Optional[Tuple[int, int]]

    def shard(self, key: str) -> _Shard:
        data = self.state[key]
        if self.data_slice is not None:
            data = data[self.data_slice[0]:self.data_slice[1]]
        return _Shard(self.box, self.flat, data)


def _flat_positions(index: Tuple[slice, ...], box_shape: List[int]) -> torch.Tensor:
    """Row-major positions of the sub-box `index` inside the flattened box of shape `box_shape`."""
    positions = torch.zeros([i.stop - i.start for i in index], dtype=torch.int64, device='cpu')
    stride = 1
    for dim in reversed(range(len(index))):
        shape = [1] * len(index)
        shape[dim] = index[dim].stop - index[dim].start
        positions += (torch.arange(index[dim].start, index[dim].stop, device='cpu') * stride).view(shape)
        stride *= box_shape[dim]
    return positions


# Runs at least this long are copied as slices in the general path of `_gather_region`;
# shorter ones are copied by element positions, since a slice copy has a fixed cost of a few microseconds.
_MIN_SLICE_RUN = 512
# Shorter runs are copied in batches of about this many elements,
# as their positions cost about 40 bytes of temporaries per element.
_GATHER_BLOCK_NUMEL = 1 << 22


def _gather_region(
    target: Tuple[slice, ...], shards: List[_Shard], flat: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """
    Assemble `full[target]`, or `full[target].reshape(-1)[flat[0]:flat[1]]` when `flat` is given
    (a ZeRO-3 chunk of the target box), from the shards overlapping it without materializing `full`.
    """
    target_shape = [t.stop - t.start for t in target]
    # Treat every side as a range of its flattened box; a whole box is the range (0, numel).
    whole_target = flat is None
    flat = flat or (0, math.prod(target_shape))
    out = torch.empty(flat[1] - flat[0], dtype=shards[0].data.dtype, device='cpu')
    covered = torch.zeros(out.shape, dtype=torch.bool, device='cpu')  # elements written by some shard
    for shard in shards:
        box, box_shape = shard.box, [b.stop - b.start for b in shard.box]
        inter = [slice(max(t.start, b.start), min(t.stop, b.stop)) for t, b in zip(target, box)]
        if any(i.start >= i.stop for i in inter):
            continue
        # dst_index is offset relative to the target box
        # src_index is offset relative to the shard box
        dst_index = tuple(slice(i.start - t.start, i.stop - t.start) for i, t in zip(inter, target))
        src_index = tuple(slice(i.start - b.start, i.stop - b.start) for i, b in zip(inter, box))
        if whole_target and shard.flat is None:
            # two plain boxes: a strided copy of the intersection
            out.view(target_shape)[dst_index].copy_(shard.data[src_index])
            covered.view(target_shape)[dst_index] = True
            continue
        # The remaining paths work in the flattened boxes; a whole box is the range (0, numel).
        src_flat = shard.flat or (0, math.prod(box_shape))
        data = shard.data if shard.flat else shard.data.reshape(-1)  # a view for contiguous data
        if dst_index and all(i.stop - i.start == m == n for i, m, n in zip(inter[1:], target_shape[1:], box_shape[1:])):
            # The intersection is a run of leading-dim rows, contiguous in both flattened
            # spaces with `source position = target position + shift`.
            row = math.prod(target_shape[1:])
            # src_index and dst_index have been aligned
            # shard.data[src_index] corresponds to out[dst_index]
            # so when we compare positions in the flattened space, we need to account for the shift.
            shift = (src_index[0].start - dst_index[0].start) * row
            lo = max(dst_index[0].start * row, flat[0], src_flat[0] - shift)
            hi = min(dst_index[0].stop * row, flat[1], src_flat[1] - shift)
            if lo < hi:
                # lo/hi are index of full[target].reshape(-1) in the flattened space
                # so we need to subtract flat[0] to get the index relative to the flattened target box.
                out[lo - flat[0]:hi - flat[0]] = data[lo + shift - src_flat[0]:hi + shift - src_flat[0]]
                covered[lo - flat[0]:hi - flat[0]] = True
            continue
        # General case: the intersection is not one contiguous run in the flattened boxes.
        if dst_index:
            # Keep only the leading-dim rows touched by both flattened ranges,
            # so the runs below scale with the requested chunk rather than with the whole intersection.
            # A flattened range covers whole rows except at its two ends;
            # clipping each run below trims those partial end rows to the exact ranges.
            shift = src_index[0].start - dst_index[0].start  # source row = target row + shift
            row_t, row_s = math.prod(target_shape[1:]), math.prod(box_shape[1:])
            lo = max(dst_index[0].start, flat[0] // row_t, src_flat[0] // row_s - shift)
            hi = min(dst_index[0].stop, -(-flat[1] // row_t), -(-src_flat[1] // row_s) - shift)
            if lo >= hi:
                continue
            dst_index = (slice(lo, hi),) + dst_index[1:]
            src_index = (slice(lo + shift, hi + shift),) + src_index[1:]
        # The dims after `k`, the last dim the intersection does not span fully in both boxes,
        # are contiguous in both flattened spaces. So the intersection is made of runs,
        # one per index of the dims before `k`, clipped to both ranges.
        # Long runs are copied as slices, short ones by element positions (see `_MIN_SLICE_RUN`).
        k = first_or(
            reversed(range(len(inter))),
            lambda d: not inter[d].stop - inter[d].start == target_shape[d] == box_shape[d],
            default=0,
        )
        run = math.prod(i.stop - i.start for i in dst_index[k:])
        # The first element of each run: every index of the dims before `k`,
        # and only the start index of `k` and the dims after it.
        dst_starts = _flat_positions(dst_index[:k] + tuple(slice(i.start, i.start + 1) for i in dst_index[k:]), target_shape).reshape(-1)
        src_starts = _flat_positions(src_index[:k] + tuple(slice(i.start, i.start + 1) for i in src_index[k:]), box_shape).reshape(-1)
        if run >= _MIN_SLICE_RUN:
            for t, s in zip(dst_starts.tolist(), src_starts.tolist()):
                lo, hi = max(t, flat[0], src_flat[0] - s + t), min(t + run, flat[1], src_flat[1] - s + t)
                if lo < hi:
                    out[lo - flat[0]:hi - flat[0]] = data[lo - t + s - src_flat[0]:hi - t + s - src_flat[0]]
                    covered[lo - flat[0]:hi - flat[0]] = True
            continue
        # Short runs: expand a batch of runs into element positions and keep those inside both ranges.
        offsets = torch.arange(run, device='cpu')
        step = max(1, _GATHER_BLOCK_NUMEL // run)
        for b in range(0, dst_starts.numel(), step):
            target_positions = (dst_starts[b:b + step, None] + offsets).reshape(-1)
            source_positions = (src_starts[b:b + step, None] + offsets).reshape(-1)
            mask = (target_positions >= flat[0]) & (target_positions < flat[1]) \
                & (source_positions >= src_flat[0]) & (source_positions < src_flat[1])
            positions = target_positions[mask] - flat[0]
            out[positions] = data[(source_positions[mask] - src_flat[0]).to(data.device)].to('cpu')
            covered[positions] = True

    if not covered.all():
        raise ValueError(
            f"Incomplete checkpoint shards: {int((~covered).sum())} of {out.numel()} elements "
            f"in region {target}{'' if whole_target else f' flat range {flat}'} are not covered by any shard.")
    return out.view(target_shape) if whole_target else out


@runtime_checkable
class LazyTensor(Protocol):
    """
    Stands in for one full tensor in a state dict: indexing with slicers, or `slice_tensor`,
    assembles only the requested region instead of materializing the full tensor.
    """

    @property
    def dtype(self) -> torch.dtype: ...

    @property
    def shape(self) -> Tuple[int, ...]:
        """Shape of the full tensor."""

    def slice_tensor(self, slicers: Tuple[slice, ...], flat: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """`full[slicers]`, or `full[slicers].reshape(-1)[flat[0]:flat[1]]` when `flat` is given."""

    def materialize(self) -> torch.Tensor:
        """Assemble and return the full tensor."""

    def __getitem__(self, slicers: Tuple[slice, ...]) -> torch.Tensor: ...


def slice_tensor(value: Union[torch.Tensor, LazyTensor], slicers: Tuple[slice, ...], flat: Optional[Tuple[int, int]] = None) -> torch.Tensor:
    """
    `value[slicers]`, or `value[slicers].reshape(-1)[flat[0]:flat[1]]` when `flat` is given,
    for a tensor or a `LazyTensor`, which assembles only that region.
    """
    if isinstance(value, LazyTensor):
        return value.slice_tensor(slicers, flat)
    value = value[slicers]
    return value if flat is None else value.reshape(-1)[flat[0]:flat[1]]


class _LazyRegion:
    """A `LazyTensor` backed by a region reader of a checkpoint."""

    def __init__(
        self,
        read_region: Callable[[Tuple[slice, ...], Optional[Tuple[int, int]]], torch.Tensor],
        dtype: torch.dtype,
        shape: Tuple[int, ...],
        sources: Tuple[torch.Tensor, ...] = (),
    ):
        self.read_region = read_region
        self.dtype = dtype
        self.shape = tuple(shape)
        self.sources = sources

    def slice_tensor(self, slicers: Tuple[slice, ...], flat: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        return self.read_region(slicers, flat)

    def materialize(self) -> torch.Tensor:
        return self.slice_tensor(tuple(slice(0, n) for n in self.shape))

    def __getitem__(self, slicers: Tuple[slice, ...]) -> torch.Tensor:
        return self.slice_tensor(slicers)


class _ModuleStateReader:
    """Assemble regions of original tensors from a parallel module's per-rank checkpoint."""

    def __init__(
        self,
        extra_states: List[ExtraState],
        model_states: List[Dict[str, Any]],
        optimizer_states: Optional[List[Dict[str, Any]]] = None,
    ):
        if not extra_states:
            raise ValueError("Expected at least one rank extra state.")
        cc = extra_states[0].compute_config
        if model_states and len(extra_states) < cc.module_dedup_group_size:
            raise ValueError(
                f"Incomplete model checkpoints: expected at least {cc.module_dedup_group_size} ranks, "
                f"got {len(extra_states)}"
            )
        if optimizer_states is not None and len(extra_states) < cc.optimizer_dedup_group_size:
            raise ValueError(
                f"Incomplete optimizer checkpoints: expected at least {cc.optimizer_dedup_group_size} ranks, "
                f"got {len(extra_states)}"
            )
        self.extra_states = extra_states
        self.model_states = model_states
        self.optimizer_states = optimizer_states
        self._buckets = _OptimizerBuckets(
            [extra.param_area_map for extra in extra_states], optimizer_states,
            [extra.zero3_param_metadata for extra in extra_states],
        )
        # original name -> its local attributes on every rank
        self.entries: Dict[str, List[_Entry]] = defaultdict(list)
        for rank, extra in enumerate(extra_states):
            param_index = 0
            for name, meta in extra.param_area_map.items():
                self.entries[meta.orig_name].append(
                    _Entry(rank, name, param_index if meta.is_param else None, meta)
                )
                param_index += int(meta.is_param)

        # Name mapping
        # by default, the name is not changed
        # but if there are shared parameter names, we map them to the canonical names
        self.model_names = {
            name: name for name, entries in self.entries.items()
            if any(entry.in_model_states(model_states) for entry in entries)
        }
        for names in extra_states[0].origin_shared_param_names:
            canonical = first_or(names, lambda name: name in self.model_names, default=None)
            if canonical is not None:
                for name in names:
                    self.model_names.setdefault(name, canonical)

    def read_model(self, name: str) -> _LazyRegion:
        name = self.model_names[name]
        # `model_names` only lists names with at least one shard present, so this cannot fail
        present = [e for e in self.entries[name] if e.in_model_states(self.model_states)]
        sources = tuple(self.model_states[e.rank][e.local_name] for e in present)
        return _LazyRegion(
            partial(self._read_model_region, name),
            sources[0].dtype,
            self.entries[name][0].meta.shape,
            sources=sources,
        )

    def _read_model_region(self, name: str, target: Tuple[slice, ...], flat: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        shards: Dict[Tuple, _Shard] = {}  # deduplicate replicas by (slicers, flat range)
        for entry in self.entries[name]:
            if not entry.in_model_states(self.model_states):
                continue
            rank, local_name, meta = entry.rank, entry.local_name, entry.meta
            if meta.val_chunks != 1:
                raise NotImplementedError("Value-partitioned parameters are not supported.")
            data = self.model_states[rank][local_name]
            shard_flat = None
            zero3 = (self.extra_states[rank].zero3_param_metadata or {}).get(local_name)
            if zero3 is not None:
                if zero3.start >= zero3.end:
                    continue
                shard_flat = (int(zero3.start), int(zero3.end))
            shards.setdefault((_track_id(meta.slicers), shard_flat), _Shard(meta.slicers, shard_flat, data))
        if not shards:
            raise ValueError(
                f"No checkpoint shard found for {name}: entries "
                f"{[(entry.rank, entry.local_name) for entry in self.entries[name]]}, "
                f"model states of {len(self.model_states)} ranks with keys "
                f"{[sorted(state)[:6] for state in self.model_states]}")
        return _gather_region(target, list(shards.values()), flat)

    def _optimizer_sources(self, name: str) -> List[_OptimizerSource]:
        """Optimizer states holding parts of `name`, one per distinct shard."""
        if self.optimizer_states is None:
            return []
        sources, seen, expected = [], set(), set()
        for entry in self.entries[name]:
            rank, index, meta = entry.rank, entry.param_index, entry.meta
            if index is None:
                continue
            track = _track_id(meta.slicers)
            expected.add(track)
            if rank >= len(self.optimizer_states) or track in seen:
                continue
            extra = self.extra_states[rank]
            opt_idx = extra.model_idx2opt_idx[index] if extra.zero else index
            if isinstance(opt_idx, int):
                state = self.optimizer_states[rank]['state'].get(opt_idx)
                if state:
                    seen.add(track)
                    sources.append(_OptimizerSource(meta.slicers, None, state, None))
                continue
            # Only mark a slice as seen after finding actual state. An empty
            # replica must not hide a later copy in a deduplicated checkpoint.
            opt_idx, start, end, _ = opt_idx
            ranks, bucket_size = extra.opt_idx2ranks[opt_idx]
            for lo, hi, offset, state in self._buckets.pieces(
                    meta, opt_idx, start, end, ranks, bucket_size, extra.zero):
                sources.append(_OptimizerSource(meta.slicers, (lo, hi), state, (offset, offset + hi - lo)))
                seen.add(track)
        if sources and seen != expected:
            raise ValueError(f'Incomplete checkpoint shards for optimizer state of {name}')
        for source in sources[1:]:
            _check_optimizer_state(sources[0].state, source.state, f'for parameter {name}')
        return sources

    def has_optimizer(self, name: str) -> bool:
        return bool(self._optimizer_sources(name))

    def lazy_merge(self):
        """Match the local merge's parameter IDs without assembling any tensor payloads."""
        model = {
            name: self.read_model(name) for name in self.entries if name in self.model_names
        }
        if self.optimizer_states is None:
            return model, None
        names = ParallelModule.get_origin_parameter_names([e.param_area_map for e in self.extra_states])
        states = {i: self.read_optimizer(name) for i, name in enumerate(names) if self.has_optimizer(name)}
        return model, {'state': states}

    def read_optimizer(self, name: str) -> Dict[str, Any]:
        sources = self._optimizer_sources(name)
        state: Dict[str, Any] = {}
        for key, value in sources[0].state.items():
            if key == 'step':
                # Adam keeps step on CPU, where optimizer.load_state_dict may retain its storage.
                state[key] = value.clone() if isinstance(value, torch.Tensor) else value
            elif isinstance(value, torch.Tensor):
                state[key] = _LazyRegion(
                    partial(self._read_optimizer_region, sources, key),
                    value.dtype,
                    self.entries[name][0].meta.shape,
                    sources=tuple(s.shard(key).data for s in sources),
                )
            else:
                state[key] = value
        return state

    @staticmethod
    def _read_optimizer_region(
        sources: List[_OptimizerSource], key: str, target: Tuple[slice, ...], flat: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        return _gather_region(target, [source.shard(key) for source in sources], flat)


def _non_parallel_optimizer_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    A non-parallel parameter's optimizer state, taken from the checkpoint by reference like
    merge_state_dicts does.

    `optimizer.load_state_dict` moves state tensors to the parameter's device, which copies them
    for GPU training, but keeps `step` on CPU as it is. Without a clone the optimizer would then
    share `step` with the checkpoint dict and its in-place `step += 1` would modify the caller's
    input. The other tensors are not cloned: they only alias the input for CPU training, which is
    not supported, and cloning them here would copy every state on each read.
    """
    return {
        key: value.clone() if key == 'step' and isinstance(value, torch.Tensor) else value
        for key, value in state.items()
    }


def _track_id(slicers: Tuple[slice, ...]) -> Tuple[Tuple[Any, Any, Any], ...]:
    # slice objects are not hashable before Python 3.12
    return tuple((s.start, s.step, s.stop) for s in slicers)


@torch.no_grad()
def load_from_rank_state_dicts(
    module: torch.nn.Module,
    module_state_dicts: List[Dict[str, Any]],
    optimizer: Optional[Union[torch.optim.Optimizer, 'ParallelOptimizer']] = None,
    optimizer_state_dicts: Optional[List[Dict[str, Any]]] = None,
    *,
    device: Union[str, torch.device] = None,
    strict: bool = True,
) -> None:
    """
    Load per-rank checkpoints without constructing full merged state dicts.

    All source checkpoint ranks must be accessible in this process, including their
    nnscaler metadata. Tensor payloads may be deduplicated as in merge_state_dicts.
    Source and target TP, PP, ZeRO and bucket layouts may differ.
    Only the regions of original parameters needed by the target rank are assembled,
    one at a time, on CPU. Target-local model and optimizer state dicts are then loaded using
    their standard load_state_dict methods. No checkpoint communication is performed.

    Args:
        module: Target module.
        module_state_dicts: Model state dicts from the source checkpoint ranks.
        optimizer: Target optimizer created by build_optimizer, if loading its state.
        optimizer_state_dicts: Optimizer state dicts from the same source checkpoint.
            Only single-group Adam/Muon-like optimizers are supported, as in merge_state_dicts.
        device: Target device; defaults to torch.cuda.current_device().
        strict: Require all target model parameters and persistent buffers. Source
            keys not needed by the target rank are ignored.
    """
    # nnscaler.parallel imports this module, so its helpers are imported lazily here.
    # TODO: will move all checkpoint related functions from nnscaler.parallel to this module in the future.
    from nnscaler.parallel import (
        _NON_PARALLEL_MODULE_ATTR_NAME, OptimizerExtraState, _construct_optim_state,
        _get_optimizer_state_dict_info, _get_parallel_module_state_dict_info,
        _is_supported_optimizer, _sort_state_dicts,
    )

    if not module_state_dicts:
        raise ValueError("module_state_dicts should not be empty.")
    target_opt_extra: Optional[OptimizerExtraState] = getattr(optimizer, '_extra_state', None)
    if optimizer_state_dicts is not None:
        if optimizer is None:
            raise ValueError("The target optimizer must be provided.")
        if target_opt_extra is None:
            raise ValueError("The target optimizer must be created by build_optimizer.")
        if not _is_supported_optimizer(target_opt_extra.name):
            raise ValueError("Only Adam-like or Muon-like optimizers are supported.")
        if type(optimizer).__name__ != target_opt_extra.name:
            raise ValueError(f"The target optimizer must be of type {target_opt_extra.name}.")

    module_state_dicts = _sort_state_dicts(module_state_dicts)
    extra_states, model_states, non_parallel_states = _get_parallel_module_state_dict_info(module_state_dicts)
    opt_extra_states, opt_states, opt_metadata = None, {}, None
    if optimizer_state_dicts is not None:
        optimizer_state_dicts = _sort_state_dicts(optimizer_state_dicts)
        opt_extra_states, opt_states, opt_metadata = _get_optimizer_state_dict_info(optimizer_state_dicts)
        # HybridOptimizer packs its children into one group in the state dict, as merge_state_dicts expects.
        if len(opt_metadata['param_groups']) != 1:
            raise ValueError("Only a single optimizer parameter group is supported.")
        if getattr(optimizer, 'is_hybrid', False):
            routes = {}
            for state, layout in zip(optimizer_state_dicts, opt_extra_states):
                _collect_hybrid_routes(routes, state, layout, extra_states, non_parallel_states)
            _check_hybrid_routes(optimizer._param_routes, routes)

    # non-parallel modules
    model_getters = {
        name: partial(non_parallel_states.__getitem__, name) for name in non_parallel_states
    }
    optimizer_getters = {}
    if opt_extra_states is not None:
        if _NON_PARALLEL_MODULE_ATTR_NAME in opt_states:  # zero 1
            reader = _ModuleStateReader(
                [extra.non_parallel_extra_state for extra in opt_extra_states],
                [], opt_states[_NON_PARALLEL_MODULE_ATTR_NAME],
            )
            for name in reader.entries:
                if reader.has_optimizer(name):
                    optimizer_getters[name] = partial(reader.read_optimizer, name)
        else: # no zero
            # Non-parallel parameters outside ZeRO buckets retain their registration order.
            # we will read the non-parallel optimizer state from rank 0
            non_parallel_names = optimizer_state_dicts[0].get(_OPTIMIZER_NON_PARALLEL_NAMES_KEY)
            if non_parallel_names is None:
                # Legacy checkpoints had only positional states. Keep their original
                # convention when the model's parameter registration is unchanged.
                target_param_names = {name for name, param in module.named_parameters() if param.requires_grad}
                non_parallel_names = [name for name in non_parallel_states if name in target_param_names]
            locations = opt_extra_states[0].parallel_module_locs.values()
            parallel_indices = {index for loc in locations for index in range(loc.offset, loc.offset + loc.count)}
            source_indices = [
                index for index in optimizer_state_dicts[0]['param_groups'][0]['params']
                if index not in parallel_indices
            ]
            if len(non_parallel_names) != len(source_indices):
                raise ValueError("Cannot match non-parallel optimizer parameters to the target model.")
            for name, index in zip(non_parallel_names, source_indices):
                if optimizer_state_dicts[0]['state'].get(index):
                    optimizer_getters[name] = partial(_non_parallel_optimizer_state, optimizer_state_dicts[0]['state'][index])

    # parallel modules
    for module_path, extras in extra_states.items():
        if any(extra is None for extra in extras):
            raise ValueError(f"Missing checkpoint metadata for parallel module {'.'.join(module_path)}.")
        prefix = '.'.join(module_path)
        reader = _ModuleStateReader(extras, model_states.get(module_path, []), opt_states.get(prefix))
        prefix = prefix + '.' if prefix else ''
        for name in reader.model_names:
            model_getters[prefix + name] = partial(reader.read_model, name)
        for name in reader.entries:
            if reader.has_optimizer(name):
                optimizer_getters[prefix + name] = partial(reader.read_optimizer, name)

    device = device if device is not None else torch.cuda.current_device()
    module.to(device)
    model_reader = _LazyStateDict(model_getters)
    local_model_state = {}
    # a submodule registered under several names needs state under every prefix
    for prefix, child in module.named_modules(remove_duplicate=False):
        prefix = prefix + '.' if prefix else ''
        if isinstance(child, ParallelModule):
            local_model_state.update(child.trim_merged_state_dict(model_reader, prefix, device='cpu'))
            child._add_extra_state(local_model_state, prefix)
        else:
            own_state = {}
            child._save_to_state_dict(own_state, prefix, False)
            for name, _ in own_state.items():
                if name in model_reader:
                    value = model_reader[name]
                    if isinstance(value, LazyTensor):
                        # a parallel module's parameter: take the whole source tensor, so that
                        # load_state_dict still reports a shape mismatch with this target
                        value = value[tuple(slice(0, n) for n in value.shape)]
                    local_model_state[name] = value
    module.load_state_dict(local_model_state, strict=strict)
    del local_model_state

    if optimizer_state_dicts is None:
        return

    local_optimizer_state = {}
    # `parallel_module_locs` offsets index `optimizer.param_groups[0]['params']`, the parameter
    # sequence handed to the optimizer by build_optimizer. Under ZeRO that sequence holds the
    # reducers' flat bucket parameters instead of the module's own parameters.
    parallel_indices = set()
    for prefix, loc in target_opt_extra.parallel_module_locs.items():
        child = get_member_by_name(module, prefix)
        parallel_indices.update(range(loc.offset, loc.offset + loc.count))
        full_prefix = prefix + '.' if prefix and prefix != _NON_PARALLEL_MODULE_ATTR_NAME else ''
        orig_states = _LazyStateDict({
            name: optimizer_getters[full_prefix + name]
            for name in child.origin_module_metadata.origin_param_names
            if full_prefix + name in optimizer_getters
        })
        states = _construct_optim_state(child, orig_states)
        local_optimizer_state.update({loc.offset + index: state for index, state in states.items()})

    # The remaining indices belong to the trainable non-parallel parameters outside ZeRO buckets,
    # which build_optimizer hands to the optimizer in registration order. Derive them from the
    # module rather than `optimizer.param_groups`, whose entries may be wrapped (e.g. the FP32
    # copies of MixedPrecisionAdam or the concatenated child groups of HybridOptimizer).
    parallel_params = {
        id(param) for child in module.modules() if isinstance(child, ParallelModule) for param in child.parameters()
    }
    non_parallel = [
        (name, param) for name, param in module.named_parameters()
        if param.requires_grad and id(param) not in parallel_params
    ] if _NON_PARALLEL_MODULE_ATTR_NAME not in target_opt_extra.parallel_module_locs else []
    total = len(parallel_indices) + len(non_parallel)
    non_parallel_indices = [index for index in range(total) if index not in parallel_indices]
    if len(non_parallel_indices) != len(non_parallel):  # locs reach beyond the parameters handed to the optimizer
        raise ValueError("The optimizer's parameter layout does not match the module.")
    for index, (name, _) in zip(non_parallel_indices, non_parallel):
        if name in optimizer_getters:
            local_optimizer_state[index] = {
                key: value[tuple(slice(0, n) for n in value.shape)] if isinstance(value, LazyTensor) else value
                for key, value in optimizer_getters[name]().items()
            }
    _finalize_optimizer_layout(optimizer, opt_metadata, total)
    opt_metadata['state'] = local_optimizer_state
    opt_metadata['param_groups'][0]['params'] = list(range(total))
    optimizer.load_state_dict(opt_metadata)


def align_extra_states(old: ExtraState, current: ExtraState, label: str = 'module') -> Dict[str, str]:
    """
    Check that a parallel module saved with extra state `old` can be loaded into the module with
    extra state `current`: same rank, parallel layout, original model metadata, optimizer
    parameter order, ZeRO index maps and ZeRO-3 layout; generated names and tensor IDs may
    differ. Return the mapping from old to current local names, or raise ValueError.
    """
    def attr_meta_identity(meta: AttrMeta) -> tuple:
        key = asdict(meta)
        # Remove tensor ID from the key as it is not used for identity
        key.pop('tid', None)
        # slice is not hashable in old versions of Python
        key['slicers'] = tuple((s.start, s.stop, s.step) for s in meta.slicers)
        return tuple(key.values())

    def zero3_attr_meta_identity(meta: Zero3AttrMeta) -> tuple:
        key = asdict(meta)
        key.pop('attr_name', None)
        return tuple(key.values())

    if old.rank != current.rank:
        raise ValueError(f"Cannot align {label}: checkpoint rank changed")

    for field_name in ('plan_ngpus', 'runtime_ngpus', 'use_zero', 'zero_ngroups'):
        if getattr(old.compute_config, field_name) != getattr(current.compute_config, field_name):
            raise ValueError(f"Cannot align {label}: {field_name} changed; load a merged checkpoint instead")

    for field_name in ('origin_param_names', 'origin_state_dict_names', 'origin_shared_param_names'):
        if getattr(old, field_name) != getattr(current, field_name):
            raise ValueError(f"Cannot align {label}: original model metadata {field_name} changed; load a merged checkpoint instead")

    candidates: Dict[tuple, str] = {
        attr_meta_identity(meta): name
        for name, meta in current.param_area_map.items()
    }
    if len(candidates) != len(current.param_area_map):
        raise ValueError(f"Cannot align {label}: ambiguous shard metadata in module param_area_map")

    # Map old parameter names to new parameter names
    name_map: Dict[str, str] = {}

    for old_name, meta in old.param_area_map.items():
        # Consume each match once to keep the old and new shard names in one-to-one correspondence.
        match = candidates.pop(attr_meta_identity(meta), None)
        if match is None:
            raise ValueError(
                f"Cannot align {label} {old_name}: expected one match for "
                f"{meta.orig_name} with the same shard metadata, found {match}"
            )
        name_map[old_name] = match

    if candidates:
        raise ValueError(f"Cannot align {label}: parameter names are missing from shard metadata")

    # Optimizer state uses positional IDs (or bucket offsets), not model keys.
    if [name_map[name] for name in old.cube_param_names] != current.cube_param_names:
        raise ValueError(f"Cannot align {label}: optimizer parameter order changed")
    for field_name in ('zero', 'model_idx2opt_idx', 'opt_idx2ranks'):
        if getattr(old, field_name) != getattr(current, field_name):
            raise ValueError(f"Cannot align {label}: optimizer layout {field_name} changed")

    # zero3 config
    old_zero3 = {
        name_map[name]: zero3_attr_meta_identity(meta)
        for name, meta in old.zero3_param_metadata.items()
    } if old.zero3_param_metadata else {}
    new_zero3 = {
        name: zero3_attr_meta_identity(meta)
        for name, meta in current.zero3_param_metadata.items()
    } if current.zero3_param_metadata else {}
    if old_zero3 != new_zero3:
        raise ValueError(f"Cannot align {label}: ZeRO-3 parameter layout changed")

    return name_map


def _check_optimizer_layout(
    optimizer: torch.optim.Optimizer, optimizer_state_dict: Dict[str, Any], *, allow_legacy: bool = False,
) -> None:
    """
    Raise ValueError unless the per-rank optimizer state dict fits the optimizer built by
    `build_optimizer`. The model's extra states do not cover the optimizer side: the parameter
    locations, and the virtual module formed by non-parallel parameters under ZeRO, whose bucket
    layout (e.g. `zero_ngroups`) can change while every real parallel module stays the same.
    """
    from nnscaler.parallel import OptimizerExtraState  # nnscaler.parallel imports this module

    current: Optional[OptimizerExtraState] = getattr(optimizer, '_extra_state', None)
    if current is None:
        raise ValueError("Cannot check the optimizer state dict: the optimizer must be created by build_optimizer")
    if ParallelModule.EXTRA_STATE_KEY not in optimizer_state_dict:
        raise ValueError(f"Cannot check the optimizer state dict: missing {ParallelModule.EXTRA_STATE_KEY}")
    _check_non_parallel_param_order(optimizer, optimizer_state_dict)
    saved = OptimizerExtraState(**optimizer_state_dict[ParallelModule.EXTRA_STATE_KEY])
    if optimizer_state_dict.get(_OPTIMIZER_PARALLEL_SLOTS_KEY, {}) != optimizer._parallel_slots:
        raise ValueError('Cannot load optimizer: trainable parallel parameter slots changed')
    if (not allow_legacy and optimizer._non_parallel_param_names and _OPTIMIZER_NON_PARALLEL_NAMES_KEY not in optimizer_state_dict
            and saved.non_parallel_extra_state is None):
        # Positional loading cannot tell which ordinary parameter owned a legacy
        # optimizer slot. The trainer can rebuild these slots from the rank files.
        raise ValueError('Cannot verify the order of legacy non-parallel optimizer parameters')
    for field_name in ('parallel_module_locs', 'non_parallel_param_locs'):
        if getattr(saved, field_name) != getattr(current, field_name):
            raise ValueError(f"Cannot load the optimizer state dict: {field_name} changed")
    if (saved.non_parallel_extra_state is None) != (current.non_parallel_extra_state is None):
        raise ValueError("Cannot load the optimizer state dict: ZeRO for non-parallel parameters was turned on or off")
    if saved.non_parallel_extra_state is not None:
        align_extra_states(saved.non_parallel_extra_state, current.non_parallel_extra_state, 'non-parallel parameters')
    if getattr(optimizer, 'is_hybrid', False):
        groups = optimizer_state_dict['param_groups']
        if (len(groups) != 1 or groups[0].get('params') != list(range(len(optimizer._param_map)))
                or groups[0].get('param_map') != optimizer._param_map
                or groups[0].get('reverse_param_map') != optimizer._reverse_param_map
                or {i: [pg.get('params') for pg in child] for i, child in groups[0].get('children', {}).items()}
                != optimizer._child_param_ids):
            raise ValueError('Cannot load optimizer: Hybrid parameter-group layout changed')


def align_state_dict_names(
    module: torch.nn.Module,
    module_state_dict: Dict[str, Any],
    optimizer: Optional[torch.optim.Optimizer] = None,
    optimizer_state_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Check a per-rank checkpoint against the current module (and optimizer) and align the
    generated ParallelModule parameter/buffer names in it.

    Match by original name and shard metadata, ignoring generated names and tensor
    IDs. Return a shallow copy of the module state dict without copying tensors or
    modifying the input. Module prefixes, original names and partitioning must be
    unchanged. When both `optimizer` and `optimizer_state_dict` are given, the optimizer
    must be created by `build_optimizer`, and its parameter layout (parameter locations
    and the ZeRO layout of non-parallel parameters) must be unchanged; optimizer states
    need no renaming. Like the loaders, an optimizer state dict without an optimizer is
    ignored. Missing metadata or ambiguous/incompatible matches raise ValueError.
    This adapter is for sharded/deduped, not merged, state dicts.
    """
    if optimizer and optimizer_state_dict:
        _check_optimizer_layout(optimizer, optimizer_state_dict)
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

        name_map = align_extra_states(old, current, extra_key)
        key_map.update({f'{prefix}{old_name}': f'{prefix}{new_name}' for old_name, new_name in name_map.items()})
        extra_states[extra_key] = current_state[extra_key]

    # create a new adapted state dict with the same type of original state dict
    # And this can also keep the `_metadata` attached to the dict if it exists
    adapted = copy.copy(module_state_dict)
    adapted.clear()
    for key, value in module_state_dict.items():
        new_key = key_map.get(key, key)
        if new_key in adapted:
            raise ValueError(f"Cannot align checkpoint names: key collision at {new_key}")
        adapted[new_key] = extra_states.get(key, value)

    if aligned_num := sum(k != v for k, v in key_map.items()):
        logger.info("Aligned %s checkpoint parameter/buffer names", aligned_num)
    return adapted
