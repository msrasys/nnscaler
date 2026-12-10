#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from nnscaler.graph.function.dimops import IRDimops
from nnscaler.ir.operator import IRFwOperation
from nnscaler.ir.tensor import IRFullTensor, IRSubTensor
from nnscaler.policies.fn import OpPartition


@dataclass(frozen=True)
class PortLayout:
    """Static sharding state of a tensor port under a candidate op partition."""
    split_dim: Optional[int]
    is_partial: bool


@dataclass(frozen=True)
class CandidatePlan:
    """One candidate partition for an operator and its induced port layouts."""
    partition: Optional[OpPartition]
    # input index -> PortLayout
    in_layouts: Dict[int, PortLayout]
    # output index -> PortLayout
    out_layouts: Dict[int, PortLayout]


@dataclass(frozen=True)
class DataEdge:
    """Directed tensor dependency edge between two forward operators."""
    src: IRFwOperation
    src_out_idx: int
    dst: IRFwOperation
    dst_in_idx: int
    tensor: IRFullTensor
    nbytes: int


@dataclass(frozen=True)
class RedistributionInfo:
    """An edge where producer and consumer layouts differ and require communication."""
    src: IRFwOperation
    dst: IRFwOperation
    tensor: IRFullTensor
    src_layout: PortLayout
    dst_layout: PortLayout
    cost: int


@dataclass
class CompletionResult:
    """Output of bidirectional TP completion."""
    partitions: Dict[IRFwOperation, Optional[OpPartition]]
    # node -> decision source ('anchor', 'forward', 'backward', 'bidirectional', 'min_comm', 'default_replica', 'tp1')
    reasons: Dict[IRFwOperation, str]
    redistributions: List[RedistributionInfo]


def _tensor_nbytes(ftensor: IRFullTensor) -> int:
    try:
        return max(1, int(ftensor.byte_size()))
    except Exception:
        numel = 1
        for d in ftensor.shape:
            numel *= max(1, int(d))
        return max(1, numel * 2)


def _replica_candidate(node: IRFwOperation) -> CandidatePlan:
    return CandidatePlan(
        None,
        {i: PortLayout(None, False) for i, t in enumerate(node.inputs()) if isinstance(t, IRSubTensor)},
        {i: PortLayout(None, False) for i, t in enumerate(node.outputs()) if isinstance(t, IRSubTensor)},
    )


def _extract_layouts(splits: Sequence, tensors: Sequence) -> Optional[Dict[int, PortLayout]]:
    layouts: Dict[int, PortLayout] = {}
    for idx, (split, t) in enumerate(zip(splits, tensors)):
        if not isinstance(t, IRSubTensor):
            continue
        if split.isR():
            layouts[idx] = PortLayout(None, False)
        elif split.isV():
            layouts[idx] = PortLayout(None, True)
        elif split.isD() and len(split.dims) == 1:
            ndims = len(t.shape)
            layouts[idx] = PortLayout((split.dims[0] + ndims) % ndims, False)
        else:
            # Multi-dim per-tensor splits are unsupported by policies.fn.
            return None
    return layouts


def _infer_candidate(node: IRDimops, partition: OpPartition, tp_size: int) -> Optional[CandidatePlan]:
    """Infer port layouts directly from TransformRule without instantiating sub-nodes."""
    try:
        algo = node.algorithm('dim')
        if not algo.satisfy(idx=partition.input, dim=partition.dim, num=tp_size):
            return None
        rule = algo.infer(idx=partition.input, dim=partition.dim, num=tp_size)
    except Exception:
        return None
    if rule is None:
        return None

    in_layouts = _extract_layouts(rule.inputs(), node.inputs())
    out_layouts = _extract_layouts(rule.outputs(), node.outputs())
    if in_layouts is None or out_layouts is None:
        return None
    return CandidatePlan(partition, in_layouts, out_layouts)


def _dedup_candidates(cands: Iterable[Optional[CandidatePlan]]) -> List[CandidatePlan]:
    result: List[CandidatePlan] = []
    seen: Set[Tuple[Tuple[Tuple[int, PortLayout], ...], Tuple[Tuple[int, PortLayout], ...]]] = set()
    for cand in cands:
        if cand is None:
            continue
        key = (tuple(sorted(cand.in_layouts.items())), tuple(sorted(cand.out_layouts.items())))
        if key not in seen:
            seen.add(key)
            result.append(cand)
    return result


def _build_candidates(
    node: IRFwOperation,
    tp_size: int,
    fixed_partitions: Dict[IRFwOperation, Optional[OpPartition]],
    allowed_partitions: Dict[IRFwOperation, Sequence[Optional[OpPartition]]],
    skip_dynamic_dims: bool,
) -> List[CandidatePlan]:
    replica = _replica_candidate(node)

    if node in fixed_partitions:
        part = fixed_partitions[node]
        if part is None:
            return [replica]
        if not isinstance(node, IRDimops):
            raise ValueError(f"Cannot partition non-IRDimops operator {node} ({node.signature}) with {part}")
        cand = _infer_candidate(node, part, tp_size)
        if cand is None:
            raise ValueError(
                f"Operator {node} ({node.signature}) cannot be partitioned with {part} for tp_size={tp_size}"
            )
        return [cand]

    if tp_size <= 1 or not isinstance(node, IRDimops):
        return [replica]

    if node in allowed_partitions:
        cands = _dedup_candidates(
            replica if p is None else _infer_candidate(node, p, tp_size)
            for p in allowed_partitions[node]
        )
        if not cands:
            raise ValueError(
                f"No valid partition candidate for {node} ({node.signature}) "
                f"among allowed={allowed_partitions[node]} with tp_size={tp_size}"
            )
        return cands

    raw_cands: List[Optional[CandidatePlan]] = [replica]
    for idx, dim in node.transform_space():
        tensor = node.input(idx)
        if isinstance(tensor, IRSubTensor) and (not skip_dynamic_dims or tensor.dim_tracks[dim].is_constant):
            raw_cands.append(_infer_candidate(node, OpPartition(input=idx, dim=dim), tp_size))
    return _dedup_candidates(raw_cands)


def _edge_cost(out_layout: PortLayout, in_layout: PortLayout, nbytes: int) -> int:
    if out_layout == in_layout and not out_layout.is_partial:
        return 0
    return 2 * nbytes if out_layout.is_partial else nbytes


def complete_tensor_partitions(
    nodes: Sequence[IRFwOperation],
    tp_size: int,
    *,
    fixed_partitions: Optional[Dict[IRFwOperation, Optional[OpPartition]]] = None,
    allowed_partitions: Optional[Dict[IRFwOperation, Sequence[Optional[OpPartition]]]] = None,
    stage_map: Optional[Dict[IRFwOperation, int]] = None,
    intra_stage_only: bool = True,
    skip_dynamic_dims: bool = True,
    max_iters: int = 20,
) -> CompletionResult:
    """Complete tensor partition plans bidirectionally from sparse user anchors."""
    fixed_partitions = fixed_partitions or {}
    allowed_partitions = allowed_partitions or {}

    if tp_size <= 1:
        return CompletionResult(
            partitions={n: None for n in nodes},
            reasons={n: 'tp1' for n in nodes},
            redistributions=[],
        )

    candidates = {
        node: _build_candidates(node, tp_size, fixed_partitions, allowed_partitions, skip_dynamic_dims)
        for node in nodes
    }

    producer_of: Dict[IRFullTensor, Tuple[IRFwOperation, int]] = {
        out_t.parent: (node, out_idx)
        for node in nodes
        for out_idx, out_t in enumerate(node.outputs())
        if isinstance(out_t, IRSubTensor)
    }

    edges: List[DataEdge] = []
    out_edges: Dict[IRFwOperation, List[DataEdge]] = {n: [] for n in nodes}
    in_edges: Dict[IRFwOperation, List[DataEdge]] = {n: [] for n in nodes}

    for dst in nodes:
        for in_idx, in_t in enumerate(dst.inputs()):
            if not isinstance(in_t, IRSubTensor):
                continue
            prod = producer_of.get(in_t.parent)
            if prod is None or prod[0] is dst:
                continue
            src, out_idx = prod
            if intra_stage_only and stage_map is not None and stage_map.get(src) != stage_map.get(dst):
                continue
            edge = DataEdge(src, out_idx, dst, in_idx, in_t.parent, _tensor_nbytes(in_t.parent))
            edges.append(edge)
            out_edges[src].append(edge)
            in_edges[dst].append(edge)

    decided: Dict[IRFwOperation, CandidatePlan] = {}
    reasons: Dict[IRFwOperation, str] = {}

    # Seed strictly from user anchors so passive non-dimops replicas do not pull neighbors to replica.
    anchors: Set[IRFwOperation] = set()
    queue: deque[IRFwOperation] = deque()
    for node in nodes:
        if node in fixed_partitions or (node in allowed_partitions and len(candidates[node]) == 1):
            decided[node] = candidates[node][0]
            reasons[node] = 'anchor'
            anchors.add(node)
            queue.append(node)

    # Pass 1: Bidirectional zero-cost fixed-point propagation from anchors.
    in_queue: Set[IRFwOperation] = set(queue)
    while queue:
        cur = queue.popleft()
        in_queue.discard(cur)
        for nb in [e.dst for e in out_edges[cur]] + [e.src for e in in_edges[cur]]:
            if nb in decided:
                continue
            nb_cands = candidates[nb]
            if len(nb_cands) == 1:
                decided[nb] = nb_cands[0]
                reasons[nb] = 'default_replica'
                continue

            has_fwd = any(e.src in decided and reasons[e.src] != 'default_replica' for e in in_edges[nb])
            has_bwd = any(e.dst in decided and reasons[e.dst] != 'default_replica' for e in out_edges[nb])
            if not (has_fwd or has_bwd):
                continue

            zero_cands = [
                cand for cand in nb_cands
                if sum(
                    _edge_cost(decided[e.src].out_layouts[e.src_out_idx], cand.in_layouts[e.dst_in_idx], e.nbytes)
                    for e in in_edges[nb] if e.src in decided and reasons[e.src] != 'default_replica'
                ) + sum(
                    _edge_cost(cand.out_layouts[e.src_out_idx], decided[e.dst].in_layouts[e.dst_in_idx], e.nbytes)
                    for e in out_edges[nb] if e.dst in decided and reasons[e.dst] != 'default_replica'
                ) == 0
            ]
            if len(zero_cands) == 1:
                decided[nb] = zero_cands[0]
                reasons[nb] = 'bidirectional' if (has_fwd and has_bwd) else ('forward' if has_fwd else 'backward')
                if nb not in in_queue:
                    queue.append(nb)
                    in_queue.add(nb)

    # Pass 2: Coordinate-descent min-comm solver on nodes reachable from any anchor.
    reachable: Set[IRFwOperation] = set(anchors)
    bfs: deque[IRFwOperation] = deque(anchors)
    while bfs:
        u = bfs.popleft()
        for nb in [e.dst for e in out_edges[u]] + [e.src for e in in_edges[u]]:
            if nb not in reachable:
                reachable.add(nb)
                bfs.append(nb)

    undecided = [n for n in nodes if n not in decided and n in reachable]
    current: Dict[IRFwOperation, CandidatePlan] = {n: decided.get(n, candidates[n][0]) for n in nodes}

    def _incident_cost(node: IRFwOperation, cand: CandidatePlan) -> int:
        return sum(
            _edge_cost(current[e.src].out_layouts[e.src_out_idx], cand.in_layouts[e.dst_in_idx], e.nbytes)
            for e in in_edges[node]
        ) + sum(
            _edge_cost(cand.out_layouts[e.src_out_idx], current[e.dst].in_layouts[e.dst_in_idx], e.nbytes)
            for e in out_edges[node]
        )

    for it in range(max_iters):
        changed = False
        for node in (undecided if it % 2 == 0 else reversed(undecided)):
            best = min(candidates[node], key=lambda c: _incident_cost(node, c))
            if best is not current[node] and _incident_cost(node, best) < _incident_cost(node, current[node]):
                current[node] = best
                changed = True
        if not changed:
            break

    for node in undecided:
        reasons[node] = 'min_comm'
    for node in nodes:
        reasons.setdefault(node, 'default_replica')

    redistributions = [
        RedistributionInfo(
            e.src, e.dst, e.tensor,
            current[e.src].out_layouts[e.src_out_idx],
            current[e.dst].in_layouts[e.dst_in_idx],
            cost,
        )
        for e in edges
        if (cost := _edge_cost(
            current[e.src].out_layouts[e.src_out_idx],
            current[e.dst].in_layouts[e.dst_in_idx],
            e.nbytes,
        )) > 0
    ]

    return CompletionResult(
        partitions={n: current[n].partition for n in nodes},
        reasons=reasons,
        redistributions=redistributions,
    )
