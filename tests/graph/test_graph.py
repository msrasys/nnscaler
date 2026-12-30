#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import pytest
import torch

from nnscaler.ir.tensor import IRFullTensor, IRSubTensor
from nnscaler.ir.operator import IRFwOperation
from nnscaler.graph.graph import IRGraph
from nnscaler.graph.segment import IRSegment
from nnscaler.graph.function.anchor import IRGraphAnchor
from nnscaler.parallel import _gen_graph

from ..utils import replace_all_device_with


def test_graph_from_logic():

    node = IRFwOperation("test", "test",
                         inputs=[IRFullTensor([256, 256])],
                         num_outputs=1,
                         # kwargs
                         kw={
                           'a':[IRFullTensor([128, 256]),],
                           'b':IRFullTensor([128, 128])
                        },
                         t=IRFullTensor([128, 256]))
    output = IRFullTensor([128, 256])
    node.set_output(0, output)
    graph = IRGraph.from_logic_graph([node], [node.input(0)], [output], 'GenModule')
    assert len(graph.nodes()) == 1
    node = graph.node(0)
    print(node.kwargs)
    assert isinstance(node.input(0), IRSubTensor)
    assert isinstance(node.output(0), IRSubTensor)
    assert isinstance(node.kwargs['kw']['a'][0], IRSubTensor)
    assert isinstance(node.kwargs['kw']['b'], IRSubTensor)
    assert isinstance(node.kwargs['t'], IRSubTensor)


def test_graph_kwargs_track():

    node = IRFwOperation("test", "test",
                         inputs=[IRFullTensor([256, 256])],
                         num_outputs=1,
                         # kwargs
                         kw={
                           'a':[IRFullTensor([128, 256]),],
                           'b':IRFullTensor([128, 128])
                        },
                         t=IRFullTensor([128, 256]))
    output = IRFullTensor([128, 256])
    node.set_output(0, output)
    graph = IRGraph.from_logic_graph([node], [node.input(0), node.kwargs['t']], [output], 'GenModule')
    assert len(graph.nodes()) == 1
    assert len(graph.full_tensors()) == 5
    args = [IRFullTensor([256, 256]).tosub(), IRFullTensor([128, 256]).tosub()]
    # forward replace
    graph(*args)
    assert graph.input(0) == args[0]
    assert graph.input(1) == args[1]
    assert graph.node(0).kwargs['t'] == args[1]


def test_recompute_and_offload_reject_empty_nodes():
    graph = IRGraph([], [], [], 'GenModule')

    with pytest.raises(AssertionError, match='Cannot recompute empty list of nodes'):
        graph.recompute([])
    with pytest.raises(AssertionError, match='Cannot offload empty list of nodes'):
        graph.offload([])


class _MLP(torch.nn.Module):
    def __init__(self, nlayers=4):
        super().__init__()
        self.fcs = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(nlayers)])

    def forward(self, data):
        x = data['x']
        for fc in self.fcs:
            x = torch.relu(fc(x))
        return x.sum()


def _traced_graph(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    graph, _ = _gen_graph(
        _MLP(), {'data': {'x': torch.randn(4, 8)}}, outdir,
        constant_folding=True, end2end_mode=True,
    )
    fnodes = [n for n in graph.nodes() if isinstance(n, IRFwOperation) and not isinstance(n, IRGraphAnchor)]
    return graph, fnodes


def _assert_indexes_consistent(graph: IRGraph):
    """Check the membership indexes and lookups against a brute-force walk of `_nodes`."""
    def walk(seg, path):
        assert seg._node_set == set(seg._nodes)
        assert seg._sub_segments == {n for n in seg._nodes if isinstance(n, IRSegment)}
        for idx, node in enumerate(seg._nodes):
            yield node, seg, path + (idx,)
            if isinstance(node, IRSegment):
                yield from walk(node, path + (idx,))

    expected = list(walk(graph, ()))
    for node, parent, path in expected:
        assert graph.exist(node)
        assert graph.index(node).indices == path
        assert graph.segment(node) is parent
    nodes = [node for node, _, _ in expected]
    assert [pos.indices for pos in graph.multi_index(nodes)] == [path for _, _, path in expected]


@replace_all_device_with('cpu')
def test_segment_indexes_track_nested_transformations(tmp_path):
    graph, fnodes = _traced_graph(tmp_path)
    graph.staging([fnodes[0], fnodes[len(fnodes) // 2]])
    _assert_indexes_consistent(graph)

    # transform nodes that now live inside stage segments
    linears = [n for n in graph.select(ntype=IRFwOperation) if n.name == 'linear']
    replicated, partitioned = linears[0], linears[-1]
    assert graph.segment(replicated) is not graph and graph.segment(partitioned) is not graph
    graph.replicate(replicated, times=2)
    graph.partition(partitioned, partitioned.algorithm('dim'), idx=1, dim=0, num=2)
    _assert_indexes_consistent(graph)
    for node in (replicated, partitioned, partitioned.mirror):
        assert not graph.exist(node)


@replace_all_device_with('cpu')
@pytest.mark.parametrize('primitive', ['blocking', 'staging'])
def test_repeated_stage_boundaries(tmp_path, primitive):
    graph, fnodes = _traced_graph(tmp_path / 'repeated')
    first, mid = fnodes[0], fnodes[len(fnodes) // 2]
    positions = graph.multi_index([mid, first, mid])
    assert positions[0] == positions[2] == graph.index(mid)
    assert positions[1] == graph.index(first)

    # a repeated boundary yields an empty stage, which is skipped
    getattr(graph, primitive)([first, first, mid])
    ref_graph, ref_fnodes = _traced_graph(tmp_path / 'reference')
    getattr(ref_graph, primitive)([ref_fnodes[0], ref_fnodes[len(ref_fnodes) // 2]])
    assert [type(n) for n in graph.nodes()] == [type(n) for n in ref_graph.nodes()]
    assert [s.nnodes for s in graph.select(ntype=IRSegment, flatten=False)] == \
        [s.nnodes for s in ref_graph.select(ntype=IRSegment, flatten=False)]
    _assert_indexes_consistent(graph)


@replace_all_device_with('cpu')
def test_segment_insert_rejects_duplicate_node(tmp_path):
    graph, fnodes = _traced_graph(tmp_path)
    nnodes = graph.nnodes
    with pytest.raises(ValueError, match='already in the segment'):
        graph.insert(fnodes[0], 0)
    assert graph.nnodes == nnodes
    _assert_indexes_consistent(graph)


@replace_all_device_with('cpu')
def test_load_graph_dump_without_membership_indexes(tmp_path):
    graph, _ = _traced_graph(tmp_path)
    # graph dumps from versions without the indexes only carry `_nodes`
    del graph._node_set
    del graph._sub_segments
    graph.dump(tmp_path / 'graph.ckp')

    loaded = IRGraph.load(tmp_path / 'graph.ckp')
    _assert_indexes_consistent(loaded)


def test_graph_dump_keeps_cells(tmp_path):
    """
    A dump keeps `IRObject.cell`, the source of `IRObject.device`,
    including an owner the graph does not hold and so `IRGraph.from_dill` cannot rebuild
    (here the gradient's holder from `IR.set_object_device`);
    a dump of an older version, which drops cells, still loads.
    """
    import dill
    from nnscaler.ir.cten import IR
    from nnscaler.ir.unique import IDGenerator

    node = IRFwOperation('test', 'test', inputs=[IRFullTensor([4, 4], requires_grad=True)], num_outputs=1)
    node.set_output(0, IRFullTensor([4, 4]))
    graph = IRGraph.from_logic_graph([node], [node.input(0)], [node.output(0)], 'GenModule')
    graph.node(0).device = 1
    graph.node(0).input(0).grad = IR.copy_and_set_object_device(graph.node(0).input(0), 2)

    graph.dump(tmp_path / 'graph.ckp')
    loaded_node = IRGraph.load(tmp_path / 'graph.ckp').node(0)
    assert all(t.cell is loaded_node for t in loaded_node.iobjs() + loaded_node.oobjs())
    assert loaded_node.input(0).device == (1,) and loaded_node.input(0).grad.device == (2,)

    # older versions dumped `(id_state, graph)` with one plain `dill.dumps` and dropped every cell:
    # `IRGraph.from_dill` rebuilds the owners held by the graph, not the gradient's
    with IR.no_cell_pickle_context():
        (tmp_path / 'old.ckp').write_bytes(dill.dumps((IDGenerator().get_states(), graph)))
    old_node = IRGraph.load(tmp_path / 'old.ckp').node(0)
    assert old_node.input(0).cell is old_node and old_node.input(0).device == (1,)
    assert old_node.input(0).grad.device == ()
    with pytest.raises(ValueError, match='carries no IRObject cells'):
        IR.loads((tmp_path / 'old.ckp').read_bytes())


def test_dumps_from_threads_keep_their_cells():
    """`IR.dumps` patches a class-wide `__getstate__`: dumps from several threads must not mix up their cells."""
    from concurrent.futures import ThreadPoolExecutor
    from nnscaler.ir.cten import IR, IRObject

    def make_nodes(device):
        nodes = []
        for _ in range(10):
            node = IRFwOperation('test', 'test', inputs=[IRFullTensor([2]).tosub()], num_outputs=0)
            node.device = device
            nodes.append(node)
        return nodes

    def dump_and_load(device):
        for _ in range(50):
            for node in IR.loads(IR.dumps(make_nodes(device))):
                assert node.input(0).cell is node and node.input(0).device == (device,)

    with ThreadPoolExecutor(max_workers=4) as executor:
        for future in [executor.submit(dump_and_load, device) for device in range(4)]:
            future.result()                                # re-raises a worker's assertion or error
    assert '__getstate__' not in IRObject.__dict__


@pytest.mark.parametrize('fallback', [False, True])
def test_codegen_worker_stream_keeps_closures_and_ir_cells(tmp_path, monkeypatch, fallback):
    import pickle
    import nnscaler.parallel as parallel
    from nnscaler.ir.cten import IR, IRObject

    node = IRFwOperation('op', 'op', inputs=[IRObject('x')], num_outputs=0)
    node.device = 3
    shared = [node.input(0)]

    def emit():
        return shared

    if fallback:
        class PartialWrite:
            def __init__(self, stream, **kwargs):
                self.stream = stream

            def dump(self, obj):
                self.stream.write(b'partial payload')
                raise pickle.PicklingError('unsupported callable')

        monkeypatch.setattr(parallel, 'CodegenPickler', PartialWrite)

    filename = tmp_path / 'worker-args.pkl'
    parallel._dump_codegen_worker_args((node, emit, shared), filename)
    with filename.open('rb') as stream:
        restored, closure, aliases = IR.load(stream)
        assert not stream.read(1)
    assert closure() is aliases
    assert aliases[0] is restored.input(0)
    assert aliases[0].cell is restored and aliases[0].device == (3,)
    assert '__getstate__' not in IRObject.__dict__


def test_codegen_worker_stream_preserves_shared_nonlocal(tmp_path):
    from nnscaler.ir.cten import IR
    from nnscaler.parallel import _dump_codegen_worker_args

    count = 0

    def advance():
        nonlocal count
        count += 1

    def read():
        return count

    path = tmp_path / 'args.pkl'
    _dump_codegen_worker_args((None, advance, read, read.__closure__[0]), path)
    with path.open('rb') as stream:
        _, write, load, cell = IR.load(stream)
    write()
    assert load() == cell.cell_contents == 1
    assert write.__closure__[0] is load.__closure__[0] is cell


def test_codegen_worker_stream_keeps_fast_path_for_reshape_rules(tmp_path, monkeypatch):
    import torch
    import nnscaler.parallel as parallel
    from nnscaler.flags import CompileFlag
    from nnscaler.graph.function.dimops import IRDimops
    from nnscaler.graph.parser.converter import to_fx_graph, to_ir_graph
    from nnscaler.ir.cten import IR

    class Reshapes(torch.nn.Module):
        def forward(self, x):
            return x.reshape(2, 2, 8), x.view(8, 4)

    monkeypatch.setattr(CompileFlag, 'trace_strategy', 'cpu')
    args = {'x': torch.randn(4, 8)}
    graph = to_ir_graph(to_fx_graph(Reshapes(), args), args, attr_savedir=tmp_path, constant_folding=True)
    nodes = [node for node in graph.nodes() if isinstance(node, IRDimops) and node.transform_rules]
    # reshape has two rules whose modifiers share closure cells; view has one.
    assert sorted(len(node.transform_rules) for node in nodes) == [1, 2]

    dumps = []
    original = IR.dump
    monkeypatch.setattr(IR, 'dump', lambda *a, **k: dumps.append(k) or original(*a, **k))
    path = tmp_path / 'worker-args.pkl'
    parallel._dump_codegen_worker_args((None, nodes), path)
    assert len(dumps) == 1 and 'pickler_type' in dumps[0], 'fell back to dumping the whole plan with dill'

    with path.open('rb') as stream:
        _, restored = IR.load(stream)
    for node, copy in zip(nodes, restored):
        for rule, rule_copy in zip(node.transform_rules, copy.transform_rules):
            for num in (1, 2):
                assert rule_copy.modifier()(dict(node.kwargs), 0, 0, num, 0) == rule.modifier()(dict(node.kwargs), 0, 0, num, 0)


class _BaseEmitter:
    def emit(self):
        return 'base'


class _ChildEmitter(_BaseEmitter):
    def emit(self):
        return 'child'


def test_codegen_worker_stream_keeps_base_method_selected_through_super(tmp_path):
    from nnscaler.ir.cten import IR
    from nnscaler.parallel import _dump_codegen_worker_args

    instance = _ChildEmitter()
    path = tmp_path / 'args.pkl'
    _dump_codegen_worker_args((None, super(_ChildEmitter, instance).emit, instance.emit), path)
    with path.open('rb') as stream:
        _, base_emit, child_emit = IR.load(stream)
    assert (base_emit(), child_emit()) == ('base', 'child')

