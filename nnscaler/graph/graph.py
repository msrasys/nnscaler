#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""
IRGraph:
    a graph that is composed by node (IRFwOperation) and edge (IRTensor).

    Note the device of graph.inputs() can be different of the same input
    tensor of operation node in the graph. In this case, a move operation
    will be inserted at scheduling time.
"""

from typing import BinaryIO, Union, Tuple, List, Optional, Dict, Any, TYPE_CHECKING
import logging
import copy
import hashlib
import io

from nnscaler.ir.cten import IRTensor, IRCell, IRObject, IR
from nnscaler.ir.unique import IDGenerator
from nnscaler.ir.operator import IRBpOperation, IRFwOperation, IRDataOperation
from nnscaler.ir.tensor import IRFullTensor, IRSubTensor, ValueMap

from nnscaler.graph.function.function import Identity
from nnscaler.graph.function.anchor import IRGraphAnchor
from nnscaler.graph.function.pyfunc import IRPyFunc
from nnscaler.graph.function.dimops import IRDimops, OpAnno
from nnscaler.graph.segment import IRSegment, IRSegmentExpander, CellPosition

from nnscaler.algorithm.generics import GenericDistAlgo


if TYPE_CHECKING:
    from nnscaler.graph.schedule.schedplan import SchedulePlan, SchedulePlanType


_logger = logging.getLogger(__name__)
FOp = Union[IRFwOperation, IRDataOperation]


class IRGraph(IRSegment):
    """
    IRGraph.

    IRGraph is used for reprensting a distributed training iteration.
    """

    def __init__(self, nodes: List[IRCell], inputs: List[IRTensor], outputs: List[IRTensor],
                 module_name: str):

        super().__init__(nodes, inputs, outputs, module_name)

        self._sched = None  # the schedule strategy
        self._expander = None  # the graph expander

    @property
    def train(self) -> bool:
        """!
        Train flag.

        @return train bool: True if backward is required, otherwise False (inference only).
        """
        return any(not n.isfw() for n in reversed(self._nodes))

    @property
    def expander(self) -> 'IRGraphExpander':
        return self._expander

    @expander.setter
    def expander(self, expander: 'IRGraphExpander'):
        self._expander = expander

    # ================ Deep Learning Interfalce ======================

    def __call__(self, *args):
        """
        Register forward action
        """
        return self.forward(*args)

    def forward(self, *args: IRObject) -> Union[IRTensor, Tuple[IRTensor]]:
        """Forward the IRGraph to add model nodes into program.
        Args:
            args (Tuple[IRObject, ...]): input IRObjects

        Returns:
            Any: output that can be nested structure of IRObjects
        """
        if not all(isinstance(arg, IRObject) for arg in args):
            raise TypeError("Expected input arguments to be IRObject")

        # align graph with input tensors
        iobjs: Tuple[IRObject, ...] = self.inputs()
        if len(args) != len(iobjs):
            _logger.error(
                f'cube graph forward: skipping arguments due to len(args) != len(itensors): '
                f'{len(args)} != {len(iobjs)}'
            )
            if len(args) > len(iobjs):
                args = args[:len(iobjs)]
                _logger.warning(f'cube graph forward: args shrinked into {args}')
            else:
                raise RuntimeError('len(args) < len(itensors)')

        # replace the graph input tensors with provided input tensors
        # this is to connect outside-model operators like dataloader.
        for idx, (iobj, arg) in enumerate(zip(iobjs, args)):
            # reset input
            self.set_input(idx, arg)
            # replace node inputs, kwargs and outputs
            for producer in self.producers(iobj.parent):
                with self.update(producer):
                    producer.replace_output(iobj, arg)
            for consumer in self.consumers(iobj.parent):
                with self.update(consumer):
                    consumer.replace_input(iobj, arg)
            # reset output
            self.replace_output(iobj, arg)

        # set global graph, so @compile can access it.
        # @compile needs a global graph to work
        from nnscaler.program import Program, is_global_graph_enabled
        if is_global_graph_enabled():
            Program().add_nodes(self.nodes())

        # return the output of the graph
        # the return value simulates the output of the model `forward`
        # e.g. If there is only one output, return the output tensor directly instead of a tuple
        if len(self.outputs()) == 1:
            return self.output(0)
        else:
            return self.outputs()

    def backward(self, loss: Optional[IRSubTensor] = None):
        """
        Backward the graph from the entry tensor of loss to complete the graph with backward operators.

        This will infer tensors' gradients by following rules:

        Conditions must satisfy for an forward op having its backward op:
            * one of its output tensors requires gradient
            * one of its output tensors is consumed by other forward ops

        For operators that doesn't need backward, all gradients of their
        input/output tensors will make to None (despite require_grad is True)

        Note grad of input tensors of a IRPyFunc will be None and we will not
        generate a backward node for IRPyFunc.

        Args:
            loss (IRSubTensor): the loss tensor, must be in the output
            of current graph. The loss shape should be (1,)

        Returns:
            self (IRGraph): updated graph with backward operators
        """
        # set mirror as self
        self._mirror = self

        if loss is not None:  # optimize graph with loss
            # set loss gradient
            loss.parent.to_loss()

        # update input gradient
        # Please note `infer_grad` will not set the grad of input tensors.
        for t in IRGraph.get_objects_from_complex(self.inputs()):
            if isinstance(t, IRSubTensor) and t.requires_grad:
                t.grad = t.parent.grad.tosub()

        # update output gradient
        # Please note `infer_grad` will not set the grad of output tensors.
        for t in IRGraph.get_objects_from_complex(self.outputs()):
            if isinstance(t, IRSubTensor) and t.requires_grad:
                t.grad = t.parent.grad.tosub()

        # infer gradient
        for ftensor in self.full_tensors():
            self.infer_grad(ftensor)

        # create backward node
        for fnode in self.nodes()[::-1]:
            assert not isinstance(fnode, IRSegment), "Internal Error: Segment should not appear for now"
            if not isinstance(fnode, IRFwOperation): continue
            outputs = [t for t in fnode.oobjs() if isinstance(t, IRSubTensor)]
            # no backward op generated for fnode
            if all(t.grad is None for t in outputs):
                continue
            # create backward op and insert to graph
            bwop = self.create_bwop(fnode)
            self.insert(bwop, self.nnodes)

        return self

    # ========================== Graph Creation ========================

    @staticmethod
    def from_logic_graph(nodes: List[IRCell],
                         inputs: List[Any], outputs: List[Any],
                         module_name: str):
        """Generate IRGraph from logical graph (IRFullTensor)

        Args:
            nodes (List[IRCell]): nodes of the graph
            inputs (List[Any]): graph inputs
            outputs (List[Any]): graph outputs
            module_name (str): graph name

        Returns:
            IRGraph: the graph with each tensor is IRSubTensor.
        """
        # currently fx graph always has only one output
        assert len(outputs) == 1, "Single output graph is expected"
        if isinstance(outputs[0], tuple):
            # fx graph will always wrap the graph output with a tuple of outputs
            # case 1: the return value of graph looks like `return x, y, z`
            #    here `outputs` will be `[(x,y,z)]`
            #    we will remove the outer tuple to make graph outputs[0]/[1]/[2] as x/y/z respectively
            # case 2: the return value of graph is a single value `return [[x]]`
            #    here `outputs` will be `[[[x]]]`
            #    just meet our requirement, no need to change
            #    the graph outputs[0] is `[[x]]``
            # case 3: the return value of graph is a single value `return x`
            #    here `outputs` will be `[x]`
            #    just meet our requirement, no need to change
            #    the graph outputs[0] is `x`
            # Please note that
            # 1. we treat `return x, y, z` and `return tuple(x, y, z)` as the same
            # 2. we treat `return (x,)` and `return x` as the same
            # Case 2 can lead to problem because it changes the return of `module.forward`,
            #    so we will raise error for this case for now.
            outputs = outputs[0]
            if isinstance(outputs, tuple) and len(outputs) == 1:
                raise RuntimeError("Single tuple outputs (like `return (x,)`) is not supported")

        modifier = lambda t: t.tosub() if isinstance(t, IRFullTensor) else t
        # input / output
        inputs = [IRCell.modify_objects_of_complex(t, modifier) for t in inputs]
        outputs = [IRCell.modify_objects_of_complex(t, modifier) for t in outputs]
        # nodes
        for node in nodes:
            for idx, ftensor in enumerate(node.inputs()):
                subtensor = IRCell.modify_objects_of_complex(ftensor, modifier)
                node.set_input(idx, subtensor)
            for idx, ftensor in enumerate(node.outputs()):
                subtensor = IRCell.modify_objects_of_complex(ftensor, modifier)
                node.set_output(idx, subtensor)
            for key in node.kwargs.keys():
                subtensor = IRCell.modify_objects_of_complex(node.kwargs[key], modifier)
                node.set_kwarg(key, subtensor)

        graph = IRGraph(nodes, inputs, outputs, module_name)

        # check IRPyFunc
        requires_grad_pyfunc: List[IRPyFunc] = []
        for node in nodes:
            if not isinstance(node, IRPyFunc): continue
            if any(isinstance(t, IRSubTensor) and t.requires_grad for t in node.outputs()):
                requires_grad_pyfunc.append(node)
        if len(requires_grad_pyfunc) > 0:
            dscp = (f'nnScaler does not support to compute gradients for IRPyFunc.\n'
                    f'Following nodes require gradients, this may trigger error in backward:\n')
            for node in requires_grad_pyfunc:
                dscp += f'\t{node.signature}, cid: {node.cid}\n'
            _logger.warning(dscp)

        # check unused outputs
        unused_obj_nodes: Dict[IRObject, List[IRCell]] = {}
        graph_output_objects = [
            obj.parent for obj in IRSegment.get_objects_from_complex(graph.outputs())]
        for obj in graph.full_objects():
            # loss tensor will always not used
            if isinstance(obj, IRFullTensor) and obj.is_loss(): continue
            # we don't need to show unused backward ops
            if isinstance(obj, IRFullTensor) and obj.is_grad(): continue
            consumers = graph.consumers(obj)
            if len(consumers) == 0 and obj not in graph_output_objects:
                producers = [n for n in graph.producers(obj) if not isinstance(n, IRGraphAnchor)]
                if len(producers) > 0:
                    unused_obj_nodes.setdefault(obj, []).extend(graph.producers(obj))
        if len(unused_obj_nodes) > 0:
            dscp = (f'Following returns of nodes are not used by any other nodes.\n'
                    f'Please consider to remove them in the user defined model.\n')
            for obj, unused_nodes in unused_obj_nodes.items():
                dscp += f'{obj}:\n'
                for node in unused_nodes:
                    if node.comment is not None:
                        dscp += f'\t{node.comment}\n\t{node.name} (cid={node.cid})\n'
                    else:
                        dscp += f'\t{node.name} (cid={node.cid})\n'
            _logger.warning(dscp)

        return graph

    def use_dataloader_input(self):
        """
        connect the graph with dataloader input.
        """
        # replace graph inputs with dataloader
        # the IRObject representing the `dataloader` instance, which is only used by the
        # IRDataOperation. Since we already know the output of the dataloader,
        # we don't need to set the value for it.
        ir_root_obj = IRObject(name='dataloader', value=None, is_constant=False)
        ir_root_obj.value_track.with_no_dep()
        data_op = IRDataOperation(ir_root_obj, self.inputs())
        # add the data operation to the graph, which will use `next` to get data.
        self.insert(data_op, 0)
        self.reset_inputs(1)
        self.set_input(0, ir_root_obj)

    def legacy_emit_signatures(self) -> List[str]:
        """
        Signatures of the operators in this graph whose registered `emit_fn` has the legacy
        signature `(node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs)`.

        Such operators hard-code runtime ranks in the generated code, so the code of a graph
        using one cannot be shared across scale units (see `ModuleCodeGen`).
        """
        # local import: `nnscaler.graph.parser.register` imports `nnscaler.graph.function`
        from nnscaler.graph.parser.register import CustomizedOps, accepts_emit_context
        signatures = []
        for node in self.select(ntype=IRFwOperation, flatten=True):
            emit_fn = CustomizedOps.kOpEmit.get(node.signature)
            if emit_fn is not None and not accepts_emit_context(emit_fn) and node.signature not in signatures:
                signatures.append(node.signature)
        return signatures

    def no_backward(self):
        """
        Set all tensors with requires_grad=False to simulate no backward scenario (inference only).
        """
        if any(isinstance(node, IRBpOperation) for node in self.nodes()):
            raise RuntimeError("Cannot set no_backward for a graph with backward operators")
        for ftensor in self.full_tensors():
            ftensor.requires_grad = False

    ##### Transformation Primitives #####

    def replicate(self, node: Union[IRFwOperation, IRDataOperation], times=1) -> List[IRCell]:
        """
        Partition Primitive:
            - replicate: replicate a forward or data operation multiple times.

        Each input and output will be replicated with no gradient accumulation.

        The backward of the forward operation will automatically be replicated.

        @param node Union[IRFwOperation, IRDataOperation]

        @return ops List[IRCell]: the replicated operators
        """
        if not isinstance(node, (IRFwOperation, IRDataOperation)):
            raise TypeError("Expected op to be forward op or data op")
        if not isinstance(times, int) or times < 1:
            raise TypeError("Expected times to be int and >= 1")
        if node.name == 'multiref':
            return [node]
        if isinstance(node, IRPyFunc):
            return [node]

        fsegment: IRSegment = self.segment(node)
        # replicate
        fnodes = [node.replicate() for _ in range(times)]
        # set gradient
        for fnode in fnodes:
            for rtensor, itensor in zip(fnode.inputs(), node.inputs()):
                if isinstance(rtensor, IRSubTensor):
                    rtensor.grad = copy.copy(itensor.grad)
            for rtensor, itensor in zip(fnode.outputs(), node.outputs()):
                if isinstance(rtensor, IRSubTensor):
                    rtensor.grad = copy.copy(itensor.grad)
        # insert forward
        for fnode in fnodes:
            self.copy_node_meta_info(node, fnode)
        fsegment.replace(node, fnodes)
        # insert backward
        bsegment: IRSegment = fsegment.mirror
        if isinstance(node.mirror, IRCell):
            bnodes = [node.mirror.replicate() for _ in range(times)]
            for bnode, fnode in zip(bnodes, fnodes[::-1]):
                IRCell.make_pair(fnode, bnode)
                bnode.device = fnode.device
            bsegment.replace(node.mirror, bnodes)
        return fnodes

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A101 [violated] A partition algorithm only value-splits outputs when backward is needed
    #   (from the docstring); a value-split input that requires grad is never produced.
    # - A129 [held] A nested partition of a sub-node whose input grad valmap is (0,1) because of
    #   no-grad-reduce keeps (0,1) when the second split is also marked no-reduce for that input
    # - A150 [violated] A partitioned op that writes its input in place must not be fed a chunk view
    #   of a tensor that other consumers hold replicated
    # - A520 [held] The consumer side of every built-in adapter has V==1 (forward inputs never
    #   V-split by built-in rules; producer output grads always valmap (0,1))
    def partition(self, node: Union[IRFwOperation, IRDataOperation],
                  algo: GenericDistAlgo, **config) -> List[IRCell]:
        """
        Partition Primitive:
            - partition: partition a forward or data operation using algorithms.

        The comment in the node will be inherited to partitioned nodes.
        The backward of the forward operation will be automatically partitioned.

        Requirement to partition algorithm:
            if backward is required, the algorithm can only transform tensors in:
                replicate: results in gradient accumulation
                split dimensionL no gradient accumulation
                split value (outputs only): no gradient accumulation

        Difference of partition and replicate primitive:
          Both primitive may replicate the tensors, but `replicate` will not do gradient
          accumulation while `partition` will always require gradient accumulation on
          replicated tensors.

        @param node Union[IRFwOperation, IRDataOperation]: the node to partition
        @param algo GenericDistAlgo: the partition algorithm related to the node
        @param config Dict[str, Any]: the algorithm configuration, e.g., partition number

        @return ops List[IRCell]: partitioned sub-nodes
        """
        assert isinstance(algo, GenericDistAlgo) and node == algo.node, \
            f"The partition algorithm ({algo}) is not initialized for this node"
        assert isinstance(node, (IRFwOperation, IRDataOperation)), \
            f"Only allow op to be forward op or data op, but got: {node}"
        if node.name == 'multiref':
            _logger.warning(f'skip partitioning multiref ({node.cid}), which will be handled by system.')
            return [node]
        if isinstance(node, IRPyFunc):
            _logger.warning(f'skip partitioning pyfunc ({node.cid}), which will be handled by system.')
            return [node]

        # get partitioned sub-nodes
        fnodes = algo.instantiate(**config)
        if not fnodes:
            raise ValueError(f"Fail to partition node: {node}. Please check your config: {config}.")

        # insert forward node
        fsegment: IRSegment = self.segment(node)
        fsegment.replace(node, fnodes)

        if node.mirror is None: return fnodes

        valmaps: Dict[IRFullTensor, Optional[ValueMap]] = dict()
        for t in node.inputs() + node.outputs():
            if isinstance(t, IRSubTensor):
                valmaps[t.parent] = None if t.grad is None else ValueMap(t.grad.valmap)

        # gather consumers
        ctensors: Dict[IRFullTensor, List[IRSubTensor]] = dict()
        consumers: Dict[IRFullTensor, List[IRCell]] = dict()
        for fnode in fnodes:
            for itensor in set(IRSegment.get_objects_from_complex(fnode.inputs())):
                if not isinstance(itensor, IRSubTensor): continue
                ctensors.setdefault(itensor.parent, []).append(itensor)
                consumers.setdefault(itensor.parent, []).append(fnode)
        # set up gradient
        for fnode in fnodes:
            for input_idx, itensor in enumerate(fnode.inputs()):
                if not isinstance(itensor, IRSubTensor): continue
                ftensor = itensor.parent
                itensor.grad = None
                if valmaps[ftensor] is None: continue
                if isinstance(fnode, IRDimops) and fnode.ignore_grad_reduce(input_idx=input_idx):
                    # ignore possible gradient reduction on this input
                    # this is mainly for customized gradient reduction.
                    # for example, if the reduction will be done inside the operator
                    # we don't need to generate extra adapter for gradient reduction.
                    consumers_of_same_tensor = [fnode]
                else:
                    # collect consumers that consume the same sub_tensor
                    consumers_of_same_tensor = []
                    for idx, t in enumerate(ctensors[ftensor]):
                        if t == itensor:
                            consumers_of_same_tensor.append(consumers[ftensor][idx])
                    consumers_of_same_tensor = consumers_of_same_tensor[::-1]  # make valmap grow with exec order
                # calculate value map
                valmap = valmaps[ftensor].map(
                    (consumers_of_same_tensor.index(fnode), len(consumers_of_same_tensor))
                )
                grad = ftensor.grad.select(itensor.indmap, valmap)
                itensor.grad = grad
            for otensor in fnode.outputs():
                if not isinstance(otensor, IRSubTensor): continue
                otensor.grad = None if valmaps[otensor.parent] is None else \
                    otensor.parent.grad.select(otensor.indmap, (0,1))

        # insert backward node
        bnodes = [fsegment.create_bwop(fnode) for fnode in fnodes[::-1]]
        for bnode in bnodes:
            bnode.device = node.device
        bsegment: IRSegment = fsegment.mirror
        bsegment.replace(node.mirror, bnodes)

        return fnodes

    def fuse(self, nodes: List[IRFwOperation],
             signature: Optional[str] = None,
             fuse_op_args: Optional[List[IRObject]] = None,
             fuse_op_kwargs: Optional[Dict[str, Any]] = None,
             fuse_op_outputs: Optional[List[IRObject]] = None,
             fuse_op_anno: str = None,
             fuse_op_name: str = None) -> IRDimops:
        """Fuse primitive.

        Fuse a list of forward operators into a single operator.
        The backward operators will be fused automatically.

        Note:
            1) fusion can by applied for consecutive operators on the same device (developer-level call).
            2) fusion can be applied before any node paritioning or after generation of adapters (system-level call).

        Args:
            nodes (List[IRFwOperation]): the operators to fuse.
            signature (Optional[str], optional):
                the signature of the fused operator. If not provided, the fusion will perform a simple grouping of operators,
                where the underlying runtime still call the unfused kernel one by one. If the signature is provided,
                the fusion will generate an IRDimops calling `signature`, which is expected to be a function signature
                of the fused operator. Defaults to None.
            fuse_op_args (Optional[List[IRObject]], optional):
                the arguments of the fused operator. Defaults to None.
            fuse_op_kwargs (Optional[Dict[str, Any]], optional):
                the keyword arguments of the fused operator. Defaults to None.
            fuse_op_outputs (Optional[List[IRObject]], optional):
                the outputs of the fused operator. Defaults to None.
            fuse_op_anno (str, optional):
                the annotation of the fused operator. Defaults to None.
            fuse_op_name (str, optional):
                the name of the fused operator. Defaults to None.

        Returns:
            IRDimops: the fused operator.
        """
        assert len(nodes) > 0, "Cannot fuse empty list of nodes"
        assert all([isinstance(node, IRFwOperation) for node in nodes]), \
            "Only forward operators are allowed to fuse"
        indices: List[int] = [self.index(node).indices[-1] for node in nodes]
        assert max(indices) - min(indices) + 1 == len(nodes), \
            "Only consecutive operators can be fused"

        segment: IRSegment = self.create_segment(nodes)
        # get inputs where tensors should appear in the front.
        inputs = list(segment.inputs())
        attributes = [segment.ctensors(attr)[0] for attr in segment.attributes()]
        inputs += attributes
        inputs = [t for t in inputs if isinstance(t, IRTensor)] + [t for t in inputs if not isinstance(t, IRTensor)]
        # get outputs
        outputs = list(segment.outputs())

        # reorder and check op inputs and outputs
        if fuse_op_args is not None:
            assert len(inputs) == len(fuse_op_args) and set(inputs) == set(fuse_op_args), \
                "inputs don't match"
            inputs = fuse_op_args
        kwargs = {} if fuse_op_kwargs is None else fuse_op_kwargs
        if fuse_op_kwargs is not None:
            assert len(outputs) == len(fuse_op_outputs) and set(outputs) == set(fuse_op_outputs), \
                "outputs don't match"
            outputs = fuse_op_outputs

        # create annotation. TODO: support partition
        if fuse_op_anno is None:
            in_shapes = [[str(dimlen) for dimlen in t.shape] for t in inputs if isinstance(t, IRTensor)]
            ou_shapes = [[str(dimlen) for dimlen in t.shape] for t in outputs if isinstance(t, IRTensor)]
            fuse_op_anno: str = OpAnno.create_op_str(in_shapes, ou_shapes)

        if fuse_op_name is None:
            if len(nodes) < 4:
                fuse_op_name = '_'.join(['fused'] + [node.name for node in nodes])
            else:
                fuse_op_name = '_'.join(['fused'] + [node.name for node in nodes[:3]] + ['etc'])

        # if signature is not provided, register the fused function by
        # grouping the node implementations together inside a function.
        # This doesn't make real fusion but can help reduce partition
        # search space for the policy.
        make_customized_op: bool = signature is None
        if signature is None:
            signature = f'{fuse_op_name}_{nodes[0].cid}_to_{nodes[-1].cid}'

        def fuse_op_fn(*args, **kwargs) -> IRDimops:
            return IRDimops(fuse_op_fn, fuse_op_name, signature, [fuse_op_anno], args, **kwargs)

        if make_customized_op:
            from nnscaler.graph.parser.register import CustomizedOps

            def to_name(t: Any) -> str:
                """Convert an object to its name."""
                if isinstance(t, IRObject):
                    return '_'.join([t.name, str(t.tid)])
                elif isinstance(t, str) and not t.startswith('self.'):
                    return f"'{t}'"
                return str(t)
            # function inputs / outputs
            func_inputs = ','.join(to_name(t) for t in inputs)
            func_kwargs = ','.join(f'{k}={to_name(v)}' for k, v in kwargs.items())
            func_outputs = ','.join([to_name(t) for t in outputs])
            # generate code
            code = [f'def {signature}({func_inputs}, {func_kwargs}):']
            for node in nodes:
                node_inputs = ','.join(to_name(t) for t in node.inputs())
                node_kwargs = ','.join(f'{k}={to_name(v)}' for k, v in node.kwargs.items())
                node_outputs = ','.join(to_name(t) for t in node.outputs()) if len(outputs) > 0 else '_'
                code += [f'\t{node_outputs} = {node.signature}({node_inputs}, {node_kwargs})']
            code.append(f'\treturn {func_outputs}')
            code = '\n'.join(code)
            CustomizedOps.register(
                signature, fuse_op_fn, code,
                lambda *args : NotImplementedError("a fused operator doesn't have runtime call")
            )

        fuse_op = fuse_op_fn(*inputs, **kwargs)
        for idx, output in enumerate(outputs):
            fuse_op.set_output(idx, output)

        # setup device
        if len(nodes[0].device) != 0:
            fuse_op.device = nodes[0].device

        # replace nodes with the fused operator
        # remove forward operators
        segment = self.segment(nodes[0])
        indices = [segment.remove(node).indices[-1] for node in nodes]
        idx = min(indices)
        # remove backward operators
        have_backward = any(node.mirror is not None for node in nodes)
        for node in nodes:
            if node.mirror is not None:
                segment.mirror.remove(node.mirror)
        # insert forward/backward operators
        if have_backward:
            segment.finsert(fuse_op, idx)
        else:
            segment.insert(fuse_op, idx)

        return fuse_op

    ## Spatial Primitives ##

    def assign(self, node: Union[IRFwOperation, IRDataOperation], device: int) -> bool:
        """
        Assign an operator (subgraph) to (multiple) rank(s).

        Corresponding backward operators (if have) will also be
        assigned to the same device.

        @param node Union[IRFwOperation, IRBpOperation, IRSegment]: operator
        @param device int: assigned device id

        @return sucess bool: always true
        """
        assert self.exist(node), f"{node} is not in the graph"
        if isinstance(node, IRSegment):
            assert node.isfw(), "Only forward segment is allowed to assign devices"
            for subnode in node.nodes():
                self.assign(subnode, device)
        else:
            assert isinstance(node, (IRFwOperation, IRDataOperation)), \
                "Only forward operators and dataloader operators are allowed to assign devices"
            node.device = device
            if node.mirror is not None:
                node.mirror.device = device
        return True

    def reside(self, tensor: IRSubTensor, devices: Union[int, List[int]]):
        """
        Allocate an attribute tensor to devices.
        """
        assert tensor.is_attr(), f"Only support to set devices for graph attribute tensors"
        raise NotImplementedError("Not supported yet")

    ## Schedule Policy Primitives ##

    def sequential(self, prev_nodes: Tuple[IRFwOperation], succ_nodes: Tuple[IRFwOperation]):
        """Schedule primitive: schedule prev_nodes right before the succ_nodes

        The position of `succ_nodes` will keep unchanged in the sequence
        while the `prev_nodes` will be scheduled right before the `succ_nodes`.
        Corresponding backward operators will also be re-ordered.

        The `prev_nodes` should be consecutive in the sequence.
        The `succ_nodes` should be consecutive in the sequence.

        Args:
            prev_nodes (Tuple[IRFwOperation]): the nodes to be scheduled right before `succ_nodes`
            succ_nodes (Tuple[IRFwOperation]): the nodes to be executed right after `prev_nodes`

        Returns:
            None
        """
        prev_indices = [self._nodes.index(n) for n in prev_nodes]
        succ_indices = [self._nodes.index(n) for n in succ_nodes]
        if len(prev_nodes) != max(prev_indices) - min(prev_indices) + 1:
            raise ValueError(
                f'prev_nodes are expected to be consecutive in node sequence: '
                f'{len(prev_nodes)} != {max(prev_indices) - min(prev_indices) + 1}'
            )
        if len(succ_nodes) != max(succ_indices) - min(succ_indices) + 1:
            raise ValueError(
                f'succ_nodes are expected to be consecutive in node sequence: '
                f'{len(succ_nodes)} != {max(succ_indices) - min(succ_indices) + 1}'
            )
        # check duplication
        if len(set(prev_indices)) != len(prev_indices):
            raise ValueError(f'find duplicated node in prev nodes')
        if len(set(succ_indices)) != len(succ_indices):
            raise ValueError(f'find duplicated node in succ nodes')
        if len(set(prev_indices).intersection(set(succ_indices))) != 0:
            raise ValueError(f'find duplicated node in both succ_nodes and prev_nodes')
        # TODO: check dependency

        seq = list(self._nodes)
        # cut out prev_nodes
        fstart, fend = min(prev_indices), max(prev_indices) + 1
        fnodes = seq[fstart:fend]
        seq = seq[:fstart] + seq[fend:]
        # insert prev_nodes
        ofst = min(succ_indices)
        if max(prev_indices) < min(succ_indices):
            ofst = ofst - len(fnodes)
        seq = seq[:ofst] + fnodes + seq[ofst:]

        # update order of backward node
        prev_bnodes = [n.mirror for n in prev_nodes[::-1] if n.mirror is not None]
        succ_bnodes = [n.mirror for n in succ_nodes[::-1] if n.mirror is not None]
        prev_bindx = [seq.index(n) for n in prev_bnodes]
        succ_bindx = [seq.index(n) for n in succ_bnodes]
        if len(prev_bnodes) > 0:
            # TODO: extend succ_nodes to find at least one forward op that has backward
            if len(succ_bnodes) == 0:
                raise NotImplementedError(f'backward of succ_nodes are expected')
            # cut out prev_backward_nodes
            bstart, bend = min(prev_bindx), max(prev_bindx) + 1
            bnodes = seq[bstart:bend]
            seq = seq[:bstart] + seq[bend:]
            # insert prev_backward_nodes
            ofst = max(succ_bindx) + 1
            if max(prev_bindx) < min(succ_bindx):
                ofst = ofst - len(bnodes)
            seq = seq[:ofst] + bnodes + seq[ofst:]
        # update sequence
        self._nodes = seq

    def depends(self, pre_node: IRCell, succ_node: IRCell) -> bool:
        """Check direct data dependency between two nodes.

        Check dependency of pre_node -> post_node.

        Note this function only checks direct data dependency that whether
        the outputs in `prev_node` and inputs in `post_node` have data dependency.

        The function cannot detect data dependency in graph like:
            pre_node -> (some nodes) ... -> post_node

        Args:
            pre_node (IRCell): the happen before node
            post_node (IRCell): the happen after node

        Returns:
            ret (bool): True if post_node depends on pre_node on dataflow, otherwise False.
        """
        input_objs = IRSegment.get_objects_from_complex(succ_node.inputs())
        for out_obj in IRSegment.get_objects_from_complex(pre_node.outputs()):
            for in_obj in input_objs:
                if out_obj.overlap(in_obj):
                    return True
        return False

    @property
    def sched(self) -> Optional["SchedulePlanType"]:
        """ Get bound schedule plan

        Returns:
            sched (SchedulePlanType | None): bound schedule plan
        """
        return self._sched

    def bind_schedule(self, schedplan: "SchedulePlanType"):
        """Set schedule plan for the execution

        This will be called when initiating a schedule plan for the graph.

        Args:
            schedplan (SchedulePlanType)

        Returns:
            None
        """
        from nnscaler.graph.schedule import SchedulePlan
        if not isinstance(schedplan, SchedulePlan) and (
            not isinstance(schedplan, dict) or
            not all(isinstance(k, int) and isinstance(v, SchedulePlan) for k, v in schedplan.items())
        ):
            raise TypeError(f"Expect a SchedulePlan or Dict[int, SchedulePlan] but got: {type(schedplan)}")
        if isinstance(schedplan, dict) and not schedplan:
            raise ValueError("Expect a non-empty Dict[int, SchedulePlan] but got an empty dict")
        self._sched = schedplan

    # ================= staging primitives ==================

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A27 [held] When a stage-0 tensor is both consumed in the stage and a stage output, its
    #   gradient sums the in-stage consumer grad and the incoming segment-output grad exactly once.
    def group(self, nodes: List[IRCell]) -> IRSegment:
        """Group consecutive nodes into IRSegment.

        Note nodes should not have applied by any transformation.

        Args:
            nodes List[IRCell]: consecutive nodes in forward procedure

        Returns:
            segment IRSegment: the grouped segment
        """
        assert all(node.isfw() for node in nodes), f"Expected all nodes in forward procedure"
        fgraphs = [self.segment(fnode) for fnode in nodes]
        assert len(set(fgraphs)) == 1, "cross-segment grouping is not allowed yet."

        fgraph: IRSegment = fgraphs[0]
        findices: Tuple[int] = tuple(pos[0] for pos in fgraph.multi_index(nodes))
        min_fidx, max_fidx = min(findices), max(findices)
        assert max_fidx - min_fidx + 1 == len(nodes), "nodes should be in consecutive order"

        fsegment: IRSegment = fgraph.create_segment(nodes)
        # remove from the back so the already-known positions stay valid,
        # avoiding a linear search per node.
        for fidx, node in sorted(zip(findices, nodes), key=lambda p: p[0], reverse=True):
            fgraph.remove(node, CellPosition((fidx,)))
        fgraph.insert(fsegment, min_fidx)

        # group for mirror nodes
        bnodes = [node.mirror for node in nodes if node.mirror is not None]
        if len(bnodes) == 0: return fsegment

        # check consecutive
        bgraph: IRSegment = fgraph.mirror
        bindices = [pos[0] for pos in bgraph.multi_index(bnodes)]
        min_bidx, max_bidx = min(bindices), max(bindices)
        assert max_bidx - min_bidx + 1 == len(bnodes), \
            f"backward nodes are not consecutive. minbidx: {min_bidx}, maxbidx: {max_bidx}"

        # update gradient for fgraph
        for itensor in fsegment.inputs():
            if not isinstance(itensor, IRTensor): continue
            fgraph.infer_grad(itensor.parent)
        # update gradient inside segment
        for ftensor in fsegment.full_tensors():
            fsegment.infer_grad(ftensor)

        # create backward segment
        for bidx, bnode in sorted(zip(bindices, bnodes), key=lambda p: p[0], reverse=True):
            bgraph.remove(bnode, CellPosition((bidx,)))
        bidx = min_bidx
        bnodes = [fsegment.create_bwop(fnode) for fnode in nodes[::-1] if fnode.mirror is not None]
        # get backward graph inputs
        output_grads = [t.grad for t in fsegment.outputs() if isinstance(t, IRSubTensor) and t.grad is not None]
        # get backward graph outputs
        input_grads = [t.grad for t in fsegment.inputs() if \
                       isinstance(t, IRSubTensor) and t.grad is not None]
        bsegment = IRSegment(bnodes, output_grads, input_grads)

        bgraph.insert(bsegment, bidx)
        IRCell.make_pair(fsegment, bsegment)
        return fsegment

    def blocking(self, nodes: Tuple[IRFwOperation]):
        """Group forward operators into blocks.

        The corresponding backward operators (if have) will also be grouped into stages
        Cross-stage dataflow will be limited to neighbor stages.
        This should be called before any operator partition.

        Args:
            nodes Tuple[IRFwOperations]: the start forward node of each stage.

        Returns:
            None
        """
        assert all(isinstance(node, IRFwOperation) for node in nodes), \
            f"Find node is not IRFwOperation or IRDataOperation: {node}"
        assert all(node in self._node_set for node in nodes), \
            f"Exist node is not in graph nodes"
        starts = [pos[0] for pos in self.multi_index(nodes)]
        assert len(starts) > 0

        # multiref (created by graph.multiref) will be moved to the next stage (if possible) for optimization
        for sid in range(len(starts)):
            while starts[sid] > 0:
                node = self.node(starts[sid]-1)
                if node.name == 'multiref' or isinstance(node, IRGraphAnchor):
                    starts[sid] -= 1
                    continue
                break

        # adjust the start of the first stage to involve beginning operators
        for idx in range(starts[0]):
            node = self.node(idx)
            if isinstance(node, IRDataOperation):
                continue
            assert isinstance(node, IRFwOperation), \
                f"Expected nodes previous from the first stage are all IRFwOperation, but got {type(node)}"
            if node.name == 'multiref' or isinstance(node, IRPyFunc):
                pass
            else:
                _logger.warning(f'Detect a node: {node} that is previous from the first stage. Will be included inside the first stage')
            starts[0] = idx
            break

        last_fidx = 0
        for idx, node in enumerate(self._nodes):
            if not isinstance(node, IRBpOperation):
                last_fidx = idx

        fstages: List[List[IRCell]] = []
        for sid in range(len(starts)):
            begin = starts[sid]
            end = starts[sid+1] if sid != len(starts) - 1 else last_fidx + 1
            if begin >= end:
                _logger.warning(f"Detected stage {sid} doesn't have operators: [begin({begin}): end({end})). Skipped")
                continue
            fnodes = self._nodes[begin:end]
            assert all(isinstance(node, IRFwOperation) for node in fnodes), \
                f"find at least one nodes are not of IRFwOperation in the stage {sid}. They should be moved to the front"
            fstages.append(fnodes)

        # grouping into segment
        for sid in range(len(fstages)):
            self.group(fstages[sid])

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A550 [held] consumer.inputs().index(pobj) is reached only for IRTensors; non-tensor
    #   IRObjects (also those in kwargs) go through replace_input
    def staging(self, nodes: Tuple[IRFwOperation]):
        """Group forward operators into sequential stages.

        The corresponding backward operators (if have) will also be grouped into stages
        Cross-stage dataflow will be limited to neighbor stages.
        This should be called before any operator partition.

        The transformation and temporal scheduling can only be applied within each stage.
        For example, after staging, user cannot schedule a (transformed) node
        from one stage to another stage.

        Changes will be made:

        1). Identity creation:
            If a non-attribute tensor is produced / consumed not in
            neighbor stages,
                e.g.,
                    stage 1: t1 = producer()
                    stage 2: ...
                    stage 3: xx = consume(t1)
                             xx = consume(t1)
                    stage 4: ...
                    stage 5: xx = consume(t1)
            then Identity nodes will be created for every device in stage2:
                    stage 1: t1 = producer()
                    stage 2: t2 = identity(t1)
                    stage 3: t3 = identity(t2)
                             xx = consume(t3)
                             xx = consume(t3)
                    stage 4: t4 = identity(t3)
                    stage 5: t5 = identity(t4)
                             xx = consume(t5)

            Graph outputs follow these identities to the last consuming stage.
            Segment interfaces are then inferred from the updated graph outputs.

        Args:
            nodes Tuple[IRFwOperations]: the start forward node of each stage.

        Returns:
            None
        """
        for node in nodes:
            assert isinstance(node, IRFwOperation), f"Expected node to be IRFwOperation, but got {node}"
        assert all(node in self._node_set for node in nodes), \
            f"Exist node is not in graph nodes"
        starts = [pos[0] for pos in self.multi_index(nodes)]
        assert len(starts) > 0

        # multiref (created by graph.auto_multiref) will be moved to the next stage (if possible) for optimization
        for sid in range(len(starts)):
            while starts[sid] > 0:
                node = self.node(starts[sid]-1)
                if node.name == 'multiref' or isinstance(node, IRGraphAnchor):
                    starts[sid] -= 1
                    continue
                break

        # adjust the start of the first stage to involve beginning operators
        for idx in range(starts[0]):
            node = self.node(idx)
            # IRDataOperation cannot be involved in the IRSegment in current
            # implementation.
            if isinstance(node, IRDataOperation): continue
            assert isinstance(node, IRFwOperation), \
                f"Expected nodes previous from the first stage are all IRFwOperation, but got {type(node)}"
            _logger.info(f'involve node {node.name}({node.cid}) into the first stage')
            starts[0] = idx
            break

        last_fidx = 0
        for idx, node in enumerate(self._nodes):
            if not isinstance(node, IRBpOperation):
                last_fidx = idx

        fstages: List[List[IRCell]] = []
        bstages: List[List[IRCell]] = []
        for sid in range(len(starts)):
            begin = starts[sid]
            end = starts[sid+1] if sid != len(starts) - 1 else last_fidx + 1
            if begin >= end:
                _logger.warning(
                    f"skip stage {sid} which doesn't have operators: [begin({begin}): end({end})).")
                continue
            fnodes = self._nodes[begin:end]
            assert all(isinstance(node, IRFwOperation) for node in fnodes), \
                f"find at least one nodes are not of IRFwOperation in the stage {sid}. They should be moved to the front"
            bnodes = [fnode.mirror for fnode in fnodes[::-1] if fnode.mirror is not None]
            fstages.append(fnodes)
            bstages = [bnodes] + bstages

        sid_of: Dict[IRCell, int] = {fnode: sid for sid, fnodes in enumerate(fstages) for fnode in fnodes}

        def get_sid(fnode: IRCell) -> Optional[int]:
            return sid_of.get(fnode)

        # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
        # - A547 [violated] A staging identity gets a gradient only if some consumer in its stage
        #   produces one
        def insert_identity(tensor: Union[IRTensor, IRObject], sid: int) -> IRFwOperation:
            fwop = Identity(tensor)
            if not isinstance(tensor, IRTensor):
                output = tensor.like()
                fwop.set_output(0, output)
                fidx = self.index(fstages[sid][0])
                self.insert(fwop, fidx)
            else:
                output = tensor.parent.like().tosub()
                fwop.set_output(0, output)
                if tensor.requires_grad:
                    # set input grad
                    igrad = tensor.parent.grad.select(tensor.indmap, tensor.valmap)
                    fwop.input(0).grad = igrad
                    # set output grad
                    otensor = fwop.output(0).parent
                    ograd = otensor.grad.select(tensor.indmap, (0,1))
                    fwop.output(0).grad = ograd
                    # insert identity
                    fidx = self.index(fstages[sid][0])
                    self.finsert(fwop, fidx)
                else:
                    fidx = self.index(fstages[sid][0])
                    self.insert(fwop, fidx)
            # update stage op group
            fstages[sid].insert(0, fwop)
            sid_of[fwop] = sid
            if isinstance(fwop.mirror, IRCell):
                bstages[sid].append(fwop.mirror)
            return fwop

        # create identity op for cross-stage dataflow
        for fobj in self.full_objects():
            if fobj.is_attr(): continue
            if isinstance(fobj, IRTensor) and fobj.is_grad(): continue
            if len(self.consumers(fobj)) == 0: continue
            # only dataloader output has no producer.
            # we can skip them as they are expected to be in the first stage
            # and won't cause cross-stage dataflow.
            if len(self.producers(fobj)) == 0: continue

            assert len(self.producers(fobj)) <= 1, \
                "The staging interface should be called before any operator partition."
            ctensors = self.ctensors(fobj)
            if len(self.ctensors(fobj)) > 0:
                assert all(ctensor == ctensors[0] for ctensor in ctensors), (
                    "The staging interface should be called before any operator partition."
                )

            producer, pobj = self.producers(fobj)[0], self.ptensors(fobj)[0]
            psid = get_sid(producer)
            # outside of stages, not consider
            if psid is None: continue

            # group consumers into stages
            consumers = self.consumers(fobj)
            csids = [get_sid(consumer) for consumer in consumers]
            buckets: List[List[IRFwOperation]] = [[] for _ in range(len(fstages))]
            for idx, csid in enumerate(csids):
                buckets[csid].append(consumers[idx])

            # go through each stage to generate identity operators
            out = pobj
            end_sid = max(csids) + 1
            for sid in range(psid + 1, end_sid):
                # insert identity
                op = insert_identity(out, sid)
                self.replace_output(out, op.output(0))
                out = op.output(0)

                if isinstance(fobj, IRTensor):
                    # calculate gradient
                    curr_valmap = ValueMap((0, 1))
                    nconsumers = len(buckets[sid])
                    fgrad = fobj.grad
                    for cidx, consumer in enumerate(buckets[sid]):
                        if fgrad is None:
                            grad = None
                        else:
                            valmap = curr_valmap.map((0, 2)) if cidx != nconsumers - 1 else curr_valmap
                            grad = fgrad.select(pobj.indmap, valmap)
                            curr_valmap = curr_valmap.map((1, 2)) if cidx != nconsumers - 1 else curr_valmap
                        # update forward consumer
                        # TODO: Replace all occurrences of repeated inputs (e.g. x + x)
                        # and their backward outputs; see test_codegen_fn_pipeline_repeated_input.
                        idx = consumer.inputs().index(pobj)
                        tensor = consumer.input(idx)
                        with self.update(consumer) as consumer:
                            consumer.set_input(idx, out)
                            consumer.input(idx).grad = grad
                        # update backward
                        if tensor.grad is not None:
                            with self.update(consumer.mirror) as bconsumer:
                                idx = bconsumer.outputs().index(tensor.grad)
                                bconsumer.set_output(idx, grad)
                else:
                    # IRObject without gradient, just update consumer
                    for consumer in buckets[sid]:
                        with self.update(consumer) as consumer:
                            consumer.replace_input(pobj, out)

        # grouping into segment
        for sid in range(len(fstages)):
            self.group(fstages[sid])

    # ================= Other optimizations ==================

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A55 [violated] Nodes trimmed from the head of a recompute region produce tensors that the
    #   region never writes in place
    # - A85 [held] A detach inserted after a recomputed stage-end op never runs inside the
    #   checkpoint, because the group tail is trimmed when its inputs have no grad.
    # - A115 [held] Group trimming removes no-grad ops only at the head/tail; an in-place buffer
    #   update in the middle stays in the group.
    # - A118 [violated] IRGraph.recompute rejects groups whose per-device contents differ around a
    #   collective adapter.
    # - A121 [violated] A node that head trimming leaves out of a user region is never written in
    #   place by a node inside the region
    # - A262 [held] Trimming leading or trailing no-grad nodes never reorders them relative to the
    #   rest of the segment
    # - A364 [violated] Ops with side effects (in-place param writes) run once per forward even
    #   inside a recompute group
    # - A512 [violated] A head/tail node left out of the region (no gradient) has no effect that the
    #   region's replay depends on.
    def recompute(self, nodes: Union[IRSegment, List[IRFwOperation]]) -> bool:
        """!
        Recompute a set of nodes. The forward nodes will be assigned with a unique
        recompute group id. A forward not can not be recomputed in different recompute groups.

        @param nodes List[IRFwOperation]: nodes for a recompute group

        @return success boolean: always success
        """
        assert all(isinstance(node, IRFwOperation) for node in nodes) or isinstance(nodes, IRSegment), \
            "Require forward nodes or a single segment"

        if isinstance(nodes, IRSegment):
            assert nodes.isfw() and (not nodes.isbw()), "Only forward IRSegment can recompute"
            return self.recompute(nodes.nodes())

        else:
            assert len(nodes) > 0, "Cannot recompute empty list of nodes"
            if any(fnode.offload is not None for fnode in nodes):
                raise ValueError("Recompute and CPU offload cannot be applied to the same operator")
            segments = [self.segment(node) for node in nodes]
            assert all(segment == segments[0] for segment in segments), \
                "Cross-segment recompute is not allowed yet"
            recompute_group_id: int = IDGenerator().gen_cell_id()
            start = 0
            for fnode in nodes:
                tensors = [t for t in fnode.inputs() if isinstance(t, IRSubTensor) and (not t.is_attr())]
                if all(t.grad is None for t in tensors):
                    start += 1
                    continue
                break
            skip = nodes[:start]
            nodes = nodes[start:]
            end = len(nodes)
            for fnode in nodes[::-1]:
                tensors = [t for t in fnode.inputs() if isinstance(t, IRSubTensor) and (not t.is_attr())]
                if all(t.grad is None for t in tensors):
                    end -= 1
                    continue
                break
            skip += nodes[end:]
            for node in skip:
                if isinstance(node, IRGraphAnchor): continue
                _logger.info(
                    f"skip recompute node: {node.name} ({node.cid}) as "
                    f"it doesn't require gradient and appears at head or tail."
                )
            nodes = nodes[:end]
            for fnode in nodes:
                fnode.recompute = recompute_group_id
        return True

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A514 [held] Offload groups preserve eager semantics for in-place buffer updates around the
    #   group.
    def offload(self, nodes: Union[IRSegment, List[IRFwOperation]]) -> bool:
        """Offload tensors saved for backward by a sequence of forward nodes to CPU."""
        assert all(isinstance(node, IRFwOperation) for node in nodes) or isinstance(nodes, IRSegment), \
            "Require forward nodes or a single segment"

        if isinstance(nodes, IRSegment):
            assert nodes.isfw() and (not nodes.isbw()), "Only forward IRSegment can offload"
            return self.offload(nodes.nodes())

        assert len(nodes) > 0, "Cannot offload empty list of nodes"
        if any(fnode.recompute is not None for fnode in nodes):
            raise ValueError("Recompute and CPU offload cannot be applied to the same operator")
        segments = [self.segment(node) for node in nodes]
        assert all(segment == segments[0] for segment in segments), \
            "Cross-segment offload is not allowed"
        offload_group_id = IDGenerator().gen_cell_id()
        for fnode in nodes:
            fnode.offload = offload_group_id
        return True

    # =================== Helpers ====================

    def dumps(self) -> bytes:
        """
        Dump the graph into binary by dill
        """
        return IR.dumps((IDGenerator().get_states(), self))

    def dump(self, filename: str) -> None:
        """
        Dump the graph into pickled format

        @param filename str
        """
        with open(filename, 'wb') as f:
            f.write(self.dumps())

    @staticmethod
    def from_dill(id_state, graph):
        """
        build instance from id_state and graph
        Note IDGenerator will also be reset to match with graph status

        Args:
            id_state : read from dill
            graph (IRGraph): read from dill

        Returns:
            IRGraph: the build graph
        """

        # recover IRGenerator
        IDGenerator().load_states(id_state)
        # recover cell
        def reset_node(segment: IRSegment):
            # input
            for t in segment.inputs():
                if isinstance(t, IRObject):
                    t.cell = segment
            # nodes
            for node in segment.nodes():
                for t in node.inputs() + node.outputs():
                    if isinstance(t, IRObject):
                        t.cell = node
                # recursively recover segments
                if isinstance(node, IRSegment):
                    reset_node(node)
            # output
            for t in IRSegment.get_objects_from_complex(segment.outputs()):
                t.cell = segment

        reset_node(graph)
        IRGraph._rebuild_membership_indexes(graph)
        return graph

    @staticmethod
    def _rebuild_membership_indexes(graph: 'IRGraph') -> None:
        # Dumps written before IRSegment kept membership indexes have no
        # `_node_set` / `_sub_segments`, so reusing such a graph.ckp would fail on
        # the first `exist`/`index` call. Rebuild every index derived from `_nodes`
        # (recursively over sub-segments); a dump is written by a single version,
        # so checking the root is enough.
        if not hasattr(graph, '_node_set'):
            graph._reorder_producer_consumer()

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A448 [held] IDGenerator state restored from graph.ckp equals the state of a fresh trace of
    #   the same module/input
    @staticmethod
    def load(filename: str):
        """
        Load the graph from pickled file.
        Note IDGenerator will also be reset to match with graph status

        Args:
            filename (str): the file to load

        Returns:
            IRGraph: the built graph
        """
        with open(filename, 'rb') as f:
            return IRGraph._load(f)

    @staticmethod
    def loads(data: bytes) -> 'IRGraph':
        """
        Load the graph from the binary written by `dumps`.
        Note IDGenerator will also be reset to match with graph status

        Args:
            data (bytes): the dumped graph

        Returns:
            IRGraph: the built graph
        """
        return IRGraph._load(io.BytesIO(data))

    @staticmethod
    def _load(file: BinaryIO) -> 'IRGraph':
        (id_state, graph), cells_restored = IR._load(file)
        if not cells_restored:
            # dumped by an older version, which drops all cells
            return IRGraph.from_dill(id_state, graph)
        IDGenerator().load_states(id_state)
        IRGraph._rebuild_membership_indexes(graph)
        return graph

    def checksum(self, strict: bool = True) -> str:
        """Get the MD5 checksum of the graph.

        This is used to guarantee the consistency of the graph between
        multiple nodes.

        Note:
            The checksum considers the IDGenerator status. If the user modifies
            the IDGenerator status (i.e., creating tensors or nodes), it will
            have a different checksum.

        Args:
            strict (bool): If True (by default), get the checksum of the whole graph status,
                including tensor shapes, tensor ids and node ids;
                Otherwise (i.e., False), only check the graph structure of node ids,
                node signatures without tensor ids.

        Returns:
            str: MD5 checksum (32-bit) of the graph status
        """
        max_tensor_id, max_cell_id = IDGenerator().get_states()
        if not strict:
            node_ids = tuple(n.cid for n in self.nodes())
            signatures = tuple(n.signature for n in self.nodes())
            checksum = hashlib.md5(str((max_tensor_id, max_cell_id, signatures, node_ids)).encode()).hexdigest()
        else:
            states = str((max_tensor_id, max_cell_id, self.extra_repr()))
            checksum = hashlib.md5(states.encode()).hexdigest()
        return checksum

    @staticmethod
    def copy_node_meta_info(src_node: Union[IRFwOperation, IRDataOperation], dest_node: Union[IRFwOperation, IRDataOperation]):
        """
        Copy meta information from src_node to dest_node.
        Current copy fields: ['recompute', 'offload', 'comment', 'op_context', 'module_stack',
        'module_call_stack', 'device', 'hook_meta', 'pre_hook', 'post_hook']
        """
        if isinstance(src_node, IRFwOperation):
            dest_node.recompute = src_node.recompute
            dest_node.offload = src_node.offload
        if isinstance(src_node.comment, str):
            dest_node.comment = src_node.comment
        if src_node.op_context is not None:
            dest_node.op_context = src_node.op_context
        dest_node.module_stack = src_node.module_stack
        dest_node.module_call_stack = src_node.module_call_stack
        dest_node.device = src_node.device
        dest_node.hook_meta = src_node.hook_meta
        dest_node.pre_hook = src_node.pre_hook
        dest_node.post_hook = src_node.post_hook

    # ================= Graph Expander ==================
    #
    # About graph/segment expanders:
    #
    # Previously every device that owned a (forward/backward) segment held the
    # *full* segment input/output tensors, and adapters were generated against
    # that full IO. Expander introduces an explicit expand pass that builds
    # *per-device* segment IO and lets segments be "narrowed", so each device
    # only keeps the slice of the segment IO it actually produces/consumes
    # (e.g. tp partition mapped onto multiple
    # devices) to reduce redundant communication.
    #
    # Two-tier expander:
    #   - IRGraphExpander  (whole-graph driver, below): iterates fw segments,
    #     calls build_expander() on each, and caches per_device_ios so that
    #     producers/consumers can be rewired to the right per-device tensors.
    #   - IRSegmentExpander (in segment.py): computes per-device inputs/outputs,
    #     mirrors them to the backward segment (grads), and narrows segment IO
    #     when shapes allow.
    #
    # Lifecycle: build_expander() -> build_io() (compute & cache per-device IO),
    # then expand() materializes the per-device segments. adjust_*_for_per_device_seg
    # rewire a producer/consumer that is itself a per-device segment to its
    # narrowed per-device tensor so adapters connect the correct shards.
    #
    def build_expander(self):
        """
        Build per-device input/output for each segment in the graph.
        This is used to prepare for adapter generation.
        """
        if self.expander is not None:
            return

        self.expander = IRGraphExpander(self)
        self.expander.build_io()

    def expand(self):
        self.expander.expand()

    def is_partitioned_segment_io(self, tensor: IRFullTensor):
        # graph never has partitioned segment IO, only segments can have partitioned IO
        return False

    def adjust_producer_for_per_device_seg(self, producers: List[IRCell], ptensors: List[IRSubTensor]):
        assert self.expander is not None, "Please call build_expander() before adjusting producers for per-device segments"
        return self.expander.adjust_producer_for_per_device_seg(producers, ptensors)

    def adjust_consumer_for_per_device_seg(self, consumers: List[IRCell], ctensors: List[IRSubTensor]):
        assert self.expander is not None, "Please call build_expander() before adjusting consumers for per-device segments"
        return self.expander.adjust_consumer_for_per_device_seg(consumers, ctensors)


class IRGraphExpander:
    def __init__(self, graph: IRGraph):
        if not isinstance(graph, IRGraph):
            raise TypeError(f"Expect IRGraph but got: {type(graph)}")

        self._graph = graph
        self.per_device_ios: Dict[
            IRSegment, Tuple[Dict[int, List[IRObject]], Dict[int, List[IRObject]]]
        ] = {}
        self.dataloader_outputs = set()
        self.graph_outputs = set()
        self.io_built = False

    def build_io(self):
        if self.io_built:
            return

        for node in self._graph.nodes():
            if isinstance(node, IRDataOperation):
                self.dataloader_outputs.update(obj.parent for obj in IR.get_objects(node.outputs()))
        self.graph_outputs.update(obj.parent for obj in IR.get_objects(self._graph.outputs()))

        for node in self._graph.nodes():
            if isinstance(node, IRSegment) and node.isfw():
                node.build_expander(self.dataloader_outputs, self.graph_outputs)
                self.per_device_ios[node] = node.expander.get_per_device_inout()
                if node.mirror is not None:
                    self.per_device_ios[node.mirror] = node.mirror.expander.get_per_device_inout()

        self.io_built = True

    def expand(self):
        for segment in self._graph.nodes():
            if isinstance(segment, IRSegment) and segment.isfw():
                segment.expand()

    def adjust_producer_for_per_device_seg(self, producers: List[IRCell], ptensors: List[IRSubTensor]):
        """
        Replace the producer and ptensors with per-device producers and ptensors
        if the producer is a segment.
        """
        assert len(producers) == len(ptensors), "producers and ptensors should have the same length"
        assert self.io_built, "Please call build_io() before adjusting producers for per-device segments"

        new_producers = []
        new_ptensors = []

        for producer, tensor in zip(producers, ptensors):
            if producer not in self.per_device_ios:
                new_producers.append(producer)
                new_ptensors.append(tensor)
                continue
            tensor_index_in_seg_output = IR.index_with_same_parent(tensor, producer.outputs())
            if tensor_index_in_seg_output is None:
                new_producers.append(producer)
                new_ptensors.append(tensor)
                continue
            for per_dev_output in self.per_device_ios[producer][1].values():
                new_producers.append(producer)
                new_ptensors.append(per_dev_output[tensor_index_in_seg_output])

        return new_producers, new_ptensors

    def adjust_consumer_for_per_device_seg(self, consumers: List[IRCell], ctensors: List[IRSubTensor]):
        """
        Replace the consumer and ctensors with per-device consumers and ctensors
        if the consumer is a segment.
        """
        assert len(consumers) == len(ctensors), "consumers and ctensors should have the same length"
        assert self.io_built, "Please call build_io() before adjusting consumers for per-device segments"

        new_consumers = []
        new_ctensors = []

        for consumer, tensor in zip(consumers, ctensors):
            if consumer not in self.per_device_ios:
                new_consumers.append(consumer)
                new_ctensors.append(tensor)
                continue
            tensor_index_in_seg_input = IR.index_with_same_parent(tensor, consumer.inputs())
            if tensor_index_in_seg_input is None:
                new_consumers.append(consumer)
                new_ctensors.append(tensor)
                continue
            for per_dev_input in self.per_device_ios[consumer][0].values():
                new_consumers.append(consumer)
                new_ctensors.append(per_dev_input[tensor_index_in_seg_input])
        return new_consumers, new_ctensors
