#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from typing import List, Optional, Any, Dict, Union, Tuple
import numpy as np
import logging
from nnscaler.algorithm.generics import GenericDistAlgo

from nnscaler.graph.function.dimops import IRDimops, DimAnno, DimopSplit, TransformRule
from nnscaler.ir.tensor import IRSubTensor
from nnscaler.ir.cten import IR, IRTensor, IRObject, IRExpr
from nnscaler.ir.operator import IRFwOperation
from nnscaler.graph import IRGraph
from collections import deque

_logger = logging.getLogger(__name__)


class DimSplitEinops(GenericDistAlgo):
    """!
    Split Dimops at tensor dimension.

    Note: for dimensions of multiple identitifers, only the first identifier
    can be partitioned.

    Default rule for identifier split:
        * Sum-reduce identifier ('+'):
            * For inputs/outputs that have the identifier, will be partitioned on its diemension uniformly..
            * For inputs that don't have the identifier, will be replicated
            * For outputs that don't have the identifier, will be partitioned on its value uniformly.

        * Spatial identifier (''):
            * For inputs/outputs that have the identifier, will be partitioned on its diemnsion uniformly.
            * For inputs/outputs that don't have the identifier, will be replicated

        * Frozen identifier ('^'):
            * Cannot be partitioned.

        If the identifier appears as the same name in argument name, the
        argument will also be uniformly partitioned.

        Non-tensor will always be replicated.

    Note the default rule isn't always expressive for all possible partition algorithms.
    E.g., linear xw + b to partition on reduction dimension,
    whitch requires b to be value split but actually according to the default rule, will be replicated.
    Therefore we require special rules for such cases.
    """

    def __init__(self, node: IRDimops):
        if not isinstance(node, IRDimops):
            raise TypeError(f"Expect IRDimops")
        super().__init__(node)

    def get_identifier_reduce(self, idx: int, dim: int, num: int) -> Tuple[Optional[str], DimAnno.ReduceType]:
        """
        Get the partitioned identifier and reduction type.
        If the partitioned number is 1, return the first hidden identifier.
        Otherwise, return the first hidden identifier whose length > 1.
        Return `(None, DimAnno.ReduceType.Freeze)` if the tensor or dimension is annotated as `?`
        (unknown length, not partitionable) or has no identifier.

        Args:
            idx (int): input/output index. Take the idx-th input tensor or (idx-ninputs)-th output
            dim (int): input dimension
            num (int): chunks to partition the dimension

        Returns:
            identifier (Optional[str]): annotated dimension identifier
            reduction (DimAnno.ReduceType)
        """
        node: IRDimops = self.node
        eshapes = node.anno.inputs() + node.anno.outputs()
        if eshapes[idx].ignore:
            # a whole tensor annotated as '?' (e.g. the input of `x.new_zeros`, read for its dtype)
            return None, DimAnno.ReduceType.Freeze
        hidx = None
        for hidx, adim in enumerate(eshapes[idx].dims[dim].identifiers):
            if num == 1: break
            dimlen = node.anno.getlen(adim)
            if adim == '1^' or dimlen == 1: continue
            break
        if hidx is None or adim == '?':
            return None, DimAnno.ReduceType.Freeze
        reduce = eshapes[idx].dims[dim].reduces[hidx]
        return adim, reduce

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A130 [violated] satisfy and infer select the same TransformRule for a given (idx, dim)
    def satisfy(self, idx: int, dim: Union[int, str], num: int) -> bool:
        """
        Check whether the condition satisfies.

        Args:
            idx (int): input/output index. Take the idx-th input tensor or (idx-ninputs)-th output tensor
            dim (Union[int, str]): tensor dimension or 'v', i.e., partition at value dimension.
            num (int): chunks to partition the dimension

        Returns:
            satisfy (bool): true if can be partitioned, elsewise false.
        """
        assert all(isinstance(cond, int) for cond in [idx, num]), "expect int condition"
        assert isinstance(dim, int) or dim == 'v', f"expect dim to be int or 'v'"
        node: IRDimops = self.node

        tensors = node.inputs() + node.outputs()
        assert isinstance(tensors[idx], IRSubTensor), f"partition on a non-tensor input/output"
        assert 0 <= idx and idx < len(tensors), f"index out of boundary: {idx} >= {len(tensors)}"

        tensors = node.inputs() + node.outputs()
        if isinstance(dim, int):
            dim = dim if dim >= 0 else dim + tensors[idx].ndims
            assert dim < tensors[idx].ndims, f"dimension output of boundary: {dim} >= {node.input(idx).ndims}"

        # try split at tensor spatial dimension
        if isinstance(dim, int):
            adim, reduce = self.get_identifier_reduce(idx, dim, num)
            if adim is None: return False
            dimlen = node.anno.getlen(adim)
            # first check node special rules first
            for rule in node.transform_rules:
                splits = rule.inputs() + rule.outputs()
                if splits[idx] == DimopSplit.D(dim):
                    return dimlen % num == 0
            # then check default rules
            if reduce == DimAnno.ReduceType.Freeze:
                return False
            return dimlen % num == 0
        else:
            for rule in node.transform_rules:
                splits = rule.inputs() + rule.outputs()
                if splits[idx].isV():
                    return True
            return False

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A111 [violated] An input annotated with the wildcard ': /' is never grad-reduced, whatever
    #   rule partitions the op.
    # - A246 [held] A dynamic IRObject hidden-dim kwarg is emitted as a runtime exact_div of the
    #   runtime value, not the traced value
    def instantiate(self, idx: int, dim: Union[int, str], num: int) -> Optional[List[IRDimops]]:

        node: IRDimops = self.node
        satisfy = self.satisfy(idx, dim, num)

        if isinstance(dim, int):
            adim, reduce = self.get_identifier_reduce(idx, dim, num)
        else:
            adim, reduce = 'Value', None

        if not satisfy:
            color, default = '\033[31m', '\033[0m'
            _logger.info(f"split {node.name}: {node.anno} | dim: {adim} num: {num} reduce: {reduce} ... {color}{'Failed!'}{default}")
            return None
        rule: TransformRule = self.infer(idx, dim, num)

        # transform
        def transform(tensor: Any, split: DimopSplit) -> List[Any]:
            if not isinstance(tensor, IRSubTensor):
                return [tensor] * num
            if split.isD():
                # get sub-tensors with nested partition on dims
                sub_tensors = tensor.split_dims(split.dims, (num,) * len(split.dims))
                # reshape to (num, num, ...) and select [i, i, ..., i] sub-tensor, i = 0 to num-1
                sub_tensors = np.array(sub_tensors, dtype=IRSubTensor).reshape((num,) * len(split.dims))
                sub_tensors = [sub_tensors[(i,) * len(split.dims)] for i in range(num)]
                return sub_tensors
            if split.isR():
                return tensor.replicate(num)
            if split.isV():
                return tensor.split_val(num)
            assert False, f"got unknown split: {split}"

        ins = list()
        for split, itensor in zip(rule.inputs(), node.inputs()):
            ins.append(transform(itensor, split))
        ous = list()
        for split, otensor in zip(rule.outputs(), node.outputs()):
            ous.append(transform(otensor, split))

        sub_nodes = list()
        for nid in range(num):
            inputs = [t[nid] for t in ins]
            outputs = [t[nid] for t in ous]
            # Wrap numeric IRObject kwargs in a leaf `IRExpr` so modifiers can compute
            # runtime expressions (e.g. `kwargs['h'] // num`) without baking traced values
            # or losing untouched IRObjects under `constant_folding=False`.
            # An `IRExpr` only supports arithmetic (see `IRExpr`).
            node_kwargs = {
                k: IRExpr.leaf(v)
                if IR.is_object(v) and isinstance(v.value, (int, float)) and not isinstance(v.value, bool)
                else v
                for k, v in node.kwargs.items()
            }
            kwargs = rule.modifier()(node_kwargs, idx, dim, num, nid)
            # Extract the actual values from IRExpr leaves after applying the modifier.
            kwargs = {
                k: v.operands[0] if isinstance(v, IRExpr) and v.op is None else v
                for k, v in kwargs.items()
            }
            sub_node: IRDimops = node.new(inputs, outputs, no_grad_reduce_inputs=rule.no_grad_reduce_inputs, **kwargs)
            sub_node.verify_shape()
            sub_nodes.append(sub_node)

        for sub_node in sub_nodes:
            IRGraph.copy_node_meta_info(node, sub_node)
        return sub_nodes

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A130 [violated] satisfy and infer select the same TransformRule for a given (idx, dim)
    # - A245 [violated] The modifier only rewrites kwargs that give the length of a hidden or
    #   output-only identifier
    def infer(self, idx: int, dim: Union[int, str], num: int) -> Optional[TransformRule]:
        """
        Given the partition choice on `dim` dimension of the idx-th input/output tensor,
        return the partitioning transformation rule.

        Args:
            idx (int): input/output index (idx-th input tensor, or (idx - len(inputs))-th output tensor)
            dim (int): the dimension to partition
            num (int): the number of partitions

        Returns:
            rule (TransformRule): the transformation rule
        """
        node: IRDimops = self.node
        assert isinstance(dim, int) or dim == 'v', f"expect dim to be int or 'v'"
        # check node special rules first
        tensors = node.inputs() + node.outputs()
        for r in node.transform_rules:
            splits = r.inputs() + r.outputs()
            if isinstance(dim, int):
                if splits[idx].isD():
                    # make negative offset to be possitive
                    ndims = len(tensors[idx].shape)
                    rdims = tuple((d + ndims) % ndims for d in splits[idx].dims)
                    if dim in rdims:
                        return r
            else:
                if splits[idx].isV():
                    return r
        # otherwise use default rule
        assert isinstance(dim, int), f"Error: expect dim to be int for default rules"
        adim, reduce = self.get_identifier_reduce(idx, dim, num)
        if adim is None or reduce == DimAnno.ReduceType.Freeze:
            return None
        itransform, otransform = [], []
        # input
        for idx, idim in enumerate(node.anno.inputs()):
            dims = idim.getdims(adim)
            if len(dims) == 0:
                itransform.append(DimopSplit.R())
            else:
                if len(dims) > 1:
                    _logger.warning(
                        f'node ({self.node.name}-{self.node.cid}): detected an input tensor '
                        f'is split on {len(dims)} dimensions, this will cause data loss.',
                        stacklevel=0,
                    )
                itransform.append(DimopSplit.D(dims))
        # output
        for idx, odim in enumerate(node.anno.outputs()):
            dims = odim.getdims(adim)
            if len(dims) == 0:
                otransform.append(
                    DimopSplit.R() if reduce == DimAnno.ReduceType.Dim else DimopSplit.V()
                )
            else:
                if len(dims) > 1:
                    _logger.warning(
                        f'node ({self.node.name}-{self.node.cid}): detected an output tensor '
                        f'is split on {len(dims)} dimensions, this will cause data loss.',
                        stacklevel=0,
                    )
                otransform.append(DimopSplit.D(dims))
        # modifier
        # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
        # - A12 [held] When a split identifier has the same name as a kwarg, that kwarg is divided
        #   by num.
        # - A95 [violated] modify() only divides kwargs that are integer lengths of the split
        #   identifier
        # - A487 [held] Each sub-node's identifier kwarg is runtime exact_div(original, num), and
        #   nested partitions compose
        def modify(kwargs: Dict, idx: int, dim: int, num: int, pos: int):
            updated_kwargs = dict(**kwargs)
            if adim in updated_kwargs:
                arg = updated_kwargs[adim]
                val = IR.try_unwrap(arg)
                assert val % num == 0, f"cannot set kwargs: {adim}: {val} % num ({num}) != 0"
                updated_kwargs[adim] = IRExpr.exact_div(arg, num)
            return updated_kwargs

        # collect inputs whose grad should not be reduced when splitting on adim
        no_grad_reduce_inputs = []
        for input_idx, ianno in enumerate(node.anno.inputs()):
            if ianno.no_grad_reduce_for(adim):
                no_grad_reduce_inputs.append(input_idx)

        return TransformRule(
            itransform, otransform, modify,
            no_grad_reduce_inputs=no_grad_reduce_inputs,
        )


def collect_split_info(node: IRDimops):
    """
    Collect the split information of the node.
    Args:
        node (IRFwOperation): the node to be analyzed
    Returns:
        split_info (Dict[str, Tuple[int, int, int]]): the split information.
            The key is the identifier name, and the value is a tuple of (idx_shape, idx_dim, idx_id).
            idx_shape: the index of the input (shape)
            idx_dim: the index of the dimension in the input's shape
            idx_id: the index of the identifier in the dimension
    """
    anno = node.anno

    split_info = {}

    for idx_shape, shape_anno in enumerate(anno.inputs()):
        if shape_anno.ignore: continue
        if not isinstance(node.inputs()[idx_shape], IRSubTensor):
            continue
        for idx_dim, dim_anno in enumerate(shape_anno.dims):
            for idx_id, identifier in enumerate(dim_anno.identifiers):
                if dim_anno.reduces[idx_id] == DimAnno.ReduceType.Freeze:
                    continue
                if identifier not in split_info:
                    split_info[identifier] = (idx_shape, idx_dim, idx_id)

    return split_info

def gen_partitions(node: IRFwOperation, ngpus: int, base: int = 2, depth: int = -1) -> List[IRFwOperation]:
    """
    Generate the partitioned nodes of the given node. Each node in the returned list is a possible partition
    instance of a policy in one of the devices. For example, if the input node is a matmul with shape
    (1024, 4096), (4096, 2048) -> (1024, 2048), the ngpus is 2, base is 2, then the returned
    list will contain 4 instances:
        1. matmul with shape (1024, 4096), (4096, 2048) -> (1024, 2048), this means no partition, replicate on 2 gpus
        2. matmul with shape ( 512, 4096), (4096, 2048) -> ( 512, 2048), partition first input first dimension
        3. matmul with shape (1024, 2048), (2048, 2048) -> (1024, 2048), partition first input second dimension
        4. matmul with shape (1024, 4096), (4096, 1024) -> (1024, 1024), partition second input second dimension

    Args:
        node (IRFwOperation): the node to be partitioned
        ngpus (int): the number of gpus
        base (int): the partition number at each generation step in breadth-first-search
        depth (int): the maximum depth of the search process, -1 for no limit

    Returns:
        List[IRFwOperation]: the partitioned nodes. Each element of the list represents the (identical) sub-operator
            of one partition option.
    """
    if base < 1:
        raise ValueError(f"base must be positive, got {base}")
    if base == 1:
        return [node]

    def gen_hash(node: IRFwOperation) -> str:
        ret = node.signature
        for it in node.inputs():
            if not isinstance(it, IRTensor): continue
            ret = ret + '-' + str(it.shape)
        return ret

    dq: deque[tuple[IRFwOperation, int, int]] = deque()
    visited = set()
    dq.append((node, ngpus, 0))
    visited.add(gen_hash(node))

    gen_nodes = []

    while dq:
        cur_node, cur_ngpus, cur_depth = dq.popleft()
        gen_nodes.append(cur_node)
        if (depth != -1 and cur_depth >= depth) or base > cur_ngpus:
            continue
        split_info = collect_split_info(cur_node)

        for key, val in split_info.items():
            idx_1st, dim_1st, _ = val
            dim_size = cur_node.anno.getlen(key)

            split_deg = base
            while split_deg <= dim_size and split_deg <= cur_ngpus:
                if dim_size % split_deg != 0:
                    break
                if cur_ngpus % split_deg != 0:
                    break

                new_nodes = cur_node.algorithm('dim').instantiate(idx=idx_1st, dim=dim_1st, num=split_deg)
                # instantiate may return None if the partition is not possible
                if new_nodes is None:
                    break
                new_node = new_nodes[0]
                new_ngpus = cur_ngpus // split_deg

                cur_key = gen_hash(new_node)

                split_deg = split_deg * base

                if cur_key in visited:
                    continue

                dq.append((new_node, new_ngpus, cur_depth + 1))
                visited.add(cur_key)

    return gen_nodes
