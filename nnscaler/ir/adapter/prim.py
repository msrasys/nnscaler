#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""
The primitive used for IRAdapter
"""

from typing import List, Optional, Union, Tuple, get_args
import copy
import itertools
import math
import pickle

from nnscaler.ir.cten import IRObject
from nnscaler.ir.tensor import IRSubTensor, IndexMap, ValueMap
from nnscaler.flags import CompileFlag
from nnscaler.utils import first_or


# the general adapter primitive class
class IRAdapterPrim:
    def __init__(self, inputs: List[IRSubTensor], outputs: List[IRSubTensor], **kwargs):
        self._inputs = list(inputs)
        self._outputs = list(outputs)
        self._device = []
        self.kwargs = dict()
        for arg, val in kwargs.items():
            self.kwargs[arg] = val
        self.signature = None
        # whether the primitive is happened locally
        self.local: bool = False

    def is_valid(self) -> bool:
        """
        check if the input to the adapter primitive is valid
        """
        # TODO: put this check to the constructor
        # In current implementation of RVDLayout optimal path search
        # Invalid inputs can be generated, but then discarded later.
        # In order to keep current flow, let's disable this check in construction,
        # and call it after all the prims are generated
        return True

    def input(self, idx:int):
        return self._inputs[idx]

    def inputs(self):
        return copy.copy(self._inputs)

    def output(self, idx:int):
        return self._outputs[idx]

    def outputs(self):
        return copy.copy(self._outputs)

    def dispatch(self, devid: int):
        if devid not in self.device:
            return None
        return self

    def volume(self) -> int:
        """
        Communication volume of the primitive. The total elements
        transferred in the network.

        @return nele int: the number of elements go through network
        """
        raise NotImplementedError("The communication cost is not implemented")

    @property
    def device(self) -> List[int]:
        return copy.copy(self._device)

    @device.setter
    def device(self, devs: Union[int, List[int]]):
        if isinstance(devs, int):
            devs = [devs]
        self._device = devs

# spatial abstract primitive
class SpatialPrim(IRAdapterPrim):
    """
    basic class for representing spatial primitives
    """
    def __init__(self, inputs: List[IRSubTensor], outputs: List[IRSubTensor], **kwargs):
        super().__init__(inputs, outputs, **kwargs)
        self.device = list(set(t.device[0] for t in inputs))
        self.local = True

    def volume(self) -> int:
        return 0


# numerical abstract primitive
class ValuePrim(IRAdapterPrim):
    """
    basic class for representing numerical primitives
    """
    def __init__(self, inputs: List[IRSubTensor], outputs: List[IRSubTensor]):
        super().__init__(inputs, outputs)
        self.device = list(set(t.device[0] for t in inputs))
        self.local = True

    def volume(self) -> int:
        return 0


# communication abstract primitive
class CommPrim(IRAdapterPrim):
    """
    communication primitive
    """
    _COMM_PRIM_OID = itertools.count(1)

    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], **kwargs):
        super().__init__(itensors, otensors, **kwargs)
        devices = []
        for t in list(itensors) + list(otensors):
            devices += t.device
        self.device = list(set(devices))
        self.local = False
        # Monotonic identity of the pre-dispatch primitive, preserved across `dispatch()` so
        # per-device sender and receiver instances can be paired back together in codegen.
        self.oid = next(self._COMM_PRIM_OID)

    def dispatch(self, devid: int) -> Optional[IRAdapterPrim]:
        """
        dispatch to a given device
        """
        if devid not in self.device:
            return None
        assert devid in self.device, f"device {devid} not applied for this comm primitive"
        itensors = [itensor for itensor in self.inputs() if devid in itensor.device]
        otensors = [otensor for otensor in self.outputs() if devid in otensor.device]
        prim = type(self)(itensors, otensors, **self.kwargs)
        prim.signature = self.signature
        prim.oid = self.oid
        return prim

    def __repr__(self) -> str:
        dscp = f'{self.outputs()} = {self.signature}({self.inputs()})'
        return dscp

# ======================================================

class IdentityPrim(SpatialPrim):

    def __init__(self, itensor: IRSubTensor):
        super().__init__([itensor], [itensor])
        self.signature = 'nnscaler.runtime.adapter.identity'

    def __repr__(self):
        dscp = f"{self.output(0)} = identity({self.input(0)})"
        return dscp


class SelectPrim(SpatialPrim):

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A441 [held] For every dynamic dim, the select indmap is a rational triple or slice(None),
    #   never a static slice computed from the traced size
    # - A577 [held] A dim sliced with literal slice(s, e) is constant at runtime
    def __init__(self,
                 itensor: IRSubTensor,
                 indmap: IndexMap, valmap: ValueMap,
                 otensor: IRSubTensor):
        indices = IndexMap(indmap).indices
        slices = []
        for dim, (s, e) in enumerate(indices):
            dim_len = itensor.shape[dim]
            if itensor.dim_tracks[dim].is_constant:
                slices.append(slice(s, e))
            elif s == 0 and e == dim_len:
                slices.append(slice(None))
            else:
                # Encode the dynamic partial slice as a reduced rational range `(num_s, num_e, denom)`
                # representing `[num_s / denom : num_e / denom]` of the runtime dim length.
                # This is a superset of `(chunk_idx, num_chunks)`:
                # `SelectPrim` slices come from producer/consumer shard intersections (`itensor.common`),
                # which can span multiple chunks (e.g. `[0:8]` of 12 -> `(0, 2, 3)`) or align
                # different split counts (e.g. 2-way `[0:6]` vs 3-way `[4:8]` -> `(2, 3, 3)`).
                g = math.gcd(s, e, dim_len)
                slices.append((s // g, e // g, dim_len // g))
        valmap = ValueMap(valmap).weight[1]
        super().__init__([itensor], [otensor], indmap=tuple(slices), valmap=valmap)
        self.signature = f"nnscaler.runtime.adapter.select"

    def __repr__(self):
        dscp = f"{self.output(0)} = select({self.input(0)}, indmap={self.kwargs['indmap']}, valmap={self.kwargs['valmap']})"
        return dscp


class MergeDimPrim(SpatialPrim):
    """
    concatenate dimension
    """
    def __init__(self, itensors: List[IRSubTensor], otensor: IRSubTensor, dim: int) -> None:
        assert all(itensor.device == itensors[0].device for itensor in itensors), "device not same"
        super().__init__(itensors, [otensor], dim=dim)
        self.signature = 'nnscaler.runtime.adapter.smerge'

    def __repr__(self) -> str:
        return f"dev{self.device}: {self.output(0)} = concat({self.inputs()}, dim={self.kwargs['dim']})"

# numerical primitive

class SumPrim(ValuePrim):

    def __init__(self, itensors: List[IRSubTensor], otensor: IRSubTensor):
        assert all(itensor.device == itensors[0].device for itensor in itensors), "device not same"
        super().__init__(itensors, [otensor])
        self.signature = 'nnscaler.runtime.adapter.vmerge'

    def __repr__(self) -> str:
        return f"dev{self.device}: {self.output(0)} = add({self.inputs()})"


# communication primitive

class MovePrim(CommPrim):
    """
    P2P send/recv, non-differentiable
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], **kwargs):
        if len(kwargs) == 0:
            assert len(itensors) == 1 and len(otensors) == 1
            kwargs['shape'] = itensors[0].origin_shape
            kwargs['dtype'] = str(itensors[0].dtype)
            kwargs['src'] = itensors[0].device[0] if len(itensors[0].device) > 0 else None
            kwargs['dst'] = otensors[0].device[0] if len(otensors[0].device) > 0 else None
        shape, dtype, src, dst = kwargs['shape'], kwargs['dtype'], kwargs['src'], kwargs['dst']
        super().__init__(itensors, otensors, shape=shape, dtype=dtype, src=src, dst=dst)
        self.signature = 'nnscaler.runtime.adapter.move'

    def volume(self) -> int:
        if len(self._inputs) > 0:
            return self.input(0).nelement()
        return self.output(0).nelement()

    def __repr__(self):
        dscp = f"{self.outputs()} = move{self.device}({self.inputs()}, src={self.kwargs['src']}, dst={self.kwargs['dst']})"
        return dscp


class ObjectMovePrim(CommPrim):
    """
    P2P send/recv for non-tensor IRObject, non-differentiable.
    Non-tensor objects are always replicated, so only inter-device
    transfer is needed.
    """
    def __init__(self, iobjects: List[IRObject], oobjects: List[IRObject], **kwargs):
        if len(kwargs) == 0:
            assert len(iobjects) == 1 and len(oobjects) == 1
            kwargs['src'] = iobjects[0].device[0] if len(iobjects[0].device) > 0 else None
            kwargs['dst'] = oobjects[0].device[0] if len(oobjects[0].device) > 0 else None
        src, dst = kwargs['src'], kwargs['dst']
        super().__init__(iobjects, oobjects, src=src, dst=dst)
        self.signature = 'nnscaler.runtime.adapter.move_object'

    def volume(self) -> int:
        # use pickle size as the volume estimation for non-tensor objects
        if self._inputs:
            return len(pickle.dumps(self.input(0).value))
        else:
            return len(pickle.dumps(self.output(0).value))

    def __repr__(self):
        dscp = f"{self.outputs()} = move_object{self.device}({self.inputs()}, src={self.kwargs['src']}, dst={self.kwargs['dst']})"
        return dscp


class CollectivePrim(CommPrim):
    """
    Collective primitive, non-differentiable
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], **kwargs):
        super().__init__(itensors, otensors, **kwargs)
        self.kwargs['ranks'] = list(self.kwargs.get('ranks', self.device))


class RDScatterPrim(CommPrim):
    """
    P2P Cross-device dimension scatter, non-differentiable.

    Tensor[Tile0, Tile1]: device 0 -> Tensor[Tile0]: device0, Tensor[Tile1]: device1
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], dim: int, **kwargs):
        """
        @param itensors List[IRSubTensor]: one tensor at device of `src`.
        @param otensors List[IRSubTensor]: each ran hosts one tenor partitioned by dim.
        @param dim int: the dimension that itensor will be partitioned
        """
        if len(kwargs) == 0:
            assert len(itensors) == 1
            kwargs['shape'] = itensors[0].origin_shape
            kwargs['dtype'] = str(itensors[0].dtype)
            kwargs['src'] = itensors[0].device[0] if len(itensors[0].device) > 0 else None
            kwargs['dsts'] = tuple(otensor.device[0] if len(otensor.device) > 0 else None for otensor in otensors)
        shape, dtype, src, dsts = kwargs['shape'], kwargs['dtype'], kwargs['src'], kwargs['dsts']
        super().__init__(itensors, otensors, shape=shape, dtype=dtype, dim=dim, src=src, dsts=dsts)
        self.signature = 'nnscaler.runtime.adapter.rdscatter'

    def volume(self) -> int:
        return self.input(0).nelement()

    def __repr__(self) -> str:
        inputs = ', '.join(f'{t.name}{t.tid}{t.shape}{t.valmap}' for t in self.inputs())
        outputs = ', '.join(f'{t.name}{t.tid}{t.shape}{t.valmap}' for t in self.outputs())
        return f"{outputs} = rdscatter{self.device}({inputs}, dim={self.kwargs['dim']})"


class RVScatterPrim(CollectivePrim):
    """
    P2P Cross-device dimension scatter, non-differentiable.

    Tensor[Tile0, Tile1]: device 0 -> Tensor[Tile0]: device0, Tensor[Tile1]: device1
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], **kwargs):
        """
        @param itensors List[IRSubTensor]: one tensor at device of `src`.
        @param otensors List[IRSubTensor]: each ran hosts one tenor partitioned by dim.
        @param dim int: the dimension that itensor will be partitioned
        """
        if len(kwargs) == 0:
            assert len(itensors) == 1
            kwargs['shape'] = itensors[0].origin_shape
            kwargs['dtype'] = str(itensors[0].dtype)
            kwargs['src'] = itensors[0].device[0] if len(itensors[0].device) > 0 else None
            kwargs['dsts'] = tuple(otensor.device[0] if len(otensor.device) > 0 else None for otensor in otensors)
        shape, dtype, src, dsts = kwargs['shape'], kwargs['dtype'], kwargs['src'], kwargs['dsts']
        super().__init__(itensors, otensors, shape=shape, dtype=dtype, src=src, dsts=dsts,
                         ranks=kwargs.get('ranks', (src,) + tuple(dsts)))
        self.signature = 'nnscaler.runtime.adapter.rvscatter'

    def volume(self) -> int:
        return self.input(0).nelement() * len(self.outputs())

    def __repr__(self) -> str:
        inputs = ', '.join(f'{t.name}{t.tid}{t.shape}{t.valmap}' for t in self.inputs())
        outputs = ', '.join(f'{t.name}{t.tid}{t.shape}{t.valmap}' for t in self.outputs())
        return f"{outputs} = rvscatter{self.device}({inputs})"


class RDGatherPrim(CommPrim):
    """
    Gather tensors from remote devices to a local device.
    The local device doesn't have any tensor
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], dim: int, **kwargs):
        if len(kwargs) == 0:
            assert len(otensors) == 1
            kwargs['shape'] = itensors[0].origin_shape
            kwargs['dtype'] = str(itensors[0].dtype)
            kwargs['srcs'] = tuple(itensor.device[0] if len(itensor.device) > 0 else None for itensor in itensors)
            kwargs['dst'] = otensors[0].device[0] if len(otensors[0].device) > 0 else None
        shape, dtype, srcs, dst = kwargs['shape'], kwargs['dtype'], kwargs['srcs'], kwargs['dst']
        super().__init__(itensors, otensors, shape=shape, dtype=dtype, srcs=srcs, dst=dst, dim=dim)
        self.signature = 'nnscaler.runtime.adapter.rdgather'

    def volume(self) -> int:
        return self.output(0).nelement()

    def __repr__(self) -> str:
        inputs = ', '.join(f'{t.name}{t.tid}{t.shape}{t.valmap}' for t in self.inputs())
        outputs = ', '.join(f'{t.name}{t.tid}{t.shape}{t.valmap}' for t in self.outputs())
        return f"{outputs} = rdgather{self.device}({inputs}, dim={self.kwargs['dim']})"


class RVGatherPrim(CollectivePrim):
    """
    Gather tensors from remote devices and sum in the local device.
    The local device doesn't have any tensor
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], **kwargs):
        if len(kwargs) == 0:
            assert len(otensors) == 1
            kwargs['shape'] = itensors[0].origin_shape
            kwargs['dtype'] = str(itensors[0].dtype)
            kwargs['srcs'] = tuple(itensor.device[0] if len(itensor.device) > 0 else None for itensor in itensors)
            kwargs['dst'] = otensors[0].device[0] if len(otensors[0].device) > 0 else None
        shape, dtype, srcs, dst = kwargs['shape'], kwargs['dtype'], kwargs['srcs'], kwargs['dst']
        super().__init__(itensors, otensors, shape=shape, dtype=dtype, srcs=srcs, dst=dst,
                         ranks=kwargs.get('ranks', tuple(srcs) + (dst,)))
        self.signature = 'nnscaler.runtime.adapter.rvgather'

    def volume(self) -> int:
        return self.output(0).nelement() * len(self.inputs())

    def __repr__(self) -> str:
        inputs = ', '.join(f'{t.name}{t.tid}{t.shape}{t.valmap}' for t in self.inputs())
        outputs = ', '.join(f'{t.name}{t.tid}{t.shape}{t.valmap}' for t in self.outputs())
        return f"{outputs} = rvgather{self.device}({inputs})"


class BroadcastPrim(CollectivePrim):
    """
    non-differential broadcast
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], **kwargs):
        if len(kwargs) == 0:
            assert len(itensors) == 1
            kwargs['shape'] = itensors[0].origin_shape
            kwargs['dtype'] = str(itensors[0].dtype)
            kwargs['src'] = itensors[0].device[0] if len(itensors[0].device) > 0 else None
        super().__init__(itensors, otensors, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.broadcast'

    def volume(self) -> int:
        ndevs = len(self.outputs())
        return self.input(0).nelement() * (ndevs-1)

    def __repr__(self) -> str:
        return f"{self.outputs()} = broadcast{self.device}({self.inputs()}, src={self.kwargs['src']})"


class ObjectBroadcastPrim(CollectivePrim):
    """
    non-differential broadcast
    """
    def __init__(self, iobjects: List[IRObject], oobjects: List[IRObject], **kwargs):
        if len(kwargs) == 0:
            assert len(iobjects) == 1
            kwargs['src'] = iobjects[0].device[0] if len(iobjects[0].device) > 0 else None
        super().__init__(iobjects, oobjects, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.broadcast_object'

    def volume(self) -> int:
        ndevs = len(self.outputs())
        # use pickle size as the volume estimation for non-tensor objects
        return len(pickle.dumps(self.input(0).value)) * (ndevs-1)

    def __repr__(self) -> str:
        return f"{self.outputs()} = broadcast_object{self.device}({self.inputs()}, src={self.kwargs['src']})"


class AllReducePrim(CollectivePrim):
    """
    non-differentiable allreduce
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], **kwargs):
        super().__init__(itensors, otensors, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.all_reduce'

    def volume(self) -> int:
        """
        Use ring-allreduce communication cost
        """
        ndevs = len(self.inputs())
        return 2 * (ndevs - 1) * self.input(0).nelement() // ndevs

    def __repr__(self) -> str:
        return f'{self.outputs()} = all_reduce[{self.device}]({self.inputs()})'


class AllGatherPrim(CollectivePrim):
    """
    non-differentiabl all-to-all
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], dim: int, **kwargs):
        if 'ranks' not in kwargs and all(tensor.device for tensor in itensors):
            kwargs['ranks'] = tuple(tensor.device[0] for tensor in itensors)
        super().__init__(itensors, otensors, dim=dim, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.all_gather'

    def volume(self) -> int:
        """
        Use ring-based communication cost
        """
        ndevs = len(self.inputs())
        return (ndevs - 1) * self.input(0).nelement()

    def __repr__(self) -> str:
        return f'{self.outputs()} = all_gather[{self.device}]({self.inputs()})'


class ReduceScatterPrim(CollectivePrim):
    """
    non-differential reduce-scatter
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], dim: int, **kwargs):
        if 'ranks' not in kwargs and all(tensor.device for tensor in otensors):
            kwargs['ranks'] = tuple(tensor.device[0] for tensor in otensors)
        super().__init__(itensors, otensors, dim=dim, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.reduce_scatter'

    def volume(self) -> int:
        """
        Use ring-based communication cost
        """
        ndevs = len(self.inputs())
        vol = (ndevs - 1) * self.input(0).nelement() // ndevs
        if CompileFlag.disable_reduce_scatter_adapter:
            vol *= 100
        return vol

    def __repr__(self) -> str:
        return f'{self.outputs()} = reduce_scatter[{self.device}]({self.inputs()})'


class ReducePrim(CollectivePrim):
    """
    non-differential reduce prim
    """
    def __init__(self, itensors: List[IRSubTensor], otensor: IRSubTensor, **kwargs):
        super().__init__(itensors, [otensor], dst=otensor.device[0], **kwargs)
        self.signature = 'nnscaler.runtime.adapter.reduce'

    def volume(self) -> int:
        ndevs = len(self.inputs())
        return self.input(0).nelement() * ndevs

    def __repr__(self) -> str:
        return f"{self.outputs()} = reduce[{self.device}]({self.inputs()}, dst={self.kwargs['dst']})"


class AllToAllPrim(CollectivePrim):
    """
    non-differentiable all-to-all
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], idim: int, odim: int, **kwargs):
        """
        itensors: each rank hosts one tensor splitted by idim
        otensors: each rank hosts one tensor splitted by odim
        idim != odim
        """
        if 'ranks' not in kwargs and all(tensor.device for tensor in itensors):
            kwargs['ranks'] = tuple(tensor.device[0] for tensor in itensors)
        # Dispatch passes global layouts with only this rank's local tensors.
        # Infer the destination order only while the full output layout is available.
        if ('ranks' in kwargs and len(otensors) == len(kwargs['ranks'])
                and all(tensor.device for tensor in otensors)):
            dsts = tuple(tensor.device[0] for tensor in otensors)
            if dsts != tuple(kwargs['ranks']):
                kwargs.setdefault('dsts', dsts)
        super().__init__(itensors, otensors, idim=idim, odim=odim, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.all_to_all'

    def is_valid(self) -> bool:
        """
        check if the input to all-to-all primitive is valid
        """
        indmaps = [t.indmap for t in self._inputs]

        idim = self.kwargs['idim']
        odim = self.kwargs['odim']

        # odim should be the same for all input tensors
        for i in range(1, len(indmaps)):
            if indmaps[i][odim] != indmaps[0][odim]:
                return False

        return IRSubTensor.is_dim_continous(self._inputs, idim)

    def volume(self) -> int:
        ndevs = len(self.inputs())
        return self.input(0).nelement() * (ndevs - 1) // ndevs

    def __repr__(self) -> str:
        return f"{self.outputs()} = all_to_all[{self.device}]({self.inputs()}, idim={self.kwargs['idim']}, odim={self.kwargs['odim']})"


class ChunkPrim(CollectivePrim):
    """
    split dimension in n chunks and take idx-th chunk
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], dim: int, **kwargs):
        if 'ranks' not in kwargs and all(tensor.device for tensor in otensors):
            kwargs['ranks'] = tuple(tensor.device[0] for tensor in otensors)
        super().__init__(itensors, otensors, dim=dim, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.chunk'

    def volume(self) -> int:
        return 0

    def __repr__(self) -> str:
        return f"{self.outputs()} = split[{self.device}]({self.inputs()}, dim={self.kwargs['dim']})"


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A102 [violated] Every adapter primitive signature emitted by codegen exists in
#   nnscaler.runtime.adapter.
class VChunkPrim(CollectivePrim):
    """
    split value in n chunks and take idx-th chunk
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], **kwargs):
        super().__init__(itensors, otensors, **kwargs)
        # FIXME: nnscaler.runtime.adapter.vchunk does not exist
        self.signature = 'nnscaler.runtime.adapter.vchunk'

    def volume(self) -> int:
        return 0

    def __repr__(self) -> str:
        return f"{self.outputs()} = vsplit[{self.device}]({self.inputs()})"


class AllReduceIdentityPrim(AllReducePrim):
    """
    forward: allreduce.
    backward: identity
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], **kwargs):
        super().__init__(itensors, otensors, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.nn.allreduce_identity'

    def __repr__(self) -> str:
        return f"{self.outputs()} = allreduce_identity[{self.device}]({self.inputs()})"


class IdentityAllreducePrim(AllReducePrim):
    """
    forward: identity
    backward: allreduce
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], **kwargs):
        super().__init__(itensors, otensors, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.nn.identity_allreduce'

    def __repr__(self) -> str:
        return f"{self.outputs()} = identity_allreduce[{self.device}]({self.inputs()})"


class AllReduceAllReducePrim(AllReducePrim):
    """
    forward: allreduce
    backward: allreduce
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], **kwargs):
        super().__init__(itensors, otensors, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.nn.allreduce_allreduce'

    def __repr__(self) -> str:
        return f"{self.outputs} = nn.allreduce_allreduce[{self.device}]({self.inputs()}"


class ReduceScatterAllGatherPrim(ReduceScatterPrim):
    """
    forward: reduce-scatter
    backward: all-gather
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], dim: int, **kwargs):
        super().__init__(itensors, otensors, dim, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.nn.reducescatter_allgather'


class AllGatherReduceScatterPrim(AllGatherPrim):
    """
    forward: all-gather
    backward: reduce-scatter
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], dim: int, **kwargs):
        super().__init__(itensors, otensors, dim, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.nn.allgather_reducescatter'


class AllGatherSplitPrim(AllGatherPrim):
    """
    forward: all-gather
    backward: split
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], dim: int, **kwargs):
        super().__init__(itensors, otensors, dim, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.nn.allgather_split'


class SplitAllGatherPrim(ChunkPrim):
    """
    forward: split
    backward: all-gather
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], dim: int, **kwargs):
        super().__init__(itensors, otensors, dim, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.nn.split_allgather'

    def volume(self) -> int:
        """Per-rank backward ring-all-gather volume, in elements."""
        ndevs = len(self.kwargs['ranks']) or len(self.outputs())
        return (ndevs - 1) * self.output(0).nelement()


class AllToAllAllToAllPrim(AllToAllPrim):
    """
    forward: all-to-all
    backward: all-to-all
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], idim: int, odim: int, **kwargs):
        super().__init__(itensors, otensors, idim, odim, **kwargs)
        self.signature = 'nnscaler.runtime.adapter.nn.alltoall_alltoall'


class ReduceBroadcastPrim(CollectivePrim):
    """
    forward: broadcast
    backward: reduce
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], dst: int, **kwargs):
        super().__init__(itensors, otensors, dst=dst, **kwargs)


class BroadcastRedducePrim(CollectivePrim):
    """
    forward: broadcast
    backward: reduce
    """
    def __init__(self, itensors: List[IRSubTensor], otensors: List[IRSubTensor], src: int, **kwargs):
        super().__init__(itensors, otensors, src=src, **kwargs)


# Communication primitives whose runtime receiver allocates its buffer from `kwargs['shape']`.
ShapeCommPrim = Union[
    MovePrim,
    BroadcastPrim,
    RDScatterPrim,
    RVScatterPrim,
    RDGatherPrim,
    RVGatherPrim,
]
SHAPE_COMM_PRIMS = get_args(ShapeCommPrim)


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A572 [violated] A tensor whose runtime length follows the dynamic batch gets a dynamic shape
#   template on a pipeline move
def dynamic_shape_template(prim: IRAdapterPrim) -> Optional[Tuple[Optional[int], ...]]:
    """Return a shape template `(None | int, ...)` for dynamic `SHAPE_COMM_PRIMS`, or `None` if static/unsupported."""
    if not isinstance(prim, SHAPE_COMM_PRIMS):
        return None
    # All tensors in a CommPrim belong to the same IRFullTensor, so any sub-tensor carries the dim_tracks.
    ref_t = first_or(prim.inputs() + prim.outputs(), lambda t: isinstance(t, IRSubTensor))
    if ref_t is None or ref_t.is_scalar_tensor():
        return None
    if all(dt.is_constant for dt in ref_t.dim_tracks):
        return None
    return tuple(
        prim_len if ref_t.dim_tracks[d].is_constant else None
        for d, prim_len in enumerate(prim.kwargs['shape'])
    )


def is_shape_prim_receiver(prim: IRAdapterPrim, devid: int) -> bool:
    """Return True if `devid` (plan device id) allocates the recv buffer for `prim`."""
    if isinstance(prim, (MovePrim, RDGatherPrim, RVGatherPrim)):
        return devid == prim.kwargs['dst']
    if isinstance(prim, (RDScatterPrim, RVScatterPrim)):
        return devid in prim.kwargs['dsts']
    if isinstance(prim, BroadcastPrim):
        return devid != prim.kwargs['src'] and devid in prim.kwargs['ranks']
    return False
