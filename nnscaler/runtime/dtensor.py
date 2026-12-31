from typing import TYPE_CHECKING, Optional

import torch

from nnscaler.runtime.device import DeviceGroup
from nnscaler.utils import first_or

if TYPE_CHECKING:
    from nnscaler.runtime.module import AttrMeta, Zero3AttrMeta


class DTensor:
    def __init__(
        self,
        rank: int,
        local_tensor: Optional[torch.Tensor],
        attr_metas: list['AttrMeta'],
        zero3_subgroup: Optional[list[int]]
    ):
        """
        Args:
            rank (int): The rank of the current process.
            local_tensor (Optional[torch.Tensor]): The local tensor in the current rank.
            attr_metas (list[AttrMeta]): A list of metadatas for attributes for each rank.
            zero3_subgroup (Optional[list[int]]): A list of ranks for the ZeRO3 subgroup.
        """
        self.rank = rank
        self.local_tensor = local_tensor
        self.attr_metas = attr_metas

        self.attr_meta = attr_metas[rank]

        if zero3_subgroup is not None:
            self.z3_pg, self.z3_ranks = DeviceGroup().get_group(zero3_subgroup), zero3_subgroup
        else:
            self.z3_pg, self.z3_ranks = None, None

        self.tp_groups, self.partitioned_dim = self._get_tp_groups()
        self.tp_pg, self.tp_ranks = self._create_pgs(self.tp_groups)

        self.pp_groups = self._get_pp_groups()
        self.pp_pg, self.pp_ranks = self._create_pgs(self.pp_groups)

        super().__init__()

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A458 [held] get_groups in DTensor runs with identical memberships on every rank.
    def _create_pgs(self, groups: Optional[list[list[int]]]) -> tuple[Optional[torch.distributed.ProcessGroup], Optional[list[int]]]:
        if not groups:
            return None, None

        ret_pg: Optional[torch.distributed.ProcessGroup] = None
        ret_ranks: Optional[list[int]] = None
        for g, pg in zip(groups, DeviceGroup().get_groups(groups)):
            if self.rank in g:
                ret_pg = pg
                ret_ranks = g
        return ret_pg, ret_ranks

    def _gather_zero3(self, local_tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        # For ZeRO3 partitioned parameters, we need to gather the tensor on the current rank using ZeRO3 metadata.
        if self.z3_ranks is None or len(self.z3_ranks) <= 1:
            return local_tensor

        local_tensor = local_tensor.cuda(non_blocking=True)
        assert len(local_tensor.shape) == 1, 'zero3 partitioned tensor should be 1D.'
        dest_tensor = torch.empty(
            local_tensor.numel() * len(self.z3_ranks),
            dtype=self.attr_meta.dtype,
            device='cuda'
        )
        torch.distributed.all_gather_into_tensor(dest_tensor, local_tensor, group=self.z3_pg)
        del local_tensor
        # The gathered tensor may have extra padding elements, so we need to slice it to the full size and reshape it.
        return dest_tensor[:self.attr_meta.get_local_numel()].reshape(self.attr_meta.sub_shape).contiguous()

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A389 [violated] The ranks that hold slices of a partitioned attribute, in rank order, form
    #   consecutive full covers [0:a],[a:b],...,[..:N], one cover per TP group.
    # - A399 [violated] All holders of an orig_name have the same partitioned dim / layout as the
    #   first holder
    def _get_tp_groups(self):
        # Use the metadata of any rank holding the tensor (`attr_metas` is the same on every rank),
        # so every rank calls `_create_pgs` with the same groups:
        # creating a group that is not cached yet is a world-wide collective.
        meta = first_or(self.attr_metas, lambda m: m is not None)
        if meta is None:
            return None, None

        partitioned_dims = meta.get_partitioned_dims()
        assert len(partitioned_dims) <= 1, "Only support partitioning on one dimension for now."
        partitioned_dim = partitioned_dims[0] if partitioned_dims else None

        if partitioned_dim is None:
            return None, None

        last_end = -1
        tp_groups: list[list[int]] = []

        for i, meta in enumerate(self.attr_metas):
            if meta is None:
                continue
            slicer: slice = meta.slicers[partitioned_dim]
            if slicer.start == 0:
                tp_groups.append([i])
                last_end = slicer.stop
            else:
                assert slicer.start == last_end, "TP groups should be non-overlapping and cover the full tensor."
                tp_groups[-1].append(i)
                last_end = slicer.stop

        return tp_groups, partitioned_dim

    def _gather_tp(self, local_tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if self.tp_ranks is None or len(self.tp_ranks) <= 1:
            return local_tensor

        local_tensor = local_tensor.cuda(non_blocking=True)
        dest = [
            torch.empty(self.attr_meta.sub_shape, dtype=self.attr_meta.dtype, device='cuda')
            for _ in self.tp_ranks
        ]
        # all_gather_into_tensor is not used here
        # because the partitioned dimension may not be the first dimension,
        # and all_gather_into_tensor only supports gathering on the first dimension.
        torch.distributed.all_gather(dest, local_tensor, group=self.tp_pg)
        del local_tensor
        ret = torch.cat(dest, dim=self.partitioned_dim)
        del dest
        return ret

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A390 [inconclusive] Holders of an attribute are runs of consecutive ranks of equal length,
    #   and each PP group has exactly one holder.
    # - A398 [violated] Holders of a tensor form equal-length runs of consecutive ranks (no run
    #   crosses a scale-unit boundary)
    # - A537 [held] Consecutive-holder grouping yields exactly one holder per pp group when holders
    #   are a per-scale-unit prefix
    def _get_pp_groups(self):
        if all(meta is not None for meta in self.attr_metas):
            # all ranks have tensor,
            # PP is not involved in this case, so we can skip the PP group creation and broadcasting.
            return None

        param_ranks: list[int] = [i for i, meta in enumerate(self.attr_metas) if meta is not None]

        # The groups are inferred from rank ids only:
        # consecutive holders form one TP group (replicated holders are grouped the same way),
        # and every PP group below must contain exactly one holder.
        # This holds when the holders are a prefix of each scale unit or one pipeline stage;
        # other placements may need explicit group metadata instead.
        tp_groups: list[list[int]] = [[param_ranks[0]]]
        for r in param_ranks[1:]:
            # tp in the same pp groups have consecutive rank ids
            if r - tp_groups[-1][-1] == 1:
                tp_groups[-1].append(r)
            else:
                tp_groups.append([r])
        assert len(tp_groups) > 0, "There should be at least one TP group for PP group creation."
        assert all(len(g) == len(tp_groups[0]) for g in tp_groups), "All TP groups should have the same number of ranks for PP group creation."
        tp_size = len(tp_groups[0])
        dp_num = len(tp_groups)
        dp_size = len(self.attr_metas) // dp_num
        # pp_size = len(self.attr_metas) // (tp_size * dp_size)

        # if we have 8 ranks, tp_size=2, dp_size=2, pp_size=2
        # the dp groups will be [0, 1, 2, 3] and [4, 5, 6, 7]
        # inside each dp group,
        # tp groups will be [0, 1] and [2, 3] for the first dp group,
        # and [4, 5] and [6, 7] for the second dp group
        # the pp group will be [0, 2] and [1, 3] for the first dp group,
        # and [4, 6] and [5, 7] for the second dp group.
        # We will broadcast the full tensor inside each PP group
        pp_groups: list[list[int]] = []
        for i in range(0, len(self.attr_metas), dp_size):
            for j in range(0, tp_size):
                pp_group = list(range(i + j, i + dp_size, tp_size))
                pp_groups.append(pp_group)
        return pp_groups

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A401 [held] When every holder has the same layout, each PP group has exactly one holder,
    #   which holds the full tensor after the TP gather, or an assert fires
    def _gather_pp(self, local_tensor: Optional[torch.Tensor]) -> torch.Tensor:
        if self.pp_ranks is None or len(self.pp_ranks) <= 1:
            assert local_tensor is not None, "Full tensor should be available on all ranks when pp_ranks is None."
            return local_tensor

        src_rank = None
        for r in self.pp_ranks:
            if self.attr_metas[r] is not None:
                assert src_rank is None, "There should be only one source rank for PP broadcast."
                src_rank = r
        assert src_rank is not None, "There should be exactly one source rank for PP broadcast."

        attr_meta = self.attr_metas[src_rank]

        if local_tensor is None:
            local_tensor = torch.empty(attr_meta.shape, dtype=attr_meta.dtype, device='cuda')
        else:
            local_tensor = local_tensor.cuda(non_blocking=True)

        torch.distributed.broadcast(local_tensor, src=src_rank, group=self.pp_pg)
        return local_tensor

    def full_tensor(self) -> torch.Tensor:
        """
        Gather the full tensor for the current attribute, regardless of whether it is partitioned or replicated.
        Here we take 3 steps to gather the full tensor:
        1. zero3 partitioned tensor: gather the tensor (may be sharded) on the current rank using ZeRO3 metadata.
        2. tp partitioned tensor: gather the tensor on the current rank using TP metadata.
        3. pp: broadcast the full tensor to ranks in the same PP group.

        Returns:
            The full tensor for the current attribute.
            The shape and dtype of the returned tensor are the same as the original full tensor before partitioning.
            The device of the returned tensor is 'cuda' if the local tensor is sharded,
            otherwise local tensor is returned as is.
        """
        ftensor = self._gather_zero3(self.local_tensor)
        ftensor = self._gather_tp(ftensor)
        ftensor = self._gather_pp(ftensor)

        return ftensor
