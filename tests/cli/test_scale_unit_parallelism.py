import pytest
import torch

import nnscaler.cli.scale_unit_parallelism as scale_unit_parallelism
from nnscaler.cli.scale_unit_parallelism import (
    dp_scale_unit_all_gather,
    dp_scale_unit_chunk,
    dp_scale_unit_ranks,
    ep_scale_unit_all_gather,
    ep_scale_unit_chunk,
    ep_scale_unit_lane_ranks,
    ep_scale_unit_ranks,
)


_INVALID_SCALE_UNIT_SIZES = (
    (0, 1, 'plan_ngpus'),
    (-1, 1, 'plan_ngpus'),
    (1, 0, 'num_scale_units'),
    (1, -1, 'num_scale_units'),
)


@pytest.mark.parametrize(
    'rank_helper',
    (dp_scale_unit_ranks, ep_scale_unit_ranks, ep_scale_unit_lane_ranks),
)
@pytest.mark.parametrize(
    ('plan_ngpus', 'num_scale_units', 'invalid_name'),
    _INVALID_SCALE_UNIT_SIZES,
)
def test_scale_unit_rank_helpers_require_positive_sizes(
    rank_helper,
    plan_ngpus,
    num_scale_units,
    invalid_name,
):
    with pytest.raises(ValueError, match=rf'{invalid_name} must be positive'):
        rank_helper(plan_ngpus, num_scale_units, rank=0)


@pytest.mark.parametrize(
    'tensor_helper',
    (
        dp_scale_unit_chunk,
        dp_scale_unit_all_gather,
        ep_scale_unit_chunk,
        ep_scale_unit_all_gather,
    ),
)
@pytest.mark.parametrize(
    ('plan_ngpus', 'num_scale_units', 'invalid_name'),
    _INVALID_SCALE_UNIT_SIZES,
)
def test_scale_unit_tensor_helpers_require_positive_sizes(
    tensor_helper,
    plan_ngpus,
    num_scale_units,
    invalid_name,
):
    with pytest.raises(ValueError, match=rf'{invalid_name} must be positive'):
        tensor_helper(torch.ones(2), plan_ngpus, num_scale_units, dim=0)


@pytest.mark.parametrize(
    'fake_forward',
    (
        scale_unit_parallelism._DpScaleUnitChunk.fake_forward,
        scale_unit_parallelism._DpScaleUnitAllGather.fake_forward,
        scale_unit_parallelism._EpScaleUnitChunk.fake_forward,
        scale_unit_parallelism._EpScaleUnitAllGather.fake_forward,
    ),
)
@pytest.mark.parametrize(
    ('plan_ngpus', 'num_scale_units', 'invalid_name'),
    _INVALID_SCALE_UNIT_SIZES,
)
def test_scale_unit_fake_helpers_require_positive_sizes(
    fake_forward,
    plan_ngpus,
    num_scale_units,
    invalid_name,
):
    with pytest.raises(ValueError, match=rf'{invalid_name} must be positive'):
        fake_forward(
            torch.ones(2),
            plan_ngpus,
            num_scale_units,
            dim=0,
        )


def test_scale_unit_ops_shape_fn(tmp_path):
    from nnscaler import mark_dynamic
    from nnscaler.graph.parser.converter import convert_model
    from tests.utils import replace_all_device_with

    class ScaleUnitMod(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            # x: (B, S, H) with dynamic S (dim 1) and static B, H
            dp_c = scale_unit_parallelism.dp_scale_unit_chunk(x, 2, 2, dim=-2)
            dp_g = scale_unit_parallelism.dp_scale_unit_all_gather(dp_c, 2, 2, dim=1)
            ep_c = scale_unit_parallelism.ep_scale_unit_chunk(x, 2, 2, dim=1)
            ep_g = scale_unit_parallelism.ep_scale_unit_all_gather(ep_c, 2, 2, dim=-2)
            return dp_c, dp_g, ep_c, ep_g

    with replace_all_device_with('cpu'):
        g = convert_model(
            ScaleUnitMod(),
            {'x': mark_dynamic(torch.randn(2, 8, 16), [1])},
            attr_savedir=str(tmp_path),
            constant_folding=False,
        )
    x_in = g.inputs()[0]
    s_id = x_in.dim_tracks[1].value_id
    dp_c, dp_g, ep_c, ep_g = g.outputs()
    for out in (dp_c, dp_g, ep_c, ep_g):
        # Untouched static dims preserve their original constant tracks
        assert out.dim_tracks[0] is x_in.dim_tracks[0] and out.dim_tracks[0].is_constant
        assert out.dim_tracks[2] is x_in.dim_tracks[2] and out.dim_tracks[2].is_constant
        assert not out.dim_tracks[1].is_constant
    assert dp_c.dim_tracks[1].sym_expr == ('floordiv', f'#{s_id}', 4)
    assert dp_g.dim_tracks[1].sym_expr == ('mul', ('floordiv', f'#{s_id}', 4), 4)
    assert ep_c.dim_tracks[1].sym_expr == ('floordiv', f'#{s_id}', 2)
    assert ep_g.dim_tracks[1].sym_expr == ('mul', ('floordiv', f'#{s_id}', 2), 2)

    # Constant IRObject dim (constant_folding=False) is wrapped as a constant SymDim and still resolves.
    class ConstObjDimMod(torch.nn.Module):
        def forward(self, x: torch.Tensor, d: torch.Tensor):
            return scale_unit_parallelism.dp_scale_unit_chunk(x, 2, 2, dim=d.size(0))

    with replace_all_device_with('cpu'):
        g_const = convert_model(
            ConstObjDimMod(),
            {'x': mark_dynamic(torch.randn(2, 8, 16), [1]), 'd': torch.randn(1)},
            attr_savedir=str(tmp_path),
            constant_folding=False,
        )
    out_const = g_const.outputs()[0]
    x_const = g_const.inputs()[0]
    assert out_const.dim_tracks[0] is x_const.dim_tracks[0] and out_const.dim_tracks[0].is_constant
    assert out_const.dim_tracks[2] is x_const.dim_tracks[2] and out_const.dim_tracks[2].is_constant
    assert out_const.dim_tracks[1].sym_expr == ('floordiv', f'#{x_const.dim_tracks[1].value_id}', 4)

    # Dynamic dim falls back to the '? -> ?' annotation instead of failing in shape_fn.
    class DynDimMod(torch.nn.Module):
        def forward(self, x: torch.Tensor, dim: int):
            return scale_unit_parallelism.dp_scale_unit_chunk(x, 2, 2, dim=dim)

    with replace_all_device_with('cpu'):
        g_dyn = convert_model(
            DynDimMod(),
            {'x': torch.randn(2, 8, 16), 'dim': 1},
            attr_savedir=str(tmp_path),
            constant_folding=False,
        )
    out_dyn = g_dyn.outputs()[0]
    assert all(not dt.is_constant for dt in out_dyn.dim_tracks)

