# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pytest
import torch

from nnscaler.autodist.model_graph import aggregate_common_mem
from nnscaler.graph.function.function import Float
from nnscaler.ir.dtype import DTypeInfo
from nnscaler.ir.tensor import IRFullTensor


@pytest.mark.parametrize('name', [
    'float8_e4m3fn', 'float8_e5m2', 'float8_e4m3fnuz', 'float8_e5m2fnuz',
])
def test_fp8_graph_input_storage(name):
    dtype = getattr(torch, name, None)
    if dtype is None:
        pytest.skip(f'{name} is unavailable on this PyTorch version')
    x = IRFullTensor((8, 16), dtype=dtype).tosub()
    cast = Float(x, signature='torch.Tensor.float')
    cast.set_output(0, IRFullTensor((8, 16), dtype=torch.float32).tosub())
    assert x.byte_size() == 128
    assert aggregate_common_mem([cast], check_connected=True) == (128, 0, 0)
    with pytest.raises(NotImplementedError):
        DTypeInfo.promote([dtype, torch.float16])
