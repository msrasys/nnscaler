# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from types import SimpleNamespace

import torch

from nnscaler.runtime.module_graph import _staging_key


def test_staging_key_distinguishes_strides_types_and_absent_gradients():
    # These are capture-time metadata checks and need no device allocation.
    stream = SimpleNamespace(device=torch.device('cpu'), cuda_stream=17)
    grad = torch.ones(3, 3)
    template = (grad, None)
    base = _staging_key(stream, template, template)
    assert base == _staging_key(stream, (grad.clone(), None), template)
    for different in ((grad.t(), None), (grad.double(), None), (None, grad), (grad[0], None)):
        assert base != _staging_key(stream, different, template)
        assert base != _staging_key(stream, template, different)
    assert _staging_key(stream, (grad.to_sparse(),), template) is None
    named = grad.refine_names('row', 'column')
    assert _staging_key(stream, (named,), template) is None
    assert _staging_key(stream, template, (named,)) is None
    for handle in (0, 1, 2):
        assert _staging_key(SimpleNamespace(device=stream.device, cuda_stream=handle), template, template) is None
