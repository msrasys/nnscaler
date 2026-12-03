"""A pipeline can pseudo-free a returned activation before checkpoint replay."""
import pytest
import torch

from nnscaler.runtime.cpu_offloading import ActivationStore, CPUOffloadConfig
from nnscaler.runtime.executor import Executor


@pytest.mark.parametrize('device,transfer', [('cpu', False), ('cuda', True), ('cuda', False)])
def test_checkpoint_replays_input_after_pipeline_drops_output(device, transfer):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    store = ActivationStore(CPUOffloadConfig(min_tensor_bytes=0 if transfer else 1 << 20), device=device)
    x = torch.linspace(-1, 1, 12, device=device).reshape(3, 4).requires_grad_()
    before = store.pool.snapshot()

    def forward(value):
        intermediate = 2 * value
        with store.saved_tensors() as saved:
            return saved.checkpoint(torch.sin, intermediate), intermediate

    try:
        outputs = Executor.fexecute('checkpoint', forward, x)
        gradients = tuple(torch.ones_like(value) for value in outputs)
        Executor.pseudo_free_tensor(outputs[1])
        assert outputs[1].numel() == 1
        dx = Executor.backward('checkpoint', (x,), outputs, gradients)
        torch.testing.assert_close(dx, 2 * (torch.cos(2 * x) + 1))
        after = store.pool.snapshot()
        for key in ('d2h_bytes', 'h2d_bytes'):
            assert (after[key] > before[key]) == transfer
        Executor.check_clear()
    finally:
        store.close()
        Executor.clear()


def test_failed_offload_forward_preserves_previous_microbatch():
    previous = torch.tensor([2.0], requires_grad=True)
    store = ActivationStore(device='cpu')

    def fail(value):
        with store.saved_tensors():
            value.sin()
            raise RuntimeError('failed forward')

    try:
        out = Executor.fexecute('stage', torch.square, previous, activation_offload=True)
        with pytest.raises(RuntimeError, match='failed forward'):
            Executor.fexecute('stage', fail, -previous, activation_offload=True)
        dx = Executor.backward('stage', (previous,), (out,), (torch.ones_like(out),))
        torch.testing.assert_close(dx, 2 * previous)
        Executor.check_clear()
    finally:
        store.close()
        Executor.clear()
