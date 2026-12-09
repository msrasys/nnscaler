"""Ownership, forward reuse and transport contracts of the public store."""
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from nnscaler.runtime.activation_config import CPUOffloadConfig
from nnscaler.runtime.cpu_offloading.memory import _pools
from nnscaler.runtime.cpu_offloading.store import ActivationStore, _GradientAnchor, _RestoreGradient
from nnscaler.runtime.cpu_offloading.autograd import CheckpointSubmissionPolicy

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.fixture(autouse=True)
def isolated_pool():
    gc.collect()
    _pools.clear()
    yield
    gc.collect()


def store(device='cpu', **kwargs):
    return ActivationStore(CPUOffloadConfig(**dict(
        dict(max_cpu_bytes=64*1024**2, min_tensor_bytes=0, host_reserve_bytes=0), **kwargs)), device=device)


@pytest.mark.parametrize(('limit', 'expected'), [(127, 'above_maximum_storage_size'), (128, None), (0, None)])
def test_upper_limit_charges_backing_storage_for_small_views(limit, expected):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    device = torch.device('cuda:0')
    storage_view = torch.empty(128, device='meta', dtype=torch.uint8)[:8]
    view = FakeTensor(FakeTensorMode(), storage_view, device)
    classifier = SimpleNamespace(device=device,
                                 config=CPUOffloadConfig(min_tensor_bytes=1, max_storage_to_tensor_ratio=0,
                                                         max_offload_storage_bytes=limit),
                                 pool=SimpleNamespace(allocation_charge=lambda n: n))
    assert ActivationStore.residency_reason(classifier, view) == expected


@pytest.mark.parametrize('view_fn', [torch.conj, torch._neg_view])
def test_excluded_weight_view_preserves_backward_value(view_fn):
    weight = torch.tensor([1 + 2j, 3 + 4j])
    cache = store()

    def gradient(context):
        x = torch.ones_like(weight, requires_grad=True)
        with context:
            loss = (x * view_fn(weight)).real.sum()
        return torch.autograd.grad(loss, x)[0]

    from contextlib import nullcontext
    torch.testing.assert_close(gradient(cache.saved_tensors(exclude=[weight])), gradient(nullcontext()))
    cache.close()


def test_module_owner_lookup_preserves_bucket_member_and_version():
    from nnscaler.runtime.cpu_offloading.autograd import _TensorOwners, _ModuleTensorRef

    bucket = torch.arange(8.0)
    a, b = [torch.nn.Parameter(torch.empty(4)) for _ in range(2)]
    a.data, b.data = bucket[:4], bucket[4:]
    owners = _TensorOwners((a, b))
    view = a.detach()[1:3]
    saved = owners.pack(view)
    assert isinstance(saved, _ModuleTensorRef) and saved.owner is a
    with torch.no_grad():
        b.add_(1)
    torch.testing.assert_close(saved.unpack(), view)
    with torch.no_grad():
        a.add_(1)
    with pytest.raises(RuntimeError, match='inplace'):
        saved.unpack()


def test_cross_boundary_and_strided_bucket_views_retain_original_values():
    from nnscaler.runtime.cpu_offloading.autograd import _TensorOwners

    bucket = torch.arange(8.0)
    a, b = [torch.nn.Parameter(torch.empty(4)) for _ in range(2)]
    a.data, b.data = bucket[:4], bucket[4:]
    crossing = bucket[2:6]
    for members in [(a,), (a, b), (a[::2],)]:
        saved = _TensorOwners(members).pack(crossing)
        assert saved.reason == 'ambiguous_module_storage'
        torch.testing.assert_close(saved.unpack(), crossing)
    saved = _TensorOwners([b]).pack(b.detach().view(torch.uint8)[4:8])
    b.data = bucket[4:].clone()
    torch.testing.assert_close(saved.unpack().view(torch.float32), bucket[5:6])
    b.data = torch.empty(1)
    with pytest.raises(RuntimeError, match='storage cannot represent'):
        saved.unpack()
    assert b.untyped_storage().nbytes() == 4


@pytest.mark.parametrize('bits', ['none', 'conj', 'neg'])
def test_reinterpreted_saved_weight_view_keeps_native_version_check(bits):
    class SaveWeight(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight_bits):
            ctx.save_for_backward(weight_bits)
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            (weight_bits,) = ctx.saved_tensors
            return grad * weight_bits.view(torch.float32), None

    weight = torch.tensor([1 + 2j, 3 + 4j]) if bits == 'conj' else torch.tensor([1.0, 2.0])
    owner = weight.conj() if bits == 'conj' else (torch._neg_view(weight) if bits == 'neg' else weight)
    saved_bits = weight.view(torch.int32)
    x = torch.ones_like(saved_bits, dtype=torch.float32, requires_grad=True)
    cache = store()
    with cache.saved_tensors(exclude=[owner]):
        result = SaveWeight.apply(x, saved_bits)
    restored = result.grad_fn.saved_tensors[0]
    torch.testing.assert_close(restored, saved_bits)
    restored.add_(1)
    with pytest.raises(RuntimeError, match='inplace'):
        result.sum().backward()


def test_zero3_regather_registers_new_storage_for_detached_weight_views():
    from nnscaler.runtime.module import ParallelModule
    from nnscaler.runtime.cpu_offloading.autograd import _TensorOwners, _ModuleTensorRef

    weight = torch.nn.Parameter(torch.zeros(1))
    owners = _TensorOwners((weight,))
    reducer = SimpleNamespace(prefetch_param=lambda p: setattr(p, 'data', torch.arange(4.0)))
    module = SimpleNamespace(_reducers=[reducer], _param_reducer_map={weight: 0},
                             _forward_prefetched_params=set(), _activation_offload_manager=SimpleNamespace(owners=owners))
    ParallelModule.prefetch_param(module, weight)
    value = owners.pack(weight.detach()[2:])
    assert isinstance(value, _ModuleTensorRef)
    weight.data = torch.arange(4.0).clone()
    torch.testing.assert_close(value.unpack(), torch.tensor([2., 3.]))


def test_failed_transport_initialization_does_not_claim_process_budget(monkeypatch):
    import nnscaler.runtime.cpu_offloading.store as implementation

    with monkeypatch.context() as patch:
        def fail(*args):
            raise RuntimeError('transport initialization failed')
        patch.setattr(implementation, 'ActivationTransferEngine', fail)
        with pytest.raises(RuntimeError, match='initialization failed'):
            store(max_cpu_bytes=4096)
        assert not _pools
    store(max_cpu_bytes=8192).close()


@cuda
def test_last_closed_store_drops_actual_pinned_tensors_and_allows_new_budget():
    first, second = [store('cuda', max_cpu_bytes=4096) for _ in range(2)]
    assert first.pool is second.pool
    payload = torch.arange(128.0, device='cuda')
    with first.save(payload) as handle:
        host = weakref.ref(handle._value.record.host)
        assert host() is not None and host().is_pinned()
    first.close()
    assert host() is not None and second.pool_stats()['allocated_pinned_bytes'] == 512
    with second.save(payload + 1) as handle:
        torch.testing.assert_close(handle.load(), payload + 1)
    second.close()
    assert host() is None and not _pools
    assert second.snapshot()['pool']['allocated_pinned_bytes'] == 0
    second.close()
    replacement = store('cuda', max_cpu_bytes=2048)
    with replacement.save(payload) as handle:
        torch.testing.assert_close(handle.load(), payload)
    replacement.close()


def test_shared_pool_rejects_conflicting_host_reserve():
    cache = store(host_reserve_bytes=0)
    with pytest.raises(ValueError, match='host_reserve_bytes'):
        store(host_reserve_bytes=1024)
    cache.close()


@pytest.mark.parametrize('mode', ['group', 'scope', 'checkpoint'])
def test_saved_context_checkpoint_preserves_rng_and_keyword_arguments(mode):
    manager = store(forward_commit_unit=mode)
    x = torch.randn(8, requires_grad=True)

    def function(value, *, scale):
        return torch.nn.functional.dropout(value.sin(), p=0.25, training=True) * scale

    torch.manual_seed(41)
    expected = function(x, scale=3)
    expected_grad, = torch.autograd.grad(expected.sum(), x)
    torch.manual_seed(41)
    with manager.saved_tensors() as saved:
        y = saved.checkpoint(function, x, scale=3)
    actual_grad, = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(y, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
    manager.close()


def test_ordinary_checkpoint_submission_preserves_pytorch_debug_context():
    manager = store()
    x = torch.randn(8, requires_grad=True)
    with manager.saved_tensors() as saved:
        y = saved.checkpoint(torch.sin, x, debug=True)
    actual, = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(actual, x.cos())
    manager.close()


def test_early_checkpoint_requires_nonreentrant_mode():
    manager = store(forward_commit_unit='checkpoint')
    with manager.saved_tensors() as saved:
        with pytest.raises(ValueError, match='use_reentrant=False'):
            saved.checkpoint(lambda: pytest.fail('Must validate before executing'), use_reentrant=True)
    manager.close()


def test_early_offload_preserves_forward_and_replay_contexts():
    from contextlib import contextmanager

    events = []
    @contextmanager
    def phase(name):
        events.append(name)
        yield

    manager = store(forward_commit_unit='checkpoint')
    x = torch.randn(5, requires_grad=True)
    with manager.saved_tensors() as saved:
        y = saved.checkpoint(torch.sin, x, context_fn=lambda: (phase('forward'), phase('replay')))
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], x.cos())
    assert events == ['forward', 'replay']
    manager.close()


def test_checkpoint_submission_observes_saved_tokens_independently_of_shared_storage():
    class SavedInput:
        def __init__(self, record):
            self.record = record

    code = (lambda x: x).__code__
    policy = CheckpointSubmissionPolicy()
    record = SimpleNamespace(live_saves=2)
    first, second = SavedInput(record), SavedInput(record)
    first_ref, second_ref = weakref.ref(first), weakref.ref(second)
    policy.observe(code, [first_ref])
    assert policy.early(code)
    del first
    policy.observe(code, [first_ref])
    assert not policy.early(code)
    assert second_ref() is second  # Other owners must not affect this decision.
    policy.observe(code, [second_ref])
    assert policy.early(code)


@pytest.mark.parametrize('layout', ['dense', 'slice', 'expand'])
def test_gradient_anchor_does_not_retain_nonleaf_payload_and_preserves_higher_gradients(layout):
    def transform(value):
        if layout == 'slice':
            return value.t()[::2]
        if layout == 'expand':
            return value[:, :1].expand(-1, 5)
        return value

    x = torch.randn(4, 5, requires_grad=True)
    value = transform(x.sin())
    payload = value.detach().clone()
    original_storage = weakref.ref(value.untyped_storage())
    anchor = _GradientAnchor.apply(value)
    del value
    assert original_storage() is None
    assert anchor.untyped_storage().nbytes() == anchor.element_size()
    a = _RestoreGradient.apply(anchor, payload)
    b = _RestoreGradient.apply(anchor, payload.clone())
    grad, = torch.autograd.grad(a.square().sum() + b.sum(), x, create_graph=True)
    reference = transform(x.sin())
    expected, = torch.autograd.grad(reference.square().sum() + reference.sum(), x, create_graph=True)
    torch.testing.assert_close(grad, expected)
    second, = torch.autograd.grad(grad.sum(), x)
    torch.testing.assert_close(second, torch.autograd.grad(expected.sum(), x)[0])


def test_resident_forward_handles_and_close_ownership():
    cache = store()
    x = torch.randn(3, 5, requires_grad=True)
    with cache.batch() as batch:
        handle = batch.save(x.sin())
        assert handle.status()['reason'] == 'host_value'
    with pytest.raises(RuntimeError, match='handles'):
        cache.close()
    a, b = handle.load(), handle.load()
    handle.release()
    handle.release()
    cache.close()
    (a.square().sum() + b.sum()).backward()
    torch.testing.assert_close(x.grad, (2*x.sin()+1)*x.cos())
    for action in (handle.load, handle.prefetch, handle.evict):
        with pytest.raises(RuntimeError, match='released'):
            action()
    with pytest.raises(RuntimeError, match='closed'):
        cache.save(x)


def test_exception_and_manual_commit_do_not_leave_active_batches():
    cache = store()
    with pytest.raises(ValueError, match='abort'):
        with cache.batch() as failed:
            handle = failed.save(torch.ones(4))
            raise ValueError('abort')
    torch.testing.assert_close(handle.load(), torch.ones(4))
    handle.release()
    with cache.batch() as batch:
        batch.commit()
        with pytest.raises(RuntimeError, match='committed'):
            cache.save(torch.ones(4))
    with cache.batch():
        with pytest.raises(RuntimeError, match='Nested'):
            with cache.batch():
                pass
    cache.close()


def test_resident_mutations_are_not_silently_accepted():
    cache = store()
    value = torch.ones(8)
    handle = cache.save(value)
    value.add_(1)
    with pytest.raises(RuntimeError, match='inplace'):
        handle.load()
    handle.release()
    cache.close()


def test_saved_tensor_adapter_shares_explicit_batch_and_preserves_gradients():
    cache = store()
    x = torch.randn(4, 5, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(5, 3))
    with cache.batch() as batch:
        with cache.saved_tensors(exclude=[weight]) as saved:
            assert saved.group is batch
            handle = cache.save((x @ weight).sigmoid())
    with cache.saved_tensors(exclude=[weight]):
        loss = handle.load().square().sum()
    handle.release()
    gradients = torch.autograd.grad(loss, (x, weight), create_graph=True)
    reference = (x @ weight).sigmoid().square().sum()
    expected = torch.autograd.grad(reference, (x, weight), create_graph=True)
    torch.testing.assert_close(gradients, expected)
    torch.testing.assert_close(torch.autograd.grad(gradients[0].sum(), x),
                               torch.autograd.grad(expected[0].sum(), x))
    cache.close()


@cuda
def test_saved_tensor_adapter_offloads_producer_saves_and_reconnects_forward_cache():
    cache = store('cuda')
    x = torch.randn(256, 256, device='cuda', requires_grad=True)
    with cache.saved_tensors():
        activation = x.sigmoid()  # Backward normally retains this output.
        original_storage = weakref.ref(activation.untyped_storage())
        handle = cache.save(activation)
    del activation
    torch.cuda.synchronize()
    assert original_storage() is None
    with cache.saved_tensors():
        loss = handle.load().square().sum()
    handle.release()
    loss.backward()
    torch.testing.assert_close(x.grad, 2*x.sigmoid().square()*(1-x.sigmoid()))
    assert cache.snapshot()['pool']['live_cpu_bytes'] == 0
    cache.close()


@cuda
@pytest.mark.parametrize('copy_stream', [False, True])
@pytest.mark.parametrize('save_backend,restore_backend', [(a, b) for a in ('dma', 'dma_native') for b in ('dma', 'dma_native')])
def test_forward_cache_evict_restore_preserves_gradients_and_frees_original(copy_stream, save_backend, restore_backend):
    cache = store('cuda', reload_on_compute_stream=not copy_stream, h2d_backend=restore_backend, d2h_backend=save_backend)
    leaf = torch.randn(256, 256, device='cuda', requires_grad=True)
    source = leaf.sin()
    storage = weakref.ref(source.untyped_storage())
    with cache.batch() as batch:
        handle = batch.save(source)
    del source
    torch.cuda.synchronize()
    assert storage() is None
    total = 0
    for _ in range(3):
        assert handle.prefetch()
        value = handle.load()
        total = total + value.sum()  # Backward needs no saved payload.
        borrowed_storage = weakref.ref(value.untyped_storage())
        assert handle.evict()
        assert borrowed_storage() is not None  # The consumer still owns it.
        del value
        torch.cuda.synchronize()
        assert borrowed_storage() is None
    handle.release()
    total.backward()
    torch.testing.assert_close(leaf.grad, 3*leaf.cos())
    stats = cache.snapshot()['pool']
    assert stats['d2h_bytes'] == leaf.numel()*leaf.element_size()
    assert stats['h2d_bytes'] == 3*stats['d2h_bytes']
    assert bool(stats.get('d2h_native_dma_batches', 0)) == (save_backend == 'dma_native')
    assert bool(stats.get('h2d_native_dma_batches', 0)) == (restore_backend == 'dma_native')
    assert stats['live_cpu_bytes'] == stats['prefetched_gpu_bytes'] == 0
    cache.close()


@cuda
@pytest.mark.parametrize('save_backend,restore_backend', [(a, b) for a in ('dma', 'dma_native') for b in ('dma', 'dma_native')])
def test_evicted_borrow_mutation_and_resaved_views_share_one_record(save_backend, restore_backend):
    cache = store('cuda', h2d_backend=restore_backend, d2h_backend=save_backend)
    source = torch.arange(64*64, device='cuda', dtype=torch.float32).reshape(64, 64)
    expected = source.clone()
    handle = cache.save(source)
    del source
    value = handle.load()
    alias = cache.save(value[:, 1::2].t())
    assert alias.status()['storage_id'] == handle.status()['storage_id']
    torch.testing.assert_close(alias.load(), expected[:, 1::2].t())
    assert handle.evict()
    value.add_(1)
    with pytest.raises(RuntimeError, match='evicted view'):
        alias.load()
    del value
    handle.release()
    alias.release()
    cache.close()


@cuda
def test_evict_reuses_a_live_borrow_without_forking_counters_or_recopying():
    cache = store('cuda')
    handle = cache.save(torch.ones(64, 64, device='cuda'))
    borrowed = handle.load()
    h2d_bytes = cache.snapshot()['pool']['h2d_bytes']
    for _ in range(12):
        handle.evict()
        restored = handle.load()
        assert restored.untyped_storage() is borrowed.untyped_storage()
    assert cache.snapshot()['pool']['h2d_bytes'] == h2d_bytes
    assert handle.status()['observed_gpu_copies'] == 1
    borrowed.add_(1)
    with pytest.raises(RuntimeError, match='inplace'):
        handle.load()
    handle.release()
    cache.close()


@cuda
def test_storage_lookup_is_not_the_owner_registry():
    cache = store('cuda')
    x = torch.randn(64, 64, device='cuda', requires_grad=True)
    with cache.saved_tensors():
        loss = x.sin().square().sum()
    # Freed GPU storage identities may be reused by unrelated allocations.
    # Removing lookup entries must not hide live saved values from close().
    cache.records.clear()
    with pytest.raises(RuntimeError, match='autograd'):
        cache.close()
    loss.backward()
    torch.testing.assert_close(x.grad, 2*x.sin()*x.cos())
    cache.close()


@cuda
@pytest.mark.skipif(torch.version.cuda is None, reason='CUDA sleep dependency probe')
@pytest.mark.parametrize('mode', ['uncommitted', 'budget', 'small'])
def test_resident_loads_preserve_readiness_and_consumer_lifetime_across_streams(mode):
    cache = store('cuda', max_cpu_bytes=0 if mode == 'budget' else 64*1024**2,
                  min_tensor_bytes=1024**2 if mode == 'small' else 0,
                  use_save_events=True)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    source = torch.zeros(64, 64, device='cuda')
    output = torch.empty_like(source)
    torch.cuda.synchronize()

    def read(handle):
        with torch.cuda.stream(consumer):
            value = handle.load()
            torch.cuda._sleep(100_000_000)
            output.copy_(value)

    with cache.batch():
        with torch.cuda.stream(producer):
            torch.cuda._sleep(20_000_000)
            source.fill_(3)
            handle = cache.save(source)
        if mode == 'uncommitted':
            read(handle)
            handle.release()
    if mode != 'uncommitted':
        read(handle)
        handle.release()
    del source
    producer.synchronize()
    # The original allocation must not be recycled on its allocation stream
    # while the other consumer stream still reads it.
    replacement = torch.empty_like(output).fill_(9)
    consumer.synchronize()
    torch.testing.assert_close(output, torch.full_like(output, 3))
    del replacement
    cache.close()


@cuda
def test_host_budget_fallback_and_store_close_keep_other_store_valid():
    a, b = store('cuda', max_cpu_bytes=0), store('cuda', max_cpu_bytes=0)
    x = torch.randn(128, device='cuda')
    ha, hb = a.save(x), b.save(x + 1)
    assert ha.status()['state'] == 'resident'
    assert not a.records and not b.records
    assert ha._value.reason == hb._value.reason == 'exceeds_host_budget'
    torch.testing.assert_close(ha.load(), x)
    ha.release()
    a.close()
    torch.testing.assert_close(hb.load(), x + 1)
    hb.release()
    b.close()


@cuda
def test_impossible_budget_skips_transfer_records_but_still_checks_mutation():
    cache = store('cuda', max_cpu_bytes=128)
    x = torch.ones(33, device='cuda')  # Rounded pinned allocation needs 256 bytes.
    with cache.batch() as batch:
        handle = batch.save(x)
        assert not batch.pending and not batch.records
    assert handle._value.reason == 'exceeds_host_budget'
    x.add_(1)
    with pytest.raises(RuntimeError, match='inplace'):
        handle.load()
    handle.release()
    cache.close()


@cuda
@pytest.mark.parametrize('compute_allocation', [False, True])
@pytest.mark.parametrize('save_backend,restore_backend', [(a, b) for a in ('dma', 'dma_native') for b in ('dma', 'dma_native')])
def test_bulk_prefetch_preserves_aliases_budget_and_caller_stream(compute_allocation, save_backend, restore_backend):
    size = 64*64*4
    cache = store('cuda', max_prefetch_bytes=size, reload_on_compute_stream=compute_allocation,
                  h2d_backend=restore_backend, d2h_backend=save_backend)
    x, y = torch.randn(64, 64, device='cuda'), torch.randn(64, 64, device='cuda')
    expected_x, expected_y = x.cpu(), y.cpu()
    with cache.batch():
        a, alias, b = cache.save(x), cache.save(x.t()), cache.save(y)
    del x, y
    consumer = torch.cuda.current_stream()
    assert cache.prefetch_many([a, alias, b]) == 1
    assert torch.cuda.current_stream() == consumer
    torch.testing.assert_close(a.load().cpu(), expected_x)
    torch.testing.assert_close(alias.load().cpu(), expected_x.t())
    torch.testing.assert_close(b.load().cpu(), expected_y)
    assert cache.snapshot()['pool']['h2d_bytes'] == 2*size
    for handle in (a, alias, b):
        handle.release()
    cache.close()


@cuda
def test_bulk_prefetch_validates_ownership_before_any_transfer():
    a, b = store('cuda'), store('cuda')
    first, foreign = a.save(torch.randn(64, 64, device='cuda')), b.save(torch.randn(64, 64, device='cuda'))
    before = a.snapshot()['pool']['h2d_bytes']
    with pytest.raises(ValueError, match='belong'):
        a.prefetch_many([first, foreign])
    assert a.snapshot()['pool']['h2d_bytes'] == before
    first.release()
    foreign.release()
    a.close()
    b.close()


@cuda
def test_bulk_prefetch_restores_stream_after_a_version_error():
    cache = store('cuda', reload_on_compute_stream=False)
    value = torch.ones(64, 64, device='cuda')
    invalid = cache.save(value)
    torch.cuda.synchronize()
    value.add_(1)
    consumer = torch.cuda.current_stream()
    with pytest.raises(RuntimeError, match='inplace'):
        cache.prefetch_many([invalid])
    assert torch.cuda.current_stream() == consumer
    invalid.release()
    valid = cache.save(torch.full((64, 64), 7.0, device='cuda'))
    assert cache.prefetch_many([valid]) == 1
    torch.testing.assert_close(valid.load(), torch.full((64, 64), 7.0, device='cuda'))
    valid.release()
    cache.close()
