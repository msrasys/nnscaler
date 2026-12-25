import pytest
import torch
from pathlib import Path

from nnscaler.cli.serialization import (
    convert_format, SerializationRunner, register_serialization_runner,
    Checkpointer
)
from nnscaler.cli.trainer import Trainer
from tests.launch_torchrun import launch_torchrun
from tests.parallel_module.common import assert_equal


def test_runner(tmp_path):

    class SplitSerializationRunner(SerializationRunner):
        name: str = 'split'

        def run_load(self, load_func, f, *, device='cpu'):
            model_state_dict = load_func(f, device=device)
            opt_state_dict = load_func(str(f) + '.opt', device=device)
            return {
                'model': model_state_dict,
                'optimizer': opt_state_dict
            }

        def run_save(self, save_func, state_dict, f):
            save_func(state_dict['model'], f)
            save_func(state_dict['optimizer'], str(f) + '.opt')

    register_serialization_runner(SplitSerializationRunner)

    a = torch.randn((2, 2), device='cpu')
    b = torch.randn((2, 3), device='cpu')
    c = torch.randn((4, 4), device='cpu')
    d = torch.randn((3, 3), device='cpu')
    tensors = {
        "model": {
            "embedding": a,
            "attention": b,
        },
        "optimizer": {
            "state": {
                0: {
                    "exp_avg": c,
                    "exp_avg_sq": d,
                }
            }
        }
    }
    checkpointer = Checkpointer()
    checkpointer.save(tensors, tmp_path / "model.ckpt")
    checkpointer.flush()

    convert_format(
        src=str(tmp_path / "model.ckpt"),
        dst=str(tmp_path / "model_split.ckpt"),
        dst_serializer='split',
    )

    assert Path(tmp_path / "model_split.ckpt").exists()
    assert Path(tmp_path / "model_split.ckpt.opt").exists()
    tensor3 = Checkpointer(serializer='split').load(tmp_path / "model_split.ckpt")
    assert_equal(tensors, tensor3)

    checkpointer2 = Checkpointer(serializer=':split')
    tensor2 = checkpointer2.load(tmp_path / "model.ckpt")
    assert_equal(tensors, tensor2)

    checkpointer2.save(tensor2, tmp_path / "model_split2.ckpt")
    checkpointer2.flush()
    assert Path(tmp_path / "model_split2.ckpt").exists()
    assert Path(tmp_path / "model_split2.ckpt.opt").exists()

    tensor4 = Checkpointer(serializer='split').load(tmp_path / "model_split2.ckpt")
    assert_equal(tensors, tensor4)


def trainer_split_serializer_worker(tmp_path, symblink):
    save_dir = Path(tmp_path)
    config_path = str(Path(__file__).with_name('trainer_args.yaml').resolve())
    gen_savedir = save_dir / 'gen'
    ckpt_savedir = save_dir / 'ckpt'

    optimizer_type = 'nnscaler.runtime.f16_optimizer.MixedPrecisionAdam'
    use_zero = 1
    format = 'safetensors'
    rev_format = 'pt' if format == 'safetensors' else 'safetensors'

    def list_ckpt_files(dir):
        return set(dir.glob('**/*.ckpt')) | set(dir.glob('**/*.safetensors'))


    class SplitSerializationRunner(SerializationRunner):
        name: str = 'split'

        def __init__(self, mark=''):
            self.mark = mark

        def run_load(self, load_func, f, *, device='cpu'):
            other_state_dict = load_func(f, device=device)
            opt_state_dict = load_func(str(f) + '.opt', device=device)
            model_state_dict = load_func(str(f) + '.model', device=device)
            return {
                'model': model_state_dict,
                'optimizer': opt_state_dict,
                **other_state_dict
            }

        def run_save(self, save_func, state_dict, f):
            save_func(state_dict['model'], str(f) + '.model')
            save_func(state_dict['optimizer'], str(f) + '.opt')
            other_state_dict = {k: v for k, v in state_dict.items() if k not in ['model', 'optimizer']}
            other_state_dict['mark'] = self.mark
            save_func(other_state_dict, f)

    register_serialization_runner(SplitSerializationRunner)

    # train 4 epcho in one time
    trainer = Trainer([
        '-f', config_path,
        '--precision', 'bf16',
        '--optimizer.type', optimizer_type,
        '--max_epochs', '4',
        '--enable_progress_bar', 'false',
        '--gen_savedir', str(gen_savedir),
        '--compute_config.plan_ngpus', '2',
        '--compute_config.runtime_ngpus', '4',
        '--compute_config.use_zero', str(use_zero),
        '--checkpoint.save_type', 'deduped',
        '--checkpoint.save_dir', str(ckpt_savedir),
        '--checkpoint.resume_from', 'last',
        '--checkpoint.keep_last_n_checkpoints', '10',
        '--checkpoint.format', format,
        '--checkpoint.serializer.name', 'split',
        '--checkpoint.serializer.args.mark', 'hello',
        '--checkpoint.symlink_best_and_last', str(symblink),
    ])
    trainer.run()
    torch.distributed.barrier()

    ckpt_files = list_ckpt_files(ckpt_savedir)
    assert len(ckpt_files)/4 == min(10, trainer.total_train_steps_per_epoch[0] * 4) + 2 # 2 for best/last

    for f in ckpt_files:
        assert trainer.checkpointer.load(f)['mark'] == 'hello'
        assert Path(str(f) + '.opt').exists()
        assert Path(str(f) + '.model').exists()

    torch.distributed.barrier()
    # train 4 epcho two times (resume from last)
    ckpt0_savedir = save_dir / 'ckpt0'
    # first two epochs
    trainer = Trainer([
        '-f', config_path,
        '--precision', 'bf16',
        '--optimizer.type', optimizer_type,
        '--max_epochs', '2',
        '--enable_progress_bar', 'false',
        '--gen_savedir', str(gen_savedir),
        '--compute_config.plan_ngpus', '2',
        '--compute_config.runtime_ngpus', '4',
        '--compute_config.use_zero', str(use_zero),
        '--checkpoint.save_type', 'deduped',
        '--checkpoint.save_dir', str(ckpt0_savedir),
        '--checkpoint.resume_from', 'last',
        '--checkpoint.keep_last_n_checkpoints', '10',
        '--checkpoint.format', format,
        '--checkpoint.serializer', 'split',
        '--checkpoint.symlink_best_and_last', str(symblink),
    ])
    trainer.run()

    torch.distributed.barrier()
    # create merged checkpoint
    ckpt1_savedir = save_dir / 'ckpt1'
    ckpt1_savedir.mkdir(parents=True, exist_ok=True)
    merged_file_name = f'merged{Checkpointer.NAME_MAP[format]}'
    if trainer.rank == 0:
        Trainer.merge_checkpoint(trainer.checkpointer.list_checkpoints(ckpt0_savedir / 'last'), ckpt1_savedir / merged_file_name, serializer='split')
        assert Path(str(ckpt1_savedir / merged_file_name) + '.opt').exists()
        assert Path(str(ckpt1_savedir / merged_file_name) + '.model').exists()

    torch.distributed.barrier()
    # continue with the last two epochs (resume for sharded/deduped checkpoint)
    trainer = Trainer([
        '-f', config_path,
        '--precision', 'bf16',
        '--optimizer.type', optimizer_type,
        '--max_epochs', '4',
        '--enable_progress_bar', 'false',
        '--gen_savedir', str(gen_savedir),
        '--compute_config.plan_ngpus', '2',
        '--compute_config.runtime_ngpus', '4',
        '--compute_config.use_zero', str(use_zero),
        '--checkpoint.save_type', 'deduped',
        '--checkpoint.save_dir', str(ckpt0_savedir),
        '--checkpoint.resume_from', 'last',
        '--checkpoint.format', rev_format,
        '--checkpoint.keep_last_n_checkpoints', '10',
        '--checkpoint.serializer', 'split',
        '--checkpoint.symlink_best_and_last', str(symblink),
    ])
    trainer.run()

    torch.distributed.barrier()

    # continue with the last two epochs (resume for merged)
    trainer = Trainer([
        '-f', config_path,
        '--precision', 'bf16',
        '--optimizer.type', optimizer_type,
        '--max_epochs', '4',
        '--gen_savedir', str(gen_savedir),
        '--compute_config.plan_ngpus', '2',
        '--compute_config.runtime_ngpus', '4',
        '--compute_config.use_zero', str(use_zero),
        '--checkpoint.save_type', 'deduped',
        '--checkpoint.save_dir', str(ckpt1_savedir),
        '--checkpoint.format', rev_format,
        '--checkpoint.resume_from', str(ckpt1_savedir / merged_file_name),
        '--checkpoint.keep_last_n_checkpoints', '10',
        '--checkpoint.serializer', 'split',
        '--checkpoint.symlink_best_and_last', str(symblink),
    ])
    trainer.run()

    torch.distributed.barrier()

    ckpt0_files1 = list_ckpt_files(ckpt0_savedir)

    torch.distributed.barrier()

    if torch.distributed.get_rank() == 0:
        assert {f.parent.name for f in ckpt_files} == {f.parent.name for f in ckpt0_files1}
        for i in range(4):
            x = trainer.checkpointer.load_for_rank(ckpt_savedir / 'last', i)
            y = trainer.checkpointer.load_for_rank(ckpt0_savedir / 'last', i)
            z = trainer.checkpointer.load_for_rank(ckpt1_savedir / 'last', i)
            assert_equal(x['model'], y['model'])
            assert_equal(x['optimizer'], y['optimizer'])
            assert_equal(x['lr_scheduler'], y['lr_scheduler'])
            assert_equal(x['model'], z['model'])
            assert_equal(x['optimizer'], z['optimizer'])
            assert_equal(x['lr_scheduler'], z['lr_scheduler'])


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason='lack of gpu devices')
@pytest.mark.parametrize('symblink', [True, False])
def test_trainer_split_serializer(tmp_path, symblink):
    launch_torchrun(4, trainer_split_serializer_worker, tmp_path, symblink)


@pytest.mark.parametrize('hybrid', [False, True])
@pytest.mark.parametrize('setting', [None, False, True])
def test_runner_mmap_opt_out_reaches_all_torch_files(tmp_path, monkeypatch, hybrid, setting):
    class SplitReader:
        name = "split_reader"

        def __init__(self, mmap_load=None):
            self.mmap_load = mmap_load

        def run_load(self, load_func, f, *, device):
            return [load_func(str(f) + suffix, device=device) for suffix in ('', '.model', '.opt')]

    monkeypatch.setitem(Checkpointer.REGISTERED_RUNNERS, 'split_reader', SplitReader)
    path = tmp_path / '0.ckpt'
    for suffix in ('', '.model', '.opt'):
        torch.save(torch.arange(4), str(path) + suffix)
    serializer = 'split_reader:split_reader' if hybrid else 'split_reader'
    args = {} if setting is None else {'mmap_load': setting}
    if hybrid:
        args = {'load_args': args, 'save_args': {'mmap_load': setting is False}}
    checkpointer = Checkpointer(serializer=serializer, serializer_args=args)
    from unittest.mock import patch
    with patch('torch.load', wraps=torch.load) as reader:
        values = checkpointer.load(path)
    assert all(torch.equal(t, torch.arange(4)) for t in values)
    expected = setting is not False and torch.__version__ >= (2, 1)
    assert [call.kwargs.get('mmap', False) for call in reader.call_args_list] == [expected] * 3


def test_mmap_opt_out_preserves_custom_handler(tmp_path, monkeypatch):
    class Reader:
        def __init__(self, mmap_load):
            self.mmap_load = mmap_load

        def run_load(self, load_func, path, *, device):
            return load_func(path, device=device)

    monkeypatch.setitem(Checkpointer.REGISTERED_RUNNERS, 'custom_reader', Reader)
    monkeypatch.setitem(Checkpointer.SUFFIX_HANDLERS, '.custom', (lambda path, device: (path, device), None))
    loader = Checkpointer(serializer='custom_reader', serializer_args={'mmap_load': False})
    path = tmp_path / '0.custom'
    assert loader.load(path) == (path, 'cpu')


def test_split_load_mmap_support_is_cached_by_torch_version(monkeypatch, tmp_path):
    from unittest.mock import Mock
    from torch.torch_version import TorchVersion
    from nnscaler.cli.serialization import _torch_load
    from nnscaler.runtime.serialization import _torch_load_supports_mmap

    path = tmp_path / '0.ckpt'
    torch.save(torch.arange(4), path)
    reader = Mock()
    monkeypatch.setattr(torch, 'load', reader)
    _torch_load_supports_mmap.cache_clear()
    for version, expected in [('2.0.1', [None, None, None]),
                              ('2.1.0', [False, False, True]),
                              ('2.0.1', [None, None, None])]:
        monkeypatch.setattr(torch, '__version__', TorchVersion(version))
        reader.reset_mock()
        _torch_load(path, mmap=False)
        _torch_load(path, mmap=False)
        _torch_load(path)
        assert [c.kwargs.get('mmap') for c in reader.call_args_list] == expected
        if version == '2.0.1':
            assert all('mmap' not in c.kwargs for c in reader.call_args_list)
    assert _torch_load_supports_mmap.cache_info().misses == 3
    _torch_load_supports_mmap.cache_clear()


@pytest.mark.parametrize('serializer,args', [
    ('', {'mmap_load': False}),
    (':', {'load_args': {'mmap_load': False}}),
])
def test_default_runner_can_disable_mmap(tmp_path, serializer, args):
    from unittest.mock import patch

    loader = Checkpointer(serializer=serializer, serializer_args=args)
    path = tmp_path / '0.ckpt'
    loader.save(torch.arange(4), path)
    with patch('torch.load', wraps=torch.load) as reader:
        assert torch.equal(loader.load(path), torch.arange(4))
    assert reader.call_args.kwargs.get('mmap', False) is False
