#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from copy import deepcopy
from unittest.mock import Mock, patch

import pytest

from nnscaler.cli.trainer import Trainer


FIRST = '/data/tmp.0WSZof/vision-checkpoints/Kimi-K3-ViT-init-3072'
SECOND = '/data/tmp.E733Py/vision-checkpoints/Kimi-K3-ViT-init-3072'


def model_config(path, cls='__main__.VLPipelineWrapperModel'):
    return {'type': cls, 'args': {'model_args': {'vision_encoder_path': path, 'vision_freeze': True}}}


def merge(configs, collect_only):
    def read(rank):
        return {'model': {'sentinel': rank}, 'optimizer': {}, 'rank': rank, 'nnscaler': 'test',
                'train_args': {'model': configs[rank], 'checkpoint': {'save_type': 'deduped'}},
                'train_status': {'finished_train_steps': 1}}

    with patch('nnscaler.merge_state_dicts', return_value=({'sentinel': 0}, {})):
        return Trainer._merge_checkpoint([0, 1], checkpointer=Mock(load=read), collect_only=collect_only)


@pytest.mark.parametrize('collect_only', [False, True])
@pytest.mark.parametrize('cls', ['__main__.VLPipelineWrapperModel', 'nnscaler_train_vl.VLWrapperModel'])
@pytest.mark.parametrize('second', [FIRST, SECOND])
def test_local_vision_staging_preserves_rank_zero_config(collect_only, cls, second):
    configs = [model_config(FIRST, cls), model_config(second, cls)]
    originals = deepcopy(configs)
    result = merge(configs, collect_only)
    assert result['train_args']['model'] == originals[0]
    assert configs == originals
    assert result['train_args']['checkpoint']['save_type'] == ('reshard' if collect_only else 'merged')


@pytest.mark.parametrize('collect_only', [False, True])
@pytest.mark.parametrize('different', ['artifact', 'root', 'file', 'other_arg', 'other_path', 'other_wrapper',
                                       'unstaged', 'missing', 'traversal'])
def test_local_vision_staging_keeps_model_identity_checks(collect_only, different):
    a, b = model_config(FIRST), model_config(SECOND)
    left, right = a['args']['model_args'], b['args']['model_args']
    if different == 'artifact':
        right['vision_encoder_path'] = SECOND.replace('3072', '8192')
    elif different == 'root':
        right['vision_encoder_path'] = SECOND.replace('/data/', '/other/')
    elif different == 'file':
        left['vision_encoder_path'] += '/weights-v1.safetensors'
        right['vision_encoder_path'] += '/weights-v2.safetensors'
    elif different == 'other_arg':
        right['vision_freeze'] = False
    elif different == 'other_path':
        a['args']['vision_encoder_path'], b['args']['vision_encoder_path'] = FIRST, SECOND
    elif different == 'other_wrapper':
        a['type'] = b['type'] = 'another.ApplicationModel'
    elif different == 'unstaged':
        left['vision_encoder_path'], right['vision_encoder_path'] = '/checkpoints/v1', '/checkpoints/v2'
    elif different == 'missing':
        del right['vision_encoder_path']
    else:
        left['vision_encoder_path'] += '/../outside'
        right['vision_encoder_path'] += '/../outside'
    with pytest.raises(ValueError, match='model config'):
        merge([a, b], collect_only)


@pytest.mark.parametrize('model', [{'type': 'unrelated'}, {'type': '__main__.VLWrapperModel', 'args': None}])
def test_legacy_config_without_model_args(model):
    assert merge([model, deepcopy(model)], True)['train_args']['model'] == model
