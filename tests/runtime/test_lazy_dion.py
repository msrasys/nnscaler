# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import subprocess
import sys
import textwrap


def test_dion_import_is_deferred_until_requested():
    subprocess.run([sys.executable, '-c', textwrap.dedent("""
        import importlib.util
        import pickle
        import sys
        import nnscaler
        from nnscaler.runtime import f16_optimizer
        assert 'nnscaler.runtime.dion_optimizer' not in sys.modules
        assert nnscaler.MixedPrecisionAdamW is f16_optimizer.MixedPrecisionAdamW
        assert not hasattr(f16_optimizer, 'unknown_optimizer')
        if importlib.util.find_spec('dion') is None:
            assert not hasattr(f16_optimizer, 'MixedPrecisionDionMuon')
            assert 'MixedPrecisionDionMuon' not in dir(f16_optimizer)
        else:
            assert 'MixedPrecisionDionMuon' in dir(f16_optimizer)
            assert 'nnscaler.runtime.dion_optimizer' not in sys.modules
            from nnscaler.runtime.f16_optimizer import MixedPrecisionDionMuon
            exported = {}
            exec('from nnscaler.runtime.f16_optimizer import *', exported)
            assert exported['MixedPrecisionDionMuon'] is MixedPrecisionDionMuon
            assert f16_optimizer.MixedPrecisionDionMuon is MixedPrecisionDionMuon
            assert MixedPrecisionDionMuon.__qualname__ == 'MixedPrecisionDionMuon'
            assert pickle.loads(pickle.dumps(MixedPrecisionDionMuon)) is MixedPrecisionDionMuon
            assert 'nnscaler.runtime.dion_optimizer' in sys.modules
    """)], check=True)
