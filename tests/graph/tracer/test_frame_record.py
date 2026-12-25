#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import importlib
import inspect
import sys
import zipfile

from nnscaler.graph.tracer.frame_utils import get_frame_record


def test_nearest_user_frame_and_source_line():
    line = inspect.currentframe().f_lineno + 1
    record = get_frame_record()
    assert record.filename == __file__
    assert record.lineno == line
    assert record.name == 'test_nearest_user_frame_and_source_line'
    assert record.line == 'record = get_frame_record()'


def test_dynamic_source_line_refresh(tmp_path):
    path = tmp_path/'caller.py'
    source = ('from nnscaler.graph.tracer.frame_utils import get_frame_record\n'
              'def caller():\n    return get_frame_record()\n')
    path.write_text(source)
    spec = importlib.util.spec_from_file_location('frame_caller', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.caller().line == 'return get_frame_record()'
    path.write_text(source.replace('return get_frame_record()', 'return get_frame_record()  # edited'))
    assert module.caller().line == 'return get_frame_record()  # edited'


def test_source_from_loader(tmp_path, monkeypatch):
    # zipimport can supply source that is not a file at co_filename.
    archive = tmp_path / 'sources.zip'
    name = 'nnscaler_zip_frame_caller'
    with zipfile.ZipFile(archive, 'w') as package:
        package.writestr(
            f'{name}.py',
            'from nnscaler.graph.tracer.frame_utils import get_frame_record\n'
            'def caller():\n    return get_frame_record()\n',
        )
    monkeypatch.syspath_prepend(str(archive))
    try:
        record = importlib.import_module(name).caller()
        assert record.filename == str(archive / f'{name}.py')
        assert record.lineno == 3
        assert record.line == 'return get_frame_record()'
        assert record.name == 'caller'
    finally:
        sys.modules.pop(name, None)
