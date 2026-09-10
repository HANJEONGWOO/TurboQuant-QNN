from pathlib import Path

import pytest

from scripts.runtime import full_model as runtime


@pytest.mark.parametrize('long_name', [False, True])
def test_windows_file_pull_handles_long_destination(tmp_path, monkeypatch, long_name):
    # The fake drive maps to tmp_path without requiring Windows or a device.
    def windows(path):
        return 'D:/' + str(path.relative_to(tmp_path))
    monkeypatch.setattr(runtime, '_windows_path', windows)
    folder = tmp_path / ('x' * 100) / ('y' * 95)
    folder.mkdir(parents=True)
    local = folder / ('cache' + ('z' * 90 if long_name else '') + '.bin')
    calls = []
    def adb(_executable, *args):
        assert args[:2] == ('pull', '/remote/cache.bin')
        assert len(args[2]) < 248
        calls.append(args)
        (tmp_path / args[2][3:]).write_bytes(b'original KV bytes')
    monkeypatch.setattr(runtime, '_adb', adb)
    runtime._pull_device_file(Path('adb.exe'), '/remote/cache.bin', local)
    assert local.read_bytes() == b'original KV bytes'
    assert len(calls) == 1
    assert not list(tmp_path.rglob('.tq-adb-pull-*'))


def test_failed_long_pull_does_not_replace_existing_output(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, '_windows_path', lambda p: 'D:/' + str(p.relative_to(tmp_path)))
    folder = tmp_path / ('x' * 100) / ('y' * 95)
    folder.mkdir(parents=True)
    local = folder / ('z' * 90 + '.bin')
    local.write_bytes(b'preserved')
    def fail(*_args):
        raise RuntimeError('transfer failed')
    monkeypatch.setattr(runtime, '_adb', fail)
    with pytest.raises(RuntimeError, match='transfer failed'):
        runtime._pull_device_file(Path('adb.exe'), '/remote/cache.bin', local)
    assert local.read_bytes() == b'preserved'
    assert not list(tmp_path.rglob('.tq-adb-pull-*'))
