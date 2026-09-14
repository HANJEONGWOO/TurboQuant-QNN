"""Local subprocess tests only: no adb, phone, or unrelated log persistence."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from scripts.validation import decode_benchmark as benchmark


def setup_child(monkeypatch, program):
    popen = subprocess.Popen
    seen = []
    timestamp = "2026-05-31 10:58:42.881"

    def clock(command, **kwargs):
        assert command == ["test-adb", "shell", "date '+%Y-%m-%d %H:%M:%S.%3N'"]
        assert kwargs == {"capture_output": True, "text": True, "timeout": 10, "check": True}
        return SimpleNamespace(stdout=timestamp + "\n", stderr="")

    def launch(command, **kwargs):
        seen.append(command)
        assert command == ["test-adb", "logcat", "-v", "raw", "-T", timestamp, "-e", "TQ_KERNEL_DIAG"]
        return popen([sys.executable, "-u", "-c", program], **kwargs)

    monkeypatch.setattr(benchmark.subprocess, "run", clock)
    monkeypatch.setattr(benchmark.subprocess, "Popen", launch)
    return seen


def wait_for_record(collector):
    deadline = time.monotonic() + 3
    while collector.records == 0 and time.monotonic() < deadline:
        time.sleep(.005)
    assert collector.records > 0


def test_collector_filters_private_logs_binds_device_clock_and_stops(monkeypatch, tmp_path):
    seen = setup_child(monkeypatch,
        "import time\nprint('private unrelated application log')\n"
        "print('SDK: TQ_KERNEL_DIAG v=2 id=100 s=0 p=0 n=6')\ntime.sleep(60)")
    collector = benchmark.KernelLogCollector(Path("test-adb"), tmp_path / "kernel.log", drain_grace=.01)
    try:
        collector.start()
        wait_for_record(collector)
    finally:
        receipt = collector.stop()
    assert receipt["success"] is True
    assert receipt["filtered_record_lines"] == 1
    assert receipt["kernel_log_sha256"] == benchmark.sha256(tmp_path / "kernel.log")
    assert receipt["device_start_timestamp"] == "2026-05-31 10:58:42.881"
    assert receipt["started_monotonic_ns"] < receipt["ended_monotonic_ns"]
    assert (tmp_path / "kernel.log").read_text() == "SDK: TQ_KERNEL_DIAG v=2 id=100 s=0 p=0 n=6\n"
    assert "private unrelated" not in json.dumps(receipt)
    assert collector.process.poll() is not None
    assert all(not thread.is_alive() for thread in collector.threads)
    assert collector.stop() == receipt
    assert len(seen) == 1 and "-c" not in seen[0]


def test_native_exception_still_terminates_and_drains_collector(monkeypatch, tmp_path):
    setup_child(monkeypatch, "import time\nprint('TQ_KERNEL_DIAG fragment')\ntime.sleep(60)")
    collector = benchmark.KernelLogCollector(Path("test-adb"), tmp_path / "kernel.log", drain_grace=0)
    with pytest.raises(RuntimeError, match="native failed"):
        try:
            collector.start()
            wait_for_record(collector)
            raise RuntimeError("native failed")
        finally:
            receipt = collector.stop()
    assert receipt["success"] is True  # Transport only; no numeric/coverage claim.
    assert collector.process.poll() is not None


def test_stderr_content_never_persisted_but_marks_failure(monkeypatch, tmp_path):
    setup_child(monkeypatch, "import sys,time\nprint('TQ_KERNEL_DIAG fragment')\n"
                             "print('sensitive error detail', file=sys.stderr)\ntime.sleep(60)")
    collector = benchmark.KernelLogCollector(Path("test-adb"), tmp_path / "kernel.log", drain_grace=0)
    try:
        collector.start()
        wait_for_record(collector)
    finally:
        receipt = collector.stop()
    assert receipt["success"] is False
    assert receipt["stderr_bytes"] > 0
    assert "sensitive error detail" not in json.dumps(receipt)
    assert "sensitive error detail" not in (tmp_path / "kernel.log").read_text()


def test_premature_exit_is_not_a_successful_capture(monkeypatch, tmp_path):
    setup_child(monkeypatch, "import time\nprint('TQ_KERNEL_DIAG fragment')\ntime.sleep(.05)")
    collector = benchmark.KernelLogCollector(Path("test-adb"), tmp_path / "kernel.log", drain_grace=0)
    try:
        collector.start()
        collector.process.wait(timeout=3)
    finally:
        receipt = collector.stop()
    assert receipt["success"] is False
    assert any("before" in error for error in receipt["errors"])


def test_collector_forces_termination_with_bounded_failure(monkeypatch, tmp_path):
    setup_child(monkeypatch, "import signal,time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                             "print('TQ_KERNEL_DIAG fragment')\ntime.sleep(60)")
    collector = benchmark.KernelLogCollector(Path("test-adb"), tmp_path / "kernel.log", drain_grace=0)
    try:
        collector.start()
        wait_for_record(collector)
    finally:
        began = time.monotonic()
        receipt = collector.stop()
    assert time.monotonic() - began < 7
    assert receipt["success"] is False
    assert collector.process.poll() is not None
    assert all(not thread.is_alive() for thread in collector.threads)


@pytest.mark.parametrize("timestamp", ["", "2026-05-31 10:58:42.%3N", "2026-13-31 10:58:42.001", "1"])
def test_bad_clock_rejected_before_logcat_or_native(monkeypatch, tmp_path, timestamp):
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=timestamp, stderr=""))
    monkeypatch.setattr(benchmark.subprocess, "Popen", lambda *a, **k: pytest.fail("unexpected logcat launch"))
    collector = benchmark.KernelLogCollector(Path("test-adb"), tmp_path / "kernel.log", drain_grace=0)
    try:
        with pytest.raises(ValueError):
            collector.start()
    finally:
        receipt = collector.stop()
    assert receipt["success"] is False
    assert collector._stream.closed


def test_missing_logcat_process_fails_closed_and_closes_output(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="2026-05-31 10:58:42.881", stderr=""))

    def missing(*args, **kwargs):
        raise OSError("not available")

    monkeypatch.setattr(benchmark.subprocess, "Popen", missing)
    collector = benchmark.KernelLogCollector(Path("test-adb"), tmp_path / "kernel.log", drain_grace=0)
    try:
        with pytest.raises(OSError):
            collector.start()
    finally:
        receipt = collector.stop()
    assert receipt["success"] is False
    assert collector._stream.closed


def test_farf_adsp_path_is_semicolon_delimited_and_shell_quoted_only_when_enabled():
    ordinary = benchmark.adsp_library_path_assignment("/overlay", "/stage")
    diagnostic = benchmark.adsp_library_path_assignment("/overlay", "/stage", kernel_diagnostic=True)
    assert ordinary == "ADSP_LIBRARY_PATH=/overlay/kv_attention:/overlay/kv_append:/overlay:/stage:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"
    assert diagnostic.startswith("ADSP_LIBRARY_PATH='")
    assert shlex.split(diagnostic) == [ordinary.replace(":", ";")]
