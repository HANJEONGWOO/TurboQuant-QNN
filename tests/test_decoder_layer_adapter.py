"""Host-side ownership tests for the real decoder-layer adapter, not HTP math."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from turboquant_qnn.runtime.qnn_env import QnnEnv


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def adapter_mock_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("a host C++ compiler is needed for decoder-layer adapter tests")
    try:
        qnn_include = QnnEnv.discover().sdk_root / "include" / "QNN"
    except FileNotFoundError as error:
        pytest.skip(f"QAIRT SDK is unavailable: {error}")
    if not (qnn_include / "QnnInterface.h").is_file():
        pytest.skip(f"QAIRT headers are unavailable under {qnn_include}")
    output = tmp_path_factory.mktemp("decoder-layer-adapter") / "adapter_mock"
    completed = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-UNDEBUG",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wconversion",
            "-Wshadow",
            "-I",
            str(qnn_include),
            "-I",
            str(ROOT / "device"),
            str(ROOT / "tests" / "fixtures" / "decoder_layer_adapter_mock.cpp"),
            "-ldl",
            "-o",
            str(output),
        ],
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return output


@pytest.mark.parametrize("case", ["dedup", "normal_teardown", "partial_prepare_failure"])
def test_decoder_layer_adapter_memory_contract(adapter_mock_binary: Path, case: str) -> None:
    completed = subprocess.run(
        [str(adapter_mock_binary), case],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"DECODER_LAYER_ADAPTER_MOCK PASS case={case}" in completed.stdout
