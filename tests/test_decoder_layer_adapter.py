"""Host-side ownership tests for the real decoder-layer adapter, not HTP math."""

from __future__ import annotations

import shutil
import subprocess
import json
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


@pytest.mark.parametrize(
    "case",
    [
        "dedup", "normal_teardown", "partial_prepare_failure", "profile_environment",
        "plan_selection",
        "batch", "batch_failure", "retention", "row_shapes",
        "rolling_scalar", "rolling_batched", "rolling_scalar_failure",
        "rolling_partial_batch", "rolling_release_failure", "rolling_graph_failure",
        "rolling_binding_policy",
        "rolling_batch_release_failure",
        "profile_disabled", "profile_tree", "profile_cycle", "profile_event_data",
        "profile_excess", "profile_create", "profile_graph", "profile_free",
    ],
)
def test_decoder_layer_adapter_memory_contract(adapter_mock_binary: Path, case: str) -> None:
    completed = subprocess.run(
        [str(adapter_mock_binary), case],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"DECODER_LAYER_ADAPTER_MOCK PASS case={case}" in completed.stdout
    lines = completed.stderr.splitlines()
    events = [
        json.loads(line.removeprefix("DECODER_LAYER_PROFILE_EVENT "))
        for line in lines if line.startswith("DECODER_LAYER_PROFILE_EVENT ")
    ]
    if case == "profile_disabled":
        assert "DECODER_LAYER_PROFILE" not in completed.stderr
    if case == "profile_tree":
        assert len(events) == 6
        for root, child in zip(events[::2], events[1::2]):
            assert root["parent"] is None
            assert child["parent"] == root["id"]
            assert root["identifier"] == 'graph\n"root"\\tail'
            assert child["identifier"] == "node\t\x01\x7f"
            assert root["value"] == 1000 and child["value"] == 900
        assert [(event["layer"], event["position"]) for event in events[::2]] == [
            (0, 0), (1, 0), (0, 128),
        ]
        assert sum("complete=1" in line for line in lines) == 3
