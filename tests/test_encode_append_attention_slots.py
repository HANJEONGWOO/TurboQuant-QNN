"""Scheduled split-output bindings: host ownership checks, not HTP math."""
from pathlib import Path
import shutil
import subprocess

import pytest

from turboquant_qnn.runtime.qnn_env import QnnEnv

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mock_binary(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    try:
        include = QnnEnv.discover().sdk_root / "include/QNN"
    except FileNotFoundError as error:
        pytest.skip(str(error))
    output = tmp_path_factory.mktemp("fused-slot-test") / "probe"
    result = subprocess.run([
        compiler, "-std=c++17", "-O2", "-UNDEBUG", "-Wall", "-Wextra", "-Werror",
        "-Wconversion", "-ffunction-sections", "-fdata-sections",
        "-I", str(include), "-I", str(ROOT / "device"),
        str(ROOT / "tests/fixtures/encode_append_attention_slots_mock.cpp"),
        "-Wl,--gc-sections", "-ldl", "-o", str(output),
    ], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return output


@pytest.mark.parametrize("case", ["schedule", "failure", "invalid", "unprepared_position"])
def test_real_adapter_scheduled_slot_contract(mock_binary, case):
    result = subprocess.run([str(mock_binary), case], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"ENCODE_APPEND_ATTENTION_SLOTS PASS {case}" in result.stdout


def test_model_uses_readonly_past_and_complete_current_outputs():
    text = (ROOT / "device/tq_htp_encode_append_attention_model.cpp").read_text()
    assert '"TqEncodeAppendAttentionTq4Chunk"' in text
    assert "nullptr, 0, inputs, 16, outputs.data(), 33" in text
    assert '"past_packed_k", "past_packed_v"' in text
    assert '"past_norm_k", "past_norm_v"' in text
    assert 'tensor("packed_k", QNN_TENSOR_TYPE_APP_READ' not in text
