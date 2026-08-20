from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from turboquant_qnn.runtime import QnnEnv, QnnLinearExecutor
from turboquant_qnn.runtime.qnn_executor import _safe

# The QNN path shells out to the QAIRT toolchain (build + qnn-net-run), which is
# slow and environment-specific, so it is opt-in.  Set TQ_RUN_QNN=1 to enable.
_RUN = os.environ.get("TQ_RUN_QNN") == "1"
pytestmark = pytest.mark.skipif(
    not _RUN, reason="set TQ_RUN_QNN=1 (needs the QAIRT SDK) to run QNN backend tests"
)


def _executor(tmp_path):
    env = QnnEnv.discover(sdk_root=os.environ.get("QNN_SDK_ROOT"))
    return QnnLinearExecutor(env, cache_dir=tmp_path / "cache")


def _held_out_provider(seed: int, samples: int = 16):
    """Deterministic, independent calibration with enough range coverage."""

    def provider(op, rows, features):
        del op
        generator = np.random.default_rng(seed)
        return generator.standard_normal((samples, rows, features), dtype=np.float32)

    return provider


def test_safe_name_is_filesystem_friendly():
    assert _safe("model.layers.3.self_attn.q_proj") == "model_layers_3_self_attn_q_proj"


def test_qnn_linear_matches_torch_bias_free(tmp_path):
    executor = _executor(tmp_path)
    torch.manual_seed(0)
    x = torch.randn(1, 5, 64)
    weight = torch.randn(48, 64) * 0.05
    reference = torch.nn.functional.linear(x, weight)
    got = executor.run("t.k_proj", x, weight, None)
    assert got.shape == reference.shape
    assert (got - reference).abs().max().item() < 1e-3


def test_qnn_linear_matches_torch_with_bias(tmp_path):
    executor = _executor(tmp_path)
    torch.manual_seed(1)
    x = torch.randn(2, 3, 32)
    weight = torch.randn(16, 32) * 0.05
    bias = torch.randn(16) * 0.1
    reference = torch.nn.functional.linear(x, weight, bias)
    got = executor.run("t.o_proj", x, weight, bias)
    assert (got - reference).abs().max().item() < 1e-3


def test_qnn_graph_is_cached_across_calls(tmp_path):
    executor = _executor(tmp_path)
    torch.manual_seed(2)
    x = torch.randn(1, 4, 32)
    weight = torch.randn(8, 32) * 0.05
    executor.run("t.v_proj", x, weight, None)
    executor.run("t.v_proj", x, weight, None)
    # Two calls, same op/shape: compiled once, executed twice.
    assert executor.builds == 1
    assert executor.runs == 2


def test_w8a16_per_row_is_near_lossless(tmp_path):
    # INT8 per-row weights run on HTP and stay close to the float result.
    env = QnnEnv.discover(sdk_root=os.environ.get("QNN_SDK_ROOT"))
    executor = QnnLinearExecutor(
        env,
        cache_dir=tmp_path / "cache",
        weight_bits=8,
        act_bits=16,
        per_row=True,
        calibration_provider=_held_out_provider(103),
    )
    assert "Htp" in executor.backend_path.name  # quantized -> HTP backend
    torch.manual_seed(3)
    x = torch.randn(1, 6, 128)
    weight = torch.randn(64, 128) * 0.05
    reference = torch.nn.functional.linear(x, weight)
    got = executor.run("t.q_proj", x, weight, None)
    assert got.shape == reference.shape
    rel = (got - reference).abs().max().item() / (reference.abs().max().item() + 1e-9)
    assert rel < 0.05, f"W8A16 relative error too high: {rel:.2%}"


def test_w4a16_runs_and_returns_right_shape(tmp_path):
    # W4 is lossy by design; only assert the quantize->HTP->reshape path is intact.
    env = QnnEnv.discover(sdk_root=os.environ.get("QNN_SDK_ROOT"))
    executor = QnnLinearExecutor(
        env,
        cache_dir=tmp_path / "cache",
        weight_bits=4,
        act_bits=16,
        per_row=True,
        calibration_provider=_held_out_provider(104),
    )
    torch.manual_seed(4)
    x = torch.randn(1, 5, 96)
    weight = torch.randn(48, 96) * 0.05
    got = executor.run("t.k_proj", x, weight, None)
    assert got.shape == (1, 5, 48)
    assert torch.isfinite(got).all()
