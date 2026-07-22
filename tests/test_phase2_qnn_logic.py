"""QNN backend logic that needs no QAIRT SDK and no device.

These run in the default suite on purpose: the SDK-dependent tests in
``test_phase2_qnn_executor.py`` are opt-in, which previously left the pure
bookkeeping (version ordering, cache identity, env composition) with zero
coverage even though that is where real bugs were found.
"""
from __future__ import annotations

import os
import types

import pytest

torch = pytest.importorskip("torch")

from turboquant_qnn.phase2.qnn_env import QnnEnv, version_key
from turboquant_qnn.phase2.qnn_executor import QnnLinearExecutor, _safe


@pytest.fixture
def fake_sdk(tmp_path):
    """Minimal directory tree that satisfies QnnEnv's existence checks."""

    root = tmp_path / "qairt" / "2.48.0.260626"
    host_bin = root / "bin" / "x86_64-linux-clang"
    host_lib = root / "lib" / "x86_64-linux-clang"
    host_bin.mkdir(parents=True)
    host_lib.mkdir(parents=True)
    (host_bin / "qnn-net-run").write_text("")
    (host_lib / "libQnnCpu.so").write_text("")
    (host_lib / "libQnnHtp.so").write_text("")
    return root


def _executor(fake_sdk, tmp_path, **kwargs):
    env = QnnEnv(fake_sdk, builder_python=tmp_path / "python")
    executor = QnnLinearExecutor(env, cache_dir=tmp_path / "cache", **kwargs)

    def fake_build(self, op, rows, weight_np, bias_np, calib_np, dlc):
        self.builds += 1
        dlc.write_bytes(b"stub")

    executor._build = types.MethodType(fake_build, executor)
    return executor


# --- version ordering (regression: lexicographic sort picked 2.9 over 2.48) ---


def test_version_key_orders_numerically_not_lexicographically():
    assert version_key("2.48.0.260626") > version_key("2.9.0.123")
    assert version_key("2.100.0.1") > version_key("2.48.0.260626")
    assert version_key("qairt-2.48") == (2, 48)
    assert version_key("nodigits") == (0,)


def test_discover_picks_the_highest_version(tmp_path, monkeypatch):
    home = tmp_path / "home"
    for name in ("2.9.0.123", "2.48.0.260626", "2.10.0.5"):
        (home / "qairt" / name / "bin" / "x86_64-linux-clang").mkdir(parents=True)
        (home / "qairt" / name / "lib" / "x86_64-linux-clang").mkdir(parents=True)
    monkeypatch.setattr("turboquant_qnn.phase2.qnn_env.Path.home", lambda: home)
    monkeypatch.delenv("QNN_SDK_ROOT", raising=False)
    assert QnnEnv.discover().sdk_root.name == "2.48.0.260626"


# --- env composition ---------------------------------------------------------


def test_process_env_prepends_sdk_paths(fake_sdk, tmp_path):
    env = QnnEnv(fake_sdk, builder_python=tmp_path / "python")
    composed = env.process_env(extra_pythonpath=True)
    assert composed["QNN_SDK_ROOT"] == str(fake_sdk)
    assert composed["LD_LIBRARY_PATH"].split(os.pathsep)[0] == str(env.host_lib)
    assert composed["PYTHONPATH"].split(os.pathsep)[0] == str(env.python_lib)


def test_missing_tool_or_backend_fails_fast(fake_sdk, tmp_path):
    env = QnnEnv(fake_sdk, builder_python=tmp_path / "python")
    with pytest.raises(FileNotFoundError):
        env.tool("does-not-exist")
    with pytest.raises(FileNotFoundError):
        env.backend("libNope.so")


def test_safe_name_is_filesystem_friendly():
    assert _safe("model.layers.3.self_attn.q_proj") == "model_layers_3_self_attn_q_proj"


# --- cache identity (regression: recipe/weights missing from the key) --------


def test_recipe_tracks_every_quantization_setting(fake_sdk, tmp_path):
    base = _executor(fake_sdk, tmp_path, weight_bits=8)
    variants = {
        "bits": _executor(fake_sdk, tmp_path, weight_bits=4),
        "act": _executor(fake_sdk, tmp_path, weight_bits=8, act_bits=8),
        "per_row": _executor(fake_sdk, tmp_path, weight_bits=8, per_row=False),
        "calib": _executor(fake_sdk, tmp_path, weight_bits=8, param_calibration="mse"),
        "schema": _executor(fake_sdk, tmp_path, weight_bits=8, param_schema="asymmetric"),
    }
    for name, executor in variants.items():
        assert executor.recipe != base.recipe, f"{name} does not change the recipe"


def test_dlc_filename_changes_when_quantization_recipe_changes(fake_sdk, tmp_path):
    weight = torch.randn(8, 16)
    calib = torch.randn(4, 16).numpy()

    per_row = _executor(fake_sdk, tmp_path, weight_bits=8, per_row=True)
    per_tensor = _executor(fake_sdk, tmp_path, weight_bits=8, per_row=False)
    first = per_row._ensure_graph("m.q_proj", 4, weight, None, calib).dlc
    second = per_tensor._ensure_graph("m.q_proj", 4, weight, None, calib).dlc
    # Same op/shape/weights but a different quantizer recipe must not collide.
    assert first.name != second.name


def test_dlc_filename_changes_with_sdk_version(fake_sdk, tmp_path):
    weight = torch.randn(8, 16)
    calib = torch.randn(4, 16).numpy()
    older = fake_sdk.parent / "2.47.0.1"
    (older / "bin" / "x86_64-linux-clang").mkdir(parents=True)
    (older / "lib" / "x86_64-linux-clang").mkdir(parents=True)
    (older / "bin" / "x86_64-linux-clang" / "qnn-net-run").write_text("")
    (older / "lib" / "x86_64-linux-clang" / "libQnnCpu.so").write_text("")

    new_env = _executor(fake_sdk, tmp_path, weight_bits=None)
    old_executor = _executor(older, tmp_path, weight_bits=None)
    a = new_env._ensure_graph("m.q_proj", 4, weight, None, calib).dlc
    b = old_executor._ensure_graph("m.q_proj", 4, weight, None, calib).dlc
    assert a.name != b.name


def test_in_memory_cache_distinguishes_different_weights(fake_sdk, tmp_path):
    executor = _executor(fake_sdk, tmp_path)
    calib = torch.randn(4, 16).numpy()
    first = executor._ensure_graph("m.q_proj", 4, torch.randn(8, 16), None, calib).dlc
    second = executor._ensure_graph("m.q_proj", 4, torch.randn(8, 16), None, calib).dlc
    # Same op name, different weight tensor: must not silently reuse the graph.
    assert first.name != second.name
    assert executor.builds == 2


def test_repeated_call_with_same_weight_hits_the_cache(fake_sdk, tmp_path):
    executor = _executor(fake_sdk, tmp_path)
    weight = torch.randn(8, 16)
    calib = torch.randn(4, 16).numpy()
    executor._ensure_graph("m.q_proj", 4, weight, None, calib)
    executor._ensure_graph("m.q_proj", 4, weight, None, calib)
    assert executor.builds == 1


def test_held_out_calibration_changes_identity_and_is_shape_checked(fake_sdk, tmp_path):
    weight = torch.randn(8, 16)
    calib = torch.randn(4, 16).numpy()
    live = _executor(fake_sdk, tmp_path, weight_bits=8)
    held = _executor(
        fake_sdk,
        tmp_path,
        weight_bits=8,
        calibration_provider=lambda op, rows, features: torch.zeros(rows, features).numpy(),
    )
    a = live._ensure_graph("m.q_proj", 4, weight, None, calib).dlc
    b = held._ensure_graph("m.q_proj", 4, weight, None, calib).dlc
    assert a.name != b.name

    bad = _executor(
        fake_sdk,
        tmp_path,
        weight_bits=8,
        calibration_provider=lambda op, rows, features: torch.zeros(rows + 1, features).numpy(),
    )
    with pytest.raises(ValueError):
        bad._ensure_graph("m.q_proj", 4, weight, None, calib)


# --- process isolation -------------------------------------------------------


def test_work_dir_is_process_scoped(fake_sdk, tmp_path):
    executor = _executor(fake_sdk, tmp_path)
    assert executor.work_dir.name == f"_work-{os.getpid()}"
    assert executor.work_dir.is_dir()


def test_cache_nbytes_reports_growth(fake_sdk, tmp_path):
    executor = _executor(fake_sdk, tmp_path)
    calib = torch.randn(4, 16).numpy()
    assert executor.cache_nbytes == 0
    executor._ensure_graph("m.q_proj", 4, torch.randn(8, 16), None, calib)
    assert executor.cache_nbytes > 0
