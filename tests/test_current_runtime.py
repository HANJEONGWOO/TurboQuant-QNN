from __future__ import annotations

from pathlib import Path

import pytest

import scripts.runtime.full_model as compatibility_launcher
import scripts.turboquant_full_model as canonical_launcher
from turboquant_qnn.runtime import RUNTIME_PROFILES, normalize_runtime_argv
from turboquant_qnn.runtime.full_model import (
    DEFAULT_MODEL,
    FULL_MODEL_NATIVE_SOURCE_FILES,
)


ROOT = Path(__file__).resolve().parents[1]


def _values(arguments: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for option in (
        "--kv-append-backend",
        "--attention-backend",
        "--decoder-backend",
        "--kv-store",
        "--kv-capacity",
    ):
        index = arguments.index(option)
        result[option] = arguments[index + 1]
    return result


def test_htp_resident_is_the_complete_canonical_default() -> None:
    normalized = normalize_runtime_argv(["run", "--stage-dir", "/tmp/stage"])
    assert _values(normalized) == {
        "--kv-append-backend": "htp",
        "--attention-backend": "htp",
        "--decoder-backend": "htp",
        "--kv-store": "rpcmem",
        "--kv-capacity": "active",
    }
    assert RUNTIME_PROFILES["htp-resident"].purpose.startswith("canonical")


def test_cpu_decoder_reference_changes_only_decoder_glue() -> None:
    normalized = normalize_runtime_argv(
        ["run", "--runtime-profile", "cpu-decoder-reference"]
    )
    assert _values(normalized) == {
        "--kv-append-backend": "htp",
        "--attention-backend": "htp",
        "--decoder-backend": "cpu",
        "--kv-store": "rpcmem",
        "--kv-capacity": "active",
    }


def test_canonical_profiles_reject_partial_or_conflicting_backends() -> None:
    with pytest.raises(ValueError, match="requires --attention-backend=htp"):
        normalize_runtime_argv(
            ["run", "--runtime-profile=htp-resident", "--attention-backend", "cpu"]
        )
    with pytest.raises(ValueError, match="at most once"):
        normalize_runtime_argv(
            [
                "run",
                "--decoder-backend",
                "htp",
                "--decoder-backend=htp",
            ]
        )
    with pytest.raises(ValueError, match="valid only for the run command"):
        normalize_runtime_argv(["stage", "--runtime-profile", "htp-resident"])


def test_non_run_commands_preserve_the_artifact_pipeline() -> None:
    arguments = ["stage", "--stage-dir", "/tmp/stage"]
    assert normalize_runtime_argv(arguments) == arguments
    assert DEFAULT_MODEL == "Qwen/Qwen3-4B"


def test_native_runtime_has_one_canonical_implementation() -> None:
    implementation = ROOT / "device/runtime/turboquant_full_model.cpp"
    assert compatibility_launcher.RUNNER_SOURCE == implementation
    assert FULL_MODEL_NATIVE_SOURCE_FILES[0] == (
        "device/runtime/turboquant_full_model.cpp"
    )
    assert "StepResult run_step_resident(" in implementation.read_text()


def test_profile_inventory_is_visible_from_the_canonical_launcher(capsys) -> None:
    canonical_launcher.main(["profiles"])
    output = capsys.readouterr().out
    assert "htp-resident" in output
    assert "cpu-decoder-reference" in output


def test_current_runtime_documentation_names_only_canonical_entrypoints() -> None:
    documentation = (ROOT / "docs/current_runtime.md").read_text()
    for name in (
        "scripts/turboquant_full_model.py",
        "scripts/turboquant_adapter.py",
        "scripts/turboquant_ppl.py",
        "scripts/turboquant_compare.py",
        "device/runtime/turboquant_full_model.cpp",
    ):
        assert name in documentation
