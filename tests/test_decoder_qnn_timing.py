"""Instrumentation contracts; host mocks do not measure real HTP performance."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from turboquant_qnn.runtime.qnn_env import QnnEnv


ROOT = Path(__file__).resolve().parents[1]


def test_head_tq4_graph_timer_excludes_transient_norm_registration() -> None:
    source = (ROOT / "device/tq_kv_append_htp.cpp").read_text()
    branch = source.split("if (tq4) {\n          const uint64_t norm_offset", 1)[1].split(
        "if (rc != QNN_SUCCESS)", 1
    )[0]
    assert branch.index("session.reg(") < branch.index("execute_started = PerfClock::now()")
    assert branch.index("execute_ns += ns_since(execute_started)") < branch.index("} else {")
    assert branch.count("execute_ns += ns_since(execute_started)") == 2


def test_resident_linear_timing_does_not_require_legacy_performance_mode() -> None:
    source = (ROOT / "device/runtime/turboquant_full_model.cpp").read_text()
    body = source.split("void execute_resident(", 1)[1].split(
        "std::vector<float> recover_resident_fp16(", 1
    )[0]
    assert "performance_ ? elapsed_ns" not in body
    assert "if (performance_)" not in body
    assert "group->execute_ns = checked_add_u64(" in body
    assert "group->calls = checked_add_u64(" in body
    # Legacy performance mode is still rejected for resident/PPL execution.
    assert 'fail("Phase-5 resident decoder performance receipts are not yet enabled;' in source
    assert 'fail("chunk_ppl_128 requires --performance 0 so logits are retained")' in source


def test_resident_timing_has_one_common_scope_and_no_fused_double_count() -> None:
    source = (ROOT / "device/runtime/turboquant_full_model.cpp").read_text()
    body = source.split("StepResult run_step_resident(", 1)[1].split(
        "#endif  // TQ_WITH_HTP_DECODER", 1
    )[0]
    assert "const QnnTimingSnapshot timing_before = qnn_timing_snapshot();" in body
    assert "const QnnTimingSnapshot timing_after = qnn_timing_snapshot();" in body
    assert "timing_after.attention_ns, timing_before.attention_ns" in body
    assert "timing_after.integrated.graph_execute_ns" in body
    assert '"projection", "mlp", "lm_head", "glue", "append", "attention", "integrated"' in body
    assert "execute_calls[index] != expected_execute_calls[index]" in body
    assert "fused_ea ? 0 : config_.layers" in body
    assert '"DECODER_QNN_TIMING step=" << step' in body
    assert '" scope=full_step_including_final_norm_lm_head"' in body
    assert '" timer=host_graph_execute_wall pid=" << getpid()' in body
    assert "duration_ns, total_execute_ns" in body


def test_resident_host_diagnostics_are_timed_separately() -> None:
    source = (ROOT / "device/runtime/turboquant_full_model.cpp").read_text()
    body = source.split("StepResult run_step_resident(", 1)[1].split(
        "#endif  // TQ_WITH_HTP_DECODER", 1
    )[0]
    assert body.index("tq_decoder_resident_htp_load_hidden(") < body.index(
        "const PerformanceTimePoint step_started"
    )
    assert body.index("const PerformanceTimePoint shadow_started") < body.index(
        "attention_shadow_kernel()(&shadow)"
    )
    assert body.index("const PerformanceTimePoint recover_started") < body.index(
        "runtime->recover_resident_fp16(workspace.logits)"
    )
    assert body.index("const uint64_t duration_ns") < body.index(
        'write_f32(plan_.root() + "/" + relative, logits)'
    )
    assert '" cpu_shadow_ns=" << cpu_shadow_ns' in body
    assert '" logits_recover_argmax_ns=" << logits_recover_ns' in body
    assert '" diagnostic_dump_enabled="' in body


def test_glue_graph_timing_accumulates_and_resets_without_abi_change(tmp_path: Path) -> None:
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable for resident timer mock")
    try:
        qnn_include = QnnEnv.discover().sdk_root / "include" / "QNN"
    except FileNotFoundError as error:
        pytest.skip(f"QAIRT SDK unavailable: {error}")
    if not (qnn_include / "QnnInterface.h").is_file():
        pytest.skip(f"QAIRT headers unavailable: {qnn_include}")
    output = tmp_path / "timing_mock"
    compiled = subprocess.run(
        [compiler, "-std=c++17", "-O2", "-UNDEBUG", "-Wall", "-Wextra",
         "-Werror", "-Wconversion", "-Wshadow", "-I", str(qnn_include),
         "-I", str(ROOT / "device"),
         str(ROOT / "tests/fixtures/decoder_resident_timing_mock.cpp"),
         "-ldl", "-pthread", "-o", str(output)],
        text=True, capture_output=True, timeout=120,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    executed = subprocess.run([str(output)], text=True, capture_output=True, timeout=10)
    assert executed.returncode == 0, executed.stdout + executed.stderr
    assert "DECODER_RESIDENT_TIMING_MOCK PASS" in executed.stdout
