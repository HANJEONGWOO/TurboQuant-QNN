from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "device" / "tq_decode_attention_htp.cpp"
PROBE = ROOT / "device" / "tq_decode_attention_htp_fault_probe.cpp"
SCRIPT = ROOT / "scripts" / "validation" / "attention_fault_retry.sh"


def test_fault_hook_is_compile_guarded_and_after_real_execute() -> None:
    source = ADAPTER.read_text(encoding="utf-8")
    marker = "TQ_DECODE_ATTENTION_FAULT_HOOK_ACTIVE"
    assert source.count(marker) == 1
    marker_at = source.index(marker)
    guarded = source.rfind(
        "#ifdef TQ_DECODE_ATTENTION_FAULT_INJECTION", 0, marker_at
    )
    guard_end = source.index("#endif", guarded)
    assert guarded < marker_at < guard_end

    execute = source.index("session.qnn.graphExecute(")
    successful_counter = source.index("++g_counters.graph_executes;", execute)
    injected_reject = source.index(marker, successful_counter)
    application_output = source.index(
        "std::memcpy(invocation->context.data", injected_reject
    )
    assert execute < successful_counter < injected_reject < application_output
    assert "g_fault_successful_graph_executes = 0;" in source[
        source.index("tq_decode_attention_htp_reset_counters") :
    ]


def test_probe_covers_fail_closed_and_same_session_retry_contract() -> None:
    source = PROBE.read_text(encoding="utf-8")
    required = (
        'setenv("TQ_DECODE_ATTENTION_HTP_FAIL_AFTER_EXECUTES", "2", 1)',
        "dispatch_fail_closed(&failed_invocation, &flow)",
        "app_context_unchanged=%d",
        "metrics_unchanged=%d",
        "kv_allocation_unchanged=%d",
        "cpu_fallback_delta=%llu",
        "tq_decode_attention_htp_sessions(&result.sessions)",
        "warm_session_delta=%llu",
        "failure_session_delta=%llu",
        "retry_session_delta=%llu",
        "persistent_registration_delta=%llu",
        "same_prepared_graph_reused=%d",
        "tq_decode_attention_cpu(&reference_invocation)",
        "same_session_retry=%d",
        "cpu_reference_match=%d",
    )
    for token in required:
        assert token in source
    assert source.count("tq_decode_attention_htp_shutdown();") >= 1


def test_script_separates_production_and_fault_builds() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "-DTQ_DECODE_ATTENTION_FAULT_INJECTION" in source
    assert "tq_decode_attention_htp_prod.o" in source
    assert "tq_decode_attention_htp_fault.o" in source
    assert "production adapter contains the verification-only hook" in source
    assert "fault probe was built without the injection hook" in source
    assert "ATTENTION_FAULT_RETRY_SUMMARY" in source
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
