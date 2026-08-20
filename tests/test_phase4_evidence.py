from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import struct

import pytest

import scripts.validation.attention_evidence as evidence
import scripts.runtime.htp_adapter as phase4


ROOT = Path(__file__).resolve().parents[1]


def _one_key_value_marker(log: str, prefix: str) -> dict[str, str]:
    lines = [line for line in log.splitlines() if line.startswith(prefix + " ")]
    assert len(lines) == 1
    fields: dict[str, str] = {}
    for token in lines[0].split()[1:]:
        key, separator, value = token.partition("=")
        assert separator and key and key not in fields
        fields[key] = value
    return fields


def _canonical_manifest() -> dict[str, object]:
    return {
        "model": {
            "id": "Qwen/Qwen3-4B",
            "revision": "fixture",
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151936,
        },
        "schedule": {
            "kind": "chunk_ppl_128",
            "chunk_size": 128,
            "chunks": 8,
            "input_tokens": 1024,
            "target_count": 1023,
        },
        "evaluation": {
            "input_ids_count": 1024,
            "input_ids_bytes": 4096,
            "input_ids_sha256": "6" * 64,
            "token_ids_sha256": "7" * 64,
            "target_count": 1023,
        },
    }


def _attention_line(policy: str, backend: str, pid: int) -> str:
    calls = 288
    htp = backend == "htp"
    tq4 = policy == "tq4-lm-wht"
    query_bytes = 128 * 32 * 128 * 4
    transform_bytes = (4 * 128 + 2 * 16) * 4 if tq4 else 0
    return (
        f"ATTENTION_BACKEND_SUMMARY backend={backend} "
        f"htp_attention_calls={calls if htp else 0} "
        f"cpu_attention_calls={0 if htp else calls} "
        f"adapter_graph_executes={calls if htp else 0} "
        f"adapter_input_copies={calls * (8 if tq4 else 2) if htp else 0} "
        f"adapter_input_copy_bytes="
        f"{calls * (query_bytes + transform_bytes + 12) if htp else 0} "
        f"adapter_output_copies={calls if htp else 0} "
        f"adapter_output_copy_bytes={calls * query_bytes if htp else 0} "
        "kv_output_staging_copies=0 "
        f"adapter_sessions_created={1 if htp else 0} "
        f"adapter_persistent_mem_registrations="
        f"{36 * (4 if tq4 else 2) + (11 if tq4 else 5) if htp else 0} "
        "adapter_plane_reregistrations=0 adapter_rejected_calls=0 "
        f"dispatch={'one_layer_all_heads' if htp else 'cpu_reference'} "
        "dense_kv_materialization_bytes=0 host_fallback=0 "
        f"pid={pid}"
    )


def _append_summary(policy: str, attention_backend: str) -> dict[str, object]:
    calls = 288
    tq4 = policy == "tq4-lm-wht"
    transform_bytes = (4 * 128 + 2 * 16) * 4 if tq4 else 0
    return {
        "backend": "htp",
        "htp_append_calls": calls,
        "cpu_append_calls": 0,
        "cpu_attention_calls": calls if attention_backend == "cpu" else 0,
        "htp_attention_calls": calls if attention_backend == "htp" else 0,
        "adapter_graph_executes": calls * 8 * 2,
        "adapter_input_copies": calls * (8 * 2 + (6 if tq4 else 0)),
        "adapter_input_copy_bytes": calls
        * (128 * 8 * 128 * 2 * 4 + transform_bytes),
        "kv_output_staging_copies": 0,
        "adapter_sessions_created": 1,
        "adapter_persistent_mem_registrations": 7 if tq4 else 1,
        "adapter_transient_mem_registrations": calls * 8 * (4 if tq4 else 2),
        "adapter_rejected_calls": 0,
        "host_fallback": False,
    }


def _append_line(policy: str, attention_backend: str, pid: int) -> str:
    values = _append_summary(policy, attention_backend)
    return (
        "KV_APPEND_BACKEND_SUMMARY "
        + " ".join(
            f"{key}={int(value) if isinstance(value, bool) else value}"
            for key, value in values.items()
        )
        + f" pid={pid}"
    )


def _numerics_and_shadow(
    backend: str, pid: int, *, cpu_algorithm: str = "two-pass"
) -> tuple[str, dict[str, object], dict[str, object] | None]:
    if backend == "cpu":
        numerics = {
            "backend": "cpu",
            "algorithm": cpu_algorithm,
            "cpu_control_algorithm": cpu_algorithm,
            "shadow_reference": "none",
        }
        return (
            f"ATTENTION_NUMERICS backend=cpu algorithm={cpu_algorithm} "
            f"cpu_control_algorithm={cpu_algorithm} shadow_reference=none pid={pid}",
            numerics,
            None,
        )
    coverage = {
        "mode": "selected",
        "reference_algorithm": "packed-online",
        "requested_sequences": list(range(128, 1025, 128)),
        "matched_sequences": list(range(128, 1025, 128)),
        "expected_calls": 288,
        "actual_calls": 288,
    }
    shadow = {
        "enabled": True,
        "calls": 288,
        "worst_relative_rms": 1.0e-6,
        "minimum_cosine": 1.0,
        "worst_normalized_max_abs": 2.0e-6,
        "worst_max_abs": 3.0e-6,
        "max_relative_rms_gate": 2.0e-4,
        "min_cosine_gate": 0.999999,
        "max_normalized_max_abs_gate": 5.0e-5,
        "coverage": coverage,
    }
    detail_lines = [
        "ATTENTION_SHADOW "
        f"step=chunk_{chunk:03d} layer={layer} "
        f"sequence_length={(chunk + 1) * 128} "
        "reference_algorithm=packed-online relative_rms=1e-06 cosine=1 "
        "normalized_max_abs=2e-06 max_abs=3e-06 "
        f"pid={pid}"
        for chunk in range(8)
        for layer in range(36)
    ]
    lines = "\n".join(
        [
            "ATTENTION_NUMERICS backend=htp algorithm=packed-online "
            f"cpu_control_algorithm={cpu_algorithm} shadow_reference=packed-online "
            f"pid={pid}",
            "ATTENTION_SHADOW_SUMMARY enabled=1 calls=288 "
            "worst_relative_rms=1e-06 minimum_cosine=1 "
            "worst_normalized_max_abs=2e-06 worst_max_abs=3e-06 "
            "max_relative_rms_gate=0.0002 min_cosine_gate=0.999999 "
            f"max_normalized_max_abs_gate=0.00005 pid={pid}",
            "ATTENTION_SHADOW_COVERAGE mode=selected reference=packed-online "
            "requested_sequences=128,256,384,512,640,768,896,1024 "
            "matched_sequences=128,256,384,512,640,768,896,1024 "
            f"expected_calls=288 actual_calls=288 pid={pid}",
            *detail_lines,
        ]
    )
    numerics = {
        "backend": "htp",
        "algorithm": "packed-online",
        "cpu_control_algorithm": cpu_algorithm,
        "shadow_reference": "packed-online",
    }
    return lines, numerics, shadow


@pytest.mark.parametrize("policy", ["fp16", "tq4-lm-wht"])
@pytest.mark.parametrize("backend", ["cpu", "htp"])
def test_canonical_4b_parser_requires_exact_pid_registration_and_copy_counts(
    policy: str, backend: str
) -> None:
    pid = 4201
    metrics: dict[str, object] = {
        "kv_mode": policy,
        "device_execution": {"pid": pid, "kv_commits": 288},
        "kv_append_backend": _append_summary(policy, backend),
    }
    marker_lines, numerics, shadow = _numerics_and_shadow(
        backend,
        pid,
        cpu_algorithm="packed-online" if backend == "htp" else "two-pass",
    )
    metrics["attention_numerics"] = numerics
    metrics["attention_shadow"] = shadow
    log = (
        f"FULL_MODEL_PID pid={pid}\n{_append_line(policy, backend, pid)}\n"
        f"{_attention_line(policy, backend, pid)}\n"
        f"{marker_lines}\n"
    )
    parsed = phase4._parse_canonical_4b_attention_summary(
        log, _canonical_manifest(), metrics, expected_backend=backend
    )
    assert parsed["adapter_persistent_mem_registrations"] == (
        (155 if policy == "tq4-lm-wht" else 77) if backend == "htp" else 0
    )
    if backend == "htp":
        assert parsed["adapter_input_copies"] == (
            2304 if policy == "tq4-lm-wht" else 576
        )
        attention_line = _attention_line(policy, backend, pid)
        no_scalar_line = attention_line.replace(
            f"adapter_input_copies={parsed['adapter_input_copies']}",
            f"adapter_input_copies={parsed['adapter_input_copies'] - 288}",
        ).replace(
            f"adapter_input_copy_bytes={parsed['adapter_input_copy_bytes']}",
            "adapter_input_copy_bytes="
            f"{parsed['adapter_input_copy_bytes'] - 288 * 12}",
        )
        with pytest.raises(ValueError, match="attention counters differ"):
            phase4._parse_canonical_4b_attention_summary(
                log.replace(attention_line, no_scalar_line),
                _canonical_manifest(),
                metrics,
                expected_backend=backend,
            )
    else:
        with pytest.raises(ValueError, match="must not claim HTP shadow evidence"):
            phase4._parse_canonical_4b_attention_summary(
                log
                + "ATTENTION_SHADOW step=chunk_000 layer=0 "
                "sequence_length=128 reference_algorithm=packed-online "
                "relative_rms=1e-06 cosine=1 normalized_max_abs=2e-06 "
                f"max_abs=3e-06 pid={pid}\n",
                _canonical_manifest(),
                metrics,
                expected_backend=backend,
            )

    append_line = _append_line(policy, backend, pid)
    transient_regs = int(
        _append_summary(policy, backend)["adapter_transient_mem_registrations"]
    )
    tampered_append_line = append_line.replace(
        f"adapter_transient_mem_registrations={transient_regs}",
        f"adapter_transient_mem_registrations={transient_regs + 1}",
    )
    with pytest.raises(ValueError, match="HTP append raw-log contract"):
        phase4._parse_canonical_4b_attention_summary(
            log.replace(append_line, tampered_append_line),
            _canonical_manifest(),
            metrics,
            expected_backend=backend,
        )

    with pytest.raises(ValueError, match="another PID"):
        phase4._parse_canonical_4b_attention_summary(
            log,
            _canonical_manifest(),
            {**metrics, "device_execution": {"pid": pid + 1, "kv_commits": 288}},
            expected_backend=backend,
        )
    if backend == "htp":
        with pytest.raises(ValueError, match="counters differ"):
            phase4._parse_canonical_4b_attention_summary(
                log.replace(
                    f"adapter_persistent_mem_registrations={parsed['adapter_persistent_mem_registrations']}",
                    "adapter_persistent_mem_registrations=1",
                ),
                _canonical_manifest(),
                metrics,
                expected_backend=backend,
            )
        with pytest.raises(ValueError, match="counters differ"):
            phase4._parse_canonical_4b_attention_summary(
                log.replace(
                    f"adapter_input_copy_bytes={parsed['adapter_input_copy_bytes']}",
                    "adapter_input_copy_bytes=12",
                ),
                _canonical_manifest(),
                metrics,
                expected_backend=backend,
            )
        with pytest.raises(ValueError, match="long-context boundary"):
            phase4._parse_canonical_4b_attention_summary(
                log.replace(
                    "requested_sequences=128,256,384,512,640,768,896,1024",
                    "requested_sequences=128,256,384,512,640,768,896",
                ),
                _canonical_manifest(),
                metrics,
                expected_backend=backend,
            )
        first_detail = next(
            line for line in log.splitlines() if line.startswith("ATTENTION_SHADOW ")
        )
        with pytest.raises(ValueError, match="detail marker violates its gate"):
            phase4._parse_canonical_4b_attention_summary(
                log.replace(
                    first_detail,
                    first_detail.replace(
                        "relative_rms=1e-06", "relative_rms=-1e-06"
                    ),
                    1,
                ),
                _canonical_manifest(),
                metrics,
                expected_backend=backend,
            )
        with pytest.raises(ValueError, match="8x36 Cartesian product"):
            phase4._parse_canonical_4b_attention_summary(
                log.replace(first_detail + "\n", "", 1),
                _canonical_manifest(),
                metrics,
                expected_backend=backend,
            )
    with pytest.raises(ValueError, match="numerical algorithm marker"):
        cpu_algorithm = "packed-online" if backend == "htp" else "two-pass"
        wrong_algorithm = "two-pass" if backend == "htp" else "packed-online"
        phase4._parse_canonical_4b_attention_summary(
            log.replace(
                f"cpu_control_algorithm={cpu_algorithm}",
                f"cpu_control_algorithm={wrong_algorithm}",
            ),
            _canonical_manifest(),
            metrics,
            expected_backend=backend,
        )


def test_canonical_cpu_packed_online_arm_has_a_distinct_numerics_tag() -> None:
    pid = 4301
    marker, numerics, shadow = _numerics_and_shadow(
        "cpu", pid, cpu_algorithm="packed-online"
    )
    metrics: dict[str, object] = {
        "kv_mode": "tq4-lm-wht",
        "device_execution": {"pid": pid, "kv_commits": 288},
        "kv_append_backend": _append_summary("tq4-lm-wht", "cpu"),
        "attention_numerics": numerics,
        "attention_shadow": shadow,
    }
    log = (
        f"FULL_MODEL_PID pid={pid}\n"
        f"{_append_line('tq4-lm-wht', 'cpu', pid)}\n"
        f"{_attention_line('tq4-lm-wht', 'cpu', pid)}\n{marker}\n"
    )
    parsed = phase4._parse_canonical_4b_attention_summary(
        log,
        _canonical_manifest(),
        metrics,
        expected_backend="cpu",
        expected_cpu_algorithm="packed-online",
    )
    assert parsed["backend"] == "cpu"
    with pytest.raises(ValueError, match="numerical algorithm marker"):
        phase4._parse_canonical_4b_attention_summary(
            log,
            _canonical_manifest(),
            metrics,
            expected_backend="cpu",
            expected_cpu_algorithm="two-pass",
        )


def test_authoritative_summary_rederives_backend_only_and_abc_diagnostics() -> None:
    authoritative = json.loads(
        (ROOT / "benchmarks/qwen3-4b-phase4-htp-attention.json").read_text()
    )
    derived = evidence.verify_summary_fields(authoritative)
    assert set(derived) == set(
        evidence.SUMMARY_FIELD_PATHS
        + evidence.ABC_DIAGNOSTIC_FIELD_PATHS
        + evidence.QUANTIZATION_QUALITY_FIELD_PATHS
    )
    assert len(derived) == 53

    forged = copy.deepcopy(authoritative)
    forged["results"]["tq4_lm_wht"]["correctness"]["argmax_rate"] = 1.0
    with pytest.raises(ValueError, match="not re-derived"):
        evidence.verify_summary_fields(forged)

    receipts = evidence._bound_receipts(authoritative, include_abc=True)
    forged_receipts = copy.deepcopy(receipts)
    forged_receipts["fp16_backend_only_comparison"][1]["summary"][
        "worst_relative_rms"
    ] = 0.0
    with pytest.raises(ValueError, match="not re-derived"):
        evidence.verify_summary_fields(authoritative, forged_receipts)

    forged_diagnostic = copy.deepcopy(receipts)
    forged_diagnostic["fp16_recurrence_plus_backend_comparison"][1]["summary"][
        "worst_relative_rms"
    ] = 0.0
    with pytest.raises(ValueError, match="not re-derived"):
        evidence.verify_summary_fields(authoritative, forged_diagnostic)

    swapped_roles = copy.deepcopy(receipts)
    swapped_roles["fp16_backend_only_comparison"][1]["deployment"][
        "reference_attention_algorithm"
    ] = "two-pass"
    with pytest.raises(ValueError, match="assigned A/C or B/C role"):
        evidence.verify_summary_fields(authoritative, swapped_roles)

    relaxed_gate = copy.deepcopy(receipts)
    relaxed_gate["fp16_backend_only_comparison"][1]["thresholds"][
        "max_relative_rms"
    ] = 0.04
    with pytest.raises(ValueError, match="fixed thresholds"):
        evidence.verify_summary_fields(authoritative, relaxed_gate)

    incomplete_logits = copy.deepcopy(receipts)
    del incomplete_logits["fp16_backend_only_comparison"][1]["tensors"][
        "chunk_007_logits.f32"
    ]
    with pytest.raises(ValueError, match="8-logit inventory"):
        evidence.verify_summary_fields(authoritative, incomplete_logits)


def test_committed_positive_evidence_bundle_verifies_from_authoritative() -> None:
    authoritative = json.loads(
        (ROOT / "benchmarks/qwen3-4b-phase4-htp-attention.json").read_text()
    )
    descriptor = authoritative["positive_evidence"]
    path = ROOT / descriptor["repo_path"]
    assert path.is_file()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == descriptor["sha256"]
    captured = json.loads(path.read_text())
    evidence.verify_bundle(authoritative, captured)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _set_deep(document: dict[str, object], dotted: str, value: object) -> None:
    current = document
    keys = dotted.split(".")
    for key in keys[:-1]:
        child = current.setdefault(key, {})
        assert isinstance(child, dict)
        current = child
    current[keys[-1]] = value


def _trace_receipt(raw: bytes) -> dict[str, object]:
    values = struct.unpack(f"<{evidence.NLL_TRACE_TARGETS}f", raw)
    trace_sum = math.fsum(values)
    chunk_sums = [320.0] * 7 + [317.5]
    canonical_sum = 0.0
    for chunk_sum in chunk_sums:
        canonical_sum += chunk_sum
    canonical_ppl = math.exp(canonical_sum / 1023)
    trace_ppl = math.exp(trace_sum / 1023)
    rows = [128] * 7 + [127]
    return {
        "evaluation": {
            "input_tokens": 1024,
            "target_count": 1023,
            "chunk_size": 128,
            "chunk_count": 8,
            "scored_rows": rows,
            "input_ids": {
                "file_sha256": "a" * 64,
                "token_ids_sha256": "b" * 64,
            },
        },
        "result": {
            "summed_nll_fp32": canonical_sum,
            "perplexity": canonical_ppl,
            "target_count": 1023,
            "scored_rows": rows,
            "canonical_chunk_summed_nll_fp32": chunk_sums,
            "canonical_nll_summation": evidence.CANONICAL_NLL_SUMMATION,
        },
        "nll_trace": {
            "schema_version": 1,
            "path": "/external/trace.f32",
            "format": evidence.NLL_TRACE_FORMAT,
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "shape": [1023],
            "target_count": 1023,
            "target_token_indices": {
                "start_inclusive": 1,
                "stop_exclusive": 1024,
                "step": 1,
            },
            "chunk_size": 128,
            "chunk_count": 8,
            "scored_rows": rows,
            "input_ids_file_sha256": "a" * 64,
            "token_ids_sha256": "b" * 64,
            "summation": evidence.NLL_TRACE_SUMMATION,
            "role": "target_level_audit_not_authoritative_reduction",
            "canonical_chunk_summed_nll_fp32": chunk_sums,
            "canonical_nll_summation": evidence.CANONICAL_NLL_SUMMATION,
            "canonical_summed_nll_fp32": canonical_sum,
            "canonical_perplexity": canonical_ppl,
            "trace_math_fsum_summed_nll_fp32": trace_sum,
            "trace_math_fsum_perplexity": trace_ppl,
            "trace_minus_canonical_summed_nll_fp32": trace_sum - canonical_sum,
        },
    }


def test_nll_trace_recomputes_and_rejects_tamper_length_and_forged_ppl() -> None:
    raw = struct.pack("<f", 2.5) * evidence.NLL_TRACE_TARGETS
    receipt = _trace_receipt(raw)
    result = evidence._verify_nll_trace_bytes(receipt, raw, label="fixture")
    assert result["canonical_summed_nll_fp32"] == 2.5 * 1023
    assert result["canonical_perplexity"] == math.exp(2.5)
    assert result["trace_math_fsum_summed_nll_fp32"] == 2.5 * 1023
    assert result["trace_math_fsum_perplexity"] == math.exp(2.5)

    tampered = bytearray(raw)
    tampered[0:4] = struct.pack("<f", 3.5)
    rebound = copy.deepcopy(receipt)
    rebound["nll_trace"]["sha256"] = hashlib.sha256(tampered).hexdigest()
    with pytest.raises(ValueError, match="not bound"):
        evidence._verify_nll_trace_bytes(rebound, bytes(tampered), label="tampered")

    with pytest.raises(ValueError, match="contract differs"):
        evidence._verify_nll_trace_bytes(receipt, raw[:-4], label="short")

    forged = copy.deepcopy(receipt)
    forged["result"]["perplexity"] = result["canonical_perplexity"] + 1.0
    with pytest.raises(ValueError, match="does not recompute"):
        evidence._verify_nll_trace_bytes(forged, raw, label="forged")

    # Updating every aggregate field consistently must still fail if the stored
    # canonical chunk reductions no longer describe the archived target losses.
    unbound = copy.deepcopy(receipt)
    unbound_chunks = list(unbound["result"]["canonical_chunk_summed_nll_fp32"])
    # This shift was small enough to pass the former 2e-5 relative tolerance,
    # while still being unrelated to FP32 reduction-order noise.
    unbound_chunks[0] += 0.002
    unbound_sum = sum(unbound_chunks)
    unbound_ppl = math.exp(unbound_sum / evidence.NLL_TRACE_TARGETS)
    unbound["result"]["canonical_chunk_summed_nll_fp32"] = unbound_chunks
    unbound["result"]["summed_nll_fp32"] = unbound_sum
    unbound["result"]["perplexity"] = unbound_ppl
    unbound["nll_trace"]["canonical_chunk_summed_nll_fp32"] = unbound_chunks
    unbound["nll_trace"]["canonical_summed_nll_fp32"] = unbound_sum
    unbound["nll_trace"]["canonical_perplexity"] = unbound_ppl
    unbound["nll_trace"]["trace_minus_canonical_summed_nll_fp32"] = (
        result["trace_math_fsum_summed_nll_fp32"] - unbound_sum
    )
    with pytest.raises(ValueError, match="not bound"):
        evidence._verify_nll_trace_bytes(unbound, raw, label="unbound")


def test_fault_retry_receipt_is_build_source_and_raw_log_bound() -> None:
    receipt_path = ROOT / "benchmarks/phase4_attention_fault_retry_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["status"] == "PASS_HARDWARE"
    assert receipt["git_head_at_build"] == "e32a2a5f3caae18e74889fec68ada29f869eabca"

    local_build = receipt["local_build"]
    current_sources = {
        "probe_source_sha256": ROOT / "device/tq_decode_attention_htp_fault_probe.cpp",
    }
    for key, path in current_sources.items():
        assert local_build[key] == hashlib.sha256(path.read_bytes()).hexdigest()

    # Script/test paths were deliberately migrated after this hardware run.
    # Keep the receipt immutable and prove the old source identity is no longer
    # being presented as current-source evidence.
    migrated_sources = {
        "adapter_source_sha256": ROOT / "device/tq_decode_attention_htp.cpp",
        "script_sha256": ROOT / "scripts/validation/attention_fault_retry.sh",
        "test_source_sha256": ROOT / "tests/test_phase4_attention_fault_retry.py",
    }
    for key, path in migrated_sources.items():
        assert len(local_build[key]) == 64
        assert local_build[key] != hashlib.sha256(path.read_bytes()).hexdigest()

    # The Phase-4 probe is historical build evidence.  Phase 5 adds a new
    # resident-decoder path to the shared full-model translation unit, so the
    # current file SHA is expected to move without rewriting the already-run
    # Phase-4 receipt.  Keep the exact source/object identities that produced
    # the fault-probe binary instead of pretending that it was rebuilt.
    assert local_build["phase2_reference_source_sha256"] == (
        "72d8309129cab747e0db4e63acb845a9d621db0f197d6be56a065a58d8d1284e"
    )
    assert local_build["phase2_reference_object_sha256"] == (
        "ad393343a6a2fd776cc07240ac24503d8fd0dd1938d913898b575b0de20cb3d1"
    )

    hardware = receipt["hardware_execution"]
    committed = receipt["evidence"]
    for encoding, hardware_key, log_key, hash_key in (
        (
            "fp16",
            "fp16",
            "committed_fp16_log",
            "committed_fp16_log_sha256",
        ),
        (
            "tq4",
            "tq4_lm_wht",
            "committed_tq4_log",
            "committed_tq4_log_sha256",
        ),
    ):
        log_path = ROOT / committed[log_key]
        raw = log_path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == committed[hash_key]
        log = raw.decode()
        assert "EXIT=0" in log
        mid = _one_key_value_marker(log, "ATTENTION_MID_EXECUTE")
        retry = _one_key_value_marker(log, "ATTENTION_RETRY")
        summary = _one_key_value_marker(log, "ATTENTION_FAULT_RETRY_SUMMARY")
        measured = hardware[hardware_key]
        assert mid == {
            "encoding": encoding,
            "fail_after": "2",
            "warm_rc": "0",
            "failed_rc": str(measured["failed_status"]),
            "executes_before_failure": str(
                measured["successful_executes_at_failure"]
            ),
            "app_context_unchanged": "1",
            "metrics_unchanged": "1",
            "kv_allocation_unchanged": "1",
            "downstream_delta": "0",
            "commit_delta": "0",
            "cpu_fallback_delta": "0",
            "warm_session_delta": "0",
            "failure_session_delta": "0",
            "warm_persistent_registration_delta": "0",
            "failure_persistent_registration_delta": "0",
        }
        assert retry["encoding"] == encoding
        assert int(retry["retry_rc"]) == measured["retry_status"]
        assert float(retry["rel_rms"]) == measured["retry_relative_rms_vs_cpu"]
        assert float(retry["cosine"]) == measured["retry_cosine_vs_cpu"]
        assert float(retry["max_abs"]) == measured["retry_max_abs_vs_cpu"]
        assert int(retry["calls"]) == measured["final_calls"]
        assert int(retry["executes"]) == measured["final_graph_executes"]
        assert int(retry["output_copies"]) == measured["final_output_copies"]
        assert int(retry["rejected"]) == measured["final_rejected_calls"]
        assert retry["kv_allocation_unchanged"] == "1"
        assert retry["retry_session_delta"] == "0"
        assert retry["retry_persistent_registration_delta"] == "0"
        assert measured["application_context_unchanged"] is True
        assert measured["metrics_unchanged"] is True
        assert measured["kv_allocation_unchanged"] is True
        assert measured["downstream_delta"] == 0
        assert measured["commit_delta"] == 0
        assert measured["cpu_fallback_delta"] == 0
        assert measured["warm_session_delta"] == 0
        assert measured["failure_session_delta"] == 0
        assert measured["warm_persistent_registration_delta"] == 0
        assert measured["failure_persistent_registration_delta"] == 0
        assert measured["retry_session_delta"] == 0
        assert measured["retry_persistent_registration_delta"] == 0
        assert measured["verdict"] == "PASS"
        assert summary == {
            "encoding": encoding,
            "hook_active": "1",
            "error_marker": "1",
            "post_execute_fail_closed": "1",
            "same_session_retry": "1",
            "cpu_reference_match": "1",
            "cpu_fallback_calls": "0",
            "kv_output_staging": "0",
            "plane_reregistrations": "0",
            "session_recreations": "0",
            "persistent_registration_delta": "0",
            "same_prepared_graph_reused": "1",
            "pass": "1",
        }
    assert hardware["shared_invariants"] == {
        "error_marker_present": True,
        "same_session_retry": True,
        "cpu_fallback_calls": 0,
        "kv_output_staging_copies": 0,
        "plane_reregistrations": 0,
        "session_recreations_after_reset": 0,
        "persistent_registration_delta_after_reset": 0,
        "same_prepared_graph_reused": True,
    }


def test_capture_is_lossless_fail_closed_and_does_not_copy_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evidence, "ROOT", tmp_path)
    manifest_path = tmp_path / "run/manifest.json"
    _write_json(manifest_path, _canonical_manifest())
    stage = tmp_path / "stage"
    build_receipt = stage / "kv_attention/attention_build_receipt.json"
    stage_provenance = stage / "stage_provenance.json"
    plan = stage / "full_model.plan"
    _write_json(build_receipt, {"schema_version": 1, "profile_instrumented": False})
    _write_json(stage_provenance, {"schema_version": 1, "files": {}})
    plan.write_text("model.num_layers=36\n")

    receipt_documents: dict[str, dict[str, object]] = {}
    raw_paths: dict[str, Path] = {}
    for prefix, policy in (("fp16", "fp16"), ("tq4", "tq4-lm-wht")):
        recurrence_plus_backend: dict[str, object] = {
            "comparison": "same_policy_cpu_vs_htp_end_to_end_propagation",
            "gate_profile": "chunk-ppl",
            "enforcement": "diagnostic",
            "deployment": {
                "kv_policy": policy,
                "kv_append_backend": "htp",
                "kv_store": "rpcmem",
                "kv_capacity": "active",
                "reference_attention_backend": "cpu",
                "reference_attention_algorithm": "two-pass",
                "candidate_attention_backend": "htp",
                "candidate_attention_algorithm": "packed-online",
            },
            "summary": {
                "worst_relative_rms": 0.02 if prefix == "fp16" else 1.6,
                "worst_cosine": 0.9998 if prefix == "fp16" else 0.33,
                "worst_normalized_max_abs": 0.008 if prefix == "fp16" else 0.44,
                "argmax_rate": 0.999 if prefix == "fp16" else 0.95,
                "passed": prefix == "fp16",
            },
            "thresholds": {
                "max_relative_rms": 0.03,
                "min_cosine": 0.9995,
                "min_argmax_rate": 0.99,
                "max_absolute_error": None,
                "max_normalized_absolute_error": 0.04,
                "require_cache_byte_exact": False,
            },
            "tensors": {
                f"chunk_{index:03d}_logits.f32": {} for index in range(8)
            },
            "evidence": {
                "manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)}
            },
        }
        backend_only: dict[str, object] = {
            "comparison": "same_policy_cpu_vs_htp_end_to_end_propagation",
            "gate_profile": "chunk-ppl",
            "enforcement": "gate",
            "deployment": {
                "kv_policy": policy,
                "kv_append_backend": "htp",
                "kv_store": "rpcmem",
                "kv_capacity": "active",
                "reference_attention_backend": "cpu",
                "reference_attention_algorithm": "packed-online",
                "candidate_attention_backend": "htp",
                "candidate_attention_algorithm": "packed-online",
            },
            "summary": {
                "worst_relative_rms": 0.01 if prefix == "fp16" else 0.015,
                "worst_cosine": 0.9999 if prefix == "fp16" else 0.9998,
                "worst_normalized_max_abs": 0.004 if prefix == "fp16" else 0.006,
                "argmax_rate": 1.0 if prefix == "fp16" else 0.999,
                "passed": True,
            },
            "thresholds": {
                "max_relative_rms": 0.03,
                "min_cosine": 0.9995,
                "min_argmax_rate": 0.99,
                "max_absolute_error": None,
                "max_normalized_absolute_error": 0.04,
                "require_cache_byte_exact": False,
            },
            "tensors": {
                f"chunk_{index:03d}_logits.f32": {} for index in range(8)
            },
            "evidence": {
                "manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)}
            },
        }
        receipt_documents[
            f"{prefix}_recurrence_plus_backend_comparison"
        ] = recurrence_plus_backend
        receipt_documents[f"{prefix}_backend_only_comparison"] = backend_only
        arms = (
            ("cpu", "cpu", "two-pass"),
            ("cpu_packed_online", "cpu", "packed-online"),
            ("htp", "htp", "packed-online"),
        )
        for role_backend, backend, cpu_algorithm in arms:
            pid = 5100 + len(raw_paths)
            log = tmp_path / f"run/{prefix}-{role_backend}.log"
            marker_lines, numerics, shadow = _numerics_and_shadow(
                backend,
                pid,
                cpu_algorithm=cpu_algorithm,
            )
            log.write_text(
                f"FULL_MODEL_PID pid={pid}\n"
                f"{_append_line(policy, backend, pid)}\n"
                f"{_attention_line(policy, backend, pid)}\n{marker_lines}\n"
            )
            logits = [
                {
                    "path": f"immutable://{prefix}/{role_backend}/chunk_{index:03d}_logits.f32",
                    "bytes": 77791232,
                    "sha256": f"{index + (1 if role_backend == 'htp' else 9):064x}",
                    "shape": [128, 151936],
                    "scored_rows": 127 if index == 7 else 128,
                }
                for index in range(8)
            ]
            metrics = tmp_path / f"run/{prefix}-{role_backend}.metrics.json"
            metric_document: dict[str, object] = {
                "device": {"product_model": "SM-S948N", "soc_model": "SM8850"},
                "kv_mode": policy,
                "kv_store": "rpcmem",
                "kv_capacity": "active",
                "kv_append_backend": _append_summary(policy, backend),
                "device_execution": {
                    "pid": pid,
                    "kv_commits": 288,
                    "host_fallback": False,
                },
                "attention_numerics": numerics,
                "attention_shadow": shadow,
                "outputs": {
                    f"chunk_{index:03d}": {
                        "path": f"chunk_{index:03d}_logits.f32",
                        "bytes": descriptor["bytes"],
                        "elements": 128 * 151936,
                        "finite": True,
                        "sha256": descriptor["sha256"],
                    }
                    for index, descriptor in enumerate(logits)
                },
                "provenance": {
                    "manifest_file_sha256": _sha(manifest_path),
                    "manifest_canonical_sha256": evidence.sha256_bytes(
                        evidence.canonical_json(_canonical_manifest())
                    ),
                    "stage_provenance_sha256": _sha(stage_provenance),
                    "stage_provenance": json.loads(stage_provenance.read_text()),
                },
            }
            metric_document["attention_backend"] = (
                phase4._parse_canonical_4b_attention_summary(
                    log.read_text(),
                    _canonical_manifest(),
                    metric_document,
                    expected_backend=backend,
                    expected_cpu_algorithm=cpu_algorithm,
                )
            )
            _write_json(metrics, metric_document)
            raw_paths[f"{prefix}_{role_backend}_runner_log"] = log
            raw_paths[f"{prefix}_{role_backend}_metrics"] = metrics
            desired_ppl = (
                9.965
                if role_backend == "cpu_packed_online" and prefix == "fp16"
                else 10.94
                if role_backend == "cpu_packed_online"
                else 9.96 if prefix == "fp16" and backend == "cpu"
                else 9.97 if prefix == "fp16"
                else 10.93 if backend == "cpu"
                else 11.91
            )
            nll_value = struct.unpack("<f", struct.pack("<f", math.log(desired_ppl)))[0]
            nll_raw = struct.pack("<f", nll_value) * evidence.NLL_TRACE_TARGETS
            trace_sum = math.fsum(
                nll_value for _ in range(evidence.NLL_TRACE_TARGETS)
            )
            full_chunk_sum = struct.unpack(
                "<f", struct.pack("<f", nll_value * 128)
            )[0]
            tail_chunk_sum = struct.unpack(
                "<f", struct.pack("<f", nll_value * 127)
            )[0]
            chunk_sums = [full_chunk_sum] * 7 + [tail_chunk_sum]
            summed_nll = 0.0
            for chunk_sum in chunk_sums:
                summed_nll += chunk_sum
            canonical_ppl = math.exp(summed_nll / 1023)
            trace_ppl = math.exp(trace_sum / 1023)
            trace_path = tmp_path / f"run/{prefix}-{role_backend}.nll.f32"
            trace_path.write_bytes(nll_raw)
            arm = {"cpu": "A", "cpu_packed_online": "B", "htp": "C"}[
                role_backend
            ]
            ppl = {
                "execution_environment": "S26",
                "policy": policy,
                "kv_append_backend": "htp",
                "kv_store": "rpcmem",
                "attention_backend": backend,
                "cpu_attention_algorithm": cpu_algorithm,
                "phase4_abc_arm": arm,
                "attention_shadow_reference": (
                    "packed-online" if backend == "htp" else "two-pass"
                ),
                "attention_shadow_sequences": (
                    list(range(128, 1025, 128)) if backend == "htp" else []
                ),
                "evaluation": {
                    "input_tokens": 1024,
                    "target_count": 1023,
                    "chunk_size": 128,
                    "chunk_count": 8,
                    "scored_rows": [128] * 7 + [127],
                    "input_ids": {
                        "file_sha256": "6" * 64,
                        "token_ids_sha256": "7" * 64,
                    },
                },
                "result": {
                    "perplexity": canonical_ppl,
                    "summed_nll_fp32": summed_nll,
                    "target_count": 1023,
                    "scored_rows": [128] * 7 + [127],
                    "canonical_chunk_summed_nll_fp32": chunk_sums,
                    "canonical_nll_summation": evidence.CANONICAL_NLL_SUMMATION,
                },
                "nll_trace": {
                    "schema_version": 1,
                    "path": str(trace_path),
                    "format": evidence.NLL_TRACE_FORMAT,
                    "bytes": len(nll_raw),
                    "sha256": hashlib.sha256(nll_raw).hexdigest(),
                    "shape": [1023],
                    "target_count": 1023,
                    "target_token_indices": {
                        "start_inclusive": 1,
                        "stop_exclusive": 1024,
                        "step": 1,
                    },
                    "chunk_size": 128,
                    "chunk_count": 8,
                    "scored_rows": [128] * 7 + [127],
                    "input_ids_file_sha256": "6" * 64,
                    "token_ids_sha256": "7" * 64,
                    "summation": evidence.NLL_TRACE_SUMMATION,
                    "role": "target_level_audit_not_authoritative_reduction",
                    "canonical_chunk_summed_nll_fp32": chunk_sums,
                    "canonical_nll_summation": evidence.CANONICAL_NLL_SUMMATION,
                    "canonical_summed_nll_fp32": summed_nll,
                    "canonical_perplexity": canonical_ppl,
                    "trace_math_fsum_summed_nll_fp32": trace_sum,
                    "trace_math_fsum_perplexity": trace_ppl,
                    "trace_minus_canonical_summed_nll_fp32": trace_sum - summed_nll,
                },
                "provenance": {
                    "device_identity": metric_document["device"],
                    "attention_numerics": numerics,
                    "attention_shadow": shadow,
                    "attention_backend_summary": metric_document[
                        "attention_backend"
                    ],
                    "run_metrics": {"path": str(metrics), "sha256": _sha(metrics)},
                    "runner_log": {"path": str(log), "sha256": _sha(log)},
                },
                "logits": logits,
            }
            receipt_key = (
                f"{prefix}_cpu_packed_online_attention_ppl"
                if role_backend == "cpu_packed_online"
                else f"{prefix}_{backend}_attention_ppl"
            )
            receipt_documents[receipt_key] = ppl
            comparison_bindings: tuple[tuple[dict[str, object], str], ...]
            if role_backend == "cpu":
                comparison_bindings = ((recurrence_plus_backend, "reference"),)
            elif role_backend == "cpu_packed_online":
                comparison_bindings = ((backend_only, "reference"),)
            else:
                comparison_bindings = (
                    (recurrence_plus_backend, "candidate"),
                    (backend_only, "candidate"),
                )
            for comparison, label in comparison_bindings:
                comparison["evidence"].update(
                    {
                        f"{label}_metrics": {"sha256": _sha(metrics)},
                        f"{label}_runner_log": {"sha256": _sha(log)},
                    }
                )

    receipts_dir = tmp_path / "benchmarks"
    qwen4b: dict[str, object] = {
        "attention_build_receipt_sha256": _sha(build_receipt),
        "stage_provenance_sha256": _sha(stage_provenance),
        "full_model_plan_sha256": _sha(plan),
    }
    for key, document in receipt_documents.items():
        path = receipts_dir / f"{key}.json"
        _write_json(path, document)
        qwen4b[key] = {"path": str(path), "sha256": _sha(path)}
    authoritative: dict[str, object] = {"evidence": {"qwen3_4b": qwen4b}}
    bound = evidence._bound_receipts(authoritative, include_abc=True)
    for path, value in evidence.derive_summary_fields(authoritative, bound).items():
        _set_deep(authoritative, path, value)
    assert len(evidence.derive_summary_fields(authoritative, bound)) == 53
    assert (
        authoritative["results"]["fp16"]["cpu_packed_online_attention"][
            "perplexity"
        ]
        == pytest.approx(9.965, rel=1.0e-6)
    )
    assert authoritative["results"]["tq4_lm_wht"]["correctness"] == {
        "worst_relative_rms": 0.015,
        "minimum_cosine": 0.9998,
        "worst_normalized_max_abs": 0.006,
        "argmax_rate": 0.999,
        "passed": True,
    }
    assert authoritative["results"]["tq4_lm_wht"][
        "recurrence_plus_backend_diagnostic"
    ] == {
        "worst_relative_rms": 1.6,
        "minimum_cosine": 0.33,
        "worst_normalized_max_abs": 0.44,
        "argmax_rate": 0.95,
        "passed": False,
    }
    authoritative_path = receipts_dir / "authoritative.json"
    _write_json(authoritative_path, authoritative)

    output_dir = tmp_path / "benchmarks/evidence/positive"
    output_manifest = receipts_dir / "positive-evidence.json"
    evidence.capture(
        argparse.Namespace(
            authoritative=authoritative_path,
            stage_dir=stage,
            output_dir=output_dir,
            manifest_output=output_manifest,
        )
    )
    captured = json.loads(output_manifest.read_text())
    assert len(captured["archives"]) == 22
    assert not any(output_dir.rglob("*.f32"))
    assert len(captured["logits"]) == 6
    assert len(captured["capture_contract"]["summary_fields_rederived"]) == 53
    for source_trace in (tmp_path / "run").glob("*.nll.f32"):
        source_trace.unlink()
    evidence.verify_bundle(authoritative, captured)

    forged_trace_result = copy.deepcopy(captured)
    forged_trace_result["nll_trace_results"]["tq4_htp"][
        "canonical_perplexity"
    ] += 1.0
    with pytest.raises(ValueError, match="durable NLL trace result differs"):
        evidence.verify_bundle(authoritative, forged_trace_result)

    archive = next(output_dir.glob("*.gz"))
    archive.write_bytes(archive.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="stored archive changed"):
        evidence.verify_bundle(authoritative, captured)
