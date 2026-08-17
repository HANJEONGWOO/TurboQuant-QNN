#!/usr/bin/env python3
"""Capture and independently verify durable Phase-4 positive evidence.

Raw runner logs, metrics, and build/stage receipts are stored losslessly as
deterministic gzip members.  Multi-hundred-MiB logits remain outside git; their
size and SHA-256 inventory is retained and cross-checked against the PPL and
comparison receipts.  A compact 1,023-element FP32 NLL trace is retained for
each A/B/C arm so every reported PPL remains independently reproducible after
the large logits are deleted.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any

from turboquant_qnn.phase2.full_model import canonical_json

try:
    from scripts.phase4_full_model import _parse_canonical_4b_attention_summary
except ModuleNotFoundError:  # direct ``python scripts/phase4_evidence.py`` execution
    from phase4_full_model import _parse_canonical_4b_attention_summary


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUTHORITATIVE = ROOT / "benchmarks/qwen3-4b-phase4-htp-attention.json"
NLL_TRACE_TARGETS = 1023
NLL_TRACE_BYTES = NLL_TRACE_TARGETS * 4
NLL_TRACE_FORMAT = "FLOAT32_LE"
NLL_TRACE_SUMMATION = "math.fsum(decoded FLOAT32_LE values in target order)"
CANONICAL_NLL_SUMMATION = (
    "Python binary64 left-to-right addition of schedule-ordered PyTorch "
    "FP32 reduction=sum chunk values"
)

RECEIPT_KEYS = (
    "fp16_cpu_attention_ppl",
    "fp16_recurrence_plus_backend_comparison",
    "fp16_htp_attention_ppl",
    "tq4_cpu_attention_ppl",
    "tq4_recurrence_plus_backend_comparison",
    "tq4_htp_attention_ppl",
)
ABC_RECEIPT_KEYS = (
    "fp16_cpu_packed_online_attention_ppl",
    "tq4_cpu_packed_online_attention_ppl",
    "fp16_backend_only_comparison",
    "tq4_backend_only_comparison",
)

# These 16 values per policy are the authoritative backend-only quantitative
# summary.  A two-pass CPU Attention and C HTP Attention do not use the same
# recurrence, so implementation correctness must come from B packed-online CPU
# versus C packed-online HTP.  Every value is reproduced from subordinate
# receipts rather than copied by hand.
SUMMARY_FIELD_PATHS = tuple(
    f"results.{policy}.{suffix}"
    for policy in ("fp16", "tq4_lm_wht")
    for suffix in (
        "cpu_attention.perplexity",
        "cpu_attention.summed_nll_fp32",
        "htp_attention.perplexity",
        "htp_attention.summed_nll_fp32",
        "htp_attention.relative_ppl_change_vs_cpu_packed_online_percent",
        "htp_attention.persistent_attention_registrations",
        "correctness.worst_relative_rms",
        "correctness.minimum_cosine",
        "correctness.worst_normalized_max_abs",
        "correctness.argmax_rate",
        "correctness.passed",
        "same_invocation_shadow.calls",
        "same_invocation_shadow.worst_relative_rms",
        "same_invocation_shadow.minimum_cosine",
        "same_invocation_shadow.worst_normalized_max_abs",
        "same_invocation_shadow.passed",
    )
)
assert len(SUMMARY_FIELD_PATHS) == 32
# The A/B recurrence change and A/C recurrence-plus-backend propagation are
# diagnostics.  They remain receipt-bound, but neither can override the B/C
# implementation-correctness verdict above.
ABC_DIAGNOSTIC_FIELD_PATHS = tuple(
    f"results.{policy}.{suffix}"
    for policy in ("fp16", "tq4_lm_wht")
    for suffix in (
        "cpu_packed_online_attention.perplexity",
        "cpu_packed_online_attention.summed_nll_fp32",
        "cpu_packed_online_attention.relative_ppl_change_vs_cpu_two_pass_percent",
        "htp_attention.relative_ppl_change_vs_cpu_two_pass_percent",
        "recurrence_plus_backend_diagnostic.worst_relative_rms",
        "recurrence_plus_backend_diagnostic.minimum_cosine",
        "recurrence_plus_backend_diagnostic.worst_normalized_max_abs",
        "recurrence_plus_backend_diagnostic.argmax_rate",
        "recurrence_plus_backend_diagnostic.passed",
    )
)
assert len(ABC_DIAGNOSTIC_FIELD_PATHS) == 18
QUANTIZATION_QUALITY_FIELD_PATHS = (
    "results.quantization_quality.cpu_two_pass_tq4_ppl_increase_vs_fp16_percent",
    "results.quantization_quality.cpu_packed_online_tq4_ppl_increase_vs_fp16_percent",
    "results.quantization_quality.htp_packed_online_tq4_ppl_increase_vs_fp16_percent",
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def resolve_repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def require_file(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular non-symlink file: {path}")
    return path


def deep_get(document: dict[str, Any], dotted: str) -> Any:
    value: Any = document
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"receipt is missing {dotted}")
        value = value[key]
    return value


def _verify_nll_trace_bytes(
    ppl: dict[str, Any], raw: bytes, *, label: str
) -> dict[str, float]:
    """Rebuild canonical PPL and independently audit a receipt-bound trace."""

    descriptor = ppl.get("nll_trace")
    evaluation = ppl.get("evaluation")
    result = ppl.get("result")
    if (
        not isinstance(descriptor, dict)
        or not isinstance(evaluation, dict)
        or not isinstance(result, dict)
    ):
        raise ValueError(f"{label} PPL receipt has no complete NLL trace contract")
    input_ids = evaluation.get("input_ids")
    expected_rows = [128] * 7 + [127]
    expected_descriptor = {
        "schema_version": 1,
        "format": NLL_TRACE_FORMAT,
        "bytes": NLL_TRACE_BYTES,
        "sha256": sha256_bytes(raw),
        "shape": [NLL_TRACE_TARGETS],
        "target_count": NLL_TRACE_TARGETS,
        "target_token_indices": {
            "start_inclusive": 1,
            "stop_exclusive": 1024,
            "step": 1,
        },
        "chunk_size": 128,
        "chunk_count": 8,
        "scored_rows": expected_rows,
        "summation": NLL_TRACE_SUMMATION,
        "role": "target_level_audit_not_authoritative_reduction",
        "canonical_nll_summation": CANONICAL_NLL_SUMMATION,
    }
    mismatched = {
        key: (descriptor.get(key), expected)
        for key, expected in expected_descriptor.items()
        if descriptor.get(key) != expected
    }
    if not isinstance(descriptor.get("path"), str) or not descriptor.get("path"):
        mismatched["path"] = (descriptor.get("path"), "non-empty source path")
    if (
        not isinstance(input_ids, dict)
        or descriptor.get("input_ids_file_sha256") != input_ids.get("file_sha256")
        or descriptor.get("token_ids_sha256") != input_ids.get("token_ids_sha256")
        or evaluation.get("input_tokens") != 1024
        or evaluation.get("target_count") != NLL_TRACE_TARGETS
        or evaluation.get("chunk_size") != 128
        or evaluation.get("chunk_count") != 8
        or evaluation.get("scored_rows") != expected_rows
        or result.get("target_count") != NLL_TRACE_TARGETS
        or result.get("scored_rows") != expected_rows
        or result.get("canonical_nll_summation") != CANONICAL_NLL_SUMMATION
    ):
        mismatched["token_schedule"] = ("receipt", "canonical 1,024/1,023 schedule")
    if len(raw) != NLL_TRACE_BYTES:
        mismatched["raw_bytes"] = (len(raw), NLL_TRACE_BYTES)
    if mismatched:
        raise ValueError(f"{label} NLL trace contract differs: {mismatched}")
    values = struct.unpack(f"<{NLL_TRACE_TARGETS}f", raw)
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError(f"{label} NLL trace contains an invalid value")
    chunk_sums = result.get("canonical_chunk_summed_nll_fp32")
    if (
        not isinstance(chunk_sums, list)
        or len(chunk_sums) != 8
        or any(
            not isinstance(value, float)
            or not math.isfinite(value)
            or value < 0.0
            for value in chunk_sums
        )
        or descriptor.get("canonical_chunk_summed_nll_fp32") != chunk_sums
    ):
        raise ValueError(f"{label} canonical chunk NLL inventory differs")
    canonical_sum = 0.0
    for value in chunk_sums:
        canonical_sum += value
    canonical_ppl = math.exp(canonical_sum / NLL_TRACE_TARGETS)
    if (
        result.get("summed_nll_fp32") != canonical_sum
        or result.get("perplexity") != canonical_ppl
        or descriptor.get("canonical_summed_nll_fp32") != canonical_sum
        or descriptor.get("canonical_perplexity") != canonical_ppl
    ):
        raise ValueError(
            f"{label} canonical PPL does not recompute from its 8 chunk sums: "
            f"sum={canonical_sum} ppl={canonical_ppl}"
        )
    # ``reduction=sum`` and ``reduction=none`` can differ by a few FP32
    # reduction-rounding ulps, so the trace cannot reproduce each canonical
    # chunk bit-for-bit.  It must nevertheless bind the same losses.  A small,
    # scale-aware ceiling prevents arbitrary stored chunk sums (and therefore an
    # arbitrary durable PPL) from passing merely because the receipt updates its
    # own aggregate/delta fields consistently.
    trace_offset = 0
    for index, (rows, canonical_chunk_sum) in enumerate(
        zip(expected_rows, chunk_sums, strict=True)
    ):
        trace_chunk_sum = math.fsum(
            float(value) for value in values[trace_offset : trace_offset + rows]
        )
        # Existing S26 A/B/C receipts differ by only a few 1e-5 per chunk.
        # Leave headroom for FP32 reduction order, but cap the resulting PPL
        # ambiguity to a negligible level instead of accepting a materially
        # shifted self-consistent rewrite of the canonical reductions.
        tolerance = max(1.0e-3, abs(trace_chunk_sum) * 2.0e-7)
        if abs(trace_chunk_sum - canonical_chunk_sum) > tolerance:
            raise ValueError(
                f"{label} canonical chunk {index} NLL is not bound to its "
                "target-level trace"
            )
        trace_offset += rows
    if trace_offset != NLL_TRACE_TARGETS:
        raise AssertionError("canonical NLL trace segmentation is incomplete")
    trace_sum = math.fsum(float(value) for value in values)
    trace_ppl = math.exp(trace_sum / NLL_TRACE_TARGETS)
    trace_delta = trace_sum - canonical_sum
    if (
        descriptor.get("trace_math_fsum_summed_nll_fp32") != trace_sum
        or descriptor.get("trace_math_fsum_perplexity") != trace_ppl
        or descriptor.get("trace_minus_canonical_summed_nll_fp32") != trace_delta
    ):
        raise ValueError(
            f"{label} target-level trace diagnostics do not recompute: "
            f"sum={trace_sum} ppl={trace_ppl} delta={trace_delta}"
        )
    return {
        "canonical_summed_nll_fp32": canonical_sum,
        "canonical_perplexity": canonical_ppl,
        "trace_math_fsum_summed_nll_fp32": trace_sum,
        "trace_math_fsum_perplexity": trace_ppl,
        "trace_minus_canonical_summed_nll_fp32": trace_delta,
    }


def _bound_receipts(
    authoritative: dict[str, Any],
    *,
    verify_hashes: bool = True,
    include_abc: bool = True,
) -> dict[str, tuple[Path, dict[str, Any]]]:
    evidence = deep_get(authoritative, "evidence.qwen3_4b")
    if not isinstance(evidence, dict):
        raise ValueError("authoritative qwen3_4b evidence must be an object")
    result: dict[str, tuple[Path, dict[str, Any]]] = {}
    keys = RECEIPT_KEYS + (ABC_RECEIPT_KEYS if include_abc else ())
    for key in keys:
        descriptor = evidence.get(key)
        if not isinstance(descriptor, dict):
            raise ValueError(f"authoritative receipt does not bind {key}")
        path_value = descriptor.get("path")
        if not isinstance(path_value, str):
            raise ValueError(f"authoritative {key} path is invalid")
        path = require_file(resolve_repo_path(path_value), key)
        if verify_hashes and descriptor.get("sha256") != sha256(path):
            raise ValueError(f"authoritative {key} SHA-256 differs")
        result[key] = (path, load_json(path))
    return result


def _require_comparison_contract(
    comparison: dict[str, Any],
    *,
    policy: str,
    reference_algorithm: str,
    enforcement: str,
) -> None:
    deployment = deep_get(comparison, "deployment")
    thresholds = comparison.get("thresholds")
    tensors = comparison.get("tensors")
    expected = {
        "kv_policy": policy,
        "kv_append_backend": "htp",
        "kv_store": "rpcmem",
        "kv_capacity": "active",
        "reference_attention_backend": "cpu",
        "reference_attention_algorithm": reference_algorithm,
        "candidate_attention_backend": "htp",
        "candidate_attention_algorithm": "packed-online",
    }
    expected_thresholds = {
        "max_relative_rms": 0.03,
        "min_cosine": 0.9995,
        "min_argmax_rate": 0.99,
        "max_absolute_error": None,
        "max_normalized_absolute_error": 0.04,
        "require_cache_byte_exact": False,
    }
    expected_tensors = {f"chunk_{index:03d}_logits.f32" for index in range(8)}
    if (
        not isinstance(deployment, dict)
        or any(deployment.get(key) != value for key, value in expected.items())
        or thresholds != expected_thresholds
        or not isinstance(tensors, dict)
        or set(tensors) != expected_tensors
        or comparison.get("comparison")
        != "same_policy_cpu_vs_htp_end_to_end_propagation"
        or comparison.get("gate_profile") != "chunk-ppl"
        or comparison.get("enforcement") != enforcement
    ):
        raise ValueError(
            "Phase-4 comparator does not prove its assigned A/C or B/C role, "
            "fixed thresholds, and 8-logit inventory: "
            f"policy={policy} reference_algorithm={reference_algorithm} "
            f"enforcement={enforcement}"
        )


def derive_summary_fields(
    authoritative: dict[str, Any],
    receipts: dict[str, tuple[Path, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    receipts = receipts or _bound_receipts(authoritative, include_abc=True)
    derived: dict[str, Any] = {}
    for policy, prefix in (("fp16", "fp16"), ("tq4_lm_wht", "tq4")):
        cpu = receipts[f"{prefix}_cpu_attention_ppl"][1]
        cpu_online = receipts[f"{prefix}_cpu_packed_online_attention_ppl"][1]
        htp = receipts[f"{prefix}_htp_attention_ppl"][1]
        recurrence_plus_backend = receipts[
            f"{prefix}_recurrence_plus_backend_comparison"
        ][1]
        backend_only = receipts[f"{prefix}_backend_only_comparison"][1]
        _require_comparison_contract(
            recurrence_plus_backend,
            policy="fp16" if policy == "fp16" else "tq4-lm-wht",
            reference_algorithm="two-pass",
            enforcement="diagnostic",
        )
        _require_comparison_contract(
            backend_only,
            policy="fp16" if policy == "fp16" else "tq4-lm-wht",
            reference_algorithm="packed-online",
            enforcement="gate",
        )
        cpu_ppl = float(deep_get(cpu, "result.perplexity"))
        cpu_online_ppl = float(deep_get(cpu_online, "result.perplexity"))
        htp_ppl = float(deep_get(htp, "result.perplexity"))
        shadow = deep_get(htp, "provenance.attention_shadow")
        if not isinstance(shadow, dict):
            raise ValueError("canonical HTP PPL receipt has no attention shadow")
        shadow_coverage = shadow.get("coverage")
        expected_sequences = list(range(128, 1025, 128))
        shadow_passed = (
            shadow.get("calls") == 288
            and shadow.get("max_relative_rms_gate") == 2.0e-4
            and shadow.get("min_cosine_gate") == 0.999999
            and shadow.get("max_normalized_max_abs_gate") == 5.0e-5
            and isinstance(shadow_coverage, dict)
            and shadow_coverage.get("reference_algorithm") == "packed-online"
            and shadow_coverage.get("requested_sequences") == expected_sequences
            and shadow_coverage.get("matched_sequences") == expected_sequences
            and shadow_coverage.get("expected_calls") == 288
            and shadow_coverage.get("actual_calls") == 288
            and float(shadow.get("worst_relative_rms", math.inf))
            <= float(shadow.get("max_relative_rms_gate", -math.inf))
            and float(shadow.get("minimum_cosine", -math.inf))
            >= float(shadow.get("min_cosine_gate", math.inf))
            and float(shadow.get("worst_normalized_max_abs", math.inf))
            <= float(shadow.get("max_normalized_max_abs_gate", -math.inf))
        )
        values = {
            "cpu_attention.perplexity": cpu_ppl,
            "cpu_attention.summed_nll_fp32": deep_get(
                cpu, "result.summed_nll_fp32"
            ),
            "htp_attention.perplexity": htp_ppl,
            "htp_attention.summed_nll_fp32": deep_get(
                htp, "result.summed_nll_fp32"
            ),
            "htp_attention.relative_ppl_change_vs_cpu_packed_online_percent": (
                htp_ppl / cpu_online_ppl - 1.0
            )
            * 100.0,
            "htp_attention.persistent_attention_registrations": deep_get(
                htp,
                "provenance.attention_backend_summary.adapter_persistent_mem_registrations",
            ),
            "correctness.worst_relative_rms": deep_get(
                backend_only, "summary.worst_relative_rms"
            ),
            "correctness.minimum_cosine": deep_get(
                backend_only, "summary.worst_cosine"
            ),
            "correctness.worst_normalized_max_abs": deep_get(
                backend_only, "summary.worst_normalized_max_abs"
            ),
            "correctness.argmax_rate": deep_get(
                backend_only, "summary.argmax_rate"
            ),
            "correctness.passed": deep_get(backend_only, "summary.passed"),
            "same_invocation_shadow.calls": shadow.get("calls"),
            "same_invocation_shadow.worst_relative_rms": shadow.get(
                "worst_relative_rms"
            ),
            "same_invocation_shadow.minimum_cosine": shadow.get(
                "minimum_cosine"
            ),
            "same_invocation_shadow.worst_normalized_max_abs": shadow.get(
                "worst_normalized_max_abs"
            ),
            "same_invocation_shadow.passed": shadow_passed,
            "cpu_packed_online_attention.perplexity": cpu_online_ppl,
            "cpu_packed_online_attention.summed_nll_fp32": deep_get(
                cpu_online, "result.summed_nll_fp32"
            ),
            "cpu_packed_online_attention.relative_ppl_change_vs_cpu_two_pass_percent": (
                cpu_online_ppl / cpu_ppl - 1.0
            )
            * 100.0,
            "htp_attention.relative_ppl_change_vs_cpu_two_pass_percent": (
                htp_ppl / cpu_ppl - 1.0
            )
            * 100.0,
            "recurrence_plus_backend_diagnostic.worst_relative_rms": deep_get(
                recurrence_plus_backend, "summary.worst_relative_rms"
            ),
            "recurrence_plus_backend_diagnostic.minimum_cosine": deep_get(
                recurrence_plus_backend, "summary.worst_cosine"
            ),
            "recurrence_plus_backend_diagnostic.worst_normalized_max_abs": deep_get(
                recurrence_plus_backend, "summary.worst_normalized_max_abs"
            ),
            "recurrence_plus_backend_diagnostic.argmax_rate": deep_get(
                recurrence_plus_backend, "summary.argmax_rate"
            ),
            "recurrence_plus_backend_diagnostic.passed": deep_get(
                recurrence_plus_backend, "summary.passed"
            ),
        }
        for suffix, value in values.items():
            derived[f"results.{policy}.{suffix}"] = value
    for role, receipt_suffix in (
        ("cpu_two_pass", "cpu_attention_ppl"),
        ("cpu_packed_online", "cpu_packed_online_attention_ppl"),
        ("htp_packed_online", "htp_attention_ppl"),
    ):
        fp16_ppl = float(
            deep_get(receipts[f"fp16_{receipt_suffix}"][1], "result.perplexity")
        )
        tq4_ppl = float(
            deep_get(receipts[f"tq4_{receipt_suffix}"][1], "result.perplexity")
        )
        derived[
            f"results.quantization_quality.{role}_tq4_ppl_increase_vs_fp16_percent"
        ] = (tq4_ppl / fp16_ppl - 1.0) * 100.0
    expected_paths = set(
        SUMMARY_FIELD_PATHS
        + ABC_DIAGNOSTIC_FIELD_PATHS
        + QUANTIZATION_QUALITY_FIELD_PATHS
    )
    if set(derived) != expected_paths:
        raise AssertionError("Phase-4 summary derivation is incomplete")
    return derived


def verify_summary_fields(
    authoritative: dict[str, Any],
    receipts: dict[str, tuple[Path, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    derived = derive_summary_fields(authoritative, receipts)
    mismatched = {
        path: (deep_get(authoritative, path), value)
        for path, value in derived.items()
        if deep_get(authoritative, path) != value
    }
    if mismatched:
        raise ValueError(
            f"authoritative Phase-4 summary is not re-derived: {mismatched}"
        )
    return derived


def _archive_record(source: Path, destination: Path) -> dict[str, Any]:
    raw = require_file(source, destination.name).read_bytes()
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(compressed)
    return {
        "repo_path": str(destination.relative_to(ROOT)),
        "encoding": "gzip",
        "raw_bytes": len(raw),
        "raw_sha256": sha256_bytes(raw),
        "stored_bytes": len(compressed),
        "stored_sha256": sha256_bytes(compressed),
    }


def _source_path(descriptor: dict[str, Any], label: str) -> Path:
    value = descriptor.get("path")
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} path is missing")
    return require_file(Path(value), label)


def _comparison_bindings(
    receipts: dict[str, tuple[Path, dict[str, Any]]],
    prefix: str,
    role_backend: str,
) -> tuple[tuple[dict[str, Any], str], ...]:
    """Return every comparator that must bind an A/B/C arm's raw evidence."""

    recurrence_plus_backend = receipts[
        f"{prefix}_recurrence_plus_backend_comparison"
    ][1]
    backend_only = receipts[f"{prefix}_backend_only_comparison"][1]
    if role_backend == "cpu":
        return ((recurrence_plus_backend, "reference"),)
    if role_backend == "cpu_packed_online":
        return ((backend_only, "reference"),)
    if role_backend == "htp":
        return (
            (recurrence_plus_backend, "candidate"),
            (backend_only, "candidate"),
        )
    raise ValueError(f"unknown Phase-4 A/B/C arm: {role_backend}")


def capture(args: argparse.Namespace) -> None:
    authoritative_path = require_file(args.authoritative.resolve(), "authoritative")
    authoritative = load_json(authoritative_path)
    receipts = _bound_receipts(authoritative, include_abc=True)
    verify_summary_fields(authoritative, receipts)
    output_dir = args.output_dir.resolve()
    manifest_output = args.manifest_output.resolve()
    if output_dir.exists() or manifest_output.exists():
        raise FileExistsError(
            "evidence output already exists; use a new path so a captured baseline "
            "cannot be silently overwritten"
        )
    output_dir.mkdir(parents=True)

    sources: dict[str, Path] = {}
    logits: dict[str, list[dict[str, Any]]] = {}
    nll_trace_results: dict[str, dict[str, float]] = {}
    for policy, prefix in (("fp16", "fp16"), ("tq4-lm-wht", "tq4")):
        arms = (
            ("cpu", "cpu", "two-pass"),
            ("cpu_packed_online", "cpu", "packed-online"),
            ("htp", "htp", "packed-online"),
        )
        for role_backend, backend, _cpu_algorithm in arms:
            receipt_key = (
                f"{prefix}_cpu_packed_online_attention_ppl"
                if role_backend == "cpu_packed_online"
                else f"{prefix}_{backend}_attention_ppl"
            )
            ppl = receipts[receipt_key][1]
            provenance = deep_get(ppl, "provenance")
            if not isinstance(provenance, dict):
                raise ValueError("PPL provenance must be an object")
            metrics_desc = deep_get(provenance, "run_metrics")
            log_desc = deep_get(provenance, "runner_log")
            if not isinstance(metrics_desc, dict) or not isinstance(log_desc, dict):
                raise ValueError("PPL raw evidence descriptors must be objects")
            metrics_path = _source_path(
                metrics_desc, f"{prefix}-{role_backend} metrics"
            )
            log_path = _source_path(log_desc, f"{prefix}-{role_backend} log")
            if (
                metrics_desc.get("sha256") != sha256(metrics_path)
                or log_desc.get("sha256") != sha256(log_path)
            ):
                raise ValueError(
                    f"{prefix}-{role_backend} raw evidence is not receipt-bound"
                )
            for comparison, comparison_label in _comparison_bindings(
                receipts, prefix, role_backend
            ):
                comparison_evidence = deep_get(comparison, "evidence")
                comparison_metrics = deep_get(
                    comparison_evidence, f"{comparison_label}_metrics"
                )
                comparison_log = deep_get(
                    comparison_evidence, f"{comparison_label}_runner_log"
                )
                if (
                    not isinstance(comparison_metrics, dict)
                    or comparison_metrics.get("sha256") != sha256(metrics_path)
                    or not isinstance(comparison_log, dict)
                    or comparison_log.get("sha256") != sha256(log_path)
                ):
                    raise ValueError(
                        f"{prefix}-{role_backend} raw evidence is not bound by "
                        f"the {comparison_label} comparator arm"
                    )
            sources[f"{prefix}_{role_backend}_metrics"] = metrics_path
            sources[f"{prefix}_{role_backend}_runner_log"] = log_path
            trace_desc = ppl.get("nll_trace")
            if not isinstance(trace_desc, dict):
                raise ValueError(f"{prefix}-{role_backend} NLL trace is missing")
            trace_path = _source_path(
                trace_desc, f"{prefix}-{role_backend} NLL trace"
            )
            trace_raw = trace_path.read_bytes()
            trace_result = _verify_nll_trace_bytes(
                ppl, trace_raw, label=f"{prefix}-{role_backend}"
            )
            trace_role = f"{prefix}_{role_backend}"
            sources[f"{trace_role}_nll_trace"] = trace_path
            nll_trace_results[trace_role] = trace_result
            logit_records = ppl.get("logits")
            if not isinstance(logit_records, list) or len(logit_records) != 8:
                raise ValueError(
                    f"{prefix}-{role_backend} PPL logits inventory is incomplete"
                )
            logits[f"{prefix}_{role_backend}"] = logit_records

    fp16_backend_only = receipts["fp16_backend_only_comparison"][1]
    manifest_desc = deep_get(fp16_backend_only, "evidence.manifest")
    if not isinstance(manifest_desc, dict):
        raise ValueError("full comparison manifest descriptor is invalid")
    model_manifest = _source_path(manifest_desc, "model manifest")
    if manifest_desc.get("sha256") != sha256(model_manifest):
        raise ValueError("model manifest changed after comparison")
    for prefix in ("fp16", "tq4"):
        for suffix in (
            "recurrence_plus_backend_comparison",
            "backend_only_comparison",
        ):
            comparison = receipts[f"{prefix}_{suffix}"][1]
            if deep_get(comparison, "evidence.manifest.sha256") != sha256(
                model_manifest
            ):
                raise ValueError(
                    f"model manifest differs from {prefix} {suffix} receipt"
                )
    stage_dir = args.stage_dir.resolve()
    sources.update(
        {
            "model_manifest": model_manifest,
            "attention_build_receipt": require_file(
                stage_dir / "kv_attention/phase4_attention_build_receipt.json",
                "attention build receipt",
            ),
            "stage_provenance": require_file(
                stage_dir / "stage_provenance.json", "stage provenance"
            ),
            "full_model_plan": require_file(
                stage_dir / "full_model.plan", "full-model plan"
            ),
        }
    )
    qwen4b = deep_get(authoritative, "evidence.qwen3_4b")
    for role, key in (
        ("attention_build_receipt", "attention_build_receipt_sha256"),
        ("stage_provenance", "stage_provenance_sha256"),
        ("full_model_plan", "full_model_plan_sha256"),
    ):
        if not isinstance(qwen4b, dict) or qwen4b.get(key) != sha256(sources[role]):
            raise ValueError(f"staged {role} is not bound by the authoritative receipt")

    archives: dict[str, dict[str, Any]] = {}
    for role, source in sorted(sources.items()):
        suffix = ".log.gz" if role.endswith("runner_log") else ".json.gz"
        if role == "full_model_plan":
            suffix = ".plan.gz"
        elif role.endswith("nll_trace"):
            suffix = ".f32.gz"
        archives[role] = _archive_record(source, output_dir / f"{role}{suffix}")
    evidence = {
        "schema_version": 2,
        "scope": "qwen3_4b_phase4_positive_raw_evidence",
        "capture_contract": {
            "raw_evidence": "lossless deterministic gzip; verified after decompression",
            "logits": "not copied; external path, byte count, shape, and SHA-256 only",
            "nll_traces": (
                "six lossless 1,023-target FLOAT32_LE audit traces plus eight "
                "canonical FP32 chunk sums; published PPL is independently "
                "recomputed from the chunk sums without changing scorer semantics"
            ),
            "overwrite": "forbidden",
            "summary_fields_rederived": list(
                SUMMARY_FIELD_PATHS
                + ABC_DIAGNOSTIC_FIELD_PATHS
                + QUANTIZATION_QUALITY_FIELD_PATHS
            ),
        },
        "source_receipts": {
            key: {
                "repo_path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
            }
            for key, (path, _document) in receipts.items()
        },
        "archives": archives,
        "logits": logits,
        "nll_trace_results": nll_trace_results,
    }
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    verify_bundle(authoritative, evidence)
    print(f"captured and verified: {manifest_output}")


def _decode_archive(descriptor: dict[str, Any], role: str) -> bytes:
    path_value = descriptor.get("repo_path")
    if not isinstance(path_value, str):
        raise ValueError(f"archive {role} has no repo path")
    path = require_file(resolve_repo_path(path_value), role)
    stored = path.read_bytes()
    if (
        descriptor.get("encoding") != "gzip"
        or descriptor.get("stored_bytes") != len(stored)
        or descriptor.get("stored_sha256") != sha256_bytes(stored)
    ):
        raise ValueError(f"stored archive changed: {role}")
    try:
        raw = gzip.decompress(stored)
    except gzip.BadGzipFile as error:
        raise ValueError(f"archive is not valid gzip: {role}") from error
    if (
        descriptor.get("raw_bytes") != len(raw)
        or descriptor.get("raw_sha256") != sha256_bytes(raw)
    ):
        raise ValueError(f"raw archive digest differs: {role}")
    return raw


def verify_bundle(authoritative: dict[str, Any], evidence: dict[str, Any]) -> None:
    if (
        evidence.get("schema_version") != 2
        or evidence.get("scope") != "qwen3_4b_phase4_positive_raw_evidence"
    ):
        raise ValueError("unsupported Phase-4 positive evidence schema")
    receipts = _bound_receipts(authoritative, include_abc=True)
    verify_summary_fields(authoritative, receipts)
    source_receipts = evidence.get("source_receipts")
    all_receipt_keys = RECEIPT_KEYS + ABC_RECEIPT_KEYS
    if (
        not isinstance(source_receipts, dict)
        or set(source_receipts) != set(all_receipt_keys)
    ):
        raise ValueError("positive evidence does not bind every A/B/C 4B receipt")
    for key, (path, _document) in receipts.items():
        if source_receipts.get(key) != {
            "repo_path": str(path.relative_to(ROOT)),
            "sha256": sha256(path),
        }:
            raise ValueError(f"positive evidence subordinate receipt drift: {key}")

    archives = evidence.get("archives")
    expected_roles = {
        *(
            f"{prefix}_{backend}_{kind}"
            for prefix in ("fp16", "tq4")
            for backend in ("cpu", "cpu_packed_online", "htp")
            for kind in ("metrics", "runner_log", "nll_trace")
        ),
        "model_manifest",
        "attention_build_receipt",
        "stage_provenance",
        "full_model_plan",
    }
    if not isinstance(archives, dict) or set(archives) != expected_roles:
        raise ValueError("positive evidence archive inventory is incomplete")
    raw = {
        role: _decode_archive(descriptor, role)
        for role, descriptor in archives.items()
        if isinstance(descriptor, dict)
    }
    if set(raw) != expected_roles:
        raise ValueError("positive evidence archive descriptor is malformed")

    qwen4b = deep_get(authoritative, "evidence.qwen3_4b")
    expected_stage_hashes = {
        "attention_build_receipt": "attention_build_receipt_sha256",
        "stage_provenance": "stage_provenance_sha256",
        "full_model_plan": "full_model_plan_sha256",
    }
    for role, key in expected_stage_hashes.items():
        if not isinstance(qwen4b, dict) or qwen4b.get(key) != sha256_bytes(raw[role]):
            raise ValueError(f"durable {role} differs from authoritative evidence")

    manifest = json.loads(raw["model_manifest"])
    model_manifest_sha = sha256_bytes(raw["model_manifest"])
    manifest_canonical_sha = sha256_bytes(canonical_json(manifest))
    manifest_evaluation = manifest.get("evaluation")
    if (
        not isinstance(manifest_evaluation, dict)
        or manifest_evaluation.get("input_ids_count") != 1024
        or manifest_evaluation.get("input_ids_bytes") != 4096
        or manifest_evaluation.get("target_count") != NLL_TRACE_TARGETS
        or not isinstance(manifest_evaluation.get("input_ids_sha256"), str)
        or not isinstance(manifest_evaluation.get("token_ids_sha256"), str)
    ):
        raise ValueError("durable model manifest lacks the canonical PPL token schedule")
    stage_provenance = json.loads(raw["stage_provenance"])
    stage_provenance_sha = sha256_bytes(raw["stage_provenance"])
    logits = evidence.get("logits")
    if not isinstance(logits, dict):
        raise ValueError("positive evidence logits inventory is missing")
    trace_results = evidence.get("nll_trace_results")
    expected_trace_roles = {
        f"{prefix}_{backend}"
        for prefix in ("fp16", "tq4")
        for backend in ("cpu", "cpu_packed_online", "htp")
    }
    if not isinstance(trace_results, dict) or set(trace_results) != expected_trace_roles:
        raise ValueError("positive evidence NLL trace result inventory is incomplete")
    for prefix, policy in (("fp16", "fp16"), ("tq4", "tq4-lm-wht")):
        policy_signature: dict[str, Any] | None = None
        for suffix in (
            "recurrence_plus_backend_comparison",
            "backend_only_comparison",
        ):
            comparison = receipts[f"{prefix}_{suffix}"][1]
            if deep_get(comparison, "evidence.manifest.sha256") != model_manifest_sha:
                raise ValueError(
                    f"durable model manifest differs from {prefix} {suffix} comparator"
                )
        arms = (
            ("cpu", "cpu", "two-pass"),
            ("cpu_packed_online", "cpu", "packed-online"),
            ("htp", "htp", "packed-online"),
        )
        for role_backend, backend, cpu_algorithm in arms:
            role = f"{prefix}_{role_backend}"
            metrics = json.loads(raw[f"{role}_metrics"])
            log_text = raw[f"{role}_runner_log"].decode()
            receipt_key = (
                f"{prefix}_cpu_packed_online_attention_ppl"
                if role_backend == "cpu_packed_online"
                else f"{prefix}_{backend}_attention_ppl"
            )
            ppl = receipts[receipt_key][1]
            trace_result = _verify_nll_trace_bytes(
                ppl,
                raw[f"{role}_nll_trace"],
                label=role,
            )
            trace_descriptor = ppl.get("nll_trace")
            if (
                not isinstance(trace_descriptor, dict)
                or trace_descriptor.get("input_ids_file_sha256")
                != manifest_evaluation.get("input_ids_sha256")
                or trace_descriptor.get("token_ids_sha256")
                != manifest_evaluation.get("token_ids_sha256")
            ):
                raise ValueError(f"durable NLL trace token binding differs: {role}")
            if trace_results.get(role) != trace_result:
                raise ValueError(f"durable NLL trace result differs: {role}")
            if metrics.get("kv_mode") != policy:
                raise ValueError(f"durable metrics use the wrong policy: {role}")
            provenance = deep_get(ppl, "provenance")
            metrics_provenance = metrics.get("provenance")
            kv_append = metrics.get("kv_append_backend")
            execution = metrics.get("device_execution")
            if (
                metrics.get("kv_store") != "rpcmem"
                or metrics.get("kv_capacity") != "active"
                or not isinstance(metrics_provenance, dict)
                or metrics_provenance.get("manifest_file_sha256")
                != model_manifest_sha
                or metrics_provenance.get("manifest_canonical_sha256")
                != manifest_canonical_sha
                or metrics_provenance.get("stage_provenance_sha256")
                != stage_provenance_sha
                or metrics_provenance.get("stage_provenance") != stage_provenance
                or not isinstance(kv_append, dict)
                or kv_append.get("backend") != "htp"
                or kv_append.get("htp_append_calls") != 288
                or kv_append.get("cpu_append_calls") != 0
                or kv_append.get("adapter_graph_executes") != 4608
                or kv_append.get("kv_output_staging_copies") != 0
                or kv_append.get("adapter_sessions_created") != 1
                or kv_append.get("adapter_rejected_calls") != 0
                or kv_append.get("host_fallback") is not False
                or not isinstance(execution, dict)
                or execution.get("kv_commits") != 288
                or execution.get("host_fallback") is not False
            ):
                raise ValueError(
                    f"durable {role} does not prove manifest/stage/rpcmem/HTP-append identity"
                )
            execution_without_pid = {
                key: value for key, value in execution.items() if key != "pid"
            }
            append_without_attention = {
                key: value
                for key, value in kv_append.items()
                if key not in ("cpu_attention_calls", "htp_attention_calls")
            }
            arm_signature = {
                "device": metrics.get("device"),
                "kv_store": metrics.get("kv_store"),
                "kv_capacity": metrics.get("kv_capacity"),
                "manifest_file_sha256": metrics_provenance.get(
                    "manifest_file_sha256"
                ),
                "manifest_canonical_sha256": metrics_provenance.get(
                    "manifest_canonical_sha256"
                ),
                "stage_provenance_sha256": metrics_provenance.get(
                    "stage_provenance_sha256"
                ),
                "stage_provenance": metrics_provenance.get("stage_provenance"),
                "kv_append": append_without_attention,
                "execution": execution_without_pid,
            }
            if policy_signature is None:
                policy_signature = arm_signature
            elif arm_signature != policy_signature:
                raise ValueError(f"A/B/C execution provenance differs: {role}")
            logit_inventory = logits.get(role)
            metric_outputs = metrics.get("outputs")
            model = manifest.get("model")
            vocab_size = model.get("vocab_size") if isinstance(model, dict) else None
            expected_output_steps = {f"chunk_{index:03d}" for index in range(8)}
            if (
                not isinstance(logit_inventory, list)
                or len(logit_inventory) != 8
                or not isinstance(metric_outputs, dict)
                or set(metric_outputs) != expected_output_steps
                or type(vocab_size) is not int
                or vocab_size <= 0
            ):
                raise ValueError(f"durable logit inventory is incomplete: {role}")
            for index, descriptor in enumerate(logit_inventory):
                output = metric_outputs[f"chunk_{index:03d}"]
                expected_rows = 127 if index == 7 else 128
                if (
                    not isinstance(descriptor, dict)
                    or not isinstance(output, dict)
                    or not isinstance(descriptor.get("path"), str)
                    or Path(descriptor["path"]).name != output.get("path")
                    or output.get("path") != f"chunk_{index:03d}_logits.f32"
                    or descriptor.get("bytes") != output.get("bytes")
                    or descriptor.get("sha256") != output.get("sha256")
                    or descriptor.get("shape") != [128, vocab_size]
                    or descriptor.get("scored_rows") != expected_rows
                    or output.get("elements") != 128 * vocab_size
                    or output.get("bytes") != 128 * vocab_size * 4
                    or output.get("finite") is not True
                ):
                    raise ValueError(
                        f"durable PPL/metrics logit binding differs: "
                        f"{role} chunk {index}"
                    )
            expected_shadow_reference = (
                "packed-online" if backend == "htp" else "two-pass"
            )
            expected_shadow_sequences = (
                list(range(128, 1025, 128)) if backend == "htp" else []
            )
            expected_arm = {
                "cpu": "A",
                "cpu_packed_online": "B",
                "htp": "C",
            }[role_backend]
            if (
                not isinstance(provenance, dict)
                or ppl.get("phase4_abc_arm") != expected_arm
                or ppl.get("execution_environment") != "S26"
                or ppl.get("policy") != policy
                or ppl.get("kv_append_backend") != "htp"
                or ppl.get("kv_store") != "rpcmem"
                or ppl.get("attention_backend") != backend
                or ppl.get("cpu_attention_algorithm") != cpu_algorithm
                or ppl.get("attention_shadow_reference")
                != expected_shadow_reference
                or ppl.get("attention_shadow_sequences")
                != expected_shadow_sequences
                or provenance.get("device_identity") != metrics.get("device")
                or provenance.get("attention_numerics")
                != metrics.get("attention_numerics")
                or provenance.get("attention_shadow")
                != metrics.get("attention_shadow")
                or provenance.get("attention_backend_summary")
                != metrics.get("attention_backend")
                or deep_get(provenance, "run_metrics.sha256")
                != sha256_bytes(raw[f"{role}_metrics"])
                or deep_get(provenance, "runner_log.sha256")
                != sha256_bytes(raw[f"{role}_runner_log"])
                or logit_inventory != ppl.get("logits")
            ):
                raise ValueError(f"durable run evidence differs from PPL receipt: {role}")
            for comparison, comparison_label in _comparison_bindings(
                receipts, prefix, role_backend
            ):
                comparison_evidence = deep_get(comparison, "evidence")
                if (
                    deep_get(
                        comparison_evidence,
                        f"{comparison_label}_metrics.sha256",
                    )
                    != sha256_bytes(raw[f"{role}_metrics"])
                    or deep_get(
                        comparison_evidence,
                        f"{comparison_label}_runner_log.sha256",
                    )
                    != sha256_bytes(raw[f"{role}_runner_log"])
                ):
                    raise ValueError(
                        f"durable run evidence differs from "
                        f"{comparison_label} comparator arm: {role}"
                    )
            parsed = _parse_canonical_4b_attention_summary(
                log_text,
                manifest,
                metrics,
                expected_backend=backend,
                expected_cpu_algorithm=cpu_algorithm,
            )
            recorded = metrics.get("attention_backend")
            if not isinstance(recorded, dict) or any(
                recorded.get(key) != value for key, value in parsed.items()
            ):
                raise ValueError(f"raw attention counters differ from metrics: {role}")


def verify(args: argparse.Namespace) -> None:
    authoritative = load_json(require_file(args.authoritative.resolve(), "authoritative"))
    evidence = load_json(require_file(args.manifest.resolve(), "evidence manifest"))
    verify_bundle(authoritative, evidence)
    print(f"verified: {args.manifest.resolve()}")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    subparsers = result.add_subparsers(dest="command", required=True)
    capture_parser = subparsers.add_parser("capture")
    capture_parser.add_argument("--authoritative", type=Path, default=DEFAULT_AUTHORITATIVE)
    capture_parser.add_argument("--stage-dir", type=Path, required=True)
    capture_parser.add_argument("--output-dir", type=Path, required=True)
    capture_parser.add_argument("--manifest-output", type=Path, required=True)
    capture_parser.set_defaults(func=capture)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--authoritative", type=Path, default=DEFAULT_AUTHORITATIVE)
    verify_parser.add_argument("--manifest", type=Path, required=True)
    verify_parser.set_defaults(func=verify)
    return result


def main() -> None:
    args = parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
