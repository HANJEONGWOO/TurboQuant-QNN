"""Matched W16A16 deployment qualification for the Phase-6 S26 run.

The legacy Phase-6 metric compares S26 against the pinned BF16 model.  That is
useful for model-quality diagnosis, but it mixes the intended W16A16 numerical
contract with device implementation differences.  This module keeps that BF16
comparison as a non-gating diagnostic and computes the deployment gate only
from the same-policy host-W16A16 versus S26 comparison.

The host emulator is not an HTP bit-exact simulator.  A passing result therefore
means compatibility with the retained QNN graph-boundary contract, not equality
with either the original BF16 model or undocumented HTP internals.
"""

from __future__ import annotations

import copy
import math
import re
import statistics
from typing import Mapping

from .correctness import (
    DEFAULT_THRESHOLDS,
    MAX_RELATIVE_RMS,
    MIN_COSINE,
    MIN_GREEDY_TOKEN_AGREEMENT,
    MIN_TEACHER_ARGMAX_AGREEMENT,
    PHASE6_MODES,
    PHASE6_POLICIES,
    case_key,
    expected_checkpoint_keys,
    phase6_steps,
    validate_correctness_metrics,
)
from .w16a16_emulation import (
    HOST_W16A16_METRICS_SCHEMA,
    HOST_W16A16_METRICS_SCOPE,
)


DEPLOYMENT_QUALIFICATION_SCHEMA = 1
DEPLOYMENT_QUALIFICATION_SCOPE = (
    "qwen3_1_7b_s26_w16a16_deployment_compatibility"
)
EXPECTED_HOST_W16A16_CALLS = 1773
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_BINDING_KEYS = {
    "phase5_manifest_sha256",
    "bf16_reference_manifest_sha256",
    "deployment_oracle_manifest_sha256",
    "device_index_sha256",
    "evaluator_source_sha256",
}


def deployment_oracle_contract() -> dict[str, object]:
    return {
        "kind": "qnn_metadata_matched_w16a16_graph_boundary_v1",
        "role": "deployment_numerical_oracle",
        "source_artifact_role": "diagnostic_payload",
        "promotion": "independent_qualification_wrapper_v1",
        "weight_profile": "all_w16a16_per_row_v1",
        "eligible_for_deployment_gate": True,
        "eligible_for_model_fidelity_gate": False,
        "htp_bit_exact": False,
        "unknown_htp_internals": True,
    }


def host_activation_saturation_is_zero(
    host_manifest: Mapping[str, object],
) -> bool:
    cases = host_manifest.get("cases")
    expected = {
        case_key(policy, mode)
        for policy in PHASE6_POLICIES
        for mode in PHASE6_MODES
    }
    if not isinstance(cases, Mapping) or set(cases) != expected:
        raise ValueError("host W16A16 case coverage differs")
    for key, case in cases.items():
        if not isinstance(case, Mapping):
            raise ValueError(f"host W16A16 case {key} is invalid")
        saturation = case.get("activation_saturation")
        totals = saturation.get("totals") if isinstance(saturation, Mapping) else None
        if (
            not isinstance(totals, Mapping)
            or _strict_integer(
                totals.get("calls"),
                label=f"host W16A16 case {key} saturation calls",
                minimum=1,
            )
            != EXPECTED_HOST_W16A16_CALLS
        ):
            raise ValueError(f"host W16A16 case {key} saturation totals are missing")
        if any(
            _strict_integer(
                totals.get(name),
                label=f"host W16A16 case {key} saturation {name}",
            )
            != 0
            for name in ("input_low", "input_high", "output_low", "output_high")
        ):
            return False
    return True


def _tensor_gate(summary: Mapping[str, object]) -> bool:
    return (
        float(summary["cosine_min"]) >= MIN_COSINE
        and float(summary["relative_rms_max"]) <= MAX_RELATIVE_RMS
    )


def _strict_integer(value: object, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _finite_number(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _row_metric(value: object, *, label: str) -> dict[str, object]:
    expected = {
        "rows",
        "features",
        "cosine_mean",
        "cosine_min",
        "relative_rms_mean",
        "relative_rms_max",
        "max_absolute",
        "finite",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError(f"{label} row metric fields differ")
    if value.get("finite") is not True:
        raise ValueError(f"{label} is not finite")
    _strict_integer(value["rows"], label=f"{label}.rows", minimum=1)
    _strict_integer(value["features"], label=f"{label}.features", minimum=1)
    cosine_mean = _finite_number(value["cosine_mean"], label=f"{label}.cosine_mean")
    cosine_min = _finite_number(value["cosine_min"], label=f"{label}.cosine_min")
    if not -1.000001 <= cosine_min <= cosine_mean <= 1.000001:
        raise ValueError(f"{label} cosine range differs")
    relative_mean = _finite_number(
        value["relative_rms_mean"], label=f"{label}.relative_rms_mean"
    )
    relative_max = _finite_number(
        value["relative_rms_max"], label=f"{label}.relative_rms_max"
    )
    maximum = _finite_number(value["max_absolute"], label=f"{label}.max_absolute")
    if relative_mean < 0.0 or relative_max < relative_mean or maximum < 0.0:
        raise ValueError(f"{label} error range differs")
    return copy.deepcopy(dict(value))


def _tensor_evidence(
    value: object,
    *,
    inventory_field: str,
    expected_names: tuple[str, ...],
    label: str,
) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != {
        inventory_field,
        "summary",
    }:
        raise ValueError(f"{label} tensor evidence fields differ")
    rows = value[inventory_field]
    summary = value["summary"]
    if not isinstance(rows, Mapping) or set(rows) != set(expected_names):
        raise ValueError(f"{label} tensor evidence inventory differs")
    checked = {
        name: _row_metric(rows[name], label=f"{label}/{name}")
        for name in expected_names
    }
    summary_fields = {
        "count",
        "cosine_mean",
        "cosine_min",
        "relative_rms_mean",
        "relative_rms_max",
        "max_absolute",
    }
    if not isinstance(summary, Mapping) or set(summary) != summary_fields:
        raise ValueError(f"{label} summary fields differ")
    if _strict_integer(summary["count"], label=f"{label}.count", minimum=1) != len(
        expected_names
    ):
        raise ValueError(f"{label} summary count differs")
    expected_summary = {
        "cosine_mean": statistics.fmean(
            float(item["cosine_mean"]) for item in checked.values()
        ),
        "cosine_min": min(float(item["cosine_min"]) for item in checked.values()),
        "relative_rms_mean": statistics.fmean(
            float(item["relative_rms_mean"]) for item in checked.values()
        ),
        "relative_rms_max": max(
            float(item["relative_rms_max"]) for item in checked.values()
        ),
        "max_absolute": max(
            float(item["max_absolute"]) for item in checked.values()
        ),
    }
    for field, expected_value in expected_summary.items():
        actual = _finite_number(summary[field], label=f"{label}.{field}")
        if not math.isclose(actual, expected_value, rel_tol=1.0e-12, abs_tol=1.0e-12):
            raise ValueError(f"{label} summary {field} differs from its inventory")
    return {
        inventory_field: checked,
        "summary": copy.deepcopy(dict(summary)),
    }


def _token_metric(
    value: object,
    *,
    expected_count: int,
    greedy: bool,
    label: str,
) -> dict[str, object]:
    expected = {"count", "matches", "agreement"}
    if greedy:
        expected |= {"exact_prefix", "exact_match"}
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError(f"{label} token metric fields differ")
    count = _strict_integer(value["count"], label=f"{label}.count", minimum=1)
    matches = _strict_integer(value["matches"], label=f"{label}.matches")
    if count != expected_count or matches > count:
        raise ValueError(f"{label} token count/matches differ")
    agreement = _finite_number(value["agreement"], label=f"{label}.agreement")
    if not math.isclose(
        agreement, matches / count, rel_tol=1.0e-12, abs_tol=1.0e-12
    ):
        raise ValueError(f"{label} agreement differs from count/matches")
    if greedy:
        prefix = _strict_integer(
            value["exact_prefix"], label=f"{label}.exact_prefix"
        )
        exact = value["exact_match"]
        if (
            prefix > count
            or not isinstance(exact, bool)
            or exact != (matches == count)
            or (exact and prefix != count)
        ):
            raise ValueError(f"{label} exact token metadata differs")
    return copy.deepcopy(dict(value))


def _case_binding(key: str) -> dict[str, str]:
    policy, mode = key.split("/", 1)
    return {
        "reference": "host_w16a16",
        "actual": "s26",
        "reference_policy": policy,
        "actual_policy": policy,
        "token_mode": mode,
    }


def _case_pass(key: str, value: Mapping[str, object]) -> bool:
    _policy, mode = key.split("/", 1)
    if mode == "teacher":
        logits = value.get("logits")
        hidden = value.get("layer_hidden")
        argmax = value.get("argmax")
        if (
            not isinstance(logits, Mapping)
            or not isinstance(logits.get("summary"), Mapping)
            or not isinstance(hidden, Mapping)
            or not isinstance(hidden.get("summary"), Mapping)
            or not isinstance(argmax, Mapping)
        ):
            raise ValueError(f"deployment teacher case {key} is incomplete")
        return (
            _tensor_gate(logits["summary"])
            and _tensor_gate(hidden["summary"])
            and float(argmax["agreement"]) >= MIN_TEACHER_ARGMAX_AGREEMENT
        )
    generated = value.get("generated_tokens")
    if not isinstance(generated, Mapping):
        raise ValueError(f"deployment greedy case {key} is incomplete")
    return float(generated["agreement"]) >= MIN_GREEDY_TOKEN_AGREEMENT


def _deployment_cases(
    comparison: Mapping[str, object],
) -> dict[str, dict[str, object]]:
    expected = {
        case_key(policy, mode)
        for policy in PHASE6_POLICIES
        for mode in PHASE6_MODES
    }
    if set(comparison) != expected:
        raise ValueError("matched W16A16 comparison case coverage differs")
    result: dict[str, dict[str, object]] = {}
    for key in sorted(expected):
        value = comparison[key]
        if not isinstance(value, Mapping):
            raise ValueError(f"matched W16A16 comparison case {key} is invalid")
        _policy, mode = key.split("/", 1)
        required = (
            {"logits", "layer_hidden", "argmax"}
            if mode == "teacher"
            else {"generated_tokens"}
        )
        optional = {"binding", "passed"}
        if not required <= set(value) or set(value) - required - optional:
            raise ValueError(f"matched W16A16 comparison case {key} fields differ")
        expected_binding = _case_binding(key)
        if "binding" in value and value["binding"] != expected_binding:
            raise ValueError(f"matched W16A16 comparison case {key} binding differs")
        if mode == "teacher":
            copied = {
                "binding": expected_binding,
                "logits": _tensor_evidence(
                    value["logits"],
                    inventory_field="by_step",
                    expected_names=tuple(phase6_steps()),
                    label=f"{key}/logits",
                ),
                "layer_hidden": _tensor_evidence(
                    value["layer_hidden"],
                    inventory_field="by_checkpoint",
                    expected_names=tuple(expected_checkpoint_keys()),
                    label=f"{key}/layer_hidden",
                ),
                "argmax": _token_metric(
                    value["argmax"],
                    expected_count=24,
                    greedy=False,
                    label=f"{key}/argmax",
                ),
            }
        else:
            copied = {
                "binding": expected_binding,
                "generated_tokens": _token_metric(
                    value["generated_tokens"],
                    expected_count=9,
                    greedy=True,
                    label=f"{key}/generated_tokens",
                ),
            }
        copied["passed"] = _case_pass(key, copied)
        result[key] = copied
    return result


def _without_pass_flags(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _without_pass_flags(item)
            for key, item in value.items()
            if key != "passed"
        }
    if isinstance(value, list):
        return [_without_pass_flags(item) for item in value]
    return copy.deepcopy(value)


def _validate_bindings(
    bindings: Mapping[str, object],
    *,
    expected: Mapping[str, object] | None = None,
) -> None:
    if set(bindings) != _BINDING_KEYS:
        raise ValueError("deployment qualification binding coverage differs")
    for key, value in bindings.items():
        if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
            raise ValueError(f"deployment qualification {key} is not SHA-256")
    if expected is not None and dict(bindings) != dict(expected):
        raise ValueError("deployment qualification bindings are stale")


def build_deployment_qualification(
    host_w16a16_metrics: Mapping[str, object],
    bf16_metrics: Mapping[str, object],
    *,
    bindings: Mapping[str, object],
    host_saturation_zero: bool,
    device_structure_validated: bool,
    device_policy_effect_observed: bool,
) -> dict[str, object]:
    """Route W16A16 comparison into the gate and BF16 into diagnostics."""

    if not all(
        isinstance(value, bool)
        for value in (
            host_saturation_zero,
            device_structure_validated,
            device_policy_effect_observed,
        )
    ):
        raise TypeError("deployment structural inputs must be booleans")
    validate_correctness_metrics(bf16_metrics)
    if (
        isinstance(host_w16a16_metrics.get("schema_version"), bool)
        or not isinstance(host_w16a16_metrics.get("schema_version"), int)
        or host_w16a16_metrics.get("schema_version")
        != HOST_W16A16_METRICS_SCHEMA
        or host_w16a16_metrics.get("scope") != HOST_W16A16_METRICS_SCOPE
        or host_w16a16_metrics.get("diagnostic_only") is not True
        or host_w16a16_metrics.get("strict_phase6_gate_changed") is not False
    ):
        raise ValueError("host W16A16 source metric contract differs")
    _validate_bindings(bindings)
    if (
        host_w16a16_metrics.get("host_manifest_sha256")
        != bindings["deployment_oracle_manifest_sha256"]
        or host_w16a16_metrics.get("phase6_bf16_reference_sha256")
        != bindings["bf16_reference_manifest_sha256"]
    ):
        raise ValueError("host W16A16 metric reference binding is stale")
    device_binding = host_w16a16_metrics.get("device_binding")
    if (
        not isinstance(device_binding, Mapping)
        or device_binding.get("index_sha256") != bindings["device_index_sha256"]
        or device_binding.get("device")
        != {"product_model": "SM-S948N", "soc_model": "SM8850"}
    ):
        raise ValueError("host W16A16 metric device binding is stale")
    comparisons = host_w16a16_metrics.get("comparisons")
    if not isinstance(comparisons, Mapping) or set(comparisons) != {
        "host_bf16_vs_host_w16a16",
        "host_w16a16_vs_s26",
    }:
        raise ValueError("host W16A16 comparisons are missing")
    matched = comparisons.get("host_w16a16_vs_s26")
    bf16_vs_w16 = comparisons.get("host_bf16_vs_host_w16a16")
    if not isinstance(matched, Mapping) or not isinstance(bf16_vs_w16, Mapping):
        raise ValueError("required W16A16 comparisons are missing")

    cases = _deployment_cases(matched)
    deployment_passed = all(bool(value["passed"]) for value in cases.values())
    structural_components = {
        "device_artifacts_and_logs_validated": bool(device_structure_validated),
        "device_cache_policy_effect_observed": bool(
            device_policy_effect_observed
        ),
        "host_oracle_a16_saturation_zero": bool(host_saturation_zero),
    }
    structural_passed = all(structural_components.values())
    result = {
        "schema_version": DEPLOYMENT_QUALIFICATION_SCHEMA,
        "scope": DEPLOYMENT_QUALIFICATION_SCOPE,
        "oracle_contract": deployment_oracle_contract(),
        "thresholds": DEFAULT_THRESHOLDS.to_dict(),
        "bindings": dict(bindings),
        "deployment_gate": {
            "reference": "host_w16a16_same_policy",
            "cases": cases,
            "passed": deployment_passed,
        },
        "structural_gate": {
            "components": structural_components,
            "passed": structural_passed,
        },
        "bf16_quality_diagnostics": {
            "affects_deployment_pass": False,
            "bf16_vs_s26": _without_pass_flags(bf16_metrics["cases"]),
            "bf16_vs_host_w16a16": _without_pass_flags(bf16_vs_w16),
        },
        "passed": deployment_passed and structural_passed,
    }
    validate_deployment_qualification(result)
    return result


def _contains_pass_key(value: object) -> bool:
    if isinstance(value, Mapping):
        return "passed" in value or any(_contains_pass_key(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_pass_key(item) for item in value)
    return False


def validate_deployment_qualification(
    metrics: Mapping[str, object],
    *,
    expected_bindings: Mapping[str, object] | None = None,
) -> None:
    expected_top_fields = {
        "schema_version",
        "scope",
        "oracle_contract",
        "thresholds",
        "bindings",
        "deployment_gate",
        "structural_gate",
        "bf16_quality_diagnostics",
        "passed",
    }
    if (
        set(metrics) != expected_top_fields
        or isinstance(metrics.get("schema_version"), bool)
        or int(metrics.get("schema_version", -1))
        != DEPLOYMENT_QUALIFICATION_SCHEMA
        or metrics.get("scope") != DEPLOYMENT_QUALIFICATION_SCOPE
        or metrics.get("oracle_contract") != deployment_oracle_contract()
        or metrics.get("thresholds") != DEFAULT_THRESHOLDS.to_dict()
    ):
        raise ValueError("deployment qualification contract differs")
    bindings = metrics.get("bindings")
    if not isinstance(bindings, Mapping):
        raise ValueError("deployment qualification bindings are missing")
    _validate_bindings(bindings, expected=expected_bindings)

    deployment = metrics.get("deployment_gate")
    if (
        not isinstance(deployment, Mapping)
        or set(deployment) != {"reference", "cases", "passed"}
        or deployment.get("reference") != "host_w16a16_same_policy"
        or not isinstance(deployment.get("cases"), Mapping)
    ):
        raise ValueError("deployment gate is invalid")
    recalculated_cases = _deployment_cases(deployment["cases"])
    for key, recalculated in recalculated_cases.items():
        if deployment["cases"][key] != recalculated:
            raise ValueError(f"deployment case {key} pass flag is stale")
    deployment_passed = all(
        bool(value["passed"]) for value in recalculated_cases.values()
    )
    if (
        not isinstance(deployment.get("passed"), bool)
        or deployment.get("passed") != deployment_passed
    ):
        raise ValueError("deployment gate pass flag is stale")

    structural = metrics.get("structural_gate")
    components = structural.get("components") if isinstance(structural, Mapping) else None
    expected_components = {
        "device_artifacts_and_logs_validated",
        "device_cache_policy_effect_observed",
        "host_oracle_a16_saturation_zero",
    }
    if (
        not isinstance(structural, Mapping)
        or set(structural) != {"components", "passed"}
        or not isinstance(components, Mapping)
        or set(components) != expected_components
        or any(not isinstance(value, bool) for value in components.values())
    ):
        raise ValueError("deployment structural gate coverage differs")
    structural_passed = all(bool(value) for value in components.values())
    if (
        not isinstance(structural.get("passed"), bool)
        or structural.get("passed") != structural_passed
    ):
        raise ValueError("deployment structural pass flag is stale")

    diagnostics = metrics.get("bf16_quality_diagnostics")
    if (
        not isinstance(diagnostics, Mapping)
        or set(diagnostics)
        != {
            "affects_deployment_pass",
            "bf16_vs_s26",
            "bf16_vs_host_w16a16",
        }
        or diagnostics.get("affects_deployment_pass") is not False
        or _contains_pass_key(diagnostics)
    ):
        raise ValueError("BF16 diagnostics must not contain deployment pass flags")
    if not isinstance(metrics.get("passed"), bool) or metrics.get("passed") != (
        deployment_passed and structural_passed
    ):
        raise ValueError("top-level deployment qualification pass flag is stale")


__all__ = [
    "DEPLOYMENT_QUALIFICATION_SCHEMA",
    "DEPLOYMENT_QUALIFICATION_SCOPE",
    "deployment_oracle_contract",
    "host_activation_saturation_is_zero",
    "build_deployment_qualification",
    "validate_deployment_qualification",
]
