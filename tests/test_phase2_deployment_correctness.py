from __future__ import annotations

import copy

import pytest

from turboquant_qnn.runtime.correctness import (
    DEFAULT_THRESHOLDS,
    PHASE6_METRICS_SCHEMA,
    PHASE6_MODES,
    PHASE6_POLICIES,
    PHASE6_SCOPE,
    case_key,
    expected_checkpoint_keys,
    phase6_kv_attention_contract,
    phase6_steps,
)
from turboquant_qnn.runtime.deployment_correctness import (
    DEPLOYMENT_QUALIFICATION_SCOPE,
    build_deployment_qualification,
    host_activation_saturation_is_zero,
    validate_deployment_qualification,
)
from turboquant_qnn.runtime.w16a16_emulation import (
    HOST_W16A16_METRICS_SCHEMA,
    HOST_W16A16_METRICS_SCOPE,
)


def _summary(
    *,
    count: int,
    cosine: float = 1.0,
    relative_rms: float = 0.0,
) -> dict[str, object]:
    return {
        "count": count,
        "cosine_mean": cosine,
        "cosine_min": cosine,
        "relative_rms_mean": relative_rms,
        "relative_rms_max": relative_rms,
        "max_absolute": relative_rms,
    }


def _row_metric(
    *, cosine: float = 1.0, relative_rms: float = 0.0
) -> dict[str, object]:
    return {
        "rows": 1,
        "features": 8,
        "cosine_mean": cosine,
        "cosine_min": cosine,
        "relative_rms_mean": relative_rms,
        "relative_rms_max": relative_rms,
        "max_absolute": relative_rms,
        "finite": True,
    }


def _tensor_evidence(
    names: tuple[str, ...],
    *,
    inventory_field: str,
    cosine: float,
    relative_rms: float,
) -> dict[str, object]:
    return {
        inventory_field: {
            name: _row_metric(cosine=cosine, relative_rms=relative_rms)
            for name in names
        },
        "summary": _summary(
            count=len(names),
            cosine=cosine,
            relative_rms=relative_rms,
        ),
    }


def _comparison(*, passing: bool = True) -> dict[str, object]:
    cosine = 1.0 if passing else 0.5
    relative_rms = 0.0 if passing else 0.8
    result = {}
    for policy in PHASE6_POLICIES:
        result[case_key(policy, "teacher")] = {
            "logits": _tensor_evidence(
                tuple(phase6_steps()),
                inventory_field="by_step",
                cosine=cosine,
                relative_rms=relative_rms,
            ),
            "layer_hidden": _tensor_evidence(
                tuple(expected_checkpoint_keys()),
                inventory_field="by_checkpoint",
                cosine=cosine,
                relative_rms=relative_rms,
            ),
            "argmax": {
                "count": 24,
                "matches": 24 if passing else 12,
                "agreement": 1.0 if passing else 0.5,
            },
        }
        result[case_key(policy, "greedy")] = {
            "generated_tokens": {
                "count": 9,
                "matches": 9 if passing else 1,
                "agreement": 1.0 if passing else 1 / 9,
                "exact_prefix": 9 if passing else 1,
                "exact_match": passing,
            }
        }
    return result


def _bf16_metrics(*, passed: bool = True) -> dict[str, object]:
    cases = {
        case_key(policy, mode): {"passed": passed}
        for policy in PHASE6_POLICIES
        for mode in PHASE6_MODES
    }
    caches = {}
    inode = 10
    for policy in PHASE6_POLICIES:
        for mode in PHASE6_MODES:
            key = case_key(policy, mode)
            caches[key] = {
                "path": f"cache/{policy}_{mode}.bin",
                "inode": inode,
                "abi": "fp16-kv-v1" if policy == "fp16" else "tqkv-device-v2",
                "storage_dtype": (
                    "IEEE_FLOAT16_LE"
                    if policy == "fp16"
                    else "UINT4_PACKED_WITH_IEEE_FLOAT16_NORM"
                ),
                "bytes": 100 if policy == "fp16" else 50,
            }
            inode += 1
    return {
        "schema_version": PHASE6_METRICS_SCHEMA,
        "scope": PHASE6_SCOPE,
        "kv_attention_contract": phase6_kv_attention_contract(),
        "thresholds": DEFAULT_THRESHOLDS.to_dict(),
        "cases": cases,
        "cache_policy_effect": {
            "reference": {"passed": True},
            "device": {"passed": True},
        },
        "device_caches": caches,
        "passed": passed,
    }


def _bindings() -> dict[str, str]:
    return {
        "phase5_manifest_sha256": "1" * 64,
        "bf16_reference_manifest_sha256": "2" * 64,
        "deployment_oracle_manifest_sha256": "3" * 64,
        "device_index_sha256": "4" * 64,
        "evaluator_source_sha256": "5" * 64,
    }


def _host_metrics(*, matched_passing: bool = True) -> dict[str, object]:
    bindings = _bindings()
    return {
        "schema_version": HOST_W16A16_METRICS_SCHEMA,
        "scope": HOST_W16A16_METRICS_SCOPE,
        "diagnostic_only": True,
        "strict_phase6_gate_changed": False,
        "host_manifest_sha256": bindings["deployment_oracle_manifest_sha256"],
        "phase6_bf16_reference_sha256": bindings[
            "bf16_reference_manifest_sha256"
        ],
        "device_binding": {
            "device": {"product_model": "SM-S948N", "soc_model": "SM8850"},
            "index_sha256": bindings["device_index_sha256"],
        },
        "comparisons": {
            "host_bf16_vs_host_w16a16": _comparison(passing=False),
            "host_w16a16_vs_s26": _comparison(passing=matched_passing),
        },
        "host_w16a16_cache_policy_effect": {},
    }


def _build(*, matched_passing: bool = True, bf16_passing: bool = True):
    return build_deployment_qualification(
        _host_metrics(matched_passing=matched_passing),
        _bf16_metrics(passed=bf16_passing),
        bindings=_bindings(),
        host_saturation_zero=True,
        device_structure_validated=True,
        device_policy_effect_observed=True,
    )


def test_top_level_routes_w16a16_to_gate_and_bf16_to_diagnostics() -> None:
    qualification = _build(matched_passing=True, bf16_passing=False)

    assert qualification["scope"] == DEPLOYMENT_QUALIFICATION_SCOPE
    assert qualification["deployment_gate"]["passed"] is True
    assert qualification["bf16_quality_diagnostics"]["affects_deployment_pass"] is False
    assert qualification["passed"] is True
    validate_deployment_qualification(qualification)


def test_bf16_success_cannot_override_a_failed_matched_gate() -> None:
    qualification = _build(matched_passing=False, bf16_passing=True)

    assert qualification["deployment_gate"]["passed"] is False
    assert qualification["passed"] is False
    validate_deployment_qualification(qualification)


def test_bf16_reference_policy_diagnostic_cannot_fail_deployment_gate() -> None:
    bf16 = _bf16_metrics(passed=True)
    bf16["cache_policy_effect"]["reference"]["passed"] = False
    bf16["passed"] = False
    qualification = build_deployment_qualification(
        _host_metrics(),
        bf16,
        bindings=_bindings(),
        host_saturation_zero=True,
        device_structure_validated=True,
        device_policy_effect_observed=True,
    )

    assert qualification["deployment_gate"]["passed"] is True
    assert qualification["structural_gate"]["passed"] is True
    assert qualification["passed"] is True


def test_structural_gate_and_hash_bindings_fail_closed() -> None:
    qualification = build_deployment_qualification(
        _host_metrics(),
        _bf16_metrics(),
        bindings=_bindings(),
        host_saturation_zero=True,
        device_structure_validated=False,
        device_policy_effect_observed=True,
    )
    assert qualification["deployment_gate"]["passed"] is True
    assert qualification["structural_gate"]["passed"] is False
    assert qualification["passed"] is False

    stale = _host_metrics()
    stale["device_binding"]["index_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="device binding"):
        build_deployment_qualification(
            stale,
            _bf16_metrics(),
            bindings=_bindings(),
            host_saturation_zero=True,
            device_structure_validated=True,
            device_policy_effect_observed=True,
        )


def test_measured_w16a16_summary_keeps_turboquant_gate_failed() -> None:
    host = _host_metrics(matched_passing=True)
    matched = host["comparisons"]["host_w16a16_vs_s26"]
    turbo_teacher = matched["tq4-lm-wht/teacher"]
    turbo_teacher["logits"] = _tensor_evidence(
        tuple(phase6_steps()),
        inventory_field="by_step",
        cosine=0.9037,
        relative_rms=0.6141,
    )
    turbo_teacher["layer_hidden"] = _tensor_evidence(
        tuple(expected_checkpoint_keys()),
        inventory_field="by_checkpoint",
        cosine=0.6658,
        relative_rms=0.7999,
    )
    turbo_teacher["argmax"] = {
        "count": 24,
        "matches": 19,
        "agreement": 19 / 24,
    }
    matched["tq4-lm-wht/greedy"]["generated_tokens"] = {
        "count": 9,
        "matches": 1,
        "agreement": 1 / 9,
        "exact_prefix": 1,
        "exact_match": False,
    }
    qualification = build_deployment_qualification(
        host,
        _bf16_metrics(),
        bindings=_bindings(),
        host_saturation_zero=True,
        device_structure_validated=True,
        device_policy_effect_observed=True,
    )

    assert qualification["deployment_gate"]["cases"]["fp16/teacher"]["passed"] is True
    assert qualification["deployment_gate"]["cases"]["fp16/greedy"]["passed"] is True
    assert (
        qualification["deployment_gate"]["cases"]["tq4-lm-wht/teacher"]["passed"]
        is False
    )
    assert (
        qualification["deployment_gate"]["cases"]["tq4-lm-wht/greedy"]["passed"]
        is False
    )
    assert qualification["passed"] is False


def test_stored_bf16_diagnostic_pass_flags_are_forbidden() -> None:
    qualification = _build()
    tampered = copy.deepcopy(qualification)
    tampered["bf16_quality_diagnostics"]["bf16_vs_s26"]["fp16/teacher"][
        "passed"
    ] = True
    with pytest.raises(ValueError, match="must not contain"):
        validate_deployment_qualification(tampered)


def test_matched_inventory_and_same_policy_binding_fail_closed() -> None:
    qualification = _build()

    missing = copy.deepcopy(qualification)
    del missing["deployment_gate"]["cases"]["fp16/teacher"]["logits"]["by_step"][
        "decode_000"
    ]
    with pytest.raises(ValueError, match="inventory differs"):
        validate_deployment_qualification(missing)

    cross_policy = copy.deepcopy(qualification)
    cross_policy["deployment_gate"]["cases"]["fp16/teacher"]["binding"][
        "reference_policy"
    ] = "tq4-lm-wht"
    with pytest.raises(ValueError, match="binding differs"):
        validate_deployment_qualification(cross_policy)

    inconsistent_token = copy.deepcopy(qualification)
    inconsistent_token["deployment_gate"]["cases"]["fp16/greedy"][
        "generated_tokens"
    ]["agreement"] = 0.5
    with pytest.raises(ValueError, match="count/matches"):
        validate_deployment_qualification(inconsistent_token)


def test_structural_components_and_saturation_are_fail_closed() -> None:
    qualification = build_deployment_qualification(
        _host_metrics(),
        _bf16_metrics(),
        bindings=_bindings(),
        host_saturation_zero=False,
        device_structure_validated=True,
        device_policy_effect_observed=False,
    )
    assert qualification["deployment_gate"]["passed"] is True
    assert qualification["structural_gate"]["passed"] is False
    assert qualification["passed"] is False

    cases = {
        case_key(policy, mode): {
            "activation_saturation": {
                "totals": {
                    "calls": 1773,
                    "input_low": 0,
                    "input_high": 0,
                    "output_low": 0,
                    "output_high": 0,
                }
            }
        }
        for policy in PHASE6_POLICIES
        for mode in PHASE6_MODES
    }
    assert host_activation_saturation_is_zero({"cases": cases}) is True
    cases["tq4-lm-wht/teacher"]["activation_saturation"]["totals"][
        "output_high"
    ] = 1
    assert host_activation_saturation_is_zero({"cases": cases}) is False
    del cases["fp16/teacher"]["activation_saturation"]
    with pytest.raises(ValueError, match="saturation totals"):
        host_activation_saturation_is_zero({"cases": cases})


def test_expected_bindings_and_strict_booleans_are_enforced() -> None:
    qualification = _build()
    stale = _bindings()
    stale["phase5_manifest_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="bindings are stale"):
        validate_deployment_qualification(
            qualification,
            expected_bindings=stale,
        )

    non_boolean = copy.deepcopy(qualification)
    non_boolean["passed"] = 1
    with pytest.raises(ValueError, match="top-level"):
        validate_deployment_qualification(non_boolean)

    with pytest.raises(TypeError, match="must be booleans"):
        build_deployment_qualification(
            _host_metrics(),
            _bf16_metrics(),
            bindings=_bindings(),
            host_saturation_zero=True,
            device_structure_validated=True,
            device_policy_effect_observed=1,
        )
