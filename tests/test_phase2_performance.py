from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType

import pytest

from turboquant_qnn.runtime.deployment_correctness import (
    DEPLOYMENT_QUALIFICATION_SCOPE,
    validate_deployment_qualification,
)
from turboquant_qnn.runtime.performance import (
    PHASE7_ATTENTION_CALLS_PER_STEP,
    PHASE7_ATTENTION_BACKENDS,
    PHASE7_HTP_CALLS_PER_STEP,
    PHASE7_SCHEMA_CONTRACT,
    aggregate_performance_runs,
    nearest_rank,
    parse_performance_log,
    validate_performance_metrics,
    validate_performance_run,
)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _manifest(prefill_tokens: int = 16) -> dict[str, object]:
    model = {
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "vocab_size": 151936,
    }
    graphs: dict[str, object] = {}
    dimensions = {
        "q_proj": (2048, 2048),
        "k_proj": (2048, 1024),
        "v_proj": (2048, 1024),
        "o_proj": (2048, 2048),
        "gate_proj": (2048, 6144),
        "up_proj": (2048, 6144),
        "down_proj": (6144, 2048),
    }
    for shape, rows in (("prefill", prefill_tokens), ("decode", 1)):
        for layer in range(28):
            for op, (input_features, output_features) in dimensions.items():
                graphs[f"{shape}/layers/{layer:03d}/{op}"] = {
                    "input_dimensions": [rows, input_features],
                    "output_dimensions": [rows, output_features],
                }
        graphs[f"{shape}/lm_head"] = {
            "input_dimensions": [rows, model["hidden_size"]],
            "output_dimensions": [rows, model["vocab_size"]],
        }
    return {"model": model, "graphs": graphs}


def _native_bytes(
    manifest: dict[str, object], shape: str, group: str
) -> tuple[int, int]:
    names = {
        "projection": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "mlp": ("gate_proj", "up_proj", "down_proj"),
    }
    if group == "lm_head":
        graphs = [manifest["graphs"][f"{shape}/lm_head"]]
    else:
        graphs = [
            manifest["graphs"][f"{shape}/layers/{layer:03d}/{op}"]
            for layer in range(28)
            for op in names[group]
        ]
    return (
        sum(math.prod(graph["input_dimensions"]) * 2 for graph in graphs),
        sum(math.prod(graph["output_dimensions"]) * 2 for graph in graphs),
    )


def _line(prefix: str, fields: list[tuple[str, object]]) -> str:
    return prefix + " " + " ".join(f"{key}={value}" for key, value in fields)


def _performance_log(
    manifest: dict[str, object],
    *,
    pid: int = 4321,
    policy: str = "tq4-lm-wht",
    decode_steps: int = 8,
    duration_offset: int = 0,
    attention_backend: str | None = None,
) -> str:
    prefill = 16
    output_dir = "outputs/performance"
    cache_path = "cache/performance.bin"
    lines = [
        f"FULL_MODEL_PID pid={pid}",
        f"FULL_MODEL_MODE kv_mode={policy} token_mode=greedy decode_steps={decode_steps} "
        f"dump_intermediates=0 input_ids=performance_input.i32 output_dir={output_dir} "
        f"cache_path={cache_path} pid={pid}",
        _line(
            "PHASE7_MODE",
            [
                ("performance", 1),
                ("clock", "steady_clock"),
                ("unit", "ns"),
                ("prefill_tokens", prefill),
                ("decode_steps", decode_steps),
                ("kv_mode", policy),
                ("token_mode", "greedy"),
                ("pid", pid),
            ],
        ),
        _line(
            "PHASE7_MODEL_LOAD",
            [
                ("main_to_assets_resident_ns", 100),
                ("resident_touch_ns", 200),
                ("qnn_init_ns", 300),
                ("context_load_ns", 400),
                ("inventory_ns", 500),
                ("total_ns", 1500),
                ("pid", pid),
            ],
        ),
        f"FULL_MODEL_RSS phase=resident_vectors vm_size_kb=1000 rss_kb=500 "
        f"hwm_kb=600 pid={pid}",
        f"FULL_MODEL_RSS phase=qnn_contexts vm_size_kb=1200 rss_kb=700 "
        f"hwm_kb=800 pid={pid}",
    ]
    vector_bytes = 256 if policy == "fp16" else 66
    step_durations: list[int] = []
    total_logical_read = 0
    total_logical_append = 0
    for index in range(1 + decode_steps):
        name = "prefill" if index == 0 else f"decode_{index - 1:03d}"
        shape = "prefill" if index == 0 else "decode"
        rows = prefill if index == 0 else 1
        cache_positions = (
            rows * (rows + 1) // 2 if index == 0 else prefill + index
        )
        logical_read = cache_positions * 16 * 2 * vector_bytes * 28
        logical_append = rows * 8 * 2 * vector_bytes * 28
        total_logical_read += logical_read
        total_logical_append += logical_append
        projection_bytes = _native_bytes(manifest, shape, "projection")
        mlp_bytes = _native_bytes(manifest, shape, "mlp")
        lm_bytes = _native_bytes(manifest, shape, "lm_head")
        duration = 10_000 + duration_offset + index * 100
        step_durations.append(duration)
        fields: list[tuple[str, object]] = [
            ("step", name),
            ("rows", rows),
            ("duration_ns", duration),
            ("projection_calls", 112),
            ("projection_prepare_ns", 100),
            ("projection_execute_ns", 200),
            ("projection_recover_ns", 100),
            ("projection_native_input_bytes", projection_bytes[0]),
            ("projection_native_output_bytes", projection_bytes[1]),
            ("mlp_calls", 84),
            ("mlp_prepare_ns", 100),
            ("mlp_execute_ns", 200),
            ("mlp_recover_ns", 100),
            ("mlp_native_input_bytes", mlp_bytes[0]),
            ("mlp_native_output_bytes", mlp_bytes[1]),
            ("lm_head_calls", 1),
            ("lm_head_prepare_ns", 100),
            ("lm_head_execute_ns", 200),
            ("lm_head_recover_ns", 100),
            ("lm_head_native_input_bytes", lm_bytes[0]),
            ("lm_head_native_output_bytes", lm_bytes[1]),
        ]
        attention_values: list[tuple[str, object]] = [
            ("calls", 28),
            ("qk_norm_rope_ns", 10),
            ("score_key_ns", 0 if attention_backend == "htp" else 20),
            ("value_ns", 0 if attention_backend == "htp" else 30),
            ("append_ns", 40),
            ("commit_ns", 50),
            # Components need not cover adapter bookkeeping/output recovery.
            ("total_ns", 175),
            ("logical_read_bytes", logical_read),
            ("logical_append_bytes", logical_append),
        ]
        if attention_backend is not None:
            fields.append(("attention_backend", attention_backend))
            fields.extend(
                (f"attention_{name}", value)
                for name, value in attention_values
            )
        legacy_values = (
            attention_values
            if attention_backend in (None, "cpu")
            else [(name, 0) for name, _ in attention_values]
        )
        fields.extend(
            (f"cpu_attention_{name}", value)
            for name, value in legacy_values
        )
        fields.append(("pid", pid))
        lines.append(_line("PHASE7_STEP", fields))
    tokens = prefill + decode_steps
    active = 28 * 8 * tokens * 2 * vector_bytes
    reserved = active + 4096
    lines.extend(
        [
            _line(
                "PHASE7_KV_MEMORY",
                [
                    ("reserved_bytes", reserved),
                    ("active_payload_bytes", active),
                    ("logical_vector_bytes", vector_bytes),
                    ("tokens", tokens),
                    ("flush_ns", 900),
                    ("pid", pid),
                ],
            ),
            _line(
                "PHASE7_TRANSFER_SCOPE",
                [
                    ("qnn_internal", "unobserved"),
                    ("hardware_traffic", "unobserved"),
                    ("pid", pid),
                ],
            ),
        ]
    )
    decode_total = sum(step_durations[1:])
    prior_vectors = sum((prefill + index) * 16 * 28 for index in range(decode_steps))
    prior_bytes = prior_vectors * vector_bytes
    lines.append(
        _line(
            "PHASE7_RUN",
            [
                ("ttft_ns", step_durations[0]),
                ("decode_tokens", decode_steps),
                ("decode_total_ns", decode_total),
                ("tpot_ns", decode_total // decode_steps),
                ("token_rate_tokens", decode_steps),
                ("token_rate_duration_ns", decode_total),
                ("total_ns", sum(step_durations)),
                ("pid", pid),
            ],
        )
    )
    lines.extend(
        [
            f"KV_CACHE_SUMMARY mode={policy} token_mode=greedy layers=28 tokens={tokens} "
            f"bytes={reserved} prior_key_vectors={prior_vectors} "
            f"prior_value_vectors={prior_vectors} "
            f"prior_key_bytes={prior_bytes} "
            f"prior_value_bytes={prior_bytes} path={cache_path} pid={pid}",
            f"FULL_MODEL_RSS phase=complete vm_size_kb=1300 rss_kb=750 hwm_kb=900 pid={pid}",
            # Unknown legacy output must be harmless to the Phase-7 namespace parser.
            "QNN backend diagnostic: legacy line allowed",
            f"FULL_MODEL_OK pid={pid}",
        ]
    )
    return "\n".join(lines)


def _with_current_attention_mode_fields(log: str) -> str:
    return log.replace(
        "dump_intermediates=0 input_ids=",
        "dump_intermediates=0 cpu_attention_algorithm=packed-online "
        "attention_shadow_reference=two-pass attention_shadow_sequences=none "
        "input_ids=",
        1,
    )


def _parse(manifest: dict[str, object], log: str) -> dict[str, object]:
    return parse_performance_log(
        manifest,
        log,
        policy="tq4-lm-wht",
        token_mode="greedy",
        decode_steps=8,
        output_dir="outputs/performance",
        cache_path="cache/performance.bin",
    )


def test_performance_parser_accepts_legacy_and_current_full_model_mode() -> None:
    manifest = _manifest()
    legacy = _performance_log(manifest)
    current = _with_current_attention_mode_fields(legacy)
    assert _parse(manifest, legacy) == _parse(manifest, current)
    with pytest.raises(RuntimeError, match="FULL_MODEL_MODE"):
        _parse(
            manifest,
            current.replace(
                "attention_shadow_sequences=none",
                "attention_shadow_sequences=16",
                1,
            ),
        )


def _provenance(run_count: int) -> dict[str, object]:
    return {
        "phase5_manifest_sha256": _hash("phase5"),
        "phase5_manifest_canonical_sha256": _hash("phase5-canonical"),
        "stage_provenance_sha256": _hash("stage-provenance"),
        "stage_files_sha256": _hash("stage-files"),
        "runner_source_sha256": _hash("runner-source"),
        "runner_binary_sha256": _hash("runner-binary"),
        "device": {
            "product_model": "SM-S948N",
            "soc_model": "SM8850",
            "build_fingerprint": "samsung/e3qks/e3q:16/BP2A/test:user/release-keys",
        },
        "cold_process_runs": True,
        "warmup_runs": 0,
        "measured_runs": run_count,
        "telemetry_sample_period_seconds": 1.0,
        "telemetry_observer_effect": "adb shell sampler outside runner process",
    }


def _qualification(passed: bool = False) -> dict[str, object]:
    return {
        "phase6_deployment_metrics_sha256": _hash("phase6-deployment"),
        "phase6_deployment_passed": passed,
        "deployment_phase5_manifest_sha256": _hash("phase5-canonical"),
        "accuracy_qualified": passed,
        "deployment_qualification_scope": DEPLOYMENT_QUALIFICATION_SCOPE,
        "benchmark_blocked": False,
    }


def _orchestrator() -> ModuleType:
    path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "history"
        / "phase2"
        / "scripts"
        / "performance.py"
    )
    spec = importlib.util.spec_from_file_location("phase2_performance_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _telemetry_rows(module: ModuleType) -> list[dict[str, object]]:
    pid = 4321
    start_ns = 100
    sample = {
        "schema_version": module.PHASE7_TELEMETRY_SCHEMA,
        "kind": "sample",
        "run_index": 0,
        "sequence": 0,
        "runner_pid": pid,
        "device_uptime_seconds": 10.0,
        "host_monotonic_ns": 110,
        "collector_duration_ns": 5,
        "battery": {
            "usb_powered": False,
            "status_raw": 2,
            "level_raw": 50,
            "voltage_mv_raw": 4000,
            "temperature_tenths_c_raw": 300,
            "current_now_ua_raw": -100,
            "charge_counter_uah_raw": 1_000,
        },
        "thermal": {
            "status": 0,
            "hal_current": [
                {"value_c": 30.0, "type": 0, "name": "CPU", "status": 0}
            ],
            "zones": [
                {
                    "zone": "thermal_zone0",
                    "type": "cpu-0",
                    "temp_millicelsius_raw": 30_000,
                }
            ],
            "cdsp_cooling": [
                {
                    "device": "cooling_device0",
                    "type": "cdsp",
                    "cur_state": 0,
                    "max_state": 10,
                }
            ],
        },
        "process_memory": {"vm_rss_kb": 100, "vm_hwm_kb": 200},
        "cpu": {
            "proc_stat": [1, 2, 3, 4],
            "scaling_cur_freq_khz": {"policy0": 1_000_000},
        },
    }
    return [
        {
            "schema_version": module.PHASE7_TELEMETRY_SCHEMA,
            "kind": "metadata",
            "run_index": 0,
            "runner_pid": pid,
            "sample_period_seconds": 1.0,
            "observer_effect": module.OBSERVER_EFFECT,
            "host_monotonic_start_ns": start_ns,
        },
        sample,
        {
            "schema_version": module.PHASE7_TELEMETRY_SCHEMA,
            "kind": "end",
            "run_index": 0,
            "runner_pid": pid,
            "runner_return_code": 0,
            "sample_count": 1,
            "host_monotonic_end_ns": 120,
            "host_elapsed_ns": 20,
        },
    ]


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def test_valid_single_process_run_parses_all_required_metrics():
    manifest = _manifest()
    run = _parse(manifest, _performance_log(manifest))

    assert run["model_loads"] == 1
    assert run["model_load"]["total_ns"] == 1500
    assert [step["name"] for step in run["steps"]] == [
        "prefill",
        *(f"decode_{index:03d}" for index in range(8)),
    ]
    for step in run["steps"]:
        assert (
            step["projection"]["calls"]
            + step["mlp"]["calls"]
            + step["lm_head"]["calls"]
        ) == PHASE7_HTP_CALLS_PER_STEP
        assert step["cpu_attention"]["calls"] == PHASE7_ATTENTION_CALLS_PER_STEP
        attention = step["cpu_attention"]
        component_total = sum(
            attention[name]
            for name in (
                "qk_norm_rope_ns",
                "score_key_ns",
                "value_ns",
                "append_ns",
                "commit_ns",
            )
        )
        # The outer wall time retains ABI validation/dispatch/bookkeeping that
        # intentionally is not attributed to one of the five kernel components.
        assert attention["total_ns"] > component_total
    assert run["latency"]["ttft_ns"] == run["steps"][0]["duration_ns"]
    assert run["latency"]["token_per_second"] > 0
    assert run["transfer"]["qnn_internal"] == "unobserved"
    assert run["kv"]["reserved_bytes"] > run["kv"]["active_payload_bytes"] > 0
    assert run["steps"][0]["cpu_attention"]["logical_read_bytes"] > 0
    assert run["memory"]["peak_vm_hwm_kb"] == 900
    validate_performance_run(run)


def test_current_cpu_attention_marker_matches_legacy_cpu_semantics():
    manifest = _manifest()
    legacy = _parse(manifest, _performance_log(manifest))
    current = _parse(
        manifest,
        _performance_log(manifest, attention_backend="cpu"),
    )

    assert legacy["attention_backend"] == current["attention_backend"] == "cpu"
    assert legacy["steps"] == current["steps"]
    assert all(step["htp_attention"] is None for step in current["steps"])


def test_current_htp_attention_marker_parses_and_aggregates_separately():
    manifest = _manifest()
    runs = [
        _parse(
            manifest,
            _performance_log(
                manifest,
                pid=pid,
                duration_offset=offset,
                attention_backend="htp",
            ),
        )
        for pid, offset in ((4321, 0), (4322, 1000))
    ]

    for run in runs:
        assert run["attention_backend"] == "htp"
        for step in run["steps"]:
            assert step["cpu_attention"] is None
            assert step["htp_attention"]["calls"] == PHASE7_ATTENTION_CALLS_PER_STEP
            # Canonical HTP builds do not carry the optional DSP breakdown.
            assert step["htp_attention"]["score_key_ns"] == 0
            assert step["htp_attention"]["value_ns"] == 0
        validate_performance_run(run)

    metrics = aggregate_performance_runs(
        runs,
        provenance=_provenance(2),
        qualification=_qualification(False),
    )
    assert metrics["attention_backend"] == "htp"
    assert metrics["aggregate"]["htp_attention_ns"]["count"] == 2
    assert metrics["aggregate"]["htp_attention_score_key_ns"]["sum"] == 0
    assert "cpu_attention_ns" not in metrics["aggregate"]
    validate_performance_metrics(metrics)


def test_current_attention_marker_rejects_cpu_mirror_and_mixed_backends():
    manifest = _manifest()
    htp_log = _performance_log(manifest, attention_backend="htp")
    with pytest.raises(RuntimeError, match="legacy CPU attention"):
        _parse(
            manifest,
            htp_log.replace("cpu_attention_calls=0", "cpu_attention_calls=28", 1),
        )

    cpu_log = _performance_log(manifest, attention_backend="cpu")
    with pytest.raises(RuntimeError, match="legacy mirror"):
        _parse(
            manifest,
            cpu_log.replace(
                "cpu_attention_score_key_ns=20",
                "cpu_attention_score_key_ns=21",
                1,
            ),
        )

    cpu_run = _parse(manifest, cpu_log)
    htp_run = _parse(
        manifest,
        _performance_log(
            manifest,
            pid=4322,
            attention_backend="htp",
        ),
    )
    with pytest.raises(ValueError, match="one protocol"):
        aggregate_performance_runs(
            [cpu_run, htp_run],
            provenance=_provenance(2),
            qualification=_qualification(False),
        )


@pytest.mark.parametrize("mutation", ("missing", "duplicate", "negative"))
def test_parser_rejects_missing_duplicate_and_negative_markers(mutation: str):
    manifest = _manifest()
    lines = _performance_log(manifest).splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith("PHASE7_STEP "))
    if mutation == "missing":
        lines.pop(index)
    elif mutation == "duplicate":
        lines.insert(index, lines[index])
    else:
        lines[index] = lines[index].replace("duration_ns=10000", "duration_ns=-1", 1)
    with pytest.raises((ValueError, RuntimeError)):
        _parse(manifest, "\n".join(lines))


def test_parser_rejects_wrong_counts_step_order_and_unknown_phase7_marker():
    manifest = _manifest()
    original = _performance_log(manifest)
    with pytest.raises(RuntimeError, match="projection call"):
        _parse(manifest, original.replace("projection_calls=112", "projection_calls=111", 1))

    lines = original.splitlines()
    indices = [i for i, line in enumerate(lines) if line.startswith("PHASE7_STEP ")]
    lines[indices[0]], lines[indices[1]] = lines[indices[1]], lines[indices[0]]
    with pytest.raises(RuntimeError, match="order/name"):
        _parse(manifest, "\n".join(lines))

    with pytest.raises(RuntimeError, match="unknown Phase-7"):
        _parse(manifest, original + "\nPHASE7_POWER watts=1")


def test_legacy_lines_are_allowed_but_completion_and_fallback_are_fail_closed():
    manifest = _manifest()
    log = _performance_log(manifest)
    legacy = log.replace(
        "QNN backend diagnostic: legacy line allowed",
        "HTP_GRAPH step=prefill layer=0 op=q_proj graph=legacy pid=4321",
    )
    assert _parse(manifest, legacy)["completed"] is True
    with pytest.raises(RuntimeError, match="FULL_MODEL_OK"):
        _parse(manifest, log.replace("FULL_MODEL_OK pid=4321", ""))
    with pytest.raises(RuntimeError, match="fallback"):
        _parse(manifest, log + "\nHOST_FALLBACK")


def test_nearest_rank_p50_p95_is_deterministic_and_rejects_invalid_inputs():
    values = list(range(10, 101, 10))
    assert nearest_rank(values, 0.50) == 50
    assert nearest_rank(values, 0.95) == 100
    with pytest.raises(ValueError):
        nearest_rank([], 0.5)
    with pytest.raises((TypeError, ValueError)):
        nearest_rank([1, float("nan")], 0.5)


def test_two_cold_runs_aggregate_pooled_tpot_components_and_false_qualification():
    manifest = _manifest()
    runs = [
        _parse(manifest, _performance_log(manifest, pid=4321, duration_offset=0)),
        _parse(manifest, _performance_log(manifest, pid=4322, duration_offset=1000)),
    ]
    metrics = aggregate_performance_runs(
        runs,
        provenance=_provenance(2),
        qualification=_qualification(False),
    )

    pooled = [value for run in runs for value in run["latency"]["decode_step_ns"]]
    assert metrics["aggregate"]["tpot_ns"]["count"] == 16
    assert metrics["aggregate"]["tpot_ns"]["p50"] == nearest_rank(pooled, 0.50)
    assert metrics["aggregate"]["tpot_ns"]["p95"] == nearest_rank(pooled, 0.95)
    assert metrics["aggregate"]["token_per_second"] == pytest.approx(
        len(pooled) * 1e9 / sum(pooled)
    )
    assert metrics["aggregate"]["htp_projection_execute_ns"]["count"] == 2
    assert metrics["aggregate"]["cpu_attention_without_commit_ns"]["count"] == 2
    assert metrics["qualification"]["accuracy_qualified"] is False
    assert metrics["complete"] is True
    validate_performance_metrics(metrics)

    tampered = copy.deepcopy(metrics)
    tampered["aggregate"]["ttft_ns"]["p50"] += 1
    with pytest.raises(ValueError, match="aggregate"):
        validate_performance_metrics(tampered)


def test_bool_as_int_extra_schema_and_qualification_disagreement_are_rejected():
    manifest = _manifest()
    run = _parse(manifest, _performance_log(manifest))
    broken = copy.deepcopy(run)
    broken["pid"] = True
    with pytest.raises(TypeError, match="bool"):
        validate_performance_run(broken)
    broken = copy.deepcopy(run)
    broken["unexpected"] = 1
    with pytest.raises(ValueError, match="fields differ"):
        validate_performance_run(broken)

    qualification = _qualification(False)
    qualification["accuracy_qualified"] = True
    with pytest.raises(ValueError, match="accuracy_qualified"):
        aggregate_performance_runs(
            [run, {**copy.deepcopy(run), "pid": 4322}],
            provenance=_provenance(2),
            qualification=qualification,
        )

    legacy = _qualification(False)
    legacy["phase6_passed"] = legacy.pop("phase6_deployment_passed")
    with pytest.raises(ValueError, match="fields differ"):
        aggregate_performance_runs(
            [run, {**copy.deepcopy(run), "pid": 4322}],
            provenance=_provenance(2),
            qualification=legacy,
        )


def test_schema_contract_explicitly_contains_provenance_and_qualification():
    assert PHASE7_SCHEMA_CONTRACT["schema_version"] == 4
    assert PHASE7_SCHEMA_CONTRACT["attention_backends"] == PHASE7_ATTENTION_BACKENDS
    assert "runner_binary_sha256" in PHASE7_SCHEMA_CONTRACT["provenance_fields"]
    assert "accuracy_qualified" in PHASE7_SCHEMA_CONTRACT["qualification_fields"]
    assert (
        "phase6_deployment_metrics_sha256"
        in PHASE7_SCHEMA_CONTRACT["qualification_fields"]
    )
    assert (
        "deployment_qualification_scope"
        in PHASE7_SCHEMA_CONTRACT["qualification_fields"]
    )
    assert (
        "deployment_phase5_manifest_sha256"
        in PHASE7_SCHEMA_CONTRACT["qualification_fields"]
    )
    assert (
        "phase6_metrics_sha256"
        not in PHASE7_SCHEMA_CONTRACT["qualification_fields"]
    )


def test_orchestrator_qualification_uses_only_validated_deployment_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = _orchestrator()
    assert module.validate_deployment_qualification is validate_deployment_qualification
    metrics_path = tmp_path / "phase6_deployment_metrics.json"
    phase5_sha256 = _hash("phase5")
    deployment = {
        "scope": DEPLOYMENT_QUALIFICATION_SCOPE,
        "bindings": {
            "phase5_manifest_sha256": phase5_sha256,
            "evaluator_source_sha256": (
                module._deployment_evaluator_source_sha256()
            ),
        },
        "passed": False,
    }
    metrics_path.write_text(json.dumps(deployment))
    validated: list[dict[str, object]] = []
    monkeypatch.setattr(
        module,
        "validate_deployment_qualification",
        lambda value: validated.append(value),
    )

    qualification, source = module._qualification(
        tmp_path, phase5_manifest_sha256=phase5_sha256
    )

    assert validated == [deployment]
    assert qualification == {
        "phase6_deployment_metrics_sha256": module.sha256_file(metrics_path),
        "phase6_deployment_passed": False,
        "deployment_phase5_manifest_sha256": phase5_sha256,
        "deployment_qualification_scope": DEPLOYMENT_QUALIFICATION_SCOPE,
        "benchmark_blocked": False,
        "accuracy_qualified": False,
    }
    assert source["path"] == str(metrics_path.resolve())
    assert source["sha256"] == qualification["phase6_deployment_metrics_sha256"]

    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "phase6_metrics.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="deployment metrics"):
        module._qualification(
            legacy_dir, phase5_manifest_sha256=phase5_sha256
        )

    with pytest.raises(RuntimeError, match="another Phase-5 manifest"):
        module._qualification(
            tmp_path, phase5_manifest_sha256=_hash("other-phase5")
        )

    deployment["passed"] = 0
    metrics_path.write_text(json.dumps(deployment))
    with pytest.raises(TypeError, match="must be a boolean"):
        module._qualification(
            tmp_path, phase5_manifest_sha256=phase5_sha256
        )

    deployment["passed"] = False
    deployment["bindings"]["evaluator_source_sha256"] = _hash("stale")
    metrics_path.write_text(json.dumps(deployment))
    with pytest.raises(RuntimeError, match="evaluator source changed"):
        module._qualification(
            tmp_path, phase5_manifest_sha256=phase5_sha256
        )


def test_orchestrator_rejects_bf16_metrics_as_deployment_qualification(
    tmp_path: Path,
):
    module = _orchestrator()
    (tmp_path / "phase6_deployment_metrics.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scope": "qwen3_1_7b_s26_end_to_end_correctness",
                "passed": False,
            }
        )
    )

    with pytest.raises(ValueError, match="deployment qualification contract"):
        module._qualification(
            tmp_path, phase5_manifest_sha256=_hash("phase5")
        )


def test_orchestrator_index_rejects_legacy_field_and_schema(
    tmp_path: Path,
):
    module = _orchestrator()
    assert module.PHASE7_INDEX_SCHEMA == 2
    assert module.PHASE7_TELEMETRY_SCHEMA == 1
    assert (
        "src/turboquant_qnn/runtime/deployment_correctness.py"
        in module._source_hashes()
    )
    index = {
        "schema_version": module.PHASE7_INDEX_SCHEMA,
        "scope": module.PHASE7_SCOPE,
        "schedule": {},
        "source_sha256": {},
        "phase6_metrics_source": {},
        "provenance": {},
        "qualification": {},
        "runs": [],
    }
    index_path = tmp_path / "performance_index.json"
    index_path.write_text(json.dumps(index))

    with pytest.raises(ValueError, match="index fields differ"):
        module._verify_index(
            tmp_path,
            tmp_path / "phase5",
            tmp_path / "phase6",
            tmp_path / "stage",
            "/data/local/tmp/turboquant-phase2-full-model",
        )

    index["phase6_deployment_metrics_source"] = index.pop(
        "phase6_metrics_source"
    )
    index["schema_version"] = module.PHASE7_INDEX_SCHEMA - 1
    index_path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="index schema/scope differs"):
        module._verify_index(
            tmp_path,
            tmp_path / "phase5",
            tmp_path / "phase6",
            tmp_path / "stage",
            "/data/local/tmp/turboquant-phase2-full-model",
        )


def test_orchestrator_provenance_uses_canonical_native_source_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = _orchestrator()
    manifest = {"schema_version": 1}
    manifest_path = tmp_path / "manifest.json"
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    manifest_path.write_text(json.dumps(manifest))
    (stage_dir / "stage_provenance.json").write_text("{}\n")
    (stage_dir / "phase2_full_model").write_bytes(b"runner")
    native_digest = _hash("cpp-and-public-header")
    monkeypatch.setattr(
        module,
        "full_model_native_source_sha256",
        lambda _root: native_digest,
    )

    provenance = module._provenance(
        manifest,
        manifest_path,
        stage_dir,
        {"files": {"phase2_full_model": _hash("runner")}},
        {
            "product_model": "SM-S948N",
            "soc_model": "SM8850",
            "build_fingerprint": "fingerprint",
        },
        measured_runs=2,
        telemetry_period_seconds=1.0,
    )
    assert provenance["runner_source_sha256"] == native_digest


def test_orchestrator_runner_command_is_one_fresh_native_performance_process():
    module = _orchestrator()
    command, output_dir, cache_path = module._runner_command(
        "/data/local/tmp/turboquant-phase2-full-model", 2, 8
    )

    assert command.count("exec ./phase2_full_model ") == 1
    assert "--performance 1" in command
    assert "--dump-intermediates 0" in command
    assert "--kv-mode tq4-lm-wht --token-mode greedy" in command
    assert "--decode-steps 8" in command
    assert "rm -rf phase7/run_002" in command
    assert output_dir == "phase7/run_002/outputs"
    assert cache_path == "phase7/run_002/cache.bin"


def test_orchestrator_telemetry_jsonl_accepts_exact_schema(tmp_path: Path):
    module = _orchestrator()
    path = tmp_path / "telemetry.jsonl"
    _write_jsonl(path, _telemetry_rows(module))

    samples, summary = module._read_telemetry(path, run_index=0, expected_pid=4321)

    assert len(samples) == 1
    assert summary["sample_count"] == 1
    assert summary["observed_vm_hwm_kb_max"] == 200
    assert summary["power_available"] is True


@pytest.mark.parametrize(
    "mutation",
    ("boolean_period", "nested_extra", "non_monotonic_sample", "wrong_elapsed"),
)
def test_orchestrator_telemetry_jsonl_is_fail_closed(
    tmp_path: Path, mutation: str
):
    module = _orchestrator()
    rows = _telemetry_rows(module)
    if mutation == "boolean_period":
        rows[0]["sample_period_seconds"] = True
    elif mutation == "nested_extra":
        rows[1]["battery"]["unexpected"] = "must be rejected"
    elif mutation == "non_monotonic_sample":
        rows[1]["host_monotonic_ns"] = rows[0]["host_monotonic_start_ns"]
    else:
        rows[-1]["host_elapsed_ns"] = 19
    path = tmp_path / f"{mutation}.jsonl"
    _write_jsonl(path, rows)

    with pytest.raises((TypeError, ValueError, RuntimeError)):
        module._read_telemetry(path, run_index=0, expected_pid=4321)
