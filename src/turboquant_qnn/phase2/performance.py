"""Fail-closed Phase-7 performance log and metric contracts.

The native runner is the only timing source.  This module performs no adb,
device, model, or power work: it validates one cold-process run log and
deterministically aggregates independently measured runs.  All native timing
values are integer nanoseconds.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import TypeVar

from .deployment_correctness import DEPLOYMENT_QUALIFICATION_SCOPE


PHASE7_LOG_SCHEMA = 3
PHASE7_METRICS_SCHEMA = 4
PHASE7_SCOPE = "qwen3_1_7b_s26_cold_process_performance"
PHASE7_RUN_SCOPE = PHASE7_SCOPE + "_run"
PHASE7_POLICIES = ("fp16", "tq4-lm-wht")
PHASE7_TOKEN_MODES = ("teacher", "greedy")
PHASE7_ATTENTION_BACKENDS = ("cpu", "htp")
PHASE7_TOKEN_MODE = "greedy"
PHASE7_DECODE_STEPS = 8
PHASE7_MEASURED_RUNS = 3
PHASE7_MIN_MEASURED_RUNS = 2
PHASE7_LAYERS = 28
PHASE7_HTP_CALLS_PER_STEP = 197
PHASE7_PROJECTION_CALLS_PER_STEP = 112
PHASE7_MLP_CALLS_PER_STEP = 84
PHASE7_LM_HEAD_CALLS_PER_STEP = 1
PHASE7_ATTENTION_CALLS_PER_STEP = 28

PHASE7_PROVENANCE_FIELDS = frozenset(
    {
        "phase5_manifest_sha256",
        "phase5_manifest_canonical_sha256",
        "stage_provenance_sha256",
        "stage_files_sha256",
        "runner_source_sha256",
        "runner_binary_sha256",
        "device",
        "cold_process_runs",
        "warmup_runs",
        "measured_runs",
        "telemetry_sample_period_seconds",
        "telemetry_observer_effect",
    }
)
PHASE7_QUALIFICATION_FIELDS = frozenset(
    {
        "phase6_deployment_metrics_sha256",
        "phase6_deployment_passed",
        "deployment_phase5_manifest_sha256",
        "accuracy_qualified",
        "deployment_qualification_scope",
        "benchmark_blocked",
    }
)
PHASE7_SCHEMA_CONTRACT = {
    "schema_version": PHASE7_METRICS_SCHEMA,
    "scope": PHASE7_SCOPE,
    "attention_backends": PHASE7_ATTENTION_BACKENDS,
    "provenance_fields": tuple(sorted(PHASE7_PROVENANCE_FIELDS)),
    "qualification_fields": tuple(sorted(PHASE7_QUALIFICATION_FIELDS)),
}

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_STEP_RE = re.compile(r"prefill|decode_\d{3}\Z")
_FULL_PID_RE = re.compile(r"^FULL_MODEL_PID pid=(\d+)$")
_FULL_MODE_RE = re.compile(
    r"^FULL_MODEL_MODE kv_mode=(fp16|tq4-lm-wht) token_mode=(teacher|greedy) "
    r"decode_steps=(\d+) dump_intermediates=([01]) "
    r"(?:cpu_attention_algorithm=(two-pass|packed-online) "
    r"attention_shadow_reference=(two-pass|packed-online) "
    r"attention_shadow_sequences=(\S+) )?"
    r"input_ids=(\S+) output_dir=(\S+) cache_path=(\S+) pid=(\d+)$"
)
_RSS_RE = re.compile(
    r"^FULL_MODEL_RSS phase=(\S+) vm_size_kb=(\d+) rss_kb=(\d+) "
    r"hwm_kb=(\d+) pid=(\d+)$"
)
_KV_SUMMARY_RE = re.compile(
    r"^KV_CACHE_SUMMARY mode=(fp16|tq4-lm-wht) token_mode=(teacher|greedy) "
    r"layers=(\d+) tokens=(\d+) bytes=(\d+) prior_key_vectors=(\d+) "
    r"prior_value_vectors=(\d+) prior_key_bytes=(\d+) prior_value_bytes=(\d+) "
    r"path=(\S+) pid=(\d+)$"
)

_MODE_KEYS = (
    "performance",
    "clock",
    "unit",
    "prefill_tokens",
    "decode_steps",
    "kv_mode",
    "token_mode",
    "pid",
)
_MODEL_LOAD_KEYS = (
    "main_to_assets_resident_ns",
    "resident_touch_ns",
    "qnn_init_ns",
    "context_load_ns",
    "inventory_ns",
    "total_ns",
    "pid",
)
_STEP_KEYS_BASE = (
    "step",
    "rows",
    "duration_ns",
    "projection_calls",
    "projection_prepare_ns",
    "projection_execute_ns",
    "projection_recover_ns",
    "projection_native_input_bytes",
    "projection_native_output_bytes",
    "mlp_calls",
    "mlp_prepare_ns",
    "mlp_execute_ns",
    "mlp_recover_ns",
    "mlp_native_input_bytes",
    "mlp_native_output_bytes",
    "lm_head_calls",
    "lm_head_prepare_ns",
    "lm_head_execute_ns",
    "lm_head_recover_ns",
    "lm_head_native_input_bytes",
    "lm_head_native_output_bytes",
)
_ATTENTION_KEYS = (
    "attention_backend",
    "attention_calls",
    "attention_qk_norm_rope_ns",
    "attention_score_key_ns",
    "attention_value_ns",
    "attention_append_ns",
    "attention_commit_ns",
    "attention_total_ns",
    "attention_logical_read_bytes",
    "attention_logical_append_bytes",
)
_LEGACY_CPU_ATTENTION_KEYS = (
    "cpu_attention_calls",
    "cpu_attention_qk_norm_rope_ns",
    "cpu_attention_score_key_ns",
    "cpu_attention_value_ns",
    "cpu_attention_append_ns",
    "cpu_attention_commit_ns",
    "cpu_attention_total_ns",
    "cpu_attention_logical_read_bytes",
    "cpu_attention_logical_append_bytes",
)
_STEP_KEYS_LEGACY = (
    *_STEP_KEYS_BASE,
    *_LEGACY_CPU_ATTENTION_KEYS,
    "pid",
)
_STEP_KEYS_CURRENT = (
    *_STEP_KEYS_BASE,
    *_ATTENTION_KEYS,
    *_LEGACY_CPU_ATTENTION_KEYS,
    "pid",
)
_KV_MEMORY_KEYS = (
    "reserved_bytes",
    "active_payload_bytes",
    "logical_vector_bytes",
    "tokens",
    "flush_ns",
    "pid",
)
_TRANSFER_SCOPE_KEYS = ("qnn_internal", "hardware_traffic", "pid")
_RUN_MARKER_KEYS = (
    "ttft_ns",
    "decode_tokens",
    "decode_total_ns",
    "tpot_ns",
    "token_rate_tokens",
    "token_rate_duration_ns",
    "total_ns",
    "pid",
)
_PHASE7_KEYS = {
    "PHASE7_MODE": _MODE_KEYS,
    "PHASE7_MODEL_LOAD": _MODEL_LOAD_KEYS,
    "PHASE7_STEP": _STEP_KEYS_CURRENT,
    "PHASE7_KV_MEMORY": _KV_MEMORY_KEYS,
    "PHASE7_TRANSFER_SCOPE": _TRANSFER_SCOPE_KEYS,
    "PHASE7_RUN": _RUN_MARKER_KEYS,
}

_RUN_FIELDS = frozenset(
    {
        "schema_version",
        "scope",
        "policy",
        "token_mode",
        "attention_backend",
        "pid",
        "performance",
        "model_loads",
        "prefill_tokens",
        "decode_steps",
        "model_load",
        "steps",
        "latency",
        "transfer",
        "kv",
        "memory",
        "host_fallback",
        "completed",
    }
)
_MODEL_LOAD_FIELDS = frozenset(_MODEL_LOAD_KEYS[:-1])
_STEP_FIELDS = frozenset(
    {
        "name",
        "rows",
        "duration_ns",
        "projection",
        "mlp",
        "lm_head",
        "attention_backend",
        "cpu_attention",
        "htp_attention",
    }
)
_HTP_GROUP_FIELDS = frozenset(
    {"calls", "prepare_ns", "execute_ns", "recover_ns", "native_input_bytes", "native_output_bytes"}
)
_ATTENTION_FIELDS = frozenset(
    {
        "calls",
        "qk_norm_rope_ns",
        "score_key_ns",
        "value_ns",
        "append_ns",
        "commit_ns",
        "total_ns",
        "logical_read_bytes",
        "logical_append_bytes",
    }
)
_LATENCY_FIELDS = frozenset(
    {"ttft_ns", "decode_step_ns", "decode_total_ns", "tpot_ns", "total_ns", "token_per_second"}
)
_TRANSFER_FIELDS = frozenset(
    {
        "accounting_kind",
        "cpu_to_htp_calls",
        "cpu_to_htp_native_bytes",
        "htp_to_cpu_calls",
        "htp_to_cpu_native_bytes",
        "prepare_ns",
        "execute_ns",
        "recover_ns",
        "qnn_internal",
        "hardware_traffic",
    }
)
_KV_FIELDS = frozenset(
    {
        "reserved_bytes",
        "active_payload_bytes",
        "logical_vector_bytes",
        "tokens",
        "logical_read_bytes",
        "logical_append_bytes",
        "flush_ns",
    }
)
_MEMORY_FIELDS = frozenset({"samples", "peak_vm_hwm_kb"})
_MEMORY_SAMPLE_FIELDS = frozenset({"phase", "vm_size_kb", "rss_kb", "hwm_kb"})
_METRICS_FIELDS = frozenset(
    {
        "schema_version",
        "scope",
        "provenance",
        "qualification",
        "policy",
        "token_mode",
        "attention_backend",
        "prefill_tokens",
        "decode_steps",
        "runs",
        "aggregate",
        "complete",
    }
)


T = TypeVar("T", int, float)


def _mapping(value: object, *, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    return value


def _exact_fields(value: Mapping[str, object], expected: frozenset[str], *, label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} fields differ: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def _integer(value: object, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer, not bool or another type")
    if value < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    return value


def _positive_integer(value: object, *, label: str) -> int:
    return _integer(value, label=label, minimum=1)


def _boolean(value: object, *, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be boolean")
    return value


def _finite_number(value: object, *, label: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric, not bool or another type")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        raise ValueError(f"{label} must be finite{' and positive' if positive else ''}")
    return result


def _string(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{label} must be a non-empty string")
    return value


def _sha256(value: object, *, label: str) -> str:
    text = _string(value, label=label)
    if _SHA256_RE.fullmatch(text) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return text


def nearest_rank(values: Iterable[T], quantile: float) -> T:
    """Return an observed nearest-rank percentile without interpolation."""

    samples = list(values)
    if not samples:
        raise ValueError("nearest-rank percentile requires at least one sample")
    for index, value in enumerate(samples):
        _finite_number(value, label=f"values[{index}]")
    q = _finite_number(quantile, label="quantile", positive=True)
    if q > 1.0:
        raise ValueError("quantile must be in (0, 1]")
    ordered = sorted(samples)
    return ordered[math.ceil(q * len(ordered)) - 1]


def _distribution(values: Sequence[int], *, label: str) -> dict[str, object]:
    checked = [_positive_integer(value, label=f"{label}[{index}]") for index, value in enumerate(values)]
    if not checked:
        raise ValueError(f"{label} cannot be empty")
    total = sum(checked)
    return {
        "count": len(checked),
        "min": min(checked),
        "max": max(checked),
        "mean": total / len(checked),
        "p50": nearest_rank(checked, 0.50),
        "p95": nearest_rank(checked, 0.95),
        "sum": total,
    }


def _nonnegative_distribution(
    values: Sequence[int], *, label: str
) -> dict[str, object]:
    """Distribution for optional HTP DSP component counters.

    Canonical (uninstrumented) HTP attention runs intentionally report zero
    for QK/PV subcomponents while retaining positive end-to-end attention
    time.  Zero is therefore measured/unsupported attribution, not a missing
    sample.
    """

    checked = [
        _integer(value, label=f"{label}[{index}]")
        for index, value in enumerate(values)
    ]
    if not checked:
        raise ValueError(f"{label} cannot be empty")
    total = sum(checked)
    return {
        "count": len(checked),
        "min": min(checked),
        "max": max(checked),
        "mean": total / len(checked),
        "p50": nearest_rank(checked, 0.50),
        "p95": nearest_rank(checked, 0.95),
        "sum": total,
    }


def _ordered_fields(line: str, prefix: str, keys: tuple[str, ...]) -> dict[str, str]:
    parts = line.split()
    if not parts or parts[0] != prefix:
        raise ValueError(f"malformed {prefix} marker")
    result: dict[str, str] = {}
    actual_keys: list[str] = []
    for token in parts[1:]:
        key, separator, value = token.partition("=")
        if not separator or not key or not value or key in result:
            raise ValueError(f"malformed {prefix} field: {token!r}")
        actual_keys.append(key)
        result[key] = value
    if tuple(actual_keys) != keys:
        raise ValueError(
            f"{prefix} field order/coverage differs: expected={keys}, actual={tuple(actual_keys)}"
        )
    return result


def _ordered_fields_one_of(
    line: str,
    prefix: str,
    key_sets: tuple[tuple[str, ...], ...],
) -> dict[str, str]:
    """Parse one marker whose field contract has explicit legacy variants.

    Phase-4 extended ``PHASE7_STEP`` with backend-neutral attention fields,
    while retaining the old ``cpu_attention_*`` fields in the native log for
    auditability.  Accepting only these two complete ordered contracts keeps
    old CPU logs readable without making the Phase-7 namespace permissive.
    """

    parts = line.split()
    if not parts or parts[0] != prefix:
        raise ValueError(f"malformed {prefix} marker")
    actual_keys = tuple(token.partition("=")[0] for token in parts[1:])
    for keys in key_sets:
        if actual_keys == keys:
            return _ordered_fields(line, prefix, keys)
    raise ValueError(
        f"{prefix} field order/coverage differs: expected one of={key_sets}, "
        f"actual={actual_keys}"
    )


def _text_uint(fields: Mapping[str, str], key: str, *, positive: bool = False) -> int:
    text = fields[key]
    if re.fullmatch(r"0|[1-9]\d*", text) is None:
        raise ValueError(f"{key} must be an unsigned canonical integer")
    value = int(text)
    if positive and value == 0:
        raise ValueError(f"{key} must be positive")
    return value


def _shape_elements(value: object, *, label: str) -> int:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty dimension list")
    product = 1
    for index, dimension in enumerate(value):
        product *= _positive_integer(dimension, label=f"{label}[{index}]")
    return product


def _graph_native_bytes(
    manifest: Mapping[str, object], shape: str, group: str
) -> tuple[int, int]:
    graphs = _mapping(manifest.get("graphs"), label="manifest.graphs")
    if group == "projection":
        names = ("q_proj", "k_proj", "v_proj", "o_proj")
    elif group == "mlp":
        names = ("gate_proj", "up_proj", "down_proj")
    elif group == "lm_head":
        names = ("lm_head",)
    else:
        raise AssertionError(group)
    input_bytes = 0
    output_bytes = 0
    if group == "lm_head":
        keys = (f"{shape}/lm_head",)
    else:
        keys = tuple(
            f"{shape}/layers/{layer:03d}/{name}"
            for layer in range(PHASE7_LAYERS)
            for name in names
        )
    for key in keys:
        graph = _mapping(graphs.get(key), label=f"manifest.graphs[{key}]")
        input_bytes += 2 * _shape_elements(
            graph.get("input_dimensions"), label=f"manifest.graphs[{key}].input_dimensions"
        )
        output_bytes += 2 * _shape_elements(
            graph.get("output_dimensions"), label=f"manifest.graphs[{key}].output_dimensions"
        )
    return input_bytes, output_bytes


def _manifest_geometry(manifest: Mapping[str, object]) -> tuple[int, int, int]:
    model = _mapping(manifest.get("model"), label="manifest.model")
    layers = _positive_integer(model.get("num_hidden_layers"), label="model.num_hidden_layers")
    query_heads = _positive_integer(model.get("num_attention_heads"), label="model.num_attention_heads")
    kv_heads = _positive_integer(model.get("num_key_value_heads"), label="model.num_key_value_heads")
    head_dim = _positive_integer(model.get("head_dim"), label="model.head_dim")
    if layers != PHASE7_LAYERS or query_heads % kv_heads != 0:
        raise ValueError("manifest does not have the pinned 28-layer GQA geometry")
    return query_heads, kv_heads, head_dim


def _parse_model_load(fields: Mapping[str, str], *, pid: int) -> dict[str, int]:
    if _text_uint(fields, "pid", positive=True) != pid:
        raise RuntimeError("PHASE7_MODEL_LOAD uses another PID")
    values = {
        key: _text_uint(fields, key, positive=True)
        for key in _MODEL_LOAD_KEYS[:-2]
    }
    total = _text_uint(fields, "total_ns", positive=True)
    if total != sum(values.values()):
        raise RuntimeError("PHASE7_MODEL_LOAD total differs from its five components")
    return {**values, "total_ns": total}


def _parse_htp_group(
    fields: Mapping[str, str],
    prefix: str,
    *,
    expected_calls: int,
    expected_bytes: tuple[int, int],
) -> dict[str, int]:
    calls = _text_uint(fields, f"{prefix}_calls", positive=True)
    if calls != expected_calls:
        raise RuntimeError(f"{prefix} call count differs: expected={expected_calls}, actual={calls}")
    result = {
        "calls": calls,
        "prepare_ns": _text_uint(fields, f"{prefix}_prepare_ns", positive=True),
        "execute_ns": _text_uint(fields, f"{prefix}_execute_ns", positive=True),
        "recover_ns": _text_uint(fields, f"{prefix}_recover_ns", positive=True),
        "native_input_bytes": _text_uint(fields, f"{prefix}_native_input_bytes", positive=True),
        "native_output_bytes": _text_uint(fields, f"{prefix}_native_output_bytes", positive=True),
    }
    if (result["native_input_bytes"], result["native_output_bytes"]) != expected_bytes:
        raise RuntimeError(f"{prefix} native byte accounting differs from graph shapes")
    return result


def _parse_step(
    manifest: Mapping[str, object],
    fields: Mapping[str, str],
    *,
    index: int,
    pid: int,
    prefill_tokens: int,
    policy: str,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
) -> dict[str, object]:
    expected_name = "prefill" if index == 0 else f"decode_{index - 1:03d}"
    if fields["step"] != expected_name or _STEP_RE.fullmatch(fields["step"]) is None:
        raise RuntimeError("PHASE7_STEP order/name differs")
    if _text_uint(fields, "pid", positive=True) != pid:
        raise RuntimeError("PHASE7_STEP uses another PID")
    expected_rows = prefill_tokens if index == 0 else 1
    rows = _text_uint(fields, "rows", positive=True)
    if rows != expected_rows:
        raise RuntimeError(f"PHASE7_STEP rows differ for {expected_name}")
    shape = "prefill" if index == 0 else "decode"
    projection = _parse_htp_group(
        fields,
        "projection",
        expected_calls=PHASE7_PROJECTION_CALLS_PER_STEP,
        expected_bytes=_graph_native_bytes(manifest, shape, "projection"),
    )
    mlp = _parse_htp_group(
        fields,
        "mlp",
        expected_calls=PHASE7_MLP_CALLS_PER_STEP,
        expected_bytes=_graph_native_bytes(manifest, shape, "mlp"),
    )
    lm_head = _parse_htp_group(
        fields,
        "lm_head",
        expected_calls=PHASE7_LM_HEAD_CALLS_PER_STEP,
        expected_bytes=_graph_native_bytes(manifest, shape, "lm_head"),
    )
    current_marker = "attention_backend" in fields
    attention_backend = fields.get("attention_backend", "cpu")
    if attention_backend not in PHASE7_ATTENTION_BACKENDS:
        raise RuntimeError("PHASE7_STEP attention backend is unsupported")
    attention_prefix = "attention" if current_marker else "cpu_attention"
    attention_calls = _text_uint(
        fields, f"{attention_prefix}_calls", positive=True
    )
    if attention_calls != PHASE7_ATTENTION_CALLS_PER_STEP:
        raise RuntimeError("attention call count must be exactly 28 per step")
    attention = {
        "calls": attention_calls,
        "qk_norm_rope_ns": _text_uint(
            fields, f"{attention_prefix}_qk_norm_rope_ns"
        ),
        "score_key_ns": _text_uint(fields, f"{attention_prefix}_score_key_ns"),
        "value_ns": _text_uint(fields, f"{attention_prefix}_value_ns"),
        "append_ns": _text_uint(fields, f"{attention_prefix}_append_ns"),
        "commit_ns": _text_uint(fields, f"{attention_prefix}_commit_ns"),
        "total_ns": _text_uint(
            fields, f"{attention_prefix}_total_ns", positive=True
        ),
        "logical_read_bytes": _text_uint(
            fields, f"{attention_prefix}_logical_read_bytes"
        ),
        "logical_append_bytes": _text_uint(
            fields, f"{attention_prefix}_logical_append_bytes", positive=True
        ),
    }
    if attention_backend == "cpu" and any(
        attention[field] == 0
        for field in (
            "qk_norm_rope_ns",
            "score_key_ns",
            "value_ns",
            "append_ns",
            "commit_ns",
        )
    ):
        raise RuntimeError("CPU attention timing components must be positive")
    if current_marker:
        legacy_cpu = {
            "calls": _text_uint(fields, "cpu_attention_calls"),
            "qk_norm_rope_ns": _text_uint(
                fields, "cpu_attention_qk_norm_rope_ns"
            ),
            "score_key_ns": _text_uint(fields, "cpu_attention_score_key_ns"),
            "value_ns": _text_uint(fields, "cpu_attention_value_ns"),
            "append_ns": _text_uint(fields, "cpu_attention_append_ns"),
            "commit_ns": _text_uint(fields, "cpu_attention_commit_ns"),
            "total_ns": _text_uint(fields, "cpu_attention_total_ns"),
            "logical_read_bytes": _text_uint(
                fields, "cpu_attention_logical_read_bytes"
            ),
            "logical_append_bytes": _text_uint(
                fields, "cpu_attention_logical_append_bytes"
            ),
        }
        if attention_backend == "cpu" and legacy_cpu != attention:
            raise RuntimeError(
                "new CPU attention fields differ from their legacy mirror"
            )
        if attention_backend == "htp" and any(legacy_cpu.values()):
            raise RuntimeError(
                "HTP attention log reports non-zero legacy CPU attention"
            )
    component_total = sum(
        attention[name]
        for name in ("qk_norm_rope_ns", "score_key_ns", "value_ns", "append_ns", "commit_ns")
    )
    if attention["total_ns"] < component_total:
        raise RuntimeError("attention total is smaller than its five components")
    vector_bytes = head_dim * 2 if policy == "fp16" else head_dim // 2 + 2
    # CURRENT_PACKED means the append kernel stores this step before the
    # cache-only attention kernel runs.  Prefill row r reads positions
    # [0, r], while an M=1 decode reads the full sequence including the token
    # appended for that call.
    cache_positions = (
        rows * (rows + 1) // 2 if index == 0 else prefill_tokens + index
    )
    expected_read = (
        cache_positions * query_heads * 2 * vector_bytes * PHASE7_LAYERS
    )
    expected_append = rows * kv_heads * 2 * vector_bytes * PHASE7_LAYERS
    if attention["logical_read_bytes"] != expected_read:
        raise RuntimeError("attention logical read bytes differ from KV geometry")
    if attention["logical_append_bytes"] != expected_append:
        raise RuntimeError("attention logical append bytes differ from KV geometry")
    duration = _text_uint(fields, "duration_ns", positive=True)
    timed_components = attention["total_ns"] + sum(
        group[field]
        for group in (projection, mlp, lm_head)
        for field in ("prepare_ns", "execute_ns", "recover_ns")
    )
    if timed_components > duration:
        raise RuntimeError("PHASE7_STEP components exceed its wall duration")
    return {
        "name": expected_name,
        "rows": rows,
        "duration_ns": duration,
        "projection": projection,
        "mlp": mlp,
        "lm_head": lm_head,
        "attention_backend": attention_backend,
        "cpu_attention": attention if attention_backend == "cpu" else None,
        "htp_attention": attention if attention_backend == "htp" else None,
    }


def _step_attention(step: Mapping[str, object]) -> Mapping[str, object]:
    backend = step.get("attention_backend")
    if backend not in PHASE7_ATTENTION_BACKENDS:
        raise ValueError("step attention backend is unsupported")
    selected = step.get(f"{backend}_attention")
    other_backend = "htp" if backend == "cpu" else "cpu"
    if step.get(f"{other_backend}_attention") is not None:
        raise ValueError("step records metrics for both attention backends")
    return _mapping(selected, label=f"{backend}_attention")


def _parse_memory(log: str, *, pid: int) -> dict[str, object]:
    matches = [match for line in log.splitlines() if (match := _RSS_RE.fullmatch(line))]
    expected_phases = ("resident_vectors", "qnn_contexts", "complete")
    if len(matches) != len(expected_phases):
        raise RuntimeError("FULL_MODEL_RSS sample coverage differs")
    samples: list[dict[str, object]] = []
    high_water: list[int] = []
    for match, phase in zip(matches, expected_phases, strict=True):
        if match.group(1) != phase or int(match.group(5)) != pid:
            raise RuntimeError("FULL_MODEL_RSS phase/PID differs")
        vm_size, rss, hwm = (int(match.group(index)) for index in range(2, 5))
        if min(vm_size, rss, hwm) <= 0 or rss > vm_size or rss > hwm:
            raise RuntimeError("FULL_MODEL_RSS values are invalid")
        samples.append({"phase": phase, "vm_size_kb": vm_size, "rss_kb": rss, "hwm_kb": hwm})
        high_water.append(hwm)
    if high_water != sorted(high_water):
        raise RuntimeError("VmHWM must be non-decreasing")
    return {"samples": samples, "peak_vm_hwm_kb": max(high_water)}


def parse_performance_log(
    manifest: Mapping[str, object],
    log: str,
    *,
    policy: str,
    token_mode: str,
    decode_steps: int,
    output_dir: str | None = None,
    cache_path: str | None = None,
) -> dict[str, object]:
    """Validate and summarize one ``--performance 1`` cold-process run log."""

    if not isinstance(log, str):
        raise TypeError("performance log must be text")
    if policy not in PHASE7_POLICIES or token_mode not in PHASE7_TOKEN_MODES:
        raise ValueError("unsupported Phase-7 policy or token mode")
    decode_steps = _positive_integer(decode_steps, label="decode_steps")
    if "HOST_" in log or "FALLBACK" in log:
        raise RuntimeError("performance log contains a forbidden fallback marker")
    lines = log.splitlines()
    pid_matches = [match for line in lines if (match := _FULL_PID_RE.fullmatch(line))]
    if len(pid_matches) != 1:
        raise RuntimeError("expected exactly one FULL_MODEL_PID marker")
    pid = int(pid_matches[0].group(1))
    if pid <= 0:
        raise RuntimeError("FULL_MODEL_PID must be positive")
    mode_matches = [match for line in lines if (match := _FULL_MODE_RE.fullmatch(line))]
    if len(mode_matches) != 1:
        raise RuntimeError("expected exactly one legacy FULL_MODEL_MODE marker")
    legacy_mode = mode_matches[0]
    current_mode = legacy_mode.group(5) is not None
    cpu_algorithm = legacy_mode.group(5) if current_mode else "two-pass"
    shadow_reference = legacy_mode.group(6) if current_mode else "two-pass"
    shadow_sequences = legacy_mode.group(7) if current_mode else "none"
    if (
        legacy_mode.group(1) != policy
        or legacy_mode.group(2) != token_mode
        or int(legacy_mode.group(3)) != decode_steps
        or int(legacy_mode.group(4)) != 0
        or int(legacy_mode.group(11)) != pid
        or cpu_algorithm not in ("two-pass", "packed-online")
        or shadow_reference not in ("two-pass", "packed-online")
        or shadow_sequences != "none"
    ):
        raise RuntimeError("legacy FULL_MODEL_MODE differs from Phase-7 protocol")
    if output_dir is not None and legacy_mode.group(9) != output_dir:
        raise RuntimeError("legacy FULL_MODEL_MODE output_dir differs")
    if cache_path is not None and legacy_mode.group(10) != cache_path:
        raise RuntimeError("legacy FULL_MODEL_MODE cache_path differs")

    phase7: list[tuple[str, dict[str, str]]] = []
    for line in lines:
        if not line.startswith("PHASE7_"):
            continue
        prefix = line.partition(" ")[0]
        keys = _PHASE7_KEYS.get(prefix)
        if keys is None:
            raise RuntimeError(f"unknown Phase-7 marker: {prefix}")
        if prefix == "PHASE7_STEP":
            fields = _ordered_fields_one_of(
                line,
                prefix,
                (_STEP_KEYS_CURRENT, _STEP_KEYS_LEGACY),
            )
        else:
            fields = _ordered_fields(line, prefix, keys)
        phase7.append((prefix, fields))
    expected_prefixes = ["PHASE7_MODE", "PHASE7_MODEL_LOAD"]
    expected_prefixes.extend("PHASE7_STEP" for _ in range(1 + decode_steps))
    expected_prefixes.extend(("PHASE7_KV_MEMORY", "PHASE7_TRANSFER_SCOPE", "PHASE7_RUN"))
    if [prefix for prefix, _ in phase7] != expected_prefixes:
        raise RuntimeError("Phase-7 marker count/order differs")

    mode = phase7[0][1]
    if (
        mode["performance"] != "1"
        or mode["clock"] != "steady_clock"
        or mode["unit"] != "ns"
        or mode["kv_mode"] != policy
        or mode["token_mode"] != token_mode
        or _text_uint(mode, "decode_steps", positive=True) != decode_steps
        or _text_uint(mode, "pid", positive=True) != pid
    ):
        raise RuntimeError("PHASE7_MODE differs from the requested protocol")
    prefill_tokens = _text_uint(mode, "prefill_tokens", positive=True)
    model_load = _parse_model_load(phase7[1][1], pid=pid)
    query_heads, kv_heads, head_dim = _manifest_geometry(manifest)
    steps = [
        _parse_step(
            manifest,
            phase7[2 + index][1],
            index=index,
            pid=pid,
            prefill_tokens=prefill_tokens,
            policy=policy,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
        )
        for index in range(1 + decode_steps)
    ]
    attention_backends = {
        str(step["attention_backend"]) for step in steps
    }
    if len(attention_backends) != 1:
        raise RuntimeError("PHASE7_STEP attention backend changes within one run")
    attention_backend = next(iter(attention_backends))

    kv_fields = phase7[-3][1]
    if _text_uint(kv_fields, "pid", positive=True) != pid:
        raise RuntimeError("PHASE7_KV_MEMORY uses another PID")
    vector_bytes = _text_uint(kv_fields, "logical_vector_bytes", positive=True)
    expected_vector_bytes = head_dim * 2 if policy == "fp16" else head_dim // 2 + 2
    tokens = _text_uint(kv_fields, "tokens", positive=True)
    if vector_bytes != expected_vector_bytes or tokens != prefill_tokens + decode_steps:
        raise RuntimeError("PHASE7_KV_MEMORY vector size/token count differs")
    active = _text_uint(kv_fields, "active_payload_bytes", positive=True)
    expected_active = PHASE7_LAYERS * kv_heads * tokens * 2 * vector_bytes
    if active != expected_active:
        raise RuntimeError("PHASE7_KV_MEMORY active payload differs from KV geometry")
    reserved = _text_uint(kv_fields, "reserved_bytes", positive=True)
    if reserved < active:
        raise RuntimeError("reserved KV bytes are smaller than active payload")
    kv = {
        "reserved_bytes": reserved,
        "active_payload_bytes": active,
        "logical_vector_bytes": vector_bytes,
        "tokens": tokens,
        "logical_read_bytes": sum(
            int(_step_attention(step)["logical_read_bytes"]) for step in steps
        ),
        "logical_append_bytes": sum(
            int(_step_attention(step)["logical_append_bytes"]) for step in steps
        ),
        "flush_ns": _text_uint(kv_fields, "flush_ns", positive=True),
    }

    transfer_scope = phase7[-2][1]
    if (
        transfer_scope["qnn_internal"] != "unobserved"
        or transfer_scope["hardware_traffic"] != "unobserved"
        or _text_uint(transfer_scope, "pid", positive=True) != pid
    ):
        raise RuntimeError("PHASE7_TRANSFER_SCOPE must keep internal/hardware traffic unobserved")
    groups = [step[group] for step in steps for group in ("projection", "mlp", "lm_head")]
    transfer = {
        "accounting_kind": "raw_client_buffer_native_payload",
        "cpu_to_htp_calls": sum(int(group["calls"]) for group in groups),
        "cpu_to_htp_native_bytes": sum(int(group["native_input_bytes"]) for group in groups),
        "htp_to_cpu_calls": sum(int(group["calls"]) for group in groups),
        "htp_to_cpu_native_bytes": sum(int(group["native_output_bytes"]) for group in groups),
        "prepare_ns": sum(int(group["prepare_ns"]) for group in groups),
        "execute_ns": sum(int(group["execute_ns"]) for group in groups),
        "recover_ns": sum(int(group["recover_ns"]) for group in groups),
        "qnn_internal": "unobserved",
        "hardware_traffic": "unobserved",
    }

    run_fields = phase7[-1][1]
    if _text_uint(run_fields, "pid", positive=True) != pid:
        raise RuntimeError("PHASE7_RUN uses another PID")
    ttft = _text_uint(run_fields, "ttft_ns", positive=True)
    decode_tokens = _text_uint(run_fields, "decode_tokens", positive=True)
    decode_total = _text_uint(run_fields, "decode_total_ns", positive=True)
    decode_values = [int(step["duration_ns"]) for step in steps[1:]]
    total = _text_uint(run_fields, "total_ns", positive=True)
    if (
        ttft != steps[0]["duration_ns"]
        or decode_tokens != decode_steps
        or decode_total != sum(decode_values)
        or _text_uint(run_fields, "tpot_ns", positive=True) != decode_total // decode_tokens
        or _text_uint(run_fields, "token_rate_tokens", positive=True) != decode_tokens
        or _text_uint(run_fields, "token_rate_duration_ns", positive=True) != decode_total
        or total != ttft + decode_total
    ):
        raise RuntimeError("PHASE7_RUN latency accounting differs from its steps")
    latency = {
        "ttft_ns": ttft,
        "decode_step_ns": decode_values,
        "decode_total_ns": decode_total,
        "tpot_ns": decode_total // decode_tokens,
        "total_ns": total,
        "token_per_second": decode_tokens * 1_000_000_000.0 / decode_total,
    }

    summaries = [match for line in lines if (match := _KV_SUMMARY_RE.fullmatch(line))]
    if len(summaries) != 1:
        raise RuntimeError("expected exactly one legacy KV_CACHE_SUMMARY marker")
    summary = summaries[0]
    expected_prior_vectors = sum(
        (prefill_tokens + index) * query_heads * PHASE7_LAYERS
        for index in range(decode_steps)
    )
    expected_prior_bytes = expected_prior_vectors * vector_bytes
    expected_current_vectors = (
        prefill_tokens * (prefill_tokens + 1) // 2 + decode_steps
    ) * query_heads * PHASE7_LAYERS
    expected_cache_read_bytes = 2 * (
        expected_prior_bytes + expected_current_vectors * vector_bytes
    )
    if (
        summary.group(1) != policy
        or summary.group(2) != token_mode
        or int(summary.group(3)) != PHASE7_LAYERS
        or int(summary.group(4)) != tokens
        or int(summary.group(5)) != reserved
        or int(summary.group(6)) != expected_prior_vectors
        or int(summary.group(7)) != expected_prior_vectors
        or int(summary.group(8)) != expected_prior_bytes
        or int(summary.group(9)) != expected_prior_bytes
        or expected_cache_read_bytes != kv["logical_read_bytes"]
        or (cache_path is not None and summary.group(10) != cache_path)
        or int(summary.group(11)) != pid
    ):
        raise RuntimeError("legacy KV_CACHE_SUMMARY differs from Phase-7 KV accounting")
    memory = _parse_memory(log, pid=pid)
    if lines.count(f"FULL_MODEL_OK pid={pid}") != 1:
        raise RuntimeError("Phase-7 native runner did not report FULL_MODEL_OK exactly once")
    result = {
        "schema_version": PHASE7_LOG_SCHEMA,
        "scope": PHASE7_RUN_SCOPE,
        "policy": policy,
        "token_mode": token_mode,
        "attention_backend": attention_backend,
        "pid": pid,
        "performance": True,
        "model_loads": 1,
        "prefill_tokens": prefill_tokens,
        "decode_steps": decode_steps,
        "model_load": model_load,
        "steps": steps,
        "latency": latency,
        "transfer": transfer,
        "kv": kv,
        "memory": memory,
        "host_fallback": False,
        "completed": True,
    }
    validate_performance_run(result)
    return result


def verify_performance_log(
    manifest: Mapping[str, object],
    log: str,
    *,
    policy: str,
    token_mode: str,
    decode_steps: int,
    output_dir: str | None = None,
    cache_path: str | None = None,
) -> dict[str, object]:
    """Compatibility name for orchestration code that verifies a pulled log."""

    return parse_performance_log(
        manifest,
        log,
        policy=policy,
        token_mode=token_mode,
        decode_steps=decode_steps,
        output_dir=output_dir,
        cache_path=cache_path,
    )


def _validate_htp_group(group: object, *, label: str, calls: int) -> dict[str, object]:
    value = _mapping(group, label=label)
    _exact_fields(value, _HTP_GROUP_FIELDS, label=label)
    if _positive_integer(value.get("calls"), label=f"{label}.calls") != calls:
        raise ValueError(f"{label}.calls differs")
    for field in ("prepare_ns", "execute_ns", "recover_ns", "native_input_bytes", "native_output_bytes"):
        _positive_integer(value.get(field), label=f"{label}.{field}")
    return dict(value)


def _validate_step_summary(step: object, *, index: int, prefill_tokens: int) -> dict[str, object]:
    value = _mapping(step, label=f"steps[{index}]")
    _exact_fields(value, _STEP_FIELDS, label=f"steps[{index}]")
    expected_name = "prefill" if index == 0 else f"decode_{index - 1:03d}"
    if value.get("name") != expected_name:
        raise ValueError(f"steps[{index}] name/order differs")
    expected_rows = prefill_tokens if index == 0 else 1
    if _positive_integer(value.get("rows"), label=f"steps[{index}].rows") != expected_rows:
        raise ValueError(f"steps[{index}].rows differs")
    duration = _positive_integer(value.get("duration_ns"), label=f"steps[{index}].duration_ns")
    projection = _validate_htp_group(
        value.get("projection"), label=f"steps[{index}].projection", calls=PHASE7_PROJECTION_CALLS_PER_STEP
    )
    mlp = _validate_htp_group(
        value.get("mlp"), label=f"steps[{index}].mlp", calls=PHASE7_MLP_CALLS_PER_STEP
    )
    lm_head = _validate_htp_group(
        value.get("lm_head"), label=f"steps[{index}].lm_head", calls=PHASE7_LM_HEAD_CALLS_PER_STEP
    )
    backend = value.get("attention_backend")
    if backend not in PHASE7_ATTENTION_BACKENDS:
        raise ValueError(f"steps[{index}].attention_backend differs")
    attention = _step_attention(value)
    label = f"steps[{index}].{backend}_attention"
    _exact_fields(attention, _ATTENTION_FIELDS, label=label)
    if _positive_integer(attention.get("calls"), label=f"{label}.calls") != PHASE7_ATTENTION_CALLS_PER_STEP:
        raise ValueError(f"{backend}_attention.calls differs")
    for field in ("qk_norm_rope_ns", "score_key_ns", "value_ns", "append_ns", "commit_ns"):
        timing = _integer(attention.get(field), label=f"{label}.{field}")
        if backend == "cpu" and timing == 0:
            raise ValueError(f"{label}.{field} must be positive")
    _positive_integer(attention.get("total_ns"), label=f"{label}.total_ns")
    for field in ("logical_read_bytes", "logical_append_bytes"):
        _integer(attention.get(field), label=f"{label}.{field}")
    if int(attention["total_ns"]) < sum(
        int(attention[field]) for field in ("qk_norm_rope_ns", "score_key_ns", "value_ns", "append_ns", "commit_ns")
    ):
        raise ValueError(f"{backend}_attention.total_ns is smaller than its components")
    component_ns = int(attention["total_ns"]) + sum(
        int(group[field])
        for group in (projection, mlp, lm_head)
        for field in ("prepare_ns", "execute_ns", "recover_ns")
    )
    if component_ns > duration:
        raise ValueError("step timed components exceed duration_ns")
    return dict(value)


def validate_performance_run(run: Mapping[str, object]) -> None:
    """Validate one parsed cold-process performance run summary."""

    value = _mapping(run, label="performance run")
    _exact_fields(value, _RUN_FIELDS, label="performance run")
    if _integer(value.get("schema_version"), label="schema_version") != PHASE7_LOG_SCHEMA:
        raise ValueError("unsupported Phase-7 run schema")
    if value.get("scope") != PHASE7_RUN_SCOPE or value.get("policy") not in PHASE7_POLICIES:
        raise ValueError("Phase-7 run scope/policy differs")
    if value.get("token_mode") not in PHASE7_TOKEN_MODES:
        raise ValueError("Phase-7 token mode differs")
    attention_backend = value.get("attention_backend")
    if attention_backend not in PHASE7_ATTENTION_BACKENDS:
        raise ValueError("Phase-7 attention backend differs")
    _positive_integer(value.get("pid"), label="pid")
    if _boolean(value.get("performance"), label="performance") is not True:
        raise ValueError("Phase-7 run requires performance=true")
    if _positive_integer(value.get("model_loads"), label="model_loads") != 1:
        raise ValueError("Phase-7 run must load the model exactly once")
    prefill = _positive_integer(value.get("prefill_tokens"), label="prefill_tokens")
    decode = _positive_integer(value.get("decode_steps"), label="decode_steps")
    model_load = _mapping(value.get("model_load"), label="model_load")
    _exact_fields(model_load, _MODEL_LOAD_FIELDS, label="model_load")
    for field in _MODEL_LOAD_FIELDS:
        _positive_integer(model_load.get(field), label=f"model_load.{field}")
    if int(model_load["total_ns"]) != sum(
        int(model_load[field]) for field in _MODEL_LOAD_FIELDS if field != "total_ns"
    ):
        raise ValueError("model_load.total_ns differs")
    steps = value.get("steps")
    if not isinstance(steps, list) or len(steps) != 1 + decode:
        raise ValueError("Phase-7 step coverage differs")
    checked_steps = [
        _validate_step_summary(step, index=index, prefill_tokens=prefill)
        for index, step in enumerate(steps)
    ]
    if any(
        step["attention_backend"] != attention_backend
        for step in checked_steps
    ):
        raise ValueError("Phase-7 step attention backend differs from run")
    latency = _mapping(value.get("latency"), label="latency")
    _exact_fields(latency, _LATENCY_FIELDS, label="latency")
    ttft = _positive_integer(latency.get("ttft_ns"), label="latency.ttft_ns")
    decode_values = latency.get("decode_step_ns")
    if not isinstance(decode_values, list) or len(decode_values) != decode:
        raise ValueError("decode TPOT sample coverage differs")
    checked_decode = [_positive_integer(item, label=f"decode_step_ns[{index}]") for index, item in enumerate(decode_values)]
    decode_total = _positive_integer(latency.get("decode_total_ns"), label="latency.decode_total_ns")
    total = _positive_integer(latency.get("total_ns"), label="latency.total_ns")
    if (
        ttft != checked_steps[0]["duration_ns"]
        or checked_decode != [int(step["duration_ns"]) for step in checked_steps[1:]]
        or decode_total != sum(checked_decode)
        or _positive_integer(latency.get("tpot_ns"), label="latency.tpot_ns") != decode_total // decode
        or total != ttft + decode_total
    ):
        raise ValueError("latency differs from step durations")
    rate = _finite_number(latency.get("token_per_second"), label="latency.token_per_second", positive=True)
    if not math.isclose(rate, decode * 1_000_000_000.0 / decode_total, rel_tol=1e-12):
        raise ValueError("token_per_second differs")
    transfer = _mapping(value.get("transfer"), label="transfer")
    _exact_fields(transfer, _TRANSFER_FIELDS, label="transfer")
    if transfer.get("accounting_kind") != "raw_client_buffer_native_payload":
        raise ValueError("transfer accounting kind differs")
    groups = [step[group] for step in checked_steps for group in ("projection", "mlp", "lm_head")]
    expected_transfer = {
        "cpu_to_htp_calls": sum(int(group["calls"]) for group in groups),
        "cpu_to_htp_native_bytes": sum(int(group["native_input_bytes"]) for group in groups),
        "htp_to_cpu_calls": sum(int(group["calls"]) for group in groups),
        "htp_to_cpu_native_bytes": sum(int(group["native_output_bytes"]) for group in groups),
        "prepare_ns": sum(int(group["prepare_ns"]) for group in groups),
        "execute_ns": sum(int(group["execute_ns"]) for group in groups),
        "recover_ns": sum(int(group["recover_ns"]) for group in groups),
    }
    for field, expected in expected_transfer.items():
        if _positive_integer(transfer.get(field), label=f"transfer.{field}") != expected:
            raise ValueError(f"transfer.{field} differs")
    if transfer.get("qnn_internal") != "unobserved" or transfer.get("hardware_traffic") != "unobserved":
        raise ValueError("internal QNN copies and hardware traffic must be unobserved")
    kv = _mapping(value.get("kv"), label="kv")
    _exact_fields(kv, _KV_FIELDS, label="kv")
    reserved = _positive_integer(kv.get("reserved_bytes"), label="kv.reserved_bytes")
    active = _positive_integer(kv.get("active_payload_bytes"), label="kv.active_payload_bytes")
    if active > reserved:
        raise ValueError("active KV payload exceeds reserved bytes")
    for field in ("logical_vector_bytes", "tokens", "logical_read_bytes", "logical_append_bytes", "flush_ns"):
        _positive_integer(kv.get(field), label=f"kv.{field}")
    if int(kv["logical_read_bytes"]) != sum(
        int(_step_attention(step)["logical_read_bytes"])
        for step in checked_steps
    ):
        raise ValueError("KV logical read total differs")
    if int(kv["logical_append_bytes"]) != sum(
        int(_step_attention(step)["logical_append_bytes"])
        for step in checked_steps
    ):
        raise ValueError("KV logical append total differs")
    memory = _mapping(value.get("memory"), label="memory")
    _exact_fields(memory, _MEMORY_FIELDS, label="memory")
    samples = memory.get("samples")
    expected_phases = ("resident_vectors", "qnn_contexts", "complete")
    if not isinstance(samples, list) or len(samples) != 3:
        raise ValueError("FULL_MODEL_RSS sample coverage differs")
    hwm_values: list[int] = []
    for index, (sample, phase) in enumerate(zip(samples, expected_phases, strict=True)):
        item = _mapping(sample, label=f"memory.samples[{index}]")
        _exact_fields(item, _MEMORY_SAMPLE_FIELDS, label=f"memory.samples[{index}]")
        if item.get("phase") != phase:
            raise ValueError("FULL_MODEL_RSS phase order differs")
        vm_size = _positive_integer(item.get("vm_size_kb"), label="vm_size_kb")
        rss = _positive_integer(item.get("rss_kb"), label="rss_kb")
        hwm = _positive_integer(item.get("hwm_kb"), label="hwm_kb")
        if rss > vm_size or rss > hwm:
            raise ValueError("FULL_MODEL_RSS values are invalid")
        hwm_values.append(hwm)
    if hwm_values != sorted(hwm_values) or _positive_integer(memory.get("peak_vm_hwm_kb"), label="peak_vm_hwm_kb") != max(hwm_values):
        raise ValueError("VmHWM peak/order differs")
    if _boolean(value.get("host_fallback"), label="host_fallback") or not _boolean(value.get("completed"), label="completed"):
        raise ValueError("Phase-7 run fallback/completion differs")


def _validate_provenance(value: object, *, measured_runs: int) -> dict[str, object]:
    provenance = _mapping(value, label="provenance")
    _exact_fields(provenance, PHASE7_PROVENANCE_FIELDS, label="provenance")
    for field in (
        "phase5_manifest_sha256",
        "phase5_manifest_canonical_sha256",
        "stage_provenance_sha256",
        "stage_files_sha256",
        "runner_source_sha256",
        "runner_binary_sha256",
    ):
        _sha256(provenance.get(field), label=f"provenance.{field}")
    device = _mapping(provenance.get("device"), label="provenance.device")
    _exact_fields(device, frozenset({"product_model", "soc_model", "build_fingerprint"}), label="provenance.device")
    if device.get("product_model") != "SM-S948N" or device.get("soc_model") != "SM8850":
        raise ValueError("Phase-7 device is not S26 Ultra/SM8850")
    _string(device.get("build_fingerprint"), label="device.build_fingerprint")
    if not _boolean(provenance.get("cold_process_runs"), label="cold_process_runs"):
        raise ValueError("Phase-7 measurements must use cold processes")
    if _integer(provenance.get("warmup_runs"), label="warmup_runs") != 0:
        raise ValueError("cold-process measurements have no warmups")
    if _positive_integer(provenance.get("measured_runs"), label="measured_runs") != measured_runs:
        raise ValueError("provenance measured_runs differs")
    period = _finite_number(provenance.get("telemetry_sample_period_seconds"), label="telemetry period", positive=True)
    if period not in (1.0, 2.0):
        raise ValueError("telemetry sample period must be exactly 1 or 2 seconds")
    _string(provenance.get("telemetry_observer_effect"), label="telemetry observer effect")
    return copy.deepcopy(dict(provenance))


def _validate_qualification(
    value: object,
    *,
    expected_phase5_manifest_sha256: str,
) -> dict[str, object]:
    qualification = _mapping(value, label="qualification")
    _exact_fields(qualification, PHASE7_QUALIFICATION_FIELDS, label="qualification")
    _sha256(
        qualification.get("phase6_deployment_metrics_sha256"),
        label="phase6_deployment_metrics_sha256",
    )
    deployment_phase5_manifest_sha256 = _sha256(
        qualification.get("deployment_phase5_manifest_sha256"),
        label="deployment_phase5_manifest_sha256",
    )
    if deployment_phase5_manifest_sha256 != expected_phase5_manifest_sha256:
        raise ValueError(
            "deployment qualification Phase-5 manifest binding differs"
        )
    phase6_deployment_passed = _boolean(
        qualification.get("phase6_deployment_passed"),
        label="phase6_deployment_passed",
    )
    accuracy_qualified = _boolean(
        qualification.get("accuracy_qualified"), label="accuracy_qualified"
    )
    if accuracy_qualified != phase6_deployment_passed:
        raise ValueError(
            "accuracy_qualified must equal phase6_deployment_passed"
        )
    if (
        qualification.get("deployment_qualification_scope")
        != DEPLOYMENT_QUALIFICATION_SCOPE
    ):
        raise ValueError("qualification deployment scope differs")
    if _boolean(qualification.get("benchmark_blocked"), label="benchmark_blocked"):
        raise ValueError(
            "Phase-6 deployment result must not block baseline collection"
        )
    return copy.deepcopy(dict(qualification))


def _aggregate_values(runs: Sequence[Mapping[str, object]]) -> dict[str, object]:
    attention_backends = {str(run["attention_backend"]) for run in runs}
    if len(attention_backends) != 1:
        raise ValueError("all Phase-7 runs must use one attention backend")
    attention_backend = next(iter(attention_backends))
    ttft = [int(run["latency"]["ttft_ns"]) for run in runs]
    tpot = [int(value) for run in runs for value in run["latency"]["decode_step_ns"]]
    total = [int(run["latency"]["total_ns"]) for run in runs]
    model_load = [int(run["model_load"]["total_ns"]) for run in runs]
    htp = [int(run["transfer"]["execute_ns"]) for run in runs]
    htp_groups = {
        group: [
            sum(int(step[group]["execute_ns"]) for step in run["steps"])
            for run in runs
        ]
        for group in ("projection", "mlp", "lm_head")
    }
    attention_fields = (
        "qk_norm_rope_ns",
        "score_key_ns",
        "value_ns",
        "append_ns",
        "commit_ns",
        "total_ns",
    )
    attention_groups = {
        field: [
            sum(int(_step_attention(step)[field]) for step in run["steps"])
            for run in runs
        ]
        for field in attention_fields
    }
    attention_without_commit = [
        attention_groups["total_ns"][index] - attention_groups["commit_ns"][index]
        for index in range(len(runs))
    ]
    vm_hwm = [int(run["memory"]["peak_vm_hwm_kb"]) for run in runs]
    transfer_fields = (
        "cpu_to_htp_calls",
        "cpu_to_htp_native_bytes",
        "htp_to_cpu_calls",
        "htp_to_cpu_native_bytes",
        "prepare_ns",
        "execute_ns",
        "recover_ns",
    )
    transfer = {field: sum(int(run["transfer"][field]) for run in runs) for field in transfer_fields}
    transfer.update(
        {
            "accounting_kind": "raw_client_buffer_native_payload",
            "qnn_internal": "unobserved",
            "hardware_traffic": "unobserved",
        }
    )
    kv = {
        field: _distribution([int(run["kv"][field]) for run in runs], label=f"kv.{field}")
        for field in sorted(_KV_FIELDS)
    }
    result = {
        "ttft_ns": _distribution(ttft, label="ttft_ns"),
        "tpot_ns": _distribution(tpot, label="tpot_ns"),
        "total_ns": _distribution(total, label="total_ns"),
        "token_per_second": len(tpot) * 1_000_000_000.0 / sum(tpot),
        "model_load_ns": _distribution(model_load, label="model_load_ns"),
        "htp_execute_ns": _distribution(htp, label="htp_execute_ns"),
        "htp_projection_execute_ns": _distribution(
            htp_groups["projection"], label="htp_projection_execute_ns"
        ),
        "htp_mlp_execute_ns": _distribution(
            htp_groups["mlp"], label="htp_mlp_execute_ns"
        ),
        "htp_lm_head_execute_ns": _distribution(
            htp_groups["lm_head"], label="htp_lm_head_execute_ns"
        ),
        "vm_hwm_kb": _distribution(vm_hwm, label="vm_hwm_kb"),
        "transfer": transfer,
        "kv": kv,
    }
    prefix = f"{attention_backend}_attention"
    distribution = (
        _distribution
        if attention_backend == "cpu"
        else _nonnegative_distribution
    )
    for output_suffix, source_field in (
        ("ns", "total_ns"),
        ("qk_norm_rope_ns", "qk_norm_rope_ns"),
        ("score_key_ns", "score_key_ns"),
        ("value_ns", "value_ns"),
        ("append_ns", "append_ns"),
        ("commit_ns", "commit_ns"),
    ):
        label = f"{prefix}_{output_suffix}"
        result[label] = distribution(
            attention_groups[source_field], label=label
        )
    without_commit_label = f"{prefix}_without_commit_ns"
    result[without_commit_label] = distribution(
        attention_without_commit, label=without_commit_label
    )
    return result


def aggregate_performance_runs(
    runs: Sequence[Mapping[str, object]],
    *,
    provenance: Mapping[str, object],
    qualification: Mapping[str, object],
) -> dict[str, object]:
    """Aggregate exactly three independently measured cold-process runs."""

    if not isinstance(runs, Sequence) or isinstance(runs, (str, bytes)):
        raise TypeError("runs must be a sequence")
    if len(runs) < PHASE7_MIN_MEASURED_RUNS:
        raise ValueError(
            f"Phase-7 requires at least {PHASE7_MIN_MEASURED_RUNS} measured runs"
        )
    checked: list[dict[str, object]] = []
    for index, run in enumerate(runs):
        if not isinstance(run, Mapping):
            raise TypeError(f"runs[{index}] must be a mapping")
        validate_performance_run(run)
        checked.append(copy.deepcopy(dict(run)))
    protocol_sets = (
        {str(run["policy"]) for run in checked},
        {str(run["token_mode"]) for run in checked},
        {str(run["attention_backend"]) for run in checked},
        {int(run["prefill_tokens"]) for run in checked},
        {int(run["decode_steps"]) for run in checked},
    )
    if any(len(values) != 1 for values in protocol_sets):
        raise ValueError("all Phase-7 runs must use one protocol")
    if len({int(run["pid"]) for run in checked}) != len(checked):
        raise ValueError("cold-process runs must have distinct PIDs")
    checked_provenance = _validate_provenance(
        provenance, measured_runs=len(checked)
    )
    checked_qualification = _validate_qualification(
        qualification,
        expected_phase5_manifest_sha256=str(
            checked_provenance["phase5_manifest_canonical_sha256"]
        ),
    )
    result = {
        "schema_version": PHASE7_METRICS_SCHEMA,
        "scope": PHASE7_SCOPE,
        "provenance": checked_provenance,
        "qualification": checked_qualification,
        "policy": next(iter(protocol_sets[0])),
        "token_mode": next(iter(protocol_sets[1])),
        "attention_backend": next(iter(protocol_sets[2])),
        "prefill_tokens": next(iter(protocol_sets[3])),
        "decode_steps": next(iter(protocol_sets[4])),
        "runs": checked,
        "aggregate": _aggregate_values(checked),
        "complete": True,
    }
    validate_performance_metrics(result)
    return result


def validate_performance_metrics(metrics: Mapping[str, object]) -> None:
    """Recompute all aggregates and reject stale or hand-edited reports."""

    value = _mapping(metrics, label="Phase-7 metrics")
    _exact_fields(value, _METRICS_FIELDS, label="Phase-7 metrics")
    if _integer(value.get("schema_version"), label="schema_version") != PHASE7_METRICS_SCHEMA or value.get("scope") != PHASE7_SCOPE:
        raise ValueError("Phase-7 metrics schema/scope differs")
    runs = value.get("runs")
    if not isinstance(runs, list) or len(runs) < PHASE7_MIN_MEASURED_RUNS:
        raise ValueError("Phase-7 metrics run coverage differs")
    checked: list[Mapping[str, object]] = []
    for index, run in enumerate(runs):
        if not isinstance(run, Mapping):
            raise TypeError(f"runs[{index}] must be a mapping")
        validate_performance_run(run)
        checked.append(run)
    if len({int(run["pid"]) for run in checked}) != len(checked):
        raise ValueError("cold-process runs must have distinct PIDs")
    checked_provenance = _validate_provenance(
        value.get("provenance"), measured_runs=len(checked)
    )
    _validate_qualification(
        value.get("qualification"),
        expected_phase5_manifest_sha256=str(
            checked_provenance["phase5_manifest_canonical_sha256"]
        ),
    )
    protocol = (
        {str(run["policy"]) for run in checked},
        {str(run["token_mode"]) for run in checked},
        {str(run["attention_backend"]) for run in checked},
        {int(run["prefill_tokens"]) for run in checked},
        {int(run["decode_steps"]) for run in checked},
    )
    if any(len(items) != 1 for items in protocol):
        raise ValueError("Phase-7 run protocols differ")
    expected_protocol = tuple(next(iter(items)) for items in protocol)
    actual_protocol = (
        value.get("policy"),
        value.get("token_mode"),
        value.get("attention_backend"),
        value.get("prefill_tokens"),
        value.get("decode_steps"),
    )
    if actual_protocol != expected_protocol:
        raise ValueError("top-level protocol differs from runs")
    if value.get("aggregate") != _aggregate_values(checked):
        raise ValueError("Phase-7 aggregate differs from runs")
    if not _boolean(value.get("complete"), label="complete"):
        raise ValueError("Phase-7 metrics are not complete")


__all__ = [
    "PHASE7_LOG_SCHEMA",
    "PHASE7_METRICS_SCHEMA",
    "PHASE7_RUN_SCOPE",
    "PHASE7_SCOPE",
    "PHASE7_POLICIES",
    "PHASE7_TOKEN_MODES",
    "PHASE7_ATTENTION_BACKENDS",
    "PHASE7_TOKEN_MODE",
    "PHASE7_DECODE_STEPS",
    "PHASE7_MEASURED_RUNS",
    "PHASE7_MIN_MEASURED_RUNS",
    "PHASE7_HTP_CALLS_PER_STEP",
    "PHASE7_ATTENTION_CALLS_PER_STEP",
    "PHASE7_PROVENANCE_FIELDS",
    "PHASE7_QUALIFICATION_FIELDS",
    "PHASE7_SCHEMA_CONTRACT",
    "nearest_rank",
    "parse_performance_log",
    "verify_performance_log",
    "validate_performance_run",
    "aggregate_performance_runs",
    "validate_performance_metrics",
]
