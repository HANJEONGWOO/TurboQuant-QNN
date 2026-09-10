"""Same-scope resident-decoder graph wall times, independently checked from logs."""

from __future__ import annotations

import re
from .execution_plans import DECODER_LAYER_PLANS, EXECUTION_PLANS


COMPONENTS = ("projection", "mlp", "lm_head", "glue", "append", "attention", "integrated")
SCOPE = "full_step_including_final_norm_lm_head"
UINT64_MAX = (1 << 64) - 1


def _prefix(line: str) -> str:
    words = line.split(maxsplit=1)
    return words[0] if words else ""


def _fields(line: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in line.split()[1:]:
        key, separator, value = item.partition("=")
        if not separator or not value or key in result:
            raise ValueError("invalid or duplicate decoder timing field")
        result[key] = value
    return result


def _integer(fields: dict[str, str], name: str) -> int:
    value = fields.get(name, "")
    if not re.fullmatch(r"0|[1-9][0-9]*", value):
        raise ValueError(f"invalid decoder timing integer: {name}")
    integer = int(value)
    if integer > UINT64_MAX:
        raise ValueError(f"decoder timing integer exceeds uint64: {name}")
    return integer


def _profiled(log: str, *, pid: int) -> bool:
    """Recognize both QNN profiling and the older instrumented DSP kernel.

    The DSP marker also exists in ordinary runs with schema=0. Schema=1
    changes the attention kernel's slicing and must never become an ordinary
    benchmark merely because the decoder-layer QNN profiler was disabled.
    """
    dsp_prefix = "PHASE4_ATTENTION_DSP_PROFILE"
    tick_fields = ("packed_k_load_decode_ticks", "qk_ticks", "softmax_ticks",
                   "packed_v_load_decode_ticks", "pv_ticks", "normalize_ticks")
    expected_fields = {"backend", "collect_performance", "schema", "qtimer_hz",
                       "total_ticks", "pid", *tick_fields}
    profiled = False
    dsp_seen = False
    for line in log.splitlines():
        prefix = _prefix(line)
        if "DECODER_LAYER_PROFILE_" in line:
            if not prefix.startswith("DECODER_LAYER_PROFILE_"):
                raise ValueError("malformed decoder-layer profile marker")
            # Detailed event-tree validation belongs to decoder_layer_profile;
            # every such diagnostic marker conservatively disqualifies an
            # otherwise ordinary timing report, including partial traces.
            profiled = True
        if dsp_prefix not in line:
            continue
        if prefix != dsp_prefix or dsp_seen:
            raise ValueError("malformed or duplicate attention DSP profile marker")
        dsp_seen = True
        fields = _fields(line)
        if (set(fields) != expected_fields or fields.get("backend") != "htp"
                or _integer(fields, "pid") != pid
                or _integer(fields, "collect_performance") not in (0, 1)):
            raise ValueError("invalid attention DSP profile fields or process")
        schema = _integer(fields, "schema")
        frequency = _integer(fields, "qtimer_hz")
        total = _integer(fields, "total_ticks")
        ticks = [_integer(fields, key) for key in tick_fields]
        if schema == 0:
            if frequency != 0 or total != 0 or any(ticks):
                raise ValueError("uninstrumented attention DSP profile contains measurements")
        elif schema == 1:
            if frequency != 19200000 or total == 0 or sum(ticks) > total:
                raise ValueError("invalid instrumented attention DSP profile timing")
            profiled = True
        else:
            raise ValueError("unknown attention DSP profile schema")
    return profiled


def parse_decoder_timings(log: str, *, plan: str, layers: int, kv_heads: int,
                          query_heads: int, pid: int, steps: int) -> dict | None:
    """Allow old uninstrumented logs; partially present/forged evidence fails.

    Times are synchronous host graphExecute wall times, NOT DSP-only cycles.
    Integrated execution cannot separately attribute Projection/MLP/EA here.
    """
    groups: dict[str, dict[str, dict[str, str]]] = {}
    prefixes = ("PHASE5_DECODER_STEP", "DECODER_QNN_TIMING", "DECODER_HOST_TIMING")
    # A bare/truncated instrumentation marker is evidence of a partial new
    # log, not an old uninstrumented log that may silently return None.
    present = any(_prefix(line) in prefixes[1:] for line in log.splitlines())
    if not present:
        return None
    plan = {"encode-attention": "layer-fused"}.get(plan, plan)
    if plan not in EXECUTION_PLANS or plan == "auto":
        raise ValueError("unknown decoder timing execution plan")
    if min(layers, kv_heads, query_heads, pid, steps) <= 0:
        raise ValueError("invalid decoder timing geometry")
    integrated = plan in DECODER_LAYER_PLANS
    fused = plan in ("layer-fused", *DECODER_LAYER_PLANS)
    expected = (0 if integrated else layers * 4,
                0 if integrated else layers * 3, 1,
                1 if integrated else layers * 8 + 1,
                0 if fused else layers * (1 if plan.startswith("layer-") else kv_heads * 2),
                0 if integrated else layers * (query_heads if plan.endswith("-head") else 1),
                layers if integrated else 0)
    for line in log.splitlines():
        prefix = _prefix(line)
        if prefix not in prefixes:
            continue
        fields = _fields(line)
        step = fields.get("step", "")
        if not re.fullmatch(r"chunk_[0-9]{3}|prefill|decode_[0-9]{3}", step):
            raise ValueError("invalid decoder timing step")
        if _integer(fields, "pid") != pid:
            raise ValueError("decoder timing PID differs from execution")
        group = groups.setdefault(step, {})
        if prefix in group:
            raise ValueError("duplicate decoder timing step")
        group[prefix] = fields
    if len(groups) != steps:
        raise ValueError("decoder timing step coverage differs from execution")
    expected_steps = (
        [f"chunk_{index:03d}" for index in range(steps)]
        if all(step.startswith("chunk_") for step in groups)
        else ["prefill", *(f"decode_{index:03d}" for index in range(steps - 1))]
    )
    if list(groups) != expected_steps:
        raise ValueError("decoder timing step schedule differs from execution")
    records = []
    for step, group in groups.items():
        if set(group) != set(prefixes):
            raise ValueError("incomplete decoder timing step")
        full, qnn, host = (group[key] for key in prefixes)
        if qnn.get("scope") != SCOPE or qnn.get("timer") != "host_graph_execute_wall" or host.get("scope") != "within_decoder_step":
            raise ValueError("decoder timing scope differs")
        rows = _integer(full, "rows")
        if rows == 0 or _integer(qnn, "rows") != rows:
            raise ValueError("decoder timing rows differ")
        if (step.startswith("chunk_") and rows != 128) or (step.startswith("decode_") and rows != 1):
            raise ValueError("decoder timing rows differ from fixed-row schedule")
        if (_integer(full, "linear_graph_executes") != sum(expected[:3])
                or _integer(full, "decoder_glue_graph_executes") != expected[3]
                or _integer(full, "hidden_host_roundtrips") != 0
                or _integer(full, "cpu_elementwise_fallbacks") != 0):
            raise ValueError("decoder timing source step counters differ")
        components = {}
        for name, count in zip(COMPONENTS, expected):
            ns = _integer(qnn, name + "_ns")
            if _integer(qnn, name + "_calls") != count or (count == 0) != (ns == 0):
                raise ValueError(f"decoder timing schedule differs: {name}")
            components[name] = {"ns": ns, "calls": count}
        total_ns = _integer(qnn, "total_ns")
        if total_ns != sum(value["ns"] for value in components.values()) or _integer(qnn, "calls") != sum(expected):
            raise ValueError("decoder timing total differs from components")
        duration_ns = _integer(full, "duration_ns")
        outside_ns = _integer(host, "outside_qnn_ns")
        shadow_ns = _integer(host, "cpu_shadow_ns")
        recover_ns = _integer(host, "logits_recover_argmax_ns")
        dumps = _integer(host, "diagnostic_dump_enabled")
        if total_ns + outside_ns != duration_ns or shadow_ns + recover_ns > outside_ns or dumps not in (0, 1):
            raise ValueError("decoder timing host accounting differs")
        records.append({"step": step, "rows": rows, "duration_ns": duration_ns,
                        "qnn_execute_ns": total_ns, "qnn_calls": sum(expected),
                        "components": components, "outside_qnn_ns": outside_ns,
                        "cpu_shadow_ns": shadow_ns, "logits_recover_argmax_ns": recover_ns,
                        "diagnostic_dump_enabled": bool(dumps)})
    return {"schema_version": 1, "scope": SCOPE, "timer": "host_graph_execute_wall",
            "plan": plan, "profiled": _profiled(log, pid=pid),
            "steps": records, "qnn_execute_ns": sum(r["qnn_execute_ns"] for r in records),
            "duration_ns": sum(r["duration_ns"] for r in records)}
