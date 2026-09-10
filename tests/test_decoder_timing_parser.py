from __future__ import annotations

import pytest

from turboquant_qnn.runtime.decoder_timing import COMPONENTS, SCOPE, parse_decoder_timings


PLANS = (
    "head-head", "head-layer", "layer-head", "layer-layer", "layer-fused",
    "encode-attention", "decoder-layer",
    "decoder-layer-separate-encode-attention", "decoder-layer-fused-encode-attention",
    "decoder-layer-split", "decoder-layer-fused",
)
COUNTS_4B = {
    "head-head": (144, 108, 1, 289, 576, 1152, 0),
    "head-layer": (144, 108, 1, 289, 576, 36, 0),
    "layer-head": (144, 108, 1, 289, 36, 1152, 0),
    "layer-layer": (144, 108, 1, 289, 36, 36, 0),
    "layer-fused": (144, 108, 1, 289, 0, 36, 0),
    "encode-attention": (144, 108, 1, 289, 0, 36, 0),
    "decoder-layer": (0, 0, 1, 1, 0, 0, 36),
    "decoder-layer-separate-encode-attention": (0, 0, 1, 1, 0, 0, 36),
    "decoder-layer-fused-encode-attention": (0, 0, 1, 1, 0, 0, 36),
    "decoder-layer-split": (0, 0, 1, 1, 0, 0, 36),
    "decoder-layer-fused": (0, 0, 1, 1, 0, 0, 36),
}


def _markers(plan: str = "layer-layer", *, step: str = "chunk_000", rows: int = 128,
             shadow: int = 0, dumps: int = 0) -> list[str]:
    counts = COUNTS_4B[plan]
    total = sum(counts) * 10
    outside = 200
    fields = " ".join(
        f"{name}_ns={count * 10} {name}_calls={count}"
        for name, count in zip(COMPONENTS, counts)
    )
    return [
        f"PHASE5_DECODER_STEP step={step} rows={rows} duration_ns={total + outside} "
        f"linear_graph_executes={sum(counts[:3])} decoder_glue_graph_executes={counts[3]} "
        "hidden_host_roundtrips=0 cpu_elementwise_fallbacks=0 pid=7",
        f"DECODER_QNN_TIMING step={step} rows={rows} {fields} total_ns={total} "
        f"calls={sum(counts)} scope={SCOPE} timer=host_graph_execute_wall pid=7",
        f"DECODER_HOST_TIMING step={step} outside_qnn_ns={outside} cpu_shadow_ns={shadow} "
        f"logits_recover_argmax_ns=20 diagnostic_dump_enabled={dumps} "
        "scope=within_decoder_step pid=7",
    ]


def _parse(log: str, *, plan: str = "layer-layer", steps: int = 1, **kwargs: int):
    arguments = {"plan": plan, "layers": 36, "kv_heads": 8, "query_heads": 32,
                 "pid": 7, "steps": steps}
    arguments.update(kwargs)
    return parse_decoder_timings(log, **arguments)


@pytest.mark.parametrize("plan", PLANS)
def test_all_execution_plans_have_one_scope_without_double_count(plan: str) -> None:
    result = _parse("\n".join(_markers(plan)), plan=plan)
    assert result is not None
    assert result["scope"] == SCOPE
    assert result["timer"] == "host_graph_execute_wall"
    assert result["profiled"] is False
    assert result["plan"] == ("layer-fused" if plan == "encode-attention" else plan)
    record = result["steps"][0]
    assert record["qnn_calls"] == sum(COUNTS_4B[plan])
    assert record["qnn_execute_ns"] == sum(COUNTS_4B[plan]) * 10
    assert result["qnn_execute_ns"] == record["qnn_execute_ns"]
    assert result["duration_ns"] == record["duration_ns"]
    for name, calls in zip(COMPONENTS, COUNTS_4B[plan]):
        assert record["components"][name] == {"calls": calls, "ns": calls * 10}


def test_28_layer_geometry_is_not_accidentally_fixed_to_4b() -> None:
    lines = _markers("decoder-layer")
    lines[0] = lines[0].replace("duration_ns=580", "duration_ns=500")
    lines[1] = (lines[1].replace("integrated_ns=360", "integrated_ns=280")
                .replace("integrated_calls=36", "integrated_calls=28")
                .replace("total_ns=380", "total_ns=300")
                .replace(" calls=38", " calls=30"))
    result = _parse("\n".join(lines), plan="decoder-layer", layers=28, query_heads=16)
    assert result["steps"][0]["qnn_calls"] == 30


@pytest.mark.parametrize("log", ["", "unrelated output\n", _markers()[0]])
def test_old_uninstrumented_logs_remain_supported(log: str) -> None:
    assert _parse(log) is None


@pytest.mark.parametrize("prefix", ["DECODER_QNN_TIMING", "DECODER_HOST_TIMING"])
@pytest.mark.parametrize("suffix", ["", " ", "\t", " step=chunk_000"])
def test_bare_or_truncated_new_markers_cannot_hide_as_old_logs(prefix: str, suffix: str) -> None:
    with pytest.raises(ValueError):
        _parse(prefix + suffix)


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_partial_timing_triplets_are_rejected(missing: int) -> None:
    lines = _markers()
    del lines[missing]
    with pytest.raises(ValueError, match="incomplete"):
        _parse("\n".join(lines))


@pytest.mark.parametrize("marker", [0, 1, 2])
def test_duplicate_markers_are_rejected(marker: int) -> None:
    lines = _markers()
    lines.append(lines[marker])
    with pytest.raises(ValueError, match="duplicate"):
        _parse("\n".join(lines))


@pytest.mark.parametrize("marker", [0, 1, 2])
def test_every_marker_is_bound_to_the_actual_process(marker: int) -> None:
    lines = _markers()
    lines[marker] = lines[marker].replace("pid=7", "pid=8")
    with pytest.raises(ValueError, match="PID"):
        _parse("\n".join(lines))


@pytest.mark.parametrize("plan", PLANS)
@pytest.mark.parametrize("component", COMPONENTS)
def test_each_component_call_count_is_independently_derived(plan: str, component: str) -> None:
    lines = _markers(plan)
    count = COUNTS_4B[plan][COMPONENTS.index(component)]
    lines[1] = lines[1].replace(f"{component}_calls={count}", f"{component}_calls={count + 1}")
    with pytest.raises(ValueError, match="schedule differs"):
        _parse("\n".join(lines), plan=plan)


@pytest.mark.parametrize("plan,component", [
    ("layer-layer", "projection"), ("layer-layer", "integrated"),
    ("encode-attention", "append"), ("decoder-layer", "attention"),
    ("decoder-layer", "projection"), ("decoder-layer", "mlp"),
    ("decoder-layer", "lm_head"), ("decoder-layer", "glue"),
    ("decoder-layer", "integrated"),
])
def test_inactive_components_cannot_claim_time_and_active_components_need_time(
        plan: str, component: str) -> None:
    lines = _markers(plan)
    ns = COUNTS_4B[plan][COMPONENTS.index(component)] * 10
    lines[1] = lines[1].replace(f"{component}_ns={ns}", f"{component}_ns={0 if ns else 1}")
    with pytest.raises(ValueError, match="schedule differs"):
        _parse("\n".join(lines), plan=plan)


@pytest.mark.parametrize("old,new", [
    ("total_ns=6140", "total_ns=6141"), (" calls=614", " calls=615"),
    (f"scope={SCOPE}", "scope=encode_append_attention"),
    ("timer=host_graph_execute_wall", "timer=dsp_kernel"),
    ("projection_ns=1440", "projection_ns=1441"),
    ("rows=128", "rows=1"),
    ("attention_ns=360 ", ""), ("glue_calls=289 ", ""),
    ("pid=7", "pid=7 pid=7"), ("pid=7", "pid=7 malformed"),
])
def test_forged_qnn_components_totals_scopes_and_fields_fail(old: str, new: str) -> None:
    lines = _markers()
    assert old in lines[1]
    lines[1] = lines[1].replace(old, new)
    with pytest.raises(ValueError):
        _parse("\n".join(lines))


@pytest.mark.parametrize("value", ["-1", "+1", "01", "1.0", "nan", "", str(1 << 64)])
def test_native_counter_fields_require_canonical_uint64_values(value: str) -> None:
    lines = _markers()
    lines[1] = lines[1].replace("total_ns=6140", f"total_ns={value}")
    with pytest.raises(ValueError):
        _parse("\n".join(lines))


@pytest.mark.parametrize("old,new", [
    ("linear_graph_executes=253", "linear_graph_executes=254"),
    ("decoder_glue_graph_executes=289", "decoder_glue_graph_executes=290"),
    ("hidden_host_roundtrips=0", "hidden_host_roundtrips=1"),
    ("cpu_elementwise_fallbacks=0", "cpu_elementwise_fallbacks=1"),
    ("duration_ns=6340", "duration_ns=6339"),
    ("duration_ns=6340", "duration_ns=0"),
])
def test_source_step_counters_and_wall_duration_are_cross_checked(old: str, new: str) -> None:
    lines = _markers()
    assert old in lines[0]
    lines[0] = lines[0].replace(old, new)
    with pytest.raises(ValueError):
        _parse("\n".join(lines))


@pytest.mark.parametrize("old,new", [
    ("outside_qnn_ns=200", "outside_qnn_ns=199"),
    ("outside_qnn_ns=200", "outside_qnn_ns=-1"),
    ("cpu_shadow_ns=0", "cpu_shadow_ns=181"),
    ("logits_recover_argmax_ns=20", "logits_recover_argmax_ns=201"),
    ("diagnostic_dump_enabled=0", "diagnostic_dump_enabled=2"),
    ("scope=within_decoder_step", "scope=whole_process"),
    ("cpu_shadow_ns=0 ", ""),
])
def test_shadow_recovery_and_host_wall_accounting_are_bounded(old: str, new: str) -> None:
    lines = _markers()
    assert old in lines[2]
    lines[2] = lines[2].replace(old, new)
    with pytest.raises(ValueError):
        _parse("\n".join(lines))


@pytest.mark.parametrize("shadow,dumps", [(0, 0), (180, 0), (180, 1)])
def test_shadow_and_dump_diagnostics_remain_explicit(shadow: int, dumps: int) -> None:
    result = _parse("\n".join(_markers(shadow=shadow, dumps=dumps)))
    step = result["steps"][0]
    assert step["cpu_shadow_ns"] == shadow
    assert step["diagnostic_dump_enabled"] is bool(dumps)


def test_eight_chunk_totals_and_order_are_preserved() -> None:
    log = "\n".join(line for index in range(8) for line in _markers(step=f"chunk_{index:03d}"))
    result = _parse(log, steps=8)
    assert [step["step"] for step in result["steps"]] == [f"chunk_{i:03d}" for i in range(8)]
    assert result["qnn_execute_ns"] == 8 * 6140
    assert result["duration_ns"] == 8 * 6340
    with pytest.raises(ValueError, match="coverage"):
        _parse(log, steps=7)


@pytest.mark.parametrize("names", [
    ["chunk_001"], ["chunk_000", "chunk_002"], ["chunk_001", "chunk_000"],
    ["prefill", "chunk_000"], ["decode_000"], ["prefill", "decode_001"],
])
def test_missing_reordered_or_mixed_step_schedules_fail(names: list[str]) -> None:
    log = "\n".join(line for step in names for line in _markers(step=step))
    with pytest.raises(ValueError, match="schedule"):
        _parse(log, steps=len(names))


@pytest.mark.parametrize("rows", [0, 1, 16, 127, 256])
def test_coherently_forged_chunk_rows_are_rejected(rows: int) -> None:
    with pytest.raises(ValueError, match="rows"):
        _parse("\n".join(_markers(rows=rows)))


def test_default_prefill_then_single_token_decode_schedule() -> None:
    log = "\n".join(
        [*_markers(step="prefill", rows=16),
         *_markers(step="decode_000", rows=1),
         *_markers(step="decode_001", rows=1)]
    )
    result = _parse(log, steps=3)
    assert [step["rows"] for step in result["steps"]] == [16, 1, 1]
    with pytest.raises(ValueError, match="rows"):
        _parse(log.replace("step=decode_001 rows=1", "step=decode_001 rows=16"), steps=3)


@pytest.mark.parametrize("parameter,value", [
    ("layers", 0), ("kv_heads", 0), ("query_heads", 0), ("pid", 0), ("steps", 0),
])
def test_invalid_execution_geometry_is_rejected(parameter: str, value: int) -> None:
    with pytest.raises(ValueError, match="geometry"):
        _parse("\n".join(_markers()), **{parameter: value})


def test_unknown_plan_is_rejected() -> None:
    with pytest.raises(ValueError, match="plan"):
        _parse("\n".join(_markers()), plan="auto")


def test_qnn_profiling_is_explicitly_marked_as_diagnostic() -> None:
    log = "\n".join([*_markers("decoder-layer"),
                     "DECODER_LAYER_PROFILE_EXECUTE layer=0 pid=7"])
    assert _parse(log, plan="decoder-layer")["profiled"] is True


def _dsp_profile(schema: int = 1) -> str:
    return (
        "PHASE4_ATTENTION_DSP_PROFILE backend=htp collect_performance=0 "
        f"schema={schema} qtimer_hz={19200000 if schema else 0} "
        f"packed_k_load_decode_ticks={10 if schema else 0} qk_ticks=0 "
        "softmax_ticks=0 packed_v_load_decode_ticks=0 pv_ticks=0 normalize_ticks=0 "
        f"total_ticks={20 if schema else 0} pid=7"
    )


@pytest.mark.parametrize("schema,expected", [(0, False), (1, True)])
def test_attention_kernel_profiling_is_not_misclassified_as_unprofiled(schema, expected):
    log = "\n".join([*_markers(), _dsp_profile(schema)])
    assert _parse(log)["profiled"] is expected


@pytest.mark.parametrize("mutation", [
    lambda marker: marker.replace("schema=1", "schema=2"),
    lambda marker: marker.replace("schema=1", "schema=0"),
    lambda marker: marker.replace("qtimer_hz=19200000", "qtimer_hz=0"),
    lambda marker: marker.replace("total_ticks=20", "total_ticks=0"),
    lambda marker: marker.replace("total_ticks=20", "total_ticks=9"),
    lambda marker: marker.replace("pid=7", "pid=8"),
    lambda marker: marker.replace("collect_performance=0", "collect_performance=2"),
    lambda marker: marker.replace("qk_ticks=0 ", ""),
    lambda marker: marker.replace("qk_ticks=0", "qk_ticks=-1"),
    lambda marker: marker + " schema=1",
    lambda marker: marker + " extra=1",
    lambda marker: "corrupt " + marker,
    lambda marker: "PHASE4_ATTENTION_DSP_PROFILE",
    lambda marker: marker + "\n" + marker,
])
def test_malformed_or_inconsistent_attention_profile_markers_fail_closed(mutation):
    with pytest.raises(ValueError):
        _parse("\n".join([*_markers(), mutation(_dsp_profile())]))


def test_partial_qnn_profile_still_marks_timing_as_diagnostic():
    log = "\n".join([*_markers("decoder-layer"), "DECODER_LAYER_PROFILE_EXECUTE"])
    assert _parse(log, plan="decoder-layer")["profiled"] is True


def test_embedded_qnn_profile_marker_cannot_hide_in_ordinary_timing():
    log = "\n".join([*_markers("decoder-layer"), "corrupt DECODER_LAYER_PROFILE_EXECUTE"])
    with pytest.raises(ValueError, match="malformed decoder-layer"):
        _parse(log, plan="decoder-layer")
