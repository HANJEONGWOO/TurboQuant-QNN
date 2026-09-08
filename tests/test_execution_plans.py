from __future__ import annotations

from pathlib import Path

import pytest

from scripts.runtime import full_model


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("plan", "append_granularity", "attention_granularity", "append_executes", "attention_executes", "fusion"),
    (
        ("head-head", "head", "head", 16, 32, "none"),
        ("head-layer", "head", "layer", 16, 1, "none"),
        ("layer-head", "layer", "head", 1, 32, "none"),
        ("layer-layer", "layer", "layer", 1, 1, "none"),
        ("layer-fused", "layer", "layer", 1, 1, "encode-append-attention"),
    ),
)
def test_execution_plan_marker_binds_all_selectable_dispatch_schedules(
    plan: str,
    append_granularity: str,
    attention_granularity: str,
    append_executes: int,
    attention_executes: int,
    fusion: str,
) -> None:
    manifest = {
        "model": {"num_key_value_heads": 8, "num_attention_heads": 32}
    }
    log = (
        f"TQ_EXECUTION_PLAN name={plan} "
        f"kv_encode_granularity={append_granularity} "
        f"attention_granularity={attention_granularity} "
        f"kv_encode_executes_per_layer={append_executes} "
        f"kv_encode_op_scope={'all-head' if append_granularity == 'layer' else 'single-head'} "
        "kv_encode_ops_per_graph=1 "
        f"attention_executes_per_layer={attention_executes} fusion={fusion} pid=7\n"
    )
    parsed = full_model._parse_execution_plan(log, plan, manifest)
    assert parsed["kv_encode_executes_per_layer"] == append_executes
    assert parsed["kv_encode_ops_per_graph"] == 1
    assert parsed["attention_executes_per_layer"] == attention_executes


def test_execution_plan_marker_rejects_a_forged_dispatch_count() -> None:
    manifest = {
        "model": {"num_key_value_heads": 8, "num_attention_heads": 32}
    }
    log = (
        "TQ_EXECUTION_PLAN name=layer-head kv_encode_granularity=layer "
        "attention_granularity=head kv_encode_executes_per_layer=16 "
        "kv_encode_op_scope=all-head kv_encode_ops_per_graph=1 "
        "attention_executes_per_layer=32 fusion=none pid=7\n"
    )
    with pytest.raises(RuntimeError, match="differs from request"):
        full_model._parse_execution_plan(log, "layer-head", manifest)


def test_historical_execution_plan_marker_without_fusion_remains_parseable() -> None:
    manifest = {
        "model": {"num_key_value_heads": 8, "num_attention_heads": 32}
    }
    log = (
        "TQ_EXECUTION_PLAN name=layer-layer kv_encode_granularity=layer "
        "attention_granularity=layer kv_encode_executes_per_layer=1 "
        "kv_encode_op_scope=all-head kv_encode_ops_per_graph=1 "
        "attention_executes_per_layer=1 pid=7\n"
    )
    parsed = full_model._parse_execution_plan(log, "layer-layer", manifest)
    assert parsed["fusion"] == "none"


def test_layer_append_is_one_allhead_op_and_head_attention_selects_query_heads() -> None:
    layer_model = (
        ROOT / "device/tq_htp_kv_encode_append_allhead_model.cpp"
    ).read_text()
    layer_op = (ROOT / "device/tq_kv_encode_append_allhead_op.cpp").read_text()
    attention_model = (ROOT / "device/tq_htp_decode_attention_model.cpp").read_text()
    attention_op = (ROOT / "device/tq_decode_attention_fused_op.cpp").read_text()
    assert '"TqKvEncodeAppendAllHeadFp16"' in layer_model
    assert '"TqKvEncodeAppendAllHeadTq4"' in layer_model
    assert layer_model.count("model.addNode") == 2  # compile-time FP16/TQ4 arms
    assert "tqKvEncodeAppendAllHeadFp16Impl" in layer_op
    assert "tqKvEncodeAppendAllHeadTq4Impl" in layer_op
    assert '"query_head_selector"' in attention_model
    assert "query_head_selector >= static_cast<int32_t>(query_heads)" in attention_op


@pytest.mark.parametrize(
    ("requested", "append_backend", "attention_backend", "expected"),
    (
        ("auto", "htp", "htp", "layer-layer"),
        ("auto", "cpu", "cpu", "head-layer"),
        ("auto", "htp", "cpu", "head-layer"),
        ("layer-fused", "htp", "htp", "layer-fused"),
    ),
)
def test_execution_plan_auto_resolution(
    requested: str,
    append_backend: str,
    attention_backend: str,
    expected: str,
) -> None:
    assert full_model._resolve_decoder_execution_plan(
        requested,
        kv_append_backend=append_backend,
        attention_backend=attention_backend,
    ) == expected


def test_default_execution_plan_selects_layer_layer_for_joint_htp() -> None:
    runner = (ROOT / "device/runtime/turboquant_full_model.cpp").read_text()
    assert 'std::string decoder_execution_plan = "auto"' in runner
    assert '? "layer-layer"' in runner
    assert "TQ_EXECUTION_PLAN name=" in runner
    assert "tq_kv_append_htp_prepare_layer" in runner
    assert "tq_decode_attention_htp_set_granularity" in runner


def test_layer_fused_plan_is_one_graph_one_op_and_remains_flag_selectable() -> None:
    model = (ROOT / "device/tq_htp_encode_append_attention_model.cpp").read_text()
    op = (ROOT / "device/tq_encode_append_attention_state_op.cpp").read_text()
    runner = (ROOT / "device/runtime/turboquant_full_model.cpp").read_text()
    assert model.count("model.addNode") == 1
    assert '"TqEncodeAppendAttentionTq4Chunk"' in model
    assert "tqKvEncodeAppendAllHeadTq4Raw" in op
    assert "tqDecodeAttentionTq4Raw" in op
    assert 'decoder_execution_plan == "layer-fused"' in runner
    assert "tq_encode_append_attention_htp" in runner
