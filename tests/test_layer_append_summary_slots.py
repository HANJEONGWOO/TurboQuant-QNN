"""Summary evidence must distinguish prepared layer slots from head handles."""

import pytest

from scripts.runtime.full_model import _parse_kv_append_backend_summary


def _parse(plan="layer-layer", *, backend="htp", appends=288, **overrides):
    fused = plan in ("layer-fused", "decoder-layer")
    layer = plan.startswith("layer-")
    htp = backend == "htp"
    executes_per_call = 0 if not htp or fused else 1 if layer else 16
    fields = {
        "backend": backend,
        "htp_append_calls": appends if htp else 0,
        "cpu_append_calls": 0 if htp else appends,
        "cpu_attention_calls": 0 if htp else appends,
        "htp_attention_calls": appends if htp else 0,
        "adapter_graph_executes": appends * executes_per_call,
        "adapter_input_copies": appends * 9 if htp and not fused else 0,
        "adapter_input_copy_bytes": appends * 1050756 if htp and not fused else 0,
        "kv_output_staging_copies": 0,
        "adapter_sessions_created": 1 if htp else 0,
        "adapter_persistent_mem_registrations": 9225 if htp else 0,
        "adapter_transient_mem_registrations": 0,
        "adapter_rejected_calls": 0,
        "granularity": "cpu" if not htp else "fused" if fused else "layer" if layer else "head",
        "executes_per_logical_call": executes_per_call,
        "host_fallback": 0,
        "pid": 7,
    }
    fields.update(overrides)
    log = "KV_APPEND_BACKEND_SUMMARY " + " ".join(
        f"{key}={value}" for key, value in fields.items()
    ) + "\n"
    return _parse_kv_append_backend_summary(
        log, expected_backend=backend, execution={"kv_commits": appends},
        manifest={"model": {"num_key_value_heads": 8}}, execution_plan=plan,
    )


@pytest.mark.parametrize("plan", ["layer-layer", "layer-head"])
def test_layer_append_requires_prepared_slots(plan):
    result = _parse(plan)
    assert result["adapter_persistent_mem_registrations"] > 0
    assert result["adapter_transient_mem_registrations"] == 0


@pytest.mark.parametrize("plan", ["layer-layer", "layer-head"])
@pytest.mark.parametrize("field,value", [
    ("adapter_persistent_mem_registrations", 0),
    ("adapter_transient_mem_registrations", 1),
    ("adapter_transient_mem_registrations", 9999),
])
def test_each_layer_slot_registration_claim_is_checked_independently(plan, field, value):
    with pytest.raises(RuntimeError, match=field):
        _parse(plan, **{field: value})


@pytest.mark.parametrize("plan", ["head-head", "head-layer"])
def test_head_append_retains_its_transient_registration_contract(plan):
    result = _parse(plan, adapter_transient_mem_registrations=288 * 16)
    assert result["adapter_transient_mem_registrations"] == 288 * 16


def test_cpu_append_does_not_need_htp_slot_handles():
    result = _parse(backend="cpu")
    assert result["adapter_persistent_mem_registrations"] == 0


@pytest.mark.parametrize("plan", ["layer-fused", "decoder-layer"])
def test_fused_plan_does_not_claim_separate_append_slot_execution(plan):
    result = _parse(plan, adapter_persistent_mem_registrations=0)
    assert result["adapter_graph_executes"] == 0


def test_no_append_execution_does_not_claim_slot_usage():
    result = _parse(appends=0, adapter_persistent_mem_registrations=0)
    assert result["adapter_graph_executes"] == 0
