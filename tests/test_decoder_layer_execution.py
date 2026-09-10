from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.runtime import full_model
from turboquant_qnn.runtime.device_kv import DeviceKVLayout
from turboquant_qnn.runtime.execution_plans import (
    DECODER_LAYER_ALIASES, DECODER_LAYER_PLANS, EXECUTION_PLANS,
    canonical_execution_plan, decoder_layer_graph_name,
)
from turboquant_qnn.runtime.full_model import (
    assert_minimal_stage, expected_stage_files, optional_stage_files,
    optional_attention_stage_files, optional_shared_htp_stage_files, sha256_file,
)


def test_alias_keeps_existing_fused_implementation_and_defaults() -> None:
    assert full_model._resolve_decoder_execution_plan(
        "encode-attention", kv_append_backend="htp", attention_backend="htp"
    ) == "layer-fused"
    assert full_model._resolve_decoder_execution_plan(
        "decoder-layer", kv_append_backend="htp", attention_backend="htp"
    ) == "decoder-layer-fused-encode-attention"
    assert full_model._resolve_decoder_execution_plan(
        "auto", kv_append_backend="htp", attention_backend="htp"
    ) == "layer-layer"


def test_run_results_directory_isolates_evidence_and_preserves_legacy_paths(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact"
    stage = tmp_path / "stage"
    results = tmp_path / "results"
    assert full_model._run_result_paths(artifact, stage, None, "tq4") == (
        artifact, tmp_path / "stage-outputs-tq4"
    )
    assert full_model._run_result_paths(artifact, stage, results, "tq4") == (
        results, results / "outputs_tq4"
    )
    for target in (stage, stage / "results"):
        with pytest.raises(ValueError, match="outside the immutable stage"):
            full_model._run_result_paths(artifact, stage, target, "tq4")


def _layer_summary() -> str:
    return (
        "DECODER_LAYER_TIMING step=chunk_000 graph_executes=36 execute_ns=100 "
        "scope=full_decoder_layer pid=7\n"
        "DECODER_LAYER_SUMMARY graph_executes=36 execute_ns=100 "
        "persistent_mem_registrations=9414 invocation_mem_registrations=0 "
        "host_fallback=0 pid=7\n"
    )


@pytest.mark.parametrize("mutation", [
    ("graph_executes=36 execute_ns=100 persistent", "graph_executes=35 execute_ns=100 persistent"),
    ("execute_ns=100 persistent", "execute_ns=101 persistent"),
    ("persistent_mem_registrations=9414", "persistent_mem_registrations=9413"),
    ("invocation_mem_registrations=0", "invocation_mem_registrations=1"),
    ("host_fallback=0", "host_fallback=1"),
    ("scope=full_decoder_layer pid=7", "scope=full_decoder_layer pid=8"),
])
def test_decoder_layer_summary_rejects_forged_evidence(mutation: tuple[str, str]) -> None:
    args = dict(execution={"kv_commits": 36, "pid": 7},
                manifest={"model": {"num_hidden_layers": 36, "num_key_value_heads": 8}},
                execution_plan="decoder-layer", capacity=1024)
    result = full_model._parse_decoder_layer_summary(_layer_summary(), **args)
    assert result is not None and result["graph_executes"] == 36
    with pytest.raises(RuntimeError):
        full_model._parse_decoder_layer_summary(_layer_summary().replace(*mutation), **args)


def test_decoder_layer_markers_cannot_be_claimed_by_another_plan() -> None:
    with pytest.raises(RuntimeError, match="separate decoder plan"):
        full_model._parse_decoder_layer_summary(
            _layer_summary(), execution={}, manifest={}, execution_plan="layer-fused"
        )


def test_decoder_layer_unused_attention_adapter_does_not_claim_graph_executes() -> None:
    line = (
        "ATTENTION_BACKEND_SUMMARY backend=htp htp_attention_calls=36 cpu_attention_calls=0 "
        "adapter_graph_executes=0 adapter_input_copies=0 adapter_input_copy_bytes=0 "
        "adapter_output_copies=0 adapter_output_copy_bytes=0 kv_output_staging_copies=0 "
        "adapter_sessions_created=1 adapter_persistent_mem_registrations=10 "
        "adapter_plane_reregistrations=0 adapter_rejected_calls=0 granularity=fused "
        "executes_per_logical_call=0 dispatch=one_decoder_layer_graph "
        "dense_kv_materialization_bytes=0 host_fallback=0 pid=7"
    )
    args = dict(expected_backend="htp", execution={"kv_commits": 36},
                manifest={"model": {"num_attention_heads": 32}},
                execution_plan="decoder-layer")
    result = full_model._parse_attention_backend_summary(line, **args)
    assert result["adapter_graph_executes"] == 0
    for old, new in (("adapter_graph_executes=0", "adapter_graph_executes=36"),
                     ("adapter_input_copies=0", "adapter_input_copies=1"),
                     ("one_decoder_layer_graph", "one_layer_fused_encode_append_attention")):
        with pytest.raises(RuntimeError):
            full_model._parse_attention_backend_summary(line.replace(old, new), **args)


def test_decoder_layer_resident_summary_counts_only_final_norm_and_lm() -> None:
    line = (
        "PHASE5_DECODER_STEP step=chunk_000 rows=128 duration_ns=1000 "
        "linear_graph_executes=1 decoder_glue_graph_executes=1 "
        "hidden_host_roundtrips=0 cpu_elementwise_fallbacks=0 pid=7\n"
        "DECODER_BACKEND_SUMMARY backend=htp sessions_created=1 workspaces_created=1 "
        "graph_executes=1 linear_graph_executes=1 persistent_mem_registrations=10 "
        "linear_mem_registrations=2 invocation_mem_registrations=0 "
        "host_hidden_loads=1 host_hidden_load_bytes=1310720 host_intermediate_copies=0 "
        "cpu_elementwise_fallbacks=0 rejected_calls=0 hidden_allocation=rpcmem "
        "host_fallback=0 pid=7"
    )
    args = dict(expected_backend="htp", execution={"kv_commits": 36, "htp_calls": 37},
                manifest={"model": {"num_hidden_layers": 36},
                          "evaluation": {"execution_profile": "chunk_ppl_128"}},
                execution_plan="decoder-layer")
    result = full_model._parse_decoder_backend_summary(line, **args)
    assert result["graph_executes"] == result["linear_graph_executes"] == 1
    with pytest.raises(RuntimeError):
        full_model._parse_decoder_backend_summary(
            line.replace("linear_graph_executes=1 persistent", "linear_graph_executes=37 persistent"), **args
        )


def test_decoder_layer_stage_is_all_or_nothing_and_requires_package() -> None:
    base = (expected_stage_files(36) | optional_stage_files()
            | optional_attention_stage_files() | optional_shared_htp_stage_files())
    extra = {f"kv_attention/decoder_layer/decoder_layers_s{i:03d}_r128.SM8850.bin"
             for i in range(9)}
    extra.add("kv_attention/decoder_layer/decoder_layer_receipt.json")
    assert_minimal_stage(base | extra, require_complete=True, num_layers=36)
    with pytest.raises(ValueError, match="partial HTP decoder-layer"):
        assert_minimal_stage(base | (extra - {sorted(extra)[0]}), num_layers=36)
    with pytest.raises(ValueError, match="unified attention"):
        assert_minimal_stage((base | extra) - optional_attention_stage_files(), num_layers=36)


@pytest.mark.parametrize("plan", DECODER_LAYER_PLANS)
def test_decoder_layer_receipt_binds_all_context_bytes(tmp_path: Path, plan: str) -> None:
    manifest = {"model": {"num_hidden_layers": 8, "num_key_value_heads": 8,
                          "head_dim": 128}}
    layout = DeviceKVLayout(8, 8, 128, 1024)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    packages = {}
    for name in ("libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so"):
        (tmp_path / name).write_bytes(name.encode())
        packages[name] = sha256_file(tmp_path / name)
    contexts = []
    for layer in range(8):
        name = f"decoder_layers_s{layer // 4:03d}_r128.SM8850.bin"
        path = tmp_path / name
        path.write_bytes(bytes([layer // 4 + 1]))
        contexts.append({"layer": layer, "context_index": layer // 4, "binary": name,
                         "graph_name": decoder_layer_graph_name(layer, 128, plan),
                         "state_layout": [
                             1, layout.total_bytes,
                             layout.key_indices_offset + layer * layout.index_layer_stride,
                             layout.value_indices_offset + layer * layout.index_layer_stride,
                             layout.key_norms_offset + layer * layout.norm_layer_stride,
                             layout.value_norms_offset + layer * layout.norm_layer_stride,
                             8, 1024, 128, layout.index_head_stride, layout.norm_head_stride, 0,
                         ],
                         "sha256": sha256_file(path), "bytes": 1})
    receipt = {"schema_version": 2, "context_shard_layers": 4,
               "source_manifest_sha256": sha256_file(tmp_path / "manifest.json"),
               "status": "BUILT_REQUIRES_HARDWARE_CORRECTNESS", "requested_layers": list(range(8)),
               "model_source_sha256": sha256_file(full_model.ROOT / "device/tq_htp_decoder_layer_model.cpp"),
               "model": manifest["model"], "rows": 128, "debug_outputs": False,
               "capacity": 1024, "kv_state_bytes": layout.total_bytes,
               "kv_state_contract": "current_packed_split_io_slots_v1",
               "state_layout_words": 12, "op_package_runtime_sha256": packages,
               "contexts": contexts}
    if plan != "decoder-layer":
        receipt["execution_plan"] = plan
    receipt_path = tmp_path / "decoder_layer_receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    def validate() -> None:
        full_model._validate_decoder_layer_receipt(tmp_path, tmp_path, manifest, tmp_path)

    validate()
    other = "decoder-layer-fused-encode-attention" if canonical_execution_plan(plan) == "decoder-layer-separate-encode-attention" else "decoder-layer-separate-encode-attention"
    with pytest.raises(RuntimeError, match="execution plan differs"):
        full_model._validate_decoder_layer_receipt(
            tmp_path, tmp_path, manifest, tmp_path, expected_execution_plan=other)
    full_model._validate_decoder_layer_receipt(
        tmp_path, tmp_path, manifest, tmp_path, expected_execution_plan=plan)
    # Old build receipts must also bind successfully to a new CLI request,
    # without changing the receipt or the graph names inside its contexts.
    original_receipt_bytes = receipt_path.read_bytes()
    full_model._validate_decoder_layer_receipt(
        tmp_path, tmp_path, manifest, tmp_path,
        expected_execution_plan=canonical_execution_plan(plan))
    assert receipt_path.read_bytes() == original_receipt_bytes
    for key, value, error in (
        ("execution_plan", "unknown", "execution plan differs"),
        ("schema_version", 1, "incompatible"),
        ("context_shard_layers", 1, "incompatible"),
        ("kv_state_contract", "output_only", "incompatible"),
        ("kv_state_bytes", layout.total_bytes + 64, "allocation differs"),
        ("op_package_runtime_sha256", {}, "op packages differ"),
    ):
        receipt_path.write_text(json.dumps({**receipt, key: value}))
        with pytest.raises(RuntimeError, match=error):
            validate()
    receipt_path.write_text(json.dumps({**receipt, "status": "BUILDING"}))
    with pytest.raises(RuntimeError, match="incompatible"):
        validate()
    receipt_path.write_text(json.dumps({**receipt, "requested_layers": [0]}))
    with pytest.raises(RuntimeError, match="every layer"):
        validate()
    for key, value in (("context_index", 0), ("sha256", "0" * 64), ("bytes", 2)):
        forged = json.loads(json.dumps(receipt))
        forged["contexts"][5][key] = value
        receipt_path.write_text(json.dumps(forged))
        with pytest.raises(RuntimeError, match="inventory mismatch at layer 5"):
            validate()
    receipt_path.write_text(json.dumps(receipt))
    (tmp_path / contexts[1]["binary"]).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="inventory mismatch"):
        validate()


def test_public_plan_order_and_split_routes_are_distinct() -> None:
    assert EXECUTION_PLANS.index("layer-layer") < EXECUTION_PLANS.index("decoder-layer-separate-encode-attention")
    assert EXECUTION_PLANS.index("decoder-layer-separate-encode-attention") < EXECUTION_PLANS.index("decoder-layer-fused-encode-attention")
    for plan in ("decoder-layer-separate-encode-attention", "decoder-layer-fused-encode-attention"):
        assert full_model._resolve_decoder_execution_plan(
            plan, kv_append_backend="htp", attention_backend="htp") == plan
        assert plan.replace("-", "_") != "decoder_layer"
    assert decoder_layer_graph_name(1, 128, "decoder-layer-separate-encode-attention") == "tq_decoder_layer_split_l001_r128"
    assert decoder_layer_graph_name(1, 128, "decoder-layer-fused-encode-attention") == decoder_layer_graph_name(1, 128, "decoder-layer")


@pytest.mark.parametrize("plan", DECODER_LAYER_PLANS)
def test_execution_marker_rejects_other_integrated_variant(plan: str) -> None:
    marker = (f"TQ_EXECUTION_PLAN name={plan} kv_encode_granularity=layer "
              "attention_granularity=layer kv_encode_executes_per_layer=1 "
              "kv_encode_op_scope=all-head kv_encode_ops_per_graph=1 "
              "attention_executes_per_layer=1 fusion=decoder-layer pid=7")
    manifest = {"model": {"num_key_value_heads": 8, "num_attention_heads": 32}}
    assert full_model._parse_execution_plan(marker, plan, manifest)["name"] == plan
    canonical = canonical_execution_plan(plan)
    assert full_model._parse_execution_plan(marker, canonical, manifest)["name"] == canonical
    other = "decoder-layer-fused-encode-attention" if canonical == "decoder-layer-separate-encode-attention" else "decoder-layer-separate-encode-attention"
    with pytest.raises(RuntimeError, match="differs from request"):
        full_model._parse_execution_plan(marker, other, manifest)


@pytest.mark.parametrize("alias, canonical", DECODER_LAYER_ALIASES.items())
def test_legacy_plans_route_to_new_names_without_renaming_graphs(alias: str, canonical: str) -> None:
    assert full_model._resolve_decoder_execution_plan(
        alias, kv_append_backend="htp", attention_backend="htp") == canonical
    assert decoder_layer_graph_name(1, 128, alias) == decoder_layer_graph_name(1, 128, canonical)


@pytest.mark.parametrize("plan", DECODER_LAYER_PLANS)
def test_staged_shell_normalizes_plan_before_native_args_and_output_tags(plan: str) -> None:
    script = full_model._device_script(
        "/data/local/tmp/test", {"execution_profile": "chunk_ppl_128"})
    # Execute only option resolution; do not launch a runner or touch a device.
    start = script.index('EXECUTION_PLAN="${13:-auto}"')
    stop = script.index('BACKEND_ARGS=""', start)
    command = ('KV_APPEND_BACKEND=htp\nATTENTION_BACKEND=htp\n' + script[start:stop]
               + 'printf "%s\\n" "$EXECUTION_PLAN"\n')
    result = subprocess.run(
        ["sh", "-c", command, "plan-test", *(["unused"] * 12), plan],
        text=True, capture_output=True, check=True)
    assert result.stdout.strip() == canonical_execution_plan(plan)
