from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.runtime import full_model
from turboquant_qnn.runtime.device_kv import DeviceKVLayout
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
    ) == "decoder-layer"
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


def test_decoder_layer_receipt_binds_all_context_bytes(tmp_path: Path) -> None:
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
                         "graph_name": f"tq_decoder_layer_l{layer:03d}_r128",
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
    receipt_path = tmp_path / "decoder_layer_receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    def validate() -> None:
        full_model._validate_decoder_layer_receipt(tmp_path, tmp_path, manifest, tmp_path)

    validate()
    for key, value, error in (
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
