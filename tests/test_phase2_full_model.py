from __future__ import annotations

import copy
import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import numpy as np

import scripts.runtime.full_model as full_model_script
import turboquant_qnn.runtime.full_model as full_model_contract
from turboquant_qnn.runtime.full_model import (
    ACTIVATION_RANGE_GUARD,
    CALIBRATION_POLICIES,
    CHUNK_PPL_CALIBRATION_SOURCE_FILES,
    CHUNK_PPL_CHUNKS,
    CHUNK_PPL_DATASET_MAX_ROWS,
    CHUNK_PPL_EVALUATION_TEXT_SHA256,
    CHUNK_PPL_INPUT_TOKENS,
    CHUNK_PPL_ROWS,
    CHUNK_PPL_TARGETS,
    CHUNK_PPL_TOKEN_IDS_SHA256,
    DEFAULT_DATASET,
    DEFAULT_DATASET_CONFIG,
    DEFAULT_DATASET_REVISION,
    DEFAULT_CALIBRATION_DECODE_STEPS,
    DEFAULT_CALIBRATION_SAMPLES,
    BUILD_RECEIPT_SCHEMA,
    CONTEXT_RECEIPT_SCHEMA,
    EXECUTION_PROFILE_CHUNK_PPL_128,
    FULL_MODEL_KV_ATTENTION_ABI,
    FULL_MODEL_KV_READ_CONTRACT,
    FULL_MODEL_SCHEMA,
    HTP_CONTEXT_TARGET_V81,
    LEGACY_FULL_MODEL_SCHEMA,
    FULL_MODEL_NATIVE_SOURCE_FILES,
    LINEAR_NAMES,
    MODEL_QWEN3_4B,
    QNN_DATATYPE_FLOAT_32,
    QNN_DATATYPE_FLOAT_16,
    QNN_DATATYPE_SFIXED_POINT_16,
    QNN_DATATYPE_SFIXED_POINT_8,
    QNN_DATATYPE_UFIXED_POINT_16,
    WEIGHT_PROFILE_ALL_W16A16,
    WEIGHT_PROFILE_ALL_FP16,
    WEIGHT_PROFILE_QKV_W16A16,
    WEIGHT_PROFILE_W8A16,
    activation_transport_contract,
    assert_minimal_stage,
    optional_stage_files,
    optional_shared_htp_stage_files,
    build_device_plan,
    build_receipt_id,
    chunk_ppl_calibration_source_fingerprint,
    context_shards,
    expected_event_stream,
    expected_calibration_samples,
    expected_execution,
    expected_graphs,
    execution_graph_shapes,
    execution_steps,
    expected_stage_files,
    full_model_native_source_hashes,
    full_model_native_source_sha256,
    full_model_kv_attention_contract,
    geometry_kv_interface,
    graph_quantization_contract,
    make_build_receipt_inputs,
    parse_remote_file_inventory,
    parse_remote_file_hashes,
    parse_plan,
    pinned_model_contract,
    validate_dataset_provenance,
    validate_chunk_ppl_calibration_sources,
    validate_full_model_manifest,
    validate_graph_coverage,
    validate_qnn_dlc_contract,
    validate_remote_dir,
    validate_stage_source_files,
    verify_file_descriptor,
    verify_device_log,
    verify_pulled_outputs,
    verify_remote_file_hashes,
    weight_quantization_contract,
)


def test_htp_attention_shadow_summary_is_fail_closed() -> None:
    line = (
        "ATTENTION_SHADOW_SUMMARY enabled=1 calls=84 "
        "worst_relative_rms=1.5e-06 minimum_cosine=1 "
        "worst_normalized_max_abs=2e-06 worst_max_abs=3e-06 "
        "max_relative_rms_gate=0.0002 min_cosine_gate=0.999999 "
        "max_normalized_max_abs_gate=0.00005 pid=7\n"
    )
    result = full_model_script._parse_attention_shadow_summary(
        line, enabled=True, expected_calls=84
    )
    assert result["calls"] == 84
    assert result["worst_relative_rms"] == pytest.approx(1.5e-06)
    assert result["max_normalized_max_abs_gate"] == pytest.approx(5.0e-5)
    with pytest.raises(RuntimeError, match="shadow gate"):
        full_model_script._parse_attention_shadow_summary(
            line.replace("1.5e-06", "0.01"), enabled=True, expected_calls=84
        )
    with pytest.raises(RuntimeError, match="shadow gate"):
        full_model_script._parse_attention_shadow_summary(
            line, enabled=False, expected_calls=84
        )
    with pytest.raises(RuntimeError, match="shadow gate"):
        full_model_script._parse_attention_shadow_summary(
            line.replace(
                "worst_normalized_max_abs=2e-06",
                "worst_normalized_max_abs=0.000051",
            ),
            enabled=True,
            expected_calls=84,
        )


def test_attention_numerics_and_selected_shadow_coverage_are_fail_closed() -> None:
    numerics = (
        "ATTENTION_NUMERICS backend=htp algorithm=packed-online "
        "cpu_control_algorithm=two-pass shadow_reference=packed-online pid=7\n"
    )
    parsed_numerics = full_model_script._parse_attention_numerics(
        numerics,
        expected_backend="htp",
        cpu_attention_algorithm="two-pass",
        attention_shadow_reference="packed-online",
    )
    assert parsed_numerics["algorithm"] == "packed-online"
    with pytest.raises(RuntimeError, match="differs from CLI"):
        full_model_script._parse_attention_numerics(
            numerics,
            expected_backend="htp",
            cpu_attention_algorithm="two-pass",
            attention_shadow_reference="two-pass",
        )

    coverage = (
        "ATTENTION_SHADOW_COVERAGE mode=selected reference=packed-online "
        "requested_sequences=128,256,512,1024 "
        "matched_sequences=128,256,512,1024 expected_calls=144 "
        "actual_calls=144 pid=7\n"
    )
    parsed_coverage = full_model_script._parse_attention_shadow_coverage(
        coverage,
        automatic=False,
        requested_sequences=(128, 256, 512, 1024),
        reference="packed-online",
        layers=36,
        total_attention_calls=288,
    )
    assert parsed_coverage["expected_calls"] == 144
    assert parsed_coverage["matched_sequences"][-1] == 1024
    with pytest.raises(RuntimeError, match="coverage is incomplete"):
        full_model_script._parse_attention_shadow_coverage(
            coverage.replace("matched_sequences=128,256,512,1024", "matched_sequences=128,256,512"),
            automatic=False,
            requested_sequences=(128, 256, 512, 1024),
            reference="packed-online",
            layers=36,
            total_attention_calls=288,
        )


def test_cpu_attention_algorithm_and_shadow_boundaries_have_distinct_outputs() -> None:
    assert full_model_script._chunk_runtime_names(
        "tq4-lm-wht", cpu_attention_algorithm="packed-online"
    ) == (
        "tq4-lm-wht.cpu_packed_online.cpu_append",
        "outputs_tq4-lm-wht.cpu_packed_online.cpu_append",
        "tq_cache_tq4-lm-wht.cpu_packed_online.cpu_append.bin",
    )
    assert full_model_script._chunk_runtime_names(
        "tq4-lm-wht",
        cpu_attention_algorithm="packed-online",
        kv_append_backend="htp",
    ) == (
        "tq4-lm-wht.cpu_packed_online",
        "outputs_tq4-lm-wht.cpu_packed_online",
        "tq_cache_tq4-lm-wht.cpu_packed_online.bin",
    )
    assert full_model_script._chunk_runtime_names(
        "tq4-lm-wht",
        "htp",
        "rpcmem",
        "two-pass",
        "packed-online",
        (128, 256, 384, 512, 640, 768, 896, 1024),
        "htp",
    )[0] == (
        "tq4-lm-wht.htp_attention.shadow_packed_online."
        "s128-256-384-512-640-768-896-1024"
    )
    with pytest.raises(ValueError, match="sorted and unique"):
        full_model_script._attention_output_tag(
            "fp16", attention_shadow_sequences=(256, 128)
        )


def _hash(character: str) -> str:
    return hashlib.sha256(character.encode()).hexdigest()


def test_full_model_native_source_identity_binds_cpp_and_public_header(tmp_path: Path):
    expected_files = (
        "device/runtime/turboquant_full_model.cpp",
        "device/runtime/benchmark_metrics.h",
        "device/tq_graph_residency.h",
        "device/tq_mem_registration.h",
        "device/tq_kv_append_htp.cpp",
        "device/tq_kv_append_slots_api.h",
        "device/tq_decode_attention_htp.cpp",
        "device/tq_encode_append_attention_slots.h",
        "device/tq_decoder_resident_htp.cpp",
        "device/tq_decoder_resident_api.h",
        "device/tq_decoder_layer_htp.cpp",
        "device/tq_decoder_layer_api.h",
        "device/turboquant_custom_op_api.h",
    )
    assert FULL_MODEL_NATIVE_SOURCE_FILES == expected_files
    for relative in expected_files:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"original:{relative}")

    hashes = full_model_native_source_hashes(tmp_path)
    baseline = full_model_native_source_sha256(tmp_path)
    assert tuple(hashes) == expected_files
    assert hashes == {
        relative: hashlib.sha256(f"original:{relative}".encode()).hexdigest()
        for relative in expected_files
    }

    for changed in expected_files:
        path = tmp_path / changed
        original = path.read_bytes()
        path.write_bytes(original + b"\nchanged")
        assert full_model_native_source_sha256(tmp_path) != baseline
        path.write_bytes(original)

    (tmp_path / expected_files[-1]).unlink()
    with pytest.raises(FileNotFoundError):
        full_model_native_source_sha256(tmp_path)


def test_chunk_ppl_calibration_source_identity_binds_every_dependency(
    tmp_path: Path,
):
    for relative in CHUNK_PPL_CALIBRATION_SOURCE_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"original:{relative}")

    baseline = chunk_ppl_calibration_source_fingerprint(tmp_path)
    assert set(baseline["files"]) == set(CHUNK_PPL_CALIBRATION_SOURCE_FILES)
    assert baseline["combined_sha256"] == hashlib.sha256(
        full_model_contract.canonical_json(baseline["files"])
    ).hexdigest()

    for changed in CHUNK_PPL_CALIBRATION_SOURCE_FILES:
        path = tmp_path / changed
        original = path.read_bytes()
        path.write_bytes(original + b"\nchanged")
        assert chunk_ppl_calibration_source_fingerprint(tmp_path) != baseline
        path.write_bytes(original)

    (tmp_path / CHUNK_PPL_CALIBRATION_SOURCE_FILES[-1]).unlink()
    with pytest.raises(FileNotFoundError):
        chunk_ppl_calibration_source_fingerprint(tmp_path)


def test_full_model_persistent_contexts_are_file_backed_and_release_clean_pages():
    source = (Path(__file__).parents[1] / "device" / "runtime" / "turboquant_full_model.cpp").read_text()
    assert "mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE" in source
    assert "QNN_CONTEXT_CONFIG_PERSISTENT_BINARY" in source
    assert "context.resident.discard_clean_pages();" in source
    assert "madvise(mapping_, bytes_, MADV_DONTNEED)" in source
    assert "context.bytes = read_all_bytes(context.path)" not in source


def test_full_model_stage_validator_rejects_changed_native_source_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    artifact_dir = tmp_path / "artifacts"
    stage_dir = tmp_path / "stage"
    artifact_dir.mkdir()
    stage_dir.mkdir()
    manifest_path = artifact_dir / "manifest.json"
    plan_path = stage_dir / "full_model.plan"
    manifest_path.write_text("{}\n")
    plan_path.write_text("plan\n")
    native_digest = _hash("cpp-and-public-header")
    monkeypatch.setattr(
        full_model_script,
        "full_model_native_source_sha256",
        lambda _root: native_digest,
    )
    monkeypatch.setattr(
        full_model_script, "assert_minimal_stage", lambda *_args, **_kwargs: None
    )
    provenance = {
        "schema_version": full_model_script.STAGE_PROVENANCE_SCHEMA,
        "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "runner_source_sha256": native_digest,
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "remote_dir": "/data/local/tmp/turboquant-phase2",
        "files": full_model_script.stage_file_hashes(stage_dir),
    }
    (stage_dir / "stage_provenance.json").write_text(json.dumps(provenance))

    assert (
        full_model_script._verify_stage(
            stage_dir, artifact_dir, "/data/local/tmp/turboquant-phase2"
        )
        == provenance
    )
    monkeypatch.setattr(
        full_model_script,
        "full_model_native_source_sha256",
        lambda _root: _hash("changed-public-header"),
    )
    with pytest.raises(RuntimeError, match="stage provenance is stale"):
        full_model_script._verify_stage(
            stage_dir, artifact_dir, "/data/local/tmp/turboquant-phase2"
        )


def _model():
    return {
        "id": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "source_dtype": "BFLOAT16",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": True,
    }


def test_qwen3_4b_contract_graphs_contexts_and_stage_are_model_selectable():
    model = pinned_model_contract(MODEL_QWEN3_4B)
    assert model["num_hidden_layers"] == 36
    assert model["hidden_size"] == 2560
    assert model["num_attention_heads"] == 32
    assert model["num_key_value_heads"] == 8
    assert model["head_dim"] == 128
    assert expected_calibration_samples(MODEL_QWEN3_4B) == 32
    assert expected_calibration_samples("Qwen/Qwen3-1.7B") == 16

    default_graphs = expected_graphs(model)
    assert len(default_graphs) == 36 * 7 * 2 + 2 == 506
    assert len(context_shards(36)) == 10

    chunk_graphs = expected_graphs(
        model,
        prefill_tokens=CHUNK_PPL_ROWS,
        graph_shapes=execution_graph_shapes(EXECUTION_PROFILE_CHUNK_PPL_128),
    )
    assert len(chunk_graphs) == 36 * 7 + 1 == 253
    assert len(context_shards(36, graph_shapes=("prefill",))) == 10

    stage = expected_stage_files(36)
    assert "contexts/decoder_08.SM8850.bin" in stage
    assert "contexts/decoder_09.SM8850.bin" not in stage
    assert "static/layers/035/codebook.f32" in stage
    assert_minimal_stage(stage, require_complete=True, num_layers=36)


def _dataset(split: str, text: str, token: str):
    sample_count = DEFAULT_CALIBRATION_SAMPLES if split == "train" else 1
    return {
        "dataset": DEFAULT_DATASET,
        "config": DEFAULT_DATASET_CONFIG,
        "revision": DEFAULT_DATASET_REVISION,
        "split": split,
        "arrow_files": [{"filename": f"{split}.arrow", "bytes": 123, "sha256": _hash(split[0])}],
        "samples": [
            {
                "indices": [index],
                "text_sha256": _hash(f"{text}:{index}"),
                "token_sha256": _hash(f"{token}:{index}"),
                "token_count": (
                    16 + DEFAULT_CALIBRATION_DECODE_STEPS
                    if split == "train"
                    else 18
                ),
            }
            for index in range(sample_count)
        ],
    }


def _qnn(graph, weight_bits: int = 8):
    return {
        "input": {
            "name": "x",
            "dtype": QNN_DATATYPE_UFIXED_POINT_16,
            "dimensions": graph["input_dimensions"],
            "scale": 0.01,
            "offset": -123,
        },
        "output": {
            "name": "y",
            "dtype": QNN_DATATYPE_UFIXED_POINT_16,
            "dimensions": graph["output_dimensions"],
            "scale": 0.02,
            "offset": -456,
        },
        "weight": {
            "dtype": (
                QNN_DATATYPE_SFIXED_POINT_16
                if weight_bits == 16
                else QNN_DATATYPE_SFIXED_POINT_8
            ),
            "bitwidth": weight_bits,
            "axis": 0,
            "symmetric": True,
            "offset": 0,
        },
    }


def _qnn_fp16(graph):
    return {
        "numeric_format": "fp16",
        "input": {
            "name": "x",
            "dtype": QNN_DATATYPE_FLOAT_16,
            "dimensions": graph["input_dimensions"],
        },
        "output": {
            "name": "y",
            "dtype": QNN_DATATYPE_FLOAT_16,
            "dimensions": graph["output_dimensions"],
        },
        "weight": {
            "name": "W_permute",
            "dtype": QNN_DATATYPE_FLOAT_16,
            "bitwidth": 16,
            "dimensions": [
                graph["output_dimensions"][1],
                graph["input_dimensions"][1],
            ],
        },
    }


def _fp16_manifest():
    manifest = _manifest()
    contract = weight_quantization_contract(WEIGHT_PROFILE_ALL_FP16)
    manifest["weight_quantization"] = contract
    manifest["activation_transport"] = activation_transport_contract(
        WEIGHT_PROFILE_ALL_FP16
    )
    manifest["calibration"] = {
        "required": False,
        "reason": "floating_point_activation",
        "samples": [],
        "activation_transport": activation_transport_contract(
            WEIGHT_PROFILE_ALL_FP16
        ),
    }
    manifest.pop("calibration_source", None)
    for graph in manifest["graphs"].values():
        graph["quantization"] = dict(contract["ops"][graph["op"]])
        graph["qnn"] = _qnn_fp16(graph)
        graph.pop("calibration", None)
    return manifest


def _manifest():
    model = _model()
    graphs = expected_graphs(model)
    quantization = weight_quantization_contract(WEIGHT_PROFILE_W8A16)
    shards = context_shards()
    for shard in shards:
        shard["context_bytes"] = 1000 + int(shard["index"])
    embedding = {
        "path": "static/embedding.bf16",
        "dtype": "BFLOAT16_LE",
        "shape": [model["vocab_size"], model["hidden_size"]],
        "bytes": model["vocab_size"] * model["hidden_size"] * 2,
        "sha256": _hash("embedding"),
    }
    weights = {}
    for layer in range(28):
        for op in LINEAR_NAMES:
            graph = graphs[f"prefill/layers/{layer:03d}/{op}"]
            out_features = graph["output_dimensions"][1]
            in_features = graph["input_dimensions"][1]
            key = f"layers/{layer:03d}/{op}"
            weights[key] = {
                "path": f"weights/layers/{layer:03d}/{op}.bf16",
                "dtype": "BFLOAT16_LE",
                "shape": [out_features, in_features],
                "bytes": out_features * in_features * 2,
                "sha256": _hash(key),
                "bias": None,
                "layer": layer,
                "op": op,
            }
    weights["lm_head"] = {
        **embedding,
        "bias": None,
        "op": "lm_head",
        "tied_to_embedding": True,
        "shared_sha256": embedding["sha256"],
    }
    for key, graph in graphs.items():
        weight_key = (
            "lm_head"
            if graph["kind"] == "lm_head"
            else f"layers/{graph['layer']:03d}/{graph['op']}"
        )
        stem = key.replace("/", "__")
        graph.update(
            {
                "quantization": dict(quantization["ops"][graph["op"]]),
                "qnn": _qnn(graph),
                "weight_key": weight_key,
                "weight": weights[weight_key],
                "calibration": {
                    "path": f"calibration/activations/{stem}.npy",
                    "samples": DEFAULT_CALIBRATION_SAMPLES
                    * len(CALIBRATION_POLICIES)
                    * (
                        1
                        if graph["shape"] == "prefill"
                        else DEFAULT_CALIBRATION_DECODE_STEPS
                    ),
                    "bytes": 123,
                    "sha256": _hash("calibration:" + key),
                    "activation_transport": activation_transport_contract(),
                },
                "dlc": f"dlc/{stem}.dlc",
                "build_receipt": f"receipts/build/{stem}.json",
            }
        )
    layers = []
    static_names = (
        "input_norm",
        "post_norm",
        "q_norm",
        "k_norm",
        "key_signs_in",
        "key_signs_out",
        "value_signs_in",
        "value_signs_out",
        "codebook",
    )
    for index in range(28):
        layer = {"index": index}
        for name in static_names:
            layer[name] = {"path": f"static/layers/{index:03d}/{name}.f32"}
        layers.append(layer)
    manifest = {
        "schema_version": FULL_MODEL_SCHEMA,
        "scope": "qwen3_1_7b_full_model_s26_phase5",
        "model": model,
        "policy": "tq4-lm-wht",
        "activation_transport": activation_transport_contract(),
        "kv_attention_contract": full_model_kv_attention_contract(),
        "schedule": {"batch_size": 1, "prefill_tokens": 16, "decode_steps": 2},
        "calibration": {
            **_dataset("train", "a", "b"),
            "policies": list(CALIBRATION_POLICIES),
            "prefill_tokens": 16,
            "decode_steps": DEFAULT_CALIBRATION_DECODE_STEPS,
            "activation_transport": activation_transport_contract(),
            "kv_attention_contract": full_model_kv_attention_contract(),
        },
        "evaluation": {
            **_dataset("test", "c", "d"),
            "input_ids": "input_ids.i32",
        },
        "graphs": graphs,
        "weight_quantization": quantization,
        "htp_context_target": dict(HTP_CONTEXT_TARGET_V81),
        "weights": weights,
        "context_shards": shards,
        "device_kv_interface": geometry_kv_interface(model, max_tokens=32),
        "cpu_static": {
            "embedding": embedding,
            "final_norm": {"path": "static/final_norm.f32"},
            "layers": layers,
        },
    }
    return manifest


def _chunk_manifest():
    manifest = _manifest()
    model = manifest["model"]
    graphs = expected_graphs(
        model,
        prefill_tokens=CHUNK_PPL_ROWS,
        graph_shapes=execution_graph_shapes(EXECUTION_PROFILE_CHUNK_PPL_128),
    )
    quantization = weight_quantization_contract(WEIGHT_PROFILE_ALL_W16A16)
    for key, graph in graphs.items():
        weight_key = (
            "lm_head"
            if graph["kind"] == "lm_head"
            else f"layers/{graph['layer']:03d}/{graph['op']}"
        )
        stem = key.replace("/", "__")
        graph.update(
            {
                "quantization": dict(quantization["ops"][graph["op"]]),
                "qnn": _qnn(graph, 16),
                "weight_key": weight_key,
                "weight": manifest["weights"][weight_key],
                "calibration": {
                    "path": f"calibration/activations/{stem}.npy",
                    "samples": DEFAULT_CALIBRATION_SAMPLES
                    * len(CALIBRATION_POLICIES),
                    "bytes": 123,
                    "sha256": _hash("chunk-calibration:" + key),
                    "activation_transport": activation_transport_contract(),
                },
                "dlc": f"dlc/{stem}.dlc",
                "build_receipt": f"receipts/build/{stem}.json",
            }
        )
    shards = context_shards(
        graph_shapes=execution_graph_shapes(EXECUTION_PROFILE_CHUNK_PPL_128)
    )
    for shard in shards:
        shard["context_bytes"] = 2000 + int(shard["index"])
    manifest.update(
        {
            "execution_profile": EXECUTION_PROFILE_CHUNK_PPL_128,
            "calibration_source": chunk_ppl_calibration_source_fingerprint(
                full_model_script.ROOT
            ),
            "schedule": {
                "kind": EXECUTION_PROFILE_CHUNK_PPL_128,
                "batch_size": 1,
                "prefill_tokens": CHUNK_PPL_ROWS,
                "decode_steps": 0,
                "chunk_size": CHUNK_PPL_ROWS,
                "chunks": CHUNK_PPL_CHUNKS,
                "input_tokens": CHUNK_PPL_INPUT_TOKENS,
                "target_count": CHUNK_PPL_TARGETS,
            },
            "graphs": graphs,
            "weight_quantization": quantization,
            "context_shards": shards,
            "device_kv_interface": geometry_kv_interface(
                model, max_tokens=CHUNK_PPL_INPUT_TOKENS
            ),
        }
    )
    manifest["calibration"]["prefill_tokens"] = CHUNK_PPL_ROWS
    manifest["calibration"]["decode_steps"] = 0
    manifest["calibration"]["chunk_schedule"] = {
        "assignment": "sample_index_mod_chunks",
        "chunk_size": CHUNK_PPL_ROWS,
        "chunks": CHUNK_PPL_CHUNKS,
        "sequence_tokens": CHUNK_PPL_INPUT_TOKENS,
    }
    for index, sample in enumerate(manifest["calibration"]["samples"]):
        sample["token_count"] = CHUNK_PPL_INPUT_TOKENS
        sample["chunk_index"] = index % CHUNK_PPL_CHUNKS
    evaluation = manifest["evaluation"]
    evaluation["samples"][0]["token_count"] = CHUNK_PPL_INPUT_TOKENS
    evaluation.update(
        {
            "input_ids_sha256": _hash("chunk-input-file"),
            "input_ids_count": CHUNK_PPL_INPUT_TOKENS,
            "input_ids_bytes": CHUNK_PPL_INPUT_TOKENS * 4,
            "target_count": CHUNK_PPL_TARGETS,
            "dataset_max_rows": CHUNK_PPL_DATASET_MAX_ROWS,
            "evaluation_text_sha256": CHUNK_PPL_EVALUATION_TEXT_SHA256,
            "token_ids_sha256": CHUNK_PPL_TOKEN_IDS_SHA256,
        }
    )
    return manifest


def _materialize_precision_source(
    root: Path, *, profile: str = WEIGHT_PROFILE_QKV_W16A16
) -> dict[str, object]:
    """Create a tiny but provenance-complete 394-graph derivation source."""

    root.mkdir()
    for directory in ("weights", "static", "calibration"):
        sentinel = root / directory / "sentinel.bin"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_bytes(directory.encode())
    (root / "input_ids.i32").write_bytes(b"input-ids")

    manifest = _manifest()
    quantization = weight_quantization_contract(profile)
    manifest["weight_quantization"] = quantization
    sdk = {
        "version": "2.48.0",
        "converter_sha256": _hash("converter"),
        "quantizer_sha256": _hash("quantizer"),
    }
    for key, graph in manifest["graphs"].items():
        options = dict(quantization["ops"][graph["op"]])
        graph["quantization"] = options
        graph["qnn"] = _qnn(graph, int(options["weight_bits"]))
        dlc_path = root / graph["dlc"]
        dlc_path.parent.mkdir(parents=True, exist_ok=True)
        dlc_path.write_bytes(f"dlc:{key}".encode())
        dlc_sha256 = hashlib.sha256(dlc_path.read_bytes()).hexdigest()
        inputs = make_build_receipt_inputs(
            graph=graph,
            weight_sha256=graph["weight"]["sha256"],
            calibration_sha256=graph["calibration"]["sha256"],
            builder_sha256=_hash(f"builder:{options['weight_bits']}"),
            sdk=sdk,
            options=options,
        )
        receipt_id = build_receipt_id(inputs)
        receipt_path = root / graph["build_receipt"]
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(
            json.dumps(
                {
                    "schema_version": BUILD_RECEIPT_SCHEMA,
                    "receipt_id": receipt_id,
                    "inputs": inputs,
                    "dlc_sha256": dlc_sha256,
                    "qnn_contract": graph["qnn"],
                }
            )
        )
        graph["dlc_sha256"] = dlc_sha256
        graph["build_receipt_id"] = receipt_id

    for shard in manifest["context_shards"]:
        context_path = root / shard["binary"]
        context_path.parent.mkdir(parents=True, exist_ok=True)
        context_path.write_bytes(f"context:{shard['index']}".encode())
        inputs = {
            "schema_version": CONTEXT_RECEIPT_SCHEMA,
            "kv_attention_contract": full_model_kv_attention_contract(),
            "shard_index": shard["index"],
            "graph_names": [
                manifest["graphs"][key]["context_graph_name"]
                for key in shard["graph_keys"]
            ],
            "dlc_sha256": [
                manifest["graphs"][key]["dlc_sha256"]
                for key in shard["graph_keys"]
            ],
            "sdk_version": "2.48.0",
            "generator_sha256": _hash("context-generator"),
            "backend_sha256": _hash("htp-backend"),
            "soc": "sm8850",
            "io_mem_type": "raw",
            "htp_context_target": dict(HTP_CONTEXT_TARGET_V81),
            "backend_extension_sha256": _hash("htp-extension"),
            "backend_extension_target_config": {
                "devices": [
                    {
                        "device_id": 0,
                        "soc_id": HTP_CONTEXT_TARGET_V81["soc_id"],
                        "dsp_arch": f"v{HTP_CONTEXT_TARGET_V81['dsp_arch']}",
                    }
                ]
            },
        }
        context_sha256 = hashlib.sha256(context_path.read_bytes()).hexdigest()
        receipt_id = build_receipt_id(inputs)
        inventory = {
            key: {
                "name": manifest["graphs"][key]["context_graph_name"],
                "input": dict(manifest["graphs"][key]["qnn"]["input"]),
                "output": dict(manifest["graphs"][key]["qnn"]["output"]),
            }
            for key in shard["graph_keys"]
        }
        receipt_path = context_path.with_suffix(
            context_path.suffix + ".receipt.json"
        )
        receipt_path.write_text(
            json.dumps(
                {
                    "schema_version": CONTEXT_RECEIPT_SCHEMA,
                    "receipt_id": receipt_id,
                    "inputs": inputs,
                    "context_sha256": context_sha256,
                    "context_bytes": context_path.stat().st_size,
                    "inventory": inventory,
                }
            )
        )
        shard["context_sha256"] = context_sha256
        shard["context_bytes"] = context_path.stat().st_size
        shard["receipt_id"] = receipt_id

    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    validate_full_model_manifest(manifest)
    return manifest


def test_derive_precision_reuses_only_qkv_for_all_w16_and_preserves_source(
    tmp_path: Path,
):
    source = tmp_path / "source"
    target = tmp_path / "all-w16"
    source_manifest = _materialize_precision_source(source)
    source_manifest_bytes = (source / "manifest.json").read_bytes()

    full_model_script.derive_precision_artifact(
        SimpleNamespace(
            source_artifact_dir=source,
            artifact_dir=target,
            profile=WEIGHT_PROFILE_ALL_W16A16,
        )
    )

    derived = json.loads((target / "manifest.json").read_text())
    validate_full_model_manifest(derived)
    complete = {
        key
        for key, graph in derived["graphs"].items()
        if all(
            field in graph
            for field in ("qnn", "dlc_sha256", "build_receipt_id")
        )
    }
    expected_reused = {
        key
        for key, graph in derived["graphs"].items()
        if graph["op"] in ("q_proj", "k_proj", "v_proj")
    }
    assert complete == expected_reused
    assert len(complete) == 168
    assert len(list((target / "dlc").glob("*.dlc"))) == 168
    for key in complete:
        graph = derived["graphs"][key]
        assert (source / graph["dlc"]).samefile(target / graph["dlc"])
        assert (source / graph["build_receipt"]).samefile(
            target / graph["build_receipt"]
        )
    assert all(
        not any(
            field in shard
            for field in ("context_sha256", "context_bytes", "receipt_id")
        )
        for shard in derived["context_shards"]
    )
    assert not (target / "contexts").exists()
    assert derived["derived_from"] == {
        "manifest_sha256": hashlib.sha256(
            full_model_script.canonical_json(source_manifest)
        ).hexdigest(),
        "manifest_file_sha256": hashlib.sha256(source_manifest_bytes).hexdigest(),
        "profile": WEIGHT_PROFILE_QKV_W16A16,
    }
    assert (source / "manifest.json").read_bytes() == source_manifest_bytes


def test_derive_fp16_discards_calibration_and_rebuilds_every_linear(
    tmp_path: Path,
):
    source = tmp_path / "source"
    target = tmp_path / "fp16"
    _materialize_precision_source(source)

    full_model_script.derive_precision_artifact(
        SimpleNamespace(
            source_artifact_dir=source,
            artifact_dir=target,
            profile=WEIGHT_PROFILE_ALL_FP16,
        )
    )

    derived = json.loads((target / "manifest.json").read_text())
    validate_full_model_manifest(derived)
    assert derived["weight_quantization"]["profile"] == WEIGHT_PROFILE_ALL_FP16
    assert derived["calibration"]["required"] is False
    assert not (target / "calibration").exists()
    assert all("calibration" not in graph for graph in derived["graphs"].values())
    assert all("qnn" not in graph for graph in derived["graphs"].values())
    assert (target / "weights").is_dir()
    assert (target / "static").is_dir()


@pytest.mark.parametrize("receipt_kind", ("dlc", "context"))
def test_derive_precision_rejects_tampered_receipt_atomically(
    tmp_path: Path, receipt_kind: str
):
    source = tmp_path / "source"
    target = tmp_path / "derived"
    manifest = _materialize_precision_source(source)
    if receipt_kind == "dlc":
        graph = manifest["graphs"]["decode/layers/000/q_proj"]
        receipt_path = source / graph["build_receipt"]
        receipt = json.loads(receipt_path.read_text())
        receipt["inputs"]["options"]["weight_bits"] = 8
        receipt_path.write_text(json.dumps(receipt))
        profile = WEIGHT_PROFILE_ALL_W16A16
    else:
        shard = manifest["context_shards"][0]
        context_path = source / shard["binary"]
        receipt_path = context_path.with_suffix(
            context_path.suffix + ".receipt.json"
        )
        receipt = json.loads(receipt_path.read_text())
        receipt["context_bytes"] += 1
        receipt_path.write_text(json.dumps(receipt))
        profile = WEIGHT_PROFILE_QKV_W16A16

    source_manifest_bytes = (source / "manifest.json").read_bytes()
    with pytest.raises(RuntimeError, match="receipt|build inputs"):
        full_model_script.derive_precision_artifact(
            SimpleNamespace(
                source_artifact_dir=source,
                artifact_dir=target,
                profile=profile,
            )
        )
    assert not target.exists()
    assert (source / "manifest.json").read_bytes() == source_manifest_bytes


def test_exact_28_layer_graph_matrix_and_context_shards():
    graphs = expected_graphs(_model())
    assert len(graphs) == 28 * 7 * 2 + 2 == 394
    assert len({graph["context_graph_name"] for graph in graphs.values()}) == 394
    assert all(not graph["context_graph_name"].endswith("_float") for graph in graphs.values())
    shards = context_shards()
    assert [len(shard["graph_keys"]) for shard in shards] == [56] * 7 + [2]
    assert [shard["layers"] for shard in shards[:2]] == [list(range(4)), list(range(4, 8))]
    manifest = _manifest()
    validate_full_model_manifest(manifest)
    validate_graph_coverage(manifest)
    broken = copy.deepcopy(manifest)
    broken["graphs"].pop(next(iter(broken["graphs"])))
    with pytest.raises(ValueError, match="coverage"):
        validate_graph_coverage(broken)


def test_chunk_ppl_manifest_plan_and_events_are_prefill_only_m128():
    manifest = _chunk_manifest()
    validate_full_model_manifest(manifest)
    validate_graph_coverage(manifest)

    assert len(manifest["graphs"]) == 28 * 7 + 1 == 197
    assert all(graph["shape"] == "prefill" for graph in manifest["graphs"].values())
    assert [len(shard["graph_keys"]) for shard in manifest["context_shards"]] == (
        [28] * 7 + [1]
    )
    assert execution_steps(manifest) == [
        (f"chunk_{index:03d}", CHUNK_PPL_ROWS)
        for index in range(CHUNK_PPL_CHUNKS)
    ]

    plan = parse_plan(build_device_plan(manifest))
    assert plan["execution.profile"] == EXECUTION_PROFILE_CHUNK_PPL_128
    assert plan["execution.chunk_size"] == "128"
    assert plan["execution.target_count"] == "1023"
    assert plan["input_ids.count"] == "1024"
    assert "graph.decode.layer.000.q_proj.name" not in plan
    assert plan["graph.prefill.layer.000.q_proj.input_rows"] == "128"
    assert plan["weight_quantization.profile"] == WEIGHT_PROFILE_ALL_W16A16

    htp, kv = expected_execution(manifest)
    assert len(htp) == CHUNK_PPL_CHUNKS * (28 * 7 + 1) == 1576
    assert len(kv) == CHUNK_PPL_CHUNKS * 28 == 224
    assert kv[0] == ("chunk_000", 0, 0, 128)
    assert kv[-1] == ("chunk_007", 27, 896, 1024)


def test_chunk_ppl_manifest_rejects_hybrid_schedule_and_provenance():
    manifest = _chunk_manifest()
    mutations = (
        ("schedule", "target_count", 1024, "schedule"),
        ("schedule", "decode_steps", 1, "schedule"),
        ("evaluation", "input_ids_count", 1023, "provenance"),
        ("evaluation", "target_count", 1024, "provenance"),
        ("calibration", "decode_steps", 1, "calibration"),
        ("calibration", "chunk_schedule", {}, "calibration"),
    )
    for section, field, value, message in mutations:
        broken = copy.deepcopy(manifest)
        broken[section][field] = value
        with pytest.raises(ValueError, match=message):
            validate_full_model_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken["calibration"]["samples"][3]["chunk_index"] = 0
    with pytest.raises(ValueError, match="position coverage"):
        validate_full_model_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken["graphs"]["decode/lm_head"] = copy.deepcopy(
        broken["graphs"]["prefill/lm_head"]
    )
    with pytest.raises(ValueError, match="coverage"):
        validate_graph_coverage(broken)


def test_optional_adapter_stage_files_are_all_or_nothing():
    """A half-staged HTP adapter must not look like a valid stage."""

    complete = expected_stage_files()
    optional = optional_stage_files()
    shared = optional_shared_htp_stage_files()
    # The CDSP resolves the skel from the stage root.  It is shared by append
    # and attention instead of belonging to either optional adapter group.
    assert shared == {"libOpPkgExample_v81skel.so"}
    assert "libOpPkgExample_v81skel.so" not in optional
    assert not (optional & complete)

    assert_minimal_stage(complete, require_complete=True)
    assert_minimal_stage(complete | optional | shared, require_complete=True)

    partial = sorted(optional)[:-1]
    with pytest.raises(ValueError, match="partial HTP KV-append adapter"):
        assert_minimal_stage(complete | set(partial) | shared, require_complete=True)
    with pytest.raises(ValueError, match="forbidden non-runtime artifact"):
        assert_minimal_stage(complete | {"kv_append/stray.so"})


def test_declared_calibration_source_drift_is_accepted_only_when_exact():
    """Reusing an artifact across a source edit must be declared, not implied."""

    manifest = _chunk_manifest()
    captured = copy.deepcopy(manifest["calibration_source"])
    drifted = CHUNK_PPL_CALIBRATION_SOURCE_FILES[0]
    captured["files"][drifted] = "0" * 64
    captured["combined_sha256"] = hashlib.sha256(
        full_model_contract.canonical_json(captured["files"])
    ).hexdigest()
    manifest["calibration_source"] = captured

    evaluated = chunk_ppl_calibration_source_fingerprint(full_model_script.ROOT)
    declaration = {
        "schema_version": captured["schema_version"],
        "reason": "artifact reused across an evaluation-infrastructure change",
        "captured_combined_sha256": captured["combined_sha256"],
        "evaluated_combined_sha256": evaluated["combined_sha256"],
        "files": {
            drifted: {"captured": "0" * 64, "evaluated": evaluated["files"][drifted]}
        },
    }
    accepted = copy.deepcopy(manifest)
    accepted["calibration_source_drift"] = declaration
    validate_full_model_manifest(accepted)
    validate_chunk_ppl_calibration_sources(accepted, full_model_script.ROOT)

    # Undeclared drift stays fail-closed.
    with pytest.raises(RuntimeError, match="rerun export"):
        validate_chunk_ppl_calibration_sources(manifest, full_model_script.ROOT)

    for mutate, message in (
        (lambda d: d.__setitem__("reason", "  "), "needs a reason"),
        (lambda d: d.__setitem__("captured_combined_sha256", "1" * 64), "captured sources"),
        (lambda d: d.__setitem__("evaluated_combined_sha256", "1" * 64), "evaluated sources"),
        (lambda d: d["files"].clear(), "exactly the"),
        (
            lambda d: d["files"].__setitem__(
                CHUNK_PPL_CALIBRATION_SOURCE_FILES[1],
                {"captured": "1" * 64, "evaluated": "2" * 64},
            ),
            "exactly the",
        ),
    ):
        broken = copy.deepcopy(accepted)
        mutate(broken["calibration_source_drift"])
        with pytest.raises(ValueError, match=message):
            validate_chunk_ppl_calibration_sources(broken, full_model_script.ROOT)


def test_kv_append_backend_summary_is_re_derived_not_trusted():
    """A patched runner must not be able to claim an HTP run it did not do."""

    manifest = _chunk_manifest()
    execution = {"kv_commits": 224, "htp_calls": 1576}
    kv_heads = int(manifest["model"]["num_key_value_heads"])

    def line(**overrides):
        fields = {
            "backend": "htp", "htp_append_calls": 224, "cpu_append_calls": 0,
            "cpu_attention_calls": 224, "htp_attention_calls": 0,
            "adapter_graph_executes": 224 * kv_heads * 2,
            "adapter_input_copies": 3584, "adapter_input_copy_bytes": 234881024,
            "kv_output_staging_copies": 0, "adapter_sessions_created": 1,
            "adapter_persistent_mem_registrations": 1,
            "adapter_transient_mem_registrations": 3584,
            "adapter_rejected_calls": 0,
        }
        fields.update(overrides)
        return (
            "KV_APPEND_BACKEND_SUMMARY backend={backend} "
            "htp_append_calls={htp_append_calls} cpu_append_calls={cpu_append_calls} "
            "cpu_attention_calls={cpu_attention_calls} "
            "htp_attention_calls={htp_attention_calls} "
            "adapter_graph_executes={adapter_graph_executes} "
            "adapter_input_copies={adapter_input_copies} "
            "adapter_input_copy_bytes={adapter_input_copy_bytes} "
            "kv_output_staging_copies={kv_output_staging_copies} "
            "adapter_sessions_created={adapter_sessions_created} "
            "adapter_persistent_mem_registrations={adapter_persistent_mem_registrations} "
            "adapter_transient_mem_registrations={adapter_transient_mem_registrations} "
            "adapter_rejected_calls={adapter_rejected_calls} host_fallback=0 pid=7\n"
        ).format(**fields)

    parse = full_model_script._parse_kv_append_backend_summary
    good = parse(line(), expected_backend="htp", execution=execution, manifest=manifest)
    assert good["htp_append_calls"] == 224
    assert good["adapter_graph_executes"] == 224 * kv_heads * 2
    assert good["host_fallback"] is False

    with pytest.raises(RuntimeError, match="exactly one"):
        parse("", expected_backend="htp", execution=execution, manifest=manifest)
    with pytest.raises(RuntimeError, match="exactly one"):
        parse(line() + line(), expected_backend="htp", execution=execution, manifest=manifest)
    with pytest.raises(RuntimeError, match="expected 'htp'"):
        parse(line(backend="cpu", htp_append_calls=0, cpu_append_calls=224,
                   adapter_graph_executes=0, adapter_sessions_created=0),
              expected_backend="htp", execution=execution, manifest=manifest)

    # Every counter that proves the claim is re-derived from the commit count.
    for overrides in (
        {"htp_append_calls": 223},
        {"cpu_append_calls": 1},
        {"cpu_attention_calls": 223},
        {"adapter_graph_executes": 224 * kv_heads * 2 - 1},
        {"kv_output_staging_copies": 1},
        {"adapter_sessions_created": 2},
        {"adapter_rejected_calls": 1},
    ):
        with pytest.raises(RuntimeError, match="counters differ"):
            parse(line(**overrides), expected_backend="htp",
                  execution=execution, manifest=manifest)

    # host_fallback=1 is not even a syntactically valid summary.
    with pytest.raises(RuntimeError, match="exactly one"):
        parse(line().replace("host_fallback=0", "host_fallback=1"),
              expected_backend="htp", execution=execution, manifest=manifest)

    cpu = parse(
        line(backend="cpu", htp_append_calls=0, cpu_append_calls=224,
             adapter_graph_executes=0, adapter_input_copies=0,
             adapter_input_copy_bytes=0, adapter_sessions_created=0,
             adapter_persistent_mem_registrations=0,
             adapter_transient_mem_registrations=0),
        expected_backend="cpu", execution=execution, manifest=manifest,
    )
    assert cpu["cpu_append_calls"] == 224 and cpu["htp_append_calls"] == 0


def test_chunk_ppl_calibration_source_validation_is_fail_closed():
    manifest = _chunk_manifest()
    validate_chunk_ppl_calibration_sources(manifest, full_model_script.ROOT)

    missing = copy.deepcopy(manifest)
    missing.pop("calibration_source")
    with pytest.raises(ValueError, match="calibration source fingerprint"):
        validate_full_model_manifest(missing)

    stale = copy.deepcopy(manifest)
    files = stale["calibration_source"]["files"]
    files[CHUNK_PPL_CALIBRATION_SOURCE_FILES[0]] = "0" * 64
    stale["calibration_source"]["combined_sha256"] = hashlib.sha256(
        full_model_contract.canonical_json(files)
    ).hexdigest()
    validate_full_model_manifest(stale)
    with pytest.raises(RuntimeError, match="rerun export"):
        validate_chunk_ppl_calibration_sources(stale, full_model_script.ROOT)

    # Existing/default manifests intentionally remain compatible.
    validate_chunk_ppl_calibration_sources(_manifest(), Path("/does/not/exist"))


def test_chunk_export_profile_rejects_hybrid_cli_values():
    arguments = SimpleNamespace(
        execution_profile=EXECUTION_PROFILE_CHUNK_PPL_128,
        prefill_tokens=None,
        decode_steps=None,
        calibration_decode_steps=None,
    )
    assert (
        full_model_script._configure_export_execution(arguments)
        == EXECUTION_PROFILE_CHUNK_PPL_128
    )
    assert (arguments.prefill_tokens, arguments.decode_steps) == (128, 0)
    assert arguments.calibration_decode_steps == 0

    arguments.decode_steps = 1
    with pytest.raises(ValueError, match="requires --decode-steps=0"):
        full_model_script._configure_export_execution(arguments)


def test_chunk_canonical_evaluation_matches_evaluate_hf_double_newline_contract():
    class Dataset:
        values = [" first ", "", None, "second"]

        def __len__(self):
            return len(self.values)

        def __getitem__(self, key):
            assert isinstance(key, slice)
            return {"text": self.values[key]}

    seen = {}
    tokens = torch.arange(CHUNK_PPL_INPUT_TOKENS, dtype=torch.int64).reshape(1, -1)

    def tokenizer(text, **options):
        seen["text"] = text
        seen["options"] = options
        return SimpleNamespace(input_ids=tokens)

    text = " first \n\nsecond"
    text_sha256 = hashlib.sha256(text.encode()).hexdigest()
    token_sha256 = hashlib.sha256(tokens.numpy().astype("<i8").tobytes()).hexdigest()
    sequence, record = full_model_script._canonical_chunk_evaluation_sequence(
        Dataset(),
        tokenizer,
        expected_text_sha256=text_sha256,
        expected_token_ids_sha256=token_sha256,
    )
    assert seen == {
        "text": text,
        "options": {
            "return_tensors": "pt",
            "add_special_tokens": True,
            "truncation": True,
            "max_length": CHUNK_PPL_INPUT_TOKENS,
        },
    }
    assert torch.equal(sequence, tokens)
    assert record["indices"] == [0, 4]
    assert record["index_semantics"] == "half_open_dataset_row_range"
    assert record["text_sha256"] == text_sha256
    assert record["token_ids_sha256"] == token_sha256

    with pytest.raises(RuntimeError, match="text SHA-256"):
        full_model_script._canonical_chunk_evaluation_sequence(
            Dataset(),
            tokenizer,
            expected_text_sha256="0" * 64,
            expected_token_ids_sha256=token_sha256,
        )


def test_chunk_device_script_requires_teacher_m128_and_separates_policies():
    script = full_model_script._device_script(
        "/data/local/tmp/turboquant-phase2", _chunk_manifest()
    )
    assert '--chunk-size 128' in script
    assert '--token-mode teacher' in script
    assert 'KV_MODE="${1:-tq4-lm-wht}"' in script
    assert 'OUTPUT_DIR="outputs_${OUTPUT_TAG}"' in script
    assert 'CACHE_PATH="tq_cache_${OUTPUT_TAG}.bin"' in script
    assert 'ATTENTION_BACKEND="${3:-cpu}"' in script
    assert 'CHUNK_LIMIT="${8:-all}"' in script
    assert 'case "$CHUNK_LIMIT" in all|1)' in script
    assert 'CANARY_ARGS="--chunk-limit 1"' in script
    assert 'OUTPUT_TAG="${OUTPUT_TAG}.canary_chunk1"' in script
    assert 'auto:cpu:two-pass:none|file:cpu:two-pass:none' in script
    assert 'OUTPUT_TAG="${OUTPUT_TAG}.cpu_append"' in script
    assert '$CANARY_ARGS $BACKEND_ARGS $ATTENTION_ARGS' in script
    assert '--output-dir "$OUTPUT_DIR"' in script
    assert '--cache-path "$CACHE_PATH"' in script
    assert full_model_script._chunk_runtime_names("fp16") == (
        "fp16",
        "outputs_fp16",
        "tq_cache_fp16.bin",
    )
    assert full_model_script._chunk_runtime_names("tq4-lm-wht") == (
        "tq4-lm-wht",
        "outputs_tq4-lm-wht",
        "tq_cache_tq4-lm-wht.bin",
    )
    assert full_model_script._chunk_runtime_names(
        "fp16", kv_store="file", kv_append_backend="cpu"
    ) == ("fp16", "outputs_fp16", "tq_cache_fp16.bin")
    assert full_model_script._chunk_runtime_names(
        "fp16", kv_store="rpcmem", kv_append_backend="cpu"
    ) == (
        "fp16.cpu_attention_rpcmem.cpu_append",
        "outputs_fp16.cpu_attention_rpcmem.cpu_append",
        "tq_cache_fp16.cpu_attention_rpcmem.cpu_append.bin",
    )
    with pytest.raises(ValueError, match="unsupported"):
        full_model_script._chunk_runtime_names("unknown")


def test_non_chunk_producer_and_shell_preserve_legacy_cpu_paths() -> None:
    assert full_model_script._non_chunk_runtime_names(
        "fp16", kv_append_backend="cpu"
    ) == ("fp16", "outputs", "tq_cache.bin")
    assert full_model_script._non_chunk_runtime_names(
        "tq4-lm-wht", kv_store="file", kv_append_backend="cpu"
    ) == ("tq4-lm-wht", "outputs", "tq_cache.bin")
    assert full_model_script._non_chunk_runtime_names(
        "fp16", kv_store="rpcmem", kv_append_backend="cpu"
    ) == (
        "fp16.cpu_attention_rpcmem.cpu_append",
        "outputs_fp16.cpu_attention_rpcmem.cpu_append",
        "tq_cache_fp16.cpu_attention_rpcmem.cpu_append.bin",
    )
    assert full_model_script._non_chunk_runtime_names(
        "fp16", kv_store="rpcmem", kv_append_backend="htp"
    ) == (
        "fp16.cpu_attention_rpcmem",
        "outputs_cpu_attention_rpcmem",
        "tq_cache_cpu_attention_rpcmem.bin",
    )

    shell = full_model_script._device_script(
        "/data/local/tmp/turboquant-phase2", _manifest()
    )
    assert 'OUTPUT_DIR="outputs"' in shell
    assert 'CACHE_PATH="tq_cache.bin"' in shell
    assert 'auto:cpu:two-pass:none|file:cpu:two-pass:none' in shell
    assert 'OUTPUT_TAG="${OUTPUT_TAG}.cpu_append"' in shell


def test_phase5_current_packed_contract_is_bound_to_manifest_receipts_and_plan():
    contract = full_model_kv_attention_contract()
    assert LEGACY_FULL_MODEL_SCHEMA == 3
    assert FULL_MODEL_SCHEMA == 5
    assert BUILD_RECEIPT_SCHEMA == 3
    assert CONTEXT_RECEIPT_SCHEMA == 3
    assert contract == {
        "abi": FULL_MODEL_KV_ATTENTION_ABI,
        "kv_read_contract": FULL_MODEL_KV_READ_CONTRACT,
        "operation_order": ["TQ_KV_APPEND", "TQ_DECODE_ATTENTION"],
        "current_kv_representation": "PACKED_CACHE",
        "attention_kv_sources": ["APPLICATION_MANAGED_KV_CACHE"],
        "separate_exact_current_operand": False,
    }
    manifest = _manifest()
    assert manifest["kv_attention_contract"] == contract
    assert manifest["calibration"]["kv_attention_contract"] == contract
    assert parse_plan(build_device_plan(manifest))["kv_attention.abi"] == (
        FULL_MODEL_KV_ATTENTION_ABI
    )

    broken = copy.deepcopy(manifest)
    broken["kv_attention_contract"]["separate_exact_current_operand"] = True
    with pytest.raises(ValueError, match="semantic contract"):
        validate_full_model_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken["calibration"]["kv_attention_contract"]["kv_read_contract"] = "exact_current"
    with pytest.raises(ValueError, match="calibration KV attention"):
        validate_full_model_manifest(broken)

    legacy = copy.deepcopy(manifest)
    legacy["schema_version"] = 1
    with pytest.raises(ValueError, match="schema"):
        validate_full_model_manifest(legacy)


def test_phase5_calibration_router_uses_current_packed(
    monkeypatch: pytest.MonkeyPatch,
):
    seen: dict[str, object] = {}

    class Hook:
        def remove(self) -> None:
            return None

    class Module:
        def register_forward_pre_hook(self, _hook):
            return Hook()

    class Cache:
        def __init__(self) -> None:
            self.length = 0

        def get_seq_length(self) -> int:
            return self.length

    class Model:
        config = object()
        model = SimpleNamespace(layers=[])
        lm_head = Module()

        def __call__(self, *, input_ids, past_key_values, use_cache):
            assert use_cache is True
            past_key_values.length += int(input_ids.shape[1])

    class Router:
        def __init__(self, _model, *, kv_read_contract):
            seen["kv_read_contract"] = kv_read_contract

        def __enter__(self):
            return self

        def __exit__(self, *_exc_info):
            return False

    monkeypatch.setattr(full_model_script, "CustomAttentionRouter", Router)
    monkeypatch.setattr(
        full_model_script, "TurboQuantCache", lambda _config, _policy: Cache()
    )
    captures = full_model_script._capture_full_model_activations(
        Model(),
        [torch.zeros((1, 18), dtype=torch.int64)],
        prefill_tokens=16,
        decode_steps=2,
        policies=("fp16", "tq4-lm-wht"),
    )
    assert captures == {}
    assert seen["kv_read_contract"] == FULL_MODEL_KV_READ_CONTRACT == "current_packed"


def test_a16_activation_transport_normalizes_each_row_and_applies_guard():
    values = np.asarray(
        [[-4.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.25, -0.5, 1.0]],
        dtype=np.float32,
    )
    normalized = full_model_script._normalize_activation_rows(values)
    np.testing.assert_allclose(
        normalized,
        [[-1.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.25, -0.5, 1.0]],
    )
    guarded = full_model_script._guard_calibration_ranges(
        normalized, ACTIVATION_RANGE_GUARD
    )
    np.testing.assert_allclose(guarded, normalized * ACTIVATION_RANGE_GUARD)
    with pytest.raises(ValueError, match="at least one"):
        full_model_script._guard_calibration_ranges(normalized, 0.5)


def test_weight_profiles_are_exact_and_legacy_w8_manifest_remains_accepted():
    expected_counts = {
        WEIGHT_PROFILE_W8A16: (394, 0),
        WEIGHT_PROFILE_QKV_W16A16: (226, 168),
        WEIGHT_PROFILE_ALL_W16A16: (0, 394),
    }
    for profile, (expected_w8, expected_w16) in expected_counts.items():
        manifest = _manifest()
        contract = weight_quantization_contract(profile)
        manifest["weight_quantization"] = contract
        for graph in manifest["graphs"].values():
            graph["quantization"] = dict(contract["ops"][graph["op"]])
            bits = int(graph["quantization"]["weight_bits"])
            graph["qnn"] = _qnn(graph, bits)
        validate_full_model_manifest(manifest)
        bitwidths = [
            graph["quantization"]["weight_bits"]
            for graph in manifest["graphs"].values()
        ]
        assert bitwidths.count(8) == expected_w8
        assert bitwidths.count(16) == expected_w16
        expected_op_bits = {
            op: (
                16
                if profile == WEIGHT_PROFILE_ALL_W16A16
                or (
                    profile == WEIGHT_PROFILE_QKV_W16A16
                    and op in ("q_proj", "k_proj", "v_proj")
                )
                else 8
            )
            for op in (*LINEAR_NAMES, "lm_head")
        }
        for graph in manifest["graphs"].values():
            assert graph["quantization"]["weight_bits"] == expected_op_bits[graph["op"]]
        if profile == WEIGHT_PROFILE_ALL_W16A16:
            assert manifest["graphs"]["prefill/lm_head"]["quantization"]["weight_bits"] == 16
            assert manifest["graphs"]["decode/lm_head"]["quantization"]["weight_bits"] == 16
            assert (
                graph_quantization_contract(
                    manifest, manifest["graphs"]["prefill/layers/000/down_proj"]
                )["restrict_quantization_steps"]
                == "-0x8000 0x7F7F"
            )

    legacy = _manifest()
    legacy["schema_version"] = LEGACY_FULL_MODEL_SCHEMA
    legacy["weight_quantization"] = "W8A16_per_row"
    legacy.pop("htp_context_target")
    for graph in legacy["graphs"].values():
        graph.pop("quantization")
    validate_full_model_manifest(legacy)

    broken = _manifest()
    broken["graphs"]["decode/layers/000/q_proj"]["quantization"]["weight_bits"] = 16
    with pytest.raises(ValueError, match="quantization contract"):
        validate_full_model_manifest(broken)


def test_fp16_profile_is_calibration_free_and_device_plan_is_direct_float16():
    manifest = _fp16_manifest()
    validate_full_model_manifest(manifest)
    assert manifest["calibration"]["required"] is False
    assert all("calibration" not in graph for graph in manifest["graphs"].values())
    plan = parse_plan(build_device_plan(manifest))
    assert plan["weight_quantization.profile"] == WEIGHT_PROFILE_ALL_FP16
    assert plan["activation_transport.abi"] == "fp16_ieee_direct_v1"
    assert plan["activation_transport.method"] == "direct_ieee_fp16"
    assert plan["graph.prefill.layer.000.q_proj.numeric_format"] == "fp16"
    assert plan["graph.prefill.layer.000.q_proj.input_dtype"] == str(
        QNN_DATATYPE_FLOAT_16
    )
    assert "graph.prefill.layer.000.q_proj.input_scale" not in plan

    broken = copy.deepcopy(manifest)
    broken["graphs"]["prefill/layers/000/q_proj"]["calibration"] = {
        "sha256": _hash("unexpected")
    }
    with pytest.raises(ValueError, match="must not bind calibration"):
        validate_full_model_manifest(broken)


def test_geometry_only_kv_abi_has_all_layers_and_no_active_layer():
    interface = geometry_kv_interface(_model(), max_tokens=32)
    assert interface["num_layers"] == 28
    assert "active_layer" not in interface
    assert interface["scope"] == "all_decoder_layers_geometry"
    assert len(interface["abi_id"]) == 64
    assert interface["projection"]["transport"] == "QnnGraph_execute raw client buffer"


def test_dataset_provenance_is_pinned_and_disjoint_fail_closed():
    manifest = _manifest()
    validate_dataset_provenance(manifest)
    overlapping = copy.deepcopy(manifest)
    overlapping["evaluation"]["samples"][0]["token_sha256"] = manifest["calibration"][
        "samples"
    ][0]["token_sha256"]
    with pytest.raises(ValueError, match="intersection"):
        validate_dataset_provenance(overlapping)
    missing_arrow = copy.deepcopy(manifest)
    missing_arrow["calibration"]["arrow_files"] = []
    with pytest.raises(ValueError, match="Arrow"):
        validate_dataset_provenance(missing_arrow)
    wrong_revision = copy.deepcopy(manifest)
    wrong_revision["evaluation"]["revision"] = "main"
    with pytest.raises(ValueError, match="revision"):
        validate_dataset_provenance(wrong_revision)


def test_build_receipt_identity_covers_every_source_and_option():
    graph = next(iter(expected_graphs(_model()).values()))
    inputs = make_build_receipt_inputs(
        graph=graph,
        weight_sha256=_hash("1"),
        calibration_sha256=_hash("2"),
        builder_sha256=_hash("3"),
        sdk={"version": "2.48", "quantizer_sha256": _hash("4")},
        options={"weight_bits": 8, "activation_bits": 16, "per_row": True},
    )
    identity = build_receipt_id(inputs)
    assert inputs["schema_version"] == BUILD_RECEIPT_SCHEMA
    assert inputs["kv_attention_contract"] == full_model_kv_attention_contract()
    for field in ("weight_sha256", "calibration_sha256", "builder_sha256"):
        changed = copy.deepcopy(inputs)
        changed[field] = _hash("9")
        assert build_receipt_id(changed) != identity
    changed = copy.deepcopy(inputs)
    changed["options"]["per_row"] = False
    assert build_receipt_id(changed) != identity
    changed = copy.deepcopy(inputs)
    changed["kv_attention_contract"]["kv_read_contract"] = "exact_current"
    assert build_receipt_id(changed) != identity

    context_inputs = full_model_script._context_receipt_inputs(
        SimpleNamespace(
            sdk_root=Path("/sdk/2.48"),
            tool=lambda _name: Path(__file__),
            backend=lambda _name: Path(__file__),
        ),
        context_shards()[0],
        {
            key: {
                "context_graph_name": graph["context_graph_name"],
                "dlc_sha256": _hash(key),
            }
            for key, graph in _manifest()["graphs"].items()
        },
    )
    assert context_inputs["schema_version"] == CONTEXT_RECEIPT_SCHEMA
    assert context_inputs["kv_attention_contract"] == full_model_kv_attention_contract()


def test_dlc_contract_checks_a16_io_and_symmetric_axis0_w8_static_weight():
    graph = next(iter(expected_graphs(_model()).values()))
    rows, in_features = graph["input_dimensions"]
    _, out_features = graph["output_dimensions"]
    scale = {
        "bitwidth": 8,
        "scale": 0.01,
        "offset": 0,
        "is_symmetric": True,
    }
    tensors = {
        "x": {
            "type": 0,
            "data_type": QNN_DATATYPE_UFIXED_POINT_16,
            "unquantized_data_type": QNN_DATATYPE_FLOAT_32,
            "dims": [rows, in_features],
            "quant_params": {"scale_offset": {"bitwidth": 16, "scale": 0.02, "offset": -1}},
        },
        "y": {
            "type": 1,
            "data_type": QNN_DATATYPE_UFIXED_POINT_16,
            "unquantized_data_type": QNN_DATATYPE_FLOAT_32,
            "dims": [rows, out_features],
            "quant_params": {"scale_offset": {"bitwidth": 16, "scale": 0.03, "offset": -2}},
        },
        "W_permute": {
            "type": 4,
            "data_type": QNN_DATATYPE_SFIXED_POINT_8,
            "dims": [out_features, in_features],
            "quant_params": {
                "axis_scale_offset": {
                    "axis": 0,
                    "num_scale_offsets": out_features,
                    "scale_offsets": [dict(scale) for _ in range(out_features)],
                }
            },
        },
    }
    result = validate_qnn_dlc_contract(tensors, graph)
    assert result["weight"]["scale_count"] == out_features
    assert result["weight"]["axis"] == 0
    broken = copy.deepcopy(tensors)
    broken["W_permute"]["quant_params"]["axis_scale_offset"]["scale_offsets"][0][
        "bitwidth"
    ] = 4
    with pytest.raises(ValueError, match="W8"):
        validate_qnn_dlc_contract(broken, graph)

    w16 = copy.deepcopy(tensors)
    w16["W_permute"]["data_type"] = QNN_DATATYPE_SFIXED_POINT_16
    for row in w16["W_permute"]["quant_params"]["axis_scale_offset"][
        "scale_offsets"
    ]:
        row["bitwidth"] = 16
    result = validate_qnn_dlc_contract(w16, graph, weight_bits=16)
    assert result["weight"]["dtype"] == QNN_DATATYPE_SFIXED_POINT_16
    assert result["weight"]["bitwidth"] == 16
    with pytest.raises(ValueError, match="16-bit"):
        validate_qnn_dlc_contract(tensors, graph, weight_bits=16)


def test_dlc_contract_accepts_only_direct_fp16_io_and_static_weight():
    graph = next(iter(expected_graphs(_model()).values()))
    rows, in_features = graph["input_dimensions"]
    _, out_features = graph["output_dimensions"]
    tensors = {
        "x": {
            "type": 0,
            "data_type": QNN_DATATYPE_FLOAT_16,
            "dims": [rows, in_features],
        },
        "y": {
            "type": 1,
            "data_type": QNN_DATATYPE_FLOAT_16,
            "dims": [rows, out_features],
        },
        "W_permute": {
            "type": 4,
            "data_type": QNN_DATATYPE_FLOAT_16,
            "dims": [out_features, in_features],
        },
    }
    result = validate_qnn_dlc_contract(
        tensors, graph, weight_bits=16, numeric_format="fp16"
    )
    assert result["numeric_format"] == "fp16"
    assert result["weight"]["dtype"] == QNN_DATATYPE_FLOAT_16

    broken = copy.deepcopy(tensors)
    broken["W_permute"]["data_type"] = QNN_DATATYPE_SFIXED_POINT_16
    with pytest.raises(ValueError, match="static weight"):
        validate_qnn_dlc_contract(
            broken, graph, weight_bits=16, numeric_format="fp16"
        )


def test_device_plan_is_complete_and_contains_no_host_activation_paths():
    manifest = _manifest()
    plan = parse_plan(build_device_plan(manifest))
    assert plan["context.count"] == "8"
    assert plan["model.num_layers"] == "28"
    assert plan["input_ids.path"] == "input_ids.i32"
    assert plan["graph.prefill.layer.000.q_proj.name"] == "tq_prefill_l000_q_proj"
    assert plan["graph.decode.lm_head.input_dtype"] == str(QNN_DATATYPE_UFIXED_POINT_16)
    assert plan["weight_quantization.profile"] == WEIGHT_PROFILE_W8A16
    assert plan["graph.decode.layer.000.q_proj.weight_bits"] == "8"
    assert "calibration" not in "\n".join(plan.values())
    assert "hidden.raw" not in "\n".join(plan.values())

    all_w16 = _manifest()
    contract = weight_quantization_contract(WEIGHT_PROFILE_ALL_W16A16)
    all_w16["weight_quantization"] = contract
    for graph in all_w16["graphs"].values():
        graph["quantization"] = dict(contract["ops"][graph["op"]])
        graph["qnn"] = _qnn(graph, 16)
    validate_full_model_manifest(all_w16)
    w16_plan = parse_plan(build_device_plan(all_w16))
    assert w16_plan["weight_quantization.profile"] == WEIGHT_PROFILE_ALL_W16A16
    for key in (
        "graph.prefill.layer.000.q_proj.weight_bits",
        "graph.prefill.layer.000.o_proj.weight_bits",
        "graph.decode.layer.027.gate_proj.weight_bits",
        "graph.decode.layer.027.down_proj.weight_bits",
        "graph.decode.lm_head.weight_bits",
    ):
        assert w16_plan[key] == "16"


def test_device_log_requires_single_pid_591_calls_and_all_kv_layers():
    manifest = _manifest()
    pid = 4321
    context_bytes = sum(
        int(shard["context_bytes"]) for shard in manifest["context_shards"]
    )
    lines = [
        f"FULL_MODEL_PID pid={pid}",
        f"A16_TRANSPORT_READY abi=a16_per_row_absmax_v1 method=per_row_absmax "
        f"normalized_absmax=1 calibration_range_guard={ACTIVATION_RANGE_GUARD:g} pid={pid}",
        f"FULL_MODEL_RESIDENT_READY static_bytes=10 context_bytes={context_bytes} "
        f"checksum=30 pid={pid}",
        f"QNN_CONTEXT_SWITCHING_READY persistent_binary=1 memory_limit_hint_mb=512 pid={pid}",
    ]
    for shard in manifest["context_shards"]:
        lines.append(
            f"QNN_CONTEXT_BINARY_MMAP shard={shard['index']} "
            f"bytes={shard['context_bytes']} advice=dontneed pid={pid}"
        )
        lines.append(
            f"QNN_CONTEXT_CONFIG shard={shard['index']} persistent_binary=1 "
            f"memory_limit_hint_mb=512 pid={pid}"
        )
        lines.append(
            f"QNN_CONTEXT_READY shard={shard['index']} graphs={len(shard['graph_keys'])} pid={pid}"
        )
    lines.append(f"FULL_MODEL_CONTEXTS_READY count=8 graphs=394 pid={pid}")
    for event in expected_event_stream(manifest):
        if event[0] == "HTP":
            _, step, layer, op, graph = event
            lines.append(
                f"HTP_GRAPH step={step} layer={layer} op={op} graph={graph} pid={pid}"
            )
        else:
            _, step, layer, before, after = event
            lines.append(
                f"KV_LAYER_COMMIT step={step} layer={layer} before={before} "
                f"after={after} pid={pid}"
            )
    lines.extend(
        (
            f"FULL_MODEL_LOGITS step=prefill rows=16 vocab=151936 finite=1 "
            f"path=outputs/prefill_logits.f32 pid={pid}",
            f"FULL_MODEL_LOGITS step=decode_000 rows=1 vocab=151936 finite=1 "
            f"path=outputs/decode_000_logits.f32 pid={pid}",
            f"FULL_MODEL_LOGITS step=decode_001 rows=1 vocab=151936 finite=1 "
            f"path=outputs/decode_001_logits.f32 pid={pid}",
            f"A16_SATURATION_SUMMARY calls=591 input_low=0 input_high=0 "
            f"output_low=0 output_high=0 pid={pid}",
            f"FULL_MODEL_OK pid={pid}",
        )
    )
    log = "\n".join(lines)
    report = verify_device_log(manifest, log)
    assert report["htp_calls"] == 591
    assert report["kv_commits"] == 84
    assert report["persistent_context_configs"] == 8
    assert report["host_fallback"] is False

    wrong_resident_bytes = log.replace(
        f"context_bytes={context_bytes}", f"context_bytes={context_bytes + 1}", 1
    )
    with pytest.raises(RuntimeError, match="resident"):
        verify_device_log(manifest, wrong_resident_bytes)
    with pytest.raises(RuntimeError, match="591"):
        verify_device_log(manifest, log.replace("HTP_GRAPH step=decode_001", "BROKEN", 1))
    with pytest.raises(RuntimeError, match="HOST"):
        verify_device_log(manifest, log + "\nHOST_FALLBACK")

    kv_line = f"KV_LAYER_COMMIT step=prefill layer=0 before=0 after=16 pid={pid}"
    o_line = (
        "HTP_GRAPH step=prefill layer=0 op=o_proj "
        f"graph=tq_prefill_l000_o_proj pid={pid}"
    )
    reordered = log.replace(f"{kv_line}\n{o_line}", f"{o_line}\n{kv_line}", 1)
    with pytest.raises(RuntimeError, match="interleaved"):
        verify_device_log(manifest, reordered)


def _performance_device_log(
    manifest: dict[str, object], *, pid: int = 8765
) -> str:
    context_bytes = sum(
        int(shard["context_bytes"]) for shard in manifest["context_shards"]
    )
    steps = execution_steps(manifest)
    layers = int(manifest["model"]["num_hidden_layers"])
    lines = [
        f"FULL_MODEL_PID pid={pid}",
        f"A16_TRANSPORT_READY abi=a16_per_row_absmax_v1 method=per_row_absmax "
        f"normalized_absmax=1 calibration_range_guard={ACTIVATION_RANGE_GUARD:g} pid={pid}",
        f"PHASE7_MODE performance=1 clock=steady_clock unit=ns "
        f"prefill_tokens={steps[0][1]} decode_steps={len(steps) - 1} "
        f"kv_mode=fp16 token_mode=teacher pid={pid}",
        f"FULL_MODEL_RESIDENT_READY static_bytes=10 context_bytes={context_bytes} "
        f"checksum=30 pid={pid}",
        f"QNN_CONTEXT_SWITCHING_READY persistent_binary=1 memory_limit_hint_mb=512 pid={pid}",
    ]
    for shard in manifest["context_shards"]:
        lines.extend(
            (
                f"QNN_CONTEXT_BINARY_MMAP shard={shard['index']} "
                f"bytes={shard['context_bytes']} advice=dontneed pid={pid}",
                f"QNN_CONTEXT_CONFIG shard={shard['index']} persistent_binary=1 "
                f"memory_limit_hint_mb=512 pid={pid}",
                f"QNN_CONTEXT_READY shard={shard['index']} "
                f"graphs={len(shard['graph_keys'])} pid={pid}",
            )
        )
    lines.append(
        f"FULL_MODEL_CONTEXTS_READY count={len(manifest['context_shards'])} "
        f"graphs={len(manifest['graphs'])} pid={pid}"
    )
    for step, rows in steps:
        lines.append(
            f"PHASE7_STEP step={step} rows={rows} duration_ns=1 "
            f"projection_calls={layers * 4} mlp_calls={layers * 3} "
            f"lm_head_calls=1 attention_backend=htp attention_calls={layers} pid={pid}"
        )
    htp_calls, _ = expected_execution(manifest)
    lines.extend(
        (
            f"A16_SATURATION_SUMMARY calls={len(htp_calls)} input_low=0 input_high=0 "
            f"output_low=0 output_high=0 pid={pid}",
            f"FULL_MODEL_OK pid={pid}",
        )
    )
    return "\n".join(lines)


def test_device_log_accepts_only_explicit_complete_phase7_performance_protocol():
    manifest = _manifest()
    log = _performance_device_log(manifest)
    expected_htp, expected_kv = expected_execution(manifest)

    report = verify_device_log(manifest, log)
    assert report["performance"] is True
    assert report["execution_evidence"] == "phase7_step_aggregate"
    assert report["htp_calls"] == len(expected_htp) == 591
    assert report["kv_commits"] == len(expected_kv) == 84
    assert report["htp_graph_markers"] == 0
    assert report["kv_commit_markers"] == 0
    assert report["logits_steps"] == []

    with pytest.raises(RuntimeError, match="PHASE7_MODE performance=1"):
        verify_device_log(
            manifest, log.replace("performance=1", "performance=0", 1)
        )
    decode_line = next(
        line for line in log.splitlines() if line.startswith("PHASE7_STEP step=decode_001")
    )
    with pytest.raises(RuntimeError, match="PHASE7_STEP count"):
        verify_device_log(manifest, log.replace("\n" + decode_line, "", 1))
    with pytest.raises(RuntimeError, match="schedule/call-count/PID"):
        verify_device_log(
            manifest, log.replace("projection_calls=112", "projection_calls=111", 1)
        )
    with pytest.raises(RuntimeError, match="mixed PHASE7_STEP and HTP_GRAPH"):
        verify_device_log(
            manifest,
            log
            + "\nHTP_GRAPH step=prefill layer=0 op=q_proj "
            + "graph=tq_prefill_l000_q_proj pid=8765",
        )


def _chunk_device_log(
    manifest: dict[str, object],
    *,
    kv_mode: str = "fp16",
    output_dir: str = "outputs_fp16",
    pid: int = 7654,
    chunk_limit: int | None = None,
    execution_plan: str = "head-layer",
) -> str:
    shards = manifest["context_shards"]
    if execution_plan == "decoder-layer":
        shards = [{**shards[-1], "index": 0}]
    context_bytes = sum(
        int(shard["context_bytes"]) for shard in shards
    )
    lines = [
        f"FULL_MODEL_PID pid={pid}",
        f"A16_TRANSPORT_READY abi=a16_per_row_absmax_v1 method=per_row_absmax "
        f"normalized_absmax=1 calibration_range_guard={ACTIVATION_RANGE_GUARD:g} pid={pid}",
        f"FULL_MODEL_RESIDENT_READY static_bytes=10 context_bytes={context_bytes} "
        f"checksum=30 pid={pid}",
        f"QNN_CONTEXT_SWITCHING_READY persistent_binary=1 memory_limit_hint_mb=512 pid={pid}",
    ]
    for shard in shards:
        lines.extend(
            (
                f"QNN_CONTEXT_BINARY_MMAP shard={shard['index']} "
                f"bytes={shard['context_bytes']} advice=dontneed pid={pid}",
                f"QNN_CONTEXT_CONFIG shard={shard['index']} persistent_binary=1 "
                f"memory_limit_hint_mb=512 pid={pid}",
                f"QNN_CONTEXT_READY shard={shard['index']} "
                f"graphs={len(shard['graph_keys'])} pid={pid}",
            )
        )
    lines.append(
        f"FULL_MODEL_CONTEXTS_READY count={len(shards)} "
        f"graphs={sum(len(s['graph_keys']) for s in shards)} pid={pid}"
    )
    if chunk_limit is None:
        lines.append(
            f"CHUNK_PPL_MODE profile=chunk_ppl_128 chunk_size=128 chunks=8 "
            f"input_tokens=1024 targets=1023 last_chunk_scored_rows=127 pid={pid}"
        )
    else:
        lines.append(
            "CHUNK_CANARY_MODE profile=chunk_ppl_128 chunk_size=128 "
            f"chunk_limit=1 input_tokens=128 diagnostic_targets=127 "
            f"ppl_eligible=0 pid={pid}"
        )
    for event in expected_event_stream(manifest, chunk_limit=chunk_limit, execution_plan=execution_plan):
        if event[0] == "HTP":
            _, step, layer, op, graph = event
            lines.append(
                f"HTP_GRAPH step={step} layer={layer} op={op} graph={graph} pid={pid}"
            )
        else:
            _, step, layer, before, after = event
            lines.append(
                f"KV_LAYER_COMMIT step={step} layer={layer} before={before} "
                f"after={after} pid={pid}"
            )
    chunks = CHUNK_PPL_CHUNKS if chunk_limit is None else chunk_limit
    for index in range(chunks):
        position = index * CHUNK_PPL_ROWS
        scored_rows = (
            128 if chunk_limit is None and index < 7 else 127
        )
        step = f"chunk_{index:03d}"
        lines.extend(
            (
                f"FULL_MODEL_LOGITS step={step} rows=128 vocab=151936 finite=1 "
                f"path={output_dir}/{step}_logits.f32 pid={pid}",
                (
                    f"CHUNK_PPL_LOGITS step={step} chunk={index} position={position} "
                    f"rows=128 scored_rows={scored_rows} target_start={position + 1} "
                    f"target_stop={position + 1 + scored_rows} "
                    f"path={output_dir}/{step}_logits.f32 mode={kv_mode} pid={pid}"
                    if chunk_limit is None
                    else f"CHUNK_CANARY_LOGITS step=chunk_000 chunk=0 position=0 "
                    f"rows=128 diagnostic_rows=127 target_start=1 target_stop=128 "
                    f"path={output_dir}/chunk_000_logits.f32 mode={kv_mode} "
                    f"ppl_eligible=0 pid={pid}"
                ),
            )
        )
    htp_calls, _kv_calls = expected_execution(manifest, chunk_limit=chunk_limit)
    lines.extend(
        (
            (
                f"CHUNK_PPL_SUMMARY chunks=8 input_tokens=1024 targets=1023 "
                f"final_cache_tokens=1024 unscored_logits=1 mode={kv_mode} pid={pid}"
                if chunk_limit is None
                else f"CHUNK_CANARY_SUMMARY chunks=1 input_tokens=128 "
                f"diagnostic_targets=127 final_cache_tokens=128 "
                f"unscored_logits=1 ppl_eligible=0 mode={kv_mode} pid={pid}"
            ),
            f"A16_SATURATION_SUMMARY calls={len(htp_calls)} input_low=0 input_high=0 "
            f"output_low=0 output_high=0 pid={pid}",
            f"FULL_MODEL_OK pid={pid}",
        )
    )
    if manifest["weight_quantization"]["profile"] == WEIGHT_PROFILE_ALL_FP16:
        lines = [line for line in lines if not line.startswith(("A16_TRANSPORT_READY ", "A16_SATURATION_SUMMARY "))]
        lines.insert(1, f"FP16_TRANSPORT_READY abi=fp16_ieee_direct_v1 method=direct_ieee_fp16 rounding=IEEE_RNE calibration=none pid={pid}")
    return "\n".join(lines)


def test_decoder_layer_event_schedule_counts_only_one_layer_graph_and_lm():
    manifest = _chunk_manifest()
    fp16 = _fp16_manifest()
    for key in ("weight_quantization", "activation_transport", "calibration"):
        manifest[key] = fp16[key]
    manifest.pop("calibration_source", None)
    for graph in manifest["graphs"].values():
        graph["quantization"] = dict(manifest["weight_quantization"]["ops"][graph["op"]])
        graph["qnn"] = _qnn_fp16(graph)
        graph.pop("calibration", None)
    kwargs = dict(expected_kv_mode="tq4-lm-wht", expected_output_dir="outputs_tq4",
                  chunk_limit=1, execution_plan="decoder-layer")
    log = _chunk_device_log(manifest, kv_mode="tq4-lm-wht", output_dir="outputs_tq4",
                            chunk_limit=1, execution_plan="decoder-layer")
    result = verify_device_log(manifest, log, **kwargs)
    assert result["contexts"] == result["graphs_resident"] == 1
    assert result["htp_calls"] == 29
    assert result["kv_commits"] == 28
    with pytest.raises(RuntimeError, match="order differs"):
        verify_device_log(manifest, log.replace("op=decoder_layer", "op=q_proj", 1), **kwargs)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("prefix", ["", "BENCH_REPLAY_LOG iteration=0 "])
def test_device_log_accepts_exact_decoder_host_timing_token(newline, prefix):
    manifest = _chunk_manifest()
    log = _chunk_device_log(manifest) + "\n" + prefix + (
        "DECODER_HOST_TIMING step=chunk_000 outside_qnn_ns=100 "
        "cpu_shadow_ns=0 logits_recover_argmax_ns=20 diagnostic_dump_enabled=0 "
        "scope=within_decoder_step pid=7654"
    )
    report = verify_device_log(
        manifest, log.replace("\n", newline), expected_kv_mode="fp16",
        expected_output_dir="outputs_fp16",
    )
    assert report["kv_commits"] == 224


@pytest.mark.parametrize("marker", [
    "HOST_FALLBACK",
    "UNKNOWN_HOST_TIMING step=chunk_000",
    "prefix DECODER_HOST_TIMING step=chunk_000",
    " DECODER_HOST_TIMING step=chunk_000",
    "DECODER_HOST_TIMING",
    "DECODER_HOST_TIMING\tstep=chunk_000",
    "DECODER_HOST_TIMING step=chunk_000 reason=HOST_FALLBACK",
    "DECODER_HOST_TIMING HOST_FALLBACK",
    "DECODER_HOST_TIMING DECODER_HOST_TIMING step=chunk_000",
    "DECODER_HOST_TIMING step=chunk_000\nembedded_HOST_UNKNOWN",
    "BENCH_REPLAY_LOG iteration=0 DECODER_HOST_TIMING reason=HOST_FALLBACK",
    "BENCH_REPLAY_LOG iteration=0 HOST_FALLBACK",
    "BENCH_REPLAY_LOG iteration=x DECODER_HOST_TIMING step=chunk_000",
    "BENCH_REPLAY_LOG iteration=0 prefix DECODER_HOST_TIMING step=chunk_000",
    "BENCH_REPLAY_LOG iteration=0 DECODER_HOST_TIMING DECODER_HOST_TIMING step=chunk_000",
])
def test_device_log_timing_allowlist_cannot_hide_host_fallbacks(marker):
    manifest = _chunk_manifest()
    with pytest.raises(RuntimeError, match="forbidden HOST_"):
        verify_device_log(
            manifest, _chunk_device_log(manifest) + "\n" + marker,
            expected_kv_mode="fp16", expected_output_dir="outputs_fp16",
        )


def test_chunk_device_log_markers_are_fail_closed_and_policy_bound():
    manifest = _chunk_manifest()
    log = _chunk_device_log(manifest)
    report = verify_device_log(
        manifest,
        log,
        expected_kv_mode="fp16",
        expected_output_dir="outputs_fp16",
    )
    assert report["htp_calls"] == 1576
    assert report["kv_commits"] == 224
    assert report["chunk_ppl"] == {
        "profile": EXECUTION_PROFILE_CHUNK_PPL_128,
        "kv_mode": "fp16",
        "chunk_size": 128,
        "chunks": 8,
        "input_tokens": 1024,
        "target_count": 1023,
        "scored_rows": [128] * 7 + [127],
    }

    summary = (
        "CHUNK_PPL_SUMMARY chunks=8 input_tokens=1024 targets=1023 "
        "final_cache_tokens=1024 unscored_logits=1 mode=fp16 pid=7654"
    )
    with pytest.raises(RuntimeError, match="summary"):
        verify_device_log(
            manifest,
            log.replace(summary, ""),
            expected_kv_mode="fp16",
            expected_output_dir="outputs_fp16",
        )
    with pytest.raises(RuntimeError, match="scored-row"):
        verify_device_log(
            manifest,
            log.replace("rows=128 scored_rows=127", "rows=128 scored_rows=128"),
            expected_kv_mode="fp16",
            expected_output_dir="outputs_fp16",
        )
    with pytest.raises(RuntimeError, match="scored-row"):
        verify_device_log(
            manifest,
            log,
            expected_kv_mode="fp16",
            expected_output_dir="outputs_wrong",
        )
    with pytest.raises(ValueError, match="explicit KV mode"):
        verify_device_log(manifest, log)


def test_bounded_chunk_canary_is_one_full_decoder_chunk_and_never_ppl():
    manifest = _chunk_manifest()
    log = _chunk_device_log(
        manifest,
        output_dir="outputs_fp16.canary_chunk1",
        chunk_limit=1,
    )
    report = verify_device_log(
        manifest,
        log,
        expected_kv_mode="fp16",
        expected_output_dir="outputs_fp16.canary_chunk1",
        chunk_limit=1,
    )
    layers = int(manifest["model"]["num_hidden_layers"])
    assert report["htp_calls"] == layers * 7 + 1
    assert report["kv_commits"] == layers
    assert report["logits_steps"] == ["chunk_000"]
    assert "chunk_ppl" not in report
    assert report["chunk_canary"] == {
        "profile": "chunk_canary_1",
        "source_profile": EXECUTION_PROFILE_CHUNK_PPL_128,
        "kv_mode": "fp16",
        "chunk_size": 128,
        "chunk_limit": 1,
        "input_tokens": 128,
        "diagnostic_target_count": 127,
        "ppl_eligible": False,
    }

    with pytest.raises(RuntimeError):
        verify_device_log(
            manifest,
            log,
            expected_kv_mode="fp16",
            expected_output_dir="outputs_fp16.canary_chunk1",
        )
    with pytest.raises(ValueError, match="only chunk_limit=1"):
        verify_device_log(
            manifest,
            log,
            expected_kv_mode="fp16",
            expected_output_dir="outputs_fp16.canary_chunk1",
            chunk_limit=2,
        )
    with pytest.raises(RuntimeError, match="must not emit a chunk PPL marker"):
        verify_device_log(
            manifest,
            log + "\nCHUNK_PPL_SUMMARY forged",
            expected_kv_mode="fp16",
            expected_output_dir="outputs_fp16.canary_chunk1",
            chunk_limit=1,
        )
    with pytest.raises(RuntimeError, match="row/target/path"):
        verify_device_log(
            manifest,
            log.replace("diagnostic_rows=127", "diagnostic_rows=128"),
            expected_kv_mode="fp16",
            expected_output_dir="outputs_fp16.canary_chunk1",
            chunk_limit=1,
        )


def test_bounded_chunk_canary_output_inventory_is_exact(tmp_path, monkeypatch):
    manifest = _chunk_manifest()
    manifest["model"]["vocab_size"] = 3
    layers = int(manifest["model"]["num_hidden_layers"])
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    np.zeros((128, 3), dtype="<f4").tofile(
        output_dir / "chunk_000_logits.f32"
    )
    cache_path = output_dir / "tq_cache_fp16.canary_chunk1.bin"
    cache_path.write_bytes(b"cache")
    monkeypatch.setattr(
        "turboquant_qnn.runtime.correctness.inspect_fp16_device_kv_cache",
        lambda *_args, **_kwargs: {"sequence_lengths": [128] * layers},
    )

    verified = verify_pulled_outputs(
        manifest,
        output_dir,
        cache_path,
        kv_mode="fp16",
        chunk_limit=1,
    )
    assert set(verified["outputs"]) == {"chunk_000"}

    (output_dir / "chunk_001_logits.f32").write_bytes(b"stale")
    with pytest.raises(ValueError, match="output inventory differs"):
        verify_pulled_outputs(
            manifest,
            output_dir,
            cache_path,
            kv_mode="fp16",
            chunk_limit=1,
        )


def test_pulled_chunk_outputs_and_cache_are_cryptographically_described(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manifest = _chunk_manifest()
    manifest["model"]["vocab_size"] = 3
    # Exercise the Phase-4 active-capacity override against a historical
    # plan-capacity manifest rather than a manifest already sized to 1024.
    manifest["device_kv_interface"] = geometry_kv_interface(
        manifest["model"], max_tokens=4096
    )
    output_dir = tmp_path / "outputs_fp16"
    output_dir.mkdir()
    for index in range(CHUNK_PPL_CHUNKS):
        values = np.full((CHUNK_PPL_ROWS, 3), index, dtype="<f4")
        values.tofile(output_dir / f"chunk_{index:03d}_logits.f32")
    cache_path = tmp_path / "tq_cache_tq4-lm-wht.bin"
    cache_path.write_bytes(b"synthetic-cache")
    inspected_descriptors = []
    monkeypatch.setattr(
        full_model_contract,
        "inspect_device_kv_cache",
        lambda path, descriptor: (
            inspected_descriptors.append(descriptor)
            or {
                "sequence_lengths": [CHUNK_PPL_INPUT_TOKENS] * 28,
                "file_bytes": Path(path).stat().st_size,
            }
        ),
    )

    report = verify_pulled_outputs(
        manifest,
        output_dir,
        cache_path,
        kv_mode="tq4-lm-wht",
    )
    first_path = output_dir / "chunk_000_logits.f32"
    assert report["outputs"]["chunk_000"] == {
        "elements": CHUNK_PPL_ROWS * 3,
        "bytes": first_path.stat().st_size,
        "finite": True,
        "path": first_path.name,
        "sha256": hashlib.sha256(first_path.read_bytes()).hexdigest(),
    }
    assert report["cache_artifact"] == {
        "path": cache_path.name,
        "bytes": len(b"synthetic-cache"),
        "sha256": hashlib.sha256(b"synthetic-cache").hexdigest(),
    }
    assert inspected_descriptors[-1] == manifest["device_kv_interface"]

    verify_pulled_outputs(
        manifest,
        output_dir,
        cache_path,
        kv_mode="tq4-lm-wht",
        kv_capacity="active",
    )
    active = inspected_descriptors[-1]
    assert active["max_tokens"] == CHUNK_PPL_INPUT_TOKENS
    assert active["abi_id"] == manifest["device_kv_interface"]["abi_id"]
    assert active["packed_cache"]["total_bytes"] < manifest[
        "device_kv_interface"
    ]["packed_cache"]["total_bytes"]


def _write_fp16_cache(
    path: Path,
    *,
    layers: int,
    heads: int,
    head_dim: int,
    tokens: int,
    abi_id: str,
    committed_tokens: int | None = None,
) -> None:
    alignment = 64
    align = lambda value: (value + alignment - 1) & -alignment
    state_offset = 256
    key_offset = align(state_offset + layers * 64)
    vector_bytes = head_dim * 2
    head_stride = align(tokens * vector_bytes)
    layer_stride = heads * head_stride
    value_offset = key_offset + layers * layer_stride
    total_bytes = align(value_offset + layers * layer_stride)
    header = struct.Struct("<8s16I11Q32s64s").pack(
        b"F16KVD1\0",
        1,
        256,
        alignment,
        3,
        1,
        layers,
        heads,
        head_dim,
        tokens,
        vector_bytes,
        0x0216,
        0x0216,
        16,
        1,
        3,
        0,
        state_offset,
        key_offset,
        0,
        value_offset,
        0,
        head_stride,
        layer_stride,
        0,
        0,
        total_bytes,
        1,
        bytes.fromhex(abi_id),
        bytes(64),
    )
    committed = tokens if committed_tokens is None else committed_tokens
    state = struct.Struct("<IIQ48s").pack(committed, 0, 1, bytes(48))
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(state * layers)
        stream.truncate(total_bytes)


def test_pulled_fp16_cache_uses_f16kvd1_geometry_and_fails_closed(tmp_path: Path):
    manifest = _chunk_manifest()
    manifest["model"]["vocab_size"] = 3
    manifest["model"]["num_hidden_layers"] = 2
    interface = manifest["device_kv_interface"]
    interface.update(
        {
            "num_layers": 2,
            "num_kv_heads": 2,
            "head_dim": 4,
        }
    )
    output_dir = tmp_path / "outputs_fp16"
    output_dir.mkdir()
    for index in range(CHUNK_PPL_CHUNKS):
        np.zeros((CHUNK_PPL_ROWS, 3), dtype="<f4").tofile(
            output_dir / f"chunk_{index:03d}_logits.f32"
        )
    cache_path = tmp_path / "tq_cache_fp16.bin"
    _write_fp16_cache(
        cache_path,
        layers=2,
        heads=2,
        head_dim=4,
        tokens=CHUNK_PPL_INPUT_TOKENS,
        abi_id=interface["abi_id"],
    )

    report = verify_pulled_outputs(
        manifest,
        output_dir,
        cache_path,
        kv_mode="fp16",
    )
    assert report["cache"]["magic"] == "F16KVD1"
    assert report["cache"]["version"] == 1
    assert report["cache"]["index_bits"] == 16
    assert report["cache"]["max_tokens"] == CHUNK_PPL_INPUT_TOKENS
    assert report["cache"]["sequence_lengths"] == [CHUNK_PPL_INPUT_TOKENS] * 2

    # The bounded canary commits one chunk while retaining the production
    # 1,024-token allocation/persistent-plane geometry.
    canary_outputs = tmp_path / "outputs_fp16_canary"
    canary_outputs.mkdir()
    np.zeros((CHUNK_PPL_ROWS, 3), dtype="<f4").tofile(
        canary_outputs / "chunk_000_logits.f32"
    )
    canary_cache = canary_outputs / "tq_cache_fp16.canary_chunk1.bin"
    _write_fp16_cache(
        canary_cache,
        layers=2,
        heads=2,
        head_dim=4,
        tokens=CHUNK_PPL_INPUT_TOKENS,
        committed_tokens=CHUNK_PPL_ROWS,
        abi_id=interface["abi_id"],
    )
    canary = verify_pulled_outputs(
        manifest,
        canary_outputs,
        canary_cache,
        kv_mode="fp16",
        chunk_limit=1,
    )
    assert canary["cache"]["max_tokens"] == CHUNK_PPL_INPUT_TOKENS
    assert canary["cache"]["sequence_lengths"] == [CHUNK_PPL_ROWS] * 2

    corrupted = bytearray(cache_path.read_bytes())
    corrupted[0] ^= 0x01
    cache_path.write_bytes(corrupted)
    with pytest.raises(ValueError, match="FP16 KV cache header mismatch"):
        verify_pulled_outputs(
            manifest,
            output_dir,
            cache_path,
            kv_mode="fp16",
        )
    with pytest.raises(ValueError, match="unsupported pulled-output KV mode"):
        verify_pulled_outputs(
            manifest,
            output_dir,
            cache_path,
            kv_mode="unknown",
        )


def test_minimal_stage_rejects_build_and_host_evaluation_payloads():
    assert_minimal_stage(
        (
            "contexts/decoder_00.SM8850.bin",
            "static/embedding.bf16",
            "input_ids.i32",
            "turboquant_full_model",
        )
    )
    for path in (
        "calibration/prefill.npy",
        "weights/layer0.bf16",
        "dlc/q_proj.dlc",
        "qnn-net-run",
        "reference/logits.f32",
    ):
        with pytest.raises(ValueError, match="forbidden"):
            assert_minimal_stage((path,))
    assert_minimal_stage(expected_stage_files(), require_complete=True)
    with pytest.raises(ValueError, match="incomplete"):
        assert_minimal_stage(("turboquant_full_model",), require_complete=True)


def test_manifest_rejects_unpinned_schedule_split_and_context_membership():
    manifest = _manifest()
    validate_full_model_manifest(manifest)
    mutations = (
        ("model", "revision", "main", "pinned"),
        ("schedule", "decode_steps", 99, "schedule"),
        ("calibration", "split", "validation", "calibration split"),
    )
    for section, field, value, message in mutations:
        broken = copy.deepcopy(manifest)
        broken[section][field] = value
        with pytest.raises(ValueError, match=message):
            validate_full_model_manifest(broken)
    broken = copy.deepcopy(manifest)
    broken["context_shards"][0]["graph_keys"].reverse()
    with pytest.raises(ValueError, match="membership/order"):
        validate_full_model_manifest(broken)
    first_key = "prefill/layers/000/q_proj"
    broken = copy.deepcopy(manifest)
    broken["graphs"][first_key]["weight_key"] = "layers/001/q_proj"
    with pytest.raises(ValueError, match="artifact/weight binding"):
        validate_full_model_manifest(broken)
    broken = copy.deepcopy(manifest)
    broken["graphs"][first_key]["calibration"]["path"] = "evaluation/leak.npy"
    with pytest.raises(ValueError, match="calibration binding"):
        validate_full_model_manifest(broken)
    broken = copy.deepcopy(manifest)
    broken["weights"].pop("layers/027/down_proj")
    with pytest.raises(ValueError, match="weight key coverage"):
        validate_full_model_manifest(broken)


def test_remote_target_and_pushed_hashes_are_fail_closed():
    assert validate_remote_dir("/data/local/tmp/turboquant-phase2") == (
        "/data/local/tmp/turboquant-phase2"
    )
    for value in (
        "/data/local/tmp",
        "/data/local/tmp/.",
        "/data/local/tmp/..",
        "/data/local/tmp/a/b",
        "/data/local/tmp/a;id",
        "/sdcard/turboquant",
    ):
        with pytest.raises(ValueError, match="one safe child"):
            validate_remote_dir(value)
    expected = {"phase2_full_model": _hash("runner"), "static/a": _hash("static")}
    verify_remote_file_hashes(
        expected,
        f"{expected['phase2_full_model']}  ./phase2_full_model\n"
        f"{expected['static/a']}  ./static/a\n",
    )
    with pytest.raises(RuntimeError, match="changed"):
        verify_remote_file_hashes(
            expected,
            f"{_hash('wrong')}  ./phase2_full_model\n"
            f"{expected['static/a']}  ./static/a\n",
        )
    assert parse_remote_file_hashes(
        f"{expected['static/a']}  ./static/a\n"
    ) == {"static/a": expected["static/a"]}
    with pytest.raises(RuntimeError, match="duplicate"):
        parse_remote_file_hashes(
            f"{expected['static/a']}  ./static/a\n"
            f"{expected['static/a']}  static/a\n"
        )
    assert parse_remote_file_inventory("./phase2_full_model\0./static/a\0") == {
        "phase2_full_model",
        "static/a",
    }
    for inventory in (
        "./unterminated",
        "/absolute\0",
        "./../escape\0",
        "./same\0./same\0",
    ):
        with pytest.raises(RuntimeError):
            parse_remote_file_inventory(inventory)


def test_build_and_stage_sources_are_verified_against_exported_bytes(tmp_path: Path):
    def materialize(descriptor, payload: bytes):
        path = tmp_path / descriptor["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        descriptor.update(
            {
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
        return path

    manifest = _manifest()
    input_path = tmp_path / manifest["evaluation"]["input_ids"]
    input_path.write_bytes(b"input-ids")
    manifest["evaluation"]["input_ids_sha256"] = hashlib.sha256(b"input-ids").hexdigest()
    materialize(manifest["cpu_static"]["embedding"], b"embedding")
    materialize(manifest["cpu_static"]["final_norm"], b"final-norm")
    for layer in manifest["cpu_static"]["layers"]:
        for name, descriptor in layer.items():
            if name != "index":
                materialize(descriptor, f"{layer['index']}:{name}".encode())

    verified_input, static_paths = validate_stage_source_files(tmp_path, manifest)
    assert verified_input == input_path.resolve()
    assert len(static_paths) == 2 + 28 * 9

    weight = {"path": "weights/w.bf16"}
    weight_path = materialize(weight, b"raw-weight")
    assert verify_file_descriptor(tmp_path, weight, label="graph.weight") == weight_path.resolve()
    weight_path.write_bytes(b"tampered!!")
    with pytest.raises(RuntimeError, match="SHA-256"):
        verify_file_descriptor(tmp_path, weight, label="graph.weight")

    input_path.write_bytes(b"tampered-input")
    with pytest.raises(RuntimeError, match="input_ids SHA-256"):
        validate_stage_source_files(tmp_path, manifest)
