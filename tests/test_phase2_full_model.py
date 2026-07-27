from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import numpy as np

import scripts.phase2_full_model as full_model_script
from turboquant_qnn.phase2.full_model import (
    ACTIVATION_RANGE_GUARD,
    CALIBRATION_POLICIES,
    DEFAULT_DATASET,
    DEFAULT_DATASET_CONFIG,
    DEFAULT_DATASET_REVISION,
    DEFAULT_CALIBRATION_DECODE_STEPS,
    DEFAULT_CALIBRATION_SAMPLES,
    BUILD_RECEIPT_SCHEMA,
    CONTEXT_RECEIPT_SCHEMA,
    FULL_MODEL_KV_ATTENTION_ABI,
    FULL_MODEL_KV_READ_CONTRACT,
    FULL_MODEL_SCHEMA,
    HTP_CONTEXT_TARGET_V81,
    LEGACY_FULL_MODEL_SCHEMA,
    FULL_MODEL_NATIVE_SOURCE_FILES,
    LINEAR_NAMES,
    QNN_DATATYPE_FLOAT_32,
    QNN_DATATYPE_SFIXED_POINT_16,
    QNN_DATATYPE_SFIXED_POINT_8,
    QNN_DATATYPE_UFIXED_POINT_16,
    WEIGHT_PROFILE_ALL_W16A16,
    WEIGHT_PROFILE_QKV_W16A16,
    WEIGHT_PROFILE_W8A16,
    activation_transport_contract,
    assert_minimal_stage,
    build_device_plan,
    build_receipt_id,
    context_shards,
    expected_event_stream,
    expected_execution,
    expected_graphs,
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
    validate_dataset_provenance,
    validate_full_model_manifest,
    validate_graph_coverage,
    validate_qnn_dlc_contract,
    validate_remote_dir,
    validate_stage_source_files,
    verify_file_descriptor,
    verify_device_log,
    verify_remote_file_hashes,
    weight_quantization_contract,
)


def _hash(character: str) -> str:
    return hashlib.sha256(character.encode()).hexdigest()


def test_full_model_native_source_identity_binds_cpp_and_public_header(tmp_path: Path):
    expected_files = (
        "device/phase2_full_model.cpp",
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


def test_full_model_persistent_contexts_are_file_backed_and_release_clean_pages():
    source = (Path(__file__).parents[1] / "device" / "phase2_full_model.cpp").read_text()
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


def test_phase5_current_packed_contract_is_bound_to_manifest_receipts_and_plan():
    contract = full_model_kv_attention_contract()
    assert LEGACY_FULL_MODEL_SCHEMA == 3
    assert FULL_MODEL_SCHEMA == 4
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


def test_minimal_stage_rejects_build_and_host_evaluation_payloads():
    assert_minimal_stage(
        (
            "contexts/decoder_00.SM8850.bin",
            "static/embedding.bf16",
            "input_ids.i32",
            "phase2_full_model",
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
        assert_minimal_stage(("phase2_full_model",), require_complete=True)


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
