from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import turboquant_qnn.runtime.correctness as correctness
import experiments.history.phase2.scripts.correctness as correctness_script
from turboquant_qnn.runtime.correctness import (
    DEFAULT_THRESHOLDS,
    MAX_RELATIVE_RMS,
    MIN_COSINE,
    MIN_GREEDY_TOKEN_AGREEMENT,
    MIN_TEACHER_ARGMAX_AGREEMENT,
    PHASE6_DECODE_STEPS,
    PHASE6_DEVICE_INDEX_SCHEMA,
    PHASE6_KV_ATTENTION_ABI,
    PHASE6_METRICS_SCHEMA,
    PHASE6_MODES,
    PHASE6_POLICIES,
    PHASE6_SCHEMA,
    PHASE6_SCOPE,
    CorrectnessThresholds,
    argmax_agreement_metrics,
    build_correctness_metrics,
    case_key,
    expected_checkpoint_keys,
    file_descriptor,
    per_row_metrics,
    phase6_kv_attention_contract,
    phase6_steps,
    token_agreement_metrics,
    validate_correctness_manifest,
    validate_correctness_metrics,
    verify_descriptor,
    verify_device_case_log,
)
from turboquant_qnn.runtime.full_model import (
    ACTIVATION_RANGE_GUARD,
    CALIBRATION_POLICIES,
    DEFAULT_CALIBRATION_DECODE_STEPS,
    DEFAULT_CALIBRATION_SAMPLES,
    DEFAULT_DATASET,
    DEFAULT_DATASET_CONFIG,
    DEFAULT_DATASET_REVISION,
    FULL_MODEL_KV_READ_CONTRACT,
    LEGACY_FULL_MODEL_SCHEMA,
    LINEAR_NAMES,
    QNN_DATATYPE_SFIXED_POINT_8,
    QNN_DATATYPE_UFIXED_POINT_16,
    activation_transport_contract,
    assert_minimal_stage,
    canonical_json,
    context_shards,
    expected_graphs,
    full_model_kv_attention_contract,
    geometry_kv_interface,
    sha256_bytes,
)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _model() -> dict[str, object]:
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


def _dataset(split: str, marker: str, *, tokens: int) -> dict[str, object]:
    sample_count = DEFAULT_CALIBRATION_SAMPLES if split == "train" else 1
    return {
        "dataset": DEFAULT_DATASET,
        "config": DEFAULT_DATASET_CONFIG,
        "revision": DEFAULT_DATASET_REVISION,
        "split": split,
        "arrow_files": [
            {
                "filename": f"{split}.arrow",
                "bytes": 123,
                "sha256": _hash(f"arrow:{marker}"),
            }
        ],
        "samples": [
            {
                "indices": [index],
                "text_sha256": _hash(f"text:{marker}:{index}"),
                "token_sha256": _hash(f"tokens:{marker}:{index}"),
                "token_count": tokens,
            }
            for index in range(sample_count)
        ],
    }


def _qnn(graph: dict[str, object]) -> dict[str, object]:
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
            "dtype": QNN_DATATYPE_SFIXED_POINT_8,
            "axis": 0,
            "symmetric": True,
            "offset": 0,
        },
    }


def _phase5_manifest() -> dict[str, object]:
    model = _model()
    graphs = expected_graphs(model)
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
    weights: dict[str, object] = {}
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
    layers = []
    for index in range(28):
        layer: dict[str, object] = {"index": index}
        for name in static_names:
            layer[name] = {"path": f"static/layers/{index:03d}/{name}.f32"}
        layers.append(layer)
    calibration = _dataset(
        "train",
        "calibration",
        tokens=16 + DEFAULT_CALIBRATION_DECODE_STEPS,
    )
    calibration["kv_attention_contract"] = full_model_kv_attention_contract()
    calibration.update(
        {
            "policies": list(CALIBRATION_POLICIES),
            "prefill_tokens": 16,
            "decode_steps": DEFAULT_CALIBRATION_DECODE_STEPS,
            "activation_transport": activation_transport_contract(),
        }
    )
    return {
        "schema_version": LEGACY_FULL_MODEL_SCHEMA,
        "scope": "qwen3_1_7b_full_model_s26_phase5",
        "model": model,
        "policy": "tq4-lm-wht",
        "activation_transport": activation_transport_contract(),
        "kv_attention_contract": full_model_kv_attention_contract(),
        "schedule": {"batch_size": 1, "prefill_tokens": 16, "decode_steps": 2},
        "calibration": calibration,
        "evaluation": {
            **_dataset("test", "phase5-evaluation", tokens=18),
            "input_ids": "input_ids.i32",
        },
        "graphs": graphs,
        "weight_quantization": "W8A16_per_row",
        "weights": weights,
        "context_shards": shards,
        "device_kv_interface": geometry_kv_interface(model, max_tokens=32),
        "cpu_static": {
            "embedding": embedding,
            "final_norm": {"path": "static/final_norm.f32"},
            "layers": layers,
        },
    }


def _descriptor(path: str, dtype: str, shape: list[int]) -> dict[str, object]:
    bytes_per_element = {"INT32_LE": 4, "IEEE_FLOAT32_LE": 4}[dtype]
    return {
        "path": path,
        "dtype": dtype,
        "shape": shape,
        "bytes": int(np.prod(shape)) * bytes_per_element,
        "sha256": _hash(path),
    }


def _correctness_manifest(phase5: dict[str, object]) -> dict[str, object]:
    references: dict[str, object] = {}
    for policy in PHASE6_POLICIES:
        for mode in PHASE6_MODES:
            key = case_key(policy, mode)
            root = f"reference/{policy}/{mode}"
            logits = {}
            layers = {}
            for step in phase6_steps():
                rows = 16 if step == "prefill" else 1
                logits[step] = _descriptor(
                    f"{root}/{step}_logits.f32",
                    "IEEE_FLOAT32_LE",
                    [rows, int(phase5["model"]["vocab_size"])],
                )
                for layer in range(28):
                    checkpoint = f"{step}/layer_{layer:03d}"
                    layers[checkpoint] = _descriptor(
                        f"{root}/{step}_layer_{layer:03d}_hidden.f32",
                        "IEEE_FLOAT32_LE",
                        [rows, int(phase5["model"]["hidden_size"])],
                    )
            references[key] = {
                "policy": policy,
                "token_mode": mode,
                "logits": logits,
                "layer_hidden": layers,
                "predicted_tokens": _descriptor(
                    f"{root}/predicted_tokens.i32", "INT32_LE", [9]
                ),
            }
    evaluation = _dataset("test", "phase6-evaluation", tokens=24)
    evaluation["teacher_input_ids"] = _descriptor(
        "teacher_input_ids.i32", "INT32_LE", [24]
    )
    return {
        "schema_version": PHASE6_SCHEMA,
        "scope": PHASE6_SCOPE,
        "model": copy.deepcopy(phase5["model"]),
        "phase5": {
            "manifest_sha256": sha256_bytes(canonical_json(phase5)),
            "weight_quantization": phase5["weight_quantization"],
        },
        "schedule": {
            "batch_size": 1,
            "prefill_tokens": 16,
            "decode_calls": 8,
            "teacher_tokens": 24,
            "prediction_count": 9,
        },
        "policies": list(PHASE6_POLICIES),
        "token_modes": list(PHASE6_MODES),
        "kv_attention_contract": phase6_kv_attention_contract(),
        "thresholds": DEFAULT_THRESHOLDS.to_dict(),
        "dataset_provenance": {
            "calibration": copy.deepcopy(phase5["calibration"]),
            "evaluation": evaluation,
        },
        "references": references,
    }


def _case_log(
    phase5: dict[str, object],
    *,
    policy: str = "tq4-lm-wht",
    token_mode: str = "greedy",
    output_dir: str | None = None,
    cache_path: str | None = None,
) -> tuple[str, list[int], list[int]]:
    pid = 4321
    output_dir = output_dir or f"outputs/{policy}/{token_mode}"
    cache_path = cache_path or f"cache/{policy}_{token_mode}.bin"
    cache_bytes = 121_112_576 if policy == "tq4-lm-wht" else 2_754_560
    context_bytes = sum(
        int(shard["context_bytes"]) for shard in phase5["context_shards"]
    )
    predictions = list(range(100, 109))
    teacher_ids = list(range(1000, 1008))
    lines = [
        f"FULL_MODEL_PID pid={pid}",
        f"FULL_MODEL_MODE kv_mode={policy} token_mode={token_mode} "
        f"decode_steps=8 dump_intermediates=1 input_ids=phase6_input_ids.i32 "
        f"output_dir={output_dir} "
        f"cache_path={cache_path} pid={pid}",
        f"FULL_MODEL_RESIDENT_READY static_bytes=10 context_bytes={context_bytes} "
        f"checksum=30 pid={pid}",
        f"QNN_CONTEXT_SWITCHING_READY persistent_binary=1 memory_limit_hint_mb=512 pid={pid}",
    ]
    for shard in phase5["context_shards"]:
        lines.append(
            f"QNN_CONTEXT_BINARY_MMAP shard={shard['index']} "
            f"bytes={shard['context_bytes']} advice=dontneed pid={pid}"
        )
        lines.append(
            f"QNN_CONTEXT_CONFIG shard={shard['index']} persistent_binary=1 "
            f"memory_limit_hint_mb=512 pid={pid}"
        )
        lines.append(
            f"QNN_CONTEXT_READY shard={shard['index']} graphs={len(shard['graph_keys'])} "
            f"pid={pid}"
        )
    lines.extend(
        (
        f"FULL_MODEL_CONTEXTS_READY count=8 graphs=394 pid={pid}",
        f"A16_TRANSPORT_READY abi=a16_per_row_absmax_v1 method=per_row_absmax "
        f"normalized_absmax=1 calibration_range_guard={ACTIVATION_RANGE_GUARD:g} "
        f"pid={pid}",
        f"KV_MODE_READY mode={policy} token_mode={token_mode} layers=28 capacity=32 "
        f"bytes={cache_bytes} inode=99 path={cache_path} pid={pid}",
        )
    )
    for step in phase6_steps():
        shape = "prefill" if step == "prefill" else "decode"
        for layer in range(28):
            for op in LINEAR_NAMES:
                graph = phase5["graphs"][f"{shape}/layers/{layer:03d}/{op}"]
                lines.append(
                    f"HTP_GRAPH step={step} layer={layer} op={op} "
                    f"graph={graph['context_graph_name']} pid={pid}"
                )
        graph = phase5["graphs"][f"{shape}/lm_head"]
        lines.append(
            f"HTP_GRAPH step={step} layer=lm_head op=lm_head "
            f"graph={graph['context_graph_name']} pid={pid}"
        )
    before = 0
    for step in phase6_steps():
        rows = 16 if step == "prefill" else 1
        for layer in range(28):
            lines.append(
                f"KV_LAYER_COMMIT step={step} layer={layer} before={before} "
                f"after={before + rows} pid={pid}"
            )
        before += rows
    total_vectors = 0
    for decode in range(8):
        step = f"decode_{decode:03d}"
        prior = 16 + decode
        vectors = prior * 16
        vector_bytes = 256 if policy == "fp16" else 66
        logical_bytes = vectors * vector_bytes
        total_vectors += vectors * 28
        for layer in range(28):
            lines.append(
                f"KV_PRIOR_READ step={step} layer={layer} mode={policy} "
                f"token_mode={token_mode} prior_tokens={prior} key_vectors={vectors} "
                f"value_vectors={vectors} key_bytes={logical_bytes} value_bytes={logical_bytes} "
                f"key_checksum=1 value_checksum=2 pid={pid}"
            )
    for step in phase6_steps():
        rows = 16 if step == "prefill" else 1
        for layer in range(28):
            lines.append(
                f"LAYER_HIDDEN step={step} layer={layer} rows={rows} features=2048 finite=1 "
                f"path={output_dir}/{step}_layer_{layer:03d}_hidden.f32 mode={policy} "
                f"token_mode={token_mode} pid={pid}"
            )
    for step, prediction in zip(phase6_steps(), predictions, strict=True):
        rows = 16 if step == "prefill" else 1
        lines.append(
            f"CORRECTNESS_LOGITS step={step} rows={rows} vocab=151936 finite=1 "
            f"argmax={prediction} path={output_dir}/{step}_logits.f32 mode={policy} "
            f"token_mode={token_mode} pid={pid}"
        )
    for step, prediction in zip(phase6_steps(), predictions, strict=True):
        lines.append(
            f"TOKEN_PREDICTION step={step} token={prediction} mode={policy} "
            f"token_mode={token_mode} pid={pid}"
        )
    for decode in range(8):
        step = f"decode_{decode:03d}"
        previous = "prefill" if decode == 0 else f"decode_{decode - 1:03d}"
        previous_token = predictions[decode]
        if token_mode == "greedy":
            input_token = previous_token
            source = "argmax"
        else:
            input_token = teacher_ids[decode]
            source = "teacher"
        lines.append(
            f"TOKEN_FEEDBACK step={step} input_token={input_token} source={source} "
            f"previous_step={previous} previous_token={previous_token} mode={policy} "
            f"token_mode={token_mode} pid={pid}"
        )
    lines.extend(
        (
            f"TOKEN_SEQUENCE count=9 path={output_dir}/predicted_tokens.i32 mode={policy} "
            f"token_mode={token_mode} pid={pid}",
            f"KV_CACHE_SUMMARY mode={policy} token_mode={token_mode} layers=28 tokens=24 "
            f"bytes={cache_bytes} prior_key_vectors={total_vectors} "
            f"prior_value_vectors={total_vectors} "
            f"prior_key_bytes={total_vectors * (256 if policy == 'fp16' else 66)} "
            f"prior_value_bytes={total_vectors * (256 if policy == 'fp16' else 66)} "
            f"path={cache_path} pid={pid}",
            f"A16_SATURATION_SUMMARY calls={197 * 9} input_low=0 input_high=0 "
            f"output_low=0 output_high=0 pid={pid}",
            f"FULL_MODEL_OK pid={pid}",
        )
    )
    return "\n".join(lines), predictions, teacher_ids


def test_phase6_contract_is_immutable_and_requires_eight_decode_calls():
    assert PHASE6_DECODE_STEPS == 8
    assert phase6_steps() == ("prefill",) + tuple(
        f"decode_{index:03d}" for index in range(8)
    )
    assert len(expected_checkpoint_keys()) == 9 * 28
    assert phase6_kv_attention_contract() == {
        "abi": PHASE6_KV_ATTENTION_ABI,
        "kv_read_contract": FULL_MODEL_KV_READ_CONTRACT,
        "operation_order": ["TQ_KV_APPEND", "TQ_DECODE_ATTENTION"],
        "current_kv_representation": "PACKED_CACHE",
        "attention_kv_sources": ["APPLICATION_MANAGED_KV_CACHE"],
        "separate_exact_current_operand": False,
    }
    assert phase6_kv_attention_contract() == full_model_kv_attention_contract()
    for invalid in (0, 1, 7, 9):
        with pytest.raises(ValueError, match="exactly 8"):
            phase6_steps(invalid)

    thresholds = CorrectnessThresholds()
    assert thresholds.to_dict() == {
        "min_cosine": MIN_COSINE,
        "max_relative_rms": MAX_RELATIVE_RMS,
        "min_teacher_argmax_agreement": MIN_TEACHER_ARGMAX_AGREEMENT,
        "min_greedy_token_agreement": MIN_GREEDY_TOKEN_AGREEMENT,
    }
    with pytest.raises(FrozenInstanceError):
        thresholds.min_cosine = 0.0  # type: ignore[misc]


def test_manifest_requires_fixed_threshold_schedule_and_all_four_cases():
    phase5 = _phase5_manifest()
    manifest = _correctness_manifest(phase5)
    validate_correctness_manifest(manifest, phase5)

    weaker = copy.deepcopy(manifest)
    weaker["thresholds"]["min_cosine"] = 0.0
    with pytest.raises(ValueError, match="threshold"):
        validate_correctness_manifest(weaker, phase5)

    short = copy.deepcopy(manifest)
    short["schedule"]["decode_calls"] = 7
    with pytest.raises(ValueError, match="schedule"):
        validate_correctness_manifest(short, phase5)

    missing_case = copy.deepcopy(manifest)
    missing_case["references"].pop("fp16/greedy")
    with pytest.raises(ValueError, match="case coverage"):
        validate_correctness_manifest(missing_case, phase5)

    duplicate_mode = copy.deepcopy(manifest)
    duplicate_mode["token_modes"] = ["teacher", "teacher"]
    with pytest.raises(ValueError, match="token-mode"):
        validate_correctness_manifest(duplicate_mode, phase5)

    wrong_policy_order = copy.deepcopy(manifest)
    wrong_policy_order["policies"] = list(reversed(PHASE6_POLICIES))
    with pytest.raises(ValueError, match="policy"):
        validate_correctness_manifest(wrong_policy_order, phase5)

    missing_layer = copy.deepcopy(manifest)
    missing_layer["references"]["tq4-lm-wht/teacher"]["layer_hidden"].pop(
        "decode_007/layer_027"
    )
    with pytest.raises(ValueError, match="checkpoint coverage"):
        validate_correctness_manifest(missing_layer, phase5)

    exact_current = copy.deepcopy(manifest)
    exact_current["kv_attention_contract"]["separate_exact_current_operand"] = True
    with pytest.raises(ValueError, match="KV attention contract"):
        validate_correctness_manifest(exact_current, phase5)


def test_manifest_rejects_tampered_phase5_binding_and_calibration_overlap():
    phase5 = _phase5_manifest()
    manifest = _correctness_manifest(phase5)
    manifest["phase5"]["manifest_sha256"] = _hash("another-phase5-manifest")
    with pytest.raises(ValueError, match="Phase-5 manifest"):
        validate_correctness_manifest(manifest, phase5)

    manifest = _correctness_manifest(phase5)
    manifest["dataset_provenance"]["evaluation"]["samples"][0][
        "token_sha256"
    ] = phase5["calibration"]["samples"][0]["token_sha256"]
    with pytest.raises(ValueError, match="intersection"):
        validate_correctness_manifest(manifest, phase5)


def test_descriptor_is_hash_bound_and_rejects_tamper_and_symlink(tmp_path: Path):
    payload = tmp_path / "values.f32"
    np.array([1.0, 2.0], dtype="<f4").tofile(payload)
    descriptor = file_descriptor(
        payload, tmp_path, dtype="IEEE_FLOAT32_LE", shape=[1, 2]
    )
    assert verify_descriptor(tmp_path, descriptor, label="values") == payload

    np.array([1.0, 3.0], dtype="<f4").tofile(payload)
    with pytest.raises(RuntimeError, match="SHA-256"):
        verify_descriptor(tmp_path, descriptor, label="values")

    target = tmp_path / "target.f32"
    np.array([1.0, 2.0], dtype="<f4").tofile(target)
    link = tmp_path / "link.f32"
    link.symlink_to(target)
    with pytest.raises(FileNotFoundError, match="regular"):
        file_descriptor(link, tmp_path, dtype="IEEE_FLOAT32_LE", shape=[1, 2])

    escaped = dict(descriptor, path="../values.f32")
    with pytest.raises(ValueError, match="relative path"):
        verify_descriptor(tmp_path, escaped, label="escaped")


def test_per_row_metrics_exposes_localized_corruption_and_rejects_nonfinite():
    reference = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    actual = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    metrics = per_row_metrics(reference, actual)
    assert metrics["cosine_mean"] == pytest.approx(0.0)
    assert metrics["cosine_min"] == pytest.approx(-1.0)
    assert metrics["relative_rms_max"] == pytest.approx(2.0)

    corrupted = actual.copy()
    corrupted[1, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        per_row_metrics(reference, corrupted)
    with pytest.raises(ValueError, match="shape"):
        per_row_metrics(reference, actual[:, :1])


def test_per_row_metrics_rejects_zero_norm_rows_instead_of_approving_empty_work():
    zeros = np.zeros((2, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="zero.*norm"):
        per_row_metrics(zeros, zeros)


def test_argmax_tie_and_greedy_exact_prefix_are_deterministic():
    reference = np.array([[1.0, 1.0, 0.0], [0.0, 2.0, 1.0]], dtype=np.float32)
    identical = reference.copy()
    assert argmax_agreement_metrics(reference, identical) == {
        "count": 2,
        "matches": 2,
        "agreement": 1.0,
    }
    changed = identical.copy()
    changed[0, 1] = 1.01
    assert argmax_agreement_metrics(reference, changed)["agreement"] == pytest.approx(0.5)

    expected = np.arange(9, dtype=np.int32)
    actual = expected.copy()
    actual[3] = 99
    actual[7] = 98
    tokens = token_agreement_metrics(expected, actual)
    assert tokens == {
        "count": 9,
        "matches": 7,
        "agreement": pytest.approx(7 / 9),
        "exact_prefix": 3,
        "exact_match": False,
    }
    with pytest.raises(TypeError, match="integer"):
        token_agreement_metrics(expected.astype(np.float32), actual)


def test_device_log_requires_exact_htp_kv_reads_layers_and_greedy_recurrence():
    phase5 = _phase5_manifest()
    log, predictions, _ = _case_log(phase5)
    summary = verify_device_case_log(
        phase5,
        log,
        policy="tq4-lm-wht",
        token_mode="greedy",
        output_dir="outputs/tq4-lm-wht/greedy",
        cache_path="cache/tq4-lm-wht_greedy.bin",
    )
    assert summary["htp_calls"] == 197 * 9 == 1773
    assert summary["kv_commits"] == 28 * 9 == 252
    assert summary["prior_read_markers"] == 28 * 8 == 224
    assert summary["prior_key_vectors"] == sum(range(16, 24)) * 16 * 28 == 69_888
    assert summary["prior_value_vectors"] == 69_888
    assert summary["layer_checkpoints"] == 28 * 9 == 252
    assert summary["predicted_tokens"] == predictions

    resident = next(
        line for line in log.splitlines() if line.startswith("FULL_MODEL_RESIDENT_READY ")
    )
    context_bytes = sum(
        int(shard["context_bytes"]) for shard in phase5["context_shards"]
    )
    with pytest.raises(RuntimeError, match="resident"):
        verify_device_case_log(
            phase5,
            log.replace(
                resident,
                resident.replace(
                    f"context_bytes={context_bytes}",
                    f"context_bytes={context_bytes + 1}",
                ),
                1,
            ),
            policy="tq4-lm-wht",
            token_mode="greedy",
            output_dir="outputs/tq4-lm-wht/greedy",
            cache_path="cache/tq4-lm-wht_greedy.bin",
        )

    first_read = next(line for line in log.splitlines() if line.startswith("KV_PRIOR_READ "))
    with pytest.raises(RuntimeError, match="prior KV"):
        verify_device_case_log(
            phase5,
            log.replace(first_read + "\n", "", 1),
            policy="tq4-lm-wht",
            token_mode="greedy",
            output_dir="outputs/tq4-lm-wht/greedy",
            cache_path="cache/tq4-lm-wht_greedy.bin",
        )

    feedback = next(line for line in log.splitlines() if line.startswith("TOKEN_FEEDBACK "))
    broken_feedback = feedback.replace("input_token=100", "input_token=999")
    with pytest.raises(RuntimeError, match="reuse argmax"):
        verify_device_case_log(
            phase5,
            log.replace(feedback, broken_feedback, 1),
            policy="tq4-lm-wht",
            token_mode="greedy",
            output_dir="outputs/tq4-lm-wht/greedy",
            cache_path="cache/tq4-lm-wht_greedy.bin",
        )


def test_device_log_rejects_duplicates_wrong_mode_and_teacher_token_tamper():
    phase5 = _phase5_manifest()
    log, _, teacher_ids = _case_log(
        phase5, policy="fp16", token_mode="teacher"
    )
    kwargs = {
        "policy": "fp16",
        "token_mode": "teacher",
        "output_dir": "outputs/fp16/teacher",
        "cache_path": "cache/fp16_teacher.bin",
        "teacher_decode_ids": teacher_ids,
    }
    verify_device_case_log(phase5, log, **kwargs)

    current_mode_log = log.replace(
        "dump_intermediates=1 input_ids=",
        "dump_intermediates=1 cpu_attention_algorithm=two-pass "
        "attention_shadow_reference=two-pass attention_shadow_sequences=none "
        "input_ids=",
        1,
    )
    verify_device_case_log(phase5, current_mode_log, **kwargs)
    with pytest.raises(RuntimeError, match="FULL_MODEL_MODE"):
        verify_device_case_log(
            phase5,
            current_mode_log.replace(
                "cpu_attention_algorithm=two-pass",
                "cpu_attention_algorithm=packed-online",
                1,
            ),
            **kwargs,
        )

    hidden = next(line for line in log.splitlines() if line.startswith("LAYER_HIDDEN "))
    with pytest.raises(RuntimeError, match="checkpoint"):
        verify_device_case_log(phase5, log + "\n" + hidden, **kwargs)

    with pytest.raises(RuntimeError, match="FULL_MODEL_MODE"):
        verify_device_case_log(
            phase5,
            log.replace("kv_mode=fp16", "kv_mode=tq4-lm-wht", 1),
            **kwargs,
        )

    feedback = next(line for line in log.splitlines() if line.startswith("TOKEN_FEEDBACK "))
    tampered = feedback.replace("input_token=1000", "input_token=9999")
    with pytest.raises(RuntimeError, match="teacher feedback"):
        verify_device_case_log(phase5, log.replace(feedback, tampered, 1), **kwargs)


def _passing_metrics() -> dict[str, object]:
    cases = {
        case_key(policy, mode): {"passed": True}
        for policy in PHASE6_POLICIES
        for mode in PHASE6_MODES
    }
    caches = {}
    inode = 10
    for policy in PHASE6_POLICIES:
        for mode in PHASE6_MODES:
            key = case_key(policy, mode)
            caches[key] = {
                "path": f"phase6/{policy}_{mode}_cache.bin",
                "inode": inode,
                "abi": "fp16-kv-v1" if policy == "fp16" else "tqkv-device-v2",
                "storage_dtype": (
                    "IEEE_FLOAT16_LE"
                    if policy == "fp16"
                    else "UINT4_PACKED_WITH_IEEE_FLOAT16_NORM"
                ),
                "bytes": 2_754_560 if policy == "fp16" else 121_112_576,
            }
            inode += 1
    return {
        "schema_version": PHASE6_METRICS_SCHEMA,
        "scope": PHASE6_SCOPE,
        "kv_attention_contract": phase6_kv_attention_contract(),
        "thresholds": DEFAULT_THRESHOLDS.to_dict(),
        "cases": cases,
        "cache_policy_effect": {
            "reference": {"passed": True},
            "device": {"passed": True},
        },
        "device_caches": caches,
        "passed": True,
    }


def test_top_level_pass_requires_both_policies_teacher_greedy_and_policy_effect():
    metrics = _passing_metrics()
    validate_correctness_metrics(metrics)

    missing = copy.deepcopy(metrics)
    missing["cases"].pop("fp16/greedy")
    with pytest.raises(ValueError, match="case coverage"):
        validate_correctness_metrics(missing)

    false_case = copy.deepcopy(metrics)
    false_case["cases"]["tq4-lm-wht/teacher"]["passed"] = False
    with pytest.raises(ValueError, match="top-level"):
        validate_correctness_metrics(false_case)
    false_case["passed"] = False
    validate_correctness_metrics(false_case)

    no_policy_switch = copy.deepcopy(metrics)
    no_policy_switch["cache_policy_effect"]["device"]["passed"] = False
    with pytest.raises(ValueError, match="top-level"):
        validate_correctness_metrics(no_policy_switch)


def test_fp16_and_turboquant_case_contracts_cannot_reuse_one_cache_identity():
    metrics = _passing_metrics()
    validate_correctness_metrics(metrics)

    reused = copy.deepcopy(metrics)
    reused["device_caches"]["tq4-lm-wht/teacher"] = copy.deepcopy(
        reused["device_caches"]["fp16/teacher"]
    )
    with pytest.raises(ValueError, match="cache.*distinct|distinct.*cache"):
        validate_correctness_metrics(reused)


def test_metric_builder_allows_packed_current_prefill_difference_and_requires_decode_effect(
    monkeypatch: pytest.MonkeyPatch,
):
    steps = ("prefill", "decode_000")
    checkpoint = "prefill/layer_000"
    arrays: dict[str, np.ndarray] = {
        "ref_fp16_prefill": np.array([[1.0, 2.0]], dtype=np.float32),
        "ref_tq_prefill": np.array([[1.0, 1.99]], dtype=np.float32),
        "got_fp16_prefill": np.array([[1.0, 2.0]], dtype=np.float32),
        "got_tq_prefill": np.array([[1.0, 1.99]], dtype=np.float32),
        "ref_fp16_decode": np.array([[1.0, 2.0]], dtype=np.float32),
        "ref_tq_decode": np.array([[1.0, 1.98]], dtype=np.float32),
        "got_fp16_decode": np.array([[1.0, 2.0]], dtype=np.float32),
        "got_tq_decode": np.array([[1.0, 1.98]], dtype=np.float32),
        "ref_fp16_layer": np.array([[1.0, 2.0]], dtype=np.float32),
        "ref_tq_layer": np.array([[1.0, 2.0]], dtype=np.float32),
        "got_fp16_layer": np.array([[1.0, 2.0]], dtype=np.float32),
        "got_tq_layer": np.array([[1.0, 2.0]], dtype=np.float32),
        "tokens": np.arange(9, dtype=np.int32),
    }

    monkeypatch.setattr(correctness, "validate_correctness_manifest", lambda *args, **kwargs: None)
    monkeypatch.setattr(correctness, "phase6_steps", lambda *args, **kwargs: steps)
    monkeypatch.setattr(
        correctness, "expected_checkpoint_keys", lambda *args, **kwargs: (checkpoint,)
    )
    monkeypatch.setattr(
        correctness,
        "load_descriptor_array",
        lambda _root, descriptor, **_kwargs: arrays[str(descriptor)],
    )
    monkeypatch.setattr(
        correctness,
        "_case_descriptors",
        lambda index, key, _root: (index["cases"][key], Path("/tmp/device")),
    )
    cache_identities = _passing_metrics()["device_caches"]
    monkeypatch.setattr(
        correctness, "_device_cache_identities", lambda *_args, **_kwargs: cache_identities
    )

    references: dict[str, object] = {}
    cases: dict[str, object] = {}
    for policy in PHASE6_POLICIES:
        short = "fp16" if policy == "fp16" else "tq"
        teacher = case_key(policy, "teacher")
        greedy = case_key(policy, "greedy")
        references[teacher] = {
            "logits": {
                "prefill": f"ref_{short}_prefill",
                "decode_000": f"ref_{short}_decode",
            },
            "layer_hidden": {
                f"prefill/layer_{layer:03d}": f"ref_{short}_layer"
                for layer in range(28)
            },
        }
        references[greedy] = {"predicted_tokens": "tokens"}
        cases[teacher] = {
            "outputs": {
                "logits": {
                    "prefill": f"got_{short}_prefill",
                    "decode_000": f"got_{short}_decode",
                },
                "layer_hidden": {
                    f"prefill/layer_{layer:03d}": f"got_{short}_layer"
                    for layer in range(28)
                },
            }
        }
        cases[greedy] = {"outputs": {"predicted_tokens": "tokens"}}

    manifest = {
        "phase5": {"manifest_sha256": _hash("phase5")},
        "references": references,
    }
    index = {
        "schema_version": PHASE6_DEVICE_INDEX_SCHEMA,
        "phase5_manifest_sha256": manifest["phase5"]["manifest_sha256"],
        "reference_manifest_sha256": sha256_bytes(canonical_json(manifest)),
        "device": {"product_model": "SM-S948N", "soc_model": "SM8850"},
        "cases": cases,
    }
    metrics = build_correctness_metrics(manifest, {}, index, reference_root="/tmp/reference")
    assert metrics["passed"] is True
    assert metrics["cache_policy_effect"]["reference"]["prefill_byte_identical"] is False
    assert metrics["cache_policy_effect"]["device"]["decode_changed"] is True

    arrays["got_tq_decode"] = arrays["got_fp16_decode"].copy()
    arrays["ref_tq_decode"] = arrays["ref_fp16_decode"].copy()
    metrics = build_correctness_metrics(manifest, {}, index, reference_root="/tmp/reference")
    assert metrics["passed"] is False
    assert metrics["cache_policy_effect"]["device"]["decode_changed"] is False


def test_reference_and_generated_build_payloads_are_forbidden_from_device_stage():
    for forbidden in (
        "reference/fp16/teacher/prefill_logits.f32",
        "reference/tq4-lm-wht/greedy/predicted_tokens.i32",
        "device_phase6_metrics.json",
        "correctness_manifest.json",
    ):
        with pytest.raises(ValueError, match="forbidden"):
            assert_minimal_stage((forbidden,))


def test_phase6_stage_validator_rejects_changed_native_source_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    phase5_path = tmp_path / "manifest.json"
    plan_path = stage_dir / "full_model.plan"
    phase5_path.write_text("{}\n")
    plan_path.write_text("plan\n")
    native_digest = _hash("cpp-and-public-header")
    monkeypatch.setattr(
        correctness_script,
        "full_model_native_source_sha256",
        lambda _root: native_digest,
    )
    monkeypatch.setattr(
        correctness_script, "assert_minimal_stage", lambda *_args, **_kwargs: None
    )
    provenance = {
        "schema_version": 1,
        "source_manifest_sha256": hashlib.sha256(phase5_path.read_bytes()).hexdigest(),
        "runner_source_sha256": native_digest,
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "remote_dir": "/data/local/tmp/turboquant-phase2",
        "files": correctness_script.stage_file_hashes(stage_dir),
    }
    (stage_dir / "stage_provenance.json").write_text(json.dumps(provenance))

    assert (
        correctness_script._verify_stage(
            stage_dir, phase5_path, "/data/local/tmp/turboquant-phase2"
        )
        == provenance
    )
    monkeypatch.setattr(
        correctness_script,
        "full_model_native_source_sha256",
        lambda _root: _hash("changed-public-header"),
    )
    with pytest.raises(RuntimeError, match="stage provenance is stale"):
        correctness_script._verify_stage(
            stage_dir, phase5_path, "/data/local/tmp/turboquant-phase2"
        )


def test_windows_adb_uses_mnt_bridge_for_ext4_input_and_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    artifact = tmp_path / "ext4-artifact"
    artifact.mkdir()
    source = artifact / "teacher_input_ids.i32"
    np.arange(24, dtype="<i4").tofile(source)
    descriptor = file_descriptor(source, artifact, dtype="INT32_LE", shape=[24])
    bridge = tmp_path / "mnt-c-bridge"
    adb = Path("/fake/adb.exe")
    calls: list[tuple[str, ...]] = []
    windows_paths: list[Path] = []

    def fake_windows_path(path: Path) -> str:
        windows_paths.append(path)
        assert path.resolve().is_relative_to(bridge.resolve())
        return "C:/tq-phase6-bridge/" + path.name

    def fake_adb(_adb: Path, *arguments: str, capture: bool = False):
        del capture
        calls.append(arguments)
        if arguments[0] == "shell" and arguments[1].startswith("sha256sum "):
            return SimpleNamespace(
                stdout=f"{descriptor['sha256']}  /data/local/tmp/tq/phase6_input_ids.i32\n"
            )
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(correctness_script, "_windows_path", fake_windows_path)
    monkeypatch.setattr(correctness_script, "_adb", fake_adb)
    remote_name = correctness_script._push_evaluation_input(
        adb,
        artifact,
        descriptor,
        "/data/local/tmp/tq",
        bridge,
    )
    assert remote_name == "phase6_input_ids.i32"
    assert (bridge / remote_name).read_bytes() == source.read_bytes()
    assert any(call[:2] == ("push", "C:/tq-phase6-bridge/phase6_input_ids.i32") for call in calls)

    pulled = bridge / "device" / "fp16_teacher" / "outputs"
    correctness_script._pull(adb, "/data/local/tmp/tq/phase6/fp16_teacher", pulled, directory=True)
    assert windows_paths[-1] == pulled
    assert calls[-1] == (
        "pull",
        "/data/local/tmp/tq/phase6/fp16_teacher/.",
        "C:/tq-phase6-bridge/outputs",
    )


def test_remote_resume_removes_stale_reference_before_hash_verified_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    expected_hash = _hash("runner")
    files = {"phase2_full_model": expected_hash}
    inventories = iter(
        (
            {"phase2_full_model", "reference/stale_logits.f32"},
            {"phase2_full_model"},
            {"phase2_full_model"},
        )
    )
    commands: list[tuple[str, ...]] = []
    pushed: list[set[str]] = []

    monkeypatch.setattr(
        correctness_script,
        "_remote_inventory",
        lambda _adb, _remote_dir: next(inventories),
    )
    monkeypatch.setattr(
        correctness_script,
        "_remote_hashes",
        lambda _adb, _remote_dir, paths: {path: expected_hash for path in paths},
    )
    monkeypatch.setattr(
        correctness_script,
        "_push_groups",
        lambda _adb, _stage, _remote, pending: pushed.append(set(pending)),
    )

    def fake_adb(_adb: Path, *arguments: str, capture: bool = False):
        del capture
        commands.append(arguments)
        if arguments[0] == "shell" and "sha256sum" in arguments[1]:
            return SimpleNamespace(stdout=f"{expected_hash}  ./phase2_full_model\n")
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(correctness_script, "_adb", fake_adb)
    correctness_script._deploy_stage(
        Path("/fake/adb.exe"),
        tmp_path,
        "/data/local/tmp/tq",
        files,
        resume=True,
    )
    cleanup = [command for command in commands if command[0] == "shell" and "rm -f" in command[1]]
    assert len(cleanup) == 1
    assert "reference/stale_logits.f32" in cleanup[0][1]
    assert pushed == [set()]


def test_remote_cleanup_chunks_large_file_sets_for_windows_adb(
    monkeypatch: pytest.MonkeyPatch,
):
    commands: list[str] = []

    def fake_adb(_adb: Path, *arguments: str, capture: bool = False):
        del capture
        assert arguments[0] == "shell"
        commands.append(arguments[1])
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(correctness_script, "_adb", fake_adb)
    paths = {
        f"phase6/case/decode_000_layer_{index:03d}_hidden.f32"
        for index in range(500)
    }
    correctness_script._remove_remote_files(
        Path("/fake/adb.exe"), "/data/local/tmp/tq", paths
    )

    assert len(commands) > 1
    assert all(len(command) <= 8192 for command in commands)
    removed = {
        token.removeprefix("./")
        for command in commands
        for token in command.split()[5:]
    }
    assert removed == paths
