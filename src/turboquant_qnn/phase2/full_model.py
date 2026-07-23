"""Pure Phase-5 contracts for a complete Qwen3-1.7B S26 deployment.

The heavyweight exporter and QAIRT orchestration live in
``scripts/phase2_full_model.py``.  This module deliberately contains only
deterministic manifest, graph, cache, plan, provenance, and device-log logic so
the fail-closed parts of the deployment can be unit tested without a model,
QAIRT installation, or phone.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping, Sequence

import numpy as np

from .device_kv import (
    QNN_DATATYPE_UFIXED_POINT_16,
    DeviceKVLayout,
    inspect_device_kv_cache,
)


FULL_MODEL_SCHEMA = 2
PLAN_SCHEMA = 1
BUILD_RECEIPT_SCHEMA = 2
CONTEXT_RECEIPT_SCHEMA = 2
STAGE_PROVENANCE_SCHEMA = 1

DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
DEFAULT_DATASET = "Salesforce/wikitext"
DEFAULT_DATASET_CONFIG = "wikitext-2-raw-v1"
DEFAULT_DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DEFAULT_PREFILL_TOKENS = 16
DEFAULT_DECODE_STEPS = 2
DEFAULT_MAX_CACHE_TOKENS = 4096
EXPECTED_NUM_LAYERS = 28
LAYERS_PER_CONTEXT = 4
FULL_MODEL_SCOPE = "qwen3_1_7b_full_model_s26_phase5"
FULL_MODEL_KV_ATTENTION_ABI = "tq_custom_op_current_packed_v1"
FULL_MODEL_KV_READ_CONTRACT = "current_packed"
FULL_MODEL_NATIVE_SOURCE_FILES = (
    "device/phase2_full_model.cpp",
    "device/turboquant_custom_op_api.h",
)

PINNED_MODEL_CONTRACT = {
    "id": DEFAULT_MODEL,
    "revision": DEFAULT_MODEL_REVISION,
    "source_dtype": "BFLOAT16",
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_hidden_layers": EXPECTED_NUM_LAYERS,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1_000_000.0,
    "tie_word_embeddings": True,
}

LINEAR_NAMES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
GRAPH_SHAPES = ("prefill", "decode")
QNN_DATATYPE_SFIXED_POINT_8 = 0x0308
QNN_DATATYPE_FLOAT_32 = 0x0232

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_REMOTE_DIR_RE = re.compile(r"/data/local/tmp/[A-Za-z0-9._-]+\Z")
_HTP_RE = re.compile(
    r"^HTP_GRAPH step=(\S+) layer=(\d+|lm_head) op=([A-Za-z0-9_]+) "
    r"graph=([A-Za-z_][A-Za-z0-9_]*) pid=(\d+)$"
)
_KV_RE = re.compile(
    r"^KV_LAYER_COMMIT step=(\S+) layer=(\d+) before=(\d+) after=(\d+) pid=(\d+)$"
)
_CONTEXT_RE = re.compile(r"^QNN_CONTEXT_READY shard=(\d+) graphs=(\d+) pid=(\d+)$")
_CONTEXT_CONFIG_RE = re.compile(
    r"^QNN_CONTEXT_CONFIG shard=(\d+) persistent_binary=1 "
    r"memory_limit_hint_mb=512 pid=(\d+)$"
)
_LOGITS_RE = re.compile(
    r"^FULL_MODEL_LOGITS step=(\S+) rows=(\d+) vocab=(\d+) finite=([01]) "
    r"path=(\S+) pid=(\d+)$"
)


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def full_model_kv_attention_contract() -> dict[str, object]:
    """Return the immutable Phase-5 append/read semantic contract.

    This identity is deliberately separate from ``device_kv_interface.abi_id``:
    the latter describes physical cache geometry, while this contract describes
    when the current K/V block is packed and which operands attention may read.
    """

    return {
        "abi": FULL_MODEL_KV_ATTENTION_ABI,
        "kv_read_contract": FULL_MODEL_KV_READ_CONTRACT,
        "operation_order": ["TQ_KV_APPEND", "TQ_DECODE_ATTENTION"],
        "current_kv_representation": "PACKED_CACHE",
        "attention_kv_sources": ["APPLICATION_MANAGED_KV_CACHE"],
        "separate_exact_current_operand": False,
    }


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def full_model_native_source_hashes(repo_root: str | Path) -> dict[str, str]:
    """Hash the canonical native inputs used to build the full-model runner."""

    root = Path(repo_root)
    return {
        relative: sha256_file(root / relative)
        for relative in FULL_MODEL_NATIVE_SOURCE_FILES
    }


def full_model_native_source_sha256(repo_root: str | Path) -> str:
    """Return one stable identity for the complete full-model native source set."""

    return sha256_bytes(canonical_json(full_model_native_source_hashes(repo_root)))


def verify_file_descriptor(
    artifact_dir: str | Path,
    descriptor: Mapping[str, object],
    *,
    label: str,
) -> Path:
    """Fail closed when an exported payload differs from its manifest descriptor."""

    root = Path(artifact_dir).resolve()
    relative = Path(str(descriptor.get("path", "")))
    if not relative.as_posix() or relative.is_absolute():
        raise ValueError(f"{label} path must be relative to the artifact directory")
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{label} path escapes the artifact directory") from error
    if not path.is_file():
        raise FileNotFoundError(f"{label} payload is missing: {path}")
    expected_bytes = int(descriptor.get("bytes", -1))
    if expected_bytes < 0 or path.stat().st_size != expected_bytes:
        raise RuntimeError(
            f"{label} byte size is stale: expected={expected_bytes}, "
            f"actual={path.stat().st_size}"
        )
    expected_sha256 = checked_sha256(descriptor.get("sha256"), field=f"{label}.sha256")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(f"{label} SHA-256 is stale: {path}")
    return path


def validate_stage_source_files(
    artifact_dir: str | Path, manifest: Mapping[str, object]
) -> tuple[Path, tuple[Path, ...]]:
    """Validate every host-exported byte that is allowed into the device stage."""

    root = Path(artifact_dir).resolve()
    evaluation = manifest.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ValueError("evaluation descriptor is missing")
    input_relative = Path(str(evaluation.get("input_ids", "")))
    if not input_relative.as_posix() or input_relative.is_absolute():
        raise ValueError("evaluation input_ids path must be artifact-relative")
    input_path = (root / input_relative).resolve()
    try:
        input_path.relative_to(root)
    except ValueError as error:
        raise ValueError("evaluation input_ids path escapes the artifact directory") from error
    if not input_path.is_file():
        raise FileNotFoundError(f"evaluation input_ids payload is missing: {input_path}")
    expected_input_sha = checked_sha256(
        evaluation.get("input_ids_sha256"), field="evaluation.input_ids_sha256"
    )
    if sha256_file(input_path) != expected_input_sha:
        raise RuntimeError("evaluation input_ids SHA-256 is stale")

    cpu_static = manifest.get("cpu_static")
    if not isinstance(cpu_static, Mapping):
        raise ValueError("cpu_static descriptors are missing")
    paths = [
        verify_file_descriptor(root, cpu_static.get("embedding", {}), label="cpu_static.embedding"),
        verify_file_descriptor(root, cpu_static.get("final_norm", {}), label="cpu_static.final_norm"),
    ]
    layers = cpu_static.get("layers")
    expected_layers = int(manifest["model"]["num_hidden_layers"])
    if not isinstance(layers, list) or len(layers) != expected_layers:
        raise ValueError("cpu_static layer descriptor count differs from the model")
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
    for layer_index, layer in enumerate(layers):
        if not isinstance(layer, Mapping) or int(layer.get("index", -1)) != layer_index:
            raise ValueError(f"cpu_static layer {layer_index} descriptor is out of order")
        for name in static_names:
            paths.append(
                verify_file_descriptor(
                    root,
                    layer.get(name, {}),
                    label=f"cpu_static.layers[{layer_index}].{name}",
                )
            )
    if len(set(paths)) != len(paths):
        raise ValueError("cpu_static descriptors contain duplicate payload paths")
    return input_path, tuple(paths)


def checked_sha256(value: object, *, field: str) -> str:
    text = str(value)
    if _SHA256_RE.fullmatch(text) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256")
    return text


def validate_remote_dir(value: str) -> str:
    child = value.rpartition("/")[2]
    if _REMOTE_DIR_RE.fullmatch(value) is None or child in {".", ".."}:
        raise ValueError(
            "remote-dir must be exactly one safe child of /data/local/tmp "
            "using [A-Za-z0-9._-], and that child cannot be . or .."
        )
    return value


def parse_remote_file_hashes(output: str) -> dict[str, str]:
    """Parse canonical Android ``sha256sum`` output, including partial inventories."""

    actual: dict[str, str] = {}
    for line in output.splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})\s+\*?(\S+)", line.strip())
        if match is None:
            raise RuntimeError(f"invalid device sha256sum output: {line!r}")
        path = match.group(2)
        if path.startswith("./"):
            path = path[2:]
        if path in actual:
            raise RuntimeError(f"duplicate device SHA-256 record: {path}")
        actual[path] = match.group(1)
    return actual


def parse_remote_file_inventory(output: str) -> set[str]:
    """Parse a NUL-delimited ``find -print0`` inventory without path ambiguity."""

    if not output:
        return set()
    if not output.endswith("\0"):
        raise RuntimeError("remote file inventory is not NUL-terminated")
    result: set[str] = set()
    for record in output[:-1].split("\0"):
        if not record.startswith("./"):
            raise RuntimeError(f"remote file inventory path is not relative: {record!r}")
        path = record[2:]
        candidate = PurePosixPath(path)
        if not path or candidate.is_absolute() or ".." in candidate.parts or path in result:
            raise RuntimeError(f"invalid/duplicate remote stage path: {record!r}")
        result.add(path)
    return result


def verify_remote_file_hashes(expected: Mapping[str, str], output: str) -> None:
    """Validate Android ``sha256sum`` output against the staged provenance."""

    actual = parse_remote_file_hashes(output)
    canonical_expected = {
        str(path): checked_sha256(digest, field=f"stage.files[{path}]")
        for path, digest in expected.items()
    }
    if actual != canonical_expected:
        missing = sorted(set(canonical_expected) - set(actual))
        extra = sorted(set(actual) - set(canonical_expected))
        changed = sorted(
            path
            for path in set(actual) & set(canonical_expected)
            if actual[path] != canonical_expected[path]
        )
        raise RuntimeError(
            f"device staged bytes differ: missing={missing}, extra={extra}, changed={changed}"
        )


def decoder_graph_key(shape: str, layer: int, op: str) -> str:
    if shape not in GRAPH_SHAPES:
        raise ValueError(f"unsupported graph shape: {shape}")
    if layer < 0:
        raise ValueError("layer must be non-negative")
    if op not in LINEAR_NAMES:
        raise ValueError(f"unsupported decoder linear: {op}")
    return f"{shape}/layers/{layer:03d}/{op}"


def lm_head_graph_key(shape: str) -> str:
    if shape not in GRAPH_SHAPES:
        raise ValueError(f"unsupported graph shape: {shape}")
    return f"{shape}/lm_head"


def graph_base_name(shape: str, *, layer: int | None = None, op: str = "lm_head") -> str:
    if shape not in GRAPH_SHAPES:
        raise ValueError(f"unsupported graph shape: {shape}")
    if layer is None:
        if op != "lm_head":
            raise ValueError("only lm_head has no decoder layer")
        return f"tq_{shape}_lm_head"
    if op not in LINEAR_NAMES:
        raise ValueError(f"unsupported decoder linear: {op}")
    return f"tq_{shape}_l{layer:03d}_{op}"


def context_shards(num_layers: int = EXPECTED_NUM_LAYERS) -> list[dict[str, object]]:
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    shards: list[dict[str, object]] = []
    for start in range(0, num_layers, LAYERS_PER_CONTEXT):
        stop = min(start + LAYERS_PER_CONTEXT, num_layers)
        index = len(shards)
        keys = [
            decoder_graph_key(shape, layer, op)
            for shape in GRAPH_SHAPES
            for layer in range(start, stop)
            for op in LINEAR_NAMES
        ]
        shards.append(
            {
                "index": index,
                "kind": "decoder",
                "layers": list(range(start, stop)),
                "graph_keys": keys,
                "binary": f"contexts/decoder_{index:02d}.SM8850.bin",
            }
        )
    index = len(shards)
    shards.append(
        {
            "index": index,
            "kind": "lm_head",
            "layers": [],
            "graph_keys": [lm_head_graph_key(shape) for shape in GRAPH_SHAPES],
            "binary": "contexts/lm_head.SM8850.bin",
        }
    )
    return shards


def linear_dimensions(model: Mapping[str, object], op: str) -> tuple[int, int]:
    hidden = int(model["hidden_size"])
    intermediate = int(model["intermediate_size"])
    q_width = int(model["num_attention_heads"]) * int(model["head_dim"])
    kv_width = int(model["num_key_value_heads"]) * int(model["head_dim"])
    dimensions = {
        "q_proj": (hidden, q_width),
        "k_proj": (hidden, kv_width),
        "v_proj": (hidden, kv_width),
        "o_proj": (q_width, hidden),
        "gate_proj": (hidden, intermediate),
        "up_proj": (hidden, intermediate),
        "down_proj": (intermediate, hidden),
        "lm_head": (hidden, int(model["vocab_size"])),
    }
    try:
        return dimensions[op]
    except KeyError as error:
        raise ValueError(f"unsupported linear: {op}") from error


def expected_graphs(
    model: Mapping[str, object], *, prefill_tokens: int = DEFAULT_PREFILL_TOKENS
) -> dict[str, dict[str, object]]:
    num_layers = int(model["num_hidden_layers"])
    if num_layers != EXPECTED_NUM_LAYERS:
        raise ValueError(
            f"Phase 5 Qwen3-1.7B contract requires {EXPECTED_NUM_LAYERS} layers, got {num_layers}"
        )
    shards = context_shards(num_layers)
    shard_for_key = {
        key: int(shard["index"]) for shard in shards for key in shard["graph_keys"]
    }
    result: dict[str, dict[str, object]] = {}
    for shape in GRAPH_SHAPES:
        rows = prefill_tokens if shape == "prefill" else 1
        for layer in range(num_layers):
            for op in LINEAR_NAMES:
                key = decoder_graph_key(shape, layer, op)
                in_features, out_features = linear_dimensions(model, op)
                base = graph_base_name(shape, layer=layer, op=op)
                result[key] = {
                    "key": key,
                    "kind": "decoder",
                    "shape": shape,
                    "rows": rows,
                    "layer": layer,
                    "op": op,
                    "graph_name": base,
                    # An explicit ONNX --graph-name survives W8A16 quantization.
                    # The legacy default graph alone is renamed ``linear_float``.
                    "context_graph_name": base,
                    "context_index": shard_for_key[key],
                    "input_dimensions": [rows, in_features],
                    "output_dimensions": [rows, out_features],
                }
        key = lm_head_graph_key(shape)
        in_features, out_features = linear_dimensions(model, "lm_head")
        base = graph_base_name(shape)
        result[key] = {
            "key": key,
            "kind": "lm_head",
            "shape": shape,
            "rows": rows,
            "layer": None,
            "op": "lm_head",
            "graph_name": base,
            "context_graph_name": base,
            "context_index": shard_for_key[key],
            "input_dimensions": [rows, in_features],
            "output_dimensions": [rows, out_features],
        }
    return result


def validate_graph_coverage(manifest: Mapping[str, object]) -> None:
    model = manifest.get("model")
    schedule = manifest.get("schedule")
    graphs = manifest.get("graphs")
    if not isinstance(model, Mapping) or not isinstance(schedule, Mapping):
        raise ValueError("manifest model/schedule is missing")
    if not isinstance(graphs, Mapping):
        raise ValueError("manifest graphs is missing")
    expected = expected_graphs(model, prefill_tokens=int(schedule["prefill_tokens"]))
    if set(graphs) != set(expected):
        missing = sorted(set(expected) - set(graphs))
        extra = sorted(set(graphs) - set(expected))
        raise ValueError(f"full-model graph coverage differs: missing={missing}, extra={extra}")
    names: list[str] = []
    for key, contract in expected.items():
        graph = graphs[key]
        for field in (
            "shape",
            "rows",
            "layer",
            "op",
            "graph_name",
            "context_graph_name",
            "context_index",
            "input_dimensions",
            "output_dimensions",
        ):
            if graph.get(field) != contract[field]:
                raise ValueError(f"graph {key} {field} differs from the Phase-5 contract")
        names.append(str(graph["context_graph_name"]))
    if len(names) != len(set(names)):
        raise ValueError("QNN graph names are not globally unique")
    if len(graphs) != EXPECTED_NUM_LAYERS * len(LINEAR_NAMES) * 2 + 2:
        raise ValueError("Phase-5 manifest must contain exactly 394 graphs")


def geometry_kv_interface(
    model: Mapping[str, object], *, max_tokens: int = DEFAULT_MAX_CACHE_TOKENS
) -> dict[str, object]:
    layout = DeviceKVLayout(
        num_layers=int(model["num_hidden_layers"]),
        num_kv_heads=int(model["num_key_value_heads"]),
        head_dim=int(model["head_dim"]),
        max_tokens=max_tokens,
        batch_size=1,
    )
    # Newer DeviceKVLayout accepts None.  Keeping the small fallback makes the
    # full-model contract usable while upgrading an older Phase-4 artifact.
    try:
        descriptor = layout.to_manifest(layer_index=None)
    except (TypeError, ValueError):
        descriptor = layout.to_manifest(layer_index=0)
        descriptor.pop("active_layer", None)
    descriptor.pop("active_layer", None)
    projection = descriptor["projection"]
    projection.update(
        {
            "transport": "QnnGraph_execute raw client buffer",
            "qnn_client_buffer_alignment_bytes": 64,
            "bridge_dtype": "QNN_DATATYPE_FLOAT_32",
            "bridge_dtype_value": QNN_DATATYPE_FLOAT_32,
            "bridge_element_bytes": 4,
        }
    )
    projection.pop("transport_file_alignment_bytes", None)
    projection.pop("qnn_client_buffer_alignment", None)
    descriptor["scope"] = "all_decoder_layers_geometry"
    descriptor["abi_id"] = sha256_bytes(canonical_json(descriptor))
    return descriptor


def _provenance_hashes(provenance: Mapping[str, object], *, label: str) -> tuple[set[str], set[str]]:
    if provenance.get("dataset") != DEFAULT_DATASET:
        raise ValueError(f"{label} dataset is not the pinned WikiText dataset")
    if provenance.get("config") != DEFAULT_DATASET_CONFIG:
        raise ValueError(f"{label} dataset config differs")
    if provenance.get("revision") != DEFAULT_DATASET_REVISION:
        raise ValueError(f"{label} dataset revision differs")
    arrow_files = provenance.get("arrow_files")
    samples = provenance.get("samples")
    if not isinstance(arrow_files, list) or not arrow_files:
        raise ValueError(f"{label} Arrow provenance is missing")
    for index, item in enumerate(arrow_files):
        if not isinstance(item, Mapping):
            raise ValueError(f"{label} Arrow record {index} is invalid")
        checked_sha256(item.get("sha256"), field=f"{label}.arrow_files[{index}].sha256")
        if int(item.get("bytes", 0)) <= 0:
            raise ValueError(f"{label} Arrow record {index} has no byte size")
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"{label} sample provenance is missing")
    text_hashes: set[str] = set()
    token_hashes: set[str] = set()
    for index, item in enumerate(samples):
        if not isinstance(item, Mapping) or not item.get("indices"):
            raise ValueError(f"{label} sample {index} has no source indices")
        text_hashes.add(checked_sha256(item.get("text_sha256"), field=f"{label}.text_sha256"))
        token_hashes.add(checked_sha256(item.get("token_sha256"), field=f"{label}.token_sha256"))
        if int(item.get("token_count", 0)) <= 0:
            raise ValueError(f"{label} sample {index} has no tokens")
    if len(text_hashes) != len(samples) or len(token_hashes) != len(samples):
        raise ValueError(f"{label} contains duplicate calibration/evaluation samples")
    return text_hashes, token_hashes


def validate_dataset_provenance(manifest: Mapping[str, object]) -> None:
    calibration = manifest.get("calibration")
    evaluation = manifest.get("evaluation")
    if not isinstance(calibration, Mapping) or not isinstance(evaluation, Mapping):
        raise ValueError("calibration/evaluation provenance is missing")
    if calibration.get("split") == evaluation.get("split"):
        raise ValueError("calibration and evaluation must use different dataset splits")
    calibration_text, calibration_tokens = _provenance_hashes(
        calibration, label="calibration"
    )
    evaluation_text, evaluation_tokens = _provenance_hashes(evaluation, label="evaluation")
    if calibration_text & evaluation_text:
        raise ValueError("calibration/evaluation text SHA intersection is not empty")
    if calibration_tokens & evaluation_tokens:
        raise ValueError("calibration/evaluation token SHA intersection is not empty")


def validate_full_model_manifest(manifest: Mapping[str, object]) -> None:
    """Validate the immutable Phase-5 target, schedule, shards, and KV geometry."""

    if int(manifest.get("schema_version", -1)) != FULL_MODEL_SCHEMA:
        raise ValueError("unsupported full-model manifest schema")
    if manifest.get("scope") != FULL_MODEL_SCOPE:
        raise ValueError("manifest scope is not the Phase-5 Qwen3-1.7B deployment")
    if manifest.get("policy") != "tq4-lm-wht":
        raise ValueError("Phase-5 manifest requires tq4-lm-wht")
    if manifest.get("weight_quantization") != "W8A16_per_row":
        raise ValueError("Phase-5 manifest requires per-row W8A16")
    kv_attention_contract = full_model_kv_attention_contract()
    if manifest.get("kv_attention_contract") != kv_attention_contract:
        raise ValueError("Phase-5 KV attention semantic contract differs")
    model = manifest.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("manifest model contract is missing")
    for field, expected in PINNED_MODEL_CONTRACT.items():
        if model.get(field) != expected:
            raise ValueError(
                f"pinned Qwen3-1.7B model field {field} differs: "
                f"expected={expected!r}, actual={model.get(field)!r}"
            )
    schedule = manifest.get("schedule")
    expected_schedule = {
        "batch_size": 1,
        "prefill_tokens": DEFAULT_PREFILL_TOKENS,
        "decode_steps": DEFAULT_DECODE_STEPS,
    }
    if not isinstance(schedule, Mapping) or any(
        schedule.get(field) != value for field, value in expected_schedule.items()
    ):
        raise ValueError(f"Phase-5 schedule must be exactly {expected_schedule}")

    validate_dataset_provenance(manifest)
    if manifest["calibration"].get("split") != "train":
        raise ValueError("Phase-5 calibration split must be train")
    if manifest["calibration"].get("kv_attention_contract") != kv_attention_contract:
        raise ValueError("Phase-5 calibration KV attention contract differs")
    if manifest["evaluation"].get("split") != "test":
        raise ValueError("Phase-5 evaluation split must be test")
    validate_graph_coverage(manifest)

    weights = manifest.get("weights")
    if not isinstance(weights, Mapping):
        raise ValueError("full-model weight inventory is missing")
    expected_weight_keys = {
        f"layers/{layer:03d}/{op}"
        for layer in range(EXPECTED_NUM_LAYERS)
        for op in LINEAR_NAMES
    }
    expected_weight_keys.add("lm_head")
    if set(weights) != expected_weight_keys:
        raise ValueError("full-model weight key coverage differs")
    cpu_static = manifest.get("cpu_static")
    if not isinstance(cpu_static, Mapping):
        raise ValueError("CPU static tensor inventory is missing")
    embedding = cpu_static.get("embedding")
    if not isinstance(embedding, Mapping):
        raise ValueError("BF16 embedding descriptor is missing")
    calibration_sample_count = len(manifest["calibration"]["samples"])
    for weight_key in sorted(expected_weight_keys):
        descriptor = weights[weight_key]
        if not isinstance(descriptor, Mapping):
            raise ValueError(f"weight {weight_key} descriptor is invalid")
        if weight_key == "lm_head":
            expected_path = "static/embedding.bf16"
            expected_shape = [int(model["vocab_size"]), int(model["hidden_size"])]
            expected_layer = None
            expected_op = "lm_head"
        else:
            _, layer_text, op = weight_key.split("/")
            expected_layer = int(layer_text)
            expected_op = op
            in_features, out_features = linear_dimensions(model, op)
            expected_path = f"weights/layers/{expected_layer:03d}/{op}.bf16"
            expected_shape = [out_features, in_features]
        if (
            descriptor.get("path") != expected_path
            or descriptor.get("dtype") != "BFLOAT16_LE"
            or descriptor.get("shape") != expected_shape
            or int(descriptor.get("bytes", -1)) != math.prod(expected_shape) * 2
            or descriptor.get("bias", "not-null") is not None
            or descriptor.get("op") != expected_op
        ):
            raise ValueError(f"weight {weight_key} descriptor differs from the canonical BF16 source")
        checked_sha256(descriptor.get("sha256"), field=f"weights[{weight_key}].sha256")
        if expected_layer is not None and int(descriptor.get("layer", -1)) != expected_layer:
            raise ValueError(f"weight {weight_key} layer binding differs")
    lm_weight = weights["lm_head"]
    for field in ("path", "dtype", "shape", "bytes", "sha256"):
        if lm_weight.get(field) != embedding.get(field):
            raise ValueError("tied LM-head weight differs from the BF16 embedding")
    if (
        lm_weight.get("tied_to_embedding") is not True
        or lm_weight.get("shared_sha256") != embedding.get("sha256")
    ):
        raise ValueError("LM-head tied-weight provenance is missing")

    graphs = manifest["graphs"]
    for key, graph in graphs.items():
        expected_weight_key = (
            "lm_head"
            if graph["kind"] == "lm_head"
            else f"layers/{int(graph['layer']):03d}/{graph['op']}"
        )
        canonical_stem = key.replace("/", "__")
        calibration = graph.get("calibration")
        expected_samples = calibration_sample_count * (
            1 if graph["shape"] == "prefill" else DEFAULT_DECODE_STEPS
        )
        if (
            graph.get("key") != key
            or graph.get("weight_key") != expected_weight_key
            or graph.get("weight") != weights[expected_weight_key]
            or graph.get("dlc") != f"dlc/{canonical_stem}.dlc"
            or graph.get("build_receipt") != f"receipts/build/{canonical_stem}.json"
        ):
            raise ValueError(f"graph {key} artifact/weight binding differs")
        if not isinstance(calibration, Mapping) or (
            calibration.get("path")
            != f"calibration/activations/{canonical_stem}.npy"
            or int(calibration.get("samples", -1)) != expected_samples
            or int(calibration.get("bytes", -1)) <= 0
        ):
            raise ValueError(f"graph {key} calibration binding differs")
        checked_sha256(
            calibration.get("sha256"), field=f"graphs[{key}].calibration.sha256"
        )

    shards = manifest.get("context_shards")
    expected_shards = context_shards(EXPECTED_NUM_LAYERS)
    if not isinstance(shards, list) or len(shards) != len(expected_shards):
        raise ValueError("Phase-5 manifest must contain exactly eight context shards")
    shard_fields = ("index", "kind", "layers", "graph_keys", "binary")
    for index, (actual, expected) in enumerate(zip(shards, expected_shards)):
        if not isinstance(actual, Mapping) or any(
            actual.get(field) != expected[field] for field in shard_fields
        ):
            raise ValueError(f"context shard {index} membership/order differs")

    kv = manifest.get("device_kv_interface")
    if not isinstance(kv, Mapping):
        raise ValueError("Phase-5 device KV interface is missing")
    max_tokens = int(kv.get("max_tokens", 0))
    if max_tokens < DEFAULT_PREFILL_TOKENS + DEFAULT_DECODE_STEPS:
        raise ValueError("device KV capacity cannot hold the Phase-5 schedule")
    expected_kv = geometry_kv_interface(model, max_tokens=max_tokens)
    if dict(kv) != expected_kv:
        raise ValueError("device KV interface differs from the 28-layer geometry contract")


def make_build_receipt_inputs(
    *,
    graph: Mapping[str, object],
    weight_sha256: str,
    calibration_sha256: str,
    builder_sha256: str,
    sdk: Mapping[str, object],
    options: Mapping[str, object],
) -> dict[str, object]:
    return {
        "schema_version": BUILD_RECEIPT_SCHEMA,
        "kv_attention_contract": full_model_kv_attention_contract(),
        "graph_key": graph["key"],
        "graph_name": graph["graph_name"],
        "rows": int(graph["rows"]),
        "input_dimensions": list(graph["input_dimensions"]),
        "output_dimensions": list(graph["output_dimensions"]),
        "weight_sha256": checked_sha256(weight_sha256, field="weight_sha256"),
        "calibration_sha256": checked_sha256(
            calibration_sha256, field="calibration_sha256"
        ),
        "builder_sha256": checked_sha256(builder_sha256, field="builder_sha256"),
        "sdk": dict(sdk),
        "options": dict(options),
    }


def build_receipt_id(inputs: Mapping[str, object]) -> str:
    return sha256_bytes(canonical_json(inputs))


def validate_qnn_dlc_contract(
    tensors: Mapping[str, Mapping[str, object]], graph: Mapping[str, object]
) -> dict[str, object]:
    inputs = [(name, value) for name, value in tensors.items() if int(value.get("type", -1)) == 0]
    outputs = [(name, value) for name, value in tensors.items() if int(value.get("type", -1)) == 1]
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("linear DLC must have one APP_WRITE input and one APP_READ output")

    def app_tensor(direction: str, item, dimensions: Sequence[int]) -> dict[str, object]:
        name, tensor = item
        if name != ("x" if direction == "input" else "y"):
            raise ValueError(f"DLC {direction} tensor has unexpected name {name!r}")
        if int(tensor.get("data_type", -1)) != QNN_DATATYPE_UFIXED_POINT_16:
            raise ValueError(f"DLC {direction} is not native uFxp16")
        if int(tensor.get("unquantized_data_type", -1)) != QNN_DATATYPE_FLOAT_32:
            raise ValueError(f"DLC {direction} does not expose float32 real values")
        if [int(v) for v in tensor.get("dims", [])] != [int(v) for v in dimensions]:
            raise ValueError(f"DLC {direction} dimensions differ")
        scale_offset = tensor.get("quant_params", {}).get("scale_offset")
        if not isinstance(scale_offset, Mapping):
            raise ValueError(f"DLC {direction} scale/offset is missing")
        if int(scale_offset.get("bitwidth", -1)) != 16:
            raise ValueError(f"DLC {direction} activation is not A16")
        scale = float(scale_offset.get("scale", float("nan")))
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"DLC {direction} scale is invalid")
        return {
            "name": name,
            "dtype": QNN_DATATYPE_UFIXED_POINT_16,
            "dimensions": [int(v) for v in dimensions],
            "scale": scale,
            "offset": int(scale_offset["offset"]),
        }

    input_meta = app_tensor("input", inputs[0], graph["input_dimensions"])
    output_meta = app_tensor("output", outputs[0], graph["output_dimensions"])
    expected_weight_dims = [
        int(graph["output_dimensions"][1]),
        int(graph["input_dimensions"][1]),
    ]
    candidates = [
        (name, tensor)
        for name, tensor in tensors.items()
        if int(tensor.get("type", -1)) == 4
        and [int(v) for v in tensor.get("dims", [])] == expected_weight_dims
    ]
    if len(candidates) != 1:
        raise ValueError("DLC does not contain exactly one expected static linear weight")
    weight_name, weight = candidates[0]
    if int(weight.get("data_type", -1)) != QNN_DATATYPE_SFIXED_POINT_8:
        raise ValueError("DLC static weight is not signed fixed-point 8-bit")
    axis = weight.get("quant_params", {}).get("axis_scale_offset")
    if not isinstance(axis, Mapping) or int(axis.get("axis", -1)) != 0:
        raise ValueError("DLC weight is not per-row encoded on axis 0")
    scales = axis.get("scale_offsets")
    if not isinstance(scales, list) or len(scales) != expected_weight_dims[0]:
        raise ValueError("DLC weight scale count does not equal the output rows")
    canonical_scales = []
    for index, value in enumerate(scales):
        if (
            int(value.get("bitwidth", -1)) != 8
            or not bool(value.get("is_symmetric", False))
            or int(value.get("offset", 1)) != 0
        ):
            raise ValueError(f"DLC weight row {index} is not symmetric W8 offset-0")
        scale = float(value.get("scale", float("nan")))
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"DLC weight row {index} has an invalid scale")
        canonical_scales.append(scale)
    return {
        "input": input_meta,
        "output": output_meta,
        "weight": {
            "name": weight_name,
            "dtype": QNN_DATATYPE_SFIXED_POINT_8,
            "dimensions": expected_weight_dims,
            "axis": 0,
            "scale_count": len(canonical_scales),
            "scale_sha256": sha256_bytes(np.asarray(canonical_scales, dtype="<f8").tobytes()),
            "symmetric": True,
            "offset": 0,
        },
    }


def validate_context_inventory(
    inventory: Mapping[str, object],
    shard: Mapping[str, object],
    graphs: Mapping[str, Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    info = inventory.get("info")
    if not isinstance(info, Mapping):
        raise ValueError("context inventory has no info object")
    records = info.get("graphs")
    if not isinstance(records, list):
        raise ValueError("context inventory has no graph list")
    by_name: dict[str, Mapping[str, object]] = {}
    for record in records:
        graph_info = record.get("info", {})
        name = graph_info.get("graphName")
        if not isinstance(name, str) or name in by_name:
            raise ValueError("context inventory has an invalid/duplicate graph name")
        by_name[name] = graph_info
    expected_keys = list(shard["graph_keys"])
    expected_names = {str(graphs[key]["context_graph_name"]) for key in expected_keys}
    if set(by_name) != expected_names or int(info.get("numGraphs", -1)) != len(expected_names):
        raise ValueError("context inventory graph set differs from its shard contract")
    summary: dict[str, dict[str, object]] = {}
    for key in expected_keys:
        graph = graphs[key]
        record = by_name[str(graph["context_graph_name"])]
        qnn = graph.get("qnn")
        if not isinstance(qnn, Mapping):
            raise ValueError(f"graph {key} has no inspected DLC contract")
        graph_inputs = record.get("graphInputs")
        graph_outputs = record.get("graphOutputs")
        if not isinstance(graph_inputs, list) or len(graph_inputs) != 1:
            raise ValueError(f"context graph {key} input inventory differs")
        if not isinstance(graph_outputs, list) or len(graph_outputs) != 1:
            raise ValueError(f"context graph {key} output inventory differs")
        directions = {}
        for direction, item, expected in (
            ("input", graph_inputs[0], qnn["input"]),
            ("output", graph_outputs[0], qnn["output"]),
        ):
            tensor = item.get("info", {})
            if tensor.get("name") != expected["name"]:
                raise ValueError(f"context graph {key} {direction} name differs")
            if tensor.get("dataType") != "QNN_DATATYPE_UFIXED_POINT_16":
                raise ValueError(f"context graph {key} {direction} is not uFxp16")
            if [int(v) for v in tensor.get("dimensions", [])] != expected["dimensions"]:
                raise ValueError(f"context graph {key} {direction} dimensions differ")
            scale_offset = tensor.get("quantizeParams", {}).get("scaleOffset", {})
            if not math.isclose(
                float(scale_offset.get("scale", float("nan"))),
                float(expected["scale"]),
                rel_tol=1e-6,
                abs_tol=0.0,
            ) or int(scale_offset.get("offset", 0x7FFFFFFF)) != int(expected["offset"]):
                raise ValueError(f"context graph {key} {direction} quantization differs")
            directions[direction] = dict(expected)
        summary[key] = {
            "name": graph["context_graph_name"],
            **directions,
        }
    return summary


def _plan_graph_prefix(graph: Mapping[str, object]) -> str:
    if graph["kind"] == "lm_head":
        return f"graph.{graph['shape']}.lm_head"
    return f"graph.{graph['shape']}.layer.{int(graph['layer']):03d}.{graph['op']}"


def build_device_plan(manifest: Mapping[str, object]) -> str:
    validate_full_model_manifest(manifest)
    model = manifest["model"]
    schedule = manifest["schedule"]
    kv = manifest["device_kv_interface"]
    static = manifest["cpu_static"]
    shards = manifest["context_shards"]
    graphs = manifest["graphs"]
    values: dict[str, object] = {
        "schema": PLAN_SCHEMA,
        "kv_attention.abi": manifest["kv_attention_contract"]["abi"],
        "model.hidden_size": model["hidden_size"],
        "model.intermediate_size": model["intermediate_size"],
        "model.num_layers": model["num_hidden_layers"],
        "model.num_query_heads": model["num_attention_heads"],
        "model.num_kv_heads": model["num_key_value_heads"],
        "model.head_dim": model["head_dim"],
        "model.vocab_size": model["vocab_size"],
        "model.rms_eps": model["rms_norm_eps"],
        "model.rope_theta": model["rope_theta"],
        "model.prefill_tokens": schedule["prefill_tokens"],
        "model.decode_steps": schedule["decode_steps"],
        "cache.max_tokens": kv["max_tokens"],
        "cache.abi_id": kv["abi_id"],
        "cache.path": "tq_cache.bin",
        "input_ids.path": manifest["evaluation"]["input_ids"],
        "input_ids.count": schedule["prefill_tokens"] + schedule["decode_steps"],
        "embedding.path": static["embedding"]["path"],
        "final_norm.path": static["final_norm"]["path"],
        "context.count": len(shards),
    }
    for shard in shards:
        values[f"context.{int(shard['index'])}.path"] = shard["binary"]
    for layer in static["layers"]:
        index = int(layer["index"])
        for name in (
            "input_norm",
            "post_norm",
            "q_norm",
            "k_norm",
            "key_signs_in",
            "key_signs_out",
            "value_signs_in",
            "value_signs_out",
            "codebook",
        ):
            values[f"layer.{index:03d}.{name}"] = layer[name]["path"]
    for key in sorted(graphs):
        graph = graphs[key]
        qnn = graph.get("qnn")
        if not isinstance(qnn, Mapping):
            raise ValueError(f"graph {key} has no QNN metadata; run build")
        prefix = _plan_graph_prefix(graph)
        values.update(
            {
                prefix + ".context": graph["context_index"],
                prefix + ".name": graph["context_graph_name"],
                prefix + ".input_name": qnn["input"]["name"],
                prefix + ".output_name": qnn["output"]["name"],
                prefix + ".input_dtype": qnn["input"]["dtype"],
                prefix + ".output_dtype": qnn["output"]["dtype"],
                prefix + ".input_scale": qnn["input"]["scale"],
                prefix + ".input_offset": qnn["input"]["offset"],
                prefix + ".output_scale": qnn["output"]["scale"],
                prefix + ".output_offset": qnn["output"]["offset"],
                prefix + ".input_dims": ",".join(str(v) for v in qnn["input"]["dimensions"]),
                prefix + ".output_dims": ",".join(str(v) for v in qnn["output"]["dimensions"]),
                prefix + ".input_rows": graph["input_dimensions"][0],
                prefix + ".input_features": graph["input_dimensions"][1],
                prefix + ".output_features": graph["output_dimensions"][1],
            }
        )
    return "".join(f"{key}={values[key]}\n" for key in sorted(values))


def parse_plan(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), 1):
        key, separator, value = line.partition("=")
        if not separator or not key or not value or key in result:
            raise ValueError(f"invalid plan line {number}: {line!r}")
        result[key] = value
    return result


def expected_execution(manifest: Mapping[str, object]) -> tuple[list[tuple], list[tuple]]:
    events = expected_event_stream(manifest)
    htp = [event[1:] for event in events if event[0] == "HTP"]
    kv = [event[1:] for event in events if event[0] == "KV"]
    return htp, kv


def expected_event_stream(manifest: Mapping[str, object]) -> list[tuple]:
    """Return the exact CPU-KV/HTP interleaving required by the native runner."""

    model = manifest["model"]
    schedule = manifest["schedule"]
    graphs = manifest["graphs"]
    steps = [("prefill", int(schedule["prefill_tokens"]))]
    steps.extend((f"decode_{index:03d}", 1) for index in range(int(schedule["decode_steps"])))
    events: list[tuple] = []
    prior = 0
    for step, rows in steps:
        shape = "prefill" if step == "prefill" else "decode"
        for layer in range(int(model["num_hidden_layers"])):
            for op in ("q_proj", "k_proj", "v_proj"):
                graph = graphs[decoder_graph_key(shape, layer, op)]
                events.append(
                    ("HTP", step, str(layer), op, graph["context_graph_name"])
                )
            events.append(("KV", step, layer, prior, prior + rows))
            for op in ("o_proj", "gate_proj", "up_proj", "down_proj"):
                graph = graphs[decoder_graph_key(shape, layer, op)]
                events.append(
                    ("HTP", step, str(layer), op, graph["context_graph_name"])
                )
        graph = graphs[lm_head_graph_key(shape)]
        events.append(
            ("HTP", step, "lm_head", "lm_head", graph["context_graph_name"])
        )
        prior += rows
    return events


def verify_device_log(manifest: Mapping[str, object], log: str) -> dict[str, object]:
    validate_full_model_manifest(manifest)
    if "HOST_" in log:
        raise RuntimeError("device log contains a forbidden HOST_ fallback marker")
    lines = log.splitlines()
    pid_lines = [line for line in lines if line.startswith("FULL_MODEL_PID pid=")]
    if len(pid_lines) != 1:
        raise RuntimeError("expected exactly one FULL_MODEL_PID marker")
    pid = int(pid_lines[0].partition("=")[2])
    switching_ready = (
        "QNN_CONTEXT_SWITCHING_READY persistent_binary=1 memory_limit_hint_mb=512 "
        f"pid={pid}"
    )
    if lines.count(switching_ready) != 1:
        raise RuntimeError("persistent context-switching capability marker is missing")
    config_matches = [
        match for line in lines if (match := _CONTEXT_CONFIG_RE.fullmatch(line))
    ]
    context_matches = [match for line in lines if (match := _CONTEXT_RE.fullmatch(line))]
    shards = manifest["context_shards"]
    expected_configs = [(int(shard["index"]), pid) for shard in shards]
    actual_configs = [
        (int(match.group(1)), int(match.group(2))) for match in config_matches
    ]
    if actual_configs != expected_configs:
        raise RuntimeError(f"persistent context config markers differ: {actual_configs}")
    expected_contexts = [
        (int(shard["index"]), len(shard["graph_keys"]), pid) for shard in shards
    ]
    actual_contexts = [tuple(int(match.group(i)) for i in range(1, 4)) for match in context_matches]
    if actual_contexts != expected_contexts:
        raise RuntimeError(f"context-ready markers differ: {actual_contexts}")
    all_ready = f"FULL_MODEL_CONTEXTS_READY count={len(shards)} graphs=394 pid={pid}"
    if lines.count(all_ready) != 1:
        raise RuntimeError("full context inventory was not ready exactly once")
    resident = [line for line in lines if line.startswith("FULL_MODEL_RESIDENT_READY ")]
    if len(resident) != 1 or f"pid={pid}" not in resident[0]:
        raise RuntimeError("resident context/weight marker is missing or uses another PID")
    first_htp = next((i for i, line in enumerate(lines) if line.startswith("HTP_GRAPH ")), None)
    if (
        first_htp is None
        or lines.index(switching_ready) >= first_htp
        or any(lines.index(match.group(0)) >= first_htp for match in config_matches)
        or lines.index(all_ready) >= first_htp
        or lines.index(resident[0]) >= first_htp
    ):
        raise RuntimeError("execution began before all contexts and weights were resident")

    htp_matches = [match for line in lines if (match := _HTP_RE.fullmatch(line))]
    actual_htp = [
        (match.group(1), match.group(2), match.group(3), match.group(4))
        for match in htp_matches
    ]
    expected_htp, expected_kv = expected_execution(manifest)
    if actual_htp != expected_htp:
        raise RuntimeError(
            "HTP graph execution order differs from the 28-layer plan; "
            "expected exactly 591 calls"
        )
    if len(actual_htp) != 591 or any(int(match.group(5)) != pid for match in htp_matches):
        raise RuntimeError("HTP execution did not contain exactly 591 calls in one PID")
    kv_matches = [match for line in lines if (match := _KV_RE.fullmatch(line))]
    actual_kv = [
        (match.group(1), int(match.group(2)), int(match.group(3)), int(match.group(4)))
        for match in kv_matches
    ]
    if actual_kv != expected_kv or any(int(match.group(5)) != pid for match in kv_matches):
        raise RuntimeError("28-layer KV transition order/state differs")
    actual_events = []
    for line in lines:
        htp_match = _HTP_RE.fullmatch(line)
        if htp_match:
            actual_events.append(
                (
                    "HTP",
                    htp_match.group(1),
                    htp_match.group(2),
                    htp_match.group(3),
                    htp_match.group(4),
                )
            )
            continue
        kv_match = _KV_RE.fullmatch(line)
        if kv_match:
            actual_events.append(
                (
                    "KV",
                    kv_match.group(1),
                    int(kv_match.group(2)),
                    int(kv_match.group(3)),
                    int(kv_match.group(4)),
                )
            )
    if actual_events != expected_event_stream(manifest):
        raise RuntimeError("HTP and CPU KV events are not interleaved in decoder execution order")

    logits_matches = [match for line in lines if (match := _LOGITS_RE.fullmatch(line))]
    expected_steps = [("prefill", int(manifest["schedule"]["prefill_tokens"]))]
    expected_steps.extend(
        (f"decode_{index:03d}", 1)
        for index in range(int(manifest["schedule"]["decode_steps"]))
    )
    actual_logits = [
        (match.group(1), int(match.group(2)), int(match.group(3)), int(match.group(4)))
        for match in logits_matches
    ]
    expected_logits = [
        (step, rows, int(manifest["model"]["vocab_size"]), 1) for step, rows in expected_steps
    ]
    if actual_logits != expected_logits or any(int(match.group(6)) != pid for match in logits_matches):
        raise RuntimeError("device logits markers differ in shape/finiteness/PID")
    if lines.count(f"FULL_MODEL_OK pid={pid}") != 1:
        raise RuntimeError("full model runner did not report success exactly once")
    return {
        "pid": pid,
        "contexts": len(context_matches),
        "persistent_context_configs": len(config_matches),
        "graphs_resident": 394,
        "htp_calls": len(htp_matches),
        "kv_commits": len(kv_matches),
        "logits_steps": [match.group(1) for match in logits_matches],
        "host_fallback": False,
    }


def verify_pulled_outputs(
    manifest: Mapping[str, object], output_dir: str | Path, cache_path: str | Path
) -> dict[str, object]:
    output_dir = Path(output_dir)
    vocab = int(manifest["model"]["vocab_size"])
    steps = [("prefill", int(manifest["schedule"]["prefill_tokens"]))]
    steps.extend(
        (f"decode_{index:03d}", 1)
        for index in range(int(manifest["schedule"]["decode_steps"]))
    )
    outputs = {}
    for step, rows in steps:
        path = output_dir / f"{step}_logits.f32"
        if not path.exists():
            raise FileNotFoundError(f"missing device logits: {path}")
        values = np.fromfile(path, dtype="<f4")
        expected = rows * vocab
        if values.size != expected or not np.isfinite(values).all():
            raise ValueError(
                f"{step} logits are invalid: count={values.size}, expected={expected}, "
                f"finite={bool(np.isfinite(values).all())}"
            )
        outputs[step] = {"elements": int(values.size), "bytes": path.stat().st_size, "finite": True}
    cache = inspect_device_kv_cache(cache_path, manifest["device_kv_interface"])
    expected_tokens = int(manifest["schedule"]["prefill_tokens"]) + int(
        manifest["schedule"]["decode_steps"]
    )
    if cache["sequence_lengths"] != [expected_tokens] * int(manifest["model"]["num_hidden_layers"]):
        raise ValueError("not every device KV layer reached the final sequence length")
    return {"outputs": outputs, "cache": cache}


def stage_file_hashes(stage_dir: str | Path) -> dict[str, str]:
    root = Path(stage_dir)
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "stage_provenance.json"
    }


def expected_stage_files() -> set[str]:
    files = {
        "phase2_full_model",
        "full_model.plan",
        "run_device.sh",
        "deploy_manifest.json",
        "input_ids.i32",
        "libQnnHtp.so",
        "libQnnHtpV81Stub.so",
        "libQnnHtpPrepare.so",
        "libQnnSystem.so",
        "libQnnHtpV81Skel.so",
        "static/embedding.bf16",
        "static/final_norm.f32",
        "contexts/lm_head.SM8850.bin",
    }
    files.update(f"contexts/decoder_{index:02d}.SM8850.bin" for index in range(7))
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
    files.update(
        f"static/layers/{layer:03d}/{name}.f32"
        for layer in range(EXPECTED_NUM_LAYERS)
        for name in static_names
    )
    return files


def assert_minimal_stage(paths: Iterable[str], *, require_complete: bool = False) -> None:
    actual = {str(value) for value in paths}
    allowed = expected_stage_files()
    unexpected = sorted(actual - allowed)
    if unexpected:
        raise ValueError(f"forbidden non-runtime artifact in Phase-5 stage: {unexpected}")
    if require_complete and actual != allowed:
        missing = sorted(allowed - actual)
        raise ValueError(f"Phase-5 stage is incomplete; missing={missing}")


@dataclass(frozen=True)
class StageProvenance:
    source_manifest_sha256: str
    runner_source_sha256: str
    plan_sha256: str
    remote_dir: str
    files: Mapping[str, str]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": STAGE_PROVENANCE_SCHEMA,
            "source_manifest_sha256": checked_sha256(
                self.source_manifest_sha256, field="source_manifest_sha256"
            ),
            "runner_source_sha256": checked_sha256(
                self.runner_source_sha256, field="runner_source_sha256"
            ),
            "plan_sha256": checked_sha256(self.plan_sha256, field="plan_sha256"),
            "remote_dir": self.remote_dir,
            "files": dict(sorted(self.files.items())),
        }
