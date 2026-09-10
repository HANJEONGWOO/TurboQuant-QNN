"""Pure contracts for supported Qwen3 S26 deployments.

The heavyweight exporter and QAIRT orchestration live in
``scripts/runtime/full_model.py``. This module deliberately contains only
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
from .execution_plans import DECODER_LAYER_PLANS, decoder_layer_graph_name

from .device_kv import (
    QNN_DATATYPE_UFIXED_POINT_16,
    DeviceKVLayout,
    inspect_device_kv_cache,
)


LEGACY_FULL_MODEL_SCHEMA = 3
STRUCTURED_A16_FULL_MODEL_SCHEMA = 4
FULL_MODEL_SCHEMA = 5
PLAN_SCHEMA = 1
BUILD_RECEIPT_SCHEMA = 3
CONTEXT_RECEIPT_SCHEMA = 3
STAGE_PROVENANCE_SCHEMA = 1

MODEL_QWEN3_1_7B = "Qwen/Qwen3-1.7B"
MODEL_QWEN3_1_7B_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
MODEL_QWEN3_4B = "Qwen/Qwen3-4B"
MODEL_QWEN3_4B_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
# Phase 2/3's representative baseline is 4B.  The 1.7B contract remains
# supported so its tagged artifacts can be rerun without editing code.
DEFAULT_MODEL = MODEL_QWEN3_4B
DEFAULT_MODEL_REVISION = MODEL_QWEN3_4B_REVISION
DEFAULT_DATASET = "Salesforce/wikitext"
DEFAULT_DATASET_CONFIG = "wikitext-2-raw-v1"
DEFAULT_DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DEFAULT_PREFILL_TOKENS = 16
DEFAULT_DECODE_STEPS = 2
DEFAULT_CALIBRATION_DECODE_STEPS = 8
DEFAULT_CALIBRATION_SAMPLES = 16
DEFAULT_MAX_CACHE_TOKENS = 4096
EXECUTION_PROFILE_PHASE2_DEFAULT = "phase2_default"
EXECUTION_PROFILE_CHUNK_PPL_128 = "chunk_ppl_128"
CHUNK_PPL_ROWS = 128
CHUNK_PPL_CHUNKS = 8
CHUNK_PPL_INPUT_TOKENS = CHUNK_PPL_ROWS * CHUNK_PPL_CHUNKS
CHUNK_PPL_TARGETS = CHUNK_PPL_INPUT_TOKENS - 1
CHUNK_PPL_DATASET_MAX_ROWS = 10_000
CHUNK_PPL_EVALUATION_TEXT_SHA256 = (
    "c5b5caea5bd655cb221545a484f2f0f59d35092a17a66840d7b9513d0b99687d"
)
CHUNK_PPL_TOKEN_IDS_SHA256 = (
    "ae46131c472fb934ac92ae915653e701d96b69bdae8d6ac298a012dbb292b00f"
)
# Backward-compatible no-argument geometry used by older 1.7B tests/callers.
# Production validation derives the layer count from the selected model.
EXPECTED_NUM_LAYERS = 28
LAYERS_PER_CONTEXT = 4
FULL_MODEL_SCOPE = "qwen3_1_7b_full_model_s26_phase5"
FULL_MODEL_KV_ATTENTION_ABI = "tq_custom_op_current_packed_v1"
FULL_MODEL_KV_READ_CONTRACT = "current_packed"
FULL_MODEL_ACTIVATION_TRANSPORT_ABI = "a16_per_row_absmax_v1"
FULL_MODEL_FP16_ACTIVATION_TRANSPORT_ABI = "fp16_ieee_direct_v1"
ACTIVATION_RANGE_GUARD = 2.0
CALIBRATION_POLICIES = ("fp16", "tq4-lm-wht")
FULL_MODEL_NATIVE_SOURCE_FILES = (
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
CHUNK_PPL_CALIBRATION_SOURCE_SCHEMA = 1
# These repository-owned sources determine the held-out activation samples
# used to create the retained M=128 A16 encodings.  In particular,
# ``runtime/attention.py`` is included so a causal-mask change cannot silently
# reuse calibration bytes produced by an older attention implementation.
CHUNK_PPL_CALIBRATION_SOURCE_FILES = (
    "scripts/runtime/full_model.py",
    "src/turboquant_qnn/runtime/full_model.py",
    "src/turboquant_qnn/runtime/attention.py",
    "src/turboquant_qnn/runtime/device_kv.py",
    "src/turboquant_qnn/hf_cache.py",
    "src/turboquant_qnn/config.py",
    "src/turboquant_qnn/quantizer.py",
    "src/turboquant_qnn/codebooks.py",
    "src/turboquant_qnn/packing.py",
    "src/turboquant_qnn/rotations.py",
)

SUPPORTED_MODEL_CONTRACTS = {
    MODEL_QWEN3_1_7B: {
        "id": MODEL_QWEN3_1_7B,
        "revision": MODEL_QWEN3_1_7B_REVISION,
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
    },
    MODEL_QWEN3_4B: {
        "id": MODEL_QWEN3_4B,
        "revision": MODEL_QWEN3_4B_REVISION,
        "source_dtype": "BFLOAT16",
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": True,
    },
}
MODEL_SCOPES = {
    MODEL_QWEN3_1_7B: FULL_MODEL_SCOPE,
    MODEL_QWEN3_4B: "qwen3_4b_full_model_s26_phase5",
}
MODEL_CALIBRATION_SAMPLES = {
    MODEL_QWEN3_1_7B: DEFAULT_CALIBRATION_SAMPLES,
    MODEL_QWEN3_4B: 32,
}
PINNED_MODEL_CONTRACT = SUPPORTED_MODEL_CONTRACTS[DEFAULT_MODEL]


def pinned_model_contract(model_id: str, revision: str | None = None) -> dict[str, object]:
    """Return one exact supported model contract, rejecting revision drift."""

    try:
        contract = SUPPORTED_MODEL_CONTRACTS[model_id]
    except KeyError as error:
        raise ValueError(
            f"unsupported full-model target {model_id!r}; "
            f"choose one of {tuple(SUPPORTED_MODEL_CONTRACTS)}"
        ) from error
    expected_revision = str(contract["revision"])
    if revision is not None and revision != expected_revision:
        raise ValueError(
            f"model revision differs for {model_id}: "
            f"expected={expected_revision}, actual={revision}"
        )
    return dict(contract)


def full_model_scope(model_id: str) -> str:
    try:
        return MODEL_SCOPES[model_id]
    except KeyError as error:
        raise ValueError(f"unsupported full-model target {model_id!r}") from error


def expected_calibration_samples(model_id: str) -> int:
    """Return the fixed, model-specific train calibration coverage."""

    try:
        return MODEL_CALIBRATION_SAMPLES[model_id]
    except KeyError as error:
        raise ValueError(f"unsupported full-model target {model_id!r}") from error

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
WEIGHT_QUANTIZATION_SCHEMA = 1
WEIGHT_PROFILE_W8A16 = "all_w8a16_per_row_v1"
WEIGHT_PROFILE_QKV_W16A16 = "qkv_w16a16_rest_w8a16_per_row_v1"
WEIGHT_PROFILE_ALL_W16A16 = "all_w16a16_per_row_v1"
WEIGHT_PROFILE_ALL_FP16 = "all_fp16_v1"
DEFAULT_WEIGHT_PROFILE = WEIGHT_PROFILE_ALL_FP16
WEIGHT_PROFILES = (
    WEIGHT_PROFILE_ALL_FP16,
    WEIGHT_PROFILE_W8A16,
    WEIGHT_PROFILE_QKV_W16A16,
    WEIGHT_PROFILE_ALL_W16A16,
)
QKV_LINEAR_NAMES = ("q_proj", "k_proj", "v_proj")
HTP_CONTEXT_TARGET_V81 = {
    "soc": "sm8850",
    "soc_id": 87,
    "dsp_arch": 81,
}
QNN_DATATYPE_SFIXED_POINT_8 = 0x0308
QNN_DATATYPE_SFIXED_POINT_16 = 0x0316
QNN_DATATYPE_FLOAT_16 = 0x0216
QNN_DATATYPE_FLOAT_32 = 0x0232

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_REMOTE_DIR_RE = re.compile(r"/data/local/tmp/[A-Za-z0-9._-]+\Z")
_HTP_RE = re.compile(
    r"^HTP_GRAPH step=(\S+) layer=(\d+|lm_head) op=([A-Za-z0-9_]+) "
    r"graph=([A-Za-z_][A-Za-z0-9_]*)(?: resident=[01])? pid=(\d+)$"
)
_KV_RE = re.compile(
    r"^KV_LAYER_COMMIT step=(\S+) layer=(\d+) before=(\d+) after=(\d+) pid=(\d+)$"
)
_CONTEXT_RE = re.compile(r"^QNN_CONTEXT_READY shard=(\d+) graphs=(\d+) pid=(\d+)$")
_CONTEXT_MMAP_RE = re.compile(
    r"^QNN_CONTEXT_BINARY_MMAP shard=(\d+) bytes=(\d+) advice=dontneed pid=(\d+)$"
)
_CONTEXT_CONFIG_RE = re.compile(
    r"^QNN_CONTEXT_CONFIG shard=(\d+) persistent_binary=1 "
    r"memory_limit_hint_mb=512 pid=(\d+)$"
)
_RESIDENT_RE = re.compile(
    r"^FULL_MODEL_RESIDENT_READY static_bytes=(\d+) context_bytes=(\d+) "
    r"checksum=(\d+) pid=(\d+)$"
)
_LOGITS_RE = re.compile(
    r"^FULL_MODEL_LOGITS step=(\S+) rows=(\d+) vocab=(\d+) finite=([01]) "
    r"path=(\S+) pid=(\d+)$"
)
_CHUNK_PPL_MODE_RE = re.compile(
    r"^CHUNK_PPL_MODE profile=(\S+) chunk_size=(\d+) chunks=(\d+) "
    r"input_tokens=(\d+) targets=(\d+) last_chunk_scored_rows=(\d+) pid=(\d+)$"
)
_CHUNK_PPL_LOGITS_RE = re.compile(
    r"^CHUNK_PPL_LOGITS step=(\S+) chunk=(\d+) position=(\d+) rows=(\d+) "
    r"scored_rows=(\d+) target_start=(\d+) target_stop=(\d+) path=(\S+) "
    r"mode=(\S+) pid=(\d+)$"
)
_CHUNK_PPL_SUMMARY_RE = re.compile(
    r"^CHUNK_PPL_SUMMARY chunks=(\d+) input_tokens=(\d+) targets=(\d+) "
    r"final_cache_tokens=(\d+) unscored_logits=(\d+) mode=(\S+) pid=(\d+)$"
)
_CHUNK_CANARY_MODE_RE = re.compile(
    r"^CHUNK_CANARY_MODE profile=(\S+) chunk_size=(\d+) chunk_limit=(\d+) "
    r"input_tokens=(\d+) diagnostic_targets=(\d+) ppl_eligible=0 pid=(\d+)$"
)
_CHUNK_CANARY_LOGITS_RE = re.compile(
    r"^CHUNK_CANARY_LOGITS step=(\S+) chunk=(\d+) position=(\d+) rows=(\d+) "
    r"diagnostic_rows=(\d+) target_start=(\d+) target_stop=(\d+) path=(\S+) "
    r"mode=(\S+) ppl_eligible=0 pid=(\d+)$"
)
_CHUNK_CANARY_SUMMARY_RE = re.compile(
    r"^CHUNK_CANARY_SUMMARY chunks=(\d+) input_tokens=(\d+) "
    r"diagnostic_targets=(\d+) final_cache_tokens=(\d+) unscored_logits=(\d+) "
    r"ppl_eligible=0 mode=(\S+) pid=(\d+)$"
)
_A16_SUMMARY_RE = re.compile(
    r"^A16_SATURATION_SUMMARY calls=(\d+) input_low=(\d+) input_high=(\d+) "
    r"output_low=(\d+) output_high=(\d+) pid=(\d+)$"
)
_PHASE7_MODE_RE = re.compile(
    r"^PHASE7_MODE performance=1 clock=steady_clock unit=ns "
    r"prefill_tokens=(\d+) decode_steps=(\d+) "
    r"kv_mode=(fp16|tq4-lm-wht) token_mode=(teacher|greedy) pid=(\d+)$"
)


def _phase7_step_fields(line: str) -> dict[str, str]:
    """Parse one performance step enough for full-model execution gating.

    ``phase2.performance.parse_performance_log`` owns the complete Phase-7
    timing schema.  The deployment verifier intentionally checks only the
    execution identity and model-derived call counts needed to replace the
    granular markers suppressed by ``--performance 1``.
    """

    parts = line.split()
    if not parts or parts[0] != "PHASE7_STEP":
        raise RuntimeError("invalid PHASE7_STEP marker")
    fields: dict[str, str] = {}
    for token in parts[1:]:
        key, separator, value = token.partition("=")
        if not separator or not key or not value or key in fields:
            raise RuntimeError("malformed or duplicate PHASE7_STEP field")
        fields[key] = value
    return fields


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def profile_requires_calibration(profile: str) -> bool:
    if profile not in WEIGHT_PROFILES:
        raise ValueError(f"unsupported full-model weight profile: {profile}")
    return profile != WEIGHT_PROFILE_ALL_FP16


def activation_transport_contract(
    profile: str = WEIGHT_PROFILE_W8A16,
) -> dict[str, object]:
    """Return the exact graph-boundary transport for one precision profile."""

    if profile == WEIGHT_PROFILE_ALL_FP16:
        return {
            "abi": FULL_MODEL_FP16_ACTIVATION_TRANSPORT_ABI,
            "method": "direct_ieee_fp16",
            "dtype": "QNN_DATATYPE_FLOAT_16",
            "rounding": "IEEE_RNE",
            "activation_calibration": "none",
        }
    if profile not in WEIGHT_PROFILES:
        raise ValueError(f"unsupported full-model weight profile: {profile}")

    return {
        "abi": FULL_MODEL_ACTIVATION_TRANSPORT_ABI,
        "method": "per_row_absmax",
        "normalized_absmax": 1.0,
        "calibration_range_guard": ACTIVATION_RANGE_GUARD,
        "activation_calibration": "min-max",
        "activation_schema": "asymmetric",
    }


def op_quantization_contract(weight_bits: int) -> dict[str, object]:
    """Return the exact QAIRT quantizer contract for one linear graph."""

    if weight_bits not in (8, 16):
        raise ValueError(f"unsupported Phase-5 weight bitwidth: {weight_bits}")
    result: dict[str, object] = {
        "weight_bits": weight_bits,
        "activation_bits": 16,
        "per_row": True,
        "parameter_calibration": "min-max",
        "parameter_schema": "symmetric",
        "activation_calibration": "min-max",
        "activation_schema": "asymmetric",
        "activation_range_guard": ACTIVATION_RANGE_GUARD,
    }
    if weight_bits == 16:
        # SM8850 HTP limits INT16 weights to [-0x8000, 0x7F7F] rather than the
        # full signed-16 positive endpoint. QAIRT requires this restriction
        # when quantizing A16W16 FullyConnected graphs.
        result["restrict_quantization_steps"] = "-0x8000 0x7F7F"
    return result


def op_fp16_contract() -> dict[str, object]:
    """Return the calibration-free HTP FP16 FullyConnected contract."""

    return {
        "numeric_format": "fp16",
        "quantized": False,
        "weight_bits": 16,
        "activation_bits": 16,
        "weight_dtype": "QNN_DATATYPE_FLOAT_16",
        "activation_dtype": "QNN_DATATYPE_FLOAT_16",
        "activation_calibration": "none",
        "parameter_calibration": "none",
    }


def weight_quantization_contract(profile: str) -> dict[str, object]:
    """Describe all graph bitwidths for a reproducible full-model profile."""

    if profile not in WEIGHT_PROFILES:
        raise ValueError(f"unsupported full-model weight profile: {profile}")
    ops: dict[str, dict[str, object]] = {}
    for op in (*LINEAR_NAMES, "lm_head"):
        if profile == WEIGHT_PROFILE_ALL_FP16:
            ops[op] = op_fp16_contract()
            continue
        bits = 8
        if profile == WEIGHT_PROFILE_ALL_W16A16:
            bits = 16
        elif profile == WEIGHT_PROFILE_QKV_W16A16 and op in QKV_LINEAR_NAMES:
            bits = 16
        ops[op] = op_quantization_contract(bits)
    return {
        "schema_version": WEIGHT_QUANTIZATION_SCHEMA,
        "profile": profile,
        "ops": ops,
    }


def manifest_weight_profile(manifest: Mapping[str, object]) -> str:
    quantization = manifest.get("weight_quantization")
    if isinstance(quantization, str):
        if quantization != "W8A16_per_row":
            raise ValueError("legacy Phase-5 manifest requires per-row W8A16")
        return WEIGHT_PROFILE_W8A16
    if not isinstance(quantization, Mapping):
        raise ValueError("structured full-model weight quantization is missing")
    profile = str(quantization.get("profile", ""))
    if profile not in WEIGHT_PROFILES:
        raise ValueError(f"unsupported full-model weight profile: {profile}")
    return profile


def graph_quantization_contract(
    manifest: Mapping[str, object], graph: Mapping[str, object]
) -> dict[str, object]:
    """Resolve one graph's exact quantization, including legacy W8 artifacts."""

    quantization = manifest.get("weight_quantization")
    if int(manifest.get("schema_version", -1)) == LEGACY_FULL_MODEL_SCHEMA:
        if quantization != "W8A16_per_row":
            raise ValueError("legacy Phase-5 manifest requires per-row W8A16")
        return op_quantization_contract(8)
    if not isinstance(quantization, Mapping):
        raise ValueError("structured full-model weight quantization is missing")
    profile = quantization.get("profile")
    expected = weight_quantization_contract(str(profile))
    if dict(quantization) != expected:
        raise ValueError("full-model weight quantization contract differs")
    op = str(graph.get("op", ""))
    try:
        return dict(expected["ops"][op])
    except KeyError as error:
        raise ValueError(f"graph has no quantization contract: {op}") from error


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


def chunk_ppl_calibration_source_fingerprint(
    repo_root: str | Path,
) -> dict[str, object]:
    """Fingerprint every repository source that shapes M=128 calibration.

    The individual hashes make a stale dependency actionable, while the
    combined hash supplies one compact immutable identity for reports.
    """

    root = Path(repo_root)
    files = {
        relative: sha256_file(root / relative)
        for relative in CHUNK_PPL_CALIBRATION_SOURCE_FILES
    }
    return {
        "schema_version": CHUNK_PPL_CALIBRATION_SOURCE_SCHEMA,
        "files": files,
        "combined_sha256": sha256_bytes(canonical_json(files)),
    }


def _validate_chunk_ppl_calibration_source_fingerprint(
    value: object,
) -> None:
    """Validate the self-contained manifest representation without I/O."""

    if not isinstance(value, Mapping) or set(value) != {
        "schema_version",
        "files",
        "combined_sha256",
    }:
        raise ValueError("chunk PPL calibration source fingerprint is missing or malformed")
    if int(value.get("schema_version", -1)) != CHUNK_PPL_CALIBRATION_SOURCE_SCHEMA:
        raise ValueError("chunk PPL calibration source fingerprint schema differs")
    files = value.get("files")
    if not isinstance(files, Mapping) or set(files) != set(
        CHUNK_PPL_CALIBRATION_SOURCE_FILES
    ):
        raise ValueError("chunk PPL calibration source file inventory differs")
    normalized = {
        relative: checked_sha256(
            files.get(relative),
            field=f"calibration_source.files[{relative}]",
        )
        for relative in CHUNK_PPL_CALIBRATION_SOURCE_FILES
    }
    combined = checked_sha256(
        value.get("combined_sha256"),
        field="calibration_source.combined_sha256",
    )
    if combined != sha256_bytes(canonical_json(normalized)):
        raise ValueError("chunk PPL calibration source combined SHA-256 differs")


def _validate_declared_calibration_source_drift(
    declared: object,
    recorded: Mapping[str, object],
    expected: Mapping[str, object],
) -> None:
    """Accept only drift that the artifact itself names, file by file.

    An artifact may legitimately outlive an edit to a calibration source --
    reusing one calibration across an evaluation-infrastructure change is one
    such case.  What must not happen is that drift going unnoticed: the
    artifact has to declare the exact captured/evaluated hash pair for every
    differing file and a reason; anything the declaration does not name,
    including a later edit to an already-declared file, still fails closed.
    """

    if not isinstance(declared, Mapping) or set(declared) != {
        "schema_version",
        "reason",
        "captured_combined_sha256",
        "evaluated_combined_sha256",
        "files",
    }:
        raise RuntimeError(
            "chunk PPL calibration sources differ from the exported artifact; "
            "rerun export, DLC build, and context generation, or record the "
            "inherited calibration provenance in calibration_source_drift"
        )
    if int(declared.get("schema_version", -1)) != CHUNK_PPL_CALIBRATION_SOURCE_SCHEMA:
        raise ValueError("declared calibration source drift has an unsupported schema")
    reason = declared.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("declared calibration source drift needs a reason")
    if declared.get("captured_combined_sha256") != recorded["combined_sha256"]:
        raise ValueError("declared calibration drift does not match the captured sources")
    if declared.get("evaluated_combined_sha256") != expected["combined_sha256"]:
        raise ValueError("declared calibration drift does not match the evaluated sources")

    recorded_files = recorded["files"]
    expected_files = expected["files"]
    assert isinstance(recorded_files, Mapping) and isinstance(expected_files, Mapping)
    actual_drift = {
        relative: {
            "captured": recorded_files[relative],
            "evaluated": expected_files[relative],
        }
        for relative in CHUNK_PPL_CALIBRATION_SOURCE_FILES
        if recorded_files[relative] != expected_files[relative]
    }
    if declared.get("files") != actual_drift:
        raise ValueError(
            "declared calibration source drift does not enumerate exactly the "
            "sources that actually differ"
        )


def validate_chunk_ppl_calibration_sources(
    manifest: Mapping[str, object], repo_root: str | Path
) -> None:
    """Fail closed if a chunk artifact predates any calibration source.

    Legacy/default Phase-5 artifacts deliberately remain source-compatible;
    only the dedicated publication profile carries this stronger contract.
    """

    if (
        manifest_execution_profile(manifest) != EXECUTION_PROFILE_CHUNK_PPL_128
        or not profile_requires_calibration(manifest_weight_profile(manifest))
    ):
        return
    recorded = manifest.get("calibration_source")
    _validate_chunk_ppl_calibration_source_fingerprint(recorded)
    assert isinstance(recorded, Mapping)
    expected = chunk_ppl_calibration_source_fingerprint(repo_root)
    if recorded == expected:
        return
    _validate_declared_calibration_source_drift(
        manifest.get("calibration_source_drift"), recorded, expected
    )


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
    if manifest_execution_profile(manifest) == EXECUTION_PROFILE_CHUNK_PPL_128:
        expected_count = int(evaluation.get("input_ids_count", -1))
        expected_bytes = int(evaluation.get("input_ids_bytes", -1))
        if (
            expected_count != CHUNK_PPL_INPUT_TOKENS
            or expected_bytes != expected_count * 4
            or input_path.stat().st_size != expected_bytes
        ):
            raise RuntimeError("chunk PPL input_ids count/byte size is stale")
        input_ids = np.fromfile(input_path, dtype="<i4")
        token_ids_sha256 = sha256_bytes(
            input_ids.astype("<i8", copy=False).tobytes()
        )
        if (
            evaluation.get("token_ids_sha256") != CHUNK_PPL_TOKEN_IDS_SHA256
            or token_ids_sha256 != CHUNK_PPL_TOKEN_IDS_SHA256
        ):
            raise RuntimeError("chunk PPL canonical token-id SHA-256 is stale")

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


def manifest_execution_profile(manifest: Mapping[str, object]) -> str:
    """Resolve the explicit M128 profile without changing legacy artifacts."""

    profile = str(
        manifest.get("execution_profile", EXECUTION_PROFILE_PHASE2_DEFAULT)
    )
    if profile not in (
        EXECUTION_PROFILE_PHASE2_DEFAULT,
        EXECUTION_PROFILE_CHUNK_PPL_128,
    ):
        raise ValueError(f"unsupported full-model execution profile: {profile}")
    return profile


def execution_graph_shapes(profile: str) -> tuple[str, ...]:
    if profile == EXECUTION_PROFILE_PHASE2_DEFAULT:
        return GRAPH_SHAPES
    if profile == EXECUTION_PROFILE_CHUNK_PPL_128:
        return ("prefill",)
    raise ValueError(f"unsupported full-model execution profile: {profile}")


def _validate_chunk_limit(
    manifest: Mapping[str, object], chunk_limit: int | None
) -> int | None:
    if chunk_limit is None:
        return None
    if type(chunk_limit) is not int or chunk_limit != 1:
        raise ValueError("bounded chunk diagnostic accepts only chunk_limit=1")
    if manifest_execution_profile(manifest) != EXECUTION_PROFILE_CHUNK_PPL_128:
        raise ValueError("chunk_limit requires a chunk_ppl_128 artifact")
    return chunk_limit


def execution_steps(
    manifest: Mapping[str, object], *, chunk_limit: int | None = None
) -> list[tuple[str, int]]:
    """Return runtime step names and graph rows for one validated profile."""

    profile = manifest_execution_profile(manifest)
    schedule = manifest["schedule"]
    _validate_chunk_limit(manifest, chunk_limit)
    if profile == EXECUTION_PROFILE_CHUNK_PPL_128:
        chunks = int(schedule["chunks"]) if chunk_limit is None else chunk_limit
        return [
            (f"chunk_{index:03d}", int(schedule["chunk_size"]))
            for index in range(chunks)
        ]
    steps = [("prefill", int(schedule["prefill_tokens"]))]
    steps.extend(
        (f"decode_{index:03d}", 1)
        for index in range(int(schedule["decode_steps"]))
    )
    return steps


def execution_input_tokens(
    manifest: Mapping[str, object], *, chunk_limit: int | None = None
) -> int:
    schedule = manifest["schedule"]
    _validate_chunk_limit(manifest, chunk_limit)
    if manifest_execution_profile(manifest) == EXECUTION_PROFILE_CHUNK_PPL_128:
        if chunk_limit is not None:
            return int(schedule["chunk_size"]) * chunk_limit
        return int(schedule["input_tokens"])
    return int(schedule["prefill_tokens"]) + int(schedule["decode_steps"])


def active_tq4_capacity(manifest: Mapping[str, object]) -> int:
    """Return the smallest CURRENT_PACKED capacity with dense norm planes.

    TQ4 norm metadata stores one FP16 value per token and aligns every head to
    64 bytes.  Rounding to 32 tokens removes inter-head padding so one QNN
    tensor memhandle can address the complete norm plane directly.
    """

    tokens = execution_input_tokens(manifest)
    return ((tokens + 31) // 32) * 32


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


def context_shards(
    num_layers: int = EXPECTED_NUM_LAYERS,
    *,
    graph_shapes: Sequence[str] = GRAPH_SHAPES,
) -> list[dict[str, object]]:
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    shapes = tuple(graph_shapes)
    if not shapes or len(set(shapes)) != len(shapes) or any(
        shape not in GRAPH_SHAPES for shape in shapes
    ):
        raise ValueError(f"invalid context graph shapes: {shapes}")
    shards: list[dict[str, object]] = []
    for start in range(0, num_layers, LAYERS_PER_CONTEXT):
        stop = min(start + LAYERS_PER_CONTEXT, num_layers)
        index = len(shards)
        keys = [
            decoder_graph_key(shape, layer, op)
            for shape in shapes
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
            "graph_keys": [lm_head_graph_key(shape) for shape in shapes],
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
    model: Mapping[str, object],
    *,
    prefill_tokens: int = DEFAULT_PREFILL_TOKENS,
    graph_shapes: Sequence[str] = GRAPH_SHAPES,
) -> dict[str, dict[str, object]]:
    num_layers = int(model["num_hidden_layers"])
    if num_layers <= 0:
        raise ValueError("full-model graph contract requires at least one decoder layer")
    shapes = tuple(graph_shapes)
    shards = context_shards(num_layers, graph_shapes=shapes)
    shard_for_key = {
        key: int(shard["index"]) for shard in shards for key in shard["graph_keys"]
    }
    result: dict[str, dict[str, object]] = {}
    for shape in shapes:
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
    profile = manifest_execution_profile(manifest)
    expected = expected_graphs(
        model,
        prefill_tokens=int(schedule["prefill_tokens"]),
        graph_shapes=execution_graph_shapes(profile),
    )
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
        if int(manifest.get("schema_version", -1)) == FULL_MODEL_SCHEMA:
            expected_quantization = graph_quantization_contract(manifest, graph)
            if graph.get("quantization") != expected_quantization:
                raise ValueError(f"graph {key} quantization contract differs")
        names.append(str(graph["context_graph_name"]))
    if len(names) != len(set(names)):
        raise ValueError("QNN graph names are not globally unique")
    if len(graphs) != len(expected):
        raise ValueError(
            f"Phase-5 manifest must contain exactly {len(expected)} graphs"
        )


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


def runtime_kv_interface(
    manifest: Mapping[str, object], *, kv_mode: str, kv_capacity: str
) -> dict[str, object]:
    """Return the exact cache descriptor instantiated by the native runner.

    The immutable manifest describes the plan-capacity TQ4 allocation.  Phase
    4 may deliberately allocate only the active schedule while preserving the
    manifest ABI identity embedded by ``full_model.plan``.  Verification must
    therefore recompute offsets/strides for the smaller allocation without
    pretending that the immutable manifest itself changed.
    """

    if kv_mode not in ("fp16", "tq4-lm-wht"):
        raise ValueError(f"unsupported runtime KV mode: {kv_mode}")
    if kv_capacity not in ("plan", "active"):
        raise ValueError(f"unsupported runtime KV capacity: {kv_capacity}")
    manifest_descriptor = manifest["device_kv_interface"]
    if kv_mode == "fp16" or kv_capacity == "plan":
        return dict(manifest_descriptor)
    descriptor = geometry_kv_interface(
        manifest["model"], max_tokens=active_tq4_capacity(manifest)
    )
    # The runner obtains this identity from cache.abi_id in full_model.plan;
    # capacity changes the concrete plane geometry, not the selected ABI.
    descriptor["abi_id"] = manifest_descriptor["abi_id"]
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
    if calibration.get("required") is False:
        expected = {
            "required": False,
            "reason": "floating_point_activation",
            "samples": [],
            "activation_transport": activation_transport_contract(
                WEIGHT_PROFILE_ALL_FP16
            ),
        }
        if dict(calibration) != expected:
            raise ValueError("calibration-free FP16 contract differs")
        _provenance_hashes(evaluation, label="evaluation")
        return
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

    schema = int(manifest.get("schema_version", -1))
    if schema not in (
        LEGACY_FULL_MODEL_SCHEMA,
        STRUCTURED_A16_FULL_MODEL_SCHEMA,
        FULL_MODEL_SCHEMA,
    ):
        raise ValueError("unsupported full-model manifest schema")
    if manifest.get("policy") != "tq4-lm-wht":
        raise ValueError("Phase-5 manifest requires tq4-lm-wht")
    if schema == LEGACY_FULL_MODEL_SCHEMA:
        if manifest.get("weight_quantization") != "W8A16_per_row":
            raise ValueError("legacy Phase-5 manifest requires per-row W8A16")
    else:
        quantization = manifest.get("weight_quantization")
        if not isinstance(quantization, Mapping):
            raise ValueError("structured Phase-5 weight quantization is missing")
        expected_quantization = weight_quantization_contract(
            str(quantization.get("profile", ""))
        )
        if dict(quantization) != expected_quantization:
            raise ValueError("full-model weight quantization contract differs")
        if manifest.get("htp_context_target") != HTP_CONTEXT_TARGET_V81:
            raise ValueError("structured Phase-5 manifest requires SM8850 HTP v81")
    weight_profile = manifest_weight_profile(manifest)
    if weight_profile == WEIGHT_PROFILE_ALL_FP16 and schema != FULL_MODEL_SCHEMA:
        raise ValueError("FP16 full-model artifacts require manifest schema 5")
    activation_transport = activation_transport_contract(weight_profile)
    if manifest.get("activation_transport") != activation_transport:
        raise ValueError("Phase-5 activation transport contract differs")
    kv_attention_contract = full_model_kv_attention_contract()
    if manifest.get("kv_attention_contract") != kv_attention_contract:
        raise ValueError("Phase-5 KV attention semantic contract differs")
    model = manifest.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("manifest model contract is missing")
    model_id = str(model.get("id", ""))
    expected_model = pinned_model_contract(model_id)
    if manifest.get("scope") != full_model_scope(model_id):
        raise ValueError("manifest scope does not match its pinned Qwen3 model")
    for field, expected in expected_model.items():
        if model.get(field) != expected:
            raise ValueError(
                f"pinned {model_id} model field {field} differs: "
                f"expected={expected!r}, actual={model.get(field)!r}"
            )
    num_layers = int(expected_model["num_hidden_layers"])
    profile = manifest_execution_profile(manifest)
    schedule = manifest.get("schedule")
    if profile == EXECUTION_PROFILE_PHASE2_DEFAULT:
        expected_schedule = {
            "batch_size": 1,
            "prefill_tokens": DEFAULT_PREFILL_TOKENS,
            "decode_steps": DEFAULT_DECODE_STEPS,
        }
    else:
        if schema not in (STRUCTURED_A16_FULL_MODEL_SCHEMA, FULL_MODEL_SCHEMA):
            raise ValueError("chunk PPL execution requires the structured manifest schema")
        expected_schedule = {
            "kind": EXECUTION_PROFILE_CHUNK_PPL_128,
            "batch_size": 1,
            "prefill_tokens": CHUNK_PPL_ROWS,
            "decode_steps": 0,
            "chunk_size": CHUNK_PPL_ROWS,
            "chunks": CHUNK_PPL_CHUNKS,
            "input_tokens": CHUNK_PPL_INPUT_TOKENS,
            "target_count": CHUNK_PPL_TARGETS,
        }
    if not isinstance(schedule, Mapping) or dict(schedule) != expected_schedule:
        raise ValueError(f"Phase-5 schedule must be exactly {expected_schedule}")
    calibration_required = profile_requires_calibration(weight_profile)
    if profile == EXECUTION_PROFILE_CHUNK_PPL_128 and calibration_required:
        _validate_chunk_ppl_calibration_source_fingerprint(
            manifest.get("calibration_source")
        )

    validate_dataset_provenance(manifest)
    if not calibration_required:
        if "calibration_source" in manifest or "calibration_source_drift" in manifest:
            raise ValueError("calibration-free FP16 artifact must not bind calibration sources")
    else:
        if manifest["calibration"].get("split") != "train":
            raise ValueError("Phase-5 calibration split must be train")
        if manifest["calibration"].get("kv_attention_contract") != kv_attention_contract:
            raise ValueError("Phase-5 calibration KV attention contract differs")
        calibration_decode_steps = (
            DEFAULT_CALIBRATION_DECODE_STEPS
            if profile == EXECUTION_PROFILE_PHASE2_DEFAULT
            else 0
        )
        expected_calibration_contract = {
            "policies": list(CALIBRATION_POLICIES),
            "prefill_tokens": int(schedule["prefill_tokens"]),
            "decode_steps": calibration_decode_steps,
            "activation_transport": activation_transport,
        }
        if profile == EXECUTION_PROFILE_CHUNK_PPL_128:
            expected_calibration_contract["chunk_schedule"] = {
                "assignment": "sample_index_mod_chunks",
                "chunk_size": CHUNK_PPL_ROWS,
                "chunks": CHUNK_PPL_CHUNKS,
                "sequence_tokens": CHUNK_PPL_INPUT_TOKENS,
            }
        if any(
            manifest["calibration"].get(field) != value
            for field, value in expected_calibration_contract.items()
        ):
            raise ValueError("Phase-5 A16 calibration coverage/transport contract differs")
        calibration_samples = expected_calibration_samples(model_id)
        actual_calibration_samples = manifest["calibration"].get("samples", ())
        if len(actual_calibration_samples) != calibration_samples:
            raise ValueError(
                f"Phase-5 calibration for {model_id} requires exactly "
                f"{calibration_samples} samples"
            )
        if profile == EXECUTION_PROFILE_CHUNK_PPL_128 and any(
            int(sample.get("token_count", -1)) != CHUNK_PPL_INPUT_TOKENS
            or int(sample.get("chunk_index", -1)) != index % CHUNK_PPL_CHUNKS
            for index, sample in enumerate(actual_calibration_samples)
        ):
            raise ValueError("chunk PPL calibration position coverage differs")
    if manifest["evaluation"].get("split") != "test":
        raise ValueError("Phase-5 evaluation split must be test")
    if profile == EXECUTION_PROFILE_CHUNK_PPL_128:
        evaluation = manifest["evaluation"]
        samples = evaluation.get("samples")
        if (
            not isinstance(samples, list)
            or len(samples) != 1
            or int(samples[0].get("token_count", -1)) != CHUNK_PPL_INPUT_TOKENS
            or int(evaluation.get("input_ids_count", -1)) != CHUNK_PPL_INPUT_TOKENS
            or int(evaluation.get("input_ids_bytes", -1))
            != CHUNK_PPL_INPUT_TOKENS * 4
            or int(evaluation.get("target_count", -1)) != CHUNK_PPL_TARGETS
            or int(evaluation.get("dataset_max_rows", -1))
            != CHUNK_PPL_DATASET_MAX_ROWS
            or evaluation.get("evaluation_text_sha256")
            != CHUNK_PPL_EVALUATION_TEXT_SHA256
            or evaluation.get("token_ids_sha256") != CHUNK_PPL_TOKEN_IDS_SHA256
        ):
            raise ValueError("chunk PPL evaluation token/target provenance differs")
        checked_sha256(
            evaluation.get("input_ids_sha256"),
            field="evaluation.input_ids_sha256",
        )
    validate_graph_coverage(manifest)

    weights = manifest.get("weights")
    if not isinstance(weights, Mapping):
        raise ValueError("full-model weight inventory is missing")
    expected_weight_keys = {
        f"layers/{layer:03d}/{op}"
        for layer in range(num_layers)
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
        if (
            graph.get("key") != key
            or graph.get("weight_key") != expected_weight_key
            or graph.get("weight") != weights[expected_weight_key]
            or graph.get("dlc") != f"dlc/{canonical_stem}.dlc"
            or graph.get("build_receipt") != f"receipts/build/{canonical_stem}.json"
        ):
            raise ValueError(f"graph {key} artifact/weight binding differs")
        if calibration_required:
            calibration_decode_steps = (
                DEFAULT_CALIBRATION_DECODE_STEPS
                if profile == EXECUTION_PROFILE_PHASE2_DEFAULT
                else 0
            )
            expected_samples = calibration_sample_count * len(CALIBRATION_POLICIES) * (
                1 if graph["shape"] == "prefill" else calibration_decode_steps
            )
            if not isinstance(calibration, Mapping) or (
                calibration.get("path")
                != f"calibration/activations/{canonical_stem}.npy"
                or int(calibration.get("samples", -1)) != expected_samples
                or int(calibration.get("bytes", -1)) <= 0
                or calibration.get("activation_transport") != activation_transport
            ):
                raise ValueError(f"graph {key} calibration binding differs")
            checked_sha256(
                calibration.get("sha256"), field=f"graphs[{key}].calibration.sha256"
            )
        elif calibration is not None:
            raise ValueError(f"FP16 graph {key} must not bind calibration")

    shards = manifest.get("context_shards")
    expected_shards = context_shards(
        num_layers,
        graph_shapes=execution_graph_shapes(profile),
    )
    if not isinstance(shards, list) or len(shards) != len(expected_shards):
        raise ValueError(
            f"Phase-5 manifest must contain exactly {len(expected_shards)} context shards"
        )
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
    if max_tokens < execution_input_tokens(manifest):
        raise ValueError("device KV capacity cannot hold the Phase-5 schedule")
    expected_kv = geometry_kv_interface(model, max_tokens=max_tokens)
    if dict(kv) != expected_kv:
        raise ValueError(
            f"device KV interface differs from the {num_layers}-layer geometry contract"
        )


def make_build_receipt_inputs(
    *,
    graph: Mapping[str, object],
    weight_sha256: str,
    calibration_sha256: str | None,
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
        "calibration_sha256": (
            checked_sha256(calibration_sha256, field="calibration_sha256")
            if calibration_sha256 is not None
            else None
        ),
        "builder_sha256": checked_sha256(builder_sha256, field="builder_sha256"),
        "sdk": dict(sdk),
        "options": dict(options),
    }


def build_receipt_id(inputs: Mapping[str, object]) -> str:
    return sha256_bytes(canonical_json(inputs))


def validate_qnn_dlc_contract(
    tensors: Mapping[str, Mapping[str, object]],
    graph: Mapping[str, object],
    *,
    weight_bits: int = 8,
    numeric_format: str = "fixed_point",
) -> dict[str, object]:
    if numeric_format == "fp16":
        inputs = [
            (name, value)
            for name, value in tensors.items()
            if int(value.get("type", -1)) == 0
        ]
        outputs = [
            (name, value)
            for name, value in tensors.items()
            if int(value.get("type", -1)) == 1
        ]
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("FP16 linear DLC must have one APP_WRITE input and one APP_READ output")

        def fp16_app_tensor(direction: str, item, dimensions: Sequence[int]) -> dict[str, object]:
            name, tensor = item
            if name != ("x" if direction == "input" else "y"):
                raise ValueError(f"FP16 DLC {direction} tensor has unexpected name {name!r}")
            if int(tensor.get("data_type", -1)) != QNN_DATATYPE_FLOAT_16:
                raise ValueError(f"FP16 DLC {direction} is not QNN float16")
            if [int(v) for v in tensor.get("dims", [])] != [int(v) for v in dimensions]:
                raise ValueError(f"FP16 DLC {direction} dimensions differ")
            return {
                "name": name,
                "dtype": QNN_DATATYPE_FLOAT_16,
                "dimensions": [int(v) for v in dimensions],
            }

        input_meta = fp16_app_tensor("input", inputs[0], graph["input_dimensions"])
        output_meta = fp16_app_tensor("output", outputs[0], graph["output_dimensions"])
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
            raise ValueError("FP16 DLC does not contain exactly one expected static weight")
        weight_name, weight = candidates[0]
        if int(weight.get("data_type", -1)) != QNN_DATATYPE_FLOAT_16:
            raise ValueError("FP16 DLC static weight is not QNN float16")
        return {
            "numeric_format": "fp16",
            "input": input_meta,
            "output": output_meta,
            "weight": {
                "name": weight_name,
                "dtype": QNN_DATATYPE_FLOAT_16,
                "bitwidth": 16,
                "dimensions": expected_weight_dims,
            },
        }
    if numeric_format != "fixed_point":
        raise ValueError(f"unsupported DLC numeric format: {numeric_format}")
    if weight_bits not in (8, 16):
        raise ValueError(f"unsupported DLC weight bitwidth: {weight_bits}")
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
    expected_weight_dtype = (
        QNN_DATATYPE_SFIXED_POINT_16
        if weight_bits == 16
        else QNN_DATATYPE_SFIXED_POINT_8
    )
    if int(weight.get("data_type", -1)) != expected_weight_dtype:
        raise ValueError(
            f"DLC static weight is not signed fixed-point {weight_bits}-bit"
        )
    axis = weight.get("quant_params", {}).get("axis_scale_offset")
    if not isinstance(axis, Mapping) or int(axis.get("axis", -1)) != 0:
        raise ValueError("DLC weight is not per-row encoded on axis 0")
    scales = axis.get("scale_offsets")
    if not isinstance(scales, list) or len(scales) != expected_weight_dims[0]:
        raise ValueError("DLC weight scale count does not equal the output rows")
    canonical_scales = []
    for index, value in enumerate(scales):
        if (
            int(value.get("bitwidth", -1)) != weight_bits
            or not bool(value.get("is_symmetric", False))
            or int(value.get("offset", 1)) != 0
        ):
            raise ValueError(
                f"DLC weight row {index} is not symmetric W{weight_bits} offset-0"
            )
        scale = float(value.get("scale", float("nan")))
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"DLC weight row {index} has an invalid scale")
        canonical_scales.append(scale)
    return {
        "input": input_meta,
        "output": output_meta,
        "weight": {
            "name": weight_name,
            "dtype": expected_weight_dtype,
            "bitwidth": weight_bits,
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
    *,
    expected_target: Mapping[str, object] | None = None,
) -> dict[str, dict[str, object]]:
    info = inventory.get("info")
    if not isinstance(info, Mapping):
        raise ValueError("context inventory has no info object")
    records = info.get("graphs")
    if not isinstance(records, list):
        raise ValueError("context inventory has no graph list")
    if expected_target is not None:
        if int(info.get("socModel", -1)) != int(expected_target["soc_id"]):
            raise ValueError("context inventory SoC model differs from target")
        metadata = info.get("contextMetadata")
        if (
            not isinstance(metadata, Mapping)
            or not isinstance(metadata.get("info"), Mapping)
            or int(metadata["info"].get("dspArch", -1))
            != int(expected_target["dsp_arch"])
        ):
            raise ValueError("context inventory DSP architecture differs from target")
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
            expected_dtype = (
                "QNN_DATATYPE_FLOAT_16"
                if int(expected["dtype"]) == QNN_DATATYPE_FLOAT_16
                else "QNN_DATATYPE_UFIXED_POINT_16"
            )
            if tensor.get("dataType") != expected_dtype:
                raise ValueError(
                    f"context graph {key} {direction} is not {expected_dtype}"
                )
            if [int(v) for v in tensor.get("dimensions", [])] != expected["dimensions"]:
                raise ValueError(f"context graph {key} {direction} dimensions differ")
            if int(expected["dtype"]) == QNN_DATATYPE_UFIXED_POINT_16:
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
        "activation_transport.abi": manifest["activation_transport"]["abi"],
        "activation_transport.method": manifest["activation_transport"]["method"],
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
        "input_ids.count": execution_input_tokens(manifest),
        "embedding.path": static["embedding"]["path"],
        "final_norm.path": static["final_norm"]["path"],
        "context.count": len(shards),
    }
    if "normalized_absmax" in manifest["activation_transport"]:
        values["activation_transport.normalized_absmax"] = manifest[
            "activation_transport"
        ]["normalized_absmax"]
        values["activation_transport.calibration_range_guard"] = manifest[
            "activation_transport"
        ]["calibration_range_guard"]
    else:
        values["activation_transport.dtype"] = manifest["activation_transport"][
            "dtype"
        ]
        values["activation_transport.rounding"] = manifest["activation_transport"][
            "rounding"
        ]
    profile = manifest_execution_profile(manifest)
    if profile == EXECUTION_PROFILE_CHUNK_PPL_128:
        values.update(
            {
                "execution.profile": profile,
                "execution.chunk_size": schedule["chunk_size"],
                "execution.target_count": schedule["target_count"],
            }
        )
    quantization = manifest["weight_quantization"]
    values["weight_quantization.profile"] = (
        "legacy_all_w8a16_per_row"
        if isinstance(quantization, str)
        else quantization["profile"]
    )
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
                prefix + ".input_dims": ",".join(str(v) for v in qnn["input"]["dimensions"]),
                prefix + ".output_dims": ",".join(str(v) for v in qnn["output"]["dimensions"]),
                prefix + ".input_rows": graph["input_dimensions"][0],
                prefix + ".input_features": graph["input_dimensions"][1],
                prefix + ".output_features": graph["output_dimensions"][1],
                prefix + ".weight_bits": graph_quantization_contract(
                    manifest, graph
                )["weight_bits"],
                prefix + ".numeric_format": graph_quantization_contract(
                    manifest, graph
                ).get("numeric_format", "fixed_point"),
            }
        )
        if "scale" in qnn["input"]:
            values[prefix + ".input_scale"] = qnn["input"]["scale"]
            values[prefix + ".input_offset"] = qnn["input"]["offset"]
            values[prefix + ".output_scale"] = qnn["output"]["scale"]
            values[prefix + ".output_offset"] = qnn["output"]["offset"]
    return "".join(f"{key}={values[key]}\n" for key in sorted(values))


def parse_plan(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), 1):
        key, separator, value = line.partition("=")
        if not separator or not key or not value or key in result:
            raise ValueError(f"invalid plan line {number}: {line!r}")
        result[key] = value
    return result


def expected_execution(
    manifest: Mapping[str, object], *, chunk_limit: int | None = None,
    execution_plan: str = "head-layer",
) -> tuple[list[tuple], list[tuple]]:
    events = expected_event_stream(
        manifest, chunk_limit=chunk_limit, execution_plan=execution_plan
    )
    htp = [event[1:] for event in events if event[0] == "HTP"]
    kv = [event[1:] for event in events if event[0] == "KV"]
    return htp, kv


def expected_event_stream(
    manifest: Mapping[str, object], *, chunk_limit: int | None = None,
    execution_plan: str = "head-layer",
) -> list[tuple]:
    """Return the exact CPU-KV/HTP interleaving required by the native runner."""

    model = manifest["model"]
    schedule = manifest["schedule"]
    graphs = manifest["graphs"]
    profile = manifest_execution_profile(manifest)
    steps = execution_steps(manifest, chunk_limit=chunk_limit)
    events: list[tuple] = []
    prior = 0
    for step, rows in steps:
        shape = (
            "prefill"
            if profile == EXECUTION_PROFILE_CHUNK_PPL_128 or step == "prefill"
            else "decode"
        )
        for layer in range(int(model["num_hidden_layers"])):
            if execution_plan in DECODER_LAYER_PLANS:
                events.append((
                    "HTP", step, str(layer), "decoder_layer",
                    decoder_layer_graph_name(layer, rows, execution_plan),
                ))
                events.append(("KV", step, layer, prior, prior + rows))
                continue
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


def verify_device_log(
    manifest: Mapping[str, object],
    log: str,
    *,
    expected_kv_mode: str | None = None,
    expected_output_dir: str | None = None,
    chunk_limit: int | None = None,
    execution_plan: str = "head-layer",
) -> dict[str, object]:
    validate_full_model_manifest(manifest)
    lines = log.splitlines()
    # This exact native timing token is not a fallback, including inside an
    # explicitly numbered benchmark replay. Remove only the token/prefix,
    # never its payload: HOST_ anywhere else still invalidates the evidence.
    def fallback_payload(line: str) -> str:
        return re.sub(r"^BENCH_REPLAY_LOG iteration=[0-9]+ DECODER_HOST_TIMING ", "",
                      line) if line.startswith("BENCH_REPLAY_LOG ") else line.removeprefix("DECODER_HOST_TIMING ")

    if any("HOST_" in fallback_payload(line) for line in lines):
        raise RuntimeError("device log contains a forbidden HOST_ fallback marker")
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
    mmap_matches = [
        match for line in lines if (match := _CONTEXT_MMAP_RE.fullmatch(line))
    ]
    shards = manifest["context_shards"]
    if execution_plan in DECODER_LAYER_PLANS:
        if (manifest_execution_profile(manifest) != EXECUTION_PROFILE_CHUNK_PPL_128
                or manifest_weight_profile(manifest) != WEIGHT_PROFILE_ALL_FP16
                or expected_kv_mode != "tq4-lm-wht"):
            raise ValueError("decoder-layer requires FP16 chunk128 TQ4 execution")
        lm_key = lm_head_graph_key("prefill")
        shards = [shard for shard in shards if lm_key in shard["graph_keys"]]
        if len(shards) != 1 or shards[0]["graph_keys"] != [lm_key]:
            raise ValueError("decoder-layer requires one isolated LM-head context")
        shards = [{**shards[0], "index": 0}]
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
    expected_mmaps = [
        (int(shard["index"]), int(shard["context_bytes"]), pid) for shard in shards
    ]
    actual_mmaps = [
        tuple(int(match.group(i)) for i in range(1, 4)) for match in mmap_matches
    ]
    if actual_mmaps != expected_mmaps:
        raise RuntimeError(f"file-backed context mmap markers differ: {actual_mmaps}")
    graph_count = sum(len(shard["graph_keys"]) for shard in shards)
    all_ready = (
        f"FULL_MODEL_CONTEXTS_READY count={len(shards)} graphs={graph_count} pid={pid}"
    )
    if lines.count(all_ready) != 1:
        raise RuntimeError("full context inventory was not ready exactly once")
    resident_matches = [
        match for line in lines if (match := _RESIDENT_RE.fullmatch(line))
    ]
    expected_context_bytes = sum(int(shard["context_bytes"]) for shard in shards)
    if (
        len(resident_matches) != 1
        or int(resident_matches[0].group(1)) <= 0
        or int(resident_matches[0].group(2)) != expected_context_bytes
        or int(resident_matches[0].group(4)) != pid
    ):
        raise RuntimeError("resident context/weight marker is missing or uses another PID")
    resident = resident_matches[0].group(0)
    phase7_mode_lines = [
        line for line in lines if line.startswith("PHASE7_MODE ")
    ]
    if len(phase7_mode_lines) > 1:
        raise RuntimeError("expected at most one PHASE7_MODE marker")
    performance_mode = bool(phase7_mode_lines)
    _validate_chunk_limit(manifest, chunk_limit)
    expected_steps = execution_steps(manifest, chunk_limit=chunk_limit)
    expected_htp, expected_kv = expected_execution(
        manifest, chunk_limit=chunk_limit, execution_plan=execution_plan
    )
    verified_htp_calls = 0
    verified_kv_commits = 0
    if performance_mode:
        mode_match = _PHASE7_MODE_RE.fullmatch(phase7_mode_lines[0])
        if mode_match is None:
            raise RuntimeError(
                "performance execution requires one exact PHASE7_MODE performance=1 marker"
            )
        if manifest_execution_profile(manifest) != EXECUTION_PROFILE_PHASE2_DEFAULT:
            raise RuntimeError("chunk PPL execution cannot use Phase-7 performance mode")
        if (
            int(mode_match.group(1)) != expected_steps[0][1]
            or int(mode_match.group(2)) != len(expected_steps) - 1
            or int(mode_match.group(5)) != pid
        ):
            raise RuntimeError("PHASE7_MODE schedule/PID differs from the manifest")

        phase7_step_lines = [
            line for line in lines if line.startswith("PHASE7_STEP ")
        ]
        if len(phase7_step_lines) != len(expected_steps):
            raise RuntimeError(
                "performance execution PHASE7_STEP count differs from the manifest"
            )
        layer_count = int(manifest["model"]["num_hidden_layers"])
        required_counts = {
            "projection_calls": 4 * layer_count,
            "mlp_calls": 3 * layer_count,
            "lm_head_calls": 1,
            "attention_calls": layer_count,
        }
        attention_backends: set[str] = set()
        for line, (expected_step, expected_rows) in zip(
            phase7_step_lines, expected_steps, strict=True
        ):
            fields = _phase7_step_fields(line)
            required = {
                "step",
                "rows",
                "duration_ns",
                "attention_backend",
                "pid",
                *required_counts,
            }
            missing = sorted(required - fields.keys())
            if missing:
                raise RuntimeError(
                    f"PHASE7_STEP is missing execution fields: {missing}"
                )
            try:
                actual_rows = int(fields["rows"])
                duration_ns = int(fields["duration_ns"])
                actual_pid = int(fields["pid"])
                actual_counts = {
                    key: int(fields[key]) for key in required_counts
                }
            except ValueError as error:
                raise RuntimeError("PHASE7_STEP execution fields must be integers") from error
            if (
                fields["step"] != expected_step
                or actual_rows != expected_rows
                or duration_ns <= 0
                or actual_pid != pid
                or actual_counts != required_counts
            ):
                raise RuntimeError(
                    "PHASE7_STEP schedule/call-count/PID differs from the decoder plan"
                )
            backend = fields["attention_backend"]
            if backend not in ("cpu", "htp"):
                raise RuntimeError("PHASE7_STEP attention backend is unsupported")
            attention_backends.add(backend)
            verified_htp_calls += (
                actual_counts["projection_calls"]
                + actual_counts["mlp_calls"]
                + actual_counts["lm_head_calls"]
            )
            verified_kv_commits += actual_counts["attention_calls"]
        if len(attention_backends) != 1:
            raise RuntimeError("PHASE7_STEP attention backend changes within one run")
        if (
            verified_htp_calls != len(expected_htp)
            or verified_kv_commits != len(expected_kv)
        ):
            raise RuntimeError("Phase-7 aggregate execution differs from the manifest")
    elif any(line.startswith("PHASE7_STEP ") for line in lines):
        raise RuntimeError("PHASE7_STEP marker requires explicit performance mode")

    first_htp = next(
        (i for i, line in enumerate(lines) if line.startswith("HTP_GRAPH ")),
        None,
    )
    # Performance mode suppresses granular graph/KV/logit chatter.  The exact
    # PHASE7_MODE/STEP checks above make this an explicit protocol, never an
    # inference from missing HTP_GRAPH markers.
    first_execution = first_htp
    if performance_mode:
        first_execution = next(
            (i for i, line in enumerate(lines) if line.startswith("PHASE7_STEP ")),
            None,
        )
    if (
        first_execution is None
        or lines.index(switching_ready) >= first_execution
        or any(
            lines.index(match.group(0)) >= first_execution
            for match in config_matches
        )
        or any(
            lines.index(match.group(0)) >= first_execution for match in mmap_matches
        )
        or lines.index(all_ready) >= first_execution
        or lines.index(resident) >= first_execution
    ):
        raise RuntimeError("execution began before all contexts and weights were resident")

    htp_matches = [match for line in lines if (match := _HTP_RE.fullmatch(line))]
    actual_htp = [
        (match.group(1), match.group(2), match.group(3), match.group(4))
        for match in htp_matches
    ]
    if performance_mode:
        if htp_matches:
            raise RuntimeError(
                "performance execution mixed PHASE7_STEP and HTP_GRAPH markers"
            )
    else:
        if actual_htp != expected_htp:
            raise RuntimeError(
                "HTP graph execution order differs from the decoder plan; "
                f"expected exactly {len(expected_htp)} calls"
            )
        if len(actual_htp) != len(expected_htp) or any(
            int(match.group(5)) != pid for match in htp_matches
        ):
            raise RuntimeError(
                f"HTP execution did not contain exactly {len(expected_htp)} calls in one PID"
            )
        verified_htp_calls = len(actual_htp)
    weight_profile = manifest_weight_profile(manifest)
    if weight_profile == WEIGHT_PROFILE_ALL_FP16:
        transport_ready = (
            f"FP16_TRANSPORT_READY abi={FULL_MODEL_FP16_ACTIVATION_TRANSPORT_ABI} "
            "method=direct_ieee_fp16 rounding=IEEE_RNE calibration=none "
            f"pid={pid}"
        )
        if lines.count(transport_ready) != 1:
            raise RuntimeError("FP16 direct transport readiness marker is missing")
        if any(_A16_SUMMARY_RE.fullmatch(line) for line in lines):
            raise RuntimeError("FP16 execution emitted an A16 saturation summary")
    else:
        transport_ready = (
            f"A16_TRANSPORT_READY abi={FULL_MODEL_ACTIVATION_TRANSPORT_ABI} "
            "method=per_row_absmax normalized_absmax=1 "
            f"calibration_range_guard={ACTIVATION_RANGE_GUARD:g} pid={pid}"
        )
        if lines.count(transport_ready) != 1:
            raise RuntimeError("A16 row transport readiness marker is missing")
        saturation_matches = [
            match for line in lines if (match := _A16_SUMMARY_RE.fullmatch(line))
        ]
        if len(saturation_matches) != 1:
            raise RuntimeError("expected exactly one A16 saturation summary")
        saturation = tuple(int(saturation_matches[0].group(index)) for index in range(1, 7))
        if saturation != (len(expected_htp), 0, 0, 0, 0, pid):
            raise RuntimeError(f"A16 activation saturation gate failed: {saturation}")
    kv_matches = [match for line in lines if (match := _KV_RE.fullmatch(line))]
    actual_kv = [
        (match.group(1), int(match.group(2)), int(match.group(3)), int(match.group(4)))
        for match in kv_matches
    ]
    if performance_mode:
        if kv_matches:
            raise RuntimeError(
                "performance execution emitted granular KV_LAYER_COMMIT markers"
            )
    else:
        if actual_kv != expected_kv or any(
            int(match.group(5)) != pid for match in kv_matches
        ):
            raise RuntimeError("decoder KV transition order/state differs")
        verified_kv_commits = len(actual_kv)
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
    if not performance_mode and actual_events != expected_event_stream(
        manifest, chunk_limit=chunk_limit, execution_plan=execution_plan
    ):
        raise RuntimeError("HTP and CPU KV events are not interleaved in decoder execution order")

    logits_matches = [match for line in lines if (match := _LOGITS_RE.fullmatch(line))]
    actual_logits = [
        (match.group(1), int(match.group(2)), int(match.group(3)), int(match.group(4)))
        for match in logits_matches
    ]
    expected_logits = [
        (step, rows, int(manifest["model"]["vocab_size"]), 1) for step, rows in expected_steps
    ]
    if performance_mode:
        if logits_matches:
            raise RuntimeError(
                "performance execution emitted correctness FULL_MODEL_LOGITS markers"
            )
    elif actual_logits != expected_logits or any(
        int(match.group(6)) != pid for match in logits_matches
    ):
        raise RuntimeError("device logits markers differ in shape/finiteness/PID")

    chunk_report = None
    chunk_canary_report = None
    if manifest_execution_profile(manifest) == EXECUTION_PROFILE_CHUNK_PPL_128:
        if expected_kv_mode not in ("fp16", "tq4-lm-wht"):
            raise ValueError("chunk log verification requires one explicit KV mode")
        if not expected_output_dir or "/" in expected_output_dir:
            raise ValueError("chunk log verification requires one safe output directory")
        if chunk_limit is not None:
            forbidden_ppl = any(
                line.startswith(
                    ("CHUNK_PPL_MODE ", "CHUNK_PPL_LOGITS ", "CHUNK_PPL_SUMMARY ")
                )
                for line in lines
            )
            if forbidden_ppl:
                raise RuntimeError(
                    "bounded chunk diagnostic must not emit a chunk PPL marker"
                )
            mode_matches = [
                match
                for line in lines
                if (match := _CHUNK_CANARY_MODE_RE.fullmatch(line))
            ]
            expected_mode = (
                EXECUTION_PROFILE_CHUNK_PPL_128,
                CHUNK_PPL_ROWS,
                1,
                CHUNK_PPL_ROWS,
                CHUNK_PPL_ROWS - 1,
                pid,
            )
            actual_modes = [
                (
                    match.group(1),
                    *(int(match.group(index)) for index in range(2, 7)),
                )
                for match in mode_matches
            ]
            if actual_modes != [expected_mode]:
                raise RuntimeError(
                    f"bounded chunk diagnostic mode marker differs: {actual_modes}"
                )

            logits_matches_canary = [
                match
                for line in lines
                if (match := _CHUNK_CANARY_LOGITS_RE.fullmatch(line))
            ]
            actual_canary_logits = [
                (
                    match.group(1),
                    *(int(match.group(index)) for index in range(2, 8)),
                    match.group(8),
                    match.group(9),
                    int(match.group(10)),
                )
                for match in logits_matches_canary
            ]
            expected_canary_logits = [
                (
                    "chunk_000",
                    0,
                    0,
                    CHUNK_PPL_ROWS,
                    CHUNK_PPL_ROWS - 1,
                    1,
                    CHUNK_PPL_ROWS,
                    f"{expected_output_dir}/chunk_000_logits.f32",
                    expected_kv_mode,
                    pid,
                )
            ]
            if actual_canary_logits != expected_canary_logits:
                raise RuntimeError(
                    "bounded chunk diagnostic row/target/path marker differs"
                )

            summary_matches = [
                match
                for line in lines
                if (match := _CHUNK_CANARY_SUMMARY_RE.fullmatch(line))
            ]
            actual_summaries = [
                (
                    *(int(match.group(index)) for index in range(1, 6)),
                    match.group(6),
                    int(match.group(7)),
                )
                for match in summary_matches
            ]
            expected_summary = (
                1,
                CHUNK_PPL_ROWS,
                CHUNK_PPL_ROWS - 1,
                CHUNK_PPL_ROWS,
                1,
                expected_kv_mode,
                pid,
            )
            if actual_summaries != [expected_summary]:
                raise RuntimeError(
                    f"bounded chunk diagnostic summary differs: {actual_summaries}"
                )
            chunk_canary_report = {
                "profile": "chunk_canary_1",
                "source_profile": EXECUTION_PROFILE_CHUNK_PPL_128,
                "kv_mode": expected_kv_mode,
                "chunk_size": CHUNK_PPL_ROWS,
                "chunk_limit": 1,
                "input_tokens": CHUNK_PPL_ROWS,
                "diagnostic_target_count": CHUNK_PPL_ROWS - 1,
                "ppl_eligible": False,
            }
        else:
            if any(
                line.startswith(
                    (
                        "CHUNK_CANARY_MODE ",
                        "CHUNK_CANARY_LOGITS ",
                        "CHUNK_CANARY_SUMMARY ",
                    )
                )
                for line in lines
            ):
                raise RuntimeError("full chunk PPL run emitted a canary marker")
            mode_matches = [
                match for line in lines if (match := _CHUNK_PPL_MODE_RE.fullmatch(line))
            ]
            expected_mode = (
                EXECUTION_PROFILE_CHUNK_PPL_128,
                CHUNK_PPL_ROWS,
                CHUNK_PPL_CHUNKS,
                CHUNK_PPL_INPUT_TOKENS,
                CHUNK_PPL_TARGETS,
                CHUNK_PPL_ROWS - 1,
                pid,
            )
            actual_modes = [
                (
                    match.group(1),
                    *(int(match.group(index)) for index in range(2, 8)),
                )
                for match in mode_matches
            ]
            if actual_modes != [expected_mode]:
                raise RuntimeError(f"chunk PPL mode marker differs: {actual_modes}")

            chunk_matches = [
                match
                for line in lines
                if (match := _CHUNK_PPL_LOGITS_RE.fullmatch(line))
            ]
            expected_chunk_logits = []
            for index in range(CHUNK_PPL_CHUNKS):
                position = index * CHUNK_PPL_ROWS
                scored_rows = (
                    CHUNK_PPL_ROWS
                    if index + 1 < CHUNK_PPL_CHUNKS
                    else CHUNK_PPL_ROWS - 1
                )
                expected_chunk_logits.append(
                    (
                        f"chunk_{index:03d}",
                        index,
                        position,
                        CHUNK_PPL_ROWS,
                        scored_rows,
                        position + 1,
                        position + 1 + scored_rows,
                        f"{expected_output_dir}/chunk_{index:03d}_logits.f32",
                        expected_kv_mode,
                        pid,
                    )
                )
            actual_chunk_logits = [
                (
                    match.group(1),
                    *(int(match.group(index)) for index in range(2, 8)),
                    match.group(8),
                    match.group(9),
                    int(match.group(10)),
                )
                for match in chunk_matches
            ]
            if actual_chunk_logits != expected_chunk_logits:
                raise RuntimeError("chunk PPL scored-row/target/path markers differ")

            summary_matches = [
                match
                for line in lines
                if (match := _CHUNK_PPL_SUMMARY_RE.fullmatch(line))
            ]
            actual_summaries = [
                (
                    *(int(match.group(index)) for index in range(1, 6)),
                    match.group(6),
                    int(match.group(7)),
                )
                for match in summary_matches
            ]
            expected_summary = (
                CHUNK_PPL_CHUNKS,
                CHUNK_PPL_INPUT_TOKENS,
                CHUNK_PPL_TARGETS,
                CHUNK_PPL_INPUT_TOKENS,
                1,
                expected_kv_mode,
                pid,
            )
            if actual_summaries != [expected_summary]:
                raise RuntimeError(f"chunk PPL summary marker differs: {actual_summaries}")
            chunk_report = {
                "profile": EXECUTION_PROFILE_CHUNK_PPL_128,
                "kv_mode": expected_kv_mode,
                "chunk_size": CHUNK_PPL_ROWS,
                "chunks": CHUNK_PPL_CHUNKS,
                "input_tokens": CHUNK_PPL_INPUT_TOKENS,
                "target_count": CHUNK_PPL_TARGETS,
                "scored_rows": [
                    CHUNK_PPL_ROWS
                    for _ in range(CHUNK_PPL_CHUNKS - 1)
                ]
                + [CHUNK_PPL_ROWS - 1],
            }
    elif any(
        line.startswith(
            (
                "CHUNK_PPL_MODE ",
                "CHUNK_PPL_LOGITS ",
                "CHUNK_PPL_SUMMARY ",
                "CHUNK_CANARY_MODE ",
                "CHUNK_CANARY_LOGITS ",
                "CHUNK_CANARY_SUMMARY ",
            )
        )
        for line in lines
    ):
        raise RuntimeError("legacy Phase-5 execution emitted an unexpected chunk PPL marker")
    if lines.count(f"FULL_MODEL_OK pid={pid}") != 1:
        raise RuntimeError("full model runner did not report success exactly once")
    result = {
        "pid": pid,
        "contexts": len(context_matches),
        "file_backed_context_mmaps": len(mmap_matches),
        "persistent_context_configs": len(config_matches),
        "graphs_resident": graph_count,
        "htp_calls": verified_htp_calls,
        "kv_commits": verified_kv_commits,
        "performance": performance_mode,
        "execution_evidence": (
            "phase7_step_aggregate" if performance_mode else "granular_markers"
        ),
        "htp_graph_markers": len(htp_matches),
        "kv_commit_markers": len(kv_matches),
        "logits_steps": [match.group(1) for match in logits_matches],
        "a16_saturation": {
            "input_low": 0,
            "input_high": 0,
            "output_low": 0,
            "output_high": 0,
        },
        "host_fallback": False,
    }
    if chunk_report is not None:
        result["chunk_ppl"] = chunk_report
    if chunk_canary_report is not None:
        result["chunk_canary"] = chunk_canary_report
    return result


def verify_pulled_outputs(
    manifest: Mapping[str, object],
    output_dir: str | Path,
    cache_path: str | Path,
    *,
    kv_mode: str,
    kv_capacity: str = "plan",
    chunk_limit: int | None = None,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    vocab = int(manifest["model"]["vocab_size"])
    _validate_chunk_limit(manifest, chunk_limit)
    steps = execution_steps(manifest, chunk_limit=chunk_limit)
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
        outputs[step].update(
            {
                "path": path.name,
                "sha256": sha256_file(path),
            }
        )
    expected_tokens = execution_input_tokens(manifest, chunk_limit=chunk_limit)
    if kv_mode == "fp16":
        # Import lazily: correctness owns the production F16KVD1 parser and
        # imports these full-model contracts itself.
        from .correctness import inspect_fp16_device_kv_cache

        cache = inspect_fp16_device_kv_cache(
            cache_path,
            manifest["device_kv_interface"],
            expected_tokens=expected_tokens,
            # A bounded chunk canary commits fewer tokens but deliberately
            # keeps the production schedule-sized allocation so the same
            # persistent plane handles/model geometry are exercised.
            expected_capacity=execution_input_tokens(manifest),
        )
    elif kv_mode == "tq4-lm-wht":
        cache = inspect_device_kv_cache(
            cache_path,
            runtime_kv_interface(
                manifest, kv_mode=kv_mode, kv_capacity=kv_capacity
            ),
        )
    else:
        raise ValueError(f"unsupported pulled-output KV mode: {kv_mode}")
    if cache["sequence_lengths"] != [expected_tokens] * int(manifest["model"]["num_hidden_layers"]):
        raise ValueError("not every device KV layer reached the final sequence length")
    cache_path = Path(cache_path)
    if chunk_limit is not None:
        expected_inventory = {
            *(f"{step}_logits.f32" for step, _rows in steps),
            cache_path.name,
        }
        actual_inventory = {
            path.relative_to(output_dir).as_posix()
            for path in output_dir.rglob("*")
            if path.is_file()
        }
        if actual_inventory != expected_inventory:
            raise ValueError(
                "bounded chunk diagnostic output inventory differs: "
                f"actual={sorted(actual_inventory)} "
                f"expected={sorted(expected_inventory)}"
            )
    return {
        "outputs": outputs,
        "cache": cache,
        "cache_artifact": {
            "path": cache_path.name,
            "bytes": cache_path.stat().st_size,
            "sha256": sha256_file(cache_path),
        },
    }


def stage_file_hashes(stage_dir: str | Path) -> dict[str, str]:
    root = Path(stage_dir)
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "stage_provenance.json"
    }


def expected_stage_files(num_layers: int = EXPECTED_NUM_LAYERS) -> set[str]:
    if num_layers <= 0:
        raise ValueError("stage layer count must be positive")
    files = {
        "turboquant_full_model",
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
    decoder_contexts = (num_layers + LAYERS_PER_CONTEXT - 1) // LAYERS_PER_CONTEXT
    files.update(
        f"contexts/decoder_{index:02d}.SM8850.bin"
        for index in range(decoder_contexts)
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
    files.update(
        f"static/layers/{layer:03d}/{name}.f32"
        for layer in range(num_layers)
        for name in static_names
    )
    return files


def optional_stage_files() -> set[str]:
    """Stage artifacts required only by --kv-append-backend htp.

    The HTP KV-append adapter needs its op package (ARM prepare + V81 skel)
    and the four append model libraries.  They are optional: a cpu-backend
    stage stays byte-for-byte minimal without them, and a stage carrying them
    must carry the complete set.
    """

    return {
        "kv_append/libOpPkgExample_arm.so",
        "kv_append/libOpPkgExample_v81skel.so",
        "kv_append/libqnn_tqkv_decode.so",
        "kv_append/libqnn_tq4_decode.so",
        # Prefill append models are row-shape specific: r16 serves the default
        # prefill+decode profile, r128 the chunk_ppl_128 profile.
        "kv_append/libqnn_tqkv_prefill_r16.so",
        "kv_append/libqnn_tq4_prefill_r16.so",
        "kv_append/libqnn_tqkv_prefill_r128.so",
        "kv_append/libqnn_tq4_prefill_r128.so",
    }


def optional_shared_htp_stage_files() -> set[str]:
    """Files shared by append and attention adapters in the process cwd."""

    return {"libOpPkgExample_v81skel.so"}


def optional_attention_stage_files() -> set[str]:
    """Stage artifacts required only by ``--attention-backend htp``.

    Models are row-shape specific and model-geometry specific.  A stage is
    therefore allowed to carry either the default M=16/M=1 pair or the
    chunk-PPL M=128 pair, but never a partial encoding pair.  The stage command
    selects the exact pair for its manifest and copies them under these stable
    runtime names.
    """

    return {
        "kv_attention/attention_build_receipt.json",
        "kv_attention/decoder_build_receipt.json",
        "kv_attention/libOpPkgExample_arm.so",
        "kv_attention/libOpPkgExample_v81skel.so",
        "kv_attention/libqnn_tqattn_fp16_decode.so",
        "kv_attention/libqnn_tqattn_fp16_prefill_r16.so",
        "kv_attention/libqnn_tqattn_fp16_prefill_r128.so",
        "kv_attention/libqnn_tqattn_tq4_decode.so",
        "kv_attention/libqnn_tqattn_tq4_prefill_r16.so",
        "kv_attention/libqnn_tqattn_tq4_prefill_r128.so",
        "kv_attention/libqnn_tqea_layer_fp16_decode.so",
        "kv_attention/libqnn_tqea_layer_fp16_prefill_r16.so",
        "kv_attention/libqnn_tqea_layer_fp16_prefill_r128.so",
        "kv_attention/libqnn_tqea_layer_tq4_decode.so",
        "kv_attention/libqnn_tqea_layer_tq4_prefill_r16.so",
        "kv_attention/libqnn_tqea_layer_tq4_prefill_r128.so",
        "kv_attention/libqnn_tqea_attention_tq4_decode.so",
        "kv_attention/libqnn_tqea_attention_tq4_prefill_r16.so",
        "kv_attention/libqnn_tqea_attention_tq4_prefill_r128.so",
        "kv_attention/libqnn_tqdecoder_decode.so",
        "kv_attention/libqnn_tqdecoder_prefill_r16.so",
        "kv_attention/libqnn_tqdecoder_prefill_r128.so",
    }


def assert_minimal_stage(
    paths: Iterable[str],
    *,
    require_complete: bool = False,
    num_layers: int = EXPECTED_NUM_LAYERS,
) -> None:
    actual = {str(value) for value in paths}
    allowed = expected_stage_files(num_layers)
    decoder_layer_files = {
        f"kv_attention/decoder_layer/decoder_layers_s{shard:03d}_r128.SM8850.bin"
        for shard in range((num_layers + 3) // 4)
    } | {"kv_attention/decoder_layer/decoder_layer_receipt.json"}
    optional_groups = (
        optional_stage_files(), optional_attention_stage_files(), decoder_layer_files,
    )
    shared = optional_shared_htp_stage_files()
    optional = set().union(*optional_groups, shared)
    unexpected = sorted(actual - allowed - optional)
    if unexpected:
        raise ValueError(f"forbidden non-runtime artifact in Phase-5 stage: {unexpected}")
    labels = ("KV-append", "decode-attention", "decoder-layer")
    for label, group in zip(labels, optional_groups):
        present_optional = actual & group
        if present_optional and present_optional != group:
            missing_optional = sorted(group - actual)
            raise ValueError(
                f"Phase-5 stage carries a partial HTP {label} adapter; "
                f"missing={missing_optional}"
            )
    any_adapter = any(actual & group for group in optional_groups)
    if any_adapter and not shared.issubset(actual):
        raise ValueError("HTP adapter stage is missing the process-cwd V81 package")
    if (actual & shared) and not any_adapter:
        raise ValueError("stage carries an orphan process-cwd HTP op package")
    if actual & decoder_layer_files and not optional_attention_stage_files().issubset(actual):
        raise ValueError("decoder-layer stage requires the unified attention adapter")
    if require_complete and actual - optional != allowed:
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
