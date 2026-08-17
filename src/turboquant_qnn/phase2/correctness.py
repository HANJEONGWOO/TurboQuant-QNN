"""Fail-closed Phase-6 correctness contracts for the full S26 model.

This module is intentionally free of Hugging Face, adb, and QAIRT orchestration.
It validates immutable reference/device artifacts and computes row-wise metrics
without allowing a large tensor to hide one bad token or decoder layer.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping, Sequence

import numpy as np

from .full_model import (
    ACTIVATION_RANGE_GUARD,
    DEFAULT_DATASET,
    DEFAULT_DATASET_CONFIG,
    DEFAULT_DATASET_REVISION,
    DEFAULT_PREFILL_TOKENS,
    EXPECTED_NUM_LAYERS,
    FULL_MODEL_ACTIVATION_TRANSPORT_ABI,
    FULL_MODEL_KV_ATTENTION_ABI,
    canonical_json,
    checked_sha256,
    full_model_kv_attention_contract,
    inspect_device_kv_cache,
    sha256_bytes,
    sha256_file,
    validate_dataset_provenance,
    validate_full_model_manifest,
)


PHASE6_SCHEMA = 2
PHASE6_DEVICE_INDEX_SCHEMA = 1
PHASE6_METRICS_SCHEMA = 2
PHASE6_SCOPE = "qwen3_1_7b_s26_end_to_end_correctness"
PHASE6_DECODE_STEPS = 8
PHASE6_POLICIES = ("fp16", "tq4-lm-wht")
PHASE6_MODES = ("teacher", "greedy")
PHASE6_KV_ATTENTION_ABI = FULL_MODEL_KV_ATTENTION_ABI

MIN_COSINE = 0.99
MAX_RELATIVE_RMS = 0.15
MIN_TEACHER_ARGMAX_AGREEMENT = 0.95
MIN_GREEDY_TOKEN_AGREEMENT = 0.90

_DTYPE_BYTES = {
    "IEEE_FLOAT32_LE": 4,
    "IEEE_FLOAT16_LE": 2,
    "INT32_LE": 4,
    "OPAQUE_BYTES": 1,
    "UTF8": 1,
}
_STEP_RE = re.compile(r"prefill|decode_\d{3}\Z")
_SAFE_RELATIVE_RE = re.compile(r"[A-Za-z0-9._/-]+\Z")

_MODE_RE = re.compile(
    r"^FULL_MODEL_MODE kv_mode=(fp16|tq4-lm-wht) token_mode=(teacher|greedy) "
    r"decode_steps=(\d+) dump_intermediates=([01]) "
    r"(?:cpu_attention_algorithm=(two-pass|packed-online) "
    r"attention_shadow_reference=(two-pass|packed-online) "
    r"attention_shadow_sequences=(\S+) )?"
    r"input_ids=(\S+) output_dir=(\S+) cache_path=(\S+) pid=(\d+)$"
)
_KV_READY_RE = re.compile(
    r"^KV_MODE_READY mode=(fp16|tq4-lm-wht) token_mode=(teacher|greedy) "
    r"layers=(\d+) capacity=(\d+) bytes=(\d+) inode=(\d+) path=(\S+) pid=(\d+)$"
)
_KV_READ_RE = re.compile(
    r"^KV_PRIOR_READ step=(\S+) layer=(\d+) mode=(fp16|tq4-lm-wht) "
    r"token_mode=(teacher|greedy) prior_tokens=(\d+) key_vectors=(\d+) "
    r"value_vectors=(\d+) key_bytes=(\d+) value_bytes=(\d+) "
    r"key_checksum=(\d+) value_checksum=(\d+) pid=(\d+)$"
)
_HIDDEN_RE = re.compile(
    r"^LAYER_HIDDEN step=(\S+) layer=(\d+) rows=(\d+) features=(\d+) finite=([01]) "
    r"path=(\S+) mode=(fp16|tq4-lm-wht) token_mode=(teacher|greedy) pid=(\d+)$"
)
_LOGITS_RE = re.compile(
    r"^CORRECTNESS_LOGITS step=(\S+) rows=(\d+) vocab=(\d+) finite=([01]) "
    r"argmax=(-?\d+) path=(\S+) mode=(fp16|tq4-lm-wht) "
    r"token_mode=(teacher|greedy) pid=(\d+)$"
)
_PREDICTION_RE = re.compile(
    r"^TOKEN_PREDICTION step=(\S+) token=(-?\d+) mode=(fp16|tq4-lm-wht) "
    r"token_mode=(teacher|greedy) pid=(\d+)$"
)
_FEEDBACK_RE = re.compile(
    r"^TOKEN_FEEDBACK step=(\S+) input_token=(-?\d+) source=(teacher|argmax) "
    r"previous_step=(\S+) previous_token=(-?\d+) mode=(fp16|tq4-lm-wht) "
    r"token_mode=(teacher|greedy) pid=(\d+)$"
)
_SEQUENCE_RE = re.compile(
    r"^TOKEN_SEQUENCE count=(\d+) path=(\S+) mode=(fp16|tq4-lm-wht) "
    r"token_mode=(teacher|greedy) pid=(\d+)$"
)
_CACHE_SUMMARY_RE = re.compile(
    r"^KV_CACHE_SUMMARY mode=(fp16|tq4-lm-wht) token_mode=(teacher|greedy) "
    r"layers=(\d+) tokens=(\d+) bytes=(\d+) prior_key_vectors=(\d+) "
    r"prior_value_vectors=(\d+) prior_key_bytes=(\d+) prior_value_bytes=(\d+) "
    r"path=(\S+) pid=(\d+)$"
)
_KV_COMMIT_RE = re.compile(
    r"^KV_LAYER_COMMIT step=(\S+) layer=(\d+) before=(\d+) after=(\d+) pid=(\d+)$"
)
_HTP_RE = re.compile(
    r"^HTP_GRAPH step=(\S+) layer=(\d+|lm_head) op=([A-Za-z0-9_]+) "
    r"graph=([A-Za-z_][A-Za-z0-9_]*) pid=(\d+)$"
)
_CONTEXT_CONFIG_RE = re.compile(
    r"^QNN_CONTEXT_CONFIG shard=(\d+) persistent_binary=1 "
    r"memory_limit_hint_mb=512 pid=(\d+)$"
)
_CONTEXT_READY_RE = re.compile(r"^QNN_CONTEXT_READY shard=(\d+) graphs=(\d+) pid=(\d+)$")
_CONTEXT_MMAP_RE = re.compile(
    r"^QNN_CONTEXT_BINARY_MMAP shard=(\d+) bytes=(\d+) advice=dontneed pid=(\d+)$"
)
_RESIDENT_RE = re.compile(
    r"^FULL_MODEL_RESIDENT_READY static_bytes=(\d+) context_bytes=(\d+) "
    r"checksum=(\d+) pid=(\d+)$"
)
_A16_SUMMARY_RE = re.compile(
    r"^A16_SATURATION_SUMMARY calls=(\d+) input_low=(\d+) input_high=(\d+) "
    r"output_low=(\d+) output_high=(\d+) pid=(\d+)$"
)

_FP16_HEADER = struct.Struct("<8s16I11Q32s64s")
_FP16_LAYER_STATE = struct.Struct("<IIQ48s")
_FP16_MAGIC = b"F16KVD1\0"
_FP16_VERSION = 1
_FP16_HEADER_BYTES = 256
_FP16_LAYER_STATE_BYTES = 64
_FP16_ALIGNMENT = 64


@dataclass(frozen=True)
class CorrectnessThresholds:
    min_cosine: float = MIN_COSINE
    max_relative_rms: float = MAX_RELATIVE_RMS
    min_teacher_argmax_agreement: float = MIN_TEACHER_ARGMAX_AGREEMENT
    min_greedy_token_agreement: float = MIN_GREEDY_TOKEN_AGREEMENT

    def __post_init__(self) -> None:
        for name in (
            "min_cosine",
            "max_relative_rms",
            "min_teacher_argmax_agreement",
            "min_greedy_token_agreement",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0.0 <= self.min_cosine <= 1.0:
            raise ValueError("min_cosine must be in [0,1]")
        if not 0.0 <= self.max_relative_rms:
            raise ValueError("max_relative_rms cannot be negative")
        if not 0.0 <= self.min_teacher_argmax_agreement <= 1.0:
            raise ValueError("min_teacher_argmax_agreement must be in [0,1]")
        if not 0.0 <= self.min_greedy_token_agreement <= 1.0:
            raise ValueError("min_greedy_token_agreement must be in [0,1]")

    def to_dict(self) -> dict[str, float]:
        return {
            "min_cosine": self.min_cosine,
            "max_relative_rms": self.max_relative_rms,
            "min_teacher_argmax_agreement": self.min_teacher_argmax_agreement,
            "min_greedy_token_agreement": self.min_greedy_token_agreement,
        }


DEFAULT_THRESHOLDS = CorrectnessThresholds()


def phase6_kv_attention_contract() -> dict[str, object]:
    """Return the Phase-5 semantic contract reused by Phase 6."""

    return full_model_kv_attention_contract()


def phase6_steps(decode_steps: int = PHASE6_DECODE_STEPS) -> tuple[str, ...]:
    if decode_steps != PHASE6_DECODE_STEPS:
        raise ValueError(f"Phase 6 requires exactly {PHASE6_DECODE_STEPS} decode calls")
    return ("prefill",) + tuple(f"decode_{index:03d}" for index in range(decode_steps))


def expected_checkpoint_keys(
    decode_steps: int = PHASE6_DECODE_STEPS,
    layers: int = EXPECTED_NUM_LAYERS,
) -> tuple[str, ...]:
    if layers != EXPECTED_NUM_LAYERS:
        raise ValueError(f"Phase 6 requires exactly {EXPECTED_NUM_LAYERS} layers")
    return tuple(
        f"{step}/layer_{layer:03d}"
        for step in phase6_steps(decode_steps)
        for layer in range(layers)
    )


def case_key(policy: str, token_mode: str) -> str:
    if policy not in PHASE6_POLICIES or token_mode not in PHASE6_MODES:
        raise ValueError(f"unsupported Phase-6 case: {policy}/{token_mode}")
    return f"{policy}/{token_mode}"


def _safe_relative(value: object, *, label: str) -> str:
    text = str(value)
    path = PurePosixPath(text)
    if (
        not text
        or _SAFE_RELATIVE_RE.fullmatch(text) is None
        or path.is_absolute()
        or ".." in path.parts
        or "." in path.parts
        or "//" in text
    ):
        raise ValueError(f"{label} must be a canonical safe relative path")
    return text


def file_descriptor(
    path: str | Path,
    root: str | Path,
    *,
    dtype: str,
    shape: Sequence[int],
) -> dict[str, object]:
    root_path = Path(root).resolve()
    unresolved = Path(path)
    if unresolved.is_symlink() or not unresolved.is_file():
        raise FileNotFoundError(f"descriptor payload is not a regular file: {unresolved}")
    payload = unresolved.resolve()
    try:
        relative = payload.relative_to(root_path).as_posix()
    except ValueError as error:
        raise ValueError("descriptor payload escapes its artifact root") from error
    if dtype not in _DTYPE_BYTES:
        raise ValueError(f"unsupported descriptor dtype: {dtype}")
    dimensions = [int(value) for value in shape]
    if not dimensions or any(value <= 0 for value in dimensions):
        raise ValueError("descriptor shape dimensions must be positive")
    expected_bytes = math.prod(dimensions) * _DTYPE_BYTES[dtype]
    if payload.stat().st_size != expected_bytes:
        raise ValueError(
            f"payload bytes differ from dtype/shape: {payload.stat().st_size} != {expected_bytes}"
        )
    return {
        "path": _safe_relative(relative, label="descriptor.path"),
        "dtype": dtype,
        "shape": dimensions,
        "bytes": expected_bytes,
        "sha256": sha256_file(payload),
    }


def opaque_file_descriptor(path: str | Path, root: str | Path) -> dict[str, object]:
    payload = Path(path)
    return file_descriptor(
        payload,
        root,
        dtype="OPAQUE_BYTES",
        shape=[payload.stat().st_size],
    )


def verify_descriptor(
    root: str | Path,
    descriptor: Mapping[str, object],
    *,
    label: str,
) -> Path:
    root_path = Path(root).resolve()
    relative = _safe_relative(descriptor.get("path"), label=f"{label}.path")
    path = root_path / relative
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"{label} is missing or not a regular file: {path}")
    resolved = path.resolve()
    try:
        resolved.relative_to(root_path)
    except ValueError as error:
        raise ValueError(f"{label} path escapes its artifact root") from error
    dtype = str(descriptor.get("dtype"))
    if dtype not in _DTYPE_BYTES:
        raise ValueError(f"{label}.dtype is unsupported: {dtype}")
    shape = descriptor.get("shape")
    if not isinstance(shape, list) or not shape or any(
        not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in shape
    ):
        raise ValueError(f"{label}.shape must contain positive integers")
    expected = math.prod(shape) * _DTYPE_BYTES[dtype]
    if int(descriptor.get("bytes", -1)) != expected or resolved.stat().st_size != expected:
        raise RuntimeError(f"{label} byte count differs from its dtype/shape")
    digest = checked_sha256(descriptor.get("sha256"), field=f"{label}.sha256")
    if sha256_file(resolved) != digest:
        raise RuntimeError(f"{label} SHA-256 differs: {resolved}")
    return resolved


def load_descriptor_array(
    root: str | Path,
    descriptor: Mapping[str, object],
    *,
    label: str,
) -> np.ndarray:
    path = verify_descriptor(root, descriptor, label=label)
    dtype_name = str(descriptor["dtype"])
    numpy_dtype = {
        "IEEE_FLOAT32_LE": "<f4",
        "IEEE_FLOAT16_LE": "<f2",
        "INT32_LE": "<i4",
        "OPAQUE_BYTES": "u1",
        "UTF8": "u1",
    }[dtype_name]
    values = np.fromfile(path, dtype=numpy_dtype)
    return values.reshape(tuple(int(value) for value in descriptor["shape"]))


def per_row_metrics(reference: np.ndarray, actual: np.ndarray) -> dict[str, object]:
    expected = np.asarray(reference)
    observed = np.asarray(actual)
    if expected.shape != observed.shape or expected.ndim < 1 or expected.size == 0:
        raise ValueError(
            f"metric tensors must have one identical non-empty shape: "
            f"{expected.shape} != {observed.shape}"
        )
    expected = expected.astype(np.float64, copy=False).reshape(-1, expected.shape[-1])
    observed = observed.astype(np.float64, copy=False).reshape(-1, observed.shape[-1])
    if not np.isfinite(expected).all() or not np.isfinite(observed).all():
        raise ValueError("metric tensors contain NaN or Inf")
    difference = observed - expected
    expected_norm = np.linalg.norm(expected, axis=1)
    observed_norm = np.linalg.norm(observed, axis=1)
    if np.any(expected_norm == 0.0) or np.any(observed_norm == 0.0):
        raise ValueError("metric tensor contains a zero-norm row")
    denominator = expected_norm * observed_norm
    cosine = np.divide(
        np.sum(expected * observed, axis=1),
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0.0,
    )
    reference_rms = np.sqrt(np.mean(np.square(expected), axis=1))
    error_rms = np.sqrt(np.mean(np.square(difference), axis=1))
    relative_rms = error_rms / np.maximum(reference_rms, 1.0e-12)
    max_absolute = np.max(np.abs(difference), axis=1)
    return {
        "rows": int(expected.shape[0]),
        "features": int(expected.shape[1]),
        "cosine_mean": float(np.mean(cosine)),
        "cosine_min": float(np.min(cosine)),
        "relative_rms_mean": float(np.mean(relative_rms)),
        "relative_rms_max": float(np.max(relative_rms)),
        "max_absolute": float(np.max(max_absolute)),
        "finite": True,
    }


def argmax_agreement_metrics(reference: np.ndarray, actual: np.ndarray) -> dict[str, object]:
    expected = np.asarray(reference)
    observed = np.asarray(actual)
    if expected.shape != observed.shape or expected.ndim < 1 or expected.size == 0:
        raise ValueError("argmax tensors must have one identical non-empty shape")
    if not np.isfinite(expected).all() or not np.isfinite(observed).all():
        raise ValueError("argmax tensors contain NaN or Inf")
    expected_ids = np.argmax(expected.reshape(-1, expected.shape[-1]), axis=-1)
    observed_ids = np.argmax(observed.reshape(-1, observed.shape[-1]), axis=-1)
    matches = expected_ids == observed_ids
    return {
        "count": int(matches.size),
        "matches": int(np.count_nonzero(matches)),
        "agreement": float(np.mean(matches)),
    }


def token_agreement_metrics(reference: np.ndarray, actual: np.ndarray) -> dict[str, object]:
    expected = np.asarray(reference)
    observed = np.asarray(actual)
    if expected.ndim != 1 or observed.ndim != 1 or expected.size == 0:
        raise ValueError("token sequences must be non-empty rank-1 arrays")
    if expected.shape != observed.shape:
        raise ValueError(f"token sequence lengths differ: {expected.size} != {observed.size}")
    if not np.issubdtype(expected.dtype, np.integer) or not np.issubdtype(
        observed.dtype, np.integer
    ):
        raise TypeError("token sequences must use an integer dtype")
    matches = expected == observed
    mismatch = np.flatnonzero(~matches)
    exact_prefix = int(mismatch[0]) if mismatch.size else int(matches.size)
    return {
        "count": int(matches.size),
        "matches": int(np.count_nonzero(matches)),
        "agreement": float(np.mean(matches)),
        "exact_prefix": exact_prefix,
        "exact_match": bool(np.all(matches)),
    }


def _validate_dataset_binding(manifest: Mapping[str, object]) -> None:
    provenance = manifest.get("dataset_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Phase-6 dataset_provenance is missing")
    calibration = provenance.get("calibration")
    evaluation = provenance.get("evaluation")
    if not isinstance(calibration, Mapping) or not isinstance(evaluation, Mapping):
        raise ValueError("Phase-6 train/test provenance is incomplete")
    validate_dataset_provenance({"calibration": calibration, "evaluation": evaluation})
    expected_dataset = {
        "dataset": DEFAULT_DATASET,
        "config": DEFAULT_DATASET_CONFIG,
        "revision": DEFAULT_DATASET_REVISION,
    }
    for label, value, split in (
        ("calibration", calibration, "train"),
        ("evaluation", evaluation, "test"),
    ):
        if any(value.get(field) != expected for field, expected in expected_dataset.items()):
            raise ValueError(f"Phase-6 {label} dataset pin differs")
        if value.get("split") != split:
            raise ValueError(f"Phase-6 {label} split must be {split}")


def validate_correctness_manifest(
    manifest: Mapping[str, object],
    phase5_manifest: Mapping[str, object],
    artifact_root: str | Path | None = None,
) -> None:
    validate_full_model_manifest(phase5_manifest)
    if int(manifest.get("schema_version", -1)) != PHASE6_SCHEMA:
        raise ValueError("unsupported Phase-6 correctness schema")
    if manifest.get("scope") != PHASE6_SCOPE:
        raise ValueError("manifest scope is not Phase-6 correctness")
    if manifest.get("model") != phase5_manifest["model"]:
        raise ValueError("Phase-6 model differs from the Phase-5 deployment")
    phase5 = manifest.get("phase5")
    if not isinstance(phase5, Mapping):
        raise ValueError("Phase-5 source binding is missing")
    phase5_identity = checked_sha256(
        phase5.get("manifest_sha256"), field="phase5.manifest_sha256"
    )
    if phase5_identity != sha256_bytes(canonical_json(phase5_manifest)):
        raise ValueError("Phase-5 manifest SHA-256 binding differs")
    if "manifest_file_sha256" in phase5:
        checked_sha256(
            phase5.get("manifest_file_sha256"), field="phase5.manifest_file_sha256"
        )
    if phase5.get("weight_quantization") != phase5_manifest["weight_quantization"]:
        raise ValueError("Phase-6 weight-quantization binding differs")
    schedule = manifest.get("schedule")
    expected_schedule = {
        "batch_size": 1,
        "prefill_tokens": DEFAULT_PREFILL_TOKENS,
        "decode_calls": PHASE6_DECODE_STEPS,
        "teacher_tokens": DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS,
        "prediction_count": PHASE6_DECODE_STEPS + 1,
    }
    if schedule != expected_schedule:
        raise ValueError(f"Phase-6 schedule must be exactly {expected_schedule}")
    if manifest.get("policies") != list(PHASE6_POLICIES):
        raise ValueError("Phase-6 policy order/coverage differs")
    if manifest.get("token_modes") != list(PHASE6_MODES):
        raise ValueError("Phase-6 token-mode order/coverage differs")
    if manifest.get("thresholds") != DEFAULT_THRESHOLDS.to_dict():
        raise ValueError("Phase-6 thresholds were changed from the fixed correctness gate")
    if manifest.get("kv_attention_contract") != phase6_kv_attention_contract():
        raise ValueError("Phase-6 KV attention contract differs")
    if manifest["kv_attention_contract"] != phase5_manifest["kv_attention_contract"]:
        raise ValueError("Phase-6 KV attention contract differs from Phase 5")
    _validate_dataset_binding(manifest)
    evaluation = manifest["dataset_provenance"]["evaluation"]
    input_descriptor = evaluation.get("teacher_input_ids")
    if not isinstance(input_descriptor, Mapping):
        raise ValueError("teacher input descriptor is missing")
    if input_descriptor.get("dtype") != "INT32_LE" or input_descriptor.get("shape") != [24]:
        raise ValueError("Phase-6 teacher input must contain exactly 24 INT32 tokens")

    references = manifest.get("references")
    expected_cases = {
        case_key(policy, mode) for policy in PHASE6_POLICIES for mode in PHASE6_MODES
    }
    if not isinstance(references, Mapping) or set(references) != expected_cases:
        raise ValueError("Phase-6 reference case coverage differs")
    expected_steps = set(phase6_steps())
    expected_layers = set(expected_checkpoint_keys())
    for key in sorted(expected_cases):
        policy, mode = key.split("/")
        case = references[key]
        if not isinstance(case, Mapping) or case.get("policy") != policy or case.get(
            "token_mode"
        ) != mode:
            raise ValueError(f"reference case {key} binding differs")
        logits = case.get("logits")
        layers = case.get("layer_hidden")
        predictions = case.get("predicted_tokens")
        if not isinstance(logits, Mapping) or set(logits) != expected_steps:
            raise ValueError(f"reference case {key} logits coverage differs")
        if not isinstance(layers, Mapping) or set(layers) != expected_layers:
            raise ValueError(f"reference case {key} layer checkpoint coverage differs")
        if not isinstance(predictions, Mapping) or predictions.get("dtype") != "INT32_LE" or (
            predictions.get("shape") != [PHASE6_DECODE_STEPS + 1]
        ):
            raise ValueError(f"reference case {key} predicted-token descriptor differs")
        for step in phase6_steps():
            rows = DEFAULT_PREFILL_TOKENS if step == "prefill" else 1
            descriptor = logits[step]
            if descriptor.get("dtype") != "IEEE_FLOAT32_LE" or descriptor.get("shape") != [
                rows,
                int(manifest["model"]["vocab_size"]),
            ]:
                raise ValueError(f"reference {key}/{step} logits descriptor differs")
        for checkpoint in expected_checkpoint_keys():
            step = checkpoint.partition("/")[0]
            rows = DEFAULT_PREFILL_TOKENS if step == "prefill" else 1
            descriptor = layers[checkpoint]
            if descriptor.get("dtype") != "IEEE_FLOAT32_LE" or descriptor.get("shape") != [
                rows,
                int(manifest["model"]["hidden_size"]),
            ]:
                raise ValueError(f"reference {key}/{checkpoint} descriptor differs")

    if artifact_root is not None:
        seen: set[Path] = set()
        descriptors: list[tuple[str, Mapping[str, object]]] = [
            ("evaluation.teacher_input_ids", input_descriptor)
        ]
        for key, case in references.items():
            descriptors.append((f"references[{key}].predicted_tokens", case["predicted_tokens"]))
            descriptors.extend(
                (f"references[{key}].logits[{step}]", value)
                for step, value in case["logits"].items()
            )
            descriptors.extend(
                (f"references[{key}].layer_hidden[{name}]", value)
                for name, value in case["layer_hidden"].items()
            )
        for label, descriptor in descriptors:
            path = verify_descriptor(artifact_root, descriptor, label=label)
            if path in seen:
                raise ValueError(f"reference descriptors alias one payload: {path}")
            seen.add(path)
        fp16_teacher = references[case_key("fp16", "teacher")]
        tq_teacher = references[case_key("tq4-lm-wht", "teacher")]
        # CURRENT_PACKED routes the newly appended block through each cache
        # policy before attention, including during prefill.  FP16 and TQ4
        # prefill outputs therefore are not required to be byte-identical.
        decode_descriptors = [
            (
                fp16_teacher["logits"][step],
                tq_teacher["logits"][step],
            )
            for step in phase6_steps()[1:]
        ]
        decode_descriptors.extend(
            (
                fp16_teacher["layer_hidden"][checkpoint],
                tq_teacher["layer_hidden"][checkpoint],
            )
            for checkpoint in expected_checkpoint_keys()
            if not checkpoint.startswith("prefill/")
        )
        if all(left["sha256"] == right["sha256"] for left, right in decode_descriptors):
            raise ValueError("FP16/TurboQuant decode artifacts are identical; policy did not switch")


def _expected_htp_events(
    phase5_manifest: Mapping[str, object], decode_steps: int
) -> list[tuple[str, str, str, str]]:
    graphs = phase5_manifest["graphs"]
    result: list[tuple[str, str, str, str]] = []
    for step in phase6_steps(decode_steps):
        shape = "prefill" if step == "prefill" else "decode"
        for layer in range(EXPECTED_NUM_LAYERS):
            for op in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                graph = graphs[f"{shape}/layers/{layer:03d}/{op}"]
                result.append((step, str(layer), op, str(graph["context_graph_name"])))
        graph = graphs[f"{shape}/lm_head"]
        result.append((step, "lm_head", "lm_head", str(graph["context_graph_name"])))
    return result


def verify_device_case_log(
    phase5_manifest: Mapping[str, object],
    log: str,
    *,
    policy: str,
    token_mode: str,
    output_dir: str,
    cache_path: str,
    input_ids: str = "phase6_input_ids.i32",
    teacher_decode_ids: Sequence[int] | None = None,
    decode_steps: int = PHASE6_DECODE_STEPS,
) -> dict[str, object]:
    validate_full_model_manifest(phase5_manifest)
    case_key(policy, token_mode)
    steps = phase6_steps(decode_steps)
    output_dir = _safe_relative(output_dir, label="output_dir")
    cache_path = _safe_relative(cache_path, label="cache_path")
    input_ids = _safe_relative(input_ids, label="input_ids")
    if "HOST_" in log:
        raise RuntimeError("device log contains a forbidden HOST_ fallback marker")
    lines = log.splitlines()
    mode_matches = [match for line in lines if (match := _MODE_RE.fullmatch(line))]
    if len(mode_matches) != 1:
        raise RuntimeError("expected exactly one FULL_MODEL_MODE marker")
    mode = mode_matches[0]
    pid = int(mode.group(11))
    current_mode = mode.group(5) is not None
    cpu_algorithm = mode.group(5) if current_mode else "two-pass"
    shadow_reference = mode.group(6) if current_mode else "two-pass"
    shadow_sequences = mode.group(7) if current_mode else "none"
    expected_mode = (
        policy,
        token_mode,
        decode_steps,
        1,
        input_ids,
        output_dir,
        cache_path,
        pid,
    )
    actual_mode = (
        mode.group(1),
        mode.group(2),
        int(mode.group(3)),
        int(mode.group(4)),
        mode.group(8),
        mode.group(9),
        mode.group(10),
        pid,
    )
    if (
        actual_mode != expected_mode
        or cpu_algorithm != "two-pass"
        or shadow_reference != "two-pass"
        or shadow_sequences != "none"
    ):
        raise RuntimeError(f"FULL_MODEL_MODE differs: {actual_mode}")
    if lines.count(f"FULL_MODEL_PID pid={pid}") != 1:
        raise RuntimeError("Phase-6 run did not use exactly one process")

    switching = (
        "QNN_CONTEXT_SWITCHING_READY persistent_binary=1 memory_limit_hint_mb=512 "
        f"pid={pid}"
    )
    if lines.count(switching) != 1:
        raise RuntimeError("persistent context-switching capability marker is missing")
    config_matches = [
        match for line in lines if (match := _CONTEXT_CONFIG_RE.fullmatch(line))
    ]
    expected_configs = [(index, pid) for index in range(8)]
    actual_configs = [
        (int(match.group(1)), int(match.group(2))) for match in config_matches
    ]
    if actual_configs != expected_configs:
        raise RuntimeError("all eight persistent context configs were not prepared")
    context_matches = [
        match for line in lines if (match := _CONTEXT_READY_RE.fullmatch(line))
    ]
    mmap_matches = [
        match for line in lines if (match := _CONTEXT_MMAP_RE.fullmatch(line))
    ]
    expected_contexts = [
        (int(shard["index"]), len(shard["graph_keys"]), pid)
        for shard in phase5_manifest["context_shards"]
    ]
    actual_contexts = [
        (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        for match in context_matches
    ]
    if actual_contexts != expected_contexts:
        raise RuntimeError("resident QNN context inventory differs")
    expected_mmaps = [
        (int(shard["index"]), int(shard["context_bytes"]), pid)
        for shard in phase5_manifest["context_shards"]
    ]
    actual_mmaps = [
        tuple(int(match.group(index)) for index in range(1, 4))
        for match in mmap_matches
    ]
    if actual_mmaps != expected_mmaps:
        raise RuntimeError("file-backed QNN context mmap inventory differs")
    all_ready = f"FULL_MODEL_CONTEXTS_READY count=8 graphs=394 pid={pid}"
    if lines.count(all_ready) != 1:
        raise RuntimeError("394 graphs were not resident in eight contexts")
    resident_matches = [match for line in lines if (match := _RESIDENT_RE.fullmatch(line))]
    expected_context_bytes = sum(
        int(shard["context_bytes"]) for shard in phase5_manifest["context_shards"]
    )
    if (
        len(resident_matches) != 1
        or int(resident_matches[0].group(1)) <= 0
        or int(resident_matches[0].group(2)) != expected_context_bytes
        or int(resident_matches[0].group(4)) != pid
    ):
        raise RuntimeError("full-model resident weight/context marker differs")

    ready_matches = [match for line in lines if (match := _KV_READY_RE.fullmatch(line))]
    if len(ready_matches) != 1:
        raise RuntimeError("expected exactly one KV_MODE_READY marker")
    ready = ready_matches[0]
    if (
        ready.group(1) != policy
        or ready.group(2) != token_mode
        or int(ready.group(3)) != EXPECTED_NUM_LAYERS
        or int(ready.group(4)) < DEFAULT_PREFILL_TOKENS + decode_steps
        or int(ready.group(5)) <= 0
        or int(ready.group(6)) <= 0
        or ready.group(7) != cache_path
        or int(ready.group(8)) != pid
    ):
        raise RuntimeError("KV_MODE_READY differs from the Phase-6 case")

    htp_matches = [match for line in lines if (match := _HTP_RE.fullmatch(line))]
    htp_events = [tuple(match.group(index) for index in range(1, 5)) for match in htp_matches]
    expected_htp = _expected_htp_events(phase5_manifest, decode_steps)
    if htp_events != expected_htp or any(int(match.group(5)) != pid for match in htp_matches):
        raise RuntimeError("Phase-6 HTP graph execution sequence differs")
    transport_ready = (
        f"A16_TRANSPORT_READY abi={FULL_MODEL_ACTIVATION_TRANSPORT_ABI} "
        "method=per_row_absmax normalized_absmax=1 "
        f"calibration_range_guard={ACTIVATION_RANGE_GUARD:g} pid={pid}"
    )
    if lines.count(transport_ready) != 1:
        raise RuntimeError("Phase-6 A16 row transport readiness marker is missing")
    first_htp = next(index for index, line in enumerate(lines) if line.startswith("HTP_GRAPH "))
    readiness = [switching, all_ready, resident_matches[0].group(0)]
    readiness.extend(match.group(0) for match in config_matches)
    readiness.extend(match.group(0) for match in context_matches)
    readiness.extend(match.group(0) for match in mmap_matches)
    if any(lines.index(marker) >= first_htp for marker in readiness):
        raise RuntimeError("HTP execution began before all contexts and weights were resident")

    commit_matches = [match for line in lines if (match := _KV_COMMIT_RE.fullmatch(line))]
    expected_commits = []
    before = 0
    for step in steps:
        rows = DEFAULT_PREFILL_TOKENS if step == "prefill" else 1
        for layer in range(EXPECTED_NUM_LAYERS):
            expected_commits.append((step, layer, before, before + rows, pid))
        before += rows
    actual_commits = [
        (
            match.group(1),
            int(match.group(2)),
            int(match.group(3)),
            int(match.group(4)),
            int(match.group(5)),
        )
        for match in commit_matches
    ]
    if actual_commits != expected_commits:
        raise RuntimeError("Phase-6 KV commit state/order differs")

    saturation_matches = [
        match for line in lines if (match := _A16_SUMMARY_RE.fullmatch(line))
    ]
    if len(saturation_matches) != 1:
        raise RuntimeError("expected exactly one Phase-6 A16 saturation summary")
    expected_htp_calls = len(expected_htp)
    saturation = tuple(int(saturation_matches[0].group(index)) for index in range(1, 7))
    if saturation != (expected_htp_calls, 0, 0, 0, 0, pid):
        raise RuntimeError(f"Phase-6 A16 activation saturation gate failed: {saturation}")

    read_matches = [match for line in lines if (match := _KV_READ_RE.fullmatch(line))]
    expected_reads = []
    total_vectors = 0
    logical_vector_bytes = 256 if policy == "fp16" else 66
    for decode in range(decode_steps):
        step = f"decode_{decode:03d}"
        prior = DEFAULT_PREFILL_TOKENS + decode
        vectors = prior * int(phase5_manifest["model"]["num_attention_heads"])
        logical_bytes = vectors * logical_vector_bytes
        total_vectors += vectors * EXPECTED_NUM_LAYERS
        for layer in range(EXPECTED_NUM_LAYERS):
            expected_reads.append(
                (
                    step,
                    layer,
                    policy,
                    token_mode,
                    prior,
                    vectors,
                    vectors,
                    logical_bytes,
                    logical_bytes,
                )
            )
    actual_reads = []
    for match in read_matches:
        actual_reads.append(
            (
                match.group(1),
                int(match.group(2)),
                match.group(3),
                match.group(4),
                int(match.group(5)),
                int(match.group(6)),
                int(match.group(7)),
                int(match.group(8)),
                int(match.group(9)),
            )
        )
        if int(match.group(10)) < 0 or int(match.group(11)) < 0 or int(match.group(12)) != pid:
            raise RuntimeError("KV_PRIOR_READ checksum/PID is invalid")
    if actual_reads != expected_reads:
        raise RuntimeError("compressed/exact prior KV was not read for every decode layer")

    hidden_matches = [match for line in lines if (match := _HIDDEN_RE.fullmatch(line))]
    expected_hidden = []
    for step in steps:
        rows = DEFAULT_PREFILL_TOKENS if step == "prefill" else 1
        for layer in range(EXPECTED_NUM_LAYERS):
            expected_hidden.append(
                (
                    step,
                    layer,
                    rows,
                    int(phase5_manifest["model"]["hidden_size"]),
                    1,
                    f"{output_dir}/{step}_layer_{layer:03d}_hidden.f32",
                    policy,
                    token_mode,
                    pid,
                )
            )
    actual_hidden = [
        (
            match.group(1),
            int(match.group(2)),
            int(match.group(3)),
            int(match.group(4)),
            int(match.group(5)),
            match.group(6),
            match.group(7),
            match.group(8),
            int(match.group(9)),
        )
        for match in hidden_matches
    ]
    if actual_hidden != expected_hidden:
        raise RuntimeError("layer hidden checkpoint marker coverage differs")

    logits_matches = [match for line in lines if (match := _LOGITS_RE.fullmatch(line))]
    if len(logits_matches) != len(steps):
        raise RuntimeError("correctness logits marker count differs")
    predictions: list[int] = []
    for match, step in zip(logits_matches, steps):
        rows = DEFAULT_PREFILL_TOKENS if step == "prefill" else 1
        prediction = int(match.group(5))
        if (
            match.group(1) != step
            or int(match.group(2)) != rows
            or int(match.group(3)) != int(phase5_manifest["model"]["vocab_size"])
            or int(match.group(4)) != 1
            or not 0 <= prediction < int(phase5_manifest["model"]["vocab_size"])
            or match.group(6) != f"{output_dir}/{step}_logits.f32"
            or match.group(7) != policy
            or match.group(8) != token_mode
            or int(match.group(9)) != pid
        ):
            raise RuntimeError(f"CORRECTNESS_LOGITS differs for {step}")
        predictions.append(prediction)

    prediction_matches = [
        match for line in lines if (match := _PREDICTION_RE.fullmatch(line))
    ]
    actual_predictions = [
        (match.group(1), int(match.group(2)), match.group(3), match.group(4), int(match.group(5)))
        for match in prediction_matches
    ]
    expected_predictions = [
        (step, token, policy, token_mode, pid) for step, token in zip(steps, predictions)
    ]
    if actual_predictions != expected_predictions:
        raise RuntimeError("TOKEN_PREDICTION sequence differs from logits argmax")

    feedback_matches = [match for line in lines if (match := _FEEDBACK_RE.fullmatch(line))]
    if len(feedback_matches) != decode_steps:
        raise RuntimeError("TOKEN_FEEDBACK count differs")
    if teacher_decode_ids is not None and len(teacher_decode_ids) != decode_steps:
        raise ValueError("teacher_decode_ids must contain exactly eight tokens")
    for decode, match in enumerate(feedback_matches):
        step = f"decode_{decode:03d}"
        previous_step = "prefill" if decode == 0 else f"decode_{decode - 1:03d}"
        input_token = int(match.group(2))
        previous_token = int(match.group(5))
        expected_source = "teacher" if token_mode == "teacher" else "argmax"
        if (
            match.group(1) != step
            or match.group(3) != expected_source
            or match.group(4) != previous_step
            or previous_token != predictions[decode]
            or match.group(6) != policy
            or match.group(7) != token_mode
            or int(match.group(8)) != pid
        ):
            raise RuntimeError(f"TOKEN_FEEDBACK differs for {step}")
        if token_mode == "greedy" and input_token != previous_token:
            raise RuntimeError(f"greedy feedback did not reuse argmax at {step}")
        if token_mode == "teacher" and teacher_decode_ids is not None and (
            input_token != int(teacher_decode_ids[decode])
        ):
            raise RuntimeError(f"teacher feedback token differs at {step}")

    sequence_matches = [match for line in lines if (match := _SEQUENCE_RE.fullmatch(line))]
    if len(sequence_matches) != 1:
        raise RuntimeError("expected exactly one TOKEN_SEQUENCE marker")
    sequence = sequence_matches[0]
    expected_sequence_path = f"{output_dir}/predicted_tokens.i32"
    if (
        int(sequence.group(1)) != decode_steps + 1
        or sequence.group(2) != expected_sequence_path
        or sequence.group(3) != policy
        or sequence.group(4) != token_mode
        or int(sequence.group(5)) != pid
    ):
        raise RuntimeError("TOKEN_SEQUENCE differs")

    summary_matches = [
        match for line in lines if (match := _CACHE_SUMMARY_RE.fullmatch(line))
    ]
    if len(summary_matches) != 1:
        raise RuntimeError("expected exactly one KV_CACHE_SUMMARY marker")
    summary = summary_matches[0]
    total_logical_bytes = total_vectors * logical_vector_bytes
    if (
        summary.group(1) != policy
        or summary.group(2) != token_mode
        or int(summary.group(3)) != EXPECTED_NUM_LAYERS
        or int(summary.group(4)) != DEFAULT_PREFILL_TOKENS + decode_steps
        or int(summary.group(5)) != int(ready.group(5))
        or int(summary.group(6)) != total_vectors
        or int(summary.group(7)) != total_vectors
        or int(summary.group(8)) != total_logical_bytes
        or int(summary.group(9)) != total_logical_bytes
        or summary.group(10) != cache_path
        or int(summary.group(11)) != pid
    ):
        raise RuntimeError("KV_CACHE_SUMMARY differs from prior-cache reads")
    if lines.count(f"FULL_MODEL_OK pid={pid}") != 1:
        raise RuntimeError("Phase-6 native runner did not finish successfully")
    return {
        "pid": pid,
        "policy": policy,
        "token_mode": token_mode,
        "decode_calls": decode_steps,
        "htp_calls": len(htp_matches),
        "file_backed_context_mmaps": len(mmap_matches),
        "kv_commits": len(commit_matches),
        "prior_read_markers": len(read_matches),
        "prior_key_vectors": total_vectors,
        "prior_value_vectors": total_vectors,
        "prior_key_bytes": total_logical_bytes,
        "prior_value_bytes": total_logical_bytes,
        "layer_checkpoints": len(hidden_matches),
        "logits_steps": list(steps),
        "predicted_tokens": predictions,
        "cache_bytes": int(summary.group(5)),
        "cache_inode": int(ready.group(6)),
        "cache_path": cache_path,
        "cache_abi": "fp16-kv-v1" if policy == "fp16" else "tqkv-device-v2",
        "cache_storage_dtype": (
            "IEEE_FLOAT16_LE" if policy == "fp16" else "UINT4_PACKED_WITH_IEEE_FLOAT16_NORM"
        ),
        "a16_saturation": {
            "input_low": 0,
            "input_high": 0,
            "output_low": 0,
            "output_high": 0,
        },
        "host_fallback": False,
    }


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & -alignment


def inspect_fp16_device_kv_cache(
    path: str | Path,
    phase5_interface: Mapping[str, object],
    *,
    expected_tokens: int = DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS,
    expected_capacity: int | None = None,
) -> dict[str, object]:
    """Validate the complete ``F16KVD1`` mmap cache and its committed payload."""

    cache_path = Path(path)
    if cache_path.is_symlink() or not cache_path.is_file():
        raise FileNotFoundError(f"FP16 KV cache is not a regular file: {cache_path}")
    layers = int(phase5_interface["num_layers"])
    heads = int(phase5_interface["num_kv_heads"])
    head_dim = int(phase5_interface["head_dim"])
    max_tokens = expected_tokens if expected_capacity is None else expected_capacity
    if expected_tokens < 0 or max_tokens <= 0 or expected_tokens > max_tokens:
        raise ValueError(
            "FP16 KV expected tokens/capacity are invalid: "
            f"tokens={expected_tokens}, capacity={max_tokens}"
        )
    vector_bytes = head_dim * 2
    state_offset = _FP16_HEADER_BYTES
    key_offset = _align_up(
        state_offset + layers * _FP16_LAYER_STATE_BYTES, _FP16_ALIGNMENT
    )
    head_stride = _align_up(max_tokens * vector_bytes, _FP16_ALIGNMENT)
    layer_stride = heads * head_stride
    value_offset = key_offset + layers * layer_stride
    total_bytes = _align_up(value_offset + layers * layer_stride, _FP16_ALIGNMENT)
    with cache_path.open("rb") as stream:
        raw = stream.read(_FP16_HEADER_BYTES)
        if len(raw) != _FP16_HEADER_BYTES:
            raise ValueError("truncated FP16 KV cache header")
        values = _FP16_HEADER.unpack(raw)
        states = []
        stream.seek(state_offset)
        for layer in range(layers):
            state_raw = stream.read(_FP16_LAYER_STATE_BYTES)
            if len(state_raw) != _FP16_LAYER_STATE_BYTES:
                raise ValueError(f"truncated FP16 KV layer state {layer}")
            states.append(_FP16_LAYER_STATE.unpack(state_raw))
    expected = {
        "magic": _FP16_MAGIC,
        "version": _FP16_VERSION,
        "header_bytes": _FP16_HEADER_BYTES,
        "alignment": _FP16_ALIGNMENT,
        "flags": 3,
        "batch_size": 1,
        "num_layers": layers,
        "num_kv_heads": heads,
        "head_dim": head_dim,
        "max_tokens": max_tokens,
        "packed_width": vector_bytes,
        "projection_dtype": 0x0216,
        "norm_dtype": 0x0216,
        "index_bits": 16,
        "projection_layout": 1,
        "cache_layout": 3,
        "reserved0": 0,
        "layer_state_offset": state_offset,
        "key_indices_offset": key_offset,
        "key_norms_offset": 0,
        "value_indices_offset": value_offset,
        "value_norms_offset": 0,
        "index_head_stride": head_stride,
        "index_layer_stride": layer_stride,
        "norm_head_stride": 0,
        "norm_layer_stride": 0,
        "total_bytes": total_bytes,
        "abi_id": str(phase5_interface["abi_id"]),
    }
    actual = {
        "magic": values[0],
        "version": values[1],
        "header_bytes": values[2],
        "alignment": values[3],
        "flags": values[4],
        "batch_size": values[5],
        "num_layers": values[6],
        "num_kv_heads": values[7],
        "head_dim": values[8],
        "max_tokens": values[9],
        "packed_width": values[10],
        "projection_dtype": values[11],
        "norm_dtype": values[12],
        "index_bits": values[13],
        "projection_layout": values[14],
        "cache_layout": values[15],
        "reserved0": values[16],
        "layer_state_offset": values[17],
        "key_indices_offset": values[18],
        "key_norms_offset": values[19],
        "value_indices_offset": values[20],
        "value_norms_offset": values[21],
        "index_head_stride": values[22],
        "index_layer_stride": values[23],
        "norm_head_stride": values[24],
        "norm_layer_stride": values[25],
        "total_bytes": values[26],
        "abi_id": values[28].hex(),
    }
    if actual != expected:
        differences = {
            key: {"expected": expected[key], "actual": actual[key]}
            for key in expected
            if expected[key] != actual[key]
        }
        raise ValueError(f"FP16 KV cache header mismatch: {differences}")
    if cache_path.stat().st_size != total_bytes:
        raise ValueError(
            f"FP16 KV file has {cache_path.stat().st_size} bytes, expected {total_bytes}"
        )
    generation = int(values[27])
    sequence_lengths = []
    layer_generations = []
    for layer, state in enumerate(states):
        committed, reserved, layer_generation, reserved_bytes = state
        if committed != expected_tokens:
            raise ValueError(
                f"FP16 KV layer {layer} committed {committed}, expected {expected_tokens}"
            )
        if reserved != 0 or any(reserved_bytes) or layer_generation > generation:
            raise ValueError(f"FP16 KV layer {layer} metadata is corrupt")
        sequence_lengths.append(committed)
        layer_generations.append(layer_generation)
    if any(values[29]):
        raise ValueError("FP16 KV header reserved bytes are non-zero")

    mapping = np.memmap(cache_path, dtype="u1", mode="r")
    try:
        for plane in (key_offset, value_offset):
            for layer in range(layers):
                for head in range(heads):
                    offset = plane + layer * layer_stride + head * head_stride
                    payload = np.ndarray(
                        shape=(expected_tokens, head_dim),
                        dtype="<f2",
                        buffer=mapping,
                        offset=offset,
                    )
                    if not np.isfinite(payload).all():
                        raise ValueError(
                            f"FP16 KV payload contains NaN/Inf at layer={layer} head={head}"
                        )
    finally:
        del mapping
    return {
        **{key: value for key, value in actual.items() if key != "magic"},
        "magic": actual["magic"].rstrip(b"\0").decode("ascii"),
        "storage_dtype": "IEEE_FLOAT16_LE",
        "header_generation": generation,
        "sequence_lengths": sequence_lengths,
        "layer_generations": layer_generations,
        "file_bytes": cache_path.stat().st_size,
    }


def verify_device_case_outputs(
    phase5_manifest: Mapping[str, object],
    case_root: str | Path,
    cache_path: str | Path,
    *,
    policy: str,
    log_summary: Mapping[str, object],
) -> dict[str, object]:
    validate_full_model_manifest(phase5_manifest)
    if policy not in PHASE6_POLICIES:
        raise ValueError(f"unsupported KV policy: {policy}")
    root = Path(case_root).resolve()
    if not root.is_dir() or root.is_symlink():
        raise FileNotFoundError(f"device case output directory is missing: {root}")
    expected_names = {f"{step}_logits.f32" for step in phase6_steps()}
    expected_names.update(
        f"{step}_layer_{layer:03d}_hidden.f32"
        for step in phase6_steps()
        for layer in range(EXPECTED_NUM_LAYERS)
    )
    expected_names.add("predicted_tokens.i32")
    actual_names = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    if actual_names != expected_names:
        raise ValueError(
            f"device output inventory differs: missing={sorted(expected_names - actual_names)}, "
            f"extra={sorted(actual_names - expected_names)}"
        )
    vocab = int(phase5_manifest["model"]["vocab_size"])
    hidden = int(phase5_manifest["model"]["hidden_size"])
    logits: dict[str, dict[str, object]] = {}
    layer_hidden: dict[str, dict[str, object]] = {}
    marker_predictions = [int(value) for value in log_summary["predicted_tokens"]]
    for step in phase6_steps():
        rows = DEFAULT_PREFILL_TOKENS if step == "prefill" else 1
        path = root / f"{step}_logits.f32"
        values = np.fromfile(path, dtype="<f4")
        if values.size != rows * vocab or not np.isfinite(values).all():
            raise ValueError(f"device {step} logits shape/finiteness differs")
        values = values.reshape(rows, vocab)
        if int(np.argmax(values[-1])) != marker_predictions[len(logits)]:
            raise ValueError(f"device {step} logits argmax differs from its log marker")
        logits[step] = file_descriptor(
            path, root, dtype="IEEE_FLOAT32_LE", shape=[rows, vocab]
        )
        for layer in range(EXPECTED_NUM_LAYERS):
            checkpoint = f"{step}/layer_{layer:03d}"
            path = root / f"{step}_layer_{layer:03d}_hidden.f32"
            values = np.fromfile(path, dtype="<f4")
            if values.size != rows * hidden or not np.isfinite(values).all():
                raise ValueError(f"device checkpoint {checkpoint} shape/finiteness differs")
            layer_hidden[checkpoint] = file_descriptor(
                path, root, dtype="IEEE_FLOAT32_LE", shape=[rows, hidden]
            )
    prediction_path = root / "predicted_tokens.i32"
    predicted = np.fromfile(prediction_path, dtype="<i4")
    if predicted.tolist() != marker_predictions:
        raise ValueError("predicted_tokens.i32 differs from device log markers")
    predictions = file_descriptor(
        prediction_path,
        root,
        dtype="INT32_LE",
        shape=[PHASE6_DECODE_STEPS + 1],
    )
    cache_file = Path(cache_path).resolve()
    if not cache_file.is_file() or cache_file.is_symlink():
        raise FileNotFoundError(f"device cache is missing: {cache_file}")
    if cache_file.stat().st_size != int(log_summary["cache_bytes"]):
        raise ValueError("device cache byte count differs from KV_CACHE_SUMMARY")
    cache = {
        "path": cache_file.name,
        "dtype": "OPAQUE_BYTES",
        "shape": [cache_file.stat().st_size],
        "bytes": cache_file.stat().st_size,
        "sha256": sha256_file(cache_file),
    }
    if policy == "tq4-lm-wht":
        inspected = inspect_device_kv_cache(cache_file, phase5_manifest["device_kv_interface"])
        if inspected["sequence_lengths"] != [24] * EXPECTED_NUM_LAYERS:
            raise ValueError("TurboQuant device cache did not reach 24 tokens in every layer")
        inspected["storage_dtype"] = "UINT4_PACKED_WITH_IEEE_FLOAT16_NORM"
        cache["inspection"] = inspected
    else:
        cache["inspection"] = inspect_fp16_device_kv_cache(
            cache_file, phase5_manifest["device_kv_interface"]
        )
    return {
        "logits": logits,
        "layer_hidden": layer_hidden,
        "predicted_tokens": predictions,
        "cache": cache,
    }


def _aggregate_tensor_metrics(values: Mapping[str, Mapping[str, object]]) -> dict[str, object]:
    if not values:
        raise ValueError("cannot aggregate an empty metric set")
    return {
        "count": len(values),
        "cosine_mean": float(np.mean([float(value["cosine_mean"]) for value in values.values()])),
        "cosine_min": min(float(value["cosine_min"]) for value in values.values()),
        "relative_rms_mean": float(
            np.mean([float(value["relative_rms_mean"]) for value in values.values()])
        ),
        "relative_rms_max": max(
            float(value["relative_rms_max"]) for value in values.values()
        ),
        "max_absolute": max(float(value["max_absolute"]) for value in values.values()),
    }


def _passes_tensor_gate(summary: Mapping[str, object]) -> bool:
    return (
        float(summary["cosine_min"]) >= MIN_COSINE
        and float(summary["relative_rms_max"]) <= MAX_RELATIVE_RMS
    )


def _case_descriptors(
    index: Mapping[str, object],
    key: str,
    artifact_root: str | Path | None = None,
) -> tuple[Mapping[str, object], Path]:
    cases = index.get("cases")
    if not isinstance(cases, Mapping) or key not in cases:
        raise ValueError(f"device index is missing case {key}")
    case = cases[key]
    if not isinstance(case, Mapping):
        raise ValueError(f"device case {key} is invalid")
    root = Path(str(case.get("artifact_root", "")))
    if not root.is_absolute():
        raise ValueError(f"device case {key} artifact_root must be absolute")
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"device case {key} artifact_root is not a regular directory")
    if artifact_root is not None:
        policy, mode = key.split("/")
        expected = (
            Path(artifact_root).resolve()
            / "device"
            / "cases"
            / f"{policy}_{mode}"
            / "outputs"
        ).resolve()
        if root.resolve() != expected:
            raise ValueError(f"device case {key} artifact_root differs from its canonical path")
    return case, root


def _device_cache_identities(
    device_index: Mapping[str, object], artifact_root: str | Path
) -> dict[str, dict[str, object]]:
    root = Path(artifact_root).resolve()
    identities: dict[str, dict[str, object]] = {}
    for policy in PHASE6_POLICIES:
        for mode in PHASE6_MODES:
            key = case_key(policy, mode)
            case, _ = _case_descriptors(device_index, key, root)
            summary = case.get("log_summary")
            outputs = case.get("outputs")
            if not isinstance(summary, Mapping) or not isinstance(outputs, Mapping):
                raise ValueError(f"device case {key} execution/cache metadata is missing")
            if (
                summary.get("policy") != policy
                or summary.get("token_mode") != mode
                or summary.get("host_fallback") is not False
            ):
                raise ValueError(f"device case {key} execution mode binding differs")
            cache = outputs.get("cache")
            if not isinstance(cache, Mapping) or not isinstance(cache.get("descriptor"), Mapping):
                raise ValueError(f"device case {key} cache descriptor is missing")
            descriptor_path = verify_descriptor(
                root, cache["descriptor"], label=f"device {key} cache"
            )
            expected_local = (
                root / "device" / "cases" / f"{policy}_{mode}" / "cache.bin"
            ).resolve()
            if descriptor_path != expected_local:
                raise ValueError(f"device case {key} cache local path is not canonical")
            inspection = cache.get("inspection")
            if not isinstance(inspection, Mapping):
                raise ValueError(f"device case {key} cache inspection is missing")
            expected_abi = "fp16-kv-v1" if policy == "fp16" else "tqkv-device-v2"
            expected_storage = (
                "IEEE_FLOAT16_LE"
                if policy == "fp16"
                else "UINT4_PACKED_WITH_IEEE_FLOAT16_NORM"
            )
            if (
                summary.get("cache_abi") != expected_abi
                or summary.get("cache_storage_dtype") != expected_storage
                or inspection.get("storage_dtype") != expected_storage
                or inspection.get("sequence_lengths") != [24] * EXPECTED_NUM_LAYERS
                or int(summary.get("cache_bytes", -1)) != int(cache.get("bytes", -2))
            ):
                raise ValueError(f"device case {key} cache ABI/storage binding differs")
            identities[key] = {
                "path": str(case.get("cache_path")),
                "local_path": str(cache["descriptor"]["path"]),
                "inode": int(summary.get("cache_inode", -1)),
                "bytes": int(summary.get("cache_bytes", -1)),
                "sha256": str(cache["descriptor"]["sha256"]),
                "abi": expected_abi,
                "storage_dtype": expected_storage,
            }
    paths = [value["path"] for value in identities.values()]
    local_paths = [value["local_path"] for value in identities.values()]
    inodes = [value["inode"] for value in identities.values()]
    if len(set(paths)) != 4 or len(set(local_paths)) != 4 or len(set(inodes)) != 4:
        raise ValueError("all four Phase-6 cases must use distinct cache paths and inodes")
    if any(int(value) <= 0 for value in inodes):
        raise ValueError("device cache inode must be positive")
    fp16_bytes = {identities[case_key("fp16", mode)]["bytes"] for mode in PHASE6_MODES}
    tq_bytes = {identities[case_key("tq4-lm-wht", mode)]["bytes"] for mode in PHASE6_MODES}
    if len(fp16_bytes) != 1 or len(tq_bytes) != 1 or fp16_bytes == tq_bytes:
        raise ValueError("FP16 and TurboQuant cache storage sizes must be stable and distinct")
    return identities


def build_correctness_metrics(
    manifest: Mapping[str, object],
    phase5_manifest: Mapping[str, object],
    device_index: Mapping[str, object],
    *,
    reference_root: str | Path,
) -> dict[str, object]:
    validate_correctness_manifest(manifest, phase5_manifest, reference_root)
    if int(device_index.get("schema_version", -1)) != PHASE6_DEVICE_INDEX_SCHEMA:
        raise ValueError("unsupported Phase-6 device index schema")
    expected_cases = {
        case_key(policy, mode) for policy in PHASE6_POLICIES for mode in PHASE6_MODES
    }
    if set(device_index.get("cases", {})) != expected_cases:
        raise ValueError("device index case coverage differs")
    if device_index.get("phase5_manifest_sha256") != manifest["phase5"]["manifest_sha256"]:
        raise ValueError("device index uses another Phase-5 manifest")
    if device_index.get("reference_manifest_sha256") != sha256_bytes(canonical_json(manifest)):
        raise ValueError("device index uses another reference manifest")
    if device_index.get("device") != {"product_model": "SM-S948N", "soc_model": "SM8850"}:
        raise ValueError("device index target identity is not S26 Ultra/SM8850")
    device_caches = _device_cache_identities(device_index, reference_root)

    cases: dict[str, object] = {}
    for policy in PHASE6_POLICIES:
        teacher_key = case_key(policy, "teacher")
        reference = manifest["references"][teacher_key]
        device, device_root = _case_descriptors(device_index, teacher_key, reference_root)
        logit_metrics: dict[str, object] = {}
        checkpoint_metrics: dict[str, object] = {}
        reference_argmax: list[np.ndarray] = []
        device_argmax: list[np.ndarray] = []
        for step in phase6_steps():
            expected = load_descriptor_array(
                reference_root,
                reference["logits"][step],
                label=f"reference {teacher_key}/{step} logits",
            )
            observed = load_descriptor_array(
                device_root,
                device["outputs"]["logits"][step],
                label=f"device {teacher_key}/{step} logits",
            )
            logit_metrics[step] = per_row_metrics(expected, observed)
            reference_argmax.append(np.argmax(expected, axis=-1).reshape(-1))
            device_argmax.append(np.argmax(observed, axis=-1).reshape(-1))
        for checkpoint in expected_checkpoint_keys():
            expected = load_descriptor_array(
                reference_root,
                reference["layer_hidden"][checkpoint],
                label=f"reference {teacher_key}/{checkpoint}",
            )
            observed = load_descriptor_array(
                device_root,
                device["outputs"]["layer_hidden"][checkpoint],
                label=f"device {teacher_key}/{checkpoint}",
            )
            checkpoint_metrics[checkpoint] = per_row_metrics(expected, observed)
        ref_ids = np.concatenate(reference_argmax)
        got_ids = np.concatenate(device_argmax)
        teacher_tokens = token_agreement_metrics(ref_ids.astype(np.int64), got_ids.astype(np.int64))
        logits_summary = _aggregate_tensor_metrics(logit_metrics)
        checkpoint_summary = _aggregate_tensor_metrics(checkpoint_metrics)
        teacher_passed = (
            _passes_tensor_gate(logits_summary)
            and _passes_tensor_gate(checkpoint_summary)
            and float(teacher_tokens["agreement"]) >= MIN_TEACHER_ARGMAX_AGREEMENT
        )
        cases[teacher_key] = {
            "logits": {"by_step": logit_metrics, "summary": logits_summary},
            "layer_hidden": {
                "by_checkpoint": checkpoint_metrics,
                "summary": checkpoint_summary,
            },
            "argmax": teacher_tokens,
            "passed": teacher_passed,
        }

        greedy_key = case_key(policy, "greedy")
        reference = manifest["references"][greedy_key]
        device, device_root = _case_descriptors(device_index, greedy_key, reference_root)
        expected_tokens = load_descriptor_array(
            reference_root,
            reference["predicted_tokens"],
            label=f"reference {greedy_key} predicted tokens",
        ).reshape(-1)
        observed_tokens = load_descriptor_array(
            device_root,
            device["outputs"]["predicted_tokens"],
            label=f"device {greedy_key} predicted tokens",
        ).reshape(-1)
        generated = token_agreement_metrics(expected_tokens, observed_tokens)
        cases[greedy_key] = {
            "generated_tokens": generated,
            "passed": float(generated["agreement"]) >= MIN_GREEDY_TOKEN_AGREEMENT,
        }

    policy_effect: dict[str, object] = {}
    for source in ("reference", "device"):
        def policy_tensor(policy: str, kind: str, name: str) -> np.ndarray:
            key = case_key(policy, "teacher")
            if source == "reference":
                descriptor = manifest["references"][key][kind][name]
                root = Path(reference_root)
            else:
                device_case, root = _case_descriptors(device_index, key, reference_root)
                descriptor = device_case["outputs"][kind][name]
            return load_descriptor_array(
                root, descriptor, label=f"{source} {policy}/{kind}/{name}"
            )

        by_step = {}
        argmax_expected: list[np.ndarray] = []
        argmax_actual: list[np.ndarray] = []
        for step in phase6_steps():
            fp16 = policy_tensor("fp16", "logits", step)
            turbo = policy_tensor("tq4-lm-wht", "logits", step)
            by_step[step] = per_row_metrics(fp16, turbo)
            argmax_expected.append(np.argmax(fp16, axis=-1).reshape(-1))
            argmax_actual.append(np.argmax(turbo, axis=-1).reshape(-1))
        summary = _aggregate_tensor_metrics(by_step)
        token_metric = token_agreement_metrics(
            np.concatenate(argmax_expected).astype(np.int64),
            np.concatenate(argmax_actual).astype(np.int64),
        )
        prefill_names = ["prefill/layer_%03d" % layer for layer in range(EXPECTED_NUM_LAYERS)]
        prefill_identical = np.array_equal(
            policy_tensor("fp16", "logits", "prefill"),
            policy_tensor("tq4-lm-wht", "logits", "prefill"),
        ) and all(
            np.array_equal(
                policy_tensor("fp16", "layer_hidden", name),
                policy_tensor("tq4-lm-wht", "layer_hidden", name),
            )
            for name in prefill_names
        )
        decode_changed = any(
            not np.array_equal(
                policy_tensor("fp16", "logits", step),
                policy_tensor("tq4-lm-wht", "logits", step),
            )
            for step in phase6_steps()[1:]
        ) or any(
            not np.array_equal(
                policy_tensor("fp16", "layer_hidden", name),
                policy_tensor("tq4-lm-wht", "layer_hidden", name),
            )
            for name in expected_checkpoint_keys()
            if not name.startswith("prefill/")
        )
        policy_effect[source] = {
            "logits": {"by_step": by_step, "summary": summary},
            "argmax": token_metric,
            "prefill_byte_identical": prefill_identical,
            "decode_changed": decode_changed,
            # Cross-policy values are diagnostics: TurboQuant KV is intentionally
            # lossy, so the same-policy host/device thresholds do not apply here.
            # CURRENT_PACKED intentionally lets the cache policy affect the
            # current prefill block.  The prefill equality flag is diagnostic;
            # decode must still prove that the selected cache is consumed.
            "passed": decode_changed,
        }

    passed = all(bool(value["passed"]) for value in cases.values()) and all(
        bool(value["passed"]) for value in policy_effect.values()
    )
    result = {
        "schema_version": PHASE6_METRICS_SCHEMA,
        "scope": PHASE6_SCOPE,
        "kv_attention_contract": phase6_kv_attention_contract(),
        "thresholds": DEFAULT_THRESHOLDS.to_dict(),
        "cases": cases,
        "cache_policy_effect": policy_effect,
        "device_caches": device_caches,
        "passed": passed,
    }
    validate_correctness_metrics(result)
    return result


def validate_correctness_metrics(metrics: Mapping[str, object]) -> None:
    if int(metrics.get("schema_version", -1)) != PHASE6_METRICS_SCHEMA:
        raise ValueError("unsupported Phase-6 metric schema")
    if metrics.get("scope") != PHASE6_SCOPE or metrics.get(
        "thresholds"
    ) != DEFAULT_THRESHOLDS.to_dict():
        raise ValueError("Phase-6 metric contract/thresholds differ")
    if metrics.get("kv_attention_contract") != phase6_kv_attention_contract():
        raise ValueError("Phase-6 metric KV attention contract differs")
    expected_cases = {
        case_key(policy, mode) for policy in PHASE6_POLICIES for mode in PHASE6_MODES
    }
    cases = metrics.get("cases")
    if not isinstance(cases, Mapping) or set(cases) != expected_cases:
        raise ValueError("Phase-6 metric case coverage differs")
    policy_effect = metrics.get("cache_policy_effect")
    if not isinstance(policy_effect, Mapping) or set(policy_effect) != {"reference", "device"}:
        raise ValueError("Phase-6 cache-policy comparison coverage differs")
    device_caches = metrics.get("device_caches")
    expected_caches = {
        case_key(policy, mode) for policy in PHASE6_POLICIES for mode in PHASE6_MODES
    }
    if not isinstance(device_caches, Mapping) or set(device_caches) != expected_caches:
        raise ValueError("Phase-6 device cache identity coverage differs")
    paths = [str(value.get("path")) for value in device_caches.values()]
    inodes = [int(value.get("inode", -1)) for value in device_caches.values()]
    if len(set(paths)) != 4 or len(set(inodes)) != 4:
        raise ValueError("all four Phase-6 cache paths/inodes must be distinct")
    for key, value in device_caches.items():
        policy = key.split("/", 1)[0]
        expected_abi = "fp16-kv-v1" if policy == "fp16" else "tqkv-device-v2"
        expected_storage = (
            "IEEE_FLOAT16_LE"
            if policy == "fp16"
            else "UINT4_PACKED_WITH_IEEE_FLOAT16_NORM"
        )
        if value.get("abi") != expected_abi or value.get("storage_dtype") != expected_storage:
            raise ValueError("FP16 and TurboQuant cache ABIs must be distinct")
    fp16_bytes = {int(device_caches[case_key("fp16", mode)].get("bytes", -1)) for mode in PHASE6_MODES}
    tq_bytes = {
        int(device_caches[case_key("tq4-lm-wht", mode)].get("bytes", -1))
        for mode in PHASE6_MODES
    }
    if len(fp16_bytes) != 1 or len(tq_bytes) != 1 or fp16_bytes == tq_bytes:
        raise ValueError("FP16 and TurboQuant cache bytes must be stable and distinct")
    calculated = all(bool(value.get("passed")) for value in cases.values()) and all(
        bool(value.get("passed")) for value in policy_effect.values()
    )
    if bool(metrics.get("passed")) != calculated:
        raise ValueError("top-level Phase-6 pass flag does not match its component gates")


__all__ = [
    "PHASE6_SCHEMA",
    "PHASE6_DEVICE_INDEX_SCHEMA",
    "PHASE6_METRICS_SCHEMA",
    "PHASE6_SCOPE",
    "PHASE6_DECODE_STEPS",
    "PHASE6_POLICIES",
    "PHASE6_MODES",
    "PHASE6_KV_ATTENTION_ABI",
    "MIN_COSINE",
    "MAX_RELATIVE_RMS",
    "MIN_TEACHER_ARGMAX_AGREEMENT",
    "MIN_GREEDY_TOKEN_AGREEMENT",
    "CorrectnessThresholds",
    "DEFAULT_THRESHOLDS",
    "phase6_kv_attention_contract",
    "phase6_steps",
    "expected_checkpoint_keys",
    "case_key",
    "file_descriptor",
    "opaque_file_descriptor",
    "verify_descriptor",
    "load_descriptor_array",
    "per_row_metrics",
    "argmax_agreement_metrics",
    "token_agreement_metrics",
    "validate_correctness_manifest",
    "verify_device_case_log",
    "inspect_fp16_device_kv_cache",
    "verify_device_case_outputs",
    "build_correctness_metrics",
    "validate_correctness_metrics",
]
