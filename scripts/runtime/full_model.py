#!/usr/bin/env python3
"""Export, build, compose, stage, and run supported Qwen3 S26 models.

This is intentionally separate from the one-layer Phase-2B harness.  The
default FP16 linear profile needs no activation calibration.  Quantized A16
profiles use only WikiText ``train`` activations to determine QNN activation
encodings; the WikiText ``test`` tokens sent to the phone never enter that
process.  The Android stage contains input IDs, BF16 embedding/CPU constants,
model-specific SM8850 context binaries, and one persistent native runner--not
host hidden states, calibration, DLCs, or raw linear weights.
"""

from __future__ import annotations

import argparse
import copy
import contextlib
import gc
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from turboquant_qnn.runtime.decoder_timing import parse_decoder_timings
from turboquant_qnn.runtime.execution_plans import (
    DECODER_LAYER_PLANS, EXECUTION_PLANS, canonical_execution_plan, decoder_layer_graph_name,
)
import torch

from turboquant_qnn.hf_cache import TurboQuantCache, cache_policy
from turboquant_qnn.runtime.attention import CURRENT_PACKED, CustomAttentionRouter
from turboquant_qnn.runtime.full_model import (
    ACTIVATION_RANGE_GUARD,
    BUILD_RECEIPT_SCHEMA,
    CALIBRATION_POLICIES,
    CONTEXT_RECEIPT_SCHEMA,
    DEFAULT_CALIBRATION_DECODE_STEPS,
    DEFAULT_DATASET,
    DEFAULT_DATASET_CONFIG,
    DEFAULT_DATASET_REVISION,
    DEFAULT_DECODE_STEPS,
    DEFAULT_MAX_CACHE_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_PREFILL_TOKENS,
    CHUNK_PPL_CHUNKS,
    CHUNK_PPL_DATASET_MAX_ROWS,
    CHUNK_PPL_EVALUATION_TEXT_SHA256,
    CHUNK_PPL_INPUT_TOKENS,
    CHUNK_PPL_ROWS,
    CHUNK_PPL_TARGETS,
    CHUNK_PPL_TOKEN_IDS_SHA256,
    EXECUTION_PROFILE_CHUNK_PPL_128,
    EXECUTION_PROFILE_PHASE2_DEFAULT,
    EXPECTED_NUM_LAYERS,
    FULL_MODEL_SCHEMA,
    FULL_MODEL_KV_READ_CONTRACT,
    GRAPH_SHAPES,
    HTP_CONTEXT_TARGET_V81,
    LINEAR_NAMES,
    QNN_DATATYPE_SFIXED_POINT_16,
    QNN_DATATYPE_SFIXED_POINT_8,
    QKV_LINEAR_NAMES,
    STAGE_PROVENANCE_SCHEMA,
    WEIGHT_PROFILE_ALL_W16A16,
    WEIGHT_PROFILE_ALL_FP16,
    DEFAULT_WEIGHT_PROFILE,
    WEIGHT_PROFILE_QKV_W16A16,
    WEIGHT_PROFILE_W8A16,
    StageProvenance,
    active_tq4_capacity,
    activation_transport_contract,
    assert_minimal_stage,
    optional_attention_stage_files,
    optional_shared_htp_stage_files,
    optional_stage_files,
    build_device_plan,
    build_receipt_id,
    canonical_json,
    checked_sha256,
    chunk_ppl_calibration_source_fingerprint,
    context_shards,
    decoder_graph_key,
    expected_graphs,
    expected_calibration_samples,
    execution_graph_shapes,
    execution_input_tokens,
    execution_steps as full_model_execution_steps,
    full_model_native_source_sha256,
    full_model_scope,
    full_model_kv_attention_contract,
    geometry_kv_interface,
    graph_quantization_contract,
    lm_head_graph_key,
    manifest_execution_profile,
    manifest_weight_profile,
    make_build_receipt_inputs,
    parse_remote_file_inventory,
    parse_remote_file_hashes,
    pinned_model_contract,
    profile_requires_calibration,
    sha256_bytes,
    sha256_file,
    stage_file_hashes,
    validate_context_inventory,
    validate_chunk_ppl_calibration_sources,
    validate_dataset_provenance,
    validate_full_model_manifest,
    validate_graph_coverage,
    validate_qnn_dlc_contract,
    validate_remote_dir,
    validate_stage_source_files,
    verify_file_descriptor,
    verify_device_log,
    verify_remote_file_hashes,
    verify_pulled_outputs,
    weight_quantization_contract,
)
from turboquant_qnn.runtime.qnn_env import QnnEnv
from turboquant_qnn.quantizer import TurboQuantizer
from turboquant_qnn.rotations import SignedHadamardRotation


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_DIR = ROOT / ".turboquant_full_model" / "qwen3-4b-all-fp16-v81"
DEFAULT_REMOTE_DIR = "/data/local/tmp/turboquant-full-model"
BUILDER = ROOT / "src" / "turboquant_qnn" / "runtime" / "_dlc_builder.py"
W16_BUILDER = (
    ROOT / "src" / "turboquant_qnn" / "runtime" / "_dlc_builder_w16.py"
)
RUNNER_SOURCE = ROOT / "device" / "runtime" / "turboquant_full_model.cpp"
HTP_APPEND_SOURCE = ROOT / "device" / "tq_kv_append_htp.cpp"
HTP_ATTENTION_SOURCE = ROOT / "device" / "tq_decode_attention_htp.cpp"
HTP_DECODER_SOURCE = ROOT / "device" / "tq_decoder_resident_htp.cpp"
HTP_DECODER_LAYER_SOURCE = ROOT / "device" / "tq_decoder_layer_htp.cpp"
QNN_OPTIONS = {
    "weight_bits": 8,
    "activation_bits": 16,
    "per_row": True,
    "parameter_calibration": "min-max",
    "parameter_schema": "symmetric",
    "activation_calibration": "min-max",
    "activation_schema": "asymmetric",
    "activation_range_guard": ACTIVATION_RANGE_GUARD,
}


def _configure_export_execution(args: argparse.Namespace) -> str:
    """Resolve one explicit exporter profile and reject hybrid schedules."""

    profile = str(
        getattr(args, "execution_profile", EXECUTION_PROFILE_PHASE2_DEFAULT)
    )
    if profile == EXECUTION_PROFILE_PHASE2_DEFAULT:
        expected = {
            "prefill_tokens": DEFAULT_PREFILL_TOKENS,
            "decode_steps": DEFAULT_DECODE_STEPS,
            "calibration_decode_steps": DEFAULT_CALIBRATION_DECODE_STEPS,
        }
    elif profile == EXECUTION_PROFILE_CHUNK_PPL_128:
        expected = {
            "prefill_tokens": CHUNK_PPL_ROWS,
            "decode_steps": 0,
            "calibration_decode_steps": 0,
        }
    else:
        raise ValueError(f"unsupported full-model execution profile: {profile}")
    for field, required in expected.items():
        value = getattr(args, field, None)
        if value is not None and int(value) != required:
            raise ValueError(
                f"{profile} requires --{field.replace('_', '-')}={required}, "
                f"got {value}"
            )
        setattr(args, field, required)
    args.execution_profile = profile
    return profile


def _export_schedule(profile: str) -> dict[str, object]:
    if profile == EXECUTION_PROFILE_PHASE2_DEFAULT:
        return {
            "batch_size": 1,
            "prefill_tokens": DEFAULT_PREFILL_TOKENS,
            "decode_steps": DEFAULT_DECODE_STEPS,
        }
    if profile == EXECUTION_PROFILE_CHUNK_PPL_128:
        return {
            "kind": EXECUTION_PROFILE_CHUNK_PPL_128,
            "batch_size": 1,
            "prefill_tokens": CHUNK_PPL_ROWS,
            "decode_steps": 0,
            "chunk_size": CHUNK_PPL_ROWS,
            "chunks": CHUNK_PPL_CHUNKS,
            "input_tokens": CHUNK_PPL_INPUT_TOKENS,
            "target_count": CHUNK_PPL_TARGETS,
        }
    raise ValueError(f"unsupported full-model execution profile: {profile}")


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _load_manifest(
    artifact_dir: Path, *, validate_calibration_sources: bool = True
) -> dict[str, object]:
    path = artifact_dir / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"run export first; missing {path}")
    manifest = json.loads(path.read_text())
    validate_full_model_manifest(manifest)
    if validate_calibration_sources:
        validate_chunk_ppl_calibration_sources(manifest, ROOT)
    return manifest


def _write_f32(path: Path, tensor: torch.Tensor) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    values.astype("<f4", copy=False).tofile(path)
    return {
        "path": path.as_posix(),
        "dtype": "IEEE_FLOAT32_LE",
        "shape": list(tensor.shape),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _write_bf16(path: Path, tensor: torch.Tensor) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    bits = values.view(torch.uint16).numpy().astype("<u2", copy=False)
    bits.tofile(path)
    return {
        "path": path.as_posix(),
        "dtype": "BFLOAT16_LE",
        "shape": list(tensor.shape),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _relative(descriptor: dict[str, object], artifact_dir: Path) -> dict[str, object]:
    result = dict(descriptor)
    result["path"] = str(Path(str(result["path"])).relative_to(artifact_dir))
    return result


def _write_i32(path: Path, values: torch.Tensor) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = values.detach().to(device="cpu", dtype=torch.int32).contiguous().numpy()
    array.astype("<i4", copy=False).tofile(path)
    return {
        "path": path.as_posix(),
        "dtype": "INT32_LE",
        "shape": list(values.shape),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _arrow_provenance(dataset) -> list[dict[str, object]]:
    records = []
    seen = set()
    for item in dataset.cache_files:
        path = Path(item["filename"]).resolve()
        if path in seen:
            continue
        seen.add(path)
        if not path.is_file() or path.suffix != ".arrow":
            raise ValueError(f"dataset cache is not a local Arrow file: {path}")
        records.append(
            {
                "filename": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if not records:
        raise ValueError("dataset exposes no local Arrow cache files")
    return sorted(records, key=lambda value: value["filename"])


def _dataset_sequences(dataset, tokenizer, *, count: int, tokens: int):
    sequences = []
    records = []
    cursor = 0
    while len(sequences) < count and cursor < len(dataset):
        indices: list[int] = []
        passages: list[str] = []
        encoded = None
        while cursor < len(dataset):
            index = cursor
            cursor += 1
            text = str(dataset[index].get("text", "")).strip()
            if not text:
                continue
            indices.append(index)
            passages.append(text)
            joined = "\n".join(passages)
            encoded = tokenizer(joined, return_tensors="pt", add_special_tokens=True).input_ids
            if encoded.shape[1] >= tokens:
                break
        if encoded is None or encoded.shape[1] < tokens:
            break
        sequence = encoded[:, :tokens].to(torch.int64).contiguous()
        text_payload = "\n".join(passages).encode("utf-8")
        token_payload = sequence.to(torch.int32).numpy().astype("<i4", copy=False).tobytes()
        records.append(
            {
                "indices": indices,
                "text_sha256": sha256_bytes(text_payload),
                "token_sha256": sha256_bytes(token_payload),
                "token_count": tokens,
            }
        )
        sequences.append(sequence)
    if len(sequences) != count:
        raise ValueError(f"dataset produced only {len(sequences)} of {count} requested sequences")
    return sequences, records


def _stratified_dataset_sequences(dataset, tokenizer, *, count: int, tokens: int):
    """Select deterministic, corpus-spaced calibration documents.

    WikiText rows near the beginning can all belong to one article. Starting
    each sample at the midpoint of an equal corpus shard prevents a nominally
    multi-sample calibration set from collapsing to one document.
    """

    if count < 1 or count > len(dataset):
        raise ValueError("stratified sample count is outside the dataset")
    sequences = []
    records = []
    for sample_index in range(count):
        cursor = ((2 * sample_index + 1) * len(dataset)) // (2 * count)
        indices: list[int] = []
        passages: list[str] = []
        encoded = None
        while cursor < len(dataset):
            index = cursor
            cursor += 1
            text = str(dataset[index].get("text", "")).strip()
            if not text:
                continue
            indices.append(index)
            passages.append(text)
            encoded = tokenizer(
                "\n".join(passages), return_tensors="pt", add_special_tokens=True
            ).input_ids
            if encoded.shape[1] >= tokens:
                break
        if encoded is None or encoded.shape[1] < tokens:
            raise ValueError(
                f"stratified calibration shard {sample_index} produced fewer than {tokens} tokens"
            )
        sequence = encoded[:, :tokens].to(torch.int64).contiguous()
        text_payload = "\n".join(passages).encode("utf-8")
        token_payload = sequence.to(torch.int32).numpy().astype("<i4", copy=False).tobytes()
        records.append(
            {
                "indices": indices,
                "text_sha256": sha256_bytes(text_payload),
                "token_sha256": sha256_bytes(token_payload),
                "token_count": tokens,
            }
        )
        sequences.append(sequence)
    return sequences, records


def _canonical_chunk_evaluation_sequence(
    dataset,
    tokenizer,
    *,
    tokens: int = CHUNK_PPL_INPUT_TOKENS,
    dataset_max_rows: int = CHUNK_PPL_DATASET_MAX_ROWS,
    expected_text_sha256: str = CHUNK_PPL_EVALUATION_TEXT_SHA256,
    expected_token_ids_sha256: str = CHUNK_PPL_TOKEN_IDS_SHA256,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Reproduce ``evaluate_hf.py`` WikiText text assembly and tokenization."""

    if tokens != CHUNK_PPL_INPUT_TOKENS or dataset_max_rows != CHUNK_PPL_DATASET_MAX_ROWS:
        raise ValueError("chunk PPL canonical evaluation size is immutable")
    selected_rows = min(dataset_max_rows, len(dataset))
    rows = dataset[:selected_rows]
    if not isinstance(rows, Mapping) or "text" not in rows:
        raise ValueError("canonical WikiText evaluation requires a text column")
    parts = [
        str(value)
        for value in rows["text"]
        if value is not None and str(value).strip()
    ]
    if not parts:
        raise ValueError("canonical WikiText evaluation contains no non-empty text")
    text = "\n\n".join(parts)
    text_sha256 = sha256_bytes(text.encode("utf-8"))
    if text_sha256 != expected_text_sha256:
        raise RuntimeError(
            f"canonical WikiText evaluation text SHA-256 differs: {text_sha256}"
        )
    sequence = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=tokens,
    ).input_ids.to(torch.int64).contiguous()
    if tuple(sequence.shape) != (1, tokens):
        raise ValueError(f"canonical evaluation produced shape {tuple(sequence.shape)}")
    token_ids_sha256 = sha256_bytes(
        sequence.numpy().astype("<i8", copy=False).tobytes()
    )
    if token_ids_sha256 != expected_token_ids_sha256:
        raise RuntimeError(
            f"canonical WikiText token-id SHA-256 differs: {token_ids_sha256}"
        )
    input_file_sha256 = sha256_bytes(
        sequence.to(torch.int32).numpy().astype("<i4", copy=False).tobytes()
    )
    record = {
        "indices": [0, selected_rows],
        "index_semantics": "half_open_dataset_row_range",
        "text_sha256": text_sha256,
        "token_sha256": input_file_sha256,
        "token_ids_sha256": token_ids_sha256,
        "token_count": tokens,
    }
    return sequence, record


def _normalize_activation_rows(values: np.ndarray) -> np.ndarray:
    """Map every linear-input row to abs-max 1 without changing zero rows."""

    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError(f"activation rows must be a non-empty rank-2 array, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("activation rows contain non-finite values")
    magnitudes = np.max(np.abs(values), axis=1, keepdims=True)
    divisors = np.where(magnitudes > 0.0, magnitudes, np.float32(1.0))
    normalized = values / divisors
    if not np.isfinite(normalized).all() or np.max(np.abs(normalized), initial=0.0) > 1.0:
        raise RuntimeError("per-row abs-max normalization failed")
    return np.ascontiguousarray(normalized, dtype=np.float32)


def _guard_calibration_ranges(values: np.ndarray, guard: float) -> np.ndarray:
    """Expand normalized calibration ranges while retaining A16 resolution."""

    if not np.isfinite(guard) or guard < 1.0:
        raise ValueError("activation calibration range guard must be finite and at least one")
    guarded = np.asarray(values, dtype=np.float32) * np.float32(guard)
    if not np.isfinite(guarded).all():
        raise ValueError("guarded activation calibration contains non-finite values")
    return np.ascontiguousarray(guarded, dtype=np.float32)


def _decoder_linears(layer) -> dict[str, torch.nn.Linear]:
    return {
        "q_proj": layer.self_attn.q_proj,
        "k_proj": layer.self_attn.k_proj,
        "v_proj": layer.self_attn.v_proj,
        "o_proj": layer.self_attn.o_proj,
        "gate_proj": layer.mlp.gate_proj,
        "up_proj": layer.mlp.up_proj,
        "down_proj": layer.mlp.down_proj,
    }


def _capture_full_model_activations(
    model,
    sequences: Iterable[torch.Tensor],
    *,
    prefill_tokens: int,
    decode_steps: int,
    policies: Iterable[str],
):
    if FULL_MODEL_KV_READ_CONTRACT != CURRENT_PACKED:
        raise RuntimeError("Phase-5 calibration is not bound to CURRENT_PACKED")
    policies = tuple(policies)
    if not policies or len(set(policies)) != len(policies):
        raise ValueError("calibration policies must be non-empty and unique")
    captures = defaultdict(list)
    handles = []
    for layer_index, layer in enumerate(model.model.layers):
        for op, module in _decoder_linears(layer).items():
            def hook(_module, inputs, layer_index=layer_index, op=op):
                activation = inputs[0].detach().to(torch.float32)
                rows = activation.numel() // activation.shape[-1]
                shape = "prefill" if rows == prefill_tokens else "decode" if rows == 1 else None
                if shape is None:
                    raise RuntimeError(f"unexpected calibration rows={rows} for layer {layer_index}/{op}")
                values = activation.reshape(rows, activation.shape[-1]).cpu().contiguous().numpy()
                captures[decoder_graph_key(shape, layer_index, op)].append(
                    _normalize_activation_rows(values)
                )

            handles.append(module.register_forward_pre_hook(hook))

    def lm_hook(_module, inputs):
        activation = inputs[0].detach().to(torch.float32)
        rows = activation.numel() // activation.shape[-1]
        shape = "prefill" if rows == prefill_tokens else "decode" if rows == 1 else None
        if shape is None:
            raise RuntimeError(f"unexpected LM-head calibration rows={rows}")
        values = activation.reshape(rows, activation.shape[-1]).cpu().contiguous().numpy()
        captures[lm_head_graph_key(shape)].append(_normalize_activation_rows(values))

    handles.append(model.lm_head.register_forward_pre_hook(lm_hook))
    try:
        with torch.inference_mode(), CustomAttentionRouter(
            model, kv_read_contract=FULL_MODEL_KV_READ_CONTRACT
        ):
            for sequence in sequences:
                for policy in policies:
                    cache = TurboQuantCache(model.config, cache_policy(policy))
                    model(
                        input_ids=sequence[:, :prefill_tokens],
                        past_key_values=cache,
                        use_cache=True,
                    )
                    for index in range(decode_steps):
                        position = prefill_tokens + index
                        model(
                            input_ids=sequence[:, position : position + 1],
                            past_key_values=cache,
                            use_cache=True,
                        )
                    if cache.get_seq_length() != prefill_tokens + decode_steps:
                        raise RuntimeError(
                            "calibration full forward did not preserve every KV step"
                        )
    finally:
        for handle in handles:
            handle.remove()
    return captures


def _capture_chunk_prefill_activations(
    model,
    sequences: Iterable[torch.Tensor],
    *,
    graph_contracts: Mapping[str, Mapping[str, object]],
    calibration_dir: Path,
    policies: Iterable[str],
) -> dict[str, dict[str, object]]:
    """Stream the held-out M128 calibration matrix directly to ``.npy`` files.

    Keeping every layer's M128 activation in Python lists would retain about
    8 GiB in addition to the BF16 model.  The memmaps below preserve the exact
    calibration coverage while leaving their clean pages reclaimable.  Each
    source sequence is assigned to ``sample_index % 8`` so the retained rows
    cover all chunk positions of the 1024-token evaluation schedule instead
    of calibrating every graph from position zero only.
    """

    if FULL_MODEL_KV_READ_CONTRACT != CURRENT_PACKED:
        raise RuntimeError("Phase-5 calibration is not bound to CURRENT_PACKED")
    sequences = tuple(sequences)
    policies = tuple(policies)
    if not sequences or not policies or len(set(policies)) != len(policies):
        raise ValueError("chunk calibration sequences/policies must be non-empty and unique")
    expected_samples = len(sequences) * len(policies)
    writers: dict[str, np.memmap] = {}
    counts = {key: 0 for key in graph_contracts}
    descriptors: dict[str, dict[str, object]] = {}
    calibration_dir.mkdir(parents=True, exist_ok=True)
    for key, graph in graph_contracts.items():
        if graph["shape"] != "prefill" or int(graph["rows"]) != CHUNK_PPL_ROWS:
            raise ValueError(f"chunk calibration received a non-M128 graph: {key}")
        path = calibration_dir / (key.replace("/", "__") + ".npy")
        shape = (
            expected_samples,
            *[int(value) for value in graph["input_dimensions"]],
        )
        writers[key] = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=np.float32,
            shape=shape,
        )

    handles = []
    capture_active = False

    def store(key: str, activation: torch.Tensor) -> None:
        if not capture_active:
            return
        if key not in writers:
            raise RuntimeError(f"unexpected chunk calibration graph: {key}")
        rows = activation.numel() // activation.shape[-1]
        if rows != CHUNK_PPL_ROWS:
            raise RuntimeError(f"chunk calibration graph {key} has rows={rows}")
        sample = counts[key]
        if sample >= expected_samples:
            raise RuntimeError(f"chunk calibration graph {key} executed too many times")
        values = (
            activation.detach()
            .to(device="cpu", dtype=torch.float32)
            .reshape(rows, activation.shape[-1])
            .contiguous()
            .numpy()
        )
        writers[key][sample] = _normalize_activation_rows(values)
        counts[key] = sample + 1

    for layer_index, layer in enumerate(model.model.layers):
        for op, module in _decoder_linears(layer).items():
            key = decoder_graph_key("prefill", layer_index, op)

            def hook(_module, inputs, key=key):
                store(key, inputs[0])

            handles.append(module.register_forward_pre_hook(hook))

    def lm_hook(_module, inputs):
        store(lm_head_graph_key("prefill"), inputs[0])

    handles.append(model.lm_head.register_forward_pre_hook(lm_hook))
    try:
        with torch.inference_mode(), CustomAttentionRouter(
            model, kv_read_contract=FULL_MODEL_KV_READ_CONTRACT
        ):
            for sample_index, sequence in enumerate(sequences):
                target_chunk = sample_index % CHUNK_PPL_CHUNKS
                required_tokens = (target_chunk + 1) * CHUNK_PPL_ROWS
                if sequence.shape[1] < required_tokens:
                    raise ValueError(
                        "chunk calibration sequence is shorter than its assigned "
                        f"position: sample={sample_index}, tokens={required_tokens}"
                    )
                for policy in policies:
                    cache = TurboQuantCache(model.config, cache_policy(policy))
                    for chunk_index in range(target_chunk + 1):
                        start = chunk_index * CHUNK_PPL_ROWS
                        stop = start + CHUNK_PPL_ROWS
                        capture_active = chunk_index == target_chunk
                        model(
                            input_ids=sequence[:, start:stop],
                            past_key_values=cache,
                            use_cache=True,
                        )
                    capture_active = False
                    if cache.get_seq_length() != required_tokens:
                        raise RuntimeError(
                            "chunk calibration did not preserve its assigned KV history"
                        )
    finally:
        for handle in handles:
            handle.remove()
        for writer in writers.values():
            writer.flush()

    for key, writer in writers.items():
        if counts[key] != expected_samples:
            raise RuntimeError(
                f"chunk calibration graph {key} samples={counts[key]}, "
                f"expected={expected_samples}"
            )
        path = Path(writer.filename)
        descriptors[key] = {
            "path": str(path),
            "samples": expected_samples,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "activation_transport": activation_transport_contract(),
        }
    writers.clear()
    gc.collect()
    return descriptors


def export_artifacts(args: argparse.Namespace) -> None:
    from datasets import DownloadConfig, load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    profile = _configure_export_execution(args)
    weight_profile = str(getattr(args, "linear_profile", DEFAULT_WEIGHT_PROFILE))
    quantization = weight_quantization_contract(weight_profile)
    calibration_required = profile_requires_calibration(weight_profile)
    schedule = _export_schedule(profile)
    artifact_dir = args.artifact_dir.resolve()
    reuse_source_dir = getattr(args, "reuse_static_from", None)
    reuse_source = None
    if reuse_source_dir is not None:
        if profile != EXECUTION_PROFILE_CHUNK_PPL_128:
            raise ValueError("--reuse-static-from is only supported by chunk_ppl_128")
        reuse_source_dir = Path(reuse_source_dir).expanduser().resolve()
        if reuse_source_dir == artifact_dir:
            raise ValueError("reuse source and target artifact must differ")
        reuse_source = _load_manifest(
            reuse_source_dir,
            validate_calibration_sources=calibration_required,
        )
    manifest_path = artifact_dir / "manifest.json"
    if manifest_path.exists() and not args.force:
        raise FileExistsError(f"artifact exists: {artifact_dir}; pass --force")
    if args.force and artifact_dir.exists():
        shutil.rmtree(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    expected_model = pinned_model_contract(args.model, args.revision)
    pinned_revision = str(expected_model["revision"])
    calibration_tokens = (
        CHUNK_PPL_INPUT_TOKENS
        if profile == EXECUTION_PROFILE_CHUNK_PPL_128
        else args.prefill_tokens + args.calibration_decode_steps
    )
    evaluation_tokens = (
        CHUNK_PPL_INPUT_TOKENS
        if profile == EXECUTION_PROFILE_CHUNK_PPL_128
        else args.prefill_tokens + args.decode_steps
    )
    download = DownloadConfig(local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=pinned_revision,
        local_files_only=True,
    )
    calibration_dataset = (
        load_dataset(
            DEFAULT_DATASET,
            DEFAULT_DATASET_CONFIG,
            revision=DEFAULT_DATASET_REVISION,
            split="train",
            download_config=download,
        )
        if calibration_required
        else None
    )
    evaluation_dataset = load_dataset(
        DEFAULT_DATASET,
        DEFAULT_DATASET_CONFIG,
        revision=DEFAULT_DATASET_REVISION,
        split="test",
        download_config=download,
    )
    if calibration_required:
        calibration_ids, calibration_samples = _stratified_dataset_sequences(
            calibration_dataset,
            tokenizer,
            count=args.calibration_samples,
            tokens=calibration_tokens,
        )
    else:
        calibration_ids, calibration_samples = [], []
    if profile == EXECUTION_PROFILE_CHUNK_PPL_128 and calibration_required:
        for sample_index, sample in enumerate(calibration_samples):
            sample["chunk_index"] = sample_index % CHUNK_PPL_CHUNKS
    if profile == EXECUTION_PROFILE_CHUNK_PPL_128:
        evaluation_sequence, evaluation_record = _canonical_chunk_evaluation_sequence(
            evaluation_dataset,
            tokenizer,
        )
        evaluation_ids = [evaluation_sequence]
        evaluation_samples = [evaluation_record]
    else:
        evaluation_ids, evaluation_samples = _dataset_sequences(
            evaluation_dataset, tokenizer, count=1, tokens=evaluation_tokens
        )
    evaluation_input = _relative(
        _write_i32(artifact_dir / "input_ids.i32", evaluation_ids[0].flatten()), artifact_dir
    )
    if calibration_required:
        calibration_token_dir = artifact_dir / "calibration" / "tokens"
        for index, values in enumerate(calibration_ids):
            _write_i32(calibration_token_dir / f"sample_{index:03d}.i32", values.flatten())

    print(
        f"loading pinned {args.model} in BF16 (no float32 model duplicate)",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=pinned_revision,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).eval()
    model.to("cpu")
    config = model.config.get_text_config(decoder=True)
    revision = getattr(model.config, "_commit_hash", None) or pinned_revision
    if revision != pinned_revision:
        raise ValueError(
            f"resolved model revision {revision!r} is not pinned {pinned_revision}"
        )
    if args.policy != "tq4-lm-wht":
        raise ValueError("native full-model runner supports tq4-lm-wht only")

    rope_parameters = (
        getattr(config, "rope_parameters", None)
        or getattr(config, "rope_scaling", None)
        or {}
    )
    rope_theta = getattr(config, "rope_theta", None) or rope_parameters.get("rope_theta")
    if rope_theta is None:
        raise ValueError("pinned Qwen3 config does not expose a RoPE theta")

    model_contract = {
        "id": args.model,
        "revision": revision,
        "source_dtype": "BFLOAT16",
        "hidden_size": int(config.hidden_size),
        "intermediate_size": int(config.intermediate_size),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_attention_heads": int(config.num_attention_heads),
        "num_key_value_heads": int(config.num_key_value_heads),
        "head_dim": int(config.head_dim),
        "vocab_size": int(config.vocab_size),
        "rms_norm_eps": float(config.rms_norm_eps),
        "rope_theta": float(rope_theta),
        "tie_word_embeddings": bool(model.config.tie_word_embeddings),
    }
    if model_contract != expected_model:
        mismatched = {
            field: (model_contract.get(field), expected)
            for field, expected in expected_model.items()
            if model_contract.get(field) != expected
        }
        raise ValueError(
            f"resolved model config differs from the pinned contract: {mismatched}"
        )
    graph_contracts = expected_graphs(
        model_contract,
        prefill_tokens=args.prefill_tokens,
        graph_shapes=execution_graph_shapes(profile),
    )
    calibration_dir = artifact_dir / "calibration" / "activations"
    if not calibration_required:
        print(
            f"skipping activation capture for calibration-free {weight_profile}",
            flush=True,
        )
        captures = None
        streamed_calibration = None
    elif profile == EXECUTION_PROFILE_CHUNK_PPL_128:
        print(
            f"capturing held-out full-forward activations for {len(graph_contracts)} graphs",
            flush=True,
        )
        captures = None
        streamed_calibration = _capture_chunk_prefill_activations(
            model,
            calibration_ids,
            graph_contracts=graph_contracts,
            calibration_dir=calibration_dir,
            policies=CALIBRATION_POLICIES,
        )
    else:
        print(
            f"capturing held-out full-forward activations for {len(graph_contracts)} graphs",
            flush=True,
        )
        captures = _capture_full_model_activations(
            model,
            calibration_ids,
            prefill_tokens=args.prefill_tokens,
            decode_steps=args.calibration_decode_steps,
            policies=CALIBRATION_POLICIES,
        )
        streamed_calibration = None

    static_root = artifact_dir / "static"
    if reuse_source is not None:
        assert reuse_source_dir is not None
        if reuse_source["model"] != model_contract or reuse_source["policy"] != args.policy:
            raise ValueError("reuse source model/policy differs from the chunk target")
        source_quantization = reuse_source.get("weight_quantization")
        if source_quantization is None:
            raise ValueError("chunk PPL reuse source has no precision contract")
        for key, descriptor in reuse_source["weights"].items():
            verify_file_descriptor(
                reuse_source_dir,
                descriptor,
                label=f"reuse.weights[{key}]",
            )
        validate_stage_source_files(reuse_source_dir, reuse_source)
        _hardlink_tree(reuse_source_dir / "weights", artifact_dir / "weights")
        _hardlink_tree(reuse_source_dir / "static", static_root)
        weights = copy.deepcopy(reuse_source["weights"])
        embedding = copy.deepcopy(reuse_source["cpu_static"]["embedding"])
        final_norm = copy.deepcopy(reuse_source["cpu_static"]["final_norm"])
        layer_static = copy.deepcopy(reuse_source["cpu_static"]["layers"])
        exported_quantization = copy.deepcopy(quantization)
    else:
        embedding = _relative(
            _write_bf16(static_root / "embedding.bf16", model.model.embed_tokens.weight),
            artifact_dir,
        )
        expected_embedding_bytes = (
            model_contract["vocab_size"] * model_contract["hidden_size"] * 2
        )
        if embedding["bytes"] != expected_embedding_bytes:
            raise RuntimeError("BF16 embedding byte size differs from vocab*hidden*2")
        final_norm = _relative(
            _write_f32(static_root / "final_norm.f32", model.model.norm.weight), artifact_dir
        )
        tq_cache = TurboQuantCache(model.config, cache_policy(args.policy))
        layer_static = []
        weights = {}
        for layer_index, layer in enumerate(model.model.layers):
            layer_dir = static_root / "layers" / f"{layer_index:03d}"
            cache_layer = tq_cache.layers[layer_index]
            key_quantizer = cache_layer.key_quantizer
            value_quantizer = cache_layer.value_quantizer
            if not all(
                isinstance(value, TurboQuantizer)
                for value in (key_quantizer, value_quantizer)
            ):
                raise TypeError("full-model runner requires TurboQuantizer K and V")
            if not all(
                isinstance(value.rotation, SignedHadamardRotation)
                for value in (key_quantizer, value_quantizer)
            ):
                raise TypeError("full-model runner requires signed-WHT rotations")
            constants = {"index": layer_index}
            tensors = {
                "input_norm": layer.input_layernorm.weight,
                "post_norm": layer.post_attention_layernorm.weight,
                "q_norm": layer.self_attn.q_norm.weight,
                "k_norm": layer.self_attn.k_norm.weight,
                "key_signs_in": key_quantizer.rotation.signs_in,
                "key_signs_out": key_quantizer.rotation.signs_out,
                "value_signs_in": value_quantizer.rotation.signs_in,
                "value_signs_out": value_quantizer.rotation.signs_out,
                "codebook": key_quantizer.codebook,
            }
            if not torch.equal(key_quantizer.codebook, value_quantizer.codebook):
                raise ValueError("native runner requires one shared K/V codebook")
            for name, tensor in tensors.items():
                constants[name] = _relative(
                    _write_f32(layer_dir / f"{name}.f32", tensor), artifact_dir
                )
            layer_static.append(constants)
            for op, module in _decoder_linears(layer).items():
                path = (
                    artifact_dir
                    / "weights"
                    / "layers"
                    / f"{layer_index:03d}"
                    / f"{op}.bf16"
                )
                descriptor = _relative(_write_bf16(path, module.weight), artifact_dir)
                descriptor.update({"bias": None, "layer": layer_index, "op": op})
                weights[f"layers/{layer_index:03d}/{op}"] = descriptor
        if (
            not model.config.tie_word_embeddings
            or model.lm_head.weight is not model.model.embed_tokens.weight
        ):
            raise ValueError("pinned Qwen3 export requires the tied embedding/LM-head weight")
        weights["lm_head"] = {
            **embedding,
            "bias": None,
            "op": "lm_head",
            "tied_to_embedding": True,
            "shared_sha256": embedding["sha256"],
        }
        exported_quantization = copy.deepcopy(quantization)
    for key, graph in graph_contracts.items():
        if not calibration_required:
            graph.pop("calibration", None)
        elif streamed_calibration is not None:
            descriptor = dict(streamed_calibration[key])
            descriptor["path"] = str(Path(str(descriptor["path"])).relative_to(artifact_dir))
            graph["calibration"] = descriptor
        else:
            assert captures is not None
            values = captures.get(key)
            if not values:
                raise RuntimeError(f"full forward did not capture calibration for {key}")
            calibration = np.stack(values).astype(np.float32)
            if list(calibration.shape[1:]) != graph["input_dimensions"]:
                raise RuntimeError(f"calibration shape for {key} differs: {calibration.shape}")
            path = calibration_dir / (key.replace("/", "__") + ".npy")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, calibration)
            graph["calibration"] = {
                "path": str(path.relative_to(artifact_dir)),
                "samples": int(calibration.shape[0]),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "activation_transport": activation_transport_contract(),
            }
        weight_key = "lm_head" if graph["kind"] == "lm_head" else (
            f"layers/{int(graph['layer']):03d}/{graph['op']}"
        )
        graph["weight_key"] = weight_key
        graph["weight"] = weights[weight_key]
        graph["dlc"] = f"dlc/{key.replace('/', '__')}.dlc"
        graph["build_receipt"] = f"receipts/build/{key.replace('/', '__')}.json"
        graph["quantization"] = dict(exported_quantization["ops"][graph["op"]])

    manifest: dict[str, object] = {
        "schema_version": FULL_MODEL_SCHEMA,
        "scope": full_model_scope(args.model),
        "model": model_contract,
        "policy": args.policy,
        "activation_transport": activation_transport_contract(weight_profile),
        "kv_attention_contract": full_model_kv_attention_contract(),
        "schedule": schedule,
        "calibration": (
            {
                "dataset": DEFAULT_DATASET,
                "config": DEFAULT_DATASET_CONFIG,
                "revision": DEFAULT_DATASET_REVISION,
                "split": "train",
                "arrow_files": _arrow_provenance(calibration_dataset),
                "samples": calibration_samples,
                "policies": list(CALIBRATION_POLICIES),
                "prefill_tokens": args.prefill_tokens,
                "decode_steps": args.calibration_decode_steps,
                "chunk_schedule": (
                    {
                        "assignment": "sample_index_mod_chunks",
                        "chunk_size": CHUNK_PPL_ROWS,
                        "chunks": CHUNK_PPL_CHUNKS,
                        "sequence_tokens": CHUNK_PPL_INPUT_TOKENS,
                    }
                    if profile == EXECUTION_PROFILE_CHUNK_PPL_128
                    else None
                ),
                "activation_transport": activation_transport_contract(weight_profile),
                "kv_attention_contract": full_model_kv_attention_contract(),
            }
            if calibration_required
            else {
                "required": False,
                "reason": "floating_point_activation",
                "samples": [],
                "activation_transport": activation_transport_contract(weight_profile),
            }
        ),
        "evaluation": {
            "dataset": DEFAULT_DATASET,
            "config": DEFAULT_DATASET_CONFIG,
            "revision": DEFAULT_DATASET_REVISION,
            "split": "test",
            "arrow_files": _arrow_provenance(evaluation_dataset),
            "samples": evaluation_samples,
            "input_ids": evaluation_input["path"],
            "input_ids_sha256": evaluation_input["sha256"],
        },
        "weight_quantization": exported_quantization,
        "htp_context_target": dict(HTP_CONTEXT_TARGET_V81),
        "weights": weights,
        "cpu_static": {
            "embedding": embedding,
            "final_norm": final_norm,
            "layers": layer_static,
        },
        "graphs": graph_contracts,
        "context_shards": context_shards(
            int(model_contract["num_hidden_layers"]),
            graph_shapes=execution_graph_shapes(profile),
        ),
        "device_kv_interface": geometry_kv_interface(
            model_contract, max_tokens=args.max_cache_tokens
        ),
    }
    if profile == EXECUTION_PROFILE_CHUNK_PPL_128:
        manifest["execution_profile"] = profile
        if calibration_required:
            manifest["calibration_source"] = (
                chunk_ppl_calibration_source_fingerprint(ROOT)
            )
        manifest["evaluation"].update(
            {
                "input_ids_count": CHUNK_PPL_INPUT_TOKENS,
                "input_ids_bytes": int(evaluation_input["bytes"]),
                "target_count": CHUNK_PPL_TARGETS,
                "dataset_max_rows": CHUNK_PPL_DATASET_MAX_ROWS,
                "evaluation_text_sha256": CHUNK_PPL_EVALUATION_TEXT_SHA256,
                "token_ids_sha256": CHUNK_PPL_TOKEN_IDS_SHA256,
            }
        )
        if reuse_source is not None:
            assert reuse_source_dir is not None
            manifest["derived_from"] = {
                "manifest_sha256": sha256_bytes(canonical_json(reuse_source)),
                "manifest_file_sha256": sha256_file(
                    reuse_source_dir / "manifest.json"
                ),
                "reused_trees": ["weights", "static"],
                "profile": manifest_weight_profile(reuse_source),
            }
    validate_dataset_provenance(manifest)
    validate_graph_coverage(manifest)
    validate_full_model_manifest(manifest)
    _atomic_json(manifest_path, manifest)
    calibration_label = "held-out calibration" if calibration_required else "no calibration"
    print(f"exported full model contract ({calibration_label}) to {artifact_dir}")
    print(f"embedding BF16 bytes: {embedding['bytes']:,}; graphs: {len(graph_contracts)}")


def _load_bf16_weight(path: Path, shape: Iterable[int]) -> np.ndarray:
    shape = tuple(int(value) for value in shape)
    bits = np.fromfile(path, dtype="<u2")
    if bits.size != int(np.prod(shape)):
        raise ValueError(f"BF16 weight size differs for {path}")
    tensor = torch.from_numpy(bits.copy()).view(torch.bfloat16).reshape(shape)
    return tensor.to(torch.float32).numpy()


def _hardlink_file(source: Path, target: Path) -> None:
    if not source.is_file() or source.is_symlink():
        raise FileNotFoundError(f"immutable derivation source is missing/unsafe: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target)


def _hardlink_tree(source: Path, target: Path) -> None:
    if not source.is_dir() or source.is_symlink():
        raise FileNotFoundError(f"immutable derivation tree is missing/unsafe: {source}")
    shutil.copytree(source, target, copy_function=os.link)


def _load_reuse_receipt(path: Path, *, label: str) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"reusable {label} receipt is missing/unsafe: {path}")
    try:
        receipt = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"reusable {label} receipt is unreadable: {path}") from error
    if not isinstance(receipt, dict):
        raise RuntimeError(f"reusable {label} receipt is not a JSON object: {path}")
    return receipt


def _validate_reusable_dlc(
    source_dir: Path,
    key: str,
    graph: Mapping[str, object],
    options: Mapping[str, object],
) -> tuple[Path, Path]:
    """Fail closed before hardlinking one supposedly immutable DLC."""

    qnn = graph.get("qnn")
    weight = qnn.get("weight") if isinstance(qnn, Mapping) else None
    weight_bits = int(options["weight_bits"])
    expected_dtype = (
        QNN_DATATYPE_SFIXED_POINT_16
        if weight_bits == 16
        else QNN_DATATYPE_SFIXED_POINT_8
    )
    reported_bits = weight.get("bitwidth") if isinstance(weight, Mapping) else None
    if (
        not isinstance(qnn, Mapping)
        or not isinstance(weight, Mapping)
        or int(weight.get("dtype", -1)) != expected_dtype
        or (reported_bits is not None and int(reported_bits) != weight_bits)
    ):
        raise RuntimeError(f"source DLC QNN profile differs for {key}")

    dlc_path = source_dir / str(graph["dlc"])
    receipt_path = source_dir / str(graph["build_receipt"])
    receipt = _load_reuse_receipt(receipt_path, label=f"DLC {key}")
    inputs = receipt.get("inputs")
    if not isinstance(inputs, Mapping) or not isinstance(inputs.get("sdk"), Mapping):
        raise RuntimeError(f"source DLC build inputs are missing for {key}")
    try:
        expected_inputs = make_build_receipt_inputs(
            graph=graph,
            weight_sha256=str(graph["weight"]["sha256"]),
            calibration_sha256=str(graph["calibration"]["sha256"]),
            builder_sha256=str(inputs.get("builder_sha256", "")),
            sdk=inputs["sdk"],
            options=options,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"source DLC build inputs differ for {key}") from error
    expected_id = build_receipt_id(expected_inputs)
    expected_dlc_sha256 = str(graph["dlc_sha256"])
    if (
        int(receipt.get("schema_version", -1)) != BUILD_RECEIPT_SCHEMA
        or dict(inputs) != expected_inputs
        or receipt.get("receipt_id") != expected_id
        or graph.get("build_receipt_id") != expected_id
        or receipt.get("dlc_sha256") != expected_dlc_sha256
        or receipt.get("qnn_contract") != qnn
    ):
        raise RuntimeError(f"source DLC build receipt differs for {key}")
    if (
        not dlc_path.is_file()
        or dlc_path.is_symlink()
        or sha256_file(dlc_path) != expected_dlc_sha256
    ):
        raise RuntimeError(f"source DLC hash is stale for {key}")
    return dlc_path, receipt_path


def _validate_reusable_context(
    source_dir: Path,
    shard: Mapping[str, object],
    graphs: Mapping[str, Mapping[str, object]],
    target: Mapping[str, object],
) -> tuple[Path, Path]:
    """Validate context bytes, receipt inputs, and graph inventory before reuse."""

    context_path = source_dir / str(shard["binary"])
    receipt_path = context_path.with_suffix(context_path.suffix + ".receipt.json")
    receipt = _load_reuse_receipt(
        receipt_path, label=f"context shard {shard['index']}"
    )
    inputs = receipt.get("inputs")
    if not isinstance(inputs, Mapping):
        raise RuntimeError(
            f"source context build inputs are missing for shard {shard['index']}"
        )
    try:
        expected_inputs = {
            "schema_version": CONTEXT_RECEIPT_SCHEMA,
            "kv_attention_contract": full_model_kv_attention_contract(),
            "shard_index": shard["index"],
            "graph_names": [
                graphs[key]["context_graph_name"] for key in shard["graph_keys"]
            ],
            "dlc_sha256": [
                checked_sha256(
                    graphs[key]["dlc_sha256"],
                    field=f"graphs[{key}].dlc_sha256",
                )
                for key in shard["graph_keys"]
            ],
            "sdk_version": str(inputs["sdk_version"]),
            "generator_sha256": checked_sha256(
                inputs["generator_sha256"], field="generator_sha256"
            ),
            "backend_sha256": checked_sha256(
                inputs["backend_sha256"], field="backend_sha256"
            ),
            "soc": "sm8850",
            "io_mem_type": "raw",
            "htp_context_target": dict(target),
            "backend_extension_sha256": checked_sha256(
                inputs["backend_extension_sha256"],
                field="backend_extension_sha256",
            ),
            "backend_extension_target_config": {
                "devices": [
                    {
                        "device_id": 0,
                        "soc_id": int(target["soc_id"]),
                        "dsp_arch": f"v{int(target['dsp_arch'])}",
                    }
                ]
            },
        }
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"source context build inputs differ for shard {shard['index']}"
        ) from error

    expected_inventory = {
        key: {
            "name": graphs[key]["context_graph_name"],
            "input": dict(graphs[key]["qnn"]["input"]),
            "output": dict(graphs[key]["qnn"]["output"]),
        }
        for key in shard["graph_keys"]
    }
    expected_id = sha256_bytes(canonical_json(expected_inputs))
    expected_sha256 = str(shard["context_sha256"])
    expected_bytes = int(shard["context_bytes"])
    if (
        int(receipt.get("schema_version", -1)) != CONTEXT_RECEIPT_SCHEMA
        or dict(inputs) != expected_inputs
        or receipt.get("receipt_id") != expected_id
        or shard.get("receipt_id") != expected_id
        or receipt.get("context_sha256") != expected_sha256
        or int(receipt.get("context_bytes", -1)) != expected_bytes
        or receipt.get("inventory") != expected_inventory
    ):
        raise RuntimeError(
            f"source context receipt differs for shard {shard['index']}"
        )
    if (
        expected_bytes <= 0
        or not context_path.is_file()
        or context_path.is_symlink()
        or context_path.stat().st_size != expected_bytes
        or sha256_file(context_path) != expected_sha256
    ):
        raise RuntimeError(
            f"source context bytes are stale for shard {shard['index']}"
        )
    return context_path, receipt_path


def derive_precision_artifact(args: argparse.Namespace) -> None:
    """Atomically derive a V81 precision artifact without duplicating weights."""

    source_dir = args.source_artifact_dir.expanduser().resolve()
    target_dir = args.artifact_dir.expanduser().resolve()
    if source_dir == target_dir:
        raise ValueError("precision derivation source and target must differ")
    if target_dir.exists() or target_dir.is_symlink():
        raise FileExistsError(f"precision artifact already exists: {target_dir}")
    profile = str(args.profile)
    calibration_required = profile_requires_calibration(profile)
    source = _load_manifest(
        source_dir,
        validate_calibration_sources=calibration_required,
    )
    quantization = weight_quantization_contract(profile)
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        dir=target_dir.parent, prefix=f".{target_dir.name}.derive-"
    ) as temporary_name:
        working_dir = Path(temporary_name)
        source_trees = ["weights", "static"]
        if calibration_required:
            source_trees.append("calibration")
        for directory in source_trees:
            _hardlink_tree(source_dir / directory, working_dir / directory)
        input_relative = Path(str(source["evaluation"]["input_ids"]))
        _hardlink_file(source_dir / input_relative, working_dir / input_relative)

        manifest = copy.deepcopy(source)
        manifest["schema_version"] = FULL_MODEL_SCHEMA
        manifest["weight_quantization"] = quantization
        manifest["activation_transport"] = activation_transport_contract(profile)
        manifest["htp_context_target"] = dict(HTP_CONTEXT_TARGET_V81)
        if not calibration_required:
            manifest["calibration"] = {
                "required": False,
                "reason": "floating_point_activation",
                "samples": [],
                "activation_transport": activation_transport_contract(profile),
            }
            manifest.pop("calibration_source", None)
            manifest.pop("calibration_source_drift", None)
        manifest["derived_from"] = {
            "manifest_sha256": sha256_bytes(canonical_json(source)),
            "manifest_file_sha256": sha256_file(source_dir / "manifest.json"),
            "profile": (
                source["weight_quantization"]
                if isinstance(source["weight_quantization"], str)
                else source["weight_quantization"]["profile"]
            ),
        }

        linked_dlcs = 0
        rebuild_dlcs = 0
        reused_graph_keys: set[str] = set()
        source_graphs = source["graphs"]
        for key, graph in manifest["graphs"].items():
            desired = dict(quantization["ops"][graph["op"]])
            graph["quantization"] = desired
            if not calibration_required:
                graph.pop("calibration", None)
            source_graph = source_graphs[key]
            source_options = graph_quantization_contract(source, source_graph)
            reusable = (
                source_options == desired
                and all(
                    field in source_graph
                    for field in ("qnn", "dlc_sha256", "build_receipt_id")
                )
            )
            if reusable:
                dlc_source, receipt_source = _validate_reusable_dlc(
                    source_dir, key, source_graph, source_options
                )
                _hardlink_file(dlc_source, working_dir / str(graph["dlc"]))
                _hardlink_file(
                    receipt_source, working_dir / str(graph["build_receipt"])
                )
                reused_graph_keys.add(key)
                linked_dlcs += 1
            else:
                for field in ("qnn", "dlc_sha256", "build_receipt_id"):
                    graph.pop(field, None)
                rebuild_dlcs += 1

        source_target = source.get("htp_context_target")
        linked_contexts = 0
        for shard in manifest["context_shards"]:
            source_shard = source["context_shards"][int(shard["index"])]
            graph_keys = list(shard["graph_keys"])
            same_graph_contracts = all(
                graph_quantization_contract(source, source_graphs[key])
                == graph_quantization_contract(manifest, manifest["graphs"][key])
                for key in graph_keys
            )
            reusable = (
                source_target == HTP_CONTEXT_TARGET_V81
                and same_graph_contracts
                and all(key in reused_graph_keys for key in graph_keys)
                and all(
                    field in source_shard
                    for field in ("context_sha256", "context_bytes", "receipt_id")
                )
            )
            if reusable:
                context_source, receipt_source = _validate_reusable_context(
                    source_dir,
                    source_shard,
                    source_graphs,
                    HTP_CONTEXT_TARGET_V81,
                )
                _hardlink_file(context_source, working_dir / str(shard["binary"]))
                target_context = working_dir / str(shard["binary"])
                _hardlink_file(
                    receipt_source,
                    target_context.with_suffix(target_context.suffix + ".receipt.json"),
                )
                linked_contexts += 1
            else:
                for field in ("context_sha256", "context_bytes", "receipt_id"):
                    shard.pop(field, None)

        validate_full_model_manifest(manifest)
        _atomic_json(working_dir / "manifest.json", manifest)
        os.replace(working_dir, target_dir)

    print(
        f"derived {profile} at {target_dir}: "
        f"linked DLCs={linked_dlcs}, rebuild DLCs={rebuild_dlcs}, "
        f"linked contexts={linked_contexts}"
    )


def _inspect_dlc(
    env: QnnEnv,
    path: Path,
    graph: Mapping[str, object],
    *,
    weight_bits: int,
    numeric_format: str = "fixed_point",
) -> dict[str, object]:
    tool = env.tool("qairt-dlc-to-json")
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "dlc.json"
        result = subprocess.run(
            [str(env.builder_python), str(tool), "-i", str(path), "-o", str(output)],
            env=env.process_env(extra_pythonpath=True),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or not output.exists():
            raise RuntimeError(
                f"DLC inspection failed for {path}\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
            )
        tensors = json.loads(output.read_text())["graph"]["tensors"]
    return validate_qnn_dlc_contract(
        tensors,
        graph,
        weight_bits=weight_bits,
        numeric_format=numeric_format,
    )


def _builder_identity(weight_bits: int, numeric_format: str) -> tuple[Path, str]:
    if numeric_format == "fp16":
        identity = {
            "driver_sha256": sha256_file(BUILDER),
            "float_bitwidth": 16,
        }
        return BUILDER, sha256_bytes(canonical_json(identity))
    if numeric_format != "fixed_point":
        raise ValueError(f"unsupported graph numeric format: {numeric_format}")
    if weight_bits == 8:
        return BUILDER, sha256_file(BUILDER)
    if weight_bits == 16:
        if not W16_BUILDER.is_file():
            raise FileNotFoundError(f"W16 DLC builder is missing: {W16_BUILDER}")
        identity = {
            "driver_sha256": sha256_file(W16_BUILDER),
            "base_builder_sha256": sha256_file(BUILDER),
        }
        return W16_BUILDER, sha256_bytes(canonical_json(identity))
    raise ValueError(f"unsupported graph weight bitwidth: {weight_bits}")


def build_dlcs(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    env = QnnEnv.discover(args.sdk_root, args.builder_python)
    sdk = {
        "version": env.sdk_root.name,
        "converter_sha256": sha256_file(env.tool("qairt-converter")),
        "quantizer_sha256": sha256_file(env.tool("qairt-quantizer")),
    }
    graphs = manifest["graphs"]
    graph_total = len(graphs)
    for number, key in enumerate(sorted(graphs), 1):
        graph = graphs[key]
        options = graph_quantization_contract(manifest, graph)
        weight_bits = int(options["weight_bits"])
        numeric_format = str(options.get("numeric_format", "fixed_point"))
        builder, builder_sha = _builder_identity(weight_bits, numeric_format)
        target = artifact_dir / graph["dlc"]
        receipt_path = artifact_dir / graph["build_receipt"]
        weight = graph["weight"]
        weight_path = verify_file_descriptor(
            artifact_dir, weight, label=f"graphs[{key}].weight"
        )
        calibration = graph.get("calibration")
        calibration_path = (
            verify_file_descriptor(
                artifact_dir, calibration, label=f"graphs[{key}].calibration"
            )
            if isinstance(calibration, Mapping)
            else None
        )
        inputs = make_build_receipt_inputs(
            graph=graph,
            weight_sha256=str(weight["sha256"]),
            calibration_sha256=(
                str(calibration["sha256"])
                if isinstance(calibration, Mapping)
                else None
            ),
            builder_sha256=builder_sha,
            sdk=sdk,
            options=options,
        )
        identity = build_receipt_id(inputs)
        reusable = False
        if target.exists() and receipt_path.exists() and not args.force:
            receipt = json.loads(receipt_path.read_text())
            reusable = (
                receipt.get("receipt_id") == identity
                and receipt.get("inputs") == inputs
                and receipt.get("dlc_sha256") == sha256_file(target)
            )
        if not reusable:
            target.parent.mkdir(parents=True, exist_ok=True)
            weight_values = _load_bf16_weight(weight_path, weight["shape"])
            guarded_calibration = None
            if numeric_format == "fixed_point":
                if calibration_path is None or not isinstance(calibration, Mapping):
                    raise ValueError(f"quantized graph {key} has no calibration")
                calibration_values = np.load(calibration_path).astype(np.float32)
                expected_calibration_shape = (
                    int(calibration["samples"]),
                    *[int(value) for value in graph["input_dimensions"]],
                )
                if (
                    calibration_values.shape != expected_calibration_shape
                    or not np.isfinite(calibration_values).all()
                ):
                    raise ValueError(
                        f"calibration payload for {key} differs: "
                        f"shape={calibration_values.shape}, expected={expected_calibration_shape}"
                    )
                guarded_calibration = _guard_calibration_ranges(
                    calibration_values, ACTIVATION_RANGE_GUARD
                )
            with tempfile.TemporaryDirectory(dir=artifact_dir) as temporary:
                payload = Path(temporary) / "linear.npz"
                payload_values = {
                    "weight": weight_values,
                    "bias": np.zeros(0, np.float32),
                    "m": np.int64(graph["rows"]),
                }
                if guarded_calibration is not None:
                    payload_values["calib"] = guarded_calibration
                np.savez(payload, **payload_values)
                # The QAIRT child reloads the just-written NPZ.  Releasing the
                # float32 source arrays before spawning it avoids overlapping a
                # ~1.24 GiB LM-head copy with converter/quantizer peak memory.
                del weight_values, guarded_calibration
                if numeric_format == "fixed_point":
                    del calibration_values
                gc.collect()
                temporary_dlc = Path(temporary) / "graph.dlc"
                command = [
                    str(env.builder_python),
                    str(builder),
                    "--npz",
                    str(payload),
                    "--out",
                    str(temporary_dlc),
                    "--sdk-root",
                    str(env.sdk_root),
                    "--graph-name",
                    str(graph["graph_name"]),
                    "--weight-bits",
                    "0" if numeric_format == "fp16" else str(weight_bits),
                    "--act-bits",
                    "16",
                    "--param-calibration",
                    "min-max",
                    "--param-schema",
                    "symmetric",
                    "--act-calibration",
                    "min-max",
                    "--act-schema",
                    "asymmetric",
                ]
                if numeric_format == "fp16":
                    command.extend(["--float-bitwidth", "16"])
                restriction = options.get("restrict_quantization_steps")
                if restriction is not None:
                    command.extend(
                        ["--restrict-quantization-steps", str(restriction)]
                    )
                print(f"[{number}/{graph_total}] build {key}", flush=True)
                result = subprocess.run(command, capture_output=True, text=True)
                if result.returncode != 0 or not temporary_dlc.exists():
                    raise RuntimeError(
                        f"DLC build failed for {key}\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
                    )
                os.replace(temporary_dlc, target)
        qnn = _inspect_dlc(
            env,
            target,
            graph,
            weight_bits=weight_bits,
            numeric_format=numeric_format,
        )
        receipt = {
            "schema_version": BUILD_RECEIPT_SCHEMA,
            "receipt_id": identity,
            "inputs": inputs,
            "dlc_sha256": sha256_file(target),
            "qnn_contract": qnn,
        }
        _atomic_json(receipt_path, receipt)
        graph["qnn"] = qnn
        graph["dlc_sha256"] = receipt["dlc_sha256"]
        graph["build_receipt_id"] = identity
        _atomic_json(artifact_dir / "manifest.json", manifest)
    counts = defaultdict(int)
    for graph in graphs.values():
        graph_options = graph_quantization_contract(manifest, graph)
        label = (
            "FP16"
            if graph_options.get("numeric_format") == "fp16"
            else f"W{graph_options['weight_bits']}A16"
        )
        counts[label] += 1
    print(
        f"built and inspected exactly {graph_total} graphs: "
        + ", ".join(f"{label}={counts[label]}" for label in sorted(counts))
    )


def _context_receipt_inputs(
    env: QnnEnv,
    shard: Mapping[str, object],
    graphs: Mapping[str, Mapping[str, object]],
    target: Mapping[str, object] | None = None,
) -> dict[str, object]:
    result = {
        "schema_version": CONTEXT_RECEIPT_SCHEMA,
        "kv_attention_contract": full_model_kv_attention_contract(),
        "shard_index": shard["index"],
        "graph_names": [graphs[key]["context_graph_name"] for key in shard["graph_keys"]],
        "dlc_sha256": [graphs[key]["dlc_sha256"] for key in shard["graph_keys"]],
        "sdk_version": env.sdk_root.name,
        "generator_sha256": sha256_file(env.tool("qnn-context-binary-generator")),
        "backend_sha256": sha256_file(env.backend("libQnnHtp.so")),
        "soc": "sm8850",
        "io_mem_type": "raw",
    }
    if target is not None:
        extension = env.backend("libQnnHtpNetRunExtensions.so")
        result.update(
            {
                "htp_context_target": dict(target),
                "backend_extension_sha256": sha256_file(extension),
                "backend_extension_target_config": {
                    "devices": [
                        {
                            "device_id": 0,
                            "soc_id": int(target["soc_id"]),
                            "dsp_arch": f"v{int(target['dsp_arch'])}",
                        }
                    ]
                },
            }
        )
    return result


def compose_contexts(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    env = QnnEnv.discover(args.sdk_root, args.builder_python)
    graphs = manifest["graphs"]
    target_contract = manifest.get("htp_context_target")
    if target_contract is not None and not isinstance(target_contract, Mapping):
        raise ValueError("HTP context target contract is invalid")
    for key, graph in graphs.items():
        if "qnn" not in graph or "dlc_sha256" not in graph:
            raise ValueError(f"run build first; graph {key} is incomplete")
        if sha256_file(artifact_dir / graph["dlc"]) != graph["dlc_sha256"]:
            raise RuntimeError(f"DLC hash is stale for {key}")
    utility = env.tool("qnn-context-binary-utility")
    generator = env.tool("qnn-context-binary-generator")
    for shard in manifest["context_shards"]:
        target = artifact_dir / shard["binary"]
        receipt_path = target.with_suffix(target.suffix + ".receipt.json")
        inputs = _context_receipt_inputs(env, shard, graphs, target_contract)
        identity = sha256_bytes(canonical_json(inputs))
        reusable = False
        if target.exists() and receipt_path.exists() and not args.force:
            receipt = json.loads(receipt_path.read_text())
            reusable = (
                receipt.get("receipt_id") == identity
                and receipt.get("inputs") == inputs
                and receipt.get("context_sha256") == sha256_file(target)
            )
        if not reusable:
            target.parent.mkdir(parents=True, exist_ok=True)
            dlcs = ",".join(str(artifact_dir / graphs[key]["dlc"]) for key in shard["graph_keys"])
            with tempfile.TemporaryDirectory(dir=artifact_dir) as temporary:
                temporary_path = Path(temporary)
                base = "lm_head" if shard["kind"] == "lm_head" else f"decoder_{int(shard['index']):02d}"
                command = [
                    str(generator),
                    "--backend",
                    str(env.backend("libQnnHtp.so")),
                    "--dlc_path",
                    dlcs,
                    "--binary_file",
                    base,
                    "--output_dir",
                    str(temporary_path),
                ]
                if target_contract is not None:
                    extension = env.backend("libQnnHtpNetRunExtensions.so")
                    target_config = temporary_path / "htp_target.json"
                    target_config.write_text(
                        json.dumps(
                            inputs["backend_extension_target_config"],
                            sort_keys=True,
                        )
                    )
                    wrapper_config = temporary_path / "htp_wrapper.json"
                    wrapper_config.write_text(
                        json.dumps(
                            {
                                "backend_extensions": {
                                    "shared_library_path": str(extension),
                                    "config_file_path": str(target_config),
                                }
                            },
                            sort_keys=True,
                        )
                    )
                    command.extend(["--config_file", str(wrapper_config)])
                command.extend(
                    [
                    "--htp_socs",
                    "sm8850",
                    "--input_output_tensor_mem_type",
                    "raw",
                    ]
                )
                print(f"compose context shard {shard['index']} ({len(shard['graph_keys'])} graphs)")
                result = subprocess.run(command, env=env.process_env(), capture_output=True, text=True)
                produced = temporary_path / f"{base}.SM8850.bin"
                if result.returncode != 0 or not produced.exists():
                    raise RuntimeError(
                        f"context generation failed for shard {shard['index']}\n"
                        f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
                    )
                os.replace(produced, target)
        with tempfile.TemporaryDirectory() as temporary:
            inventory_path = Path(temporary) / "context.json"
            result = subprocess.run(
                [str(utility), "--context_binary", str(target), "--json_file", str(inventory_path)],
                env=env.process_env(),
                capture_output=True,
                text=True,
            )
            if result.returncode != 0 or not inventory_path.exists():
                raise RuntimeError(f"context inventory failed for {target}")
            inventory = json.loads(inventory_path.read_text())
        summary = validate_context_inventory(
            inventory,
            shard,
            graphs,
            expected_target=target_contract,
        )
        receipt = {
            "schema_version": CONTEXT_RECEIPT_SCHEMA,
            "receipt_id": identity,
            "inputs": inputs,
            "context_sha256": sha256_file(target),
            "context_bytes": target.stat().st_size,
            "inventory": summary,
        }
        _atomic_json(receipt_path, receipt)
        shard["context_sha256"] = receipt["context_sha256"]
        shard["context_bytes"] = receipt["context_bytes"]
        shard["receipt_id"] = identity
        _atomic_json(artifact_dir / "manifest.json", manifest)
    target_label = (
        f" (soc_id={target_contract['soc_id']}, v{target_contract['dsp_arch']})"
        if target_contract is not None
        else ""
    )
    decoder_contexts = len(manifest["context_shards"]) - 1
    print(
        f"generated {decoder_contexts} decoder SM8850 contexts plus one "
        f"LM-head context with {len(graphs)} graphs" + target_label
    )


def _compile_runner(sdk_root: Path, ndk_root: Path, output: Path) -> None:
    compiler = (
        ndk_root
        / "toolchains"
        / "llvm"
        / "prebuilt"
        / "linux-x86_64"
        / "bin"
        / "aarch64-linux-android24-clang++"
    )
    if not compiler.exists():
        raise FileNotFoundError(f"Android NDK compiler missing: {compiler}")
    if not RUNNER_SOURCE.exists():
        raise FileNotFoundError(f"full-model native runner missing: {RUNNER_SOURCE}")
    if not HTP_APPEND_SOURCE.exists():
        raise FileNotFoundError(f"HTP KV append adapter missing: {HTP_APPEND_SOURCE}")
    if not HTP_ATTENTION_SOURCE.exists():
        raise FileNotFoundError(
            f"HTP decode-attention adapter missing: {HTP_ATTENTION_SOURCE}"
        )
    if not HTP_DECODER_SOURCE.exists():
        raise FileNotFoundError(
            f"HTP resident-decoder adapter missing: {HTP_DECODER_SOURCE}"
        )
    subprocess.run(
        [
            str(compiler),
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wconversion",
            "-static-libstdc++",
            "-DTQ_WITH_HTP_APPEND",
            "-DTQ_WITH_HTP_ATTENTION",
            "-DTQ_WITH_HTP_DECODER",
            "-I",
            str(sdk_root / "include" / "QNN"),
            str(RUNNER_SOURCE),
            str(HTP_APPEND_SOURCE),
            str(HTP_ATTENTION_SOURCE),
            str(HTP_DECODER_SOURCE),
            str(HTP_DECODER_LAYER_SOURCE),
            "-ldl",
            "-o",
            str(output),
        ],
        check=True,
    )


def _runtime_files(env: QnnEnv) -> list[Path]:
    sdk = env.sdk_root
    return [
        sdk / "lib" / "aarch64-android" / "libQnnHtp.so",
        sdk / "lib" / "aarch64-android" / "libQnnHtpV81Stub.so",
        sdk / "lib" / "aarch64-android" / "libQnnHtpPrepare.so",
        sdk / "lib" / "aarch64-android" / "libQnnSystem.so",
        sdk / "lib" / "hexagon-v81" / "unsigned" / "libQnnHtpV81Skel.so",
    ]


def _attention_output_tag(
    kv_mode: str,
    attention_backend: str = "cpu",
    kv_store: str = "auto",
    cpu_attention_algorithm: str = "two-pass",
    attention_shadow_reference: str = "two-pass",
    attention_shadow_sequences: tuple[int, ...] = (),
    kv_append_backend: str = "cpu",
    decoder_backend: str = "cpu",
) -> str:
    if kv_mode not in ("fp16", "tq4-lm-wht"):
        raise ValueError(f"unsupported chunk PPL KV mode: {kv_mode}")
    if attention_backend not in ("cpu", "htp"):
        raise ValueError(f"unsupported attention backend: {attention_backend}")
    if kv_store not in ("auto", "file", "rpcmem"):
        raise ValueError(f"unsupported KV store: {kv_store}")
    if cpu_attention_algorithm not in ("two-pass", "packed-online"):
        raise ValueError(f"unsupported CPU attention algorithm: {cpu_attention_algorithm}")
    if attention_shadow_reference not in ("two-pass", "packed-online"):
        raise ValueError(
            f"unsupported attention shadow reference: {attention_shadow_reference}"
        )
    if any(type(value) is not int or value <= 0 for value in attention_shadow_sequences):
        raise ValueError("attention shadow sequences must be positive integers")
    if tuple(sorted(set(attention_shadow_sequences))) != attention_shadow_sequences:
        raise ValueError("attention shadow sequences must be sorted and unique")
    if attention_shadow_sequences and attention_backend != "htp":
        raise ValueError("attention shadow sequences require the HTP backend")
    if kv_append_backend not in ("cpu", "htp"):
        raise ValueError(f"unsupported KV append backend: {kv_append_backend}")
    if decoder_backend not in ("cpu", "htp"):
        raise ValueError(f"unsupported decoder backend: {decoder_backend}")
    if decoder_backend == "htp" and (
        kv_append_backend != "htp" or attention_backend != "htp"
    ):
        raise ValueError("HTP decoder requires HTP append and HTP attention")
    if attention_backend == "htp":
        tag = f"{kv_mode}.htp_attention"
    elif cpu_attention_algorithm == "packed-online":
        tag = f"{kv_mode}.cpu_packed_online"
    elif kv_store == "rpcmem":
        tag = f"{kv_mode}.cpu_attention_rpcmem"
    else:
        tag = kv_mode
    if attention_backend == "cpu" and cpu_attention_algorithm == "packed-online" and kv_store == "rpcmem":
        tag += ".rpcmem"
    # Keep the canonical HTP-append A/B/C names stable.  CPU append is an
    # explicitly namespaced diagnostic so it cannot overwrite those files.
    phase4_like = (
        kv_store == "rpcmem"
        or attention_backend == "htp"
        or cpu_attention_algorithm == "packed-online"
        or bool(attention_shadow_sequences)
    )
    if kv_append_backend == "cpu" and phase4_like:
        tag += ".cpu_append"
    if attention_shadow_sequences:
        sequence_tag = "-".join(str(value) for value in attention_shadow_sequences)
        reference_tag = attention_shadow_reference.replace("-", "_")
        tag += f".shadow_{reference_tag}.s{sequence_tag}"
    if decoder_backend == "htp":
        tag += ".htp_decoder"
    return tag


def _attention_shadow_sequences_arg(text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item) for item in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "attention shadow sequences must be comma-separated integers"
        ) from error
    if (
        not values
        or any(value <= 0 for value in values)
        or tuple(sorted(set(values))) != values
    ):
        raise argparse.ArgumentTypeError(
            "attention shadow sequences must be positive, sorted and unique"
        )
    return values


def _chunk_runtime_names(
    kv_mode: str,
    attention_backend: str = "cpu",
    kv_store: str = "auto",
    cpu_attention_algorithm: str = "two-pass",
    attention_shadow_reference: str = "two-pass",
    attention_shadow_sequences: tuple[int, ...] = (),
    kv_append_backend: str = "cpu",
    decoder_backend: str = "cpu",
) -> tuple[str, str, str]:
    tag = _attention_output_tag(
        kv_mode,
        attention_backend,
        kv_store,
        cpu_attention_algorithm,
        attention_shadow_reference,
        attention_shadow_sequences,
        kv_append_backend,
        decoder_backend,
    )
    return tag, f"outputs_{tag}", f"tq_cache_{tag}.bin"


def _non_chunk_runtime_names(
    kv_mode: str,
    attention_backend: str = "cpu",
    kv_store: str = "auto",
    cpu_attention_algorithm: str = "two-pass",
    attention_shadow_reference: str = "two-pass",
    attention_shadow_sequences: tuple[int, ...] = (),
    kv_append_backend: str = "cpu",
    decoder_backend: str = "cpu",
) -> tuple[str, str, str]:
    """Mirror the non-chunk shell paths without changing legacy CPU names."""

    tag = _attention_output_tag(
        kv_mode,
        attention_backend,
        kv_store,
        cpu_attention_algorithm,
        attention_shadow_reference,
        attention_shadow_sequences,
        kv_append_backend,
        decoder_backend,
    )
    phase4_like = (
        kv_store == "rpcmem"
        or attention_backend == "htp"
        or cpu_attention_algorithm == "packed-online"
        or bool(attention_shadow_sequences)
    )
    if kv_append_backend == "cpu" and phase4_like:
        return tag, f"outputs_{tag}", f"tq_cache_{tag}.bin"
    if (
        attention_backend == "htp"
        and decoder_backend == "cpu"
        and not attention_shadow_sequences
    ):
        return tag, "outputs_htp_attention", "tq_cache_htp_attention.bin"
    if (
        attention_backend == "cpu"
        and cpu_attention_algorithm == "two-pass"
        and kv_store == "rpcmem"
    ):
        return tag, "outputs_cpu_attention_rpcmem", "tq_cache_cpu_attention_rpcmem.bin"
    if (
        attention_backend == "cpu"
        and cpu_attention_algorithm == "two-pass"
        and kv_store != "rpcmem"
    ):
        return tag, "outputs", "tq_cache.bin"
    return tag, f"outputs_{tag}", f"tq_cache_{tag}.bin"


def _device_script(remote_dir: str, manifest: Mapping[str, object]) -> str:
    validate_remote_dir(remote_dir)
    if manifest_execution_profile(manifest) == EXECUTION_PROFILE_CHUNK_PPL_128:
        return "\n".join(
            (
                "#!/system/bin/sh",
                "set -eu",
                f"ROOT={remote_dir}",
                'cd "$ROOT"',
                'export LD_LIBRARY_PATH="$ROOT:/vendor/dsp/cdsp:/vendor/lib64:${LD_LIBRARY_PATH:-}"',
                'export ADSP_LIBRARY_PATH="$ROOT:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"',
                'KV_MODE="${1:-tq4-lm-wht}"',
                'case "$KV_MODE" in fp16|tq4-lm-wht) ;; *) echo "invalid KV mode" >&2; exit 64 ;; esac',
                'KV_APPEND_BACKEND="${2:-cpu}"',
                'case "$KV_APPEND_BACKEND" in cpu|htp) ;; *) echo "invalid KV append backend" >&2; exit 64 ;; esac',
                'ATTENTION_BACKEND="${3:-cpu}"',
                'case "$ATTENTION_BACKEND" in cpu|htp) ;; *) echo "invalid attention backend" >&2; exit 64 ;; esac',
                'KV_STORE="${4:-auto}"',
                'case "$KV_STORE" in auto|file|rpcmem) ;; *) echo "invalid KV store" >&2; exit 64 ;; esac',
                'DUMP_INTERMEDIATES="${5:-0}"',
                'case "$DUMP_INTERMEDIATES" in 0|1) ;; *) echo "invalid dump-intermediates" >&2; exit 64 ;; esac',
                'PERFORMANCE="${6:-0}"',
                'case "$PERFORMANCE" in 0|1) ;; *) echo "invalid performance mode" >&2; exit 64 ;; esac',
                'KV_CAPACITY="${7:-plan}"',
                'case "$KV_CAPACITY" in plan|active) ;; *) echo "invalid KV capacity mode" >&2; exit 64 ;; esac',
                'CHUNK_LIMIT="${8:-all}"',
                'case "$CHUNK_LIMIT" in all|1) ;; *) echo "invalid chunk limit" >&2; exit 64 ;; esac',
                'CPU_ATTENTION_ALGORITHM="${9:-two-pass}"',
                'case "$CPU_ATTENTION_ALGORITHM" in two-pass|packed-online) ;; *) echo "invalid CPU attention algorithm" >&2; exit 64 ;; esac',
                'ATTENTION_SHADOW_REFERENCE="${10:-two-pass}"',
                'case "$ATTENTION_SHADOW_REFERENCE" in two-pass|packed-online) ;; *) echo "invalid attention shadow reference" >&2; exit 64 ;; esac',
                'ATTENTION_SHADOW_SEQUENCES="${11:-none}"',
                'case "$ATTENTION_SHADOW_SEQUENCES" in none) ;; *[!0-9,]*|,*|*,|*,,*) echo "invalid attention shadow sequences" >&2; exit 64 ;; esac',
                'DECODER_BACKEND="${12:-cpu}"',
                'case "$DECODER_BACKEND" in cpu|htp) ;; *) echo "invalid decoder backend" >&2; exit 64 ;; esac',
                'EXECUTION_PLAN="${13:-auto}"',
                'if [ "$EXECUTION_PLAN" = encode-attention ]; then EXECUTION_PLAN=layer-fused; fi',
                'if [ "$EXECUTION_PLAN" = auto ]; then '
                'if [ "$KV_APPEND_BACKEND" = htp ] && [ "$ATTENTION_BACKEND" = htp ]; then '
                'EXECUTION_PLAN=layer-layer; else EXECUTION_PLAN=head-layer; fi; fi',
                'case "$EXECUTION_PLAN" in '
                'decoder-layer-split) EXECUTION_PLAN=decoder-layer-separate-encode-attention ;; '
                'decoder-layer-fused|decoder-layer) EXECUTION_PLAN=decoder-layer-fused-encode-attention ;; esac',
                'case "$EXECUTION_PLAN" in head-head|head-layer|layer-head|layer-layer|decoder-layer-separate-encode-attention|decoder-layer-fused-encode-attention|layer-fused|decoder-layer) ;; *) echo "invalid execution plan" >&2; exit 64 ;; esac',
                'BACKEND_ARGS=""',
                'if [ "$KV_APPEND_BACKEND" = htp ]; then '
                'export ADSP_LIBRARY_PATH="$ROOT/kv_append:$ADSP_LIBRARY_PATH"; '
                'BACKEND_ARGS="--kv-append-backend htp --kv-append-adapter-dir $ROOT/kv_append"; fi',
                'ATTENTION_ARGS=""',
                'OUTPUT_TAG="$KV_MODE"',
                'if [ "$ATTENTION_BACKEND" = cpu ] && [ "$CPU_ATTENTION_ALGORITHM" = packed-online ]; then '
                'OUTPUT_TAG="${KV_MODE}.cpu_packed_online"; fi',
                'if [ "$ATTENTION_BACKEND" = htp ]; then '
                'export ADSP_LIBRARY_PATH="$ROOT/kv_attention:$ADSP_LIBRARY_PATH"; '
                'ATTENTION_ARGS="--attention-backend htp --attention-adapter-dir $ROOT/kv_attention"; '
                'OUTPUT_TAG="${KV_MODE}.htp_attention"; fi',
                'if [ "$ATTENTION_BACKEND" = cpu ] && [ "$KV_STORE" = rpcmem ]; then '
                'if [ "$CPU_ATTENTION_ALGORITHM" = packed-online ]; then '
                'OUTPUT_TAG="${KV_MODE}.cpu_packed_online.rpcmem"; else '
                'OUTPUT_TAG="${KV_MODE}.cpu_attention_rpcmem"; fi; fi',
                'if [ "$KV_APPEND_BACKEND" = cpu ]; then case '
                '"$KV_STORE:$ATTENTION_BACKEND:$CPU_ATTENTION_ALGORITHM:$ATTENTION_SHADOW_SEQUENCES" in '
                'auto:cpu:two-pass:none|file:cpu:two-pass:none) ;; '
                '*) OUTPUT_TAG="${OUTPUT_TAG}.cpu_append" ;; esac; fi',
                'SHADOW_ARGS=""',
                'if [ "$ATTENTION_SHADOW_SEQUENCES" != none ]; then '
                'REFERENCE_TAG="$(echo "$ATTENTION_SHADOW_REFERENCE" | tr - _)"; '
                'SEQUENCE_TAG="$(echo "$ATTENTION_SHADOW_SEQUENCES" | tr , -)"; '
                'OUTPUT_TAG="${OUTPUT_TAG}.shadow_${REFERENCE_TAG}.s${SEQUENCE_TAG}"; '
                'SHADOW_ARGS="--attention-shadow-sequences $ATTENTION_SHADOW_SEQUENCES"; fi',
                'DECODER_ARGS=""',
                'if [ "$DECODER_BACKEND" = htp ]; then '
                'if [ "$KV_APPEND_BACKEND" != htp ] || [ "$ATTENTION_BACKEND" != htp ] || [ "$KV_STORE" != rpcmem ]; then '
                'echo "HTP decoder requires HTP append, HTP attention and rpcmem" >&2; exit 64; fi; '
                'DECODER_ARGS="--decoder-backend htp --decoder-adapter-dir $ROOT/kv_attention"; '
                'OUTPUT_TAG="${OUTPUT_TAG}.htp_decoder"; fi',
                'CANARY_ARGS=""',
                'if [ "$CHUNK_LIMIT" = 1 ]; then '
                'OUTPUT_TAG="${OUTPUT_TAG}.canary_chunk1"; '
                'CANARY_ARGS="--chunk-limit 1"; fi',
                'if [ "$EXECUTION_PLAN" != head-layer ]; then '
                'PLAN_TAG="$(echo "$EXECUTION_PLAN" | tr - _)"; '
                'OUTPUT_TAG="${OUTPUT_TAG}.plan_${PLAN_TAG}"; fi',
                'OUTPUT_DIR="outputs_${OUTPUT_TAG}"',
                'CACHE_PATH="tq_cache_${OUTPUT_TAG}.bin"',
                'rm -rf "$ROOT/$OUTPUT_DIR"',
                'rm -f "$ROOT/$CACHE_PATH"',
                'exec "$ROOT/turboquant_full_model" --plan "$ROOT/full_model.plan" '
                '--kv-mode "$KV_MODE" --token-mode teacher --chunk-size 128 '
                '--output-dir "$OUTPUT_DIR" --cache-path "$CACHE_PATH" '
                '--kv-store "$KV_STORE" --dump-intermediates "$DUMP_INTERMEDIATES" '
                '--performance "$PERFORMANCE" --kv-capacity "$KV_CAPACITY" '
                '--cpu-attention-algorithm "$CPU_ATTENTION_ALGORITHM" '
                '--attention-shadow-reference "$ATTENTION_SHADOW_REFERENCE" '
                '--decoder-execution-plan "$EXECUTION_PLAN" '
                '$SHADOW_ARGS $CANARY_ARGS $BACKEND_ARGS $ATTENTION_ARGS $DECODER_ARGS',
                "",
            )
        )
    return "\n".join(
        (
            "#!/system/bin/sh",
            "set -eu",
            f"ROOT={remote_dir}",
            'cd "$ROOT"',
            'export LD_LIBRARY_PATH="$ROOT:/vendor/dsp/cdsp:/vendor/lib64:${LD_LIBRARY_PATH:-}"',
            'export ADSP_LIBRARY_PATH="$ROOT:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"',
            'KV_MODE="${1:-tq4-lm-wht}"',
            'case "$KV_MODE" in fp16|tq4-lm-wht) ;; *) echo "invalid KV mode" >&2; exit 64 ;; esac',
            'KV_APPEND_BACKEND="${2:-cpu}"',
            'case "$KV_APPEND_BACKEND" in cpu|htp) ;; *) echo "invalid KV append backend" >&2; exit 64 ;; esac',
            'ATTENTION_BACKEND="${3:-cpu}"',
            'case "$ATTENTION_BACKEND" in cpu|htp) ;; *) echo "invalid attention backend" >&2; exit 64 ;; esac',
            'KV_STORE="${4:-auto}"',
            'case "$KV_STORE" in auto|file|rpcmem) ;; *) echo "invalid KV store" >&2; exit 64 ;; esac',
            'DUMP_INTERMEDIATES="${5:-0}"',
            'case "$DUMP_INTERMEDIATES" in 0|1) ;; *) echo "invalid dump-intermediates" >&2; exit 64 ;; esac',
            'PERFORMANCE="${6:-0}"',
            'case "$PERFORMANCE" in 0|1) ;; *) echo "invalid performance mode" >&2; exit 64 ;; esac',
            'DECODE_STEPS="${7:-default}"',
            'case "$DECODE_STEPS" in default) ;; *[!0-9]*) echo "invalid decode steps" >&2; exit 64 ;; *) ;; esac',
            'KV_CAPACITY="${8:-plan}"',
            'case "$KV_CAPACITY" in plan|active) ;; *) echo "invalid KV capacity mode" >&2; exit 64 ;; esac',
            'CPU_ATTENTION_ALGORITHM="${9:-two-pass}"',
            'case "$CPU_ATTENTION_ALGORITHM" in two-pass|packed-online) ;; *) echo "invalid CPU attention algorithm" >&2; exit 64 ;; esac',
            'ATTENTION_SHADOW_REFERENCE="${10:-two-pass}"',
            'case "$ATTENTION_SHADOW_REFERENCE" in two-pass|packed-online) ;; *) echo "invalid attention shadow reference" >&2; exit 64 ;; esac',
            'ATTENTION_SHADOW_SEQUENCES="${11:-none}"',
            'case "$ATTENTION_SHADOW_SEQUENCES" in none) ;; *[!0-9,]*|,*|*,|*,,*) echo "invalid attention shadow sequences" >&2; exit 64 ;; esac',
            'DECODER_BACKEND="${12:-cpu}"',
            'case "$DECODER_BACKEND" in cpu|htp) ;; *) echo "invalid decoder backend" >&2; exit 64 ;; esac',
            'EXECUTION_PLAN="${13:-auto}"',
            'if [ "$EXECUTION_PLAN" = encode-attention ]; then EXECUTION_PLAN=layer-fused; fi',
            'if [ "$EXECUTION_PLAN" = auto ]; then '
            'if [ "$KV_APPEND_BACKEND" = htp ] && [ "$ATTENTION_BACKEND" = htp ]; then '
            'EXECUTION_PLAN=layer-layer; else EXECUTION_PLAN=head-layer; fi; fi',
            'case "$EXECUTION_PLAN" in head-head|head-layer|layer-head|layer-layer|layer-fused) ;; *) echo "invalid execution plan" >&2; exit 64 ;; esac',
            'BACKEND_ARGS=""',
            'if [ "$KV_APPEND_BACKEND" = htp ]; then '
            'export ADSP_LIBRARY_PATH="$ROOT/kv_append:$ADSP_LIBRARY_PATH"; '
            'BACKEND_ARGS="--kv-append-backend htp --kv-append-adapter-dir $ROOT/kv_append"; fi',
            'ATTENTION_ARGS=""',
            'OUTPUT_DIR="outputs"',
            'CACHE_PATH="tq_cache.bin"',
            'OUTPUT_TAG="$KV_MODE"',
            'if [ "$ATTENTION_BACKEND" = cpu ] && [ "$CPU_ATTENTION_ALGORITHM" = packed-online ]; then '
            'OUTPUT_TAG="${KV_MODE}.cpu_packed_online"; '
            'OUTPUT_DIR="outputs_${OUTPUT_TAG}"; CACHE_PATH="tq_cache_${OUTPUT_TAG}.bin"; fi',
            'if [ "$ATTENTION_BACKEND" = cpu ] && [ "$KV_STORE" = rpcmem ]; then '
            'if [ "$CPU_ATTENTION_ALGORITHM" = packed-online ]; then '
            'OUTPUT_TAG="${KV_MODE}.cpu_packed_online.rpcmem"; '
            'OUTPUT_DIR="outputs_${OUTPUT_TAG}"; CACHE_PATH="tq_cache_${OUTPUT_TAG}.bin"; else '
            'OUTPUT_DIR="outputs_cpu_attention_rpcmem"; '
            'CACHE_PATH="tq_cache_cpu_attention_rpcmem.bin"; fi; fi',
            'if [ "$ATTENTION_BACKEND" = htp ]; then '
            'export ADSP_LIBRARY_PATH="$ROOT/kv_attention:$ADSP_LIBRARY_PATH"; '
            'ATTENTION_ARGS="--attention-backend htp --attention-adapter-dir $ROOT/kv_attention"; '
            'OUTPUT_TAG="${KV_MODE}.htp_attention"; '
            'OUTPUT_DIR="outputs_htp_attention"; CACHE_PATH="tq_cache_htp_attention.bin"; fi',
            'if [ "$KV_APPEND_BACKEND" = cpu ]; then case '
            '"$KV_STORE:$ATTENTION_BACKEND:$CPU_ATTENTION_ALGORITHM:$ATTENTION_SHADOW_SEQUENCES" in '
            'auto:cpu:two-pass:none|file:cpu:two-pass:none) ;; '
            '*) OUTPUT_TAG="${OUTPUT_TAG}.cpu_append"; '
            'OUTPUT_DIR="outputs_${OUTPUT_TAG}"; CACHE_PATH="tq_cache_${OUTPUT_TAG}.bin" ;; esac; fi',
            'SHADOW_ARGS=""',
            'if [ "$ATTENTION_SHADOW_SEQUENCES" != none ]; then '
            'REFERENCE_TAG="$(echo "$ATTENTION_SHADOW_REFERENCE" | tr - _)"; '
            'SEQUENCE_TAG="$(echo "$ATTENTION_SHADOW_SEQUENCES" | tr , -)"; '
            'OUTPUT_TAG="${OUTPUT_TAG}.shadow_${REFERENCE_TAG}.s${SEQUENCE_TAG}"; '
            'OUTPUT_DIR="outputs_${OUTPUT_TAG}"; CACHE_PATH="tq_cache_${OUTPUT_TAG}.bin"; '
            'SHADOW_ARGS="--attention-shadow-sequences $ATTENTION_SHADOW_SEQUENCES"; fi',
            'DECODER_ARGS=""',
            'if [ "$DECODER_BACKEND" = htp ]; then '
            'if [ "$KV_APPEND_BACKEND" != htp ] || [ "$ATTENTION_BACKEND" != htp ] || [ "$KV_STORE" != rpcmem ]; then '
            'echo "HTP decoder requires HTP append, HTP attention and rpcmem" >&2; exit 64; fi; '
            'DECODER_ARGS="--decoder-backend htp --decoder-adapter-dir $ROOT/kv_attention"; '
            'OUTPUT_TAG="${OUTPUT_TAG}.htp_decoder"; '
            'OUTPUT_DIR="outputs_${OUTPUT_TAG}"; CACHE_PATH="tq_cache_${OUTPUT_TAG}.bin"; fi',
            'if [ "$EXECUTION_PLAN" != head-layer ]; then '
            'PLAN_TAG="$(echo "$EXECUTION_PLAN" | tr - _)"; '
            'OUTPUT_TAG="${OUTPUT_TAG}.plan_${PLAN_TAG}"; '
            'OUTPUT_DIR="outputs_${OUTPUT_TAG}"; CACHE_PATH="tq_cache_${OUTPUT_TAG}.bin"; fi',
            'rm -rf "$ROOT/$OUTPUT_DIR"',
            'rm -f "$ROOT/$CACHE_PATH"',
            'DECODE_ARGS=""',
            'if [ "$DECODE_STEPS" != default ]; then DECODE_ARGS="--decode-steps $DECODE_STEPS"; fi',
            'exec "$ROOT/turboquant_full_model" --plan "$ROOT/full_model.plan" '
            '--kv-mode "$KV_MODE" --output-dir "$OUTPUT_DIR" '
            '--cache-path "$CACHE_PATH" --kv-store "$KV_STORE" '
            '--dump-intermediates "$DUMP_INTERMEDIATES" --performance "$PERFORMANCE" '
            '--kv-capacity "$KV_CAPACITY" '
            '--cpu-attention-algorithm "$CPU_ATTENTION_ALGORITHM" '
            '--attention-shadow-reference "$ATTENTION_SHADOW_REFERENCE" '
            '--decoder-execution-plan "$EXECUTION_PLAN" '
            '$SHADOW_ARGS $DECODE_ARGS $BACKEND_ARGS $ATTENTION_ARGS $DECODER_ARGS',
            "",
        )
    )


def stage_artifacts(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    remote_dir = validate_remote_dir(args.remote_dir)
    input_source, static_sources = validate_stage_source_files(artifact_dir, manifest)
    for shard in manifest["context_shards"]:
        path = artifact_dir / shard["binary"]
        if not path.exists() or sha256_file(path) != shard.get("context_sha256"):
            raise RuntimeError(f"run context first; stale/missing {path}")
    decoder_layer_dir = getattr(args, "decoder_layer_dir", None)
    layer_receipt = None
    layer_source_dir = None
    if decoder_layer_dir is not None:
        if getattr(args, "attention_adapter_dir", None) is None:
            raise ValueError("--decoder-layer-dir requires --attention-adapter-dir")
        layer_source_dir = Path(decoder_layer_dir).expanduser().resolve()
        layer_receipt = _validate_decoder_layer_receipt(
            layer_source_dir, artifact_dir, manifest,
            Path(args.attention_adapter_dir).expanduser().resolve(),
        )
    plan = build_device_plan(manifest)
    env = QnnEnv.discover(args.sdk_root)
    ndk_root = Path(args.ndk_root or os.environ.get("ANDROID_NDK_ROOT", "")).expanduser()
    if not ndk_root.is_dir():
        raise FileNotFoundError("set ANDROID_NDK_ROOT or pass --ndk-root")
    stage_dir = args.stage_dir.resolve()
    if stage_dir.exists() and not args.force:
        raise FileExistsError(f"stage exists: {stage_dir}; pass --force")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    for source in static_sources:
        destination = stage_dir / source.relative_to(artifact_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    input_destination = stage_dir / input_source.relative_to(artifact_dir)
    input_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_source, input_destination)
    (stage_dir / "contexts").mkdir()
    for shard in manifest["context_shards"]:
        shutil.copy2(artifact_dir / shard["binary"], stage_dir / shard["binary"])
    adapter_dir = getattr(args, "kv_append_adapter_dir", None)
    if adapter_dir is not None:
        adapter_source = Path(adapter_dir).expanduser().resolve()
        adapter_target = stage_dir / "kv_append"
        adapter_target.mkdir()
        for relative in sorted(optional_stage_files()):
            name = relative.rsplit("/", 1)[-1]
            source = adapter_source / name
            if not source.is_file():
                raise FileNotFoundError(
                    f"KV append adapter artifact missing: {source}"
                )
            destination = stage_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        shared_skel = adapter_source / "libOpPkgExample_v81skel.so"
        if not shared_skel.is_file():
            raise FileNotFoundError(f"KV append V81 package missing: {shared_skel}")
        shutil.copy2(shared_skel, stage_dir / "libOpPkgExample_v81skel.so")
    attention_dir = getattr(args, "attention_adapter_dir", None)
    if attention_dir is not None:
        attention_source = Path(attention_dir).expanduser().resolve()
        for relative in sorted(optional_attention_stage_files()):
            name = relative.rsplit("/", 1)[-1]
            source = attention_source / name
            if not source.is_file():
                raise FileNotFoundError(
                    f"HTP decode-attention adapter artifact missing: {source}"
                )
            destination = stage_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        # CDSP resolves the V81 package by basename from the process cwd.  The
        # Phase-4 package is the authoritative unified four-op skel (append +
        # attention).  When a historical Phase-3 append-only directory is
        # supplied alongside it, replace only its V81 skel copy; its ARM
        # provider/model libraries remain valid for the append adapter.
        root_skel = stage_dir / "libOpPkgExample_v81skel.so"
        attention_skel = stage_dir / "kv_attention/libOpPkgExample_v81skel.so"
        shutil.copy2(attention_skel, root_skel)
        append_skel = stage_dir / "kv_append/libOpPkgExample_v81skel.so"
        if append_skel.exists():
            shutil.copy2(attention_skel, append_skel)
    if layer_receipt is not None and layer_source_dir is not None:
        target_dir = stage_dir / "kv_attention/decoder_layer"
        target_dir.mkdir(parents=True)
        for name in sorted({item["binary"] for item in layer_receipt["contexts"]}):
            shutil.copy2(layer_source_dir / name, target_dir / name)
        shutil.copy2(layer_source_dir / "decoder_layer_receipt.json", target_dir / "decoder_layer_receipt.json")
    (stage_dir / "full_model.plan").write_text(plan)
    _compile_runner(env.sdk_root, ndk_root, stage_dir / "turboquant_full_model")
    for source in _runtime_files(env):
        if not source.exists():
            raise FileNotFoundError(f"QAIRT runtime file missing: {source}")
        shutil.copy2(source, stage_dir / source.name)
    script = stage_dir / "run_device.sh"
    script.write_text(_device_script(remote_dir, manifest))
    script.chmod(0o755)
    deploy_manifest = {
        "schema_version": 1,
        "source_manifest_sha256": sha256_file(artifact_dir / "manifest.json"),
        "model": manifest["model"],
        "schedule": manifest["schedule"],
        "kv_attention_contract": manifest["kv_attention_contract"],
        "device_kv_interface": manifest["device_kv_interface"],
        "context_shards": [
            {
                "index": shard["index"],
                "binary": shard["binary"],
                "sha256": shard["context_sha256"],
                "graphs": len(shard["graph_keys"]),
            }
            for shard in manifest["context_shards"]
        ],
    }
    _atomic_json(stage_dir / "deploy_manifest.json", deploy_manifest)
    files = stage_file_hashes(stage_dir)
    assert_minimal_stage(
        files,
        require_complete=True,
        num_layers=int(manifest["model"]["num_hidden_layers"]),
    )
    provenance = StageProvenance(
        source_manifest_sha256=sha256_file(artifact_dir / "manifest.json"),
        runner_source_sha256=full_model_native_source_sha256(ROOT),
        plan_sha256=sha256_bytes(plan.encode()),
        remote_dir=remote_dir,
        files=files,
    ).to_dict()
    _atomic_json(stage_dir / "stage_provenance.json", provenance)
    print(f"staged minimal persistent full-model runtime at {stage_dir}")


def _verify_stage(stage_dir: Path, artifact_dir: Path, remote_dir: str) -> dict[str, object]:
    provenance_path = stage_dir / "stage_provenance.json"
    if not provenance_path.exists():
        raise FileNotFoundError("stage has no provenance; run stage again")
    provenance = json.loads(provenance_path.read_text())
    expected = {
        "schema_version": STAGE_PROVENANCE_SCHEMA,
        "source_manifest_sha256": sha256_file(artifact_dir / "manifest.json"),
        "runner_source_sha256": full_model_native_source_sha256(ROOT),
        "plan_sha256": sha256_file(stage_dir / "full_model.plan"),
        "remote_dir": remote_dir,
        "files": stage_file_hashes(stage_dir),
    }
    if provenance != expected:
        raise RuntimeError("stage provenance is stale or a staged byte changed; run stage again")
    source_manifest = json.loads((artifact_dir / "manifest.json").read_text())
    model = source_manifest.get("model")
    num_layers = (
        int(model["num_hidden_layers"])
        if isinstance(model, Mapping) and "num_hidden_layers" in model
        else EXPECTED_NUM_LAYERS
    )
    assert_minimal_stage(
        expected["files"],
        require_complete=True,
        num_layers=num_layers,
    )
    return provenance


def _validate_decoder_layer_receipt(
    directory: Path, artifact_dir: Path, manifest: Mapping[str, object],
    adapter_dir: Path, expected_execution_plan: str | None = None,
) -> dict[str, object]:
    """Bind every integrated context to its immutable source model and bytes."""
    receipt = json.loads((directory / "decoder_layer_receipt.json").read_text())
    plan = receipt.get("execution_plan", "decoder-layer-fused-encode-attention")
    if isinstance(plan, str):
        plan = canonical_execution_plan(plan)
    if (plan not in ("decoder-layer-separate-encode-attention", "decoder-layer-fused-encode-attention") or
            (expected_execution_plan is not None and
             plan != canonical_execution_plan(expected_execution_plan))):
        raise RuntimeError("decoder-layer context execution plan differs from request")
    layers = int(manifest["model"]["num_hidden_layers"])
    if (receipt.get("schema_version") != 2
            or receipt.get("context_shard_layers") != 4
            or receipt.get("status") != "BUILT_REQUIRES_HARDWARE_CORRECTNESS"
            or receipt.get("source_manifest_sha256") != sha256_file(artifact_dir / "manifest.json")
            or receipt.get("model_source_sha256") != sha256_file(ROOT / "device/tq_htp_decoder_layer_model.cpp")
            or receipt.get("model") != manifest["model"]
            or receipt.get("rows") != 128
            or receipt.get("kv_state_contract") != "current_packed_split_io_slots_v1"
            or receipt.get("state_layout_words") != 12
            or receipt.get("debug_outputs") is not False):
        raise RuntimeError("decoder-layer receipt has incompatible model/rows/debug contract")
    from turboquant_qnn.runtime.device_kv import DeviceKVLayout

    model = manifest["model"]
    layout = DeviceKVLayout(layers, int(model["num_key_value_heads"]),
                            int(model["head_dim"]), int(receipt["capacity"]))
    if receipt.get("kv_state_bytes") != layout.total_bytes:
        raise RuntimeError("decoder-layer state allocation differs from CURRENT_PACKED layout")
    packages = receipt.get("op_package_runtime_sha256")
    names = {"libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so"}
    if (not isinstance(packages, dict) or set(packages) != names
            or any(packages[name] != sha256_file(adapter_dir / name) for name in names)):
        raise RuntimeError("decoder-layer context and runtime op packages differ")
    contexts = receipt.get("contexts", [])
    if (receipt.get("requested_layers") != list(range(layers))
            or not isinstance(contexts, list)
            or [item.get("layer") for item in contexts] != list(range(layers))):
        raise RuntimeError("decoder-layer receipt must contain every layer exactly once in order")
    verified_shards: dict[str, tuple[str, int]] = {}
    for layer, item in enumerate(contexts):
        shard = layer // 4
        name = f"decoder_layers_s{shard:03d}_r128.SM8850.bin"
        if name not in verified_shards:
            verified_shards[name] = (sha256_file(directory / name),
                                     (directory / name).stat().st_size)
        digest, size = verified_shards[name]
        state_layout = [
            1, layout.total_bytes,
            layout.key_indices_offset + layer * layout.index_layer_stride,
            layout.value_indices_offset + layer * layout.index_layer_stride,
            layout.key_norms_offset + layer * layout.norm_layer_stride,
            layout.value_norms_offset + layer * layout.norm_layer_stride,
            layout.num_kv_heads, layout.max_tokens, layout.head_dim,
            layout.index_head_stride, layout.norm_head_stride, 0,
        ]
        if (item.get("binary") != name
                or item.get("context_index") != shard
                or item.get("graph_name") != decoder_layer_graph_name(layer, 128, plan)
                or item.get("state_layout") != state_layout
                or item.get("sha256") != digest
                or item.get("bytes") != size):
            raise RuntimeError(f"decoder-layer context inventory mismatch at layer {layer}")
    return receipt


def _validate_attention_build_receipt(
    stage_dir: Path,
    manifest: Mapping[str, object],
    *,
    performance: bool,
    kv_capacity: str,
) -> dict[str, object]:
    """Bind an HTP-attention run to one audited adapter build.

    Profile-instrumented graphs have a different output contract and must not
    be used for canonical correctness/PPL runs.  Conversely, a profiling run
    must not silently consume an uninstrumented graph.  The receipt also binds
    every adapter/model byte and its compile-time geometry to this stage.
    """

    if kv_capacity not in ("plan", "active"):
        raise ValueError("--kv-capacity must be plan or active")
    relative_receipt = "kv_attention/attention_build_receipt.json"
    receipt_path = stage_dir / relative_receipt
    if not receipt_path.is_file():
        raise FileNotFoundError(
            "HTP attention stage has no Phase-4 build receipt; restage from "
            "an audited --attention-adapter-dir"
        )
    try:
        receipt = json.loads(receipt_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("Phase-4 attention build receipt is unreadable") from error
    if not isinstance(receipt, dict) or type(receipt.get("schema_version")) is not int:
        raise RuntimeError("Phase-4 attention build receipt schema is invalid")
    if receipt["schema_version"] != 1:
        raise RuntimeError("unsupported Phase-4 attention build receipt schema")
    instrumented = receipt.get("profile_instrumented")
    if type(instrumented) is not bool:
        raise RuntimeError(
            "Phase-4 attention build receipt has no boolean profile mode"
        )
    if instrumented != performance:
        raise RuntimeError(
            "Phase-4 attention adapter profile mode does not match --performance: "
            f"receipt={instrumented} requested={performance}; use separate canonical "
            "and instrumented adapter stages"
        )

    model = manifest["model"]
    kv_interface = manifest["device_kv_interface"]
    active_capacity = execution_input_tokens(manifest)
    expected_geometry = {
        "layers": int(model["num_hidden_layers"]),
        "query_heads": int(model["num_attention_heads"]),
        "kv_heads": int(model["num_key_value_heads"]),
        "head_dim": int(model["head_dim"]),
        "capacity_mode": kv_capacity,
        "fp16_capacity": active_capacity,
        "tq4_capacity": (
            int(kv_interface["max_tokens"])
            if kv_capacity == "plan"
            else active_tq4_capacity(manifest)
        ),
        "row_shapes": [1, 16, 128],
    }
    geometry = receipt.get("geometry")
    if not isinstance(geometry, dict) or geometry != expected_geometry:
        raise RuntimeError(
            "Phase-4 attention adapter geometry/capacity does not match the "
            f"manifest and --kv-capacity: receipt={geometry!r} "
            f"expected={expected_geometry!r}"
        )
    for key, expected_value in expected_geometry.items():
        actual_value = geometry[key]
        if key == "row_shapes":
            if not isinstance(actual_value, list) or any(
                type(value) is not int for value in actual_value
            ):
                raise RuntimeError("Phase-4 attention row-shape types are invalid")
        elif type(actual_value) is not type(expected_value):
            raise RuntimeError(
                f"Phase-4 attention geometry field {key!r} has an invalid type"
            )

    plan = receipt.get("plan")
    if not isinstance(plan, dict):
        raise RuntimeError("Phase-4 attention build receipt has no plan binding")
    # Keep the source-plan digest well formed as provenance, but do not demand
    # byte identity with the staged plan: unrelated linear-graph fields (for
    # example numeric_format) may evolve without changing any attention
    # compile-time input.  The complete attention-relevant geometry is checked
    # field-by-field above.
    checked_sha256(
        plan.get("sha256"), field="phase4_attention_build_receipt.plan.sha256"
    )

    attention_files = optional_attention_stage_files()
    artifact_paths = {
        Path(relative).name: relative
        for relative in attention_files
        if relative.endswith(".so")
    }
    if len(artifact_paths) != sum(
        1 for relative in attention_files if relative.endswith(".so")
    ):
        raise RuntimeError("Phase-4 attention stage has duplicate artifact basenames")
    artifact_sha = receipt.get("artifact_sha256")
    if not isinstance(artifact_sha, dict) or set(artifact_sha) != set(artifact_paths):
        raise RuntimeError(
            "Phase-4 attention receipt artifact inventory does not match the "
            f"runtime adapter inventory: receipt={sorted(artifact_sha) if isinstance(artifact_sha, dict) else artifact_sha!r} "
            f"expected={sorted(artifact_paths)}"
        )
    changed: list[str] = []
    for name, relative in sorted(artifact_paths.items()):
        expected_sha = checked_sha256(
            artifact_sha[name],
            field=f"phase4_attention_build_receipt.artifact_sha256[{name}]",
        )
        path = stage_dir / relative
        if not path.is_file() or sha256_file(path) != expected_sha:
            changed.append(relative)
    skel_sha = checked_sha256(
        artifact_sha["libOpPkgExample_v81skel.so"],
        field=(
            "phase4_attention_build_receipt.artifact_sha256"
            "[libOpPkgExample_v81skel.so]"
        ),
    )
    for relative in (
        "libOpPkgExample_v81skel.so",
        "kv_append/libOpPkgExample_v81skel.so",
    ):
        path = stage_dir / relative
        if path.exists() and (not path.is_file() or sha256_file(path) != skel_sha):
            changed.append(relative)
    if changed:
        raise RuntimeError(
            "staged Phase-4 attention bytes differ from their build receipt: "
            f"changed={sorted(changed)}"
        )
    return receipt


def _validate_decoder_build_receipt(
    stage_dir: Path,
    manifest: Mapping[str, object],
    attention_receipt: Mapping[str, object],
) -> dict[str, object]:
    """Bind Phase-5 glue/adapter sources to the unified package bytes."""

    relative = "kv_attention/decoder_build_receipt.json"
    path = stage_dir / relative
    if not path.is_file():
        raise FileNotFoundError(
            "HTP resident decoder stage has no Phase-5 build receipt"
        )
    try:
        receipt = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("Phase-5 decoder build receipt is unreadable") from error
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema_version") != 1
        or receipt.get("status") != "BUILD_VERIFIED_NOT_HARDWARE_VALIDATED"
    ):
        raise RuntimeError("Phase-5 decoder build receipt schema/status is invalid")
    parent_path = stage_dir / "kv_attention/attention_build_receipt.json"
    if receipt.get("phase4_parent_receipt_sha256") != sha256_file(parent_path):
        raise RuntimeError("Phase-5 receipt does not bind the staged unified package")
    model = manifest["model"]
    geometry = receipt.get("geometry")
    expected_extension = {
        "hidden_size": int(model["hidden_size"]),
        "intermediate_size": int(model["intermediate_size"]),
        "vocab_size": int(model["vocab_size"]),
    }
    if not isinstance(geometry, dict):
        raise RuntimeError("Phase-5 receipt has no geometry")
    for key, value in attention_receipt["geometry"].items():
        if geometry.get(key) != value:
            raise RuntimeError(f"Phase-5 receipt geometry differs at {key}")
    for key, value in expected_extension.items():
        if geometry.get(key) != value:
            raise RuntimeError(f"Phase-5 receipt model geometry differs at {key}")
    expected_sources = {
        "device/tq_decoder_resident_op.cpp": ROOT / "device/tq_decoder_resident_op.cpp",
        "device/tq_htp_decoder_resident_model.cpp": ROOT / "device/tq_htp_decoder_resident_model.cpp",
        "device/tq_decoder_resident_htp.cpp": ROOT / "device/tq_decoder_resident_htp.cpp",
        "device/tq_decoder_resident_api.h": ROOT / "device/tq_decoder_resident_api.h",
    }
    source_sha = receipt.get("source_sha256")
    if not isinstance(source_sha, dict) or set(source_sha) != set(expected_sources):
        raise RuntimeError("Phase-5 receipt source inventory is incomplete")
    changed_sources = [
        name
        for name, source in expected_sources.items()
        if source_sha.get(name) != sha256_file(source)
    ]
    if changed_sources:
        raise RuntimeError(
            f"Phase-5 decoder sources changed after adapter build: {changed_sources}"
        )
    if receipt.get("artifact_sha256") != attention_receipt.get("artifact_sha256"):
        raise RuntimeError("Phase-5 and Phase-4 receipts bind different package bytes")
    expected_contract = {
        "linear_transport": "fp16",
        "workspace": "single_rpcmem_allocation_per_row_shape",
        "hidden_host_roundtrips": 0,
        "cpu_elementwise_fallbacks": 0,
        "invocation_mem_registrations": 0,
        "glue_graph_executes_per_layer": 8,
    }
    if receipt.get("contract") != expected_contract:
        raise RuntimeError("Phase-5 decoder build contract differs")
    return receipt


def _windows_path(path: Path) -> str:
    path = path.resolve()
    text = str(path)
    if text.startswith("/mnt/") and len(text) > 6 and text[6] == "/":
        return text[5].upper() + ":" + text[6:]
    raise ValueError("Windows adb.exe requires --stage-dir under /mnt/<drive>")


def _adb(adb: Path, *arguments: str, capture: bool = False):
    return subprocess.run([str(adb), *arguments], check=True, text=True, capture_output=capture)


def _pull_device_file(adb: Path, remote: str, local: Path) -> None:
    """Windows adb may reject long cache filenames; rename locally under WSL."""
    target = _windows_path(local) if adb.suffix.lower() == ".exe" else str(local)
    if adb.suffix.lower() != ".exe" or len(target) < 248:
        _adb(adb, "pull", remote, target)
        return
    parent = local.parent
    while len(_windows_path(parent)) > 180:
        parent = parent.parent
    with tempfile.TemporaryDirectory(prefix=".tq-adb-pull-", dir=parent) as temporary:
        short = Path(temporary) / "payload.bin"
        _adb(adb, "pull", remote, _windows_path(short))
        if not short.is_file():
            raise RuntimeError("adb did not create the requested cache file")
        short.replace(local)


def _getprop(adb: Path, name: str) -> str:
    completed = _adb(adb, "shell", "getprop", name, capture=True)
    values = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(values) != 1:
        raise RuntimeError(f"device property {name} is missing/ambiguous: {values}")
    return values[0]


def _require_s26_target(adb: Path) -> dict[str, str]:
    identity = {
        "product_model": _getprop(adb, "ro.product.model"),
        "soc_model": _getprop(adb, "ro.soc.model"),
    }
    if identity != {"product_model": "SM-S948N", "soc_model": "SM8850"}:
        raise RuntimeError(f"connected device is not the required S26 Ultra/SM8850: {identity}")
    return identity


def _verify_pushed_stage(
    adb: Path, remote_dir: str, expected: Mapping[str, str]
) -> None:
    paths = sorted(expected)
    command = f"cd {remote_dir} && sha256sum " + " ".join(f"./{path}" for path in paths)
    completed = _adb(adb, "shell", command, capture=True)
    verify_remote_file_hashes(expected, completed.stdout)


def _remote_stage_files(adb: Path, remote_dir: str) -> set[str]:
    special = _adb(
        adb,
        "shell",
        f"cd {remote_dir} && find . -mindepth 1 ! -type d ! -type f -print",
        capture=True,
    )
    if special.stdout:
        raise RuntimeError(
            "remote stage contains a symlink or another non-regular entry; "
            "rerun without --resume-remote to replace the isolated stage"
        )
    completed = _adb(
        adb,
        "shell",
        f"cd {remote_dir} && find . -type f -print0",
        capture=True,
    )
    return parse_remote_file_inventory(completed.stdout)


def _prepare_remote_stage(
    adb: Path, remote_dir: str, *, resume: bool
) -> None:
    quoted = shlex.quote(remote_dir)
    if not resume:
        _adb(adb, "shell", f"rm -rf {quoted} && mkdir -p {quoted}")
        return
    probe = _adb(
        adb,
        "shell",
        f"if [ -L {quoted} ]; then printf symlink; "
        f"elif [ -e {quoted} ] && [ ! -d {quoted} ]; then printf non-directory; fi",
        capture=True,
    )
    if probe.stdout:
        raise RuntimeError(
            "remote stage root is a symlink or non-directory; "
            "rerun without --resume-remote to replace it safely"
        )
    _adb(adb, "shell", f"mkdir -p {quoted}")
    verified = _adb(
        adb,
        "shell",
        f"if [ -d {quoted} ] && [ ! -L {quoted} ]; then printf directory; fi",
        capture=True,
    )
    if verified.stdout != "directory":
        raise RuntimeError("remote stage root changed while preparing resume")


def _remote_stage_hashes(
    adb: Path, remote_dir: str, paths: Iterable[str]
) -> dict[str, str]:
    canonical = sorted(set(paths))
    if not canonical:
        return {}
    command = f"cd {remote_dir} && sha256sum " + " ".join(
        shlex.quote(f"./{path}") for path in canonical
    )
    completed = _adb(adb, "shell", command, capture=True)
    return parse_remote_file_hashes(completed.stdout)


def _remove_unexpected_remote_files(
    adb: Path, remote_dir: str, unexpected: Iterable[str]
) -> None:
    paths = sorted(set(unexpected))
    if not paths:
        return
    command = f"cd {remote_dir} && rm -f " + " ".join(
        shlex.quote(f"./{path}") for path in paths
    )
    _adb(adb, "shell", command)


def _push_stage_files(
    adb: Path,
    stage_dir: Path,
    remote_dir: str,
    paths: Iterable[str],
) -> None:
    by_parent: dict[str, list[str]] = defaultdict(list)
    for path in sorted(set(paths)):
        parent = Path(path).parent.as_posix()
        by_parent[parent].append(path)
    total = sum(len(values) for values in by_parent.values())
    pushed = 0
    for parent, relative_paths in sorted(
        by_parent.items(),
        key=lambda item: max((stage_dir / path).stat().st_size for path in item[1]),
        reverse=True,
    ):
        remote_parent = remote_dir if parent == "." else f"{remote_dir}/{parent}"
        _adb(adb, "shell", f"mkdir -p {shlex.quote(remote_parent)}")
        local_paths = [
            _windows_path(stage_dir / path)
            if adb.suffix.lower() == ".exe"
            else str(stage_dir / path)
            for path in relative_paths
        ]
        print(
            f"push stage group {parent} ({len(relative_paths)} files, "
            f"{pushed + 1}-{pushed + len(relative_paths)}/{total})",
            flush=True,
        )
        _adb(adb, "push", *local_paths, remote_parent + "/")
        pushed += len(relative_paths)


_EXECUTION_PLAN_RE = re.compile(
    r"^TQ_EXECUTION_PLAN name=(head-head|head-layer|layer-head|layer-layer|decoder-layer-separate-encode-attention|decoder-layer-fused-encode-attention|decoder-layer-split|decoder-layer-fused|layer-fused|decoder-layer) "
    r"kv_encode_granularity=(head|layer) attention_granularity=(head|layer) "
    r"kv_encode_executes_per_layer=(\d+) "
    r"(?:kv_encode_op_scope=(single-head|all-head) kv_encode_ops_per_graph=(\d+) )?"
    r"attention_executes_per_layer=(\d+) "
    r"(?:fusion=(none|encode-append-attention|decoder-layer) )?"
    r"pid=(\d+)$",
    re.MULTILINE,
)


def _parse_execution_plan(
    log: str, requested: str, manifest: Mapping[str, object]
) -> dict[str, object]:
    matches = _EXECUTION_PLAN_RE.findall(log)
    if len(matches) != 1:
        raise RuntimeError("device log must carry exactly one execution-plan marker")
    (name, append_granularity, attention_granularity, append_executes,
     append_op_scope, append_ops_per_graph, attention_executes, fusion,
     _pid) = matches[0]
    kv_heads = int(manifest["model"]["num_key_value_heads"])
    query_heads = int(manifest["model"]["num_attention_heads"])
    layer_encode = requested.startswith("layer-") or requested in DECODER_LAYER_PLANS
    expected = {
        "name": requested,
        "kv_encode_granularity": "layer" if layer_encode else "head",
        "attention_granularity": "head" if requested.endswith("-head") else "layer",
        "kv_encode_executes_per_layer": 1 if layer_encode else kv_heads * 2,
        "kv_encode_op_scope": "all-head" if layer_encode else "single-head",
        "kv_encode_ops_per_graph": 1,
        "attention_executes_per_layer": query_heads if requested.endswith("-head") else 1,
        "fusion": ("decoder-layer" if requested in DECODER_LAYER_PLANS else
                   "encode-append-attention" if requested == "layer-fused" else "none"),
    }
    actual: dict[str, object] = {
        # Preserve the requested historical spelling when scoring old evidence,
        # but never accept the other op variant through alias normalization.
        "name": requested if canonical_execution_plan(name) == canonical_execution_plan(requested) else name,
        "kv_encode_granularity": append_granularity,
        "attention_granularity": attention_granularity,
        "kv_encode_executes_per_layer": int(append_executes),
        "kv_encode_op_scope": append_op_scope or (
            "all-head" if layer_encode else "single-head"
        ),
        "kv_encode_ops_per_graph": (
            int(append_ops_per_graph) if append_ops_per_graph else 1
        ),
        "attention_executes_per_layer": int(attention_executes),
        # Logs captured before layer-fused was introduced have no fusion
        # field. Treat that historical spelling as the separate-op plan.
        "fusion": fusion or "none",
    }
    if actual != expected:
        raise RuntimeError(
            f"device execution-plan marker differs from request: actual={actual} expected={expected}"
        )
    return actual


_KV_APPEND_SUMMARY_RE = re.compile(
    r"^KV_APPEND_BACKEND_SUMMARY backend=(cpu|htp) htp_append_calls=(\d+) "
    r"cpu_append_calls=(\d+) cpu_attention_calls=(\d+) "
    r"htp_attention_calls=(\d+) "
    r"adapter_graph_executes=(\d+) adapter_input_copies=(\d+) "
    r"adapter_input_copy_bytes=(\d+) kv_output_staging_copies=(\d+) "
    r"adapter_sessions_created=(\d+) adapter_persistent_mem_registrations=(\d+) "
    r"adapter_transient_mem_registrations=(\d+) adapter_rejected_calls=(\d+) "
    r"(?:granularity=(head|layer|fused|integrated|cpu) executes_per_logical_call=(\d+) )?"
    r"host_fallback=0 pid=(\d+)$",
    re.MULTILINE,
)


def _parse_kv_append_backend_summary(
    log: str,
    *,
    expected_backend: str,
    execution: Mapping[str, object],
    manifest: Mapping[str, object],
    execution_plan: str = "head-layer",
) -> dict[str, object]:
    """Fail closed on the runner's KV append backend evidence line.

    The runner already asserts these counters internally; re-deriving the
    expectations here means a silently patched runner cannot claim an HTP run
    it did not perform.  Appends == commits == CPU attention calls, adapter
    executes == appends * kv_heads * 2, zero staging copies, one session.
    """

    execution_plan = canonical_execution_plan(execution_plan)
    matches = _KV_APPEND_SUMMARY_RE.findall(log)
    if len(matches) != 1:
        raise RuntimeError("device log must carry exactly one KV append backend summary")
    (backend, htp_calls, cpu_calls, cpu_attention_calls, htp_attention_calls,
     executes, input_copies,
     input_copy_bytes, staging, sessions, persistent_regs, transient_regs,
     rejected, granularity, executes_per_call, _pid) = matches[0]
    summary = {
        "backend": backend,
        "htp_append_calls": int(htp_calls),
        "cpu_append_calls": int(cpu_calls),
        "cpu_attention_calls": int(cpu_attention_calls),
        "htp_attention_calls": int(htp_attention_calls),
        "adapter_graph_executes": int(executes),
        "adapter_input_copies": int(input_copies),
        "adapter_input_copy_bytes": int(input_copy_bytes),
        "kv_output_staging_copies": int(staging),
        "adapter_sessions_created": int(sessions),
        "adapter_persistent_mem_registrations": int(persistent_regs),
        "adapter_transient_mem_registrations": int(transient_regs),
        "adapter_rejected_calls": int(rejected),
        "granularity": granularity or (
            "cpu" if backend == "cpu" else
            (("integrated" if execution_plan == "decoder-layer-separate-encode-attention" else "fused") if execution_plan in ("layer-fused", *DECODER_LAYER_PLANS) else
             ("layer" if execution_plan.startswith("layer-") else "head"))
        ),
        "executes_per_logical_call": int(executes_per_call) if executes_per_call else (
            0 if backend == "cpu" else
            (0 if execution_plan in ("layer-fused", *DECODER_LAYER_PLANS) else
             1 if execution_plan.startswith("layer-") else
             int(manifest["model"]["num_key_value_heads"]) * 2)
        ),
        "host_fallback": False,
    }
    if backend != expected_backend:
        raise RuntimeError(
            f"device ran KV append backend {backend!r}, expected {expected_backend!r}"
        )
    appends = int(execution["kv_commits"])
    kv_heads = int(manifest["model"]["num_key_value_heads"])
    layer_append = execution_plan.startswith("layer-")
    fused = execution_plan in ("layer-fused", *DECODER_LAYER_PLANS)
    if backend == "htp":
        expected = {
            "htp_append_calls": appends,
            "cpu_append_calls": 0,
            "adapter_graph_executes": (
                0 if fused else appends * (1 if layer_append else kv_heads * 2)
            ),
            "kv_output_staging_copies": 0,
            "adapter_sessions_created": 1,
            "adapter_rejected_calls": 0,
            "granularity": ("integrated" if execution_plan == "decoder-layer-separate-encode-attention" else "fused") if fused else ("layer" if layer_append else "head"),
            "executes_per_logical_call": 0 if fused else (1 if layer_append else kv_heads * 2),
        }
    else:
        expected = {
            "htp_append_calls": 0,
            "cpu_append_calls": appends,
            "adapter_graph_executes": 0,
            "kv_output_staging_copies": 0,
            "adapter_sessions_created": 0,
            "adapter_rejected_calls": 0,
            "granularity": "cpu",
            "executes_per_logical_call": 0,
        }
    mismatched = {
        key: (summary[key], value)
        for key, value in expected.items()
        if summary[key] != value
    }
    if backend == "htp" and layer_append and not fused and appends > 0:
        # Layer append registers the explicit current-slot schedule before
        # execution. Head append still uses its historical transient handles.
        if summary["adapter_transient_mem_registrations"] != 0:
            mismatched["adapter_transient_mem_registrations"] = (
                summary["adapter_transient_mem_registrations"], 0
            )
        if summary["adapter_persistent_mem_registrations"] <= 0:
            mismatched["adapter_persistent_mem_registrations"] = (
                summary["adapter_persistent_mem_registrations"], "positive"
            )
    if summary["cpu_attention_calls"] + summary["htp_attention_calls"] != appends:
        mismatched["total_attention_calls"] = (
            summary["cpu_attention_calls"] + summary["htp_attention_calls"],
            appends,
        )
    if execution_plan in DECODER_LAYER_PLANS:
        for field in ("adapter_input_copies", "adapter_input_copy_bytes",
                      "adapter_transient_mem_registrations"):
            if summary[field] != 0:
                mismatched[field] = (summary[field], 0)
    if mismatched:
        raise RuntimeError(
            f"KV append backend counters differ from the executed schedule: {mismatched}"
        )
    return summary


_ATTENTION_SUMMARY_RE = re.compile(
    r"^ATTENTION_BACKEND_SUMMARY backend=(cpu|htp) "
    r"htp_attention_calls=(\d+) cpu_attention_calls=(\d+) "
    r"adapter_graph_executes=(\d+) adapter_input_copies=(\d+) "
    r"adapter_input_copy_bytes=(\d+) adapter_output_copies=(\d+) "
    r"adapter_output_copy_bytes=(\d+) kv_output_staging_copies=(\d+) "
    r"adapter_sessions_created=(\d+) adapter_persistent_mem_registrations=(\d+) "
    r"adapter_plane_reregistrations=(\d+) adapter_rejected_calls=(\d+) "
    r"(?:granularity=(head|layer|fused|integrated|cpu) executes_per_logical_call=(\d+) )?"
    r"dispatch=(\S+) dense_kv_materialization_bytes=(\d+) "
    r"host_fallback=0 pid=(\d+)$",
    re.MULTILINE,
)


def _parse_attention_backend_summary(
    log: str, *, expected_backend: str, execution: Mapping[str, object],
    manifest: Mapping[str, object] | None = None,
    execution_plan: str = "head-layer",
) -> dict[str, object]:
    """Independently prove CPU or one-layer/all-head HTP attention dispatch."""

    execution_plan = canonical_execution_plan(execution_plan)
    matches = _ATTENTION_SUMMARY_RE.findall(log)
    if len(matches) != 1:
        raise RuntimeError("device log must carry exactly one attention backend summary")
    (backend, htp_calls, cpu_calls, executes, input_copies, input_bytes,
     output_copies, output_bytes, staging, sessions, persistent_regs,
     transient_regs, rejected, granularity, executes_per_call, dispatch,
     dense_bytes, _pid) = matches[0]
    result = {
        "backend": backend,
        "htp_attention_calls": int(htp_calls),
        "cpu_attention_calls": int(cpu_calls),
        "adapter_graph_executes": int(executes),
        "adapter_input_copies": int(input_copies),
        "adapter_input_copy_bytes": int(input_bytes),
        "adapter_output_copies": int(output_copies),
        "adapter_output_copy_bytes": int(output_bytes),
        "kv_output_staging_copies": int(staging),
        "adapter_sessions_created": int(sessions),
        "adapter_persistent_mem_registrations": int(persistent_regs),
        "adapter_plane_reregistrations": int(transient_regs),
        "adapter_rejected_calls": int(rejected),
        "granularity": granularity or (
            "cpu" if backend == "cpu" else
            (("integrated" if execution_plan == "decoder-layer-separate-encode-attention" else "fused") if execution_plan in ("layer-fused", *DECODER_LAYER_PLANS) else
             ("head" if execution_plan.endswith("-head") else "layer"))
        ),
        "executes_per_logical_call": int(executes_per_call) if executes_per_call else (
            0 if backend == "cpu" or execution_plan in DECODER_LAYER_PLANS else
            ((int(manifest["model"]["num_attention_heads"]) if manifest else 1)
             if execution_plan.endswith("-head") else 1)
        ),
        "dispatch": dispatch,
        "dense_kv_materialization_bytes": int(dense_bytes),
        "host_fallback": False,
    }
    if backend != expected_backend:
        raise RuntimeError(
            f"device ran attention backend {backend!r}, expected {expected_backend!r}"
        )
    calls = int(execution["kv_commits"])
    head_attention = execution_plan.endswith("-head")
    fused = execution_plan in ("layer-fused", *DECODER_LAYER_PLANS)
    decoder_layer = execution_plan in DECODER_LAYER_PLANS
    query_heads = (
        int(manifest["model"]["num_attention_heads"])
        if manifest is not None
        else 1
    )
    attention_executes_per_call = 0 if decoder_layer else query_heads if head_attention else 1
    expected = {
        "htp_attention_calls": calls if backend == "htp" else 0,
        "cpu_attention_calls": calls if backend == "cpu" else 0,
        "adapter_graph_executes": (
            calls * attention_executes_per_call if backend == "htp" else 0
        ),
        "kv_output_staging_copies": 0,
        "adapter_sessions_created": 1 if backend == "htp" else 0,
        "adapter_plane_reregistrations": 0,
        "adapter_rejected_calls": 0,
        "dense_kv_materialization_bytes": 0,
        "granularity": (
            (("integrated" if execution_plan == "decoder-layer-separate-encode-attention" else "fused") if fused else ("head" if head_attention else "layer"))
            if backend == "htp" else "cpu"
        ),
        "executes_per_logical_call": (
            attention_executes_per_call if backend == "htp" else 0
        ),
    }
    mismatched = {
        key: (result[key], value)
        for key, value in expected.items()
        if result[key] != value
    }
    if backend == "htp" and decoder_layer:
        for field in ("adapter_input_copies", "adapter_input_copy_bytes",
                      "adapter_output_copies", "adapter_output_copy_bytes"):
            if result[field] != 0:
                mismatched[field] = (result[field], 0)
        if result["dispatch"] != "one_decoder_layer_graph":
            mismatched["dispatch"] = (result["dispatch"], "one_decoder_layer_graph")
        if result["adapter_persistent_mem_registrations"] <= 0:
            mismatched["adapter_persistent_mem_registrations"] = (0, "positive")
    elif backend == "htp":
        if (
            result["adapter_input_copies"] < calls
            or result["adapter_input_copy_bytes"] <= 0
            or result["adapter_output_copies"] != calls
            or result["adapter_output_copy_bytes"] <= 0
            or result["adapter_persistent_mem_registrations"] == 0
            or result["dispatch"]
            != ("one_layer_fused_encode_append_attention" if fused else
                ("one_query_head" if head_attention else "one_layer_all_heads"))
        ):
            mismatched["htp_contract"] = (
                "invalid",
                "selected-granularity persistent-plane attention contract",
            )
    else:
        cpu_zero_fields = (
            "adapter_input_copies",
            "adapter_input_copy_bytes",
            "adapter_output_copies",
            "adapter_output_copy_bytes",
            "adapter_persistent_mem_registrations",
        )
        for field in cpu_zero_fields:
            if result[field] != 0:
                mismatched[field] = (result[field], 0)
        if result["dispatch"] != "cpu_reference":
            mismatched["dispatch"] = (result["dispatch"], "cpu_reference")
    if mismatched:
        raise RuntimeError(
            f"attention backend counters differ from the executed schedule: {mismatched}"
        )
    return result


_DECODER_SUMMARY_RE = re.compile(
    r"^DECODER_BACKEND_SUMMARY backend=(cpu|htp) "
    r"sessions_created=(\d+) workspaces_created=(\d+) graph_executes=(\d+) "
    r"linear_graph_executes=(\d+) persistent_mem_registrations=(\d+) "
    r"linear_mem_registrations=(\d+) invocation_mem_registrations=(\d+) "
    r"host_hidden_loads=(\d+) host_hidden_load_bytes=(\d+) "
    r"host_intermediate_copies=(\d+) cpu_elementwise_fallbacks=(\d+) "
    r"rejected_calls=(\d+) hidden_allocation=(host|rpcmem) "
    r"host_fallback=0 pid=(\d+)$",
    re.MULTILINE,
)

_DECODER_STEP_RE = re.compile(
    r"^PHASE5_DECODER_STEP step=(\S+) rows=(\d+) duration_ns=(\d+) "
    r"linear_graph_executes=(\d+) decoder_glue_graph_executes=(\d+) "
    r"hidden_host_roundtrips=0 cpu_elementwise_fallbacks=0 pid=(\d+)$",
    re.MULTILINE,
)


def _parse_decoder_backend_summary(
    log: str,
    *,
    expected_backend: str,
    execution: Mapping[str, object],
    manifest: Mapping[str, object],
    execution_plan: str = "head-layer",
) -> dict[str, object]:
    """Independently verify the Phase-5 resident decoder schedule."""

    matches = _DECODER_SUMMARY_RE.findall(log)
    if len(matches) != 1:
        raise RuntimeError("device log must carry exactly one decoder backend summary")
    (
        backend,
        sessions,
        workspaces,
        graph_executes,
        linear_executes,
        persistent_regs,
        linear_regs,
        invocation_regs,
        hidden_loads,
        hidden_load_bytes,
        intermediate_copies,
        cpu_fallbacks,
        rejected,
        hidden_allocation,
        pid,
    ) = matches[0]
    result = {
        "backend": backend,
        "sessions_created": int(sessions),
        "workspaces_created": int(workspaces),
        "graph_executes": int(graph_executes),
        "linear_graph_executes": int(linear_executes),
        "persistent_mem_registrations": int(persistent_regs),
        "linear_mem_registrations": int(linear_regs),
        "invocation_mem_registrations": int(invocation_regs),
        "host_hidden_loads": int(hidden_loads),
        "host_hidden_load_bytes": int(hidden_load_bytes),
        "host_intermediate_copies": int(intermediate_copies),
        "cpu_elementwise_fallbacks": int(cpu_fallbacks),
        "rejected_calls": int(rejected),
        "hidden_allocation": hidden_allocation,
        "host_fallback": False,
        "pid": int(pid),
    }
    if backend != expected_backend:
        raise RuntimeError(
            f"device ran decoder backend {backend!r}, expected {expected_backend!r}"
        )
    layers = int(manifest["model"]["num_hidden_layers"])
    commits = int(execution["kv_commits"])
    if layers <= 0 or commits % layers:
        raise RuntimeError("decoder schedule is not layer-aligned")
    steps = commits // layers
    if backend == "cpu":
        expected = {
            "sessions_created": 0,
            "workspaces_created": 0,
            "graph_executes": 0,
            "linear_graph_executes": 0,
            "persistent_mem_registrations": 0,
            "linear_mem_registrations": 0,
            "invocation_mem_registrations": 0,
            "host_hidden_loads": 0,
            "host_hidden_load_bytes": 0,
            "host_intermediate_copies": 0,
            "cpu_elementwise_fallbacks": 0,
            "rejected_calls": 0,
            "hidden_allocation": "host",
        }
        detail = _DECODER_STEP_RE.findall(log)
        if detail:
            raise RuntimeError("CPU decoder log contains resident decoder step markers")
    else:
        expected_workspaces = (
            1
            if manifest_execution_profile(manifest) == EXECUTION_PROFILE_CHUNK_PPL_128
            or steps == 1
            else 2
        )
        decoder_layer = execution_plan in DECODER_LAYER_PLANS
        expected_linear = steps if decoder_layer else int(execution["htp_calls"])
        expected = {
            "sessions_created": 1,
            "workspaces_created": expected_workspaces,
            "graph_executes": steps if decoder_layer else commits * 8 + steps,
            "linear_graph_executes": expected_linear,
            "invocation_mem_registrations": 0,
            "host_hidden_loads": steps,
            "host_intermediate_copies": 0,
            "cpu_elementwise_fallbacks": 0,
            "rejected_calls": 0,
            "hidden_allocation": "rpcmem",
        }
        detail = _DECODER_STEP_RE.findall(log)
        if len(detail) != steps:
            raise RuntimeError(
                f"resident decoder step marker count differs: {len(detail)} != {steps}"
            )
        expected_linear_per_step = 1 if decoder_layer else layers * 7 + 1
        expected_glue_per_step = 1 if decoder_layer else layers * 8 + 1
        seen_steps: set[str] = set()
        for step, rows, duration, linears, glue, detail_pid in detail:
            if (
                step in seen_steps
                or int(rows) <= 0
                or int(duration) <= 0
                or int(linears) != expected_linear_per_step
                or int(glue) != expected_glue_per_step
                or int(detail_pid) != int(pid)
            ):
                raise RuntimeError("resident decoder step evidence is inconsistent")
            seen_steps.add(step)
        if result["persistent_mem_registrations"] <= 0:
            raise RuntimeError("resident decoder has no persistent HTP registrations")
        if result["linear_mem_registrations"] <= 0:
            raise RuntimeError("resident linear graphs have no persistent registrations")
        if result["host_hidden_load_bytes"] <= 0:
            raise RuntimeError("resident decoder did not bind its host seed transfer")
    mismatched = {
        key: (result[key], value)
        for key, value in expected.items()
        if result[key] != value
    }
    if mismatched:
        raise RuntimeError(
            f"decoder backend counters differ from the executed schedule: {mismatched}"
        )
    return result


_DECODER_LAYER_SUMMARY_RE = re.compile(
    r"^DECODER_LAYER_SUMMARY graph_executes=(\d+) execute_ns=(\d+) "
    r"persistent_mem_registrations=(\d+) invocation_mem_registrations=0 "
    r"host_fallback=0 pid=(\d+)$", re.MULTILINE,
)
_DECODER_LAYER_TIMING_RE = re.compile(
    r"^DECODER_LAYER_TIMING step=(\S+) graph_executes=(\d+) execute_ns=(\d+) "
    r"scope=full_decoder_layer pid=(\d+)$", re.MULTILINE,
)


def _parse_decoder_layer_summary(
    log: str, *, execution: Mapping[str, object],
    manifest: Mapping[str, object], execution_plan: str,
    capacity: int | None = None,
) -> dict[str, object] | None:
    lines = [line for line in log.splitlines() if line.startswith("DECODER_LAYER_SUMMARY ")]
    timing_lines = [line for line in log.splitlines() if line.startswith("DECODER_LAYER_TIMING ")]
    if execution_plan not in DECODER_LAYER_PLANS:
        if lines or timing_lines:
            raise RuntimeError("separate decoder plan emitted decoder-layer execution evidence")
        return None
    matches = _DECODER_LAYER_SUMMARY_RE.findall(log)
    timings = _DECODER_LAYER_TIMING_RE.findall(log)
    if len(lines) != 1 or len(matches) != 1 or len(timings) != len(timing_lines):
        raise RuntimeError("decoder-layer requires exactly one valid summary and valid timing lines")
    calls, elapsed, registrations, pid = map(int, matches[0])
    layers = int(manifest["model"]["num_hidden_layers"])
    heads = int(manifest["model"]["num_key_value_heads"])
    if capacity is None or capacity <= 0 or capacity % 128:
        raise RuntimeError("decoder-layer requires a chunk-aligned context capacity")
    # Four past planes + all current slots per layer; hidden A/B, controls,
    # query and context are six shared bindings per four-layer QNN context.
    expected_registrations = layers * (4 + 4 * heads * (capacity // 128)) + 6 * ((layers + 3) // 4)
    commits = int(execution["kv_commits"])
    if (calls != commits or calls <= 0 or elapsed <= 0
            or registrations != expected_registrations
            or pid != int(execution["pid"]) or len(timings) * layers != calls
            or sum(int(item[2]) for item in timings) != elapsed
            or len({item[0] for item in timings}) != len(timings)
            or any(int(item[1]) != layers or int(item[2]) <= 0 or int(item[3]) != pid for item in timings)):
        raise RuntimeError("decoder-layer counters/timing differ from the executed schedule")
    return {
        "graph_executes": calls, "execute_ns": elapsed,
        "persistent_mem_registrations": registrations,
        "invocation_mem_registrations": 0, "host_fallback": False,
        "scope": "full_decoder_layer", "pid": pid,
        "steps": [{"step": name, "graph_executes": int(count), "execute_ns": int(ns)}
                  for name, count, ns, _pid in timings],
    }


_ATTENTION_NUMERICS_RE = re.compile(
    r"^ATTENTION_NUMERICS backend=(cpu|htp) "
    r"algorithm=(two-pass|packed-online) "
    r"cpu_control_algorithm=(two-pass|packed-online) "
    r"shadow_reference=(none|two-pass|packed-online) pid=(\d+)$",
    re.MULTILINE,
)


def _parse_attention_numerics(
    log: str,
    *,
    expected_backend: str,
    cpu_attention_algorithm: str,
    attention_shadow_reference: str,
) -> dict[str, str]:
    matches = _ATTENTION_NUMERICS_RE.findall(log)
    if len(matches) != 1:
        raise RuntimeError("device log must carry exactly one attention numerics marker")
    backend, algorithm, cpu_control, shadow_reference, _pid = matches[0]
    expected_algorithm = (
        cpu_attention_algorithm if expected_backend == "cpu" else "packed-online"
    )
    expected_shadow = (
        attention_shadow_reference if expected_backend == "htp" else "none"
    )
    if (
        backend != expected_backend
        or algorithm != expected_algorithm
        or cpu_control != cpu_attention_algorithm
        or shadow_reference != expected_shadow
    ):
        raise RuntimeError("attention numerical algorithm marker differs from CLI")
    return {
        "backend": backend,
        "algorithm": algorithm,
        "cpu_control_algorithm": cpu_control,
        "shadow_reference": shadow_reference,
    }


_ATTENTION_SHADOW_SUMMARY_RE = re.compile(
    r"^ATTENTION_SHADOW_SUMMARY enabled=(0|1) calls=(\d+) "
    r"worst_relative_rms=([0-9eE+.-]+) minimum_cosine=([0-9eE+.-]+) "
    r"worst_normalized_max_abs=([0-9eE+.-]+) worst_max_abs=([0-9eE+.-]+) "
    r"max_relative_rms_gate=0\.0002 min_cosine_gate=0\.999999 "
    r"max_normalized_max_abs_gate=0\.00005 pid=(\d+)$",
    re.MULTILINE,
)

_ATTENTION_SHADOW_COVERAGE_RE = re.compile(
    r"^ATTENTION_SHADOW_COVERAGE "
    r"mode=(disabled|auto|selected|auto_selected) "
    r"reference=(two-pass|packed-online) "
    r"requested_sequences=(\S+) matched_sequences=(\S+) "
    r"expected_calls=(\d+) actual_calls=(\d+) pid=(\d+)$",
    re.MULTILINE,
)


def _parse_marker_sequences(text: str) -> tuple[int, ...]:
    if text == "none":
        return ()
    try:
        values = tuple(int(value) for value in text.split(","))
    except ValueError as error:
        raise RuntimeError("attention shadow coverage carries malformed sequences") from error
    if (
        any(value <= 0 for value in values)
        or tuple(sorted(set(values))) != values
    ):
        raise RuntimeError("attention shadow coverage sequences are not canonical")
    return values


def _parse_attention_shadow_coverage(
    log: str,
    *,
    automatic: bool,
    requested_sequences: tuple[int, ...],
    reference: str,
    layers: int,
    total_attention_calls: int,
) -> dict[str, object]:
    matches = _ATTENTION_SHADOW_COVERAGE_RE.findall(log)
    if len(matches) != 1:
        raise RuntimeError(
            "HTP attention log must carry exactly one CPU-shadow coverage marker"
        )
    (mode, marker_reference, requested_text, matched_text,
     expected_text, actual_text, _pid) = matches[0]
    requested = _parse_marker_sequences(requested_text)
    matched = _parse_marker_sequences(matched_text)
    selected = bool(requested_sequences)
    expected_mode = (
        "auto_selected"
        if automatic and selected
        else "auto" if automatic else "selected" if selected else "disabled"
    )
    expected_calls = (
        total_attention_calls if automatic else layers * len(requested_sequences)
    )
    if not automatic and not selected:
        expected_calls = 0
    actual_calls = int(actual_text)
    if (
        mode != expected_mode
        or marker_reference != reference
        or requested != requested_sequences
        or int(expected_text) != expected_calls
        or actual_calls != expected_calls
        or (selected and not set(requested_sequences).issubset(matched))
        or (not automatic and matched != requested_sequences)
        or (not automatic and not selected and matched)
    ):
        raise RuntimeError("HTP attention CPU-shadow coverage is incomplete")
    return {
        "mode": mode,
        "reference_algorithm": marker_reference,
        "requested_sequences": list(requested),
        "matched_sequences": list(matched),
        "expected_calls": expected_calls,
        "actual_calls": actual_calls,
    }


def _parse_attention_shadow_summary(
    log: str, *, enabled: bool, expected_calls: int
) -> dict[str, object]:
    matches = _ATTENTION_SHADOW_SUMMARY_RE.findall(log)
    if len(matches) != 1:
        raise RuntimeError(
            "HTP attention log must carry exactly one CPU-shadow summary"
        )
    (enabled_text, calls_text, rel_text, cosine_text, normalized_text,
     max_abs_text, _pid) = matches[0]
    result = {
        "enabled": enabled_text == "1",
        "calls": int(calls_text),
        "worst_relative_rms": float(rel_text),
        "minimum_cosine": float(cosine_text),
        "worst_normalized_max_abs": float(normalized_text),
        "worst_max_abs": float(max_abs_text),
        "max_relative_rms_gate": 2.0e-4,
        "min_cosine_gate": 0.999999,
        "max_normalized_max_abs_gate": 5.0e-5,
    }
    required_calls = expected_calls if enabled else 0
    if (
        result["enabled"] is not enabled
        or result["calls"] != required_calls
        or not all(
            math.isfinite(float(result[key]))
            for key in (
                "worst_relative_rms",
                "minimum_cosine",
                "worst_normalized_max_abs",
                "worst_max_abs",
            )
        )
        or float(result["worst_relative_rms"]) > 2.0e-4
        or float(result["minimum_cosine"]) < 0.999999
        or float(result["worst_normalized_max_abs"]) > 5.0e-5
    ):
        raise RuntimeError("HTP attention CPU-shadow gate failed")
    return result


def _resolve_decoder_execution_plan(
    requested: str,
    *,
    kv_append_backend: str,
    attention_backend: str,
) -> str:
    if requested not in EXECUTION_PLANS:
        raise ValueError("invalid --decoder-execution-plan")
    if requested == "auto":
        return (
            "layer-layer"
            if kv_append_backend == "htp" and attention_backend == "htp"
            else "head-layer"
        )
    return canonical_execution_plan(requested)


def _run_result_paths(
    artifact_dir: Path, stage_dir: Path, results_dir: Path | None,
    output_tag: str,
) -> tuple[Path, Path]:
    """Keep opt-in run evidence outside the source artifact and immutable stage."""
    if results_dir is not None:
        destination = results_dir.expanduser().resolve()
        if destination == stage_dir or destination.is_relative_to(stage_dir):
            raise ValueError("--results-dir must be outside the immutable stage")
        return destination, destination / (f"outputs_{output_tag}" if output_tag else "outputs")
    suffix = f"-outputs-{output_tag}" if output_tag else "-outputs"
    return artifact_dir, stage_dir.with_name(stage_dir.name + suffix)


def run_device(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    stage_dir = args.stage_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    remote_dir = validate_remote_dir(args.remote_dir)
    provenance = _verify_stage(stage_dir, artifact_dir, remote_dir)
    adb = args.adb.expanduser().resolve()
    _adb(adb, "devices")
    device_identity = _require_s26_target(adb)
    _prepare_remote_stage(adb, remote_dir, resume=args.resume_remote)
    expected = provenance["files"]
    remote_files = _remote_stage_files(adb, remote_dir)
    expected_paths = set(expected)
    _remove_unexpected_remote_files(adb, remote_dir, remote_files - expected_paths)
    existing = remote_files & expected_paths
    remote_hashes = _remote_stage_hashes(adb, remote_dir, existing)
    reusable = {
        path
        for path, digest in remote_hashes.items()
        if digest == expected[path]
    }
    pending = expected_paths - reusable
    print(
        f"remote stage inventory: reuse={len(reusable)} push={len(pending)}",
        flush=True,
    )
    _push_stage_files(adb, stage_dir, remote_dir, pending)
    _verify_pushed_stage(adb, remote_dir, provenance["files"])
    profile = manifest_execution_profile(manifest)
    kv_mode = str(args.kv_mode)
    kv_append_backend = str(getattr(args, "kv_append_backend", "cpu"))
    if kv_append_backend not in ("cpu", "htp"):
        raise ValueError("--kv-append-backend must be cpu or htp")
    if kv_append_backend == "htp":
        missing_adapter = sorted(
            name
            for name in optional_stage_files() | optional_shared_htp_stage_files()
            if not (stage_dir / name).is_file()
        )
        if missing_adapter:
            raise FileNotFoundError(
                "HTP KV append backend requires the adapter artifacts in the "
                f"stage; missing={missing_adapter} (stage with --kv-append-adapter-dir)"
            )
    attention_backend = str(getattr(args, "attention_backend", "cpu"))
    if attention_backend not in ("cpu", "htp"):
        raise ValueError("--attention-backend must be cpu or htp")
    if attention_backend == "htp":
        missing_attention = sorted(
            name
            for name in (
                optional_attention_stage_files() | optional_shared_htp_stage_files()
            )
            if not (stage_dir / name).is_file()
        )
        if missing_attention:
            raise FileNotFoundError(
                "HTP attention backend requires model-specific adapter artifacts "
                f"in the stage; missing={missing_attention} "
                "(stage with --attention-adapter-dir)"
            )
    decoder_backend = str(getattr(args, "decoder_backend", "cpu"))
    if decoder_backend not in ("cpu", "htp"):
        raise ValueError("--decoder-backend must be cpu or htp")
    decoder_execution_plan = _resolve_decoder_execution_plan(
        str(getattr(args, "decoder_execution_plan", "auto")),
        kv_append_backend=kv_append_backend,
        attention_backend=attention_backend,
    )
    if decoder_execution_plan in ("layer-fused", *DECODER_LAYER_PLANS) and kv_mode != "tq4-lm-wht":
        raise ValueError(f"{decoder_execution_plan} execution currently requires tq4-lm-wht")
    if decoder_execution_plan in DECODER_LAYER_PLANS and (
        decoder_backend != "htp" or profile != EXECUTION_PROFILE_CHUNK_PPL_128
        or manifest_weight_profile(manifest) != WEIGHT_PROFILE_ALL_FP16
    ):
        raise ValueError("decoder-layer requires HTP decoder and FP16 chunk128 artifact")
    if decoder_execution_plan != "head-layer" and (
        kv_append_backend != "htp" or attention_backend != "htp"
    ):
        raise ValueError(
            "non-default --decoder-execution-plan requires HTP append and attention"
        )
    cpu_attention_algorithm = str(
        getattr(args, "cpu_attention_algorithm", "two-pass")
    )
    if cpu_attention_algorithm not in ("two-pass", "packed-online"):
        raise ValueError(
            "--cpu-attention-algorithm must be two-pass or packed-online"
        )
    attention_shadow_reference = str(
        getattr(args, "attention_shadow_reference", "two-pass")
    )
    if attention_shadow_reference not in ("two-pass", "packed-online"):
        raise ValueError(
            "--attention-shadow-reference must be two-pass or packed-online"
        )
    attention_shadow_sequences = tuple(
        getattr(args, "attention_shadow_sequences", ())
    )
    if attention_shadow_sequences and attention_backend != "htp":
        raise ValueError(
            "--attention-shadow-sequences requires --attention-backend htp"
        )
    kv_store = str(getattr(args, "kv_store", "auto"))
    if kv_store not in ("auto", "file", "rpcmem"):
        raise ValueError("--kv-store must be auto, file or rpcmem")
    if decoder_backend == "htp" and (
        kv_append_backend != "htp"
        or attention_backend != "htp"
        or kv_store != "rpcmem"
    ):
        raise ValueError(
            "--decoder-backend htp requires HTP append, HTP attention and rpcmem"
        )
    dump_intermediates = bool(getattr(args, "dump_intermediates", False))
    performance = bool(getattr(args, "performance", False))
    if performance and attention_shadow_sequences:
        raise ValueError(
            "--performance is incompatible with --attention-shadow-sequences"
        )
    if performance and decoder_backend == "htp":
        raise ValueError(
            "Phase-5 resident decoder performance receipts are not yet enabled"
        )
    decode_steps = getattr(args, "decode_steps", None)
    chunk_limit = getattr(args, "chunk_limit", None)
    if chunk_limit is not None:
        if type(chunk_limit) is not int or chunk_limit != 1:
            raise ValueError("bounded chunk diagnostic accepts only --chunk-limit 1")
        if profile != EXECUTION_PROFILE_CHUNK_PPL_128:
            raise ValueError("--chunk-limit requires a chunk_ppl_128 artifact")
    if dump_intermediates and profile == EXECUTION_PROFILE_CHUNK_PPL_128 and chunk_limit is None:
        raise ValueError("chunk_ppl_128 intermediate dumps require --chunk-limit 1")
    if decode_steps is not None and int(decode_steps) < 0:
        raise ValueError("--decode-steps must be non-negative")
    if decode_steps is not None and int(decode_steps) != int(
        manifest["schedule"]["decode_steps"]
    ):
        raise ValueError(
            "--decode-steps must match the immutable manifest schedule; build a "
            "separate artifact for a different fixed-shape profile"
        )
    kv_capacity = str(getattr(args, "kv_capacity", "plan"))
    if kv_capacity not in ("plan", "active"):
        raise ValueError("--kv-capacity must be plan or active")
    attention_build_receipt = None
    if attention_backend == "htp":
        attention_build_receipt = _validate_attention_build_receipt(
            stage_dir,
            manifest,
            performance=performance,
            kv_capacity=kv_capacity,
        )
    decoder_build_receipt = None
    if decoder_backend == "htp":
        if attention_build_receipt is None:
            raise AssertionError("HTP decoder requires the unified attention receipt")
        decoder_build_receipt = _validate_decoder_build_receipt(
            stage_dir, manifest, attention_build_receipt
        )
    decoder_layer_receipt = None
    if decoder_execution_plan in DECODER_LAYER_PLANS:
        decoder_layer_receipt = _validate_decoder_layer_receipt(
            stage_dir / "kv_attention/decoder_layer", artifact_dir, manifest,
            stage_dir / "kv_attention", expected_execution_plan=decoder_execution_plan,
        )
        capacity = (active_tq4_capacity(manifest) if kv_capacity == "active"
                    else int(manifest["device_kv_interface"]["max_tokens"]))
        if decoder_layer_receipt.get("capacity") != capacity:
            raise RuntimeError("decoder-layer context capacity differs from the selected KV allocation")
    if profile == EXECUTION_PROFILE_CHUNK_PPL_128:
        if performance:
            raise ValueError(
                "chunk_ppl_128 does not emit the artifacts required by the "
                "PPL scorer in --performance mode"
            )
        output_tag, remote_output_dir, remote_cache_name = _chunk_runtime_names(
            kv_mode,
            attention_backend,
            kv_store,
            cpu_attention_algorithm,
            attention_shadow_reference,
            attention_shadow_sequences,
            kv_append_backend,
            decoder_backend,
        )
        if chunk_limit is not None:
            output_tag = f"{output_tag}.canary_chunk1"
            remote_output_dir = f"outputs_{output_tag}"
            remote_cache_name = f"tq_cache_{output_tag}.bin"
        if decoder_execution_plan != "head-layer":
            output_tag = f"{output_tag}.plan_{decoder_execution_plan.replace('-', '_')}"
            remote_output_dir = f"outputs_{output_tag}"
            remote_cache_name = f"tq_cache_{output_tag}.bin"
        script_argument = " " + " ".join(
            shlex.quote(value)
            for value in (
                kv_mode,
                kv_append_backend,
                attention_backend,
                kv_store,
                "1" if dump_intermediates else "0",
                "1" if performance else "0",
                kv_capacity,
                "all" if chunk_limit is None else str(chunk_limit),
                cpu_attention_algorithm,
                attention_shadow_reference,
                (
                    ",".join(str(value) for value in attention_shadow_sequences)
                    if attention_shadow_sequences
                    else "none"
                ),
                decoder_backend,
                decoder_execution_plan,
            )
        )
        if chunk_limit is None:
            log_name = f"device_run.chunk_ppl_128.{output_tag}.log"
            metrics_name = f"device_phase5_metrics.chunk_ppl_128.{output_tag}.json"
        else:
            log_name = f"device_run.chunk_canary_1.{output_tag}.log"
            metrics_name = f"device_phase5_metrics.chunk_canary_1.{output_tag}.json"
    else:
        output_tag, remote_output_dir, remote_cache_name = _non_chunk_runtime_names(
            kv_mode,
            attention_backend,
            kv_store,
            cpu_attention_algorithm,
            attention_shadow_reference,
            attention_shadow_sequences,
            kv_append_backend,
            decoder_backend,
        )
        # Instrumented profiling deliberately suppresses logits and the final
        # KV snapshot.  Keep its raw log/metrics identity separate from the
        # canonical correctness run so a profile pass can never overwrite the
        # evidence bound by a CPU-vs-HTP comparison receipt.
        if performance:
            output_tag = f"{output_tag}.profile"
        if decoder_execution_plan != "head-layer":
            output_tag = f"{output_tag}.plan_{decoder_execution_plan.replace('-', '_')}"
            remote_output_dir = f"outputs_{output_tag}"
            remote_cache_name = f"tq_cache_{output_tag}.bin"
        script_argument = " " + " ".join(
            shlex.quote(value)
            for value in (
                kv_mode,
                kv_append_backend,
                attention_backend,
                kv_store,
                "1" if dump_intermediates else "0",
                "1" if performance else "0",
                "default" if decode_steps is None else str(int(decode_steps)),
                kv_capacity,
                cpu_attention_algorithm,
                attention_shadow_reference,
                (
                    ",".join(str(value) for value in attention_shadow_sequences)
                    if attention_shadow_sequences
                    else "none"
                ),
                decoder_backend,
                decoder_execution_plan,
            )
        )
        log_name = f"device_run.{output_tag}.log"
        metrics_name = f"device_phase5_metrics.{output_tag}.json"
    result_dir, pulled_dir = _run_result_paths(
        artifact_dir, stage_dir, getattr(args, "results_dir", None), output_tag
    )
    if adb.suffix.lower() == ".exe":
        _windows_path(pulled_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    runner_log_path = result_dir / log_name
    shell = (
        f"chmod +x {remote_dir}/turboquant_full_model {remote_dir}/run_device.sh && "
        f"{remote_dir}/run_device.sh{script_argument}"
    )
    try:
        completed = _adb(adb, "shell", shell, capture=True)
    except subprocess.CalledProcessError as error:
        log = (error.stdout or "") + (error.stderr or "")
        runner_log_path.write_text(log)
        raise RuntimeError(f"S26 full-model runner failed; see {runner_log_path}") from error
    log = completed.stdout + completed.stderr
    runner_log_path.write_text(log)
    print(log, end="" if log.endswith("\n") else "\n")
    execution = verify_device_log(
        manifest,
        log,
        expected_kv_mode=kv_mode if profile == EXECUTION_PROFILE_CHUNK_PPL_128 else None,
        expected_output_dir=(
            remote_output_dir
            if profile == EXECUTION_PROFILE_CHUNK_PPL_128
            else None
        ),
        chunk_limit=chunk_limit,
        execution_plan=decoder_execution_plan,
    )
    execution_plan_evidence = _parse_execution_plan(
        log, decoder_execution_plan, manifest
    )
    pulled = None
    if performance:
        # The native performance path intentionally avoids logits writes.  It
        # flushes one post-run cache snapshot only after every timed step, but
        # that snapshot is not part of the Phase-4C profiling contract and is
        # therefore not pulled.  The raw PHASE7/Phase4 markers are the complete
        # profiling evidence.
        outputs = {"performance_artifacts_suppressed": True}
    else:
        # Windows adb.exe cannot address the WSL ext4 artifact directory. Keep
        # pulled outputs beside (not inside) the /mnt/<drive> immutable stage.
        pulled = pulled_dir
        # A correctness comparison must never consume stale layer dumps left by a
        # previous schedule/backend run.  The remote output directory is cleared
        # by run_device.sh; mirror that replacement semantics locally.
        if pulled.exists():
            shutil.rmtree(pulled)
        pulled.mkdir()
        output_target = (
            _windows_path(pulled) if adb.suffix.lower() == ".exe" else str(pulled)
        )
        _adb(adb, "pull", f"{remote_dir}/{remote_output_dir}/.", output_target)
        cache_path = pulled / remote_cache_name
        _pull_device_file(adb, f"{remote_dir}/{remote_cache_name}", cache_path)
        outputs = verify_pulled_outputs(
            manifest,
            pulled,
            cache_path,
            kv_mode=kv_mode,
            kv_capacity=kv_capacity,
            chunk_limit=chunk_limit,
        )
    kv_append_summary = _parse_kv_append_backend_summary(
        log, expected_backend=kv_append_backend, execution=execution,
        manifest=manifest, execution_plan=decoder_execution_plan
    )
    attention_summary = _parse_attention_backend_summary(
        log, expected_backend=attention_backend, execution=execution,
        manifest=manifest, execution_plan=decoder_execution_plan
    )
    decoder_summary = _parse_decoder_backend_summary(
        log,
        expected_backend=decoder_backend,
        execution=execution,
        manifest=manifest,
        execution_plan=decoder_execution_plan,
    )
    decoder_layer_summary = _parse_decoder_layer_summary(
        log, execution=execution, manifest=manifest,
        execution_plan=decoder_execution_plan,
        capacity=int(decoder_layer_receipt["capacity"]) if decoder_layer_receipt else None,
    )
    decoder_timings = parse_decoder_timings(
        log, plan=decoder_execution_plan,
        layers=int(manifest["model"]["num_hidden_layers"]),
        kv_heads=int(manifest["model"]["num_key_value_heads"]),
        query_heads=int(manifest["model"]["num_attention_heads"]),
        pid=int(execution["pid"]),
        steps=int(execution["kv_commits"]) // int(manifest["model"]["num_hidden_layers"]),
    ) if decoder_backend == "htp" else None
    attention_numerics = _parse_attention_numerics(
        log,
        expected_backend=attention_backend,
        cpu_attention_algorithm=cpu_attention_algorithm,
        attention_shadow_reference=attention_shadow_reference,
    )
    attention_shadow = None
    if attention_backend == "htp":
        automatic_shadow = dump_intermediates or chunk_limit is not None
        shadow_coverage = _parse_attention_shadow_coverage(
            log,
            automatic=automatic_shadow,
            requested_sequences=attention_shadow_sequences,
            reference=attention_shadow_reference,
            layers=int(manifest["model"]["num_hidden_layers"]),
            total_attention_calls=int(execution["kv_commits"]),
        )
        shadow_enabled = automatic_shadow or bool(attention_shadow_sequences)
        attention_shadow = _parse_attention_shadow_summary(
            log,
            enabled=shadow_enabled,
            expected_calls=int(shadow_coverage["expected_calls"]),
        )
        attention_shadow["coverage"] = shadow_coverage
    manifest_path = artifact_dir / "manifest.json"
    stage_provenance_path = stage_dir / "stage_provenance.json"
    metrics = {
        "device": device_identity,
        "kv_mode": kv_mode,
        "kv_store": kv_store,
        "kv_capacity": kv_capacity,
        "dump_intermediates": dump_intermediates,
        "performance": performance,
        "decode_steps_override": decode_steps,
        "kv_append_backend": kv_append_summary,
        "attention_backend": attention_summary,
        "decoder_backend": decoder_summary,
        "decoder_layer": decoder_layer_summary,
        "decoder_timings": decoder_timings,
        "decoder_execution_plan": execution_plan_evidence,
        "attention_numerics": attention_numerics,
        "attention_shadow": attention_shadow,
        "device_execution": execution,
        "provenance": {
            "manifest_canonical_sha256": sha256_bytes(canonical_json(manifest)),
            "manifest_file_sha256": sha256_file(manifest_path),
            "stage_provenance_sha256": sha256_file(stage_provenance_path),
            "stage_provenance": provenance,
            "runner_log": {
                "path": log_name,
                "bytes": runner_log_path.stat().st_size,
                "sha256": sha256_file(runner_log_path),
            },
        },
        **outputs,
    }
    if chunk_limit is not None:
        metrics.update(
            {
                "chunk_limit": chunk_limit,
                "diagnostic_only": True,
                "ppl_eligible": False,
            }
        )
    if dump_intermediates:
        if pulled is None:
            raise AssertionError("intermediate dumps require pulled artifacts")
        intermediate_paths = sorted(
            {
                *pulled.glob("*_attention_context.f32"),
                *pulled.glob("*_hidden.f32"),
                *pulled.glob("*_layer_000_*.f32"),
            },
            key=lambda path: path.name,
        )
        metrics["intermediate_artifacts"] = {
            path.name: {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in intermediate_paths
        }
    if attention_build_receipt is not None:
        receipt_path = stage_dir / "kv_attention/attention_build_receipt.json"
        metrics["provenance"]["phase4_attention_build_receipt"] = {
            "path": receipt_path.relative_to(stage_dir).as_posix(),
            "sha256": sha256_file(receipt_path),
            "profile_instrumented": attention_build_receipt[
                "profile_instrumented"
            ],
            "geometry": attention_build_receipt["geometry"],
        }
    if decoder_build_receipt is not None:
        receipt_path = stage_dir / "kv_attention/decoder_build_receipt.json"
        metrics["provenance"]["phase5_decoder_build_receipt"] = {
            "path": receipt_path.relative_to(stage_dir).as_posix(),
            "sha256": sha256_file(receipt_path),
            "geometry": decoder_build_receipt["geometry"],
            "contract": decoder_build_receipt["contract"],
        }
    if decoder_layer_receipt is not None:
        receipt_path = stage_dir / "kv_attention/decoder_layer/decoder_layer_receipt.json"
        metrics["provenance"]["decoder_layer_build_receipt"] = {
            "execution_plan": decoder_layer_receipt.get("execution_plan", "decoder-layer-fused-encode-attention"),
            "path": receipt_path.relative_to(stage_dir).as_posix(),
            "sha256": sha256_file(receipt_path),
            "schema_version": decoder_layer_receipt["schema_version"],
            "context_shard_layers": decoder_layer_receipt["context_shard_layers"],
            "contexts": [
                {key: item[key] for key in ("layer", "context_index", "graph_name", "binary", "sha256", "bytes")}
                for item in decoder_layer_receipt["contexts"]
            ],
        }
    _atomic_json(result_dir / metrics_name, metrics)
    print(
        "Phase 5 S26 deployment smoke passed: no host fallback, "
        f"{execution['htp_calls']} HTP calls, "
        f"{manifest['model']['num_hidden_layers']} KV layers"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    export.add_argument("--model", default=DEFAULT_MODEL)
    export.add_argument(
        "--revision",
        default=None,
        help="exact model revision; omitted selects the registry-pinned revision",
    )
    export.add_argument("--policy", default="tq4-lm-wht")
    export.add_argument(
        "--linear-profile",
        choices=(
            WEIGHT_PROFILE_ALL_FP16,
            WEIGHT_PROFILE_W8A16,
            WEIGHT_PROFILE_QKV_W16A16,
            WEIGHT_PROFILE_ALL_W16A16,
        ),
        default=DEFAULT_WEIGHT_PROFILE,
        help="HTP linear precision; FP16 is calibration-free and is the default",
    )
    export.add_argument(
        "--execution-profile",
        choices=(
            EXECUTION_PROFILE_PHASE2_DEFAULT,
            EXECUTION_PROFILE_CHUNK_PPL_128,
        ),
        default=EXECUTION_PROFILE_PHASE2_DEFAULT,
    )
    export.add_argument("--prefill-tokens", type=int)
    export.add_argument("--decode-steps", type=int)
    export.add_argument(
        "--calibration-decode-steps",
        type=int,
    )
    export.add_argument(
        "--reuse-static-from",
        type=Path,
        help="hardlink validated BF16 weights/static tensors from an existing artifact",
    )
    export.add_argument("--max-cache-tokens", type=int, default=DEFAULT_MAX_CACHE_TOKENS)
    export.add_argument(
        "--calibration-samples",
        type=int,
        default=None,
        help="fixed train calibration coverage; omitted uses the model registry value",
    )
    export.add_argument("--force", action="store_true")
    export.set_defaults(func=export_artifacts)
    derive = subparsers.add_parser(
        "derive-precision",
        help="hardlink an existing artifact into an explicit SM8850/v81 precision profile",
    )
    derive.add_argument("--source-artifact-dir", type=Path, required=True)
    derive.add_argument("--artifact-dir", type=Path, required=True)
    derive.add_argument(
        "--profile",
        choices=(
            WEIGHT_PROFILE_ALL_FP16,
            WEIGHT_PROFILE_W8A16,
            WEIGHT_PROFILE_QKV_W16A16,
            WEIGHT_PROFILE_ALL_W16A16,
        ),
        required=True,
    )
    derive.set_defaults(func=derive_precision_artifact)
    build = subparsers.add_parser("build")
    build.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    build.add_argument("--sdk-root")
    build.add_argument("--builder-python")
    build.add_argument("--force", action="store_true")
    build.set_defaults(func=build_dlcs)
    context = subparsers.add_parser("context")
    context.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    context.add_argument("--sdk-root")
    context.add_argument("--builder-python")
    context.add_argument("--force", action="store_true")
    context.set_defaults(func=compose_contexts)
    stage = subparsers.add_parser("stage")
    stage.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    stage.add_argument("--stage-dir", type=Path, required=True)
    stage.add_argument("--sdk-root")
    stage.add_argument("--ndk-root")
    stage.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    stage.add_argument(
        "--kv-append-adapter-dir",
        type=Path,
        default=None,
        help="directory holding the HTP KV append op package and model libraries; "
        "staged under kv_append/ for --kv-append-backend htp runs",
    )
    stage.add_argument(
        "--attention-adapter-dir",
        type=Path,
        default=None,
        help="model-specific unified HTP attention/decoder package and models; "
        "staged under kv_attention/ for Phase-4/5 HTP runs",
    )
    stage.add_argument("--force", action="store_true")
    stage.add_argument(
        "--decoder-layer-dir", type=Path,
        help="offline full decoder-layer contexts and their SHA-bound build receipt",
    )
    stage.set_defaults(func=stage_artifacts)
    run = subparsers.add_parser("run")
    run.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    run.add_argument("--stage-dir", type=Path, required=True)
    run.add_argument(
        "--results-dir", type=Path,
        help="write this run's logs, metrics, and pulled tensors/KV snapshot here; defaults retain historical paths",
    )
    run.add_argument("--adb", type=Path, default=Path("/mnt/c/adb/adb.exe"))
    run.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    run.add_argument(
        "--kv-mode",
        choices=("fp16", "tq4-lm-wht"),
        default="tq4-lm-wht",
        help="KV policy; chunk_ppl_128 keeps policy outputs in separate paths",
    )
    run.add_argument(
        "--attention-backend",
        choices=("cpu", "htp"),
        default="cpu",
        help="which backend executes fused decode attention",
    )
    run.add_argument(
        "--decoder-backend",
        choices=("cpu", "htp"),
        default="cpu",
        help=(
            "execute repeated decoder RMSNorm/RoPE/residual/SiLU and all "
            "linear graphs from one HTP-accessible resident workspace"
        ),
    )
    run.add_argument(
        "--decoder-execution-plan",
        choices=EXECUTION_PLANS,
        default="auto",
        help=(
            "KV encode-and-append / attention graph dispatch granularity; "
            "decoder-layer-separate-encode-attention and decoder-layer-fused-encode-attention "
            "both use one graph per decoder layer, with separate or fused encode/attention ops; "
            "auto selects layer-layer for joint HTP and head-layer otherwise"
        ),
    )
    run.add_argument(
        "--cpu-attention-algorithm",
        choices=("two-pass", "packed-online"),
        default="two-pass",
        help=(
            "CPU attention recurrence: historical two-pass reference or the "
            "direct-packed online-softmax numerical control"
        ),
    )
    run.add_argument(
        "--attention-shadow-reference",
        choices=("two-pass", "packed-online"),
        default="two-pass",
        help="CPU oracle used for same-invocation HTP attention checks",
    )
    run.add_argument(
        "--attention-shadow-sequences",
        type=_attention_shadow_sequences_arg,
        default=(),
        metavar="128,256,...",
        help=(
            "HTP-only long-context boundaries at which every layer is checked "
            "against the selected same-invocation CPU oracle"
        ),
    )
    run.add_argument(
        "--kv-append-backend",
        choices=("cpu", "htp"),
        default="cpu",
        help="which backend executes TQ_KV_APPEND",
    )
    run.add_argument(
        "--kv-store",
        choices=("auto", "file", "rpcmem"),
        default="auto",
        help="KV allocation backing; rpcmem permits a controlled CPU/HTP attention comparison",
    )
    run.add_argument(
        "--kv-capacity",
        choices=("plan", "active"),
        default="plan",
        help="TQ4 plane capacity; Phase-4 attention artifacts normally use active",
    )
    run.add_argument(
        "--dump-intermediates",
        action="store_true",
        help="preserve layer attention/hidden tensors for the Phase-4 correctness gate",
    )
    run.add_argument(
        "--performance",
        action="store_true",
        help="run the profiling path (incompatible with chunk_ppl_128 and intermediate dumps)",
    )
    run.add_argument(
        "--decode-steps",
        type=int,
        default=None,
        help="override the default-profile decode length (for smoke/profile sweeps)",
    )
    run.add_argument(
        "--chunk-limit",
        type=int,
        default=None,
        help=(
            "bounded chunk_ppl_128 wiring diagnostic; only 1 is accepted, "
            "executes one M=128 chunk/127 diagnostic targets and is never PPL"
        ),
    )
    run.add_argument(
        "--resume-remote",
        action="store_true",
        help="reuse only SHA-verified files already present in the remote stage",
    )
    run.set_defaults(func=run_device)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "export":
        _configure_export_execution(args)
        if profile_requires_calibration(str(args.linear_profile)):
            required_samples = expected_calibration_samples(str(args.model))
            if args.calibration_samples is None:
                args.calibration_samples = required_samples
            elif args.calibration_samples != required_samples:
                raise ValueError(
                    f"Phase 5 calibration for {args.model} requires exactly "
                    f"{required_samples} stratified samples"
                )
        else:
            if args.calibration_samples not in (None, 0):
                raise ValueError("FP16 export is calibration-free; omit --calibration-samples")
            args.calibration_samples = 0
    args.func(args)


if __name__ == "__main__":
    main()
