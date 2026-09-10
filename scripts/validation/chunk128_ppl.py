#!/usr/bin/env python3
"""Measure and score canonical 128-row PPL profiles.

The host command consumes the retained encodings from a dedicated
``chunk_ppl_128`` Phase-5 artifact.  It applies those encodings around every
linear on the host and evaluates the pinned 1,024-token WikiText-2 input in
seven 128-row calls plus one 127-row tail call.  The tail deliberately reuses
the retained M=128 affine encoding; affine scale/offset do not depend on the
number of rows and the activation transport itself is row-wise.

The host command remains the retained W16A16 graph-boundary emulator.  The
score-device command is precision-profile agnostic and is a pure scorer for
eight raw S26 logit files.  The device contract emits 128 rows for every file;
only 127 rows from the final file are scored, giving exactly 1,023 targets.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import re
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as functional
from turboquant_qnn.runtime.execution_plans import (
    DECODER_LAYER_ALIASES, DECODER_LAYER_PLANS, EXECUTION_PLANS,
    canonical_execution_plan, decoder_layer_graph_name,
)

from scripts.runtime.full_model import (
    _parse_attention_backend_summary,
    _parse_decoder_backend_summary,
    _parse_decoder_layer_summary,
    _parse_execution_plan,
    _parse_kv_append_backend_summary,
    _resolve_decoder_execution_plan,
)
from turboquant_qnn.hf_cache import TurboQuantCache, cache_policy
from turboquant_qnn.runtime.attention import CURRENT_PACKED, CustomAttentionRouter
from turboquant_qnn.runtime.full_model import (
    CHUNK_PPL_CHUNKS,
    CHUNK_PPL_INPUT_TOKENS,
    CHUNK_PPL_ROWS,
    CHUNK_PPL_TARGETS,
    EXECUTION_PROFILE_CHUNK_PPL_128,
    LINEAR_NAMES,
    WEIGHT_PROFILE_ALL_FP16,
    WEIGHT_PROFILE_ALL_W16A16,
    active_tq4_capacity,
    canonical_json,
    sha256_bytes,
    sha256_file,
    validate_chunk_ppl_calibration_sources,
    validate_full_model_manifest,
    verify_device_log,
    manifest_weight_profile,
    weight_quantization_contract,
)
from turboquant_qnn.runtime.w16a16_emulation import (
    emulation_contract,
    install_w16a16_emulation,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PHASE5_ARTIFACT_DIR = (
    ROOT / ".phase2_full_model" / "qwen3-4b-all-w16a16-chunk128-v81"
)
DEFAULT_OUTPUT = (
    ROOT / ".phase2_chunk128_ppl" / "qwen3-4b-host-w16a16.json"
)
EXECUTION_PROFILE = EXECUTION_PROFILE_CHUNK_PPL_128
CHUNK_SIZE = CHUNK_PPL_ROWS
INPUT_TOKENS = CHUNK_PPL_INPUT_TOKENS
TARGET_COUNT = CHUNK_PPL_TARGETS
CHUNK_COUNT = CHUNK_PPL_CHUNKS
POLICIES = ("fp16", "tq4-lm-wht")
ATTENTION_BACKENDS = ("cpu", "htp")
ATTENTION_ALGORITHMS = ("two-pass", "packed-online")
DECODER_BACKENDS = ("cpu", "htp")
CANONICAL_PHASE4_SHADOW_SEQUENCES = tuple(range(128, 1025, 128))
PHASE4_ABC_ARMS = ("A", "B", "C")
NLL_TRACE_FORMAT = "FLOAT32_LE"
NLL_TRACE_SUMMATION = "math.fsum(decoded FLOAT32_LE values in target order)"
CANONICAL_NLL_SUMMATION = (
    "Python binary64 left-to-right addition of schedule-ordered PyTorch "
    "FP32 reduction=sum chunk values"
)
EXPECTED_TOKEN_IDS_SHA256 = (
    "ae46131c472fb934ac92ae915653e701d96b69bdae8d6ac298a012dbb292b00f"
)
SOURCE_FILES = (
    Path(__file__).resolve(),
    ROOT / "src" / "turboquant_qnn" / "runtime" / "w16a16_emulation.py",
    ROOT / "src" / "turboquant_qnn" / "runtime" / "attention.py",
    ROOT / "src" / "turboquant_qnn" / "hf_cache.py",
    ROOT / "src" / "turboquant_qnn" / "quantizer.py",
    ROOT / "src" / "turboquant_qnn" / "rotations.py",
)


def chunk_segments(
    input_tokens: int = INPUT_TOKENS,
    chunk_size: int = CHUNK_SIZE,
) -> tuple[tuple[int, int], ...]:
    """Return input row ranges that score every next-token target exactly once."""

    if input_tokens < 2:
        raise ValueError("input_tokens must contain at least one target")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    target_count = input_tokens - 1
    return tuple(
        (start, min(start + chunk_size, target_count))
        for start in range(0, target_count, chunk_size)
    )


def token_ids_sha256(values: np.ndarray | torch.Tensor) -> str:
    """Hash token ids with the int64 byte representation used by evaluate_hf.py."""

    if isinstance(values, torch.Tensor):
        array = values.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy()
    else:
        array = np.asarray(values, dtype=np.int64)
    return hashlib.sha256(array.astype("<i8", copy=False).tobytes()).hexdigest()


def _load_json(path: Path, *, label: str) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"{label} is missing or is not a regular file: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return value


def _atomic_json(path: Path, value: object, *, force: bool) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing to replace a symlink: {path}")
    if path.exists() and not force:
        raise FileExistsError(f"output exists: {path}; pass --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _atomic_bytes(path: Path, value: bytes, *, force: bool) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing to replace a symlink: {path}")
    if path.exists() and not force:
        raise FileExistsError(f"output exists: {path}; pass --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(value)
    os.replace(temporary, path)


def _source_hashes() -> dict[str, str]:
    return {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in SOURCE_FILES
    }


def _report_scope(manifest: Mapping[str, object]) -> str:
    model_id = str(manifest["model"]["id"])
    slug = model_id.rsplit("/", 1)[-1].lower().replace(".", "_").replace("-", "_")
    profile = manifest_weight_profile(manifest)
    if profile == WEIGHT_PROFILE_ALL_W16A16:
        return f"{slug}_w16a16_chunk128_teacher_ppl"
    profile = profile.replace("_v1", "")
    return f"{slug}_{profile}_chunk128_teacher_ppl"


def validate_chunk_manifest(manifest: Mapping[str, object]) -> None:
    """Require a supported dedicated prefill-only M=128 artifact contract."""

    validate_full_model_manifest(manifest)
    if manifest.get("execution_profile") != EXECUTION_PROFILE:
        raise ValueError("Phase-5 artifact is not the chunk_ppl_128 profile")
    schedule = manifest.get("schedule")
    if not isinstance(schedule, Mapping):
        raise ValueError("chunk_ppl_128 schedule is missing")
    if schedule.get("kind") != EXECUTION_PROFILE:
        raise ValueError("chunk_ppl_128 schedule kind differs")
    expected_schedule = {
        "prefill_tokens": CHUNK_SIZE,
        "decode_steps": 0,
        "chunk_size": CHUNK_SIZE,
        "chunks": CHUNK_COUNT,
        "target_count": TARGET_COUNT,
        "input_tokens": INPUT_TOKENS,
    }
    for name, expected in expected_schedule.items():
        if int(schedule.get(name, -1)) != expected:
            raise ValueError(f"chunk_ppl_128 schedule {name} differs")
    if int(schedule.get("batch_size", -1)) != 1:
        raise ValueError("chunk_ppl_128 requires batch size one")

    model = manifest.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("chunk_ppl_128 model identity is missing")
    profile = manifest_weight_profile(manifest)
    if profile not in (WEIGHT_PROFILE_ALL_FP16, WEIGHT_PROFILE_ALL_W16A16):
        raise ValueError("chunk_ppl_128 precision profile is not supported")
    if manifest.get("weight_quantization") != weight_quantization_contract(profile):
        raise ValueError("chunk_ppl_128 precision contract differs")

    graphs = manifest.get("graphs")
    num_layers = int(model["num_hidden_layers"])
    expected_graphs = num_layers * len(LINEAR_NAMES) + 1
    if not isinstance(graphs, Mapping) or len(graphs) != expected_graphs:
        raise ValueError(
            f"chunk_ppl_128 must contain {expected_graphs} prefill graphs"
        )
    for key, graph in graphs.items():
        if (
            not isinstance(key, str)
            or not key.startswith("prefill/")
            or not isinstance(graph, Mapping)
            or graph.get("shape") != "prefill"
        ):
            raise ValueError("chunk_ppl_128 contains a non-prefill graph")
        qnn = graph.get("qnn")
        qinput = qnn.get("input") if isinstance(qnn, Mapping) else None
        qoutput = qnn.get("output") if isinstance(qnn, Mapping) else None
        input_dimensions = (
            qinput.get("dimensions") if isinstance(qinput, Mapping) else None
        )
        output_dimensions = (
            qoutput.get("dimensions") if isinstance(qoutput, Mapping) else None
        )
        if (
            not isinstance(qinput, Mapping)
            or not isinstance(qoutput, Mapping)
            or not isinstance(input_dimensions, list)
            or not isinstance(output_dimensions, list)
            or len(input_dimensions) != 2
            or len(output_dimensions) != 2
            or int(input_dimensions[0]) != CHUNK_SIZE
            or int(output_dimensions[0]) != CHUNK_SIZE
        ):
            raise ValueError(f"graph {key} is not an M=128 retained encoding")


def _load_manifest(root: Path) -> tuple[dict[str, object], Path]:
    if root.is_symlink() or not root.is_dir():
        raise FileNotFoundError(f"Phase-5 artifact directory is invalid: {root}")
    path = root / "manifest.json"
    manifest = _load_json(path, label="chunk_ppl_128 Phase-5 manifest")
    validate_chunk_manifest(manifest)
    validate_chunk_ppl_calibration_sources(manifest, ROOT)
    return manifest, path


def _load_input_ids(path: Path, *, expected_sha256: str) -> tuple[torch.Tensor, dict[str, object]]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"input ids are missing or are not a regular file: {path}")
    expected_bytes = INPUT_TOKENS * np.dtype("<i4").itemsize
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"input ids must contain exactly {INPUT_TOKENS} INT32 values")
    values = np.fromfile(path, dtype="<i4")
    digest = token_ids_sha256(values)
    if digest != expected_sha256:
        raise RuntimeError(f"token id SHA-256 differs: {digest}")
    tensor = torch.from_numpy(values.astype(np.int64)).reshape(1, INPUT_TOKENS)
    return tensor, {
        "path": str(path),
        "file_sha256": sha256_file(path),
        "token_ids_sha256": digest,
        "dtype": "INT32_LE",
        "shape": [1, INPUT_TOKENS],
    }


def _validate_input_binding(
    manifest: Mapping[str, object], descriptor: Mapping[str, object]
) -> None:
    evaluation = manifest.get("evaluation")
    if (
        not isinstance(evaluation, Mapping)
        or evaluation.get("input_ids_sha256") != descriptor.get("file_sha256")
        or int(evaluation.get("input_ids_count", -1)) != INPUT_TOKENS
        or int(evaluation.get("input_ids_bytes", -1)) != INPUT_TOKENS * 4
        or int(evaluation.get("target_count", -1)) != TARGET_COUNT
    ):
        raise RuntimeError("input ids are not bound to the chunk_ppl_128 manifest")


def _summed_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError("logits/target shape differs")
    if not torch.isfinite(logits).all():
        raise ValueError("logits contain NaN or Inf")
    return float(
        functional.cross_entropy(
            logits.float(), targets.to(dtype=torch.int64), reduction="sum"
        ).item()
    )


def score_logit_chunks(
    input_ids: torch.Tensor,
    logits: Sequence[torch.Tensor],
    *,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, object]:
    """Score preloaded logit chunks with the canonical next-token alignment."""

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("input_ids must have shape [1, tokens]")
    segments = chunk_segments(int(input_ids.shape[1]), chunk_size)
    if len(logits) != len(segments):
        raise ValueError("logit chunk count differs")
    total_nll = 0.0
    rows: list[int] = []
    vocab_size: int | None = None
    for index, ((start, stop), values) in enumerate(
        zip(segments, logits, strict=True)
    ):
        scored_rows = stop - start
        if values.ndim != 2 or values.shape[0] < scored_rows:
            raise ValueError(f"logit chunk {index} has insufficient rows")
        if vocab_size is None:
            vocab_size = int(values.shape[1])
        elif values.shape[1] != vocab_size:
            raise ValueError("logit vocabulary size differs between chunks")
        targets = input_ids[0, start + 1 : stop + 1]
        total_nll += _summed_cross_entropy(values[:scored_rows], targets)
        rows.append(scored_rows)
    target_count = sum(rows)
    return {
        "summed_nll_fp32": total_nll,
        "target_count": target_count,
        "perplexity": math.exp(total_nll / target_count),
        "scored_rows": rows,
        "vocab_size": vocab_size,
    }


def score_logit_chunks_with_nll_trace(
    input_ids: torch.Tensor,
    logits: Sequence[torch.Tensor],
    *,
    chunk_size: int = CHUNK_SIZE,
) -> tuple[dict[str, object], np.ndarray]:
    """Score logits and retain one canonical FP32 NLL for every target.

    The ordinary :func:`score_logit_chunks` path intentionally remains
    unchanged for legacy Phase-2 receipts.  Phase-4 A/B/C opts into this
    trace-aware path so its PPL remains independently reproducible after the
    very large logit tensors have been removed.
    """

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("input_ids must have shape [1, tokens]")
    segments = chunk_segments(int(input_ids.shape[1]), chunk_size)
    if len(logits) != len(segments):
        raise ValueError("logit chunk count differs")
    rows: list[int] = []
    chunk_sums: list[float] = []
    traces: list[np.ndarray] = []
    vocab_size: int | None = None
    for index, ((start, stop), values) in enumerate(zip(segments, logits, strict=True)):
        scored_rows = stop - start
        if values.ndim != 2 or values.shape[0] < scored_rows:
            raise ValueError(f"logit chunk {index} has insufficient rows")
        if vocab_size is None:
            vocab_size = int(values.shape[1])
        elif values.shape[1] != vocab_size:
            raise ValueError("logit vocabulary size differs between chunks")
        selected = values[:scored_rows]
        if not torch.isfinite(selected).all():
            raise ValueError("logits contain NaN or Inf")
        targets = input_ids[0, start + 1 : stop + 1]
        # Keep the published scorer semantics exactly: each chunk is reduced
        # by PyTorch in FP32 and the eight returned Python floats are added in
        # schedule order.  The per-target trace below is an audit artifact and
        # must never replace this authoritative reduction.
        chunk_sums.append(_summed_cross_entropy(selected, targets))
        losses = functional.cross_entropy(
            selected.float(), targets.to(dtype=torch.int64), reduction="none"
        )
        trace = losses.detach().to(device="cpu", dtype=torch.float32).numpy()
        trace = np.asarray(trace, dtype="<f4")
        if (
            trace.ndim != 1
            or trace.shape[0] != scored_rows
            or not np.isfinite(trace).all()
        ):
            raise RuntimeError("per-target NLL trace is malformed")
        traces.append(trace)
        rows.append(scored_rows)
    nll_trace = np.concatenate(traces).astype("<f4", copy=False)
    target_count = sum(rows)
    if nll_trace.shape != (target_count,):
        raise RuntimeError("per-target NLL trace coverage differs")
    total_nll = 0.0
    for chunk_sum in chunk_sums:
        total_nll += chunk_sum
    return (
        {
            "summed_nll_fp32": total_nll,
            "target_count": target_count,
            "perplexity": math.exp(total_nll / target_count),
            "scored_rows": rows,
            "vocab_size": vocab_size,
            "canonical_chunk_summed_nll_fp32": chunk_sums,
            "canonical_nll_summation": CANONICAL_NLL_SUMMATION,
        },
        nll_trace,
    )


def _write_nll_trace(
    path: Path,
    values: np.ndarray,
    *,
    input_descriptor: Mapping[str, object],
    scored_rows: Sequence[int],
    canonical_score: Mapping[str, object],
    force: bool,
) -> dict[str, object]:
    trace = np.asarray(values, dtype="<f4")
    if trace.ndim != 1 or trace.shape[0] != TARGET_COUNT:
        raise ValueError(f"NLL trace must contain exactly {TARGET_COUNT} values")
    if not np.isfinite(trace).all():
        raise ValueError("NLL trace contains NaN or Inf")
    token_hash = input_descriptor.get("token_ids_sha256")
    file_hash = input_descriptor.get("file_sha256")
    if not isinstance(token_hash, str) or not isinstance(file_hash, str):
        raise ValueError("input descriptor does not bind the token schedule")
    canonical_rows = [CHUNK_SIZE] * (CHUNK_COUNT - 1) + [CHUNK_SIZE - 1]
    if list(scored_rows) != canonical_rows:
        raise ValueError("NLL trace scored rows differ from the canonical schedule")
    chunk_sums = canonical_score.get("canonical_chunk_summed_nll_fp32")
    canonical_sum = canonical_score.get("summed_nll_fp32")
    canonical_ppl = canonical_score.get("perplexity")
    if (
        not isinstance(chunk_sums, list)
        or len(chunk_sums) != CHUNK_COUNT
        or any(not isinstance(value, float) or not math.isfinite(value) for value in chunk_sums)
        or not isinstance(canonical_sum, float)
        or not math.isfinite(canonical_sum)
        or not isinstance(canonical_ppl, float)
        or not math.isfinite(canonical_ppl)
        or canonical_score.get("canonical_nll_summation")
        != CANONICAL_NLL_SUMMATION
    ):
        raise ValueError("canonical chunk NLL evidence is malformed")
    reconstructed_sum = 0.0
    for value in chunk_sums:
        reconstructed_sum += value
    if (
        reconstructed_sum != canonical_sum
        or math.exp(reconstructed_sum / TARGET_COUNT) != canonical_ppl
    ):
        raise ValueError("canonical chunk NLL evidence does not reconstruct PPL")
    trace_sum = math.fsum(float(value) for value in trace)
    trace_ppl = math.exp(trace_sum / TARGET_COUNT)
    payload = trace.tobytes(order="C")
    _atomic_bytes(path, payload, force=force)
    return {
        "schema_version": 1,
        "path": str(path),
        "format": NLL_TRACE_FORMAT,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "shape": [TARGET_COUNT],
        "target_count": TARGET_COUNT,
        "target_token_indices": {
            "start_inclusive": 1,
            "stop_exclusive": INPUT_TOKENS,
            "step": 1,
        },
        "chunk_size": CHUNK_SIZE,
        "chunk_count": CHUNK_COUNT,
        "scored_rows": list(scored_rows),
        "input_ids_file_sha256": file_hash,
        "token_ids_sha256": token_hash,
        "summation": NLL_TRACE_SUMMATION,
        "role": "target_level_audit_not_authoritative_reduction",
        "canonical_chunk_summed_nll_fp32": chunk_sums,
        "canonical_nll_summation": CANONICAL_NLL_SUMMATION,
        "canonical_summed_nll_fp32": canonical_sum,
        "canonical_perplexity": canonical_ppl,
        "trace_math_fsum_summed_nll_fp32": trace_sum,
        "trace_math_fsum_perplexity": trace_ppl,
        "trace_minus_canonical_summed_nll_fp32": trace_sum - canonical_sum,
    }


def _host_case(
    model,
    controller,
    input_ids: torch.Tensor,
    *,
    policy: str,
) -> dict[str, object]:
    cache = TurboQuantCache(model.config, cache_policy(policy))
    total_nll = 0.0
    per_chunk: list[dict[str, object]] = []
    controller.reset_stats()
    started = time.perf_counter()
    with torch.inference_mode(), CustomAttentionRouter(
        model, kv_read_contract=CURRENT_PACKED
    ):
        for index, (start, stop) in enumerate(chunk_segments()):
            rows = stop - start
            with controller.graph_shape("prefill", rows=rows):
                output = model(
                    input_ids=input_ids[:, start:stop],
                    past_key_values=cache,
                    use_cache=True,
                ).logits
            values = output.reshape(-1, output.shape[-1]).float().cpu()
            targets = input_ids[0, start + 1 : stop + 1]
            loss = _summed_cross_entropy(values, targets)
            payload = values.contiguous().numpy().astype("<f4", copy=False).tobytes()
            total_nll += loss
            per_chunk.append(
                {
                    "index": index,
                    "input_start": start,
                    "input_stop": stop,
                    "input_rows": rows,
                    "scored_rows": rows,
                    "logits_sha256": hashlib.sha256(payload).hexdigest(),
                    "summed_nll_fp32": loss,
                }
            )
            del output, values
    elapsed = time.perf_counter() - started
    if cache.get_seq_length() != TARGET_COUNT:
        raise RuntimeError("host cache sequence length differs from scored inputs")
    result = {
        "policy": policy,
        "perplexity": math.exp(total_nll / TARGET_COUNT),
        "summed_nll_fp32": total_nll,
        "target_count": TARGET_COUNT,
        "seconds": elapsed,
        "tokens_per_second": TARGET_COUNT / elapsed,
        "chunks": per_chunk,
        "activation_saturation": controller.stats(),
        "cache_sequence_length": cache.get_seq_length(),
        "cache_payload_bytes": cache.payload_nbytes,
    }
    del cache
    gc.collect()
    return result


def run_host(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, __version__ as transformers_version

    phase5_root = args.phase5_artifact_dir.expanduser().resolve()
    manifest, manifest_path = _load_manifest(phase5_root)
    if manifest_weight_profile(manifest) != WEIGHT_PROFILE_ALL_W16A16:
        raise ValueError("host emulation currently requires all_w16a16_per_row_v1")
    input_path = (
        args.input_ids.expanduser().resolve()
        if args.input_ids is not None
        else phase5_root / "input_ids.i32"
    )
    input_ids, input_descriptor = _load_input_ids(
        input_path, expected_sha256=args.expected_token_sha256
    )
    _validate_input_binding(manifest, input_descriptor)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    model_contract = manifest["model"]
    model_id = str(model_contract["id"])
    model_revision = str(model_contract["revision"])
    print(f"loading pinned {model_id} BF16 source checkpoint", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=model_revision,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).eval()
    model.to("cpu")
    resolved_revision = getattr(model.config, "_commit_hash", None) or model_revision
    if resolved_revision != model_revision:
        raise RuntimeError("host model revision differs")

    graph_count = len(manifest["graphs"])
    print(
        f"installing {graph_count} prefill-only M=128 W16A16 emulated linears",
        flush=True,
    )
    controller = install_w16a16_emulation(
        model,
        manifest,
        phase5_root,
        chunk_rows=args.weight_chunk_rows,
        graph_shapes=("prefill",),
        prefill_rows=CHUNK_SIZE,
    )
    results: dict[str, object] = {}
    for policy in POLICIES:
        print(f"host W16A16 chunk128 PPL: {policy}", flush=True)
        results[policy] = _host_case(
            model, controller, input_ids, policy=policy
        )

    report = {
        "schema_version": 1,
        "scope": _report_scope(manifest),
        "execution_environment": "host",
        "linear_path": "W16A16 graph-boundary emulator",
        "model": manifest["model"],
        "evaluation": {
            "input_tokens": INPUT_TOKENS,
            "target_count": TARGET_COUNT,
            "chunk_size": CHUNK_SIZE,
            "chunk_count": CHUNK_COUNT,
            "scored_rows": [stop - start for start, stop in chunk_segments()],
            "last_chunk_contract": {
                "actual_rows": 127,
                "retained_encoding_rows": 128,
                "encoding_reuse": True,
                "basis": (
                    "all_w16a16_per_row_v1 normalizes and transports each row "
                    "independently; the retained affine scale/offset is row-count invariant"
                ),
            },
            "input_ids": input_descriptor,
        },
        "results": results,
        "emulation_contract": emulation_contract(),
        "provenance": {
            "phase5_manifest_sha256": sha256_bytes(canonical_json(manifest)),
            "phase5_manifest_file_sha256": sha256_file(manifest_path),
            "source_sha256": _source_hashes(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers_version,
            "weight_verification": controller.weight_verification,
        },
    }
    output = args.output.expanduser().resolve()
    _atomic_json(output, report, force=args.force)
    print(json.dumps({policy: results[policy]["perplexity"] for policy in POLICIES}, indent=2))
    print(f"wrote {output}", flush=True)


def _resolve_evidence_plan(plan: str, **backends: str) -> str:
    # The scorer must still read immutable pre-alias logs and their old tags.
    # New runs emit descriptive names; historical logs/tags remain immutable.
    return plan if plan in DECODER_LAYER_ALIASES else _resolve_decoder_execution_plan(plan, **backends)


def _device_evidence_tag(
    policy: str,
    attention_backend: str,
    kv_store: str = "auto",
    cpu_attention_algorithm: str = "two-pass",
    attention_shadow_reference: str = "two-pass",
    attention_shadow_sequences: tuple[int, ...] = (),
    kv_append_backend: str = "cpu",
    decoder_backend: str = "cpu",
    decoder_execution_plan: str = "head-layer",
) -> str:
    decoder_execution_plan = _resolve_evidence_plan(
        decoder_execution_plan, kv_append_backend=kv_append_backend,
        attention_backend=attention_backend,
    )
    if policy not in POLICIES:
        raise ValueError(f"unsupported KV policy: {policy}")
    if attention_backend not in ATTENTION_BACKENDS:
        raise ValueError(f"unsupported attention backend: {attention_backend}")
    if kv_store not in ("auto", "file", "rpcmem"):
        raise ValueError(f"unsupported KV store: {kv_store}")
    if cpu_attention_algorithm not in ATTENTION_ALGORITHMS:
        raise ValueError(f"unsupported CPU attention algorithm: {cpu_attention_algorithm}")
    if attention_shadow_reference not in ATTENTION_ALGORITHMS:
        raise ValueError(
            f"unsupported attention shadow reference: {attention_shadow_reference}"
        )
    if (
        any(type(value) is not int or value <= 0 for value in attention_shadow_sequences)
        or tuple(sorted(set(attention_shadow_sequences)))
        != attention_shadow_sequences
    ):
        raise ValueError("attention shadow sequences must be positive, sorted and unique")
    if attention_shadow_sequences and attention_backend != "htp":
        raise ValueError("attention shadow sequences require HTP attention")
    if kv_append_backend not in ("cpu", "htp"):
        raise ValueError(f"unsupported KV append backend: {kv_append_backend}")
    if decoder_backend not in DECODER_BACKENDS:
        raise ValueError(f"unsupported decoder backend: {decoder_backend}")
    if decoder_backend == "htp" and (
        kv_append_backend != "htp"
        or attention_backend != "htp"
        or kv_store != "rpcmem"
    ):
        raise ValueError("HTP decoder requires HTP append, HTP attention and rpcmem")
    if decoder_execution_plan != "head-layer" and (
        kv_append_backend != "htp" or attention_backend != "htp"
        or kv_store != "rpcmem"
    ):
        raise ValueError("explicit fused/granularity plans require HTP append, HTP attention and rpcmem")
    if decoder_execution_plan in ("layer-fused", *DECODER_LAYER_PLANS) and policy != "tq4-lm-wht":
        raise ValueError("fused plans require tq4-lm-wht")
    if decoder_execution_plan in DECODER_LAYER_PLANS and decoder_backend != "htp":
        raise ValueError("decoder-layer requires the HTP resident decoder")
    if attention_backend == "htp":
        tag = f"{policy}.htp_attention"
    elif cpu_attention_algorithm == "packed-online":
        tag = f"{policy}.cpu_packed_online"
    elif kv_store == "rpcmem":
        tag = f"{policy}.cpu_attention_rpcmem"
    else:
        tag = policy
    if (
        attention_backend == "cpu"
        and cpu_attention_algorithm == "packed-online"
        and kv_store == "rpcmem"
    ):
        tag += ".rpcmem"
    # HTP append is the canonical A/B/C deployment contract and retains the
    # published tag.  A CPU-append diagnostic is explicitly namespaced so it
    # can never overwrite the HTP-append logits/log/metrics.
    phase4_like = (
        kv_store == "rpcmem"
        or attention_backend == "htp"
        or cpu_attention_algorithm == "packed-online"
        or bool(attention_shadow_sequences)
    )
    if kv_append_backend == "cpu" and phase4_like:
        tag += ".cpu_append"
    if attention_shadow_sequences:
        reference_tag = attention_shadow_reference.replace("-", "_")
        sequence_tag = "-".join(str(value) for value in attention_shadow_sequences)
        tag += f".shadow_{reference_tag}.s{sequence_tag}"
    if decoder_backend == "htp":
        tag += ".htp_decoder"
    if decoder_execution_plan != "head-layer":
        tag += ".plan_" + decoder_execution_plan.replace("-", "_")
    return tag


def _require_policy_evidence_paths(
    logits_dir: Path,
    runner_log: Path,
    run_metrics: Path,
    policy: str,
    attention_backend: str = "cpu",
    kv_store: str = "auto",
    cpu_attention_algorithm: str = "two-pass",
    attention_shadow_reference: str = "two-pass",
    attention_shadow_sequences: tuple[int, ...] = (),
    kv_append_backend: str = "cpu",
    decoder_backend: str = "cpu",
    decoder_execution_plan: str = "head-layer",
) -> None:
    """Bind each score to the policy-specific files emitted by ``run-device``."""

    evidence_tag = _device_evidence_tag(
        policy,
        attention_backend,
        kv_store,
        cpu_attention_algorithm,
        attention_shadow_reference,
        attention_shadow_sequences,
        kv_append_backend,
        decoder_backend,
        decoder_execution_plan,
    )
    output_names = {f"outputs_{evidence_tag}"}
    if logits_dir.name not in output_names and not logits_dir.name.endswith(
        f"-outputs-{evidence_tag}"
    ):
        raise ValueError(
            "logits directory is not policy-bound; expected outputs_"
            f"{evidence_tag} or a *-outputs-{evidence_tag} pulled directory"
        )
    if logits_dir.is_symlink() or not logits_dir.is_dir():
        raise FileNotFoundError(f"policy-specific logits directory is invalid: {logits_dir}")

    expected_log = f"device_run.chunk_ppl_128.{evidence_tag}.log"
    expected_metrics = f"device_phase5_metrics.chunk_ppl_128.{evidence_tag}.json"
    for path, expected, label in (
        (runner_log, expected_log, "runner log"),
        (run_metrics, expected_metrics, "run metrics"),
    ):
        if path.name != expected:
            raise ValueError(f"{label} is not policy-bound: expected {expected}")
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"{label} is missing or is not a regular file: {path}")


def _device_logit_paths(logits_dir: Path) -> list[Path]:
    """Return logits only from the explicitly selected policy output directory."""

    paths = [logits_dir / f"chunk_{index:03d}_logits.f32" for index in range(CHUNK_COUNT)]
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"device logit file is missing: {path}")
    return paths


_ATTENTION_NUMERICS_RE = re.compile(
    r"^ATTENTION_NUMERICS backend=(cpu|htp) "
    r"algorithm=(two-pass|packed-online) "
    r"cpu_control_algorithm=(two-pass|packed-online) "
    r"shadow_reference=(none|two-pass|packed-online) pid=(\d+)$",
    re.MULTILINE,
)
_ATTENTION_SHADOW_COVERAGE_RE = re.compile(
    r"^ATTENTION_SHADOW_COVERAGE mode=(disabled|auto|selected|auto_selected) "
    r"reference=(two-pass|packed-online) requested_sequences=(\S+) "
    r"matched_sequences=(\S+) expected_calls=(\d+) actual_calls=(\d+) "
    r"pid=(\d+)$",
    re.MULTILINE,
)


def _marker_sequences(values: tuple[int, ...]) -> str:
    return ",".join(str(value) for value in values) if values else "none"


def _attention_shadow_sequences_arg(text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(value) for value in text.split(","))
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


def _verify_attention_algorithm_evidence(
    log: str,
    metrics: Mapping[str, object],
    *,
    attention_backend: str,
    cpu_attention_algorithm: str,
    attention_shadow_reference: str,
    attention_shadow_sequences: tuple[int, ...],
    layers: int,
    calls: int,
    pid: int,
) -> None:
    numerics_matches = _ATTENTION_NUMERICS_RE.findall(log)
    if len(numerics_matches) != 1:
        raise RuntimeError("runner log must contain one attention numerics marker")
    expected_numerics = {
        "backend": attention_backend,
        "algorithm": (
            cpu_attention_algorithm
            if attention_backend == "cpu"
            else "packed-online"
        ),
        "cpu_control_algorithm": cpu_attention_algorithm,
        "shadow_reference": (
            "none" if attention_backend == "cpu" else attention_shadow_reference
        ),
    }
    backend, algorithm, control, shadow_reference, marker_pid = numerics_matches[0]
    observed_numerics = {
        "backend": backend,
        "algorithm": algorithm,
        "cpu_control_algorithm": control,
        "shadow_reference": shadow_reference,
    }
    if (
        int(marker_pid) != pid
        or observed_numerics != expected_numerics
        or metrics.get("attention_numerics") != expected_numerics
    ):
        raise RuntimeError("attention numerics evidence differs from the selected A/B/C arm")

    shadow = metrics.get("attention_shadow")
    coverage_matches = _ATTENTION_SHADOW_COVERAGE_RE.findall(log)
    if attention_backend == "cpu":
        if shadow is not None or coverage_matches:
            raise RuntimeError("CPU attention evidence must not claim HTP shadow coverage")
        return
    if len(coverage_matches) != 1 or not isinstance(shadow, Mapping):
        raise RuntimeError("HTP attention evidence lacks exact shadow coverage")
    mode, reference, requested, matched, expected_text, actual_text, marker_pid = (
        coverage_matches[0]
    )
    expected_shadow_calls = layers * len(attention_shadow_sequences)
    expected_mode = "selected" if attention_shadow_sequences else "disabled"
    expected_sequence_text = _marker_sequences(attention_shadow_sequences)
    coverage = shadow.get("coverage")
    expected_coverage = {
        "mode": expected_mode,
        "reference_algorithm": attention_shadow_reference,
        "requested_sequences": list(attention_shadow_sequences),
        "matched_sequences": list(attention_shadow_sequences),
        "expected_calls": expected_shadow_calls,
        "actual_calls": expected_shadow_calls,
    }
    if (
        mode != expected_mode
        or reference != attention_shadow_reference
        or requested != expected_sequence_text
        or matched != expected_sequence_text
        or int(expected_text) != expected_shadow_calls
        or int(actual_text) != expected_shadow_calls
        or int(marker_pid) != pid
        or coverage != expected_coverage
        or shadow.get("enabled") is not bool(attention_shadow_sequences)
        or shadow.get("calls") != expected_shadow_calls
    ):
        raise RuntimeError("HTP attention shadow coverage differs from the selected arm")
    for key, limit, upper in (
        ("worst_relative_rms", 2.0e-4, True),
        ("minimum_cosine", 0.999999, False),
        ("worst_normalized_max_abs", 5.0e-5, True),
    ):
        value = shadow.get(key)
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or (float(value) > limit if upper else float(value) < limit)
        ):
            raise RuntimeError("HTP attention shadow numerical gate failed")
    if calls != CHUNK_COUNT * layers:
        raise RuntimeError("attention shadow evidence uses another chunk schedule")


def _verify_device_evidence(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
    policy: str,
    logits_dir: Path,
    runner_log: Path,
    run_metrics: Path,
    attention_backend: str = "cpu",
    kv_store: str = "auto",
    cpu_attention_algorithm: str = "two-pass",
    attention_shadow_reference: str = "two-pass",
    attention_shadow_sequences: tuple[int, ...] = (),
    kv_append_backend: str = "cpu",
    decoder_backend: str = "cpu",
    decoder_execution_plan: str = "head-layer",
) -> tuple[dict[str, object], dict[str, object]]:
    decoder_execution_plan = _resolve_evidence_plan(
        decoder_execution_plan, kv_append_backend=kv_append_backend,
        attention_backend=attention_backend,
    )
    if (decoder_execution_plan in DECODER_LAYER_PLANS
            and manifest_weight_profile(manifest) != WEIGHT_PROFILE_ALL_FP16):
        raise ValueError("decoder-layer requires the all-FP16 linear artifact")
    evidence_tag = _device_evidence_tag(
        policy,
        attention_backend,
        kv_store,
        cpu_attention_algorithm,
        attention_shadow_reference,
        attention_shadow_sequences,
        kv_append_backend,
        decoder_backend,
        decoder_execution_plan,
    )
    _require_policy_evidence_paths(
        logits_dir,
        runner_log,
        run_metrics,
        policy,
        attention_backend,
        kv_store,
        cpu_attention_algorithm,
        attention_shadow_reference,
        attention_shadow_sequences,
        kv_append_backend,
        decoder_backend,
        decoder_execution_plan,
    )
    log = runner_log.read_text()
    execution = verify_device_log(
        manifest,
        log,
        expected_kv_mode=policy,
        expected_output_dir=f"outputs_{evidence_tag}",
        **({"execution_plan": decoder_execution_plan}
           if decoder_execution_plan != "head-layer" else {}),
    )

    num_layers = int(manifest["model"]["num_hidden_layers"])
    expected_htp_calls = CHUNK_COUNT * (
        num_layers * (1 if decoder_execution_plan in DECODER_LAYER_PLANS else len(LINEAR_NAMES)) + 1
    )
    expected_kv_commits = CHUNK_COUNT * num_layers
    expected_chunk_report = {
        "profile": EXECUTION_PROFILE,
        "kv_mode": policy,
        "chunk_size": CHUNK_SIZE,
        "chunks": CHUNK_COUNT,
        "input_tokens": INPUT_TOKENS,
        "target_count": TARGET_COUNT,
        "scored_rows": [CHUNK_SIZE] * (CHUNK_COUNT - 1) + [CHUNK_SIZE - 1],
    }
    if (
        int(execution.get("htp_calls", -1)) != expected_htp_calls
        or int(execution.get("kv_commits", -1)) != expected_kv_commits
        or execution.get("chunk_ppl") != expected_chunk_report
        or execution.get("host_fallback") is not False
    ):
        raise RuntimeError("verified device execution counters/profile differ")

    metrics = _load_json(run_metrics, label="policy-specific run metrics")
    if (
        metrics.get("chunk_limit") is not None
        or metrics.get("diagnostic_only") is True
        or metrics.get("ppl_eligible") is False
    ):
        raise RuntimeError(
            "bounded chunk diagnostic evidence is not eligible for PPL scoring"
        )
    if metrics.get("kv_mode") != policy or metrics.get("kv_store") != kv_store:
        raise RuntimeError("run metrics KV policy/store differs")
    decoder = _parse_decoder_backend_summary(
        log,
        expected_backend=decoder_backend,
        execution=execution,
        manifest=manifest,
        execution_plan=decoder_execution_plan,
    )
    if metrics.get("decoder_backend") != decoder:
        raise RuntimeError("run metrics decoder backend evidence differs")
    kv_append = metrics.get("kv_append_backend")
    if not isinstance(kv_append, Mapping):
        raise RuntimeError("run metrics KV append backend evidence is missing")
    kv_heads = int(manifest["model"]["num_key_value_heads"])
    fused = decoder_execution_plan in ("layer-fused", *DECODER_LAYER_PLANS)
    append_executes = (0 if fused else
                       1 if decoder_execution_plan.startswith("layer-") else kv_heads * 2)
    attention_executes = (
        0 if decoder_execution_plan in DECODER_LAYER_PLANS else
        int(manifest["model"]["num_attention_heads"])
        if decoder_execution_plan.endswith("-head") else 1
    )
    expected_kv_append = {
        "backend": kv_append_backend,
        "htp_append_calls": (
            expected_kv_commits if kv_append_backend == "htp" else 0
        ),
        "cpu_append_calls": (
            expected_kv_commits if kv_append_backend == "cpu" else 0
        ),
        "cpu_attention_calls": (
            expected_kv_commits if attention_backend == "cpu" else 0
        ),
        "htp_attention_calls": (
            expected_kv_commits if attention_backend == "htp" else 0
        ),
        "adapter_graph_executes": (
            expected_kv_commits * append_executes
            if kv_append_backend == "htp"
            else 0
        ),
        "kv_output_staging_copies": 0,
        "adapter_sessions_created": 1 if kv_append_backend == "htp" else 0,
        "adapter_rejected_calls": 0,
        "host_fallback": False,
    }
    mismatched_kv_append = {
        key: (kv_append.get(key), expected)
        for key, expected in expected_kv_append.items()
        if kv_append.get(key) != expected
    }
    if mismatched_kv_append:
        raise RuntimeError(
            "run metrics KV append backend counters differ: "
            f"{mismatched_kv_append}"
        )
    attention = metrics.get("attention_backend")
    if not isinstance(attention, Mapping):
        raise RuntimeError("run metrics attention backend evidence is missing")
    expected_attention = {
        "backend": attention_backend,
        "htp_attention_calls": expected_kv_commits if attention_backend == "htp" else 0,
        "cpu_attention_calls": expected_kv_commits if attention_backend == "cpu" else 0,
        "adapter_graph_executes": expected_kv_commits * attention_executes if attention_backend == "htp" else 0,
        "kv_output_staging_copies": 0,
        "adapter_sessions_created": 1 if attention_backend == "htp" else 0,
        "adapter_plane_reregistrations": 0,
        "adapter_rejected_calls": 0,
        "dispatch": (
            "cpu_reference" if attention_backend == "cpu" else
            "one_decoder_layer_graph" if decoder_execution_plan in DECODER_LAYER_PLANS else
            "one_layer_fused_encode_append_attention" if fused else
            "one_query_head" if decoder_execution_plan.endswith("-head") else "one_layer_all_heads"
        ),
        "dense_kv_materialization_bytes": 0,
        "host_fallback": False,
    }
    mismatched_attention = {
        key: (attention.get(key), expected)
        for key, expected in expected_attention.items()
        if attention.get(key) != expected
    }
    if attention_backend == "htp":
        for key in (
            "adapter_input_copies",
            "adapter_input_copy_bytes",
            "adapter_output_copies",
            "adapter_output_copy_bytes",
            "adapter_persistent_mem_registrations",
        ):
            value = attention.get(key)
            if decoder_execution_plan in DECODER_LAYER_PLANS and key != "adapter_persistent_mem_registrations":
                if value != 0:
                    mismatched_attention[key] = (value, 0)
            elif not isinstance(value, int) or value <= 0:
                mismatched_attention[key] = (value, "positive integer")
    else:
        for key in (
            "adapter_input_copies",
            "adapter_input_copy_bytes",
            "adapter_output_copies",
            "adapter_output_copy_bytes",
            "adapter_persistent_mem_registrations",
        ):
            if attention.get(key) != 0:
                mismatched_attention[key] = (attention.get(key), 0)
    if mismatched_attention:
        raise RuntimeError(
            "run metrics attention backend counters differ: "
            f"{mismatched_attention}"
        )
    # Historical head-layer receipts predate plan/counter markers. New plans
    # must bind every counter to the log, not just self-reported metrics.
    if decoder_execution_plan != "head-layer":
        plan = _parse_execution_plan(log, decoder_execution_plan, manifest)
        if metrics.get("decoder_execution_plan") != plan:
            raise RuntimeError("run metrics execution-plan evidence differs")
        parsed_append = _parse_kv_append_backend_summary(
            log, expected_backend=kv_append_backend, execution=execution,
            manifest=manifest, execution_plan=decoder_execution_plan,
        )
        parsed_attention = _parse_attention_backend_summary(
            log, expected_backend=attention_backend, execution=execution,
            manifest=manifest, execution_plan=decoder_execution_plan,
        )
        if kv_append != parsed_append or attention != parsed_attention:
            raise RuntimeError("run metrics append/attention counters differ from the log")
        capacity = None
        if decoder_execution_plan in DECODER_LAYER_PLANS:
            capacity_mode = metrics.get("kv_capacity")
            if capacity_mode not in ("plan", "active"):
                raise RuntimeError("decoder-layer KV capacity evidence is missing")
            capacity = (active_tq4_capacity(manifest) if capacity_mode == "active"
                        else int(manifest["device_kv_interface"]["max_tokens"]))
        integrated = _parse_decoder_layer_summary(
            log, execution=execution, manifest=manifest,
            execution_plan=decoder_execution_plan, capacity=capacity,
        )
        if metrics.get("decoder_layer") != integrated:
            raise RuntimeError("run metrics decoder-layer evidence differs")
        if integrated is not None and [step["step"] for step in integrated["steps"]] != [
            f"chunk_{index:03d}" for index in range(CHUNK_COUNT)
        ]:
            raise RuntimeError("decoder-layer timing steps differ from the full PPL schedule")
    _verify_attention_algorithm_evidence(
        log,
        metrics,
        attention_backend=attention_backend,
        cpu_attention_algorithm=cpu_attention_algorithm,
        attention_shadow_reference=attention_shadow_reference,
        attention_shadow_sequences=attention_shadow_sequences,
        layers=num_layers,
        calls=expected_kv_commits,
        pid=int(execution["pid"]),
    )
    if metrics.get("device_execution") != execution:
        raise RuntimeError("run metrics device execution differs from the verified log")
    provenance = metrics.get("provenance")
    manifest_canonical_sha256 = sha256_bytes(canonical_json(manifest))
    manifest_file_sha256 = sha256_file(manifest_path)
    if (
        not isinstance(provenance, Mapping)
        or provenance.get("manifest_canonical_sha256")
        != manifest_canonical_sha256
        or provenance.get("manifest_file_sha256") != manifest_file_sha256
    ):
        raise RuntimeError("run metrics are not bound to the current manifest")
    runner_descriptor = provenance.get("runner_log")
    if (
        not isinstance(runner_descriptor, Mapping)
        or runner_descriptor.get("path") != runner_log.name
        or int(runner_descriptor.get("bytes", -1)) != runner_log.stat().st_size
        or runner_descriptor.get("sha256") != sha256_file(runner_log)
    ):
        raise RuntimeError("run metrics runner-log binding differs")
    stage_provenance = provenance.get("stage_provenance")
    if not isinstance(stage_provenance, Mapping):
        raise RuntimeError("run metrics stage provenance is missing")
    serialized_stage = (
        json.dumps(stage_provenance, indent=2, sort_keys=True) + "\n"
    ).encode()
    if (
        stage_provenance.get("source_manifest_sha256") != manifest_file_sha256
        or provenance.get("stage_provenance_sha256")
        != sha256_bytes(serialized_stage)
    ):
        raise RuntimeError("run metrics stage provenance binding differs")
    if decoder_execution_plan in DECODER_LAYER_PLANS:
        receipt = provenance.get("decoder_layer_build_receipt")
        files = stage_provenance.get("files")
        receipt_name = "kv_attention/decoder_layer/decoder_layer_receipt.json"
        if (not isinstance(receipt, Mapping) or not isinstance(files, Mapping)
                or receipt.get("path") != receipt_name
                or type(receipt.get("schema_version")) is not int or receipt["schema_version"] != 2
                or type(receipt.get("context_shard_layers")) is not int or receipt["context_shard_layers"] != 4
                or not isinstance(receipt.get("sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", receipt["sha256"]) is None
                or receipt["sha256"] != files.get(receipt_name)):
            raise RuntimeError("decoder-layer build receipt is not bound to stage provenance")
        if (decoder_execution_plan != "decoder-layer" and
                (not isinstance(receipt.get("execution_plan"), str) or
                 canonical_execution_plan(receipt["execution_plan"]) !=
                 canonical_execution_plan(decoder_execution_plan))):
            raise RuntimeError("decoder-layer build receipt execution plan differs")
        contexts = receipt.get("contexts")
        if not isinstance(contexts, list) or len(contexts) != num_layers:
            raise RuntimeError("decoder-layer context inventory differs")
        shard_bindings: dict[int, tuple[str, int]] = {}
        for layer, descriptor in enumerate(contexts):
            context_index = layer // 4
            binary = f"decoder_layers_s{context_index:03d}_r128.SM8850.bin"
            if (not isinstance(descriptor, Mapping)
                    or type(descriptor.get("layer")) is not int
                    or descriptor["layer"] != layer
                    or type(descriptor.get("context_index")) is not int
                    or descriptor["context_index"] != context_index
                    or descriptor.get("graph_name") != decoder_layer_graph_name(layer, 128, decoder_execution_plan)
                    or descriptor.get("binary") != binary
                    or type(descriptor.get("bytes")) is not int or descriptor["bytes"] <= 0
                    or not isinstance(descriptor.get("sha256"), str)
                    or re.fullmatch(r"[0-9a-f]{64}", descriptor["sha256"]) is None
                    or descriptor["sha256"] != files.get("kv_attention/decoder_layer/" + binary)):
                raise RuntimeError(f"decoder-layer context stage binding differs: layer {layer}")
            binding = (descriptor["sha256"], descriptor["bytes"])
            if shard_bindings.setdefault(context_index, binding) != binding:
                raise RuntimeError(f"decoder-layer shared context binding differs: shard {context_index}")

    metric_outputs = metrics.get("outputs")
    expected_steps = {f"chunk_{index:03d}" for index in range(CHUNK_COUNT)}
    if not isinstance(metric_outputs, Mapping) or set(metric_outputs) != expected_steps:
        raise RuntimeError("run metrics output inventory differs")
    expected_elements = CHUNK_SIZE * int(manifest["model"]["vocab_size"])
    expected_bytes = expected_elements * np.dtype("<f4").itemsize
    for step in sorted(expected_steps):
        descriptor = metric_outputs[step]
        logit_path = logits_dir / f"{step}_logits.f32"
        if (
            not isinstance(descriptor, Mapping)
            or descriptor.get("path") != logit_path.name
            or int(descriptor.get("elements", -1)) != expected_elements
            or int(descriptor.get("bytes", -1)) != expected_bytes
            or descriptor.get("finite") is not True
            or logit_path.is_symlink()
            or not logit_path.is_file()
            or logit_path.stat().st_size != expected_bytes
            or descriptor.get("sha256") != sha256_file(logit_path)
        ):
            raise RuntimeError(f"run metrics output descriptor differs: {step}")
    cache = metrics.get("cache")
    if (
        not isinstance(cache, Mapping)
        or cache.get("sequence_lengths") != [INPUT_TOKENS] * num_layers
    ):
        raise RuntimeError("run metrics final KV sequence lengths differ")
    cache_descriptor = metrics.get("cache_artifact")
    cache_path = logits_dir / f"tq_cache_{evidence_tag}.bin"
    if (
        not isinstance(cache_descriptor, Mapping)
        or cache_descriptor.get("path") != cache_path.name
        or cache_path.is_symlink()
        or not cache_path.is_file()
        or int(cache_descriptor.get("bytes", -1)) != cache_path.stat().st_size
        or cache_descriptor.get("sha256") != sha256_file(cache_path)
    ):
        raise RuntimeError("run metrics cache artifact binding differs")
    return execution, metrics


def _validate_phase4_abc_trace_contract(args: argparse.Namespace) -> str | None:
    arm = getattr(args, "phase4_abc_arm", None)
    trace_output = getattr(args, "nll_trace_output", None)
    if arm is None:
        if trace_output is not None:
            raise ValueError("--nll-trace-output requires --phase4-abc-arm")
        return None
    if trace_output is None:
        raise ValueError("Phase-4 A/B/C scoring requires --nll-trace-output")
    common = (
        getattr(args, "kv_append_backend", "cpu") == "htp"
        and getattr(args, "kv_store", "auto") == "rpcmem"
        and getattr(args, "decoder_backend", "cpu") == "cpu"
        and getattr(args, "decoder_execution_plan", "head-layer") == "head-layer"
    )
    backend = getattr(args, "attention_backend", "cpu")
    algorithm = getattr(args, "cpu_attention_algorithm", "two-pass")
    shadow_reference = getattr(args, "attention_shadow_reference", "two-pass")
    shadow_sequences = tuple(getattr(args, "attention_shadow_sequences", ()))
    expected = {
        "A": ("cpu", "two-pass", "two-pass", ()),
        "B": ("cpu", "packed-online", "two-pass", ()),
        "C": (
            "htp",
            "packed-online",
            "packed-online",
            CANONICAL_PHASE4_SHADOW_SEQUENCES,
        ),
    }[arm]
    observed = (backend, algorithm, shadow_reference, shadow_sequences)
    if not common or observed != expected:
        raise ValueError(
            f"Phase-4 arm {arm} requires htp append, rpcmem, and attention "
            f"contract {expected}; observed {observed}"
        )
    return arm


def run_score_device(args: argparse.Namespace) -> None:
    phase4_arm = _validate_phase4_abc_trace_contract(args)
    phase5_root = args.phase5_artifact_dir.expanduser().resolve()
    manifest, manifest_path = _load_manifest(phase5_root)
    input_path = (
        args.input_ids.expanduser().resolve()
        if args.input_ids is not None
        else phase5_root / "input_ids.i32"
    )
    input_ids, input_descriptor = _load_input_ids(
        input_path, expected_sha256=args.expected_token_sha256
    )
    _validate_input_binding(manifest, input_descriptor)
    vocab_size = int(manifest["model"]["vocab_size"])
    logits_dir = args.logits_dir.expanduser().resolve()
    runner_log = args.runner_log.expanduser().resolve()
    run_metrics = args.run_metrics.expanduser().resolve()
    execution, metrics = _verify_device_evidence(
        manifest,
        manifest_path=manifest_path,
        policy=args.policy,
        logits_dir=logits_dir,
        runner_log=runner_log,
        run_metrics=run_metrics,
        attention_backend=getattr(args, "attention_backend", "cpu"),
        kv_store=getattr(args, "kv_store", "auto"),
        cpu_attention_algorithm=getattr(
            args, "cpu_attention_algorithm", "two-pass"
        ),
        attention_shadow_reference=getattr(
            args, "attention_shadow_reference", "two-pass"
        ),
        attention_shadow_sequences=tuple(
            getattr(args, "attention_shadow_sequences", ())
        ),
        kv_append_backend=getattr(args, "kv_append_backend", "cpu"),
        decoder_backend=getattr(args, "decoder_backend", "cpu"),
        decoder_execution_plan=getattr(args, "decoder_execution_plan", "head-layer"),
    )
    paths = _device_logit_paths(logits_dir)
    expected_bytes = CHUNK_SIZE * vocab_size * np.dtype("<f4").itemsize
    arrays: list[torch.Tensor] = []
    descriptors: list[dict[str, object]] = []
    for index, path in enumerate(paths):
        if path.stat().st_size != expected_bytes:
            raise ValueError(f"device logit file {index} byte count differs")
        mapped = np.memmap(path, mode="r", dtype="<f4", shape=(CHUNK_SIZE, vocab_size))
        if not np.isfinite(mapped).all():
            raise ValueError(f"device logit file {index} contains NaN or Inf")
        arrays.append(torch.from_numpy(np.array(mapped, dtype=np.float32, copy=True)))
        descriptors.append(
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "shape": [CHUNK_SIZE, vocab_size],
                "scored_rows": chunk_segments()[index][1] - chunk_segments()[index][0],
            }
        )
        del mapped
    started = time.perf_counter()
    nll_trace: np.ndarray | None = None
    if phase4_arm is None:
        score = score_logit_chunks(input_ids, arrays)
    else:
        score, nll_trace = score_logit_chunks_with_nll_trace(input_ids, arrays)
    scoring_seconds = time.perf_counter() - started
    report = {
        "schema_version": 1,
        "scope": _report_scope(manifest),
        "execution_environment": "S26",
        "linear_path": f"HTP {manifest_weight_profile(manifest)}",
        "policy": args.policy,
        "kv_append_backend": getattr(args, "kv_append_backend", "cpu"),
        "decoder_backend": getattr(args, "decoder_backend", "cpu"),
        "decoder_execution_plan": _resolve_evidence_plan(
            getattr(args, "decoder_execution_plan", "head-layer"),
            kv_append_backend=getattr(args, "kv_append_backend", "cpu"),
            attention_backend=getattr(args, "attention_backend", "cpu"),
        ),
        "attention_backend": getattr(args, "attention_backend", "cpu"),
        "kv_store": getattr(args, "kv_store", "auto"),
        "cpu_attention_algorithm": getattr(
            args, "cpu_attention_algorithm", "two-pass"
        ),
        "attention_shadow_reference": getattr(
            args, "attention_shadow_reference", "two-pass"
        ),
        "attention_shadow_sequences": list(
            getattr(args, "attention_shadow_sequences", ())
        ),
        "evaluation": {
            "input_tokens": INPUT_TOKENS,
            "target_count": TARGET_COUNT,
            "chunk_size": CHUNK_SIZE,
            "chunk_count": CHUNK_COUNT,
            "scored_rows": score["scored_rows"],
            "input_ids": input_descriptor,
        },
        "result": score,
        "logits": descriptors,
        "timing": {
            "scoring_seconds": scoring_seconds,
            "device_execution_seconds": args.device_execution_seconds,
        },
        "provenance": {
            "phase5_manifest_sha256": sha256_bytes(canonical_json(manifest)),
            "phase5_manifest_file_sha256": sha256_file(manifest_path),
            "runner_log": {
                "path": str(runner_log),
                "sha256": sha256_file(runner_log),
            },
            "run_metrics": {
                "path": str(run_metrics),
                "sha256": sha256_file(run_metrics),
            },
            "verified_device_execution": execution,
            "attention_numerics": metrics.get("attention_numerics"),
            "attention_shadow": metrics.get("attention_shadow"),
            "attention_backend_summary": metrics.get("attention_backend"),
            "decoder_backend_summary": metrics.get("decoder_backend"),
            "decoder_execution_plan": metrics.get("decoder_execution_plan"),
            "decoder_layer_summary": metrics.get("decoder_layer"),
            "decoder_layer_build_receipt": metrics["provenance"].get("decoder_layer_build_receipt"),
            "device_identity": metrics.get("device"),
            "scorer_source_sha256": sha256_file(Path(__file__).resolve()),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
        },
    }
    output = args.output.expanduser().resolve()
    if nll_trace is not None:
        trace_output = args.nll_trace_output.expanduser().resolve()
        forbidden = {
            output,
            input_path,
            runner_log,
            run_metrics,
            *(path.resolve() for path in paths),
        }
        if trace_output in forbidden:
            raise ValueError("NLL trace output aliases an input or receipt path")
        for candidate in (output, trace_output):
            if candidate.is_symlink():
                raise ValueError(f"refusing to replace a symlink: {candidate}")
            if candidate.exists() and not args.force:
                raise FileExistsError(
                    f"output exists: {candidate}; pass --force to replace it"
                )
        report["phase4_abc_arm"] = phase4_arm
        report["nll_trace"] = _write_nll_trace(
            trace_output,
            nll_trace,
            input_descriptor=input_descriptor,
            scored_rows=score["scored_rows"],
            canonical_score=score,
            force=args.force,
        )
    _atomic_json(output, report, force=args.force)
    print(json.dumps(score, indent=2))
    print(f"wrote {output}", flush=True)


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--phase5-artifact-dir",
        type=Path,
        default=DEFAULT_PHASE5_ARTIFACT_DIR,
    )
    parser.add_argument("--input-ids", type=Path)
    parser.add_argument(
        "--expected-token-sha256",
        default=EXPECTED_TOKEN_IDS_SHA256,
    )
    parser.add_argument("--force", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure or score a supported Qwen3 chunk128 teacher PPL"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    host = subparsers.add_parser("host")
    _common(host)
    host.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    host.add_argument("--threads", type=int, default=8)
    host.add_argument("--weight-chunk-rows", type=int, default=128)
    host.set_defaults(func=run_host)
    device = subparsers.add_parser("score-device")
    _common(device)
    device.add_argument("--output", type=Path, required=True)
    device.add_argument("--logits-dir", type=Path, required=True)
    device.add_argument("--policy", choices=POLICIES, required=True)
    device.add_argument(
        "--kv-append-backend",
        choices=("cpu", "htp"),
        default="cpu",
        help=(
            "select and verify the exact KV append evidence; canonical Phase-4 "
            "A/B/C scoring requires htp"
        ),
    )
    device.add_argument(
        "--attention-backend",
        choices=ATTENTION_BACKENDS,
        default="cpu",
        help="select CPU or HTP attention evidence; CPU preserves legacy file tags",
    )
    device.add_argument(
        "--decoder-backend",
        choices=DECODER_BACKENDS,
        default="cpu",
        help="select and verify the CPU-reference or HTP-resident decoder evidence",
    )
    device.add_argument(
        "--decoder-execution-plan",
        choices=EXECUTION_PLANS,
        default="head-layer",
        help="verify the selected plan's exact evidence; default preserves legacy head-layer receipts",
    )
    device.add_argument(
        "--kv-store",
        choices=("auto", "file", "rpcmem"),
        default="auto",
        help="select the exact KV backing used by the measured run",
    )
    device.add_argument(
        "--cpu-attention-algorithm",
        choices=ATTENTION_ALGORITHMS,
        default="two-pass",
        help="select A=two-pass or B/C=packed-online numerical evidence",
    )
    device.add_argument(
        "--attention-shadow-reference",
        choices=ATTENTION_ALGORITHMS,
        default="two-pass",
    )
    device.add_argument(
        "--attention-shadow-sequences",
        type=_attention_shadow_sequences_arg,
        default=(),
        metavar="128,256,...",
    )
    device.add_argument(
        "--phase4-abc-arm",
        choices=PHASE4_ABC_ARMS,
        help=(
            "opt into the canonical Phase-4 A/B/C receipt contract; this "
            "requires a durable per-target NLL trace"
        ),
    )
    device.add_argument(
        "--nll-trace-output",
        type=Path,
        help="write exactly 1,023 little-endian FP32 target NLL values",
    )
    device.add_argument("--runner-log", type=Path, required=True)
    device.add_argument("--run-metrics", type=Path, required=True)
    device.add_argument("--device-execution-seconds", type=float)
    device.set_defaults(func=run_score_device)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if hasattr(args, "threads") and args.threads < 0:
        raise ValueError("threads cannot be negative")
    if hasattr(args, "weight_chunk_rows") and args.weight_chunk_rows <= 0:
        raise ValueError("weight chunk rows must be positive")
    if (
        hasattr(args, "device_execution_seconds")
        and args.device_execution_seconds is not None
        and (not math.isfinite(args.device_execution_seconds) or args.device_execution_seconds < 0)
    ):
        raise ValueError("device execution seconds must be finite and non-negative")
    args.func(args)


if __name__ == "__main__":
    main()
