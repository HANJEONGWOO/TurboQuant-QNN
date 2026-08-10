#!/usr/bin/env python3
"""Measure and score the Phase-2 128-row PPL profiles.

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
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as functional

from turboquant_qnn.hf_cache import TurboQuantCache, cache_policy
from turboquant_qnn.phase2.attention import CURRENT_PACKED, CustomAttentionRouter
from turboquant_qnn.phase2.full_model import (
    CHUNK_PPL_CHUNKS,
    CHUNK_PPL_INPUT_TOKENS,
    CHUNK_PPL_ROWS,
    CHUNK_PPL_TARGETS,
    EXECUTION_PROFILE_CHUNK_PPL_128,
    LINEAR_NAMES,
    WEIGHT_PROFILE_ALL_FP16,
    WEIGHT_PROFILE_ALL_W16A16,
    canonical_json,
    sha256_bytes,
    sha256_file,
    validate_chunk_ppl_calibration_sources,
    validate_full_model_manifest,
    verify_device_log,
    manifest_weight_profile,
    weight_quantization_contract,
)
from turboquant_qnn.phase2.w16a16_emulation import (
    emulation_contract,
    install_w16a16_emulation,
)


ROOT = Path(__file__).resolve().parents[1]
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
EXPECTED_TOKEN_IDS_SHA256 = (
    "ae46131c472fb934ac92ae915653e701d96b69bdae8d6ac298a012dbb292b00f"
)
SOURCE_FILES = (
    Path(__file__).resolve(),
    ROOT / "src" / "turboquant_qnn" / "phase2" / "w16a16_emulation.py",
    ROOT / "src" / "turboquant_qnn" / "phase2" / "attention.py",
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
    for index, ((start, stop), values) in enumerate(zip(segments, logits, strict=True)):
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


def _require_policy_evidence_paths(
    logits_dir: Path,
    runner_log: Path,
    run_metrics: Path,
    policy: str,
) -> None:
    """Bind each score to the policy-specific files emitted by ``run-device``."""

    output_names = {f"outputs_{policy}"}
    if logits_dir.name not in output_names and not logits_dir.name.endswith(
        f"-outputs-{policy}"
    ):
        raise ValueError(
            "logits directory is not policy-bound; expected outputs_"
            f"{policy} or a *-outputs-{policy} pulled directory"
        )
    if logits_dir.is_symlink() or not logits_dir.is_dir():
        raise FileNotFoundError(f"policy-specific logits directory is invalid: {logits_dir}")

    expected_log = f"device_run.chunk_ppl_128.{policy}.log"
    expected_metrics = f"device_phase5_metrics.chunk_ppl_128.{policy}.json"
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


def _verify_device_evidence(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
    policy: str,
    logits_dir: Path,
    runner_log: Path,
    run_metrics: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    _require_policy_evidence_paths(logits_dir, runner_log, run_metrics, policy)
    log = runner_log.read_text()
    execution = verify_device_log(
        manifest,
        log,
        expected_kv_mode=policy,
        expected_output_dir=f"outputs_{policy}",
    )

    num_layers = int(manifest["model"]["num_hidden_layers"])
    expected_htp_calls = CHUNK_COUNT * (num_layers * len(LINEAR_NAMES) + 1)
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
    if metrics.get("kv_mode") != policy:
        raise RuntimeError("run metrics KV policy differs")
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
    cache_path = logits_dir / f"tq_cache_{policy}.bin"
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


def run_score_device(args: argparse.Namespace) -> None:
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
    score = score_logit_chunks(input_ids, arrays)
    scoring_seconds = time.perf_counter() - started
    report = {
        "schema_version": 1,
        "scope": _report_scope(manifest),
        "execution_environment": "S26",
        "linear_path": f"HTP {manifest_weight_profile(manifest)}",
        "policy": args.policy,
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
            "device_identity": metrics.get("device"),
            "scorer_source_sha256": sha256_file(Path(__file__).resolve()),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
        },
    }
    output = args.output.expanduser().resolve()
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
