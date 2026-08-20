#!/usr/bin/env python3
"""Generate and verify Phase-6 Qwen3-1.7B correctness references on S26.

``reference`` is host-only and consumes the pinned WikiText test split.  It
never reads a device output. ``run`` deploys the already-built Phase-5 runtime,
runs FP16/TurboQuant KV in teacher/greedy modes, and pulls every output.
``verify`` repeats all hash, shape, log, cache-read, and numeric gates without
contacting the phone.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from turboquant_qnn.hf_cache import TurboQuantCache, cache_policy
from turboquant_qnn.runtime.attention import CURRENT_PACKED, CustomAttentionRouter
from turboquant_qnn.runtime.correctness import (
    DEFAULT_THRESHOLDS,
    PHASE6_DECODE_STEPS,
    PHASE6_DEVICE_INDEX_SCHEMA,
    PHASE6_MODES,
    PHASE6_POLICIES,
    PHASE6_SCHEMA,
    PHASE6_SCOPE,
    build_correctness_metrics,
    case_key,
    expected_checkpoint_keys,
    file_descriptor,
    opaque_file_descriptor,
    phase6_kv_attention_contract,
    phase6_steps,
    validate_correctness_manifest,
    verify_descriptor,
    verify_device_case_log,
    verify_device_case_outputs,
)
from turboquant_qnn.runtime.full_model import (
    DEFAULT_DATASET,
    DEFAULT_DATASET_CONFIG,
    DEFAULT_DATASET_REVISION,
    DEFAULT_MODEL,
    DEFAULT_MODEL_REVISION,
    DEFAULT_PREFILL_TOKENS,
    EXPECTED_NUM_LAYERS,
    assert_minimal_stage,
    canonical_json,
    full_model_native_source_sha256,
    parse_remote_file_hashes,
    parse_remote_file_inventory,
    sha256_bytes,
    sha256_file,
    stage_file_hashes,
    validate_dataset_provenance,
    validate_full_model_manifest,
    validate_remote_dir,
    verify_remote_file_hashes,
)


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ARTIFACT_DIR = ROOT / ".phase2_correctness" / "qwen3-1.7b"
DEFAULT_PHASE5_ARTIFACT_DIR = ROOT / ".phase2_full_model" / "qwen3-1.7b"
DEFAULT_STAGE_DIR = Path("/mnt/d/TurboQuant-QNN/stages/tq-full-model-stage")
DEFAULT_ADB = Path("/mnt/c/adb/adb.exe")
DEFAULT_REMOTE_DIR = "/data/local/tmp/turboquant-phase2-full-model"
REFERENCE_SOURCES = (
    Path(__file__).resolve(),
    ROOT / "src" / "turboquant_qnn" / "runtime" / "correctness.py",
    ROOT / "src" / "turboquant_qnn" / "runtime" / "full_model.py",
    ROOT / "src" / "turboquant_qnn" / "runtime" / "attention.py",
    ROOT / "src" / "turboquant_qnn" / "hf_cache.py",
    ROOT / "src" / "turboquant_qnn" / "codebooks.py",
    ROOT / "src" / "turboquant_qnn" / "config.py",
    ROOT / "src" / "turboquant_qnn" / "packing.py",
    ROOT / "src" / "turboquant_qnn" / "quantizer.py",
    ROOT / "src" / "turboquant_qnn" / "rotations.py",
)


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _load_phase5(artifact_dir: Path) -> tuple[dict[str, object], Path]:
    path = artifact_dir.resolve() / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Phase-5 manifest is missing: {path}")
    manifest = json.loads(path.read_text())
    validate_full_model_manifest(manifest)
    return manifest, path


def _load_reference(
    artifact_dir: Path, phase5_manifest: Mapping[str, object], phase5_path: Path
) -> dict[str, object]:
    path = artifact_dir.resolve() / "reference_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"run reference first; missing {path}")
    manifest = json.loads(path.read_text())
    if manifest.get("phase5", {}).get("manifest_sha256") != sha256_bytes(
        canonical_json(phase5_manifest)
    ):
        raise RuntimeError("Phase-6 reference is stale for the current Phase-5 manifest")
    if manifest.get("phase5", {}).get("manifest_file_sha256") != sha256_file(phase5_path):
        raise RuntimeError("Phase-6 reference uses another Phase-5 manifest file")
    expected_sources = {
        str(path.relative_to(ROOT)): sha256_file(path) for path in REFERENCE_SOURCES
    }
    if manifest.get("reference_provenance", {}).get("source_sha256") != expected_sources:
        raise RuntimeError("Phase-6 host reference source changed; rerun reference --force")
    validate_correctness_manifest(manifest, phase5_manifest, artifact_dir)
    return manifest


def _safe_replace_root(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing to replace a symlinked artifact directory: {path}")
    resolved = path.resolve()
    forbidden = {Path("/").resolve(), Path.home().resolve(), ROOT.resolve(), ROOT.parent.resolve()}
    if resolved in forbidden or len(resolved.parts) < 4:
        raise ValueError(f"refusing to replace a broad artifact directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def _write_i32(path: Path, values: torch.Tensor, root: Path) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = values.detach().to(device="cpu", dtype=torch.int32).contiguous().numpy()
    array.astype("<i4", copy=False).tofile(path)
    return file_descriptor(path, root, dtype="INT32_LE", shape=list(array.shape))


def _write_f32(path: Path, values: torch.Tensor, root: Path) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = values.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    array.astype("<f4", copy=False).tofile(path)
    return file_descriptor(path, root, dtype="IEEE_FLOAT32_LE", shape=list(array.shape))


def _arrow_provenance(dataset) -> list[dict[str, object]]:
    records = []
    seen: set[Path] = set()
    for item in dataset.cache_files:
        path = Path(item["filename"]).resolve()
        if path in seen:
            continue
        seen.add(path)
        if not path.is_file() or path.suffix != ".arrow":
            raise ValueError(f"dataset cache is not a local Arrow file: {path}")
        records.append(
            {"filename": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )
    if not records:
        raise ValueError("dataset exposes no local Arrow cache files")
    return sorted(records, key=lambda value: str(value["filename"]))


def _dataset_sequence(dataset, tokenizer, tokens: int) -> tuple[torch.Tensor, dict[str, object]]:
    indices: list[int] = []
    passages: list[str] = []
    encoded = None
    for index in range(len(dataset)):
        text = str(dataset[index].get("text", "")).strip()
        if not text:
            continue
        indices.append(index)
        passages.append(text)
        joined = "\n".join(passages)
        encoded = tokenizer(joined, return_tensors="pt", add_special_tokens=True).input_ids
        if encoded.shape[1] >= tokens:
            break
    if encoded is None or encoded.shape != (1, encoded.shape[1]) or encoded.shape[1] < tokens:
        raise ValueError(f"pinned test split cannot supply {tokens} evaluation tokens")
    sequence = encoded[:, :tokens].to(torch.int64).contiguous()
    token_bytes = sequence.to(torch.int32).numpy().astype("<i4", copy=False).tobytes()
    return sequence, {
        "indices": indices,
        "text_sha256": sha256_bytes("\n".join(passages).encode("utf-8")),
        "token_sha256": sha256_bytes(token_bytes),
        "token_count": tokens,
    }


class _LayerCapture:
    def __init__(self, model, root: Path, case_dir: Path) -> None:
        self.root = root
        self.case_dir = case_dir
        self.step: str | None = None
        self.descriptors: dict[str, dict[str, object]] = {}
        self.handles = []
        for layer_index, layer in enumerate(model.model.layers):
            self.handles.append(layer.register_forward_hook(self._hook(layer_index)))

    def _hook(self, layer_index: int):
        def hook(_module, _inputs, output):
            if self.step is None:
                raise RuntimeError("decoder layer ran outside a named reference step")
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.shape[0] != 1:
                raise RuntimeError(f"unexpected decoder layer output for layer {layer_index}")
            values = hidden.reshape(-1, hidden.shape[-1])
            key = f"{self.step}/layer_{layer_index:03d}"
            if key in self.descriptors:
                raise RuntimeError(f"duplicate reference checkpoint: {key}")
            path = self.case_dir / f"{self.step}_layer_{layer_index:03d}_hidden.f32"
            self.descriptors[key] = _write_f32(path, values, self.root)

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _run_reference_case(
    model,
    input_ids: torch.Tensor,
    *,
    policy: str,
    token_mode: str,
    artifact_dir: Path,
) -> dict[str, object]:
    key = case_key(policy, token_mode)
    case_dir = artifact_dir / "reference" / policy / token_mode
    case_dir.mkdir(parents=True, exist_ok=False)
    capture = _LayerCapture(model, artifact_dir, case_dir)
    cache = TurboQuantCache(model.config, cache_policy(policy))
    logits: dict[str, dict[str, object]] = {}
    predictions: list[int] = []

    def forward(step: str, tokens: torch.Tensor) -> int:
        capture.step = step
        output = model(input_ids=tokens, past_key_values=cache, use_cache=True).logits
        capture.step = None
        values = output.reshape(-1, output.shape[-1]).float().cpu()
        logits[step] = _write_f32(case_dir / f"{step}_logits.f32", values, artifact_dir)
        prediction = int(torch.argmax(values[-1]).item())
        predictions.append(prediction)
        return prediction

    try:
        with torch.inference_mode(), CustomAttentionRouter(
            model, kv_read_contract=CURRENT_PACKED
        ):
            prediction = forward("prefill", input_ids[:, :DEFAULT_PREFILL_TOKENS])
            for decode in range(PHASE6_DECODE_STEPS):
                if token_mode == "teacher":
                    token = input_ids[:, DEFAULT_PREFILL_TOKENS + decode : DEFAULT_PREFILL_TOKENS + decode + 1]
                else:
                    token = torch.tensor([[prediction]], dtype=torch.int64)
                prediction = forward(f"decode_{decode:03d}", token)
    finally:
        capture.close()
    if cache.get_seq_length() != DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS:
        raise RuntimeError(f"reference {key} did not preserve all 24 KV positions")
    if set(capture.descriptors) != set(expected_checkpoint_keys()):
        raise RuntimeError(f"reference {key} did not capture all decoder layer outputs")
    predicted = torch.tensor(predictions, dtype=torch.int32)
    prediction_descriptor = _write_i32(
        case_dir / "predicted_tokens.i32", predicted, artifact_dir
    )
    return {
        "policy": policy,
        "token_mode": token_mode,
        "logits": logits,
        "layer_hidden": capture.descriptors,
        "predicted_tokens": prediction_descriptor,
        "cache_sequence_length": cache.get_seq_length(),
        "cache_payload_bytes": cache.payload_nbytes,
    }


def generate_reference(args: argparse.Namespace) -> None:
    from datasets import DownloadConfig, __version__ as datasets_version, load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

    requested_artifact = args.artifact_dir.expanduser()
    if requested_artifact.is_symlink():
        raise ValueError(f"refusing to replace a symlinked artifact directory: {requested_artifact}")
    artifact_dir = requested_artifact.resolve()
    if artifact_dir.exists():
        if not args.force:
            raise FileExistsError(f"correctness artifact exists: {artifact_dir}; pass --force")
        _safe_replace_root(artifact_dir)
    artifact_dir.mkdir(parents=True)
    phase5_manifest, phase5_path = _load_phase5(args.phase5_artifact_dir)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(
        DEFAULT_MODEL, revision=DEFAULT_MODEL_REVISION, local_files_only=True
    )
    dataset = load_dataset(
        DEFAULT_DATASET,
        DEFAULT_DATASET_CONFIG,
        revision=DEFAULT_DATASET_REVISION,
        split="test",
        download_config=DownloadConfig(local_files_only=True),
    )
    input_ids, sample = _dataset_sequence(
        dataset, tokenizer, DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS
    )
    phase5_input_relative = Path(str(phase5_manifest["evaluation"]["input_ids"]))
    if phase5_input_relative.is_absolute() or ".." in phase5_input_relative.parts:
        raise ValueError("Phase-5 evaluation input path is not artifact-relative")
    phase5_input = (args.phase5_artifact_dir.resolve() / phase5_input_relative).resolve()
    if not phase5_input.is_file() or phase5_input.is_symlink():
        raise FileNotFoundError(f"Phase-5 evaluation input is missing: {phase5_input}")
    if sha256_file(phase5_input) != phase5_manifest["evaluation"]["input_ids_sha256"]:
        raise RuntimeError("Phase-5 evaluation input SHA-256 is stale")
    phase5_ids = np.fromfile(phase5_input, dtype="<i4")
    if phase5_ids.size != 18 or not np.array_equal(
        phase5_ids, input_ids.flatten().to(torch.int32).numpy()[:18]
    ):
        raise RuntimeError(
            "Phase-6 24-token test window does not preserve the Phase-5 18-token prefix"
        )
    input_descriptor = _write_i32(
        artifact_dir / "evaluation" / "input_ids.i32", input_ids.flatten(), artifact_dir
    )
    evaluation = {
        "dataset": DEFAULT_DATASET,
        "config": DEFAULT_DATASET_CONFIG,
        "revision": DEFAULT_DATASET_REVISION,
        "split": "test",
        "arrow_files": _arrow_provenance(dataset),
        "samples": [sample],
        "teacher_input_ids": input_descriptor,
    }
    dataset_binding = {
        "calibration": phase5_manifest["calibration"],
        "evaluation": evaluation,
    }
    validate_dataset_provenance(dataset_binding)

    print("loading pinned Qwen3-1.7B BF16 host reference", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL,
        revision=DEFAULT_MODEL_REVISION,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).eval()
    model.to("cpu")
    resolved_revision = getattr(model.config, "_commit_hash", None) or DEFAULT_MODEL_REVISION
    if resolved_revision != DEFAULT_MODEL_REVISION:
        raise RuntimeError("host reference resolved another model revision")
    config = model.config.get_text_config(decoder=True)
    actual_model = {
        "hidden_size": int(config.hidden_size),
        "intermediate_size": int(config.intermediate_size),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_attention_heads": int(config.num_attention_heads),
        "num_key_value_heads": int(config.num_key_value_heads),
        "head_dim": int(config.head_dim),
        "vocab_size": int(config.vocab_size),
    }
    for field, value in actual_model.items():
        if value != int(phase5_manifest["model"][field]):
            raise RuntimeError(f"host reference model {field} differs from Phase 5")
    references = {}
    for policy in PHASE6_POLICIES:
        for token_mode in PHASE6_MODES:
            print(f"host reference {policy}/{token_mode}", flush=True)
            references[case_key(policy, token_mode)] = _run_reference_case(
                model,
                input_ids,
                policy=policy,
                token_mode=token_mode,
                artifact_dir=artifact_dir,
            )
    manifest = {
        "schema_version": PHASE6_SCHEMA,
        "scope": PHASE6_SCOPE,
        "phase5": {
            "manifest_sha256": sha256_bytes(canonical_json(phase5_manifest)),
            "manifest_file_sha256": sha256_file(phase5_path),
            "weight_quantization": phase5_manifest["weight_quantization"],
        },
        "model": phase5_manifest["model"],
        "schedule": {
            "batch_size": 1,
            "prefill_tokens": DEFAULT_PREFILL_TOKENS,
            "decode_calls": PHASE6_DECODE_STEPS,
            "teacher_tokens": DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS,
            "prediction_count": PHASE6_DECODE_STEPS + 1,
        },
        "policies": list(PHASE6_POLICIES),
        "token_modes": list(PHASE6_MODES),
        "kv_attention_contract": phase6_kv_attention_contract(),
        "thresholds": DEFAULT_THRESHOLDS.to_dict(),
        "dataset_provenance": dataset_binding,
        "reference_provenance": {
            "host_only": True,
            "device_artifacts_consumed": False,
            "model_dtype": "BFLOAT16",
            "torch_version": torch.__version__,
            "transformers_version": transformers_version,
            "datasets_version": datasets_version,
            "python_version": platform.python_version(),
            "source_sha256": {
                str(path.relative_to(ROOT)): sha256_file(path) for path in REFERENCE_SOURCES
            },
        },
        "references": references,
    }
    validate_correctness_manifest(manifest, phase5_manifest, artifact_dir)
    _atomic_json(artifact_dir / "reference_manifest.json", manifest)
    print(
        "Phase 6 host references ready: two KV policies, teacher+greedy, "
        "9 logits and 252 layer checkpoints per case",
        flush=True,
    )


def _windows_path(path: Path) -> str:
    text = str(path.resolve())
    if text.startswith("/mnt/") and len(text) > 6 and text[6] == "/":
        return text[5].upper() + ":" + text[6:]
    raise ValueError("Windows adb.exe requires local payloads under /mnt/<drive>")


def _adb(adb: Path, *arguments: str, capture: bool = False):
    return subprocess.run([str(adb), *arguments], check=True, text=True, capture_output=capture)


def _getprop(adb: Path, name: str) -> str:
    value = _adb(adb, "shell", "getprop", name, capture=True).stdout.strip()
    if not value or "\n" in value:
        raise RuntimeError(f"device property {name} is missing or ambiguous")
    return value


def _verify_s26(adb: Path) -> dict[str, str]:
    identity = {
        "product_model": _getprop(adb, "ro.product.model"),
        "soc_model": _getprop(adb, "ro.soc.model"),
    }
    if identity != {"product_model": "SM-S948N", "soc_model": "SM8850"}:
        raise RuntimeError(f"connected target is not S26 Ultra/SM8850: {identity}")
    return identity


def _verify_stage(stage_dir: Path, phase5_path: Path, remote_dir: str) -> dict[str, object]:
    stage_dir = stage_dir.resolve()
    path = stage_dir / "stage_provenance.json"
    if not path.is_file():
        raise FileNotFoundError(f"Phase-5 stage provenance is missing: {path}")
    provenance = json.loads(path.read_text())
    expected = {
        "schema_version": 1,
        "source_manifest_sha256": sha256_file(phase5_path),
        "runner_source_sha256": full_model_native_source_sha256(ROOT),
        "plan_sha256": sha256_file(stage_dir / "full_model.plan"),
        "remote_dir": remote_dir,
        "files": stage_file_hashes(stage_dir),
    }
    if provenance != expected:
        raise RuntimeError("Phase-5 stage provenance is stale; rebuild the stage after native changes")
    assert_minimal_stage(expected["files"], require_complete=True)
    lowered = "\n".join(expected["files"]).lower()
    if "reference" in lowered or "calibration" in lowered or "checkpoint" in lowered:
        raise RuntimeError("host reference/calibration payload leaked into the device stage")
    return provenance


def _remote_inventory(adb: Path, remote_dir: str) -> set[str]:
    special = _adb(
        adb,
        "shell",
        f"cd {shlex.quote(remote_dir)} && find . -mindepth 1 ! -type d ! -type f -print",
        capture=True,
    ).stdout
    if special:
        raise RuntimeError("remote stage contains a symlink or non-regular entry")
    output = _adb(
        adb,
        "shell",
        f"cd {shlex.quote(remote_dir)} && find . -type f -print0",
        capture=True,
    ).stdout
    return parse_remote_file_inventory(output)


def _remote_hashes(adb: Path, remote_dir: str, paths: set[str]) -> dict[str, str]:
    if not paths:
        return {}
    command = f"cd {shlex.quote(remote_dir)} && sha256sum " + " ".join(
        shlex.quote(f"./{path}") for path in sorted(paths)
    )
    return parse_remote_file_hashes(_adb(adb, "shell", command, capture=True).stdout)


def _push_groups(adb: Path, stage_dir: Path, remote_dir: str, paths: set[str]) -> None:
    groups: dict[str, list[str]] = {}
    for relative in sorted(paths):
        groups.setdefault(Path(relative).parent.as_posix(), []).append(relative)
    for parent, values in sorted(
        groups.items(),
        key=lambda item: max((stage_dir / value).stat().st_size for value in item[1]),
        reverse=True,
    ):
        remote_parent = remote_dir if parent == "." else f"{remote_dir}/{parent}"
        _adb(adb, "shell", f"mkdir -p {shlex.quote(remote_parent)}")
        local = [
            _windows_path(stage_dir / value) if adb.suffix.lower() == ".exe" else str(stage_dir / value)
            for value in values
        ]
        print(f"push Phase-5 stage group {parent} ({len(values)} files)", flush=True)
        _adb(adb, "push", *local, remote_parent + "/")


def _remove_remote_files(
    adb: Path, remote_dir: str, paths: set[str], *, command_limit: int = 8192
) -> None:
    """Remove an exact file set without exceeding adb.exe's command-line limit."""

    if not paths:
        return
    prefix = f"cd {shlex.quote(remote_dir)} && rm -f"
    command = prefix
    for relative in sorted(paths):
        token = shlex.quote(f"./{relative}")
        candidate = f"{command} {token}"
        if len(candidate) > command_limit and command != prefix:
            _adb(adb, "shell", command)
            command = f"{prefix} {token}"
        else:
            command = candidate
        if len(command) > command_limit:
            raise ValueError(f"remote cleanup path exceeds the command limit: {relative}")
    _adb(adb, "shell", command)


def _deploy_stage(
    adb: Path,
    stage_dir: Path,
    remote_dir: str,
    files: Mapping[str, str],
    *,
    resume: bool,
) -> None:
    quoted = shlex.quote(remote_dir)
    if not resume:
        _adb(adb, "shell", f"rm -rf {quoted} && mkdir -p {quoted}")
    else:
        probe = _adb(
            adb,
            "shell",
            f"if [ -L {quoted} ]; then printf symlink; "
            f"elif [ -e {quoted} ] && [ ! -d {quoted} ]; then printf non-directory; fi",
            capture=True,
        ).stdout
        if probe:
            raise RuntimeError("remote stage root is a symlink or non-directory")
        _adb(adb, "shell", f"mkdir -p {quoted}")
    inventory = _remote_inventory(adb, remote_dir)
    unexpected = inventory - set(files)
    if unexpected:
        _remove_remote_files(adb, remote_dir, unexpected)
        _adb(
            adb,
            "shell",
            f"cd {quoted} && find . -depth -type d -empty ! -path . -delete",
        )
        inventory = _remote_inventory(adb, remote_dir)
        if inventory - set(files):
            raise RuntimeError("unexpected remote files survived isolated-stage cleanup")
    existing = set(files) & inventory
    hashes = _remote_hashes(adb, remote_dir, existing)
    reusable = {path for path in existing if hashes.get(path) == files[path]}
    pending = set(files) - reusable
    print(f"remote runtime reuse={len(reusable)} push={len(pending)}", flush=True)
    _push_groups(adb, stage_dir, remote_dir, pending)
    command = f"cd {quoted} && sha256sum " + " ".join(
        shlex.quote(f"./{path}") for path in sorted(files)
    )
    verify_remote_file_hashes(files, _adb(adb, "shell", command, capture=True).stdout)
    if _remote_inventory(adb, remote_dir) != set(files):
        raise RuntimeError("remote runtime inventory is not exact before Phase-6 input staging")
    _adb(adb, "shell", f"chmod 0755 {quoted}/phase2_full_model")


def _push_evaluation_input(
    adb: Path,
    artifact_dir: Path,
    descriptor: Mapping[str, object],
    remote_dir: str,
    bridge_root: Path,
) -> str:
    source = verify_descriptor(
        artifact_dir, descriptor, label="Phase-6 teacher evaluation input"
    )
    remote_name = "phase6_input_ids.i32"
    bridge = bridge_root / remote_name
    bridge.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, bridge)
    if bridge.is_symlink() or sha256_file(bridge) != descriptor["sha256"]:
        raise RuntimeError("Phase-6 input bridge copy failed SHA/regular-file validation")
    local = _windows_path(bridge) if adb.suffix.lower() == ".exe" else str(bridge)
    _adb(adb, "push", local, f"{remote_dir}/{remote_name}")
    digest = _adb(
        adb,
        "shell",
        f"sha256sum {shlex.quote(remote_dir + '/' + remote_name)}",
        capture=True,
    ).stdout
    actual = next(iter(parse_remote_file_hashes(digest).values()), None)
    if actual != descriptor["sha256"]:
        raise RuntimeError("Phase-6 evaluation input changed during adb push")
    return remote_name


def _run_shell_command(
    remote_dir: str,
    *,
    policy: str,
    token_mode: str,
    input_name: str,
    output_dir: str,
    cache_path: str,
) -> str:
    root = shlex.quote(remote_dir)
    return " && ".join(
        (
            f"cd {root}",
            'export LD_LIBRARY_PATH="$PWD:/vendor/dsp/cdsp:/vendor/lib64:${LD_LIBRARY_PATH:-}"',
            'export ADSP_LIBRARY_PATH="$PWD:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"',
            f"rm -rf {shlex.quote(output_dir)}",
            f"rm -f {shlex.quote(cache_path)}",
            "./phase2_full_model "
            "--plan full_model.plan "
            f"--kv-mode {shlex.quote(policy)} "
            f"--token-mode {shlex.quote(token_mode)} "
            f"--decode-steps {PHASE6_DECODE_STEPS} "
            f"--input-ids {shlex.quote(input_name)} "
            f"--output-dir {shlex.quote(output_dir)} "
            f"--cache-path {shlex.quote(cache_path)} "
            "--dump-intermediates 1",
        )
    )


def _pull(adb: Path, remote: str, local: Path, *, directory: bool = False) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    target = _windows_path(local) if adb.suffix.lower() == ".exe" else str(local)
    source = remote + "/." if directory else remote
    _adb(adb, "pull", source, target)


def _build_device_case(
    adb: Path,
    artifact_dir: Path,
    phase5_manifest: Mapping[str, object],
    input_ids: np.ndarray,
    *,
    policy: str,
    token_mode: str,
    remote_dir: str,
    input_name: str,
    bridge_root: Path,
) -> dict[str, object]:
    stem = f"{policy}_{token_mode}"
    remote_output = f"phase6/{stem}"
    remote_cache = f"phase6/{stem}_cache.bin"
    local_case = artifact_dir / "device" / "cases" / stem
    local_output = local_case / "outputs"
    local_cache = local_case / "cache.bin"
    bridge_case = bridge_root / "device" / stem
    bridge_output = bridge_case / "outputs"
    bridge_cache = bridge_case / "cache.bin"
    local_log = artifact_dir / "device" / "logs" / f"{stem}.log"
    if local_case.is_symlink() or bridge_case.is_symlink():
        raise ValueError("refusing to replace a symlinked Phase-6 case directory")
    if local_case.exists():
        shutil.rmtree(local_case)
    if bridge_case.exists():
        shutil.rmtree(bridge_case)
    local_output.mkdir(parents=True)
    bridge_output.mkdir(parents=True)
    local_log.parent.mkdir(parents=True, exist_ok=True)
    command = _run_shell_command(
        remote_dir,
        policy=policy,
        token_mode=token_mode,
        input_name=input_name,
        output_dir=remote_output,
        cache_path=remote_cache,
    )
    print(f"S26 Phase-6 case {policy}/{token_mode}", flush=True)
    try:
        completed = _adb(adb, "shell", command, capture=True)
    except subprocess.CalledProcessError as error:
        log = (error.stdout or "") + (error.stderr or "")
        local_log.write_text(log)
        raise RuntimeError(f"S26 correctness case failed: {policy}/{token_mode}") from error
    log = completed.stdout + completed.stderr
    local_log.write_text(log)
    summary = verify_device_case_log(
        phase5_manifest,
        log,
        policy=policy,
        token_mode=token_mode,
        output_dir=remote_output,
        cache_path=remote_cache,
        teacher_decode_ids=input_ids[DEFAULT_PREFILL_TOKENS:].tolist(),
    )
    _pull(adb, f"{remote_dir}/{remote_output}", bridge_output, directory=True)
    _pull(adb, f"{remote_dir}/{remote_cache}", bridge_cache)
    bridge_outputs = verify_device_case_outputs(
        phase5_manifest,
        bridge_output,
        bridge_cache,
        policy=policy,
        log_summary=summary,
    )
    shutil.copytree(bridge_output, local_output, dirs_exist_ok=True)
    shutil.copy2(bridge_cache, local_cache)
    outputs = verify_device_case_outputs(
        phase5_manifest,
        local_output,
        local_cache,
        policy=policy,
        log_summary=summary,
    )
    bridge_hashes = {
        path.relative_to(bridge_output).as_posix(): sha256_file(path)
        for path in bridge_output.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    local_hashes = {
        path.relative_to(local_output).as_posix(): sha256_file(path)
        for path in local_output.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    if bridge_hashes != local_hashes or sha256_file(bridge_cache) != sha256_file(local_cache):
        raise RuntimeError("Phase-6 bridge-to-artifact copy changed a pulled payload")
    outputs["cache"]["descriptor"] = opaque_file_descriptor(local_cache, artifact_dir)
    return {
        "policy": policy,
        "token_mode": token_mode,
        "artifact_root": str(local_output.resolve()),
        "output_dir": remote_output,
        "cache_path": remote_cache,
        "local_cache": str(local_cache.relative_to(artifact_dir)),
        "log": file_descriptor(
            local_log,
            artifact_dir,
            dtype="UTF8",
            shape=[local_log.stat().st_size],
        ),
        "log_summary": summary,
        "outputs": outputs,
    }


def _verify_device_index(
    artifact_dir: Path,
    phase5_manifest: Mapping[str, object],
    phase5_path: Path,
    reference: Mapping[str, object],
    index: Mapping[str, object],
    stage_dir: Path,
) -> None:
    expected_keys = {
        case_key(policy, mode) for policy in PHASE6_POLICIES for mode in PHASE6_MODES
    }
    if int(index.get("schema_version", -1)) != PHASE6_DEVICE_INDEX_SCHEMA or set(
        index.get("cases", {})
    ) != expected_keys:
        raise ValueError("Phase-6 device index schema/case coverage differs")
    if index.get("device") != {"product_model": "SM-S948N", "soc_model": "SM8850"}:
        raise ValueError("stored Phase-6 device identity is not S26 Ultra/SM8850")
    stage = index.get("stage")
    if not isinstance(stage, Mapping):
        raise ValueError("device index stage provenance binding is missing")
    remote_dir = validate_remote_dir(str(stage.get("remote_dir", "")))
    provenance = _verify_stage(stage_dir, phase5_path, remote_dir)
    expected_stage = {
        "remote_dir": remote_dir,
        "stage_provenance_sha256": sha256_file(stage_dir / "stage_provenance.json"),
        "runner_source_sha256": full_model_native_source_sha256(ROOT),
        "source_manifest_file_sha256": sha256_file(phase5_path),
        "files_sha256": sha256_bytes(canonical_json(provenance["files"])),
    }
    if stage != expected_stage:
        raise RuntimeError("device index stage/runner/source provenance is stale")
    teacher = np.fromfile(
        verify_descriptor(
            artifact_dir,
            reference["dataset_provenance"]["evaluation"]["teacher_input_ids"],
            label="teacher input",
        ),
        dtype="<i4",
    )
    for key in sorted(expected_keys):
        policy, token_mode = key.split("/")
        case = index["cases"][key]
        stem = f"{policy}_{token_mode}"
        expected_output_root = (
            artifact_dir / "device" / "cases" / stem / "outputs"
        ).resolve()
        if Path(str(case.get("artifact_root", ""))).resolve() != expected_output_root:
            raise ValueError(f"device {key} artifact_root is not canonical")
        expected_cache = f"device/cases/{stem}/cache.bin"
        if case.get("local_cache") != expected_cache:
            raise ValueError(f"device {key} local_cache path is not canonical")
        expected_log = f"device/logs/{stem}.log"
        if case.get("log", {}).get("path") != expected_log:
            raise ValueError(f"device {key} log path is not canonical")
        log_path = verify_descriptor(artifact_dir, case["log"], label=f"device {key} log")
        summary = verify_device_case_log(
            phase5_manifest,
            log_path.read_text(),
            policy=policy,
            token_mode=token_mode,
            output_dir=case["output_dir"],
            cache_path=case["cache_path"],
            teacher_decode_ids=teacher[DEFAULT_PREFILL_TOKENS:].tolist(),
        )
        if summary != case["log_summary"]:
            raise RuntimeError(f"stored device log summary is stale for {key}")
        outputs = verify_device_case_outputs(
            phase5_manifest,
            Path(case["artifact_root"]),
            artifact_dir / case["local_cache"],
            policy=policy,
            log_summary=summary,
        )
        outputs["cache"]["descriptor"] = opaque_file_descriptor(
            artifact_dir / case["local_cache"], artifact_dir
        )
        if outputs != case["outputs"]:
            raise RuntimeError(f"stored device output descriptors are stale for {key}")


def _calculate_and_write_metrics(
    artifact_dir: Path,
    phase5_manifest: Mapping[str, object],
    phase5_path: Path,
    reference: Mapping[str, object],
    index: Mapping[str, object],
    stage_dir: Path,
) -> dict[str, object]:
    _verify_device_index(
        artifact_dir, phase5_manifest, phase5_path, reference, index, stage_dir
    )
    metrics = build_correctness_metrics(
        reference,
        phase5_manifest,
        index,
        reference_root=artifact_dir,
    )
    _atomic_json(artifact_dir / "phase6_metrics.json", metrics)
    return metrics


def run_device(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    phase5_manifest, phase5_path = _load_phase5(args.phase5_artifact_dir)
    reference = _load_reference(artifact_dir, phase5_manifest, phase5_path)
    remote_dir = validate_remote_dir(args.remote_dir)
    provenance = _verify_stage(args.stage_dir, phase5_path, remote_dir)
    adb = args.adb.expanduser().resolve()
    _adb(adb, "devices")
    device = _verify_s26(adb)
    device_root = artifact_dir / "device"
    index_path = artifact_dir / "device_index.json"
    if index_path.exists() and not args.force:
        raise FileExistsError(f"device result exists: {index_path}; pass --force")
    if device_root.is_symlink():
        raise ValueError("refusing to replace a symlinked device artifact directory")
    stage_dir = args.stage_dir.resolve()
    bridge_root = stage_dir.with_name(stage_dir.name + "-phase6-bridge")
    if adb.suffix.lower() == ".exe":
        _windows_path(bridge_root)
    if bridge_root.is_symlink():
        raise ValueError("refusing to replace a symlinked Phase-6 bridge")
    if bridge_root.exists():
        shutil.rmtree(bridge_root)
    bridge_root.mkdir(parents=True)
    try:
        _deploy_stage(
            adb,
            stage_dir,
            remote_dir,
            provenance["files"],
            resume=args.resume_remote,
        )
        input_descriptor = reference["dataset_provenance"]["evaluation"]["teacher_input_ids"]
        input_name = _push_evaluation_input(
            adb, artifact_dir, input_descriptor, remote_dir, bridge_root
        )
        input_ids = np.fromfile(
            verify_descriptor(artifact_dir, input_descriptor, label="teacher input"), dtype="<i4"
        )
        if args.force and device_root.exists():
            shutil.rmtree(device_root)
        cases = {}
        for policy in PHASE6_POLICIES:
            for token_mode in PHASE6_MODES:
                key = case_key(policy, token_mode)
                cases[key] = _build_device_case(
                    adb,
                    artifact_dir,
                    phase5_manifest,
                    input_ids,
                    policy=policy,
                    token_mode=token_mode,
                    remote_dir=remote_dir,
                    input_name=input_name,
                    bridge_root=bridge_root,
                )
    finally:
        if bridge_root.exists():
            shutil.rmtree(bridge_root)
    index = {
        "schema_version": PHASE6_DEVICE_INDEX_SCHEMA,
        "phase5_manifest_sha256": sha256_bytes(canonical_json(phase5_manifest)),
        "reference_manifest_sha256": sha256_bytes(canonical_json(reference)),
        "device": device,
        "stage": {
            "remote_dir": remote_dir,
            "stage_provenance_sha256": sha256_file(stage_dir / "stage_provenance.json"),
            "runner_source_sha256": full_model_native_source_sha256(ROOT),
            "source_manifest_file_sha256": sha256_file(phase5_path),
            "files_sha256": sha256_bytes(canonical_json(provenance["files"])),
        },
        "cases": cases,
    }
    _atomic_json(index_path, index)
    metrics = _calculate_and_write_metrics(
        artifact_dir, phase5_manifest, phase5_path, reference, index, stage_dir
    )
    if not metrics["passed"]:
        raise RuntimeError(
            "Phase 6 artifacts are complete but strict correctness gates failed; "
            "inspect phase6_metrics.json"
        )
    print("Phase 6 S26 end-to-end correctness passed all fixed gates", flush=True)


def verify_existing(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    phase5_manifest, phase5_path = _load_phase5(args.phase5_artifact_dir)
    reference = _load_reference(artifact_dir, phase5_manifest, phase5_path)
    index_path = artifact_dir / "device_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"run device first; missing {index_path}")
    index = json.loads(index_path.read_text())
    metrics = _calculate_and_write_metrics(
        artifact_dir,
        phase5_manifest,
        phase5_path,
        reference,
        index,
        args.stage_dir.resolve(),
    )
    if not metrics["passed"]:
        raise RuntimeError("Phase 6 strict correctness gates failed; inspect phase6_metrics.json")
    print("Phase 6 reference/device artifacts and all correctness gates verified", flush=True)


def _common(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    subparser.add_argument(
        "--phase5-artifact-dir", type=Path, default=DEFAULT_PHASE5_ARTIFACT_DIR
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    reference = subparsers.add_parser("reference")
    _common(reference)
    reference.add_argument("--threads", type=int, default=0)
    reference.add_argument("--force", action="store_true")
    reference.set_defaults(func=generate_reference)

    run = subparsers.add_parser("run")
    _common(run)
    run.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    run.add_argument("--adb", type=Path, default=DEFAULT_ADB)
    run.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    run.add_argument(
        "--resume-remote",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reuse only SHA-verified Phase-5 runtime files already on the isolated remote stage",
    )
    run.add_argument("--force", action="store_true")
    run.set_defaults(func=run_device)

    verify = subparsers.add_parser("verify")
    _common(verify)
    verify.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    verify.set_defaults(func=verify_existing)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if hasattr(args, "threads") and args.threads < 0:
        raise ValueError("threads cannot be negative")
    args.func(args)


if __name__ == "__main__":
    main()
