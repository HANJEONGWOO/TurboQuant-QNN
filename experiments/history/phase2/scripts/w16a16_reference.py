#!/usr/bin/env python3
"""Generate a host W16A16 diagnostic reference for the S26 Phase-6 run.

This command does not modify ``reference_manifest.json`` or the strict Phase-6
gate.  It creates an independent artifact that applies the retained Phase-5
W16/A16 graph encodings on the host, then compares:

1. host BF16 vs host W16A16 (linear graph quantization effect), and
2. host W16A16 vs S26, when a matching device index is available.

The emulation is QNN-metadata-matched but is not bit-exact for undocumented HTP
accumulator/requantization internals.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import shutil
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from turboquant_qnn.hf_cache import TurboQuantCache, cache_policy
from turboquant_qnn.runtime.attention import CURRENT_PACKED, CustomAttentionRouter
from turboquant_qnn.runtime.correctness import (
    PHASE6_DECODE_STEPS,
    PHASE6_MODES,
    PHASE6_POLICIES,
    case_key,
    expected_checkpoint_keys,
    file_descriptor,
    phase6_steps,
    validate_correctness_manifest,
    verify_descriptor,
)
from turboquant_qnn.runtime.full_model import (
    DEFAULT_MODEL,
    DEFAULT_MODEL_REVISION,
    DEFAULT_PREFILL_TOKENS,
    canonical_json,
    sha256_bytes,
    sha256_file,
    validate_full_model_manifest,
)
from turboquant_qnn.runtime.w16a16_emulation import (
    HOST_W16A16_SCHEMA,
    HOST_W16A16_SCOPE,
    build_host_w16a16_metrics,
    emulation_contract,
    install_w16a16_emulation,
    validate_host_w16a16_manifest,
)


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ARTIFACT_DIR = (
    ROOT / ".phase2_host_w16a16" / "qwen3-1.7b-all-w16a16-v81"
)
DEFAULT_PHASE5_ARTIFACT_DIR = (
    ROOT / ".phase2_full_model" / "qwen3-1.7b-all-w16a16-v81"
)
DEFAULT_PHASE6_ARTIFACT_DIR = (
    ROOT / ".phase2_correctness" / "qwen3-1.7b-all-w16a16-v81"
)
EMULATION_SOURCES = (
    Path(__file__).resolve(),
    ROOT / "src" / "turboquant_qnn" / "runtime" / "w16a16_emulation.py",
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


def _safe_replace_root(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing to replace a symlinked artifact directory: {path}")
    resolved = path.resolve()
    forbidden = {
        Path("/").resolve(),
        Path.home().resolve(),
        ROOT.resolve(),
        ROOT.parent.resolve(),
    }
    if resolved in forbidden or len(resolved.parts) < 4:
        raise ValueError(f"refusing to replace a broad artifact directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def _load_json(path: Path, *, label: str) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"{label} is missing or not a regular file: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return value


def _load_inputs(
    phase6_reference: Mapping[str, object], phase6_root: Path
) -> tuple[torch.Tensor, Path]:
    descriptor = phase6_reference["dataset_provenance"]["evaluation"][
        "teacher_input_ids"
    ]
    path = verify_descriptor(
        phase6_root, descriptor, label="Phase-6 BF16 teacher input"
    )
    values = np.fromfile(path, dtype="<i4")
    expected = DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS
    if values.size != expected:
        raise ValueError(f"Phase-6 teacher input requires exactly {expected} tokens")
    return torch.from_numpy(values.astype(np.int64)).reshape(1, -1), path


def _write_i32(
    path: Path, values: torch.Tensor, artifact_root: Path
) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = values.detach().to(device="cpu", dtype=torch.int32).contiguous().numpy()
    array.astype("<i4", copy=False).tofile(path)
    return file_descriptor(
        path, artifact_root, dtype="INT32_LE", shape=list(array.shape)
    )


def _write_f32(
    path: Path, values: torch.Tensor, artifact_root: Path
) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = values.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    array.astype("<f4", copy=False).tofile(path)
    return file_descriptor(
        path, artifact_root, dtype="IEEE_FLOAT32_LE", shape=list(array.shape)
    )


class _LayerCapture:
    def __init__(self, model, artifact_root: Path, case_dir: Path) -> None:
        self.artifact_root = artifact_root
        self.case_dir = case_dir
        self.step: str | None = None
        self.descriptors: dict[str, dict[str, object]] = {}
        self.handles = [
            layer.register_forward_hook(self._hook(index))
            for index, layer in enumerate(model.model.layers)
        ]

    def _hook(self, layer_index: int):
        def hook(_module, _inputs, output):
            if self.step is None:
                raise RuntimeError("decoder layer ran outside a named emulation step")
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if (
                not isinstance(hidden, torch.Tensor)
                or hidden.ndim != 3
                or hidden.shape[0] != 1
            ):
                raise RuntimeError(
                    f"unexpected decoder output for emulation layer {layer_index}"
                )
            values = hidden.reshape(-1, hidden.shape[-1])
            key = f"{self.step}/layer_{layer_index:03d}"
            if key in self.descriptors:
                raise RuntimeError(f"duplicate emulation checkpoint: {key}")
            path = (
                self.case_dir
                / f"{self.step}_layer_{layer_index:03d}_hidden.f32"
            )
            self.descriptors[key] = _write_f32(
                path, values, self.artifact_root
            )

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _run_case(
    model,
    controller,
    input_ids: torch.Tensor,
    *,
    policy: str,
    token_mode: str,
    artifact_root: Path,
) -> dict[str, object]:
    key = case_key(policy, token_mode)
    case_dir = artifact_root / "reference_w16a16" / policy / token_mode
    case_dir.mkdir(parents=True, exist_ok=False)
    capture = _LayerCapture(model, artifact_root, case_dir)
    cache = TurboQuantCache(model.config, cache_policy(policy))
    logits: dict[str, dict[str, object]] = {}
    predictions: list[int] = []
    controller.reset_stats()

    def forward(step: str, tokens: torch.Tensor) -> int:
        capture.step = step
        graph_shape = "prefill" if step == "prefill" else "decode"
        with controller.graph_shape(graph_shape):
            output = model(
                input_ids=tokens, past_key_values=cache, use_cache=True
            ).logits
        capture.step = None
        values = output.reshape(-1, output.shape[-1]).float().cpu()
        logits[step] = _write_f32(
            case_dir / f"{step}_logits.f32", values, artifact_root
        )
        prediction = int(torch.argmax(values[-1]).item())
        predictions.append(prediction)
        return prediction

    try:
        with torch.inference_mode(), CustomAttentionRouter(
            model, kv_read_contract=CURRENT_PACKED
        ):
            prediction = forward(
                "prefill", input_ids[:, :DEFAULT_PREFILL_TOKENS]
            )
            for decode in range(PHASE6_DECODE_STEPS):
                if token_mode == "teacher":
                    token = input_ids[
                        :,
                        DEFAULT_PREFILL_TOKENS
                        + decode : DEFAULT_PREFILL_TOKENS
                        + decode
                        + 1,
                    ]
                else:
                    token = torch.tensor([[prediction]], dtype=torch.int64)
                prediction = forward(f"decode_{decode:03d}", token)
    finally:
        capture.close()
    expected_sequence = DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS
    if cache.get_seq_length() != expected_sequence:
        raise RuntimeError(f"host W16A16 {key} did not retain all KV positions")
    if set(capture.descriptors) != set(expected_checkpoint_keys()):
        raise RuntimeError(f"host W16A16 {key} checkpoint coverage differs")
    prediction_descriptor = _write_i32(
        case_dir / "predicted_tokens.i32",
        torch.tensor(predictions, dtype=torch.int32),
        artifact_root,
    )
    return {
        "policy": policy,
        "token_mode": token_mode,
        "logits": logits,
        "layer_hidden": capture.descriptors,
        "predicted_tokens": prediction_descriptor,
        "cache_sequence_length": cache.get_seq_length(),
        "cache_payload_bytes": cache.payload_nbytes,
        "activation_saturation": controller.stats(),
    }


def _source_hashes() -> dict[str, str]:
    return {
        str(path.relative_to(ROOT)): sha256_file(path) for path in EMULATION_SOURCES
    }


def _load_bound_artifacts(args: argparse.Namespace):
    phase5_root = args.phase5_artifact_dir.expanduser().resolve()
    phase6_root = args.phase6_artifact_dir.expanduser().resolve()
    phase5_path = phase5_root / "manifest.json"
    phase6_path = phase6_root / "reference_manifest.json"
    phase5 = _load_json(phase5_path, label="Phase-5 manifest")
    phase6 = _load_json(phase6_path, label="Phase-6 BF16 reference manifest")
    validate_full_model_manifest(phase5)
    validate_correctness_manifest(phase6, phase5, phase6_root)
    if phase6["phase5"]["manifest_sha256"] != sha256_bytes(
        canonical_json(phase5)
    ):
        raise RuntimeError("Phase-6 BF16 reference is stale for the selected Phase 5")
    return phase5, phase5_path, phase5_root, phase6, phase6_path, phase6_root


def _optional_device_index(
    phase6_root: Path, *, include_device: bool
) -> dict[str, object] | None:
    if not include_device:
        return None
    path = phase6_root / "device_index.json"
    if not path.exists():
        print("no matching device_index.json; writing host-only diagnostics", flush=True)
        return None
    return _load_json(path, label="Phase-6 S26 device index")


def _write_metrics(
    artifact_root: Path,
    manifest: Mapping[str, object],
    phase5: Mapping[str, object],
    phase5_root: Path,
    phase6: Mapping[str, object],
    phase6_root: Path,
    *,
    include_device: bool,
) -> dict[str, object]:
    device_index = _optional_device_index(
        phase6_root, include_device=include_device
    )
    metrics = build_host_w16a16_metrics(
        manifest,
        phase5,
        phase5_root,
        phase6,
        phase6_root,
        artifact_root,
        device_index=device_index,
    )
    _atomic_json(artifact_root / "host_w16a16_metrics.json", metrics)
    return metrics


def _print_summary(metrics: Mapping[str, object]) -> None:
    for comparison, cases in metrics["comparisons"].items():
        print(comparison, flush=True)
        for policy in PHASE6_POLICIES:
            teacher = cases[case_key(policy, "teacher")]
            logits = teacher["logits"]["summary"]
            hidden = teacher["layer_hidden"]["summary"]
            argmax = teacher["argmax"]
            generated = cases[case_key(policy, "greedy")]["generated_tokens"]
            print(
                f"  {policy}: logits cosine_min={float(logits['cosine_min']):.3f} "
                f"rel_rms_max={float(logits['relative_rms_max']):.3f}; "
                f"hidden cosine_min={float(hidden['cosine_min']):.3f} "
                f"rel_rms_max={float(hidden['relative_rms_max']):.3f}; "
                f"argmax={float(argmax['agreement']):.3f}; "
                f"greedy={float(generated['agreement']):.3f}",
                flush=True,
            )


def generate(args: argparse.Namespace) -> None:
    from transformers import (
        AutoModelForCausalLM,
        __version__ as transformers_version,
    )

    requested = args.artifact_dir.expanduser()
    if requested.is_symlink():
        raise ValueError(f"refusing to replace a symlinked artifact directory: {requested}")
    artifact_root = requested.resolve()
    if artifact_root.exists():
        if not args.force:
            raise FileExistsError(
                f"host W16A16 artifact exists: {artifact_root}; pass --force"
            )
        _safe_replace_root(artifact_root)
    artifact_root.mkdir(parents=True)
    (
        phase5,
        phase5_path,
        phase5_root,
        phase6,
        phase6_path,
        phase6_root,
    ) = _load_bound_artifacts(args)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    input_ids, source_input = _load_inputs(phase6, phase6_root)
    evaluation_path = artifact_root / "evaluation" / "input_ids.i32"
    evaluation_path.parent.mkdir(parents=True)
    shutil.copy2(source_input, evaluation_path)
    evaluation_descriptor = file_descriptor(
        evaluation_path,
        artifact_root,
        dtype="INT32_LE",
        shape=[DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS],
    )

    print(
        "loading pinned Qwen3-1.7B BF16 source checkpoint",
        flush=True,
    )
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
        raise RuntimeError("host W16A16 emulation resolved another model revision")
    config = model.config.get_text_config(decoder=True)
    expected_fields = {
        "hidden_size": int(config.hidden_size),
        "intermediate_size": int(config.intermediate_size),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_attention_heads": int(config.num_attention_heads),
        "num_key_value_heads": int(config.num_key_value_heads),
        "head_dim": int(config.head_dim),
        "vocab_size": int(config.vocab_size),
    }
    for field, actual in expected_fields.items():
        if actual != int(phase5["model"][field]):
            raise RuntimeError(f"host W16A16 model {field} differs from Phase 5")

    print("installing and verifying all 197 W16A16 emulated linears", flush=True)
    controller = install_w16a16_emulation(
        model, phase5, phase5_root, chunk_rows=args.weight_chunk_rows
    )
    cases: dict[str, object] = {}
    for policy in PHASE6_POLICIES:
        for mode in PHASE6_MODES:
            print(f"host W16A16 reference {policy}/{mode}", flush=True)
            cases[case_key(policy, mode)] = _run_case(
                model,
                controller,
                input_ids,
                policy=policy,
                token_mode=mode,
                artifact_root=artifact_root,
            )

    manifest = {
        "schema_version": HOST_W16A16_SCHEMA,
        "scope": HOST_W16A16_SCOPE,
        "phase5": {
            "manifest_sha256": sha256_bytes(canonical_json(phase5)),
            "manifest_file_sha256": sha256_file(phase5_path),
            "weight_profile": "all_w16a16_per_row_v1",
        },
        "phase6_bf16_reference": {
            "manifest_sha256": sha256_bytes(canonical_json(phase6)),
            "manifest_file_sha256": sha256_file(phase6_path),
        },
        "model": phase5["model"],
        "schedule": {
            "batch_size": 1,
            "prefill_tokens": DEFAULT_PREFILL_TOKENS,
            "decode_calls": PHASE6_DECODE_STEPS,
            "teacher_tokens": DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS,
            "prediction_count": PHASE6_DECODE_STEPS + 1,
        },
        "policies": list(PHASE6_POLICIES),
        "token_modes": list(PHASE6_MODES),
        "evaluation_input": evaluation_descriptor,
        "emulation_contract": emulation_contract(),
        "reference_provenance": {
            "host_only": True,
            "device_artifacts_consumed": False,
            "source_checkpoint_dtype": "BFLOAT16",
            "model_execution_dtype": "FLOAT32_AFTER_BFLOAT16_EMBEDDING",
            "model_revision": resolved_revision,
            "torch_version": torch.__version__,
            "transformers_version": transformers_version,
            "python_version": platform.python_version(),
            "source_sha256": _source_hashes(),
        },
        "weight_verification": controller.weight_verification,
        "cases": cases,
    }
    validate_host_w16a16_manifest(
        manifest, phase5, phase5_root, phase6, phase6_root, artifact_root
    )
    _atomic_json(artifact_root / "host_w16a16_manifest.json", manifest)
    del model
    gc.collect()
    metrics = _write_metrics(
        artifact_root,
        manifest,
        phase5,
        phase5_root,
        phase6,
        phase6_root,
        include_device=args.include_device,
    )
    _print_summary(metrics)
    print(
        "host W16A16 diagnostic artifact ready; strict Phase-6 gate was not changed",
        flush=True,
    )


def verify(args: argparse.Namespace) -> None:
    artifact_root = args.artifact_dir.expanduser().resolve()
    (
        phase5,
        _phase5_path,
        phase5_root,
        phase6,
        _phase6_path,
        phase6_root,
    ) = _load_bound_artifacts(args)
    manifest_path = artifact_root / "host_w16a16_manifest.json"
    metrics_path = artifact_root / "host_w16a16_metrics.json"
    manifest = _load_json(manifest_path, label="host W16A16 manifest")
    stored_metrics = _load_json(metrics_path, label="host W16A16 metrics")
    provenance = manifest.get("reference_provenance")
    if not isinstance(provenance, Mapping) or provenance.get(
        "source_sha256"
    ) != _source_hashes():
        raise RuntimeError("host W16A16 emulator source changed; regenerate the artifact")
    validate_host_w16a16_manifest(
        manifest, phase5, phase5_root, phase6, phase6_root, artifact_root
    )
    expected_metrics = build_host_w16a16_metrics(
        manifest,
        phase5,
        phase5_root,
        phase6,
        phase6_root,
        artifact_root,
        device_index=_optional_device_index(
            phase6_root, include_device=args.include_device
        ),
    )
    if stored_metrics != expected_metrics:
        raise RuntimeError("stored host W16A16 metrics are stale")
    _print_summary(stored_metrics)
    print("host W16A16 artifact and diagnostics verified", flush=True)


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument(
        "--phase5-artifact-dir",
        type=Path,
        default=DEFAULT_PHASE5_ARTIFACT_DIR,
    )
    parser.add_argument(
        "--phase6-artifact-dir",
        type=Path,
        default=DEFAULT_PHASE6_ARTIFACT_DIR,
    )
    parser.add_argument(
        "--include-device",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also compare against a matching Phase-6 S26 device_index.json when present",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate_parser = subparsers.add_parser("generate")
    _common(generate_parser)
    generate_parser.add_argument("--threads", type=int, default=0)
    generate_parser.add_argument("--weight-chunk-rows", type=int, default=128)
    generate_parser.add_argument("--force", action="store_true")
    generate_parser.set_defaults(func=generate)
    verify_parser = subparsers.add_parser("verify")
    _common(verify_parser)
    verify_parser.set_defaults(func=verify)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if hasattr(args, "threads") and args.threads < 0:
        raise ValueError("threads cannot be negative")
    if hasattr(args, "weight_chunk_rows") and args.weight_chunk_rows <= 0:
        raise ValueError("weight chunk rows must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
