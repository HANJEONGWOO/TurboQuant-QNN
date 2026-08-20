#!/usr/bin/env python3
"""Build the matched Host-W16A16 versus S26 deployment qualification.

The existing ``phase6_metrics.json`` remains a BF16 model-quality diagnostic.
This command validates the immutable BF16 input/reference, Host W16A16 oracle,
S26 device index, logs, caches, and payload hashes, then writes the official
matched deployment result to ``phase6_deployment_metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from experiments.history.phase2.scripts import correctness as legacy
from experiments.history.phase2.scripts import w16a16_reference as host_oracle
from turboquant_qnn.runtime.correctness import (
    build_correctness_metrics,
    case_key,
    expected_checkpoint_keys,
    load_descriptor_array,
    phase6_steps,
    validate_correctness_manifest,
)
from turboquant_qnn.runtime.deployment_correctness import (
    build_deployment_qualification,
    host_activation_saturation_is_zero,
    validate_deployment_qualification,
)
from turboquant_qnn.runtime.full_model import (
    canonical_json,
    sha256_bytes,
    sha256_file,
)
from turboquant_qnn.runtime.w16a16_emulation import (
    build_host_w16a16_metrics,
    validate_host_w16a16_manifest,
)


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PHASE5_ARTIFACT_DIR = (
    ROOT / ".phase2_full_model" / "qwen3-1.7b-all-w16a16-v81"
)
DEFAULT_PHASE6_ARTIFACT_DIR = (
    ROOT / ".phase2_correctness" / "qwen3-1.7b-all-w16a16-v81"
)
DEFAULT_DEPLOYMENT_ORACLE_DIR = (
    ROOT / ".phase2_host_w16a16" / "qwen3-1.7b-all-w16a16-v81"
)
DEFAULT_STAGE_DIR = Path(
    "/mnt/d/TurboQuant-QNN/stages/tq-full-model-stage-all-w16a16-v81"
)
OUTPUT_NAME = "phase6_deployment_metrics.json"
QUALIFICATION_SOURCES = (
    Path(__file__).resolve(),
    ROOT / "experiments" / "history" / "phase2" / "scripts" / "correctness.py",
    ROOT / "experiments" / "history" / "phase2" / "scripts" / "w16a16_reference.py",
    ROOT / "src" / "turboquant_qnn" / "runtime" / "deployment_correctness.py",
    ROOT / "src" / "turboquant_qnn" / "runtime" / "correctness.py",
    ROOT / "src" / "turboquant_qnn" / "runtime" / "w16a16_emulation.py",
)


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _source_sha256() -> str:
    values = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in QUALIFICATION_SOURCES
    }
    return sha256_bytes(canonical_json(values))


def _load_bf16_diagnostic_reference(
    phase6_root: Path,
    phase5: dict[str, object],
    phase5_path: Path,
) -> dict[str, object]:
    """Load the immutable BF16 payload without making it the deployment gate.

    The legacy loader also requires its command source hash to remain unchanged.
    That is appropriate for reproducing the old BF16 verdict, but the matched
    deployment qualification only needs the validated input/reference artifact.
    Its exact manifest and payload hashes are bound into the new result.
    """

    path = phase6_root / "reference_manifest.json"
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Phase-6 BF16 diagnostic is missing: {path}")
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError("Phase-6 BF16 diagnostic must contain one JSON object")
    phase5_binding = manifest.get("phase5")
    if not isinstance(phase5_binding, dict):
        raise ValueError("Phase-6 BF16 diagnostic Phase-5 binding is missing")
    if phase5_binding.get("manifest_sha256") != sha256_bytes(canonical_json(phase5)):
        raise RuntimeError("Phase-6 BF16 diagnostic uses another Phase-5 manifest")
    if phase5_binding.get("manifest_file_sha256") != sha256_file(phase5_path):
        raise RuntimeError("Phase-6 BF16 diagnostic uses another Phase-5 manifest file")
    validate_correctness_manifest(manifest, phase5, phase6_root)
    return manifest


def _device_policy_effect_observed(
    device_index: dict[str, object],
) -> bool:
    """Check device-only decode outputs without consulting BF16 numerics."""

    def tensor(policy: str, kind: str, name: str) -> np.ndarray:
        key = case_key(policy, "teacher")
        case = device_index["cases"][key]
        root = Path(str(case["artifact_root"]))
        return load_descriptor_array(
            root,
            case["outputs"][kind][name],
            label=f"device policy effect {policy}/{kind}/{name}",
        )

    if any(
        not np.array_equal(
            tensor("fp16", "logits", step),
            tensor("tq4-lm-wht", "logits", step),
        )
        for step in phase6_steps()[1:]
    ):
        return True
    return any(
        not np.array_equal(
            tensor("fp16", "layer_hidden", checkpoint),
            tensor("tq4-lm-wht", "layer_hidden", checkpoint),
        )
        for checkpoint in expected_checkpoint_keys()
        if not checkpoint.startswith("prefill/")
    )


def _calculate(args: argparse.Namespace) -> dict[str, object]:
    phase5_root = args.phase5_artifact_dir.expanduser().resolve()
    phase6_root = args.phase6_artifact_dir.expanduser().resolve()
    oracle_root = args.deployment_oracle_dir.expanduser().resolve()
    phase5, phase5_path = legacy._load_phase5(phase5_root)
    bf16_reference = _load_bf16_diagnostic_reference(
        phase6_root, phase5, phase5_path
    )

    device_index_path = phase6_root / "device_index.json"
    if not device_index_path.is_file() or device_index_path.is_symlink():
        raise FileNotFoundError(f"Phase-6 device index is missing: {device_index_path}")
    device_index = json.loads(device_index_path.read_text())
    if not isinstance(device_index, dict):
        raise ValueError("Phase-6 device index must contain one JSON object")
    legacy._verify_device_index(
        phase6_root,
        phase5,
        phase5_path,
        bf16_reference,
        device_index,
        args.stage_dir.expanduser().resolve(),
    )
    bf16_metrics = build_correctness_metrics(
        bf16_reference,
        phase5,
        device_index,
        reference_root=phase6_root,
    )

    oracle_manifest_path = oracle_root / "host_w16a16_manifest.json"
    if not oracle_manifest_path.is_file() or oracle_manifest_path.is_symlink():
        raise FileNotFoundError(
            f"Host W16A16 deployment oracle is missing: {oracle_manifest_path}"
        )
    oracle_manifest = json.loads(oracle_manifest_path.read_text())
    if not isinstance(oracle_manifest, dict):
        raise ValueError("Host W16A16 deployment oracle must contain one JSON object")
    provenance = oracle_manifest.get("reference_provenance")
    if (
        not isinstance(provenance, dict)
        or provenance.get("source_sha256") != host_oracle._source_hashes()
    ):
        raise RuntimeError(
            "Host W16A16 deployment oracle source changed; regenerate the artifact"
        )
    validate_host_w16a16_manifest(
        oracle_manifest,
        phase5,
        phase5_root,
        bf16_reference,
        phase6_root,
        oracle_root,
    )
    host_metrics = build_host_w16a16_metrics(
        oracle_manifest,
        phase5,
        phase5_root,
        bf16_reference,
        phase6_root,
        oracle_root,
        device_index=device_index,
    )
    bindings = {
        "phase5_manifest_sha256": sha256_bytes(canonical_json(phase5)),
        "bf16_reference_manifest_sha256": sha256_bytes(
            canonical_json(bf16_reference)
        ),
        "deployment_oracle_manifest_sha256": sha256_bytes(
            canonical_json(oracle_manifest)
        ),
        "device_index_sha256": sha256_bytes(canonical_json(device_index)),
        "evaluator_source_sha256": _source_sha256(),
    }
    qualification = build_deployment_qualification(
        host_metrics,
        bf16_metrics,
        bindings=bindings,
        host_saturation_zero=host_activation_saturation_is_zero(oracle_manifest),
        device_structure_validated=True,
        device_policy_effect_observed=_device_policy_effect_observed(device_index),
    )
    return qualification


def _report(args: argparse.Namespace, qualification: dict[str, object]) -> None:
    output = args.phase6_artifact_dir.expanduser().resolve() / OUTPUT_NAME
    print(
        "Phase 6 deployment compatibility "
        f"{'PASSED' if qualification['passed'] else 'FAILED'}: {output}",
        flush=True,
    )
    if not qualification["passed"]:
        raise RuntimeError(
            "Host-W16A16 matched deployment correctness gates failed; "
            f"inspect {output}"
        )


def evaluate(args: argparse.Namespace) -> None:
    qualification = _calculate(args)
    phase6_root = args.phase6_artifact_dir.expanduser().resolve()
    output = phase6_root / OUTPUT_NAME
    _atomic_json(output, qualification)
    _report(args, qualification)


def verify(args: argparse.Namespace) -> None:
    expected = _calculate(args)
    output = args.phase6_artifact_dir.expanduser().resolve() / OUTPUT_NAME
    if not output.is_file() or output.is_symlink():
        raise FileNotFoundError(f"Phase-6 deployment metrics are missing: {output}")
    stored = json.loads(output.read_text())
    if not isinstance(stored, dict):
        raise ValueError("Phase-6 deployment metrics must contain one JSON object")
    validate_deployment_qualification(
        stored,
        expected_bindings=expected["bindings"],
    )
    if stored != expected:
        raise RuntimeError("stored Phase-6 deployment metrics are stale")
    _report(args, stored)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, function in (("evaluate", evaluate), ("verify", verify)):
        command = subparsers.add_parser(name)
        command.add_argument(
            "--phase5-artifact-dir",
            type=Path,
            default=DEFAULT_PHASE5_ARTIFACT_DIR,
        )
        command.add_argument(
            "--phase6-artifact-dir",
            type=Path,
            default=DEFAULT_PHASE6_ARTIFACT_DIR,
        )
        command.add_argument(
            "--deployment-oracle-dir",
            type=Path,
            default=DEFAULT_DEPLOYMENT_ORACLE_DIR,
        )
        command.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
        command.set_defaults(func=function)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
