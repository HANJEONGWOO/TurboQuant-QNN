#!/usr/bin/env python3
"""Compare CPU and HTP-resident decoder runs with all other backends fixed."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def _require_equal(reference: Mapping[str, Any], candidate: Mapping[str, Any],
                   field: str) -> None:
    if reference.get(field) != candidate.get(field):
        raise ValueError(f"comparison does not isolate decoder backend: {field} differs")


def _validate_common(reference: Mapping[str, Any], candidate: Mapping[str, Any],
                     manifest: Mapping[str, Any]) -> tuple[int, int, int, int]:
    for field in ("kv_mode", "kv_store", "kv_capacity", "device", "chunk_limit"):
        _require_equal(reference, candidate, field)
    if (
        reference.get("kv_store") != "rpcmem"
        or reference.get("kv_capacity") != "active"
        or reference.get("chunk_limit") != 1
        or reference.get("performance") is not False
        or candidate.get("performance") is not False
        or reference.get("ppl_eligible") is not False
        or candidate.get("ppl_eligible") is not False
    ):
        raise ValueError("Phase-5 comparison requires the bounded rpcmem canary protocol")
    for field in ("kv_append_backend", "attention_backend"):
        left = reference.get(field)
        right = candidate.get(field)
        if left != right or not isinstance(left, dict) or left.get("backend") != "htp":
            raise ValueError(f"Phase-5 comparison requires identical HTP {field}")
    left_provenance = reference.get("provenance")
    right_provenance = candidate.get("provenance")
    if not isinstance(left_provenance, dict) or not isinstance(right_provenance, dict):
        raise ValueError("comparison metrics have no provenance")
    for field in (
        "manifest_canonical_sha256",
        "manifest_file_sha256",
        "stage_provenance_sha256",
        "phase4_attention_build_receipt",
    ):
        _require_equal(left_provenance, right_provenance, field)
    decoder_receipt = right_provenance.get("phase5_decoder_build_receipt")
    left_stage = left_provenance.get("stage_provenance")
    right_stage = right_provenance.get("stage_provenance")
    if (
        not isinstance(decoder_receipt, dict)
        or not isinstance(left_stage, dict)
        or left_stage != right_stage
        or decoder_receipt.get("sha256")
        != left_stage.get("files", {}).get(
            "kv_attention/phase5_decoder_build_receipt.json"
        )
    ):
        raise ValueError("candidate Phase-5 receipt is not bound to the shared stage")
    model = manifest.get("model")
    if not isinstance(model, dict):
        raise ValueError("manifest has no model geometry")
    layers = int(model["num_hidden_layers"])
    rows = 128
    hidden = int(model["hidden_size"])
    vocab = int(model["vocab_size"])
    append = reference["kv_append_backend"]
    attention = reference["attention_backend"]
    if (
        append.get("htp_append_calls") != layers
        or append.get("cpu_append_calls") != 0
        or append.get("adapter_graph_executes") != layers * 16
        or append.get("host_fallback") is not False
        or attention.get("htp_attention_calls") != layers
        or attention.get("cpu_attention_calls") != 0
        or attention.get("adapter_graph_executes") != layers
        or attention.get("host_fallback") is not False
    ):
        raise ValueError("shared append/attention execution does not match the canary schedule")
    return layers, rows, hidden, vocab


def _validate_decoder(metrics: Mapping[str, Any], backend: str,
                      layers: int, rows: int, hidden: int) -> None:
    decoder = metrics.get("decoder_backend")
    if not isinstance(decoder, dict) or decoder.get("backend") != backend:
        raise ValueError(f"metrics do not prove decoder backend {backend}")
    if backend == "cpu":
        zero = (
            "sessions_created", "workspaces_created", "graph_executes",
            "linear_graph_executes", "persistent_mem_registrations",
            "linear_mem_registrations", "invocation_mem_registrations",
            "host_hidden_loads", "host_hidden_load_bytes",
            "host_intermediate_copies", "cpu_elementwise_fallbacks",
            "rejected_calls",
        )
        if decoder.get("hidden_allocation") != "host" or any(decoder.get(k) != 0 for k in zero):
            raise ValueError("CPU decoder control counters are not zero")
        return
    expected = {
        "sessions_created": 1,
        "workspaces_created": 1,
        "graph_executes": layers * 8 + 1,
        "linear_graph_executes": layers * 7 + 1,
        "invocation_mem_registrations": 0,
        "host_hidden_loads": 1,
        "host_hidden_load_bytes": rows * hidden * 4,
        "host_intermediate_copies": 0,
        "cpu_elementwise_fallbacks": 0,
        "rejected_calls": 0,
        "hidden_allocation": "rpcmem",
        "host_fallback": False,
    }
    mismatched = {key: (decoder.get(key), value) for key, value in expected.items()
                  if decoder.get(key) != value}
    if mismatched or int(decoder.get("persistent_mem_registrations", 0)) <= 0 or int(
        decoder.get("linear_mem_registrations", 0)
    ) <= 0:
        raise ValueError(f"HTP decoder counters differ from the canary: {mismatched}")


def compare(args: argparse.Namespace) -> int:
    reference_metrics_path = args.reference_metrics.resolve()
    candidate_metrics_path = args.candidate_metrics.resolve()
    manifest_path = args.manifest.resolve()
    reference = _load_json(reference_metrics_path)
    candidate = _load_json(candidate_metrics_path)
    manifest = _load_json(manifest_path)
    layers, rows, hidden, vocab = _validate_common(reference, candidate, manifest)
    _validate_decoder(reference, "cpu", layers, rows, hidden)
    _validate_decoder(candidate, "htp", layers, rows, hidden)
    reference_path = (args.reference_dir / "chunk_000_logits.f32").resolve()
    candidate_path = (args.candidate_dir / "chunk_000_logits.f32").resolve()
    if reference_path == candidate_path:
        raise ValueError("reference and candidate logits must be distinct files")
    expected_bytes = rows * vocab * 4
    for path, metrics in ((reference_path, reference), (candidate_path, candidate)):
        if not path.is_file() or path.stat().st_size != expected_bytes:
            raise ValueError(f"invalid logits artifact: {path}")
        recorded = metrics.get("outputs", {}).get("chunk_000", {})
        if recorded.get("bytes") != expected_bytes or recorded.get("sha256") != _sha256(path):
            raise ValueError(f"logits do not match metrics provenance: {path}")
    left = np.memmap(reference_path, dtype="<f4", mode="r", shape=(rows, vocab))
    right = np.memmap(candidate_path, dtype="<f4", mode="r", shape=(rows, vocab))
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("comparison logits contain non-finite values")
    left64 = np.asarray(left, dtype=np.float64)
    right64 = np.asarray(right, dtype=np.float64)
    delta = right64 - left64
    reference_energy = np.sum(left64 * left64, axis=1)
    candidate_energy = np.sum(right64 * right64, axis=1)
    relative_rms = np.sqrt(
        np.sum(delta * delta, axis=1) / np.maximum(reference_energy, 1e-30)
    )
    cosine = np.sum(left64 * right64, axis=1) / np.sqrt(
        np.maximum(reference_energy * candidate_energy, 1e-30)
    )
    normalized_max_abs = np.max(np.abs(delta), axis=1) / np.maximum(
        np.max(np.abs(left64), axis=1), 1e-30
    )
    argmax_equal = np.argmax(left, axis=1) == np.argmax(right, axis=1)
    result = {
        "schema_version": 1,
        "status": "PASS" if (
            float(np.max(relative_rms)) <= args.max_relative_rms
            and float(np.min(cosine)) >= args.min_cosine
            and float(np.max(normalized_max_abs)) <= args.max_normalized_absolute_error
            and float(np.mean(argmax_equal)) >= args.min_argmax_rate
        ) else "FAIL",
        "scope": "qwen3_4b_phase5_decoder_backend_canary",
        "ppl_eligible": False,
        "isolation": {
            "reference_decoder_backend": "cpu",
            "candidate_decoder_backend": "htp",
            "kv_policy": reference["kv_mode"],
            "kv_append_backend": "htp",
            "attention_backend": "htp",
            "kv_store": "rpcmem",
            "rows": rows,
            "layers": layers,
        },
        "gates": {
            "max_relative_rms": args.max_relative_rms,
            "min_cosine": args.min_cosine,
            "max_normalized_absolute_error": args.max_normalized_absolute_error,
            "min_argmax_rate": args.min_argmax_rate,
        },
        "results": {
            "worst_row_relative_rms": float(np.max(relative_rms)),
            "worst_row_relative_rms_row": int(np.argmax(relative_rms)),
            "minimum_row_cosine": float(np.min(cosine)),
            "minimum_row_cosine_row": int(np.argmin(cosine)),
            "worst_row_normalized_max_abs": float(np.max(normalized_max_abs)),
            "worst_row_normalized_max_abs_row": int(np.argmax(normalized_max_abs)),
            "raw_max_abs": float(np.max(np.abs(delta))),
            "argmax_matches": int(np.sum(argmax_equal)),
            "argmax_rows": rows,
            "argmax_rate": float(np.mean(argmax_equal)),
        },
        "evidence": {
            "manifest": {"path": str(manifest_path), "sha256": _sha256(manifest_path)},
            "reference_metrics": {"path": str(reference_metrics_path), "sha256": _sha256(reference_metrics_path)},
            "candidate_metrics": {"path": str(candidate_metrics_path), "sha256": _sha256(candidate_metrics_path)},
            "reference_logits": {"path": str(reference_path), "bytes": expected_bytes, "sha256": _sha256(reference_path)},
            "candidate_logits": {"path": str(candidate_path), "bytes": expected_bytes, "sha256": _sha256(candidate_path)},
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["results"], sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("--reference-dir", type=Path, required=True)
    value.add_argument("--candidate-dir", type=Path, required=True)
    value.add_argument("--reference-metrics", type=Path, required=True)
    value.add_argument("--candidate-metrics", type=Path, required=True)
    value.add_argument("--manifest", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--max-relative-rms", type=float, default=0.03)
    value.add_argument("--min-cosine", type=float, default=0.9995)
    value.add_argument("--max-normalized-absolute-error", type=float, default=0.04)
    value.add_argument("--min-argmax-rate", type=float, default=1.0)
    return value


if __name__ == "__main__":
    raise SystemExit(compare(parser().parse_args()))
