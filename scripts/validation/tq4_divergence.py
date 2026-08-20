#!/usr/bin/env python3
"""Locate the first propagated CPU/HTP attention divergence for TQ4.

This is a diagnostic, not a correctness gate.  It binds the compared tensor
dumps and CURRENT_PACKED cache snapshots to their runner metrics, then maps the
first exact float-bit and cache-byte differences back to model/cache geometry.

The evidence produced by the normal full-model runner does not contain the
pre-quantization rotated scalar presented to the Lloyd-Max search.  Therefore
this tool may report that an adjacent packed index change is *consistent with*
codebook-boundary amplification, but it deliberately cannot call that mechanism
proven from cache snapshots alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Iterator

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_path(directory: Path, descriptor: dict[str, object]) -> Path:
    relative = descriptor.get("path")
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("artifact descriptor path must be a non-empty relative path")
    path = directory / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    expected_bytes = descriptor.get("bytes")
    expected_sha = descriptor.get("sha256")
    if path.stat().st_size != expected_bytes or sha256(path) != expected_sha:
        raise ValueError(f"artifact does not match its metrics descriptor: {path}")
    return path


def _validate_run_pair(
    reference_dir: Path,
    candidate_dir: Path,
    reference_metrics_path: Path,
    candidate_metrics_path: Path,
    manifest_path: Path,
) -> tuple[dict[str, object], dict[str, object], dict[str, object], Path, Path]:
    manifest = json.loads(manifest_path.read_text())
    reference = json.loads(reference_metrics_path.read_text())
    candidate = json.loads(candidate_metrics_path.read_text())
    if (
        reference.get("kv_mode") != "tq4-lm-wht"
        or candidate.get("kv_mode") != "tq4-lm-wht"
        or reference.get("kv_store") != "rpcmem"
        or candidate.get("kv_store") != "rpcmem"
        or reference.get("dump_intermediates") is not True
        or candidate.get("dump_intermediates") is not True
        or reference.get("attention_backend", {}).get("backend") != "cpu"
        or candidate.get("attention_backend", {}).get("backend") != "htp"
        or reference.get("kv_append_backend", {}).get("backend")
        != candidate.get("kv_append_backend", {}).get("backend")
        or reference.get("device") != candidate.get("device")
        or reference.get("provenance", {}).get("manifest_canonical_sha256")
        != candidate.get("provenance", {}).get("manifest_canonical_sha256")
        or reference.get("provenance", {}).get("stage_provenance_sha256")
        != candidate.get("provenance", {}).get("stage_provenance_sha256")
        or reference.get("provenance", {}).get("manifest_file_sha256")
        != sha256(manifest_path)
        or candidate.get("provenance", {}).get("manifest_file_sha256")
        != sha256(manifest_path)
    ):
        raise ValueError(
            "diagnostic inputs do not isolate CPU vs HTP attention for the same "
            "TQ4/rpcmem/append/device/staged artifact"
        )
    if reference.get("cache") != candidate.get("cache"):
        raise ValueError("reference/candidate CURRENT_PACKED geometry differs")
    cache = reference.get("cache")
    if not isinstance(cache, dict) or cache.get("magic") != "TQKVDV2":
        raise ValueError("metrics do not describe a TQKVDV2 CURRENT_PACKED cache")
    reference_cache = _artifact_path(reference_dir, reference["cache_artifact"])
    candidate_cache = _artifact_path(candidate_dir, candidate["cache_artifact"])
    return manifest, reference, candidate, reference_cache, candidate_cache


def _steps(manifest: dict[str, object]) -> list[tuple[str, int]]:
    schedule = manifest["schedule"]
    if "prefill_tokens" not in schedule or "decode_steps" not in schedule:
        raise ValueError("first-divergence diagnostic requires a prefill/decode smoke run")
    result = [("prefill", int(schedule["prefill_tokens"]))]
    result.extend((f"decode_{index:03d}", 1) for index in range(int(schedule["decode_steps"])))
    return result


def _expected_tensors(
    manifest: dict[str, object],
) -> Iterator[tuple[str, str, int | None, str, int, int]]:
    model = manifest["model"]
    layers = int(model["num_hidden_layers"])
    hidden = int(model["hidden_size"])
    vocab = int(model["vocab_size"])
    # This order mirrors the runner: attention context, completed layer hidden,
    # then final logits for each prefill/decode step.
    for step, rows in _steps(manifest):
        for layer in range(layers):
            yield (
                f"{step}_layer_{layer:03d}_attention_context.f32",
                step,
                layer,
                "attention_context",
                rows,
                hidden,
            )
            yield (
                f"{step}_layer_{layer:03d}_hidden.f32",
                step,
                layer,
                "hidden",
                rows,
                hidden,
            )
        yield (f"{step}_logits.f32", step, None, "logits", rows, vocab)


def _descriptor_for_tensor(metrics: dict[str, object], name: str) -> dict[str, object]:
    if name.endswith("_logits.f32"):
        step = name.removesuffix("_logits.f32")
        descriptor = metrics.get("outputs", {}).get(step)
    else:
        descriptor = metrics.get("intermediate_artifacts", {}).get(name)
    if not isinstance(descriptor, dict) or descriptor.get("path", name) != name:
        raise ValueError(f"metrics do not bind expected tensor {name}")
    return {**descriptor, "path": name}


def _float_value(value: np.float32) -> dict[str, object]:
    bits = int(np.asarray([value], dtype=np.float32).view(np.uint32)[0])
    return {"value": float(value), "bits_hex": f"0x{bits:08x}"}


def _tensor_first_divergence(
    reference_dir: Path,
    candidate_dir: Path,
    reference_metrics: dict[str, object],
    candidate_metrics: dict[str, object],
    manifest: dict[str, object],
) -> tuple[
    dict[str, object] | None, dict[str, dict[str, object]], dict[str, object]
]:
    model = manifest["model"]
    query_heads = int(model["num_attention_heads"])
    head_dim = int(model["head_dim"])
    first: dict[str, object] | None = None
    first_by_kind: dict[str, dict[str, object]] = {}
    layer0: dict[str, object] = {"steps": {}}
    for name, step, layer, kind, rows, width in _expected_tensors(manifest):
        reference_path = _artifact_path(
            reference_dir, _descriptor_for_tensor(reference_metrics, name)
        )
        candidate_path = _artifact_path(
            candidate_dir, _descriptor_for_tensor(candidate_metrics, name)
        )
        expected_elements = rows * width
        if reference_path.stat().st_size != expected_elements * 4:
            raise ValueError(f"unexpected tensor shape/size for {name}")
        reference = np.fromfile(reference_path, dtype=np.float32)
        candidate = np.fromfile(candidate_path, dtype=np.float32)
        if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
            raise ValueError(f"non-finite tensor evidence: {name}")
        exact_mask = reference.view(np.uint32) == candidate.view(np.uint32)
        if layer == 0:
            step_record = layer0["steps"].setdefault(step, {})
            step_record[kind] = {
                "byte_exact": bool(np.all(exact_mask)),
                "exact_rows": [
                    bool(np.all(exact_mask.reshape(rows, width)[row]))
                    for row in range(rows)
                ],
            }
        if bool(np.all(exact_mask)) or kind in first_by_kind:
            continue
        flat = int(np.flatnonzero(~exact_mask)[0])
        row = flat // width
        channel = flat % width
        divergence = {
            "tensor": name,
            "step": step,
            "layer": layer,
            "kind": kind,
            "flat_index": flat,
            "row": row,
            "channel": channel,
            "reference": _float_value(reference[flat]),
            "candidate": _float_value(candidate[flat]),
            "absolute_difference": float(abs(candidate[flat] - reference[flat])),
            "differing_elements": int(np.count_nonzero(~exact_mask)),
            "elements": int(reference.size),
        }
        if kind == "attention_context":
            if width != query_heads * head_dim:
                raise ValueError("attention context width does not match head geometry")
            divergence["query_head"] = channel // head_dim
            divergence["head_channel"] = channel % head_dim
        first_by_kind[kind] = divergence
        if first is None:
            first = divergence
    layer0["all_tensor_dumps_byte_exact"] = all(
        item["byte_exact"]
        for step in layer0["steps"].values()
        for item in step.values()
    )
    return first, first_by_kind, layer0


def _planes(cache: dict[str, object]) -> list[dict[str, object]]:
    return [
        {
            "name": "packed_k",
            "kind": "indices",
            "offset": int(cache["key_indices_offset"]),
            "end": int(cache["key_norms_offset"]),
            "layer_stride": int(cache["index_layer_stride"]),
            "head_stride": int(cache["index_head_stride"]),
            "token_bytes": int(cache["packed_width"]),
        },
        {
            "name": "k_metadata",
            "kind": "fp16_norm",
            "offset": int(cache["key_norms_offset"]),
            "end": int(cache["value_indices_offset"]),
            "layer_stride": int(cache["norm_layer_stride"]),
            "head_stride": int(cache["norm_head_stride"]),
            "token_bytes": 2,
        },
        {
            "name": "packed_v",
            "kind": "indices",
            "offset": int(cache["value_indices_offset"]),
            "end": int(cache["value_norms_offset"]),
            "layer_stride": int(cache["index_layer_stride"]),
            "head_stride": int(cache["index_head_stride"]),
            "token_bytes": int(cache["packed_width"]),
        },
        {
            "name": "v_metadata",
            "kind": "fp16_norm",
            "offset": int(cache["value_norms_offset"]),
            "end": int(cache["total_bytes"]),
            "layer_stride": int(cache["norm_layer_stride"]),
            "head_stride": int(cache["norm_head_stride"]),
            "token_bytes": 2,
        },
    ]


def _map_byte(
    plane: dict[str, object],
    absolute_offset: int,
    reference: np.ndarray,
    candidate: np.ndarray,
) -> dict[str, object]:
    relative = absolute_offset - int(plane["offset"])
    layer_stride = int(plane["layer_stride"])
    head_stride = int(plane["head_stride"])
    token_bytes = int(plane["token_bytes"])
    layer = relative // layer_stride
    relative %= layer_stride
    head = relative // head_stride
    relative %= head_stride
    token = relative // token_bytes
    byte_in_token = relative % token_bytes
    reference_byte = int(reference[absolute_offset])
    candidate_byte = int(candidate[absolute_offset])
    result: dict[str, object] = {
        "absolute_byte_offset": absolute_offset,
        "plane": plane["name"],
        "layer": layer,
        "head": head,
        "token": token,
        "byte_within_token": byte_in_token,
        "reference_byte_hex": f"0x{reference_byte:02x}",
        "candidate_byte_hex": f"0x{candidate_byte:02x}",
    }
    if plane["kind"] == "indices":
        changed = []
        for nibble, label in ((0, "low"), (1, "high")):
            reference_index = (reference_byte >> (4 * nibble)) & 0xF
            candidate_index = (candidate_byte >> (4 * nibble)) & 0xF
            if reference_index != candidate_index:
                changed.append(
                    {
                        "nibble": label,
                        "channel": byte_in_token * 2 + nibble,
                        "reference_index": reference_index,
                        "candidate_index": candidate_index,
                    }
                )
        result["changed_nibbles"] = changed
    else:
        token_offset = absolute_offset - byte_in_token
        reference_bits = int.from_bytes(
            reference[token_offset : token_offset + 2].tobytes(), "little"
        )
        candidate_bits = int.from_bytes(
            candidate[token_offset : token_offset + 2].tobytes(), "little"
        )
        result["reference_norm_fp16"] = float(
            np.asarray([reference_bits], dtype=np.uint16).view(np.float16)[0]
        )
        result["candidate_norm_fp16"] = float(
            np.asarray([candidate_bits], dtype=np.uint16).view(np.float16)[0]
        )
        result["reference_norm_bits_hex"] = f"0x{reference_bits:04x}"
        result["candidate_norm_bits_hex"] = f"0x{candidate_bits:04x}"
    return result


def _load_codebook_boundary(
    manifest_path: Path,
    reference_metrics: dict[str, object],
    candidate_metrics: dict[str, object],
    difference: dict[str, object],
) -> dict[str, object] | None:
    reference_index = int(difference["reference_index"])
    candidate_index = int(difference["candidate_index"])
    low = min(reference_index, candidate_index)
    high = max(reference_index, candidate_index)
    if high != low + 1:
        return None
    layer = int(difference["layer"])
    relative = f"static/layers/{layer:03d}/codebook.f32"
    path = manifest_path.parent / relative
    if not path.is_file() or path.stat().st_size != 16 * 4:
        return None
    actual_sha = sha256(path)
    for metrics in (reference_metrics, candidate_metrics):
        expected = (
            metrics.get("provenance", {})
            .get("stage_provenance", {})
            .get("files", {})
            .get(relative)
        )
        if expected != actual_sha:
            raise ValueError(f"codebook does not match stage provenance: {path}")
    values = np.fromfile(path, dtype=np.float32)
    return {
        "path": str(path),
        "sha256": actual_sha,
        "lower_index": low,
        "upper_index": high,
        "lower_level": float(values[low]),
        "upper_level": float(values[high]),
        "decision_boundary": float(
            (np.float32(values[low]) + np.float32(values[high])) * np.float32(0.5)
        ),
        "prequantized_rotated_scalar_available": False,
        "distance_of_reference_input_to_boundary": None,
        "distance_of_candidate_input_to_boundary": None,
    }


def _cache_divergence(
    reference_path: Path,
    candidate_path: Path,
    cache: dict[str, object],
    manifest_path: Path,
    reference_metrics: dict[str, object],
    candidate_metrics: dict[str, object],
) -> dict[str, object]:
    reference = np.fromfile(reference_path, dtype=np.uint8)
    candidate = np.fromfile(candidate_path, dtype=np.uint8)
    total_bytes = int(cache["total_bytes"])
    if reference.size != total_bytes or candidate.size != total_bytes:
        raise ValueError("cache snapshots do not match declared total_bytes")
    header_format = "<8s16I11Q32s64s"
    header_bytes = struct.calcsize(header_format)
    if header_bytes != 256 or int(cache["header_bytes"]) != header_bytes:
        raise ValueError("unexpected CURRENT_PACKED header size")
    header_names = (
        "version",
        "header_bytes",
        "alignment",
        "flags",
        "batch_size",
        "num_layers",
        "num_kv_heads",
        "head_dim",
        "max_tokens",
        "packed_width",
        "projection_dtype",
        "norm_dtype",
        "index_bits",
        "projection_layout",
        "cache_layout",
        "reserved0",
        "layer_state_offset",
        "key_indices_offset",
        "key_norms_offset",
        "value_indices_offset",
        "value_norms_offset",
        "index_head_stride",
        "index_layer_stride",
        "norm_head_stride",
        "norm_layer_stride",
        "total_bytes",
        "generation",
    )

    def parse_header(data: np.ndarray) -> dict[str, object]:
        unpacked = struct.unpack(header_format, data[:header_bytes].tobytes())
        result: dict[str, object] = {
            "magic": unpacked[0].rstrip(b"\0").decode("ascii", errors="strict"),
            **dict(zip(header_names, unpacked[1:28], strict=True)),
            "abi_id": unpacked[28].hex(),
        }
        return result

    reference_header = parse_header(reference)
    candidate_header = parse_header(candidate)
    if reference_header != candidate_header:
        raise ValueError("reference/candidate raw CURRENT_PACKED headers differ")
    metric_header_mapping = {
        "magic": "magic",
        "version": "version",
        "header_bytes": "header_bytes",
        "alignment": "alignment",
        "flags": "flags",
        "batch_size": "batch_size",
        "num_layers": "num_layers",
        "num_kv_heads": "num_kv_heads",
        "head_dim": "head_dim",
        "max_tokens": "max_tokens",
        "packed_width": "packed_width",
        "projection_dtype": "projection_dtype",
        "norm_dtype": "norm_dtype",
        "index_bits": "index_bits",
        "projection_layout": "projection_layout",
        "cache_layout": "cache_layout",
        "layer_state_offset": "layer_state_offset",
        "key_indices_offset": "key_indices_offset",
        "key_norms_offset": "key_norms_offset",
        "value_indices_offset": "value_indices_offset",
        "value_norms_offset": "value_norms_offset",
        "index_head_stride": "index_head_stride",
        "index_layer_stride": "index_layer_stride",
        "norm_head_stride": "norm_head_stride",
        "norm_layer_stride": "norm_layer_stride",
        "total_bytes": "total_bytes",
        "generation": "header_generation",
        "abi_id": "abi_id",
    }
    for header_key, metric_key in metric_header_mapping.items():
        if reference_header[header_key] != cache.get(metric_key):
            raise ValueError(
                f"raw CURRENT_PACKED header field {header_key} does not match metrics"
            )
    layer_states = []
    state_offset = int(reference_header["layer_state_offset"])
    for layer in range(int(reference_header["num_layers"])):
        committed, reserved, generation = struct.unpack_from(
            "<IIQ", reference, state_offset + layer * 64
        )
        layer_states.append(
            {"committed_tokens": committed, "generation": generation, "reserved": reserved}
        )
    if [item["committed_tokens"] for item in layer_states] != cache.get(
        "sequence_lengths"
    ) or [item["generation"] for item in layer_states] != cache.get(
        "layer_generations"
    ):
        raise ValueError("raw CURRENT_PACKED layer states do not match metrics")
    different = reference != candidate
    planes = _planes(cache)
    first_physical: dict[str, object] | None = None
    if np.any(different):
        offset = int(np.flatnonzero(different)[0])
        containing = next(
            (
                plane
                for plane in planes
                if int(plane["offset"]) <= offset < int(plane["end"])
            ),
            None,
        )
        first_physical = (
            _map_byte(containing, offset, reference, candidate)
            if containing is not None
            else {
                "absolute_byte_offset": offset,
                "plane": "header_or_layer_state",
                "reference_byte_hex": f"0x{int(reference[offset]):02x}",
                "candidate_byte_hex": f"0x{int(candidate[offset]):02x}",
            }
        )

    plane_results: dict[str, object] = {}
    for plane in planes:
        start, end = int(plane["offset"]), int(plane["end"])
        offsets = np.flatnonzero(different[start:end])
        plane_results[str(plane["name"])] = {
            "differing_bytes": int(offsets.size),
            "first_physical_difference": (
                _map_byte(plane, start + int(offsets[0]), reference, candidate)
                if offsets.size
                else None
            ),
        }

    layers = int(cache["num_layers"])
    heads = int(cache["num_kv_heads"])
    tokens = int(cache["max_tokens"])
    packed_planes = [planes[0], planes[2]]
    first_packed: dict[str, object] | None = None
    # Explicit logical ordering: layer, token, K before V, head, channel.
    for layer in range(layers):
        if first_packed is not None:
            break
        for token in range(tokens):
            if first_packed is not None:
                break
            for plane in packed_planes:
                if first_packed is not None:
                    break
                for head in range(heads):
                    base = (
                        int(plane["offset"])
                        + layer * int(plane["layer_stride"])
                        + head * int(plane["head_stride"])
                        + token * int(plane["token_bytes"])
                    )
                    byte_offsets = np.flatnonzero(
                        reference[base : base + int(plane["token_bytes"])]
                        != candidate[base : base + int(plane["token_bytes"])]
                    )
                    if not byte_offsets.size:
                        continue
                    mapped = _map_byte(
                        plane, base + int(byte_offsets[0]), reference, candidate
                    )
                    first_packed = {**mapped, **mapped["changed_nibbles"][0]}
                    del first_packed["changed_nibbles"]
                    break

    earliest_layer_token: dict[str, object] | None = None
    changed_locations: list[dict[str, object]] = []
    for layer in range(layers):
        if earliest_layer_token is not None:
            break
        for token in range(tokens):
            locations = []
            for plane in planes:
                for head in range(heads):
                    base = (
                        int(plane["offset"])
                        + layer * int(plane["layer_stride"])
                        + head * int(plane["head_stride"])
                        + token * int(plane["token_bytes"])
                    )
                    offsets = np.flatnonzero(
                        reference[base : base + int(plane["token_bytes"])]
                        != candidate[base : base + int(plane["token_bytes"])]
                    )
                    for offset in offsets:
                        locations.append(
                            _map_byte(plane, base + int(offset), reference, candidate)
                        )
            if locations:
                earliest_layer_token = {"layer": layer, "token": token}
                changed_locations = locations
                break

    key_offset = int(cache["key_indices_offset"])
    layer0_exact = all(
        not np.any(
            different[
                int(plane["offset"]) : int(plane["offset"])
                + int(plane["layer_stride"])
            ]
        )
        for plane in planes
    )
    result = {
        "cache_byte_exact": bool(not np.any(different)),
        "differing_bytes": int(np.count_nonzero(different)),
        "header_and_layer_state_byte_exact": bool(not np.any(different[:key_offset])),
        "raw_header": reference_header,
        "raw_layer_states": layer_states,
        "layer0_all_planes_byte_exact": layer0_exact,
        "first_physical_difference": first_physical,
        "per_plane": plane_results,
        "earliest_changed_layer_token": earliest_layer_token,
        "earliest_changed_layer_token_locations": changed_locations,
        "first_packed_index_difference": first_packed,
        "first_packed_index_logical_order": [
            "layer",
            "token",
            "packed_k_before_packed_v",
            "head",
            "channel",
        ],
    }
    if first_packed is not None:
        result["first_packed_index_codebook_boundary"] = _load_codebook_boundary(
            manifest_path,
            reference_metrics,
            candidate_metrics,
            first_packed,
        )
    return result


def analyze(args: argparse.Namespace) -> None:
    reference_dir = args.reference_dir.resolve()
    candidate_dir = args.candidate_dir.resolve()
    manifest_path = args.manifest.resolve()
    reference_metrics_path = args.reference_metrics.resolve()
    candidate_metrics_path = args.candidate_metrics.resolve()
    manifest, reference_metrics, candidate_metrics, reference_cache, candidate_cache = (
        _validate_run_pair(
            reference_dir,
            candidate_dir,
            reference_metrics_path,
            candidate_metrics_path,
            manifest_path,
        )
    )
    tensor_first, tensor_first_by_kind, layer0_tensors = _tensor_first_divergence(
        reference_dir,
        candidate_dir,
        reference_metrics,
        candidate_metrics,
        manifest,
    )
    cache_result = _cache_divergence(
        reference_cache,
        candidate_cache,
        reference_metrics["cache"],
        manifest_path,
        reference_metrics,
        candidate_metrics,
    )
    first_packed = cache_result["first_packed_index_difference"]
    mechanism = {
        "direct_prequantized_rotated_input_evidence": False,
        "codebook_boundary_crossing_proven": False,
        "classification": (
            "consistent_with_codebook_boundary_amplification_not_proven"
            if tensor_first is not None
            and cache_result["layer0_all_planes_byte_exact"]
            and first_packed is not None
            and abs(
                int(first_packed["candidate_index"])
                - int(first_packed["reference_index"])
            )
            == 1
            else "divergence_mapped_mechanism_unresolved"
        ),
        "reason": (
            "The first HTP/CPU float-bit difference precedes an adjacent TQ4 "
            "index change in the next layer, while layer-0 CURRENT_PACKED bytes "
            "remain exact. The dumped evidence does not include the rotated "
            "pre-quantization scalar, so its distance to the Lloyd-Max boundary "
            "cannot be measured and boundary crossing is not proven."
        ),
    }
    report = {
        "schema_version": 1,
        "analysis": "tq4_same_policy_cpu_vs_htp_first_divergence",
        "model": {
            "id": manifest["model"]["id"],
            "revision": manifest["model"]["revision"],
            "layers": int(manifest["model"]["num_hidden_layers"]),
            "query_heads": int(manifest["model"]["num_attention_heads"]),
            "kv_heads": int(manifest["model"]["num_key_value_heads"]),
            "head_dim": int(manifest["model"]["head_dim"]),
        },
        "schedule": manifest["schedule"],
        "comparison": {
            "reference": "HTP append + CPU attention",
            "candidate": "HTP append + HTP attention",
            "kv_policy": "tq4-lm-wht",
            "kv_store": "rpcmem",
        },
        "evidence": {
            "manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
            "reference_metrics": {
                "path": str(reference_metrics_path),
                "sha256": sha256(reference_metrics_path),
            },
            "candidate_metrics": {
                "path": str(candidate_metrics_path),
                "sha256": sha256(candidate_metrics_path),
            },
            "reference_cache": {
                "path": str(reference_cache),
                "bytes": reference_cache.stat().st_size,
                "sha256": sha256(reference_cache),
            },
            "candidate_cache": {
                "path": str(candidate_cache),
                "bytes": candidate_cache.stat().st_size,
                "sha256": sha256(candidate_cache),
            },
        },
        "tensor_execution_order": "step, layer, attention_context, hidden, then logits",
        "first_tensor_divergence": tensor_first,
        "first_tensor_divergence_by_kind": tensor_first_by_kind,
        "layer0": {
            **layer0_tensors,
            "current_packed_cache_byte_exact": cache_result[
                "layer0_all_planes_byte_exact"
            ],
        },
        "current_packed_cache": cache_result,
        "mechanism_assessment": mechanism,
        "attention_same_invocation_shadow": candidate_metrics.get("attention_shadow"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        "Phase-4 TQ4 first divergence: "
        f"tensor={tensor_first['tensor'] if tensor_first else 'none'} "
        f"cache_byte={cache_result['first_physical_difference']} "
        f"classification={mechanism['classification']}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--reference-metrics", type=Path, required=True)
    parser.add_argument("--candidate-metrics", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
