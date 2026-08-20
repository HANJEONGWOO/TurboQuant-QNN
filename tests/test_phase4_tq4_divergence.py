from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/validation/tq4_divergence.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path) -> tuple[list[str], Path]:
    reference_dir = tmp_path / "reference"
    candidate_dir = tmp_path / "candidate"
    artifact = tmp_path / "artifact"
    reference_dir.mkdir()
    candidate_dir.mkdir()
    (artifact / "static/layers/001").mkdir(parents=True)
    codebook = np.linspace(-0.25, 0.25, 16, dtype=np.float32)
    codebook_path = artifact / "static/layers/001/codebook.f32"
    codebook.tofile(codebook_path)

    manifest_path = artifact / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "model": {
                    "id": "Qwen/Test-TQ4",
                    "revision": "test-revision",
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 4,
                    "hidden_size": 8,
                    "vocab_size": 8,
                },
                "schedule": {"prefill_tokens": 2, "decode_steps": 0},
            },
            sort_keys=True,
        )
    )

    tensor_names = [
        "prefill_layer_000_attention_context.f32",
        "prefill_layer_000_hidden.f32",
        "prefill_layer_001_attention_context.f32",
        "prefill_layer_001_hidden.f32",
        "prefill_logits.f32",
    ]
    for name in tensor_names:
        values = np.zeros(16, dtype=np.float32)
        values.tofile(reference_dir / name)
        if name == "prefill_layer_000_attention_context.f32":
            values[14] = np.float32(1.0e-7)  # row=1, head=1, head_channel=2
        values.tofile(candidate_dir / name)

    cache_geometry = {
        "abi_id": "11" * 32,
        "alignment": 64,
        "batch_size": 1,
        "cache_layout": 2,
        "file_bytes": 1408,
        "flags": 3,
        "head_dim": 4,
        "header_bytes": 256,
        "header_generation": 4,
        "index_bits": 4,
        "index_head_stride": 64,
        "index_layer_stride": 128,
        "key_indices_offset": 384,
        "key_norms_offset": 640,
        "layer_generations": [3, 4],
        "layer_state_offset": 256,
        "magic": "TQKVDV2",
        "max_tokens": 4,
        "norm_dtype": 534,
        "norm_head_stride": 64,
        "norm_layer_stride": 128,
        "num_kv_heads": 2,
        "num_layers": 2,
        "packed_width": 2,
        "projection_dtype": 1046,
        "projection_layout": 1,
        "sequence_lengths": [2, 2],
        "total_bytes": 1408,
        "value_indices_offset": 896,
        "value_norms_offset": 1152,
        "version": 2,
    }

    def cache_bytes() -> bytearray:
        result = bytearray(cache_geometry["total_bytes"])
        header = struct.pack(
            "<8s16I11Q32s64s",
            b"TQKVDV2\0",
            2,
            256,
            64,
            3,
            1,
            2,
            2,
            4,
            4,
            2,
            1046,
            534,
            4,
            1,
            2,
            0,
            256,
            384,
            640,
            896,
            1152,
            64,
            128,
            64,
            128,
            1408,
            4,
            bytes.fromhex("11" * 32),
            bytes(64),
        )
        result[:256] = header
        for layer, generation in enumerate((3, 4)):
            struct.pack_into("<IIQ", result, 256 + layer * 64, 2, 0, generation)
        return result

    reference_cache = cache_bytes()
    candidate_cache = cache_bytes()
    # packed_v, layer=1, head=1, token=1, byte=0. High nibble/channel 1
    # changes from Lloyd-Max index 2 to the adjacent index 3.
    changed_offset = 896 + 128 + 64 + 1 * 2
    reference_cache[changed_offset] = 0x25
    candidate_cache[changed_offset] = 0x35
    reference_cache_path = reference_dir / "tq_cache_reference.bin"
    candidate_cache_path = candidate_dir / "tq_cache_candidate.bin"
    reference_cache_path.write_bytes(reference_cache)
    candidate_cache_path.write_bytes(candidate_cache)

    manifest_sha = _sha256(manifest_path)
    stage_files = {
        "static/layers/001/codebook.f32": _sha256(codebook_path),
    }

    def inventory(directory: Path) -> tuple[dict[str, object], dict[str, object]]:
        intermediate = {
            name: {
                "bytes": (directory / name).stat().st_size,
                "sha256": _sha256(directory / name),
            }
            for name in tensor_names
            if not name.endswith("_logits.f32")
        }
        logits = directory / "prefill_logits.f32"
        outputs = {
            "prefill": {
                "path": logits.name,
                "bytes": logits.stat().st_size,
                "sha256": _sha256(logits),
            }
        }
        return intermediate, outputs

    def metrics(directory: Path, *, htp: bool) -> dict[str, object]:
        intermediate, outputs = inventory(directory)
        cache_path = (
            candidate_cache_path if htp else reference_cache_path
        )
        return {
            "kv_mode": "tq4-lm-wht",
            "kv_store": "rpcmem",
            "dump_intermediates": True,
            "device": {"product_model": "SM-S948N", "soc_model": "SM8850"},
            "kv_append_backend": {"backend": "htp"},
            "attention_backend": {"backend": "htp" if htp else "cpu"},
            "attention_shadow": (
                {
                    "enabled": True,
                    "calls": 4,
                    "worst_relative_rms": 1.0e-6,
                    "minimum_cosine": 1.0,
                }
                if htp
                else None
            ),
            "cache": cache_geometry,
            "cache_artifact": {
                "path": cache_path.name,
                "bytes": cache_path.stat().st_size,
                "sha256": _sha256(cache_path),
            },
            "intermediate_artifacts": intermediate,
            "outputs": outputs,
            "provenance": {
                "manifest_canonical_sha256": "aa" * 32,
                "manifest_file_sha256": manifest_sha,
                "stage_provenance_sha256": "bb" * 32,
                "stage_provenance": {"files": stage_files},
            },
        }

    reference_metrics = tmp_path / "reference-metrics.json"
    candidate_metrics = tmp_path / "candidate-metrics.json"
    reference_metrics.write_text(json.dumps(metrics(reference_dir, htp=False)))
    candidate_metrics.write_text(json.dumps(metrics(candidate_dir, htp=True)))
    output = tmp_path / "report.json"
    command = [
        sys.executable,
        str(SCRIPT),
        "--reference-dir",
        str(reference_dir),
        "--candidate-dir",
        str(candidate_dir),
        "--reference-metrics",
        str(reference_metrics),
        "--candidate-metrics",
        str(candidate_metrics),
        "--manifest",
        str(manifest_path),
        "--output",
        str(output),
    ]
    return command, output


def test_tq4_first_divergence_maps_tensor_cache_nibble_and_layer0(
    tmp_path: Path,
) -> None:
    command, output = _fixture(tmp_path)
    subprocess.run(command, cwd=ROOT, check=True)
    report = json.loads(output.read_text())
    tensor = report["first_tensor_divergence"]
    assert tensor["tensor"] == "prefill_layer_000_attention_context.f32"
    assert (tensor["row"], tensor["query_head"], tensor["head_channel"]) == (1, 1, 2)
    assert report["layer0"]["current_packed_cache_byte_exact"] is True
    assert report["layer0"]["steps"]["prefill"]["attention_context"][
        "exact_rows"
    ] == [True, False]

    cache = report["current_packed_cache"]
    assert cache["header_and_layer_state_byte_exact"] is True
    assert cache["layer0_all_planes_byte_exact"] is True
    first = cache["first_physical_difference"]
    assert (first["plane"], first["layer"], first["head"], first["token"]) == (
        "packed_v",
        1,
        1,
        1,
    )
    assert first["changed_nibbles"] == [
        {
            "nibble": "high",
            "channel": 1,
            "reference_index": 2,
            "candidate_index": 3,
        }
    ]
    logical = cache["first_packed_index_difference"]
    assert logical["reference_index"] == 2
    assert logical["candidate_index"] == 3
    boundary = cache["first_packed_index_codebook_boundary"]
    assert boundary["prequantized_rotated_scalar_available"] is False
    assert report["mechanism_assessment"]["codebook_boundary_crossing_proven"] is False
    assert (
        report["mechanism_assessment"]["classification"]
        == "consistent_with_codebook_boundary_amplification_not_proven"
    )


def test_tq4_first_divergence_rejects_cache_not_bound_to_metrics(
    tmp_path: Path,
) -> None:
    command, _ = _fixture(tmp_path)
    reference_cache = tmp_path / "reference/tq_cache_reference.bin"
    data = bytearray(reference_cache.read_bytes())
    data[-1] ^= 1
    reference_cache.write_bytes(data)
    result = subprocess.run(command, cwd=ROOT, check=False, capture_output=True, text=True)
    assert result.returncode != 0
    assert "artifact does not match its metrics descriptor" in result.stderr
