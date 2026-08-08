#!/usr/bin/env python3
"""Byte-exact CPU/HTP KV-append parity comparison for Phase 3D.

Compares two runs of the full-model chunk128 runner that differ ONLY in
--kv-append-backend (cpu vs htp): the pulled KV cache files (the htp side is
the post-run snapshot of the rpcmem allocation), every chunk's logits, and the
per-chunk argmax evidence from the runner logs.

The comparison is fail-closed and structural: the KV payload and metadata are
required to be byte-exact, and the first mismatch is reported as
plane/layer/head/token/byte using the cache header's own offset/stride table.
No tolerance is applied anywhere.

Usage:
  python scripts/phase3d_compare_kv.py --cpu-cache A.bin --htp-cache B.bin \
      --cpu-outputs DIR --htp-outputs DIR --cpu-log L1 --htp-log L2 \
      --chunks 8 [--report OUT.json]
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

HEADER_BYTES = 256
LAYER_STATE_BYTES = 64
MAGIC_TQ4 = b"TQKVDV2\x00"
MAGIC_FP16 = b"F16KVD1\x00"

# CacheHeader (packed): magic[8], 16 u32, then 10 u64, generation u64 is part
# of those; abi_id[32], reserved[64].
HEADER_STRUCT = struct.Struct("<8s16I11Q32s64s")
U32_FIELDS = (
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
)
U64_FIELDS = (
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


def parse_header(blob: bytes, label: str) -> dict:
    if len(blob) < HEADER_BYTES:
        raise SystemExit(f"{label}: file smaller than the KV header")
    unpacked = HEADER_STRUCT.unpack(blob[: HEADER_STRUCT.size])
    magic = unpacked[0]
    if magic not in (MAGIC_TQ4, MAGIC_FP16):
        raise SystemExit(f"{label}: unknown KV cache magic {magic!r}")
    header = {"magic": "tq4" if magic == MAGIC_TQ4 else "fp16"}
    header.update(zip(U32_FIELDS, unpacked[1:17]))
    header.update(zip(U64_FIELDS, unpacked[17:28]))
    if header["total_bytes"] != len(blob):
        raise SystemExit(
            f"{label}: header total_bytes {header['total_bytes']} != file size {len(blob)}"
        )
    return header


def locate(header: dict, offset: int) -> str:
    """Map an absolute byte offset to plane/layer/head/token coordinates."""

    planes = [
        ("packed_K", header["key_indices_offset"], header["index_head_stride"],
         header["index_layer_stride"], header["packed_width"]),
        ("packed_V", header["value_indices_offset"], header["index_head_stride"],
         header["index_layer_stride"], header["packed_width"]),
    ]
    if header["magic"] == "tq4":
        planes.append(("norm_K", header["key_norms_offset"], header["norm_head_stride"],
                       header["norm_layer_stride"], 2))
        planes.append(("norm_V", header["value_norms_offset"], header["norm_head_stride"],
                       header["norm_layer_stride"], 2))
    if offset < HEADER_BYTES:
        return f"header byte {offset}"
    layer_state_end = header["layer_state_offset"] + header["num_layers"] * LAYER_STATE_BYTES
    if header["layer_state_offset"] <= offset < layer_state_end:
        relative = offset - header["layer_state_offset"]
        return (
            f"sequence_metadata layer={relative // LAYER_STATE_BYTES} "
            f"byte={relative % LAYER_STATE_BYTES}"
        )
    best = None
    for name, base, head_stride, layer_stride, token_bytes in planes:
        end = base + header["num_layers"] * layer_stride
        if base <= offset < end:
            relative = offset - base
            layer = relative // layer_stride
            in_layer = relative % layer_stride
            head = in_layer // head_stride
            in_head = in_layer % head_stride
            token = in_head // token_bytes
            byte = in_head % token_bytes
            best = f"{name} layer={layer} head={head} token={token} byte={byte}"
            break
    return best or f"unmapped byte {offset} (alignment padding)"


def compare_bytes(a: bytes, b: bytes, label: str, header: dict | None) -> dict:
    if len(a) != len(b):
        raise SystemExit(f"{label}: sizes differ ({len(a)} vs {len(b)})")
    if a == b:
        return {"label": label, "bytes": len(a), "identical": True}
    first = next(i for i in range(len(a)) if a[i] != b[i])
    mismatches = sum(1 for x, y in zip(a, b) if x != y)
    where = locate(header, first) if header is not None else f"byte {first}"
    raise SystemExit(
        f"{label}: BYTE MISMATCH — first at offset {first} ({where}); "
        f"cpu=0x{a[first]:02x} htp=0x{b[first]:02x}; total mismatched bytes={mismatches}"
    )


ARGMAX_RE = re.compile(
    r"^CORRECTNESS_LOGITS step=(\S+) rows=\d+ vocab=\d+ finite=1 argmax=(\d+) ",
    re.MULTILINE,
)


def argmaxes(log_text: str) -> dict[str, int]:
    return {step: int(value) for step, value in ARGMAX_RE.findall(log_text)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-cache", type=Path, required=True)
    parser.add_argument("--htp-cache", type=Path, required=True)
    parser.add_argument("--cpu-outputs", type=Path, required=True)
    parser.add_argument("--htp-outputs", type=Path, required=True)
    parser.add_argument("--cpu-log", type=Path, required=True)
    parser.add_argument("--htp-log", type=Path, required=True)
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()

    results = []
    cpu_cache = arguments.cpu_cache.read_bytes()
    htp_cache = arguments.htp_cache.read_bytes()
    header = parse_header(cpu_cache, str(arguments.cpu_cache))
    header_b = parse_header(htp_cache, str(arguments.htp_cache))
    if header != header_b:
        diff = {k: (header[k], header_b[k]) for k in header if header[k] != header_b[k]}
        raise SystemExit(f"cache headers differ: {diff}")

    # Whole allocation (covers header, sequence metadata, payload, norms, padding).
    results.append(compare_bytes(cpu_cache, htp_cache, "kv_allocation", header))

    # Explicit per-plane confirmation so the report names each surface.
    def plane(name: str, base: int, layer_stride: int) -> None:
        end = base + header["num_layers"] * layer_stride
        results.append(
            compare_bytes(cpu_cache[base:end], htp_cache[base:end], name, None)
        )

    plane("packed_K_plane", header["key_indices_offset"], header["index_layer_stride"])
    plane("packed_V_plane", header["value_indices_offset"], header["index_layer_stride"])
    if header["magic"] == "tq4":
        plane("norm_K_plane", header["key_norms_offset"], header["norm_layer_stride"])
        plane("norm_V_plane", header["value_norms_offset"], header["norm_layer_stride"])
    state_base = header["layer_state_offset"]
    state_end = state_base + header["num_layers"] * LAYER_STATE_BYTES
    results.append(
        compare_bytes(
            cpu_cache[state_base:state_end], htp_cache[state_base:state_end],
            "sequence_metadata", None,
        )
    )

    for index in range(arguments.chunks):
        name = f"chunk_{index:03d}_logits.f32"
        results.append(
            compare_bytes(
                (arguments.cpu_outputs / name).read_bytes(),
                (arguments.htp_outputs / name).read_bytes(),
                f"logits/{name}",
                None,
            )
        )

    cpu_argmax = argmaxes(arguments.cpu_log.read_text(errors="replace"))
    htp_argmax = argmaxes(arguments.htp_log.read_text(errors="replace"))
    if len(cpu_argmax) != arguments.chunks or cpu_argmax != htp_argmax:
        raise SystemExit(
            f"argmax evidence differs: cpu={cpu_argmax} htp={htp_argmax}"
        )
    results.append({"label": "argmax_per_chunk", "values": cpu_argmax, "identical": True})

    report = {
        "encoding": header["magic"],
        "layers": header["num_layers"],
        "kv_heads": header["num_kv_heads"],
        "max_tokens": header["max_tokens"],
        "allocation_bytes": header["total_bytes"],
        "comparisons": results,
        "verdict": "BYTE_EXACT",
    }
    if arguments.report:
        arguments.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
