#!/usr/bin/env python3
"""Record that a chunk_ppl_128 artifact is reused across a calibration edit.

The chunk128 artifact pins the exact repository sources that shaped its M=128
activation calibration.  When those sources legitimately change while the
artifact is deliberately reused (so every measurement keeps one calibration),
the drift must be recorded, not silenced: this tool writes the exact
captured/evaluated hash pair for every differing source into the manifest's
``calibration_source_drift`` block, which the validator then checks file by
file.  Undeclared drift -- including a later edit to an already-declared file
-- still fails closed.

Run this only after every calibration source edit is final: the declaration
pins the evaluated hashes, so a later edit invalidates it (by design).

Usage: python scripts/declare_calibration_source_drift.py <artifact_root>... [--apply]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from turboquant_qnn.runtime.full_model import (  # noqa: E402
    CHUNK_PPL_CALIBRATION_SOURCE_FILES,
    chunk_ppl_calibration_source_fingerprint,
    validate_chunk_ppl_calibration_sources,
    validate_full_model_manifest,
)

REASON = (
    "artifact reused across evaluation-infrastructure changes that leave its "
    "calibration numerics untouched: an earlier Phase-1 cache change and the "
    "Phase-3 HTP KV-append integration changed evaluation/runtime sources; "
    "model-registry and dynamic context-count support then generalized the "
    "Phase-2/3 runner from Qwen3-1.7B to Qwen3-4B and corrected a context status "
    "message. The exported W16A16 calibration tensors, weights, DLCs and context "
    "binaries are byte-identical to the versions captured by the artifact."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--apply", action="store_true")
    arguments = parser.parse_args()

    evaluated = chunk_ppl_calibration_source_fingerprint(ROOT)
    for root in arguments.roots:
        manifest_path = root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        captured = manifest["calibration_source"]
        drift = {
            relative: {
                "captured": captured["files"][relative],
                "evaluated": evaluated["files"][relative],
            }
            for relative in CHUNK_PPL_CALIBRATION_SOURCE_FILES
            if captured["files"][relative] != evaluated["files"][relative]
        }
        if not drift:
            manifest.pop("calibration_source_drift", None)
            if arguments.apply:
                manifest_path.write_text(
                    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            print(f"{root}: calibration sources match; no drift to declare")
            continue
        manifest["calibration_source_drift"] = {
            "schema_version": captured["schema_version"],
            "reason": REASON,
            "captured_combined_sha256": captured["combined_sha256"],
            "evaluated_combined_sha256": evaluated["combined_sha256"],
            "files": drift,
        }
        validate_full_model_manifest(manifest)
        validate_chunk_ppl_calibration_sources(manifest, ROOT)
        if arguments.apply:
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(
            f"{root}: declared drift for {len(drift)} source(s): "
            + ", ".join(sorted(drift))
            + (" APPLIED" if arguments.apply else " DRY-RUN")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
