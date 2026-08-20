#!/usr/bin/env python3
"""Build one per-row W16A16 QAIRT FullyConnected DLC for SM8850/v81.

The Phase-5 W8 builder is intentionally left byte-for-byte unchanged so its
existing receipts remain reusable.  This small driver shares only its ONNX and
converter helpers, while adding the signed W16 restriction used by the S26
canary.  The orchestrator binds the hashes of both files into every W16 build
receipt.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

import _dlc_builder as base


RESTRICT_QUANTIZATION_STEPS = "-0x8000 0x7F7F"


def quantize_w16(
    float_dlc: Path,
    out_dlc: Path,
    calibration: np.ndarray,
    work_dir: Path,
    sdk_root: Path,
) -> None:
    if calibration.ndim == 2:
        calibration = calibration[None, ...]
    if calibration.ndim != 3:
        raise ValueError(
            f"calibration must be [M,K] or [samples,M,K], got {calibration.shape}"
        )
    input_list = work_dir / "calib_list.txt"
    lines: list[str] = []
    for index, sample in enumerate(calibration):
        calib_raw = work_dir / f"calib_{index:04d}.raw"
        sample.astype(np.float32).tofile(calib_raw)
        lines.append(f"x:={calib_raw}")
    input_list.write_text("\n".join(lines) + "\n")
    command = [
        sys.executable,
        str(base._tool(sdk_root, "qairt-quantizer")),
        "-i",
        str(float_dlc),
        "-l",
        str(input_list),
        "--weights_bitwidth",
        "16",
        "--act_bitwidth",
        "16",
        "--param_quantizer_calibration",
        "min-max",
        "--param_quantizer_schema",
        "symmetric",
        "--act_quantizer_calibration",
        "min-max",
        "--act_quantizer_schema",
        "asymmetric",
        "--use_per_row_quantization",
        "--restrict_quantization_steps",
        RESTRICT_QUANTIZATION_STEPS,
        "-o",
        str(out_dlc),
    ]
    base._run(
        command,
        base._sdk_env(sdk_root),
        out_dlc,
        "qairt-quantizer W16A16",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sdk-root", required=True)
    parser.add_argument("--graph-name", type=base._graph_name_argument, required=True)
    parser.add_argument("--weight-bits", type=int, required=True)
    parser.add_argument("--act-bits", type=int, required=True)
    parser.add_argument("--param-calibration", required=True)
    parser.add_argument("--param-schema", required=True)
    parser.add_argument("--act-calibration", required=True)
    parser.add_argument("--act-schema", required=True)
    parser.add_argument("--restrict-quantization-steps", required=True)
    args = parser.parse_args()
    expected = {
        "weight_bits": 16,
        "act_bits": 16,
        "param_calibration": "min-max",
        "param_schema": "symmetric",
        "act_calibration": "min-max",
        "act_schema": "asymmetric",
        "restrict_quantization_steps": RESTRICT_QUANTIZATION_STEPS,
    }
    actual = {key: getattr(args, key) for key in expected}
    if actual != expected:
        raise ValueError(f"W16 builder contract differs: {actual!r}")

    payload = np.load(args.npz)
    weight = payload["weight"]
    bias = payload["bias"] if "bias" in payload.files and payload["bias"].size else None
    rows = int(payload["m"])
    sdk_root = Path(args.sdk_root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        onnx_path = work / "linear.onnx"
        base.build_onnx(weight, bias, rows, onnx_path, graph_name=args.graph_name)
        float_dlc = work / f"{args.graph_name}.dlc"
        base.convert_to_dlc(onnx_path, float_dlc, sdk_root)
        quantize_w16(
            float_dlc,
            out,
            payload["calib"].astype(np.float32),
            work,
            sdk_root,
        )
    if not out.is_file():
        raise RuntimeError(f"W16 builder did not publish {out}")
    print(f"OK {out}")


if __name__ == "__main__":
    main()
