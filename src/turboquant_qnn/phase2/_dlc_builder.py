#!/usr/bin/env python3
"""Build a QAIRT DLC for one baked-weight linear op: ``y = x @ W.T + b``.

Run under an interpreter that can import ``onnx`` and reach the QAIRT tools (the
``qnn-venv`` here), not the project venv.  Inputs arrive as an ``.npz``
(``weight`` ``[N, K]``, optional ``bias`` ``[N]``, scalar ``m`` rows, optional
``calib`` ``[*, K]`` activation samples); the output is a single ``.dlc``.

With ``--weight-bits`` set, the float DLC is quantized with ``qairt-quantizer``
to W<bits>A<act-bits> (per-channel weights) -- the HTP deployment shape.  The
graph is a 2D ``Gemm`` (``transB=1``); the executor reshapes around it.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _tool(sdk_root: Path, name: str) -> Path:
    return sdk_root / "bin" / "x86_64-linux-clang" / name


def _sdk_env(sdk_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(sdk_root / "lib" / "python"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env["QNN_SDK_ROOT"] = str(sdk_root)
    return env


def build_onnx(weight: np.ndarray, bias: np.ndarray | None, m: int, path: Path) -> None:
    out_features, in_features = weight.shape
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [m, in_features])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [m, out_features])
    initializers = [numpy_helper.from_array(weight.astype(np.float32), name="W")]
    gemm_inputs = ["x", "W"]
    if bias is not None:
        initializers.append(numpy_helper.from_array(bias.astype(np.float32), name="b"))
        gemm_inputs.append("b")
    # transB=1: x[M,K] @ W[N,K].T -> [M,N], matching nn.Linear weight layout.
    node = helper.make_node("Gemm", gemm_inputs, ["y"], transB=1)
    graph = helper.make_graph([node], "linear", [x], [y], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _run(cmd: list[str], env: dict[str, str], produced: Path, what: str) -> None:
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0 or not produced.exists():
        raise SystemExit(
            f"{what} failed (rc={result.returncode})\n"
            f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-2000:]}"
        )


def convert_to_dlc(onnx_path: Path, dlc_path: Path, sdk_root: Path) -> None:
    _run(
        [sys.executable, str(_tool(sdk_root, "qairt-converter")), "-i", str(onnx_path), "-o", str(dlc_path)],
        _sdk_env(sdk_root),
        dlc_path,
        "qairt-converter",
    )


def quantize_dlc(
    float_dlc: Path,
    out_dlc: Path,
    calibration: np.ndarray,
    work_dir: Path,
    sdk_root: Path,
    weight_bits: int,
    act_bits: int,
    per_row: bool,
    param_calibration: str,
    param_schema: str,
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
    cmd = [
        sys.executable,
        str(_tool(sdk_root, "qairt-quantizer")),
        "-i",
        str(float_dlc),
        "-l",
        str(input_list),
        "--weights_bitwidth",
        str(weight_bits),
        "--act_bitwidth",
        str(act_bits),
        "--param_quantizer_calibration",
        param_calibration,
        "--param_quantizer_schema",
        param_schema,
        "-o",
        str(out_dlc),
    ]
    if per_row:
        # Rowwise (per output channel) is the correct axis for Matmul/FullyConnected;
        # --use_per_channel_quantization applies to convolutions only.
        cmd.append("--use_per_row_quantization")
    _run(cmd, _sdk_env(sdk_root), out_dlc, "qairt-quantizer")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True)
    parser.add_argument("--out", required=True, help="output .dlc path")
    parser.add_argument("--sdk-root", required=True)
    parser.add_argument("--weight-bits", type=int, default=0, help="0 keeps float weights")
    parser.add_argument("--act-bits", type=int, default=16)
    parser.add_argument("--no-per-row", action="store_true")
    parser.add_argument("--param-calibration", default="min-max")
    parser.add_argument("--param-schema", default="symmetric")
    args = parser.parse_args()

    payload = np.load(args.npz)
    weight = payload["weight"]
    bias = payload["bias"] if "bias" in payload.files and payload["bias"].size else None
    m = int(payload["m"])
    sdk_root = Path(args.sdk_root)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        onnx_path = tmp_path / "linear.onnx"
        build_onnx(weight, bias, m, onnx_path)
        if args.weight_bits and args.weight_bits > 0:
            float_dlc = tmp_path / "linear_float.dlc"
            convert_to_dlc(onnx_path, float_dlc, sdk_root)
            calib = payload["calib"].astype(np.float32)
            quantize_dlc(
                float_dlc,
                out,
                calib,
                tmp_path,
                sdk_root,
                args.weight_bits,
                args.act_bits,
                not args.no_per_row,
                args.param_calibration,
                args.param_schema,
            )
        else:
            convert_to_dlc(onnx_path, out, sdk_root)
    print(f"OK {out}")


if __name__ == "__main__":
    main()
