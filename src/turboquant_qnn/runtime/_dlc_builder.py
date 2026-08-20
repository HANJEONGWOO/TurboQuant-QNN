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
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


_DEFAULT_GRAPH_NAME = "linear"
_MAX_GRAPH_NAME_LENGTH = 127
_GRAPH_NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z", re.ASCII)


def validate_graph_name(name: str) -> str:
    """Validate a graph name that is safe to compose into a QNN context.

    QAIRT requires graph names to be unique within a context.  Restricting the
    externally supplied name to a short ASCII identifier also keeps it safe for
    converter-generated C symbols and downstream command/config formats.
    """

    if not name:
        raise ValueError("graph name must not be empty")
    if len(name) > _MAX_GRAPH_NAME_LENGTH:
        raise ValueError(
            f"graph name is too long ({len(name)} > {_MAX_GRAPH_NAME_LENGTH})"
        )
    if _GRAPH_NAME_PATTERN.fullmatch(name) is None:
        raise ValueError(
            "graph name must be an ASCII identifier beginning with a letter or '_' "
            "and containing only letters, digits, and '_'"
        )
    return name


def _graph_name_argument(value: str) -> str:
    try:
        return validate_graph_name(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _tool(sdk_root: Path, name: str) -> Path:
    return sdk_root / "bin" / "x86_64-linux-clang" / name


def _sdk_env(sdk_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(sdk_root / "lib" / "python"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env["QNN_SDK_ROOT"] = str(sdk_root)
    return env


def build_onnx(
    weight: np.ndarray,
    bias: np.ndarray | None,
    m: int,
    path: Path,
    graph_name: str = _DEFAULT_GRAPH_NAME,
) -> None:
    graph_name = validate_graph_name(graph_name)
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
    graph = helper.make_graph([node], graph_name, [x], [y], initializer=initializers)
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


def convert_to_dlc(
    onnx_path: Path,
    dlc_path: Path,
    sdk_root: Path,
    *,
    float_bitwidth: int = 32,
) -> None:
    if float_bitwidth not in (16, 32):
        raise ValueError(f"unsupported float bitwidth: {float_bitwidth}")
    _run(
        [
            sys.executable,
            str(_tool(sdk_root, "qairt-converter")),
            "-i",
            str(onnx_path),
            "-o",
            str(dlc_path),
            "--float_bitwidth",
            str(float_bitwidth),
        ],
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
    act_calibration: str,
    act_schema: str,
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
        "--act_quantizer_calibration",
        act_calibration,
        "--act_quantizer_schema",
        act_schema,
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
    parser.add_argument(
        "--graph-name",
        type=_graph_name_argument,
        default=None,
        help=(
            "unique graph name stored in the ONNX/DLC; must be an ASCII identifier. "
            "Omitting it preserves the legacy single-graph naming behavior"
        ),
    )
    parser.add_argument("--weight-bits", type=int, default=0, help="0 keeps float weights")
    parser.add_argument(
        "--float-bitwidth",
        type=int,
        choices=(16, 32),
        default=32,
        help="floating graph tensor/weight precision when --weight-bits=0",
    )
    parser.add_argument("--act-bits", type=int, default=16)
    parser.add_argument("--no-per-row", action="store_true")
    parser.add_argument("--param-calibration", default="min-max")
    parser.add_argument("--param-schema", default="symmetric")
    parser.add_argument("--act-calibration", default="min-max")
    parser.add_argument("--act-schema", default="asymmetric")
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
        onnx_graph_name = args.graph_name or _DEFAULT_GRAPH_NAME
        build_onnx(weight, bias, m, onnx_path, graph_name=onnx_graph_name)
        if args.weight_bits and args.weight_bits > 0:
            # QAIRT derives the DLC graph name from the converter output
            # filename, not from ModelProto.graph.name.  An explicit name must
            # therefore also be the intermediate float DLC's stem.  Keep the
            # old ``linear_float`` stem when the option is omitted.
            source_stem = args.graph_name or "linear_float"
            source_dlc = tmp_path / f"{source_stem}.dlc"
            convert_to_dlc(onnx_path, source_dlc, sdk_root)
            calib = payload["calib"].astype(np.float32)
            quantize_dlc(
                source_dlc,
                out,
                calib,
                tmp_path,
                sdk_root,
                args.weight_bits,
                args.act_bits,
                not args.no_per_row,
                args.param_calibration,
                args.param_schema,
                args.act_calibration,
                args.act_schema,
            )
        elif args.graph_name is not None:
            # For an explicitly named float graph, convert through a matching
            # stem and then publish under the caller's arbitrary output name.
            source_dlc = tmp_path / f"{args.graph_name}.dlc"
            convert_to_dlc(
                onnx_path,
                source_dlc,
                sdk_root,
                float_bitwidth=args.float_bitwidth,
            )
            os.replace(source_dlc, out)
        else:
            # Exact legacy behavior: float DLC graph name follows output stem.
            convert_to_dlc(
                onnx_path,
                out,
                sdk_root,
                float_bitwidth=args.float_bitwidth,
            )
    print(f"OK {out}")


if __name__ == "__main__":
    main()
