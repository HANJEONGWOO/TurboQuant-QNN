#!/usr/bin/env python3
"""Historical helper: emit a linear op for the QNN build/deploy runbook.

Writes ``model.onnx`` (a baked-weight ``y = x @ W.T`` Gemm), an evaluation input
``x.raw``, a **held-out** calibration input ``calib.raw``, and the float
reference ``y_ref.raw`` into ``--out-dir``.  This gives the runbook's
``qairt-converter`` / ``qairt-quantizer`` / ``qnn-net-run`` commands real inputs.

Two sources:

* default -- random Gaussian weights. Fast and offline, but a poor proxy for a
  real model: it has no outlier channels, which is exactly the case that makes
  low-bit weight quantization hard. Use it only as a pipeline smoke test.
* ``--from-model`` -- a real projection from a Hugging Face checkpoint, with
  activations captured from two *different* prompts so calibration data is
  genuinely held out from the evaluation input. Quantization numbers are only
  meaningful in this mode.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

EVAL_TEXT = (
    "TurboQuant runs projection and MLP on the accelerator while attention keeps "
    "the compressed key/value cache on the CPU of the same system on chip."
)
CALIB_TEXT = (
    "Quantization calibration should observe representative activations that are "
    "not the tensor being scored, otherwise the reported error is optimistic."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=".", help="directory to write the demo files into")
    parser.add_argument("--in-features", type=int, default=2048, help="K (random mode)")
    parser.add_argument("--out-features", type=int, default=2048, help="N (random mode)")
    parser.add_argument("--rows", type=int, default=16, help="M = batch*seq")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--from-model",
        help="extract a real projection, e.g. Qwen/Qwen3-1.7B (needs torch + transformers)",
    )
    parser.add_argument("--layer", type=int, default=0, help="decoder layer index")
    parser.add_argument(
        "--proj",
        default="q_proj",
        choices=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def random_source(args):
    rng = np.random.default_rng(args.seed)
    weight = (rng.standard_normal((args.out_features, args.in_features)) * 0.05).astype(np.float32)
    x = rng.standard_normal((args.rows, args.in_features)).astype(np.float32)
    calib = rng.standard_normal((args.rows, args.in_features)).astype(np.float32)
    return weight, None, x, calib


def model_source(args):
    """Real weights plus activations captured from two different prompts."""

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.from_model, local_files_only=args.local_files_only
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.from_model, local_files_only=args.local_files_only, dtype=torch.float32
    ).eval()

    decoder = getattr(model, "model", model)
    block = decoder.layers[args.layer]
    module = getattr(block.self_attn, args.proj, None) or getattr(block.mlp, args.proj)

    def capture(text: str) -> np.ndarray:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=True).input_ids
        if ids.shape[1] < args.rows:
            raise ValueError(
                f"prompt yields {ids.shape[1]} tokens, need at least --rows={args.rows}"
            )
        ids = ids[:, : args.rows]
        seen: dict[str, torch.Tensor] = {}
        handle = module.register_forward_pre_hook(
            lambda mod, inputs: seen.setdefault("x", inputs[0].detach())
        )
        try:
            with torch.inference_mode():
                model(ids)
        finally:
            handle.remove()
        activation = seen["x"]
        return activation.reshape(-1, activation.shape[-1]).to(torch.float32).numpy()

    weight = module.weight.detach().to(torch.float32).numpy()
    bias = None if module.bias is None else module.bias.detach().to(torch.float32).numpy()
    return weight, bias, capture(EVAL_TEXT), capture(CALIB_TEXT)


def build_onnx(weight: np.ndarray, bias: np.ndarray | None, rows: int, path: Path) -> None:
    out_features, in_features = weight.shape
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [rows, in_features])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [rows, out_features])
    initializers = [numpy_helper.from_array(weight.astype(np.float32), "W")]
    inputs = ["x", "W"]
    if bias is not None:
        initializers.append(numpy_helper.from_array(bias.astype(np.float32), "b"))
        inputs.append("b")
    node = helper.make_node("Gemm", inputs, ["y"], transB=1)  # x[M,K] @ W[N,K].T
    graph = helper.make_graph([node], "demo_linear", [x_info], [y_info], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_model:
        weight, bias, x, calib = model_source(args)
        source = f"{args.from_model} layer {args.layer} {args.proj}"
    else:
        weight, bias, x, calib = random_source(args)
        source = "random gaussian (pipeline smoke test only)"

    reference = x @ weight.T
    if bias is not None:
        reference = reference + bias

    x.astype(np.float32).tofile(out_dir / "x.raw")
    calib.astype(np.float32).tofile(out_dir / "calib.raw")
    reference.astype(np.float32).tofile(out_dir / "y_ref.raw")
    build_onnx(weight, bias, x.shape[0], out_dir / "model.onnx")

    print(f"source : {source}")
    print(f"shapes : M={x.shape[0]} K={weight.shape[1]} N={weight.shape[0]} bias={bias is not None}")
    print(f"weight : abs max {np.abs(weight).max():.4f}  std {weight.std():.4f}")
    print(f"act    : abs max {np.abs(x).max():.4f}  (calib abs max {np.abs(calib).max():.4f})")
    print(f"wrote  : {out_dir}/model.onnx, x.raw, calib.raw, y_ref.raw")
    print("\nnext: qairt-converter -i model.onnx -o model.dlc")


if __name__ == "__main__":
    main()
