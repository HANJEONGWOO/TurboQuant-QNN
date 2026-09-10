#!/usr/bin/env python3
"""Build a complete FP16/TQ4 decoder layer through the native QNN model API.

No DLC conversion or calibration is involved. Verified source BF16 matrices are
converted once to IEEE FP16 and supplied to native FullyConnected static tensors.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from turboquant_qnn.runtime.qnn_env import QnnEnv
from turboquant_qnn.runtime.device_kv import DeviceKVLayout
from turboquant_qnn.runtime.execution_plans import (
    DECODER_LAYER_PLANS, canonical_execution_plan, decoder_layer_graph_name,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_SOURCE = ROOT / "device/tq_htp_decoder_layer_model.cpp"
PROJECTIONS = ("q", "k", "v", "o", "gate", "up", "down")
CONTEXT_SHARD_LAYERS = 4


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_source(artifact: Path, descriptor: dict) -> Path:
    path = (artifact / descriptor["path"]).resolve()
    if not path.is_relative_to(artifact) or not path.is_file():
        raise ValueError(f"source outside artifact or missing: {path}")
    if path.stat().st_size != int(descriptor["bytes"]):
        raise ValueError(f"source size mismatch: {path}")
    if sha256(path) != descriptor["sha256"]:
        raise ValueError(f"source SHA mismatch: {path}")
    return path


def state_layout(model: dict, layer: int, capacity: int) -> list[int]:
    geometry = DeviceKVLayout(int(model["num_hidden_layers"]),
                              int(model["num_key_value_heads"]),
                              int(model["head_dim"]), capacity)
    if not 0 <= layer < geometry.num_layers:
        raise ValueError("state layout layer is out of bounds")
    values = [1, geometry.total_bytes,
              geometry.key_indices_offset + layer * geometry.index_layer_stride,
              geometry.value_indices_offset + layer * geometry.index_layer_stride,
              geometry.key_norms_offset + layer * geometry.norm_layer_stride,
              geometry.value_norms_offset + layer * geometry.norm_layer_stride,
              geometry.num_kv_heads, capacity, geometry.head_dim,
              geometry.index_head_stride, geometry.norm_head_stride, 0]
    if max(values) > np.iinfo(np.int32).max:
        raise ValueError("whole-allocation state layout must fit INT32")
    return values


def write_static(artifact: Path, manifest: dict, layer: int,
                 output: Path, capacity: int = 1024) -> list[dict]:
    """Use the same BF16->FP32->FP16 rounding as the validated DLC builder."""
    output.mkdir(parents=True, exist_ok=True)
    receipt = []
    model = manifest["model"]
    hidden = int(model["hidden_size"])
    intermediate = int(model["intermediate_size"])
    query = int(model["num_attention_heads"]) * int(model["head_dim"])
    kv = int(model["num_key_value_heads"]) * int(model["head_dim"])
    shapes = {"q": [query, hidden], "k": [kv, hidden], "v": [kv, hidden],
              "o": [hidden, query], "gate": [intermediate, hidden],
              "up": [intermediate, hidden], "down": [hidden, intermediate]}
    for op in PROJECTIONS:
        weight = manifest["weights"][f"layers/{layer:03d}/{op}_proj"]
        source = checked_source(artifact, weight)
        if weight["dtype"] != "BFLOAT16_LE":
            raise ValueError("decoder-layer requires BFLOAT16_LE source weights")
        if weight["shape"] != shapes[op]:
            raise ValueError(f"source matrix shape mismatch for {op}")
        if int(weight["bytes"]) != int(np.prod(shapes[op])) * 2:
            raise ValueError(f"source matrix byte count mismatch for {op}")
        bits = np.fromfile(source, dtype="<u2")
        values = (bits.astype(np.uint32) << 16).view(np.float32).astype("<f2")
        if not np.isfinite(values).all() or not np.any(values):
            raise ValueError(f"invalid FP16 weights for {op}")
        target = output / f"{op}_weight.raw"
        values.tofile(target)
        receipt.append({"path": weight["path"], "sha256": weight["sha256"],
                        "fp16_sha256": sha256(target), "shape": weight["shape"]})
    constants = manifest["cpu_static"]["layers"][layer]
    for name in ("input_norm", "post_norm", "q_norm", "k_norm",
                 "key_signs_in", "key_signs_out", "value_signs_in",
                 "value_signs_out", "codebook"):
        descriptor = constants[name]
        channels = (16 if name == "codebook" else hidden
                    if name in ("input_norm", "post_norm")
                    else int(model["head_dim"]))
        if (descriptor.get("dtype") != "IEEE_FLOAT32_LE"
                or descriptor.get("shape") != [channels]
                or descriptor.get("bytes") != channels * 4):
            raise ValueError(f"source constant tensor contract mismatch for {name}")
        source = checked_source(artifact, descriptor)
        (output / f"{name}.raw").write_bytes(source.read_bytes())
    model = manifest["model"]
    dimension = int(model["head_dim"])
    # Match resident decoder's powf(theta, -2.f*channel/head_dim) computation.
    libm = ctypes.CDLL("libm.so.6")
    libm.powf.argtypes = (ctypes.c_float, ctypes.c_float)
    libm.powf.restype = ctypes.c_float
    frequency = np.array([
        libm.powf(float(model["rope_theta"]),
                  float(np.float32(-2 * channel) / np.float32(dimension)))
        for channel in range(dimension // 2)
    ], dtype="<f4")
    frequency.tofile(output / "inverse_frequency.raw")
    np.array([model["rms_norm_eps"]], dtype="<f4").tofile(output / "epsilon.raw")
    np.array([-1], dtype="<i4").tofile(output / "query_head_selector.raw")
    return receipt


def run(command: list[str], env: dict[str, str], log: Path,
        cwd: Path | None = None) -> None:
    result = subprocess.run(command, env=env, cwd=cwd,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    log.write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); {log}\n"
                           + result.stdout[-6000:])


def validate_inventory(inventory: dict, graph_name: str, model: dict,
                       rows: int, capacity: int, debug: bool) -> None:
    graphs = inventory.get("info", {}).get("graphs", [])
    if len(graphs) != 1 or graphs[0].get("info", {}).get("graphName") != graph_name:
        raise ValueError("context must contain exactly the requested decoder graph")
    h, d = int(model["hidden_size"]), int(model["head_dim"])
    q, k = int(model["num_attention_heads"]), int(model["num_key_value_heads"])
    width = int(model["intermediate_size"])
    f32, f16 = "QNN_DATATYPE_FLOAT_32", "QNN_DATATYPE_FLOAT_16"
    i32, u8 = "QNN_DATATYPE_INT_32", "QNN_DATATYPE_UFIXED_POINT_8"
    hidden, query, kv = [1, 1, rows, h], [1, rows, q, d], [1, rows, k, d]
    expected_inputs = {"hidden_in": (f32, hidden),
                       "past_packed_k": (u8, [1, k, capacity, d // 2]),
                       "past_packed_v": (u8, [1, k, capacity, d // 2]),
                       "past_norm_k": (f16, [1, k, capacity, 1]),
                       "past_norm_v": (f16, [1, k, capacity, 1]),
                       "position": (i32, [1, 1, 1, 1]),
                       "sequence_length": (i32, [1, 1, 1, 1])}
    expected_outputs = {
        "hidden_out": (f32, hidden), "query": (f32, query),
        "attention_context": (f32, query),
    }
    for plane in ("packed_k", "packed_v", "norm_k", "norm_v"):
        packed = plane.startswith("packed")
        for head in range(k):
            expected_outputs[f"current_{plane}_h{head:03d}"] = (
                u8 if packed else f16, [1, 1, rows, d // 2 if packed else 1])
    if debug:
        expected_outputs.update({
            "attention_norm": (f16, hidden), "mlp_norm": (f16, hidden),
            "residual": (f32, hidden), "key": (f32, kv), "value": (f32, kv),
            "context_f16": (f16, query), "gated": (f16, [1, 1, rows, width]),
            "q_proj": (f16, [rows, q * d]), "k_proj": (f16, [rows, k * d]),
            "v_proj": (f16, [rows, k * d]), "o_proj": (f16, [rows, h]),
            "gate_proj": (f16, [rows, width]), "up_proj": (f16, [rows, width]),
            "down_proj": (f16, [rows, h]),
        })
    graph = graphs[0]["info"]
    for field, expected, kind in (("graphInputs", expected_inputs, "APP_WRITE"),
                                  ("graphOutputs", expected_outputs, "APP_READ")):
        tensors = [entry["info"] for entry in graph[field]]
        if len(tensors) != len(expected) or {t["name"] for t in tensors} != set(expected):
            raise ValueError(f"context {field} names/count differ")
        for value in tensors:
            dtype, dimensions = expected[value["name"]]
            if (value["dataType"] != dtype or value["dimensions"] != dimensions
                    or value["type"] != f"QNN_TENSOR_TYPE_{kind}"):
                raise ValueError(f"context tensor contract differs: {value['name']}")
            if dtype == u8:
                quant = value.get("quantizeParams", {})
                if (quant.get("quantizationEncoding") != "QNN_QUANTIZATION_ENCODING_SCALE_OFFSET"
                        or quant.get("scaleOffset") != {"scale": 1.0, "offset": 0}):
                    raise ValueError("packed KV tensors must preserve byte identity")


def publish_receipt(output: Path, receipt: dict) -> None:
    temporary = output / "decoder_layer_receipt.json.tmp"
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output / "decoder_layer_receipt.json")


def group_context_layers(layers: list[int]) -> list[tuple[int, list[int]]]:
    if not layers or layers != sorted(set(layers)) or layers[0] < 0:
        raise ValueError("requested layers must be nonempty, unique and increasing")
    shards: dict[int, list[int]] = {}
    for layer in layers:
        shards.setdefault(layer // CONTEXT_SHARD_LAYERS, []).append(layer)
    return list(shards.items())


def shard_graph_inventories(inventory: dict, graph_names: list[str]) -> dict[str, dict]:
    graphs = inventory.get("info", {}).get("graphs", [])
    actual = [graph.get("info", {}).get("graphName") for graph in graphs]
    if len(actual) != len(graph_names) or set(actual) != set(graph_names):
        raise ValueError("context shard must contain exactly its requested layer graphs")
    return {graph["info"]["graphName"]: {
                **inventory, "info": {**inventory["info"], "graphs": [graph]}}
            for graph in graphs}


def validate_output_location(artifact: Path, output: Path) -> None:
    if output.resolve().is_relative_to(artifact.resolve()):
        raise ValueError("decoder output must be outside the immutable source artifact")


def verify_build_sources(receipt: dict, manifest_path: Path,
                         model_source: Path, adapter: Path) -> None:
    sources = {
        manifest_path: receipt["source_manifest_sha256"],
        model_source: receipt["model_source_sha256"],
        adapter / "libOpPkgExample_x86.so": receipt["op_package_sha256"],
        adapter / "op_package_build_receipt.json": receipt["op_package_build_receipt_sha256"],
        **{adapter / name: digest
           for name, digest in receipt["op_package_runtime_sha256"].items()},
    }
    for source, digest in sources.items():
        if not source.is_file() or sha256(source) != digest:
            raise RuntimeError(f"decoder build source changed during generation: {source}")


def build(args: argparse.Namespace) -> None:
    execution_plan = canonical_execution_plan(
        getattr(args, "decoder_execution_plan", "decoder-layer-fused-encode-attention"))
    if execution_plan not in ("decoder-layer-separate-encode-attention", "decoder-layer-fused-encode-attention"):
        raise ValueError("decoder context builder requires a decoder-layer plan")
    artifact = args.artifact_dir.resolve()
    output = args.output_dir.resolve()
    validate_output_location(artifact, output)
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    model = manifest["model"]
    if int(model["head_dim"]) != 128:
        raise ValueError("minimal decoder-layer supports head_dim=128")
    if int(model["num_key_value_heads"]) != 8:
        raise ValueError("minimal decoder-layer supports exactly 8 KV heads")
    if not 1 <= args.rows <= 128 or args.capacity < args.rows or args.capacity % 32:
        raise ValueError("rows must be in [1,128]; capacity >= rows and divisible by 32")
    weights_only = getattr(args, "source_weights_only", False)
    for graph in manifest["graphs"].values():
        if not weights_only and graph["qnn"].get("numeric_format") != "fp16":
            raise ValueError("decoder-layer requires an all-FP16 source artifact")
    layers = (list(range(int(model["num_hidden_layers"])))
              if args.layers == "all" else [int(v) for v in args.layers.split(",")])
    if len(layers) != len(set(layers)) or any(
            layer < 0 or layer >= int(model["num_hidden_layers"]) for layer in layers):
        raise ValueError("invalid layer indices")
    shards = group_context_layers(layers)
    adapter = args.adapter_dir.resolve()
    package = adapter / "libOpPkgExample_x86.so"
    if not package.is_file():
        raise FileNotFoundError(package)
    runtime_sha256 = {name: sha256(adapter / name) for name in (
        "libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so")}
    package_receipt = json.loads((adapter / "op_package_build_receipt.json").read_text())
    if package_receipt.get("profile_instrumented") is not False:
        raise ValueError("decoder-layer requires an unprofiled op package")
    package_hashes = {**runtime_sha256, package.name: sha256(package)}
    if package_receipt.get("artifact_sha256") != package_hashes:
        raise ValueError("op package receipt must bind the exact ARM/V81/x86 artifacts")
    qnn = QnnEnv.discover(args.sdk_root)
    env = qnn.process_env(extra_pythonpath=True)
    env["PATH"] = f"{qnn.host_bin}:{env.get('PATH', '')}"
    output.mkdir(parents=True, exist_ok=True)
    if not args.force and ((output / "decoder_layer_receipt.json").exists()
                          or any(output.glob("decoder_layer*_r*.SM8850.bin"))):
        raise FileExistsError("output contains decoder contexts; use a new directory "
                              "or --force for an intentional rebuild")
    contexts = []
    receipt = {"schema_version": 2, "context_shard_layers": CONTEXT_SHARD_LAYERS,
               "execution_plan": execution_plan,
               "source_weights_only": weights_only,
               "output_numeric_format": "fp16",
               "status": "BUILDING", "requested_layers": layers,
               "source_manifest_sha256": sha256(manifest_path),
               "model": model, "rows": args.rows, "capacity": args.capacity,
               "kv_state_contract": "current_packed_split_io_slots_v1",
               "kv_state_bytes": state_layout(model, 0, args.capacity)[1],
               "state_layout_words": 12,
               "debug_outputs": args.debug_outputs,
               "builder_source_sha256": sha256(Path(__file__)),
               "sdk_version": qnn.sdk_root.name,
               "model_source_sha256": sha256(MODEL_SOURCE),
               "op_package_sha256": sha256(package),
               "op_package_build_receipt_sha256": sha256(adapter / "op_package_build_receipt.json"),
               "op_package_runtime_sha256": runtime_sha256, "contexts": contexts}
    publish_receipt(output, receipt)
    for context_index, shard_layers in shards:
        base = f"decoder_layers_s{context_index:03d}_r{args.rows}"
        graph_names = [decoder_layer_graph_name(layer, args.rows, execution_plan)
                       for layer in shard_layers]
        with tempfile.TemporaryDirectory(prefix=base + "-", dir=output) as temporary:
            work = Path(temporary)
            static = work / "static"
            env["TQ_DECODER_LAYER_STATIC_DIR"] = str(static)
            libraries = []
            layer_weights = {}
            for layer, graph_name in zip(shard_layers, graph_names):
                # Every library has its own immutable tensor directory. The
                # graph-scoped tensor names themselves remain unchanged.
                layer_weights[layer] = write_static(
                    artifact, manifest, layer, static / graph_name, args.capacity)
                definitions = {
                    "TQ_LAYER_GRAPH_NAME": json.dumps(graph_name),
                    "TQ_LAYER_DEBUG": int(args.debug_outputs),
                    "TQ_LAYER_SPLIT_KV_OPS": int(execution_plan == "decoder-layer-separate-encode-attention"),
                    "TQ_LAYER_ROWS": args.rows, "TQ_LAYER_CAPACITY": args.capacity,
                    "TQ_LAYER_HIDDEN": int(model["hidden_size"]),
                    "TQ_LAYER_INTERMEDIATE": int(model["intermediate_size"]),
                    "TQ_LAYER_QUERY_HEADS": int(model["num_attention_heads"]),
                    "TQ_LAYER_KV_HEADS": int(model["num_key_value_heads"]),
                    "TQ_LAYER_HEAD_DIM": int(model["head_dim"]),
                }
                model_base = f"decoder_layer_l{layer:03d}_r{args.rows}"
                source = work / f"{model_base}.cpp"
                source.write_text("".join(f"#define {key} {value}\n"
                                          for key, value in definitions.items())
                                  + MODEL_SOURCE.read_text())
                print(f"build {graph_name} in shard {context_index}", flush=True)
                library_dir = work / f"lib_l{layer:03d}"
                run([str(qnn.tool("qnn-model-lib-generator")), "-c", str(source),
                     "-t", "x86_64-linux-clang", "-l", model_base,
                     "-o", str(library_dir)],
                    env, output / f"{model_base}.model.log", work)
                libraries.append(library_dir / "x86_64-linux-clang" /
                                 f"lib{model_base}.so")
            target = work / "htp_target.json"
            target.write_text(json.dumps({"devices": [{"device_id": 0,
                                                       "soc_id": 87,
                                                       "dsp_arch": "v81"}],
                                          "graphs": [{"graph_names": graph_names,
                                                      "vtcm_mb": 4}]}))
            wrapper = work / "htp_wrapper.json"
            wrapper.write_text(json.dumps({"backend_extensions": {
                "shared_library_path": str(qnn.backend("libQnnHtpNetRunExtensions.so")),
                "config_file_path": str(target)}}))
            run([str(qnn.tool("qnn-context-binary-generator")),
                 "--backend", str(qnn.backend("libQnnHtp.so")),
                 "--model", ",".join(map(str, libraries)), "--op_packages",
                 f"{package}:exampleInterfaceProvider",
                 "--config_file", str(wrapper), "--htp_socs", "sm8850",
                 "--input_output_tensor_mem_type", "memhandle",
                 "--binary_file", base, "--output_dir", str(work)],
                env, output / f"{base}.context.log", work)
            binary = work / f"{base}.SM8850.bin"
            if not binary.is_file():
                # Native model generation may omit the multi-SoC suffix.
                binary = work / f"{base}.bin"
            inventory = work / "context.json"
            run([str(qnn.tool("qnn-context-binary-utility")), "--context_binary",
                 str(binary), "--json_file", str(inventory)],
                env, output / f"{base}.inventory.log")
            graph_inventories = shard_graph_inventories(
                json.loads(inventory.read_text()), graph_names)
            digest, binary_bytes = sha256(binary), binary.stat().st_size
            shard_entries = []
            for layer, graph_name in zip(shard_layers, graph_names):
                context_entry = {
                    "layer": layer, "context_index": context_index,
                    "graph_name": graph_name, "binary": f"{base}.SM8850.bin",
                    "sha256": digest, "bytes": binary_bytes,
                    "source_weights": layer_weights[layer],
                    "state_layout": state_layout(model, layer, args.capacity),
                    "io": graph_inventories[graph_name]}
                validate_inventory(context_entry["io"], graph_name, model,
                                    args.rows, args.capacity, args.debug_outputs)
                shard_entries.append(context_entry)
            os.replace(binary, output / f"{base}.SM8850.bin")
            contexts.extend(shard_entries)
            publish_receipt(output, receipt)
        print(f"built shard {context_index}: {len(shard_layers)} graphs, "
              f"{binary_bytes} bytes", flush=True)
    verify_build_sources(receipt, manifest_path, MODEL_SOURCE, adapter)
    receipt["status"] = "BUILT_REQUIRES_HARDWARE_CORRECTNESS"
    publish_receipt(output, receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True,
                        help="unified adapter built with --build-x86; binds all package hashes")
    parser.add_argument("--sdk-root", type=Path)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=1024)
    parser.add_argument("--layers", default="0", help="comma-separated indices, or all")
    parser.add_argument("--decoder-execution-plan",
                        choices=DECODER_LAYER_PLANS,
                        default="decoder-layer-fused-encode-attention")
    parser.add_argument("--debug-outputs", action="store_true")
    parser.add_argument("--source-weights-only", action="store_true",
                        help="build native FP16 from verified BF16 weights; do not reuse source DLCs or contexts")
    parser.add_argument("--force", action="store_true",
                        help="intentionally rebuild an existing output directory")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
