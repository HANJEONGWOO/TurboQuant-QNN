#!/usr/bin/env python3
"""Build and run one Qwen3 decoder layer across the S26 CPU and HTP.

This is the Phase 2B *on-device correctness harness*, not the final resident
runtime.  Every numerical operation runs on the phone, but a device shell script
sequences ``qnn-net-run`` HTP processes around a small native CPU executable.

The supported first slice is deliberately strict: batch 1, layer 0 by default,
fixed prefill plus single-token decode, W8A16 linear DLCs, and symmetric
``tq4-lm-wht`` KV storage with no sink/recent/QJL path.

Typical flow::

    python scripts/phase2_device_layer.py export --local-files-only
    python scripts/phase2_device_layer.py build
    python scripts/phase2_device_layer.py stage --stage-dir /mnt/c/qnn-layer-stage
    python scripts/phase2_device_layer.py run --stage-dir /mnt/c/qnn-layer-stage \
      --adb /mnt/c/adb/adb.exe
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from turboquant_qnn.hf_cache import TurboQuantCache, cache_policy
from turboquant_qnn.runtime.attention import CustomAttentionRouter
from turboquant_qnn.runtime.device_kv import (
    QNN_DATATYPE_FLOAT_32,
    QNN_DATATYPE_UFIXED_POINT_16,
    DeviceKVLayout,
    inspect_device_kv_cache,
)
from turboquant_qnn.runtime.qnn_env import QnnEnv
from turboquant_qnn.quantizer import TurboQuantizer
from turboquant_qnn.rotations import SignedHadamardRotation


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ARTIFACT_DIR = ROOT / ".phase2_device_layer" / "qwen3-1.7b-layer0"
DEFAULT_REMOTE_DIR = "/data/local/tmp/turboquant-phase2-layer"
DEFAULT_EVAL_TEXT = (
    "TurboQuant validates a complete decoder layer on the phone before moving "
    "the compressed attention kernel onto the HTP."
)
CALIBRATION_TEXTS = (
    "Held out calibration sample about mobile neural network execution and memory bandwidth.",
    "A separate prompt describes causal attention, grouped query heads, and rotary embeddings.",
    "Quantized matrix multiplication needs representative activations that never reuse evaluation text.",
    "The final calibration passage covers decoder residual paths and gated feed forward networks.",
)
LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DEVICE_LINEAR_TAGS = ("q", "k", "v", "o", "gate", "up", "down")
TARGET_MODELS = ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B")
DEVICE_STAGE_ENTRIES = (
    "dlc",
    "inputs",
    "static",
    "manifest.json",
    "phase2_cpu_layer",
    "qnn-net-run",
    "libQnnHtp.so",
    "libQnnHtpPrepare.so",
    "libQnnHtpV81Stub.so",
    "libQnnSystem.so",
    "libQnnModelDlc.so",
    "libQnnHtpV81Skel.so",
    "run_device.sh",
    "stage_provenance.json",
)
STAGE_PROVENANCE_SCHEMA = 1
ATTENTION_LOG_PATTERN = re.compile(
    r"^CPU_TQ_ATTENTION rows=(\d+) past=(\d+) cache=(\d+) "
    r"milliseconds=([0-9.eE+-]+)$"
)
DEVICE_KV_ATTACH_PATTERN = re.compile(
    r"^DEVICE_KV_ATTACH abi=([0-9a-f]{64}) layer=(\d+) sequence=(\d+) generation=(\d+) "
    r"created=([01]) file_bytes=(\d+) inode=(\d+) mmap_alignment=(\d+)$"
)
DEVICE_KV_COMMIT_PATTERN = re.compile(
    r"^DEVICE_KV_COMMIT abi=([0-9a-f]{64}) layer=(\d+) position=(\d+) rows=(\d+) "
    r"before=(\d+) after=(\d+) generation=(\d+) file_bytes=(\d+) inode=(\d+)$"
)
DEVICE_KV_IO_PATTERN = re.compile(r"^DEVICE_KV_IO (?P<fields>.+)$")
DEVICE_TRANSFER_PATTERN = re.compile(r"^DEVICE_TRANSFER_SUMMARY (?P<fields>.+)$")


def _key_value_fields(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for field in text.split():
        key, separator, value = field.partition("=")
        if not separator or not key or key in result:
            raise ValueError(f"invalid key=value log field: {field}")
        result[key] = value
    return result


def _new_device_kv_interface(manifest: dict[str, object], max_tokens: int) -> dict[str, object]:
    required_tokens = int(manifest["prefill_tokens"]) + int(manifest["decode_steps"])
    if max_tokens < required_tokens:
        raise ValueError(
            f"max cache tokens {max_tokens} is smaller than the {required_tokens}-token schedule"
        )
    layout = DeviceKVLayout(
        num_layers=1,
        num_kv_heads=int(manifest["num_key_value_heads"]),
        head_dim=int(manifest["head_dim"]),
        max_tokens=max_tokens,
        batch_size=int(manifest["batch_size"]),
    )
    descriptor = layout.to_manifest(layer_index=0)
    descriptor["model_layer"] = int(manifest["layer"])
    q_heads = int(manifest["num_attention_heads"])
    descriptor["projection"]["bridge_strides_bytes"] = {
        "prefill_q": layout.projection_strides_bytes(
            sequence=int(manifest["prefill_tokens"]), heads=q_heads, element_bytes=4
        ),
        "prefill_kv": layout.projection_strides_bytes(
            sequence=int(manifest["prefill_tokens"]),
            heads=layout.num_kv_heads,
            element_bytes=4,
        ),
        "decode_q": layout.projection_strides_bytes(sequence=1, heads=q_heads, element_bytes=4),
        "decode_kv": layout.projection_strides_bytes(
            sequence=1, heads=layout.num_kv_heads, element_bytes=4
        ),
    }
    canonical = json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()
    descriptor["abi_id"] = hashlib.sha256(canonical).hexdigest()
    return descriptor


def _ensure_device_kv_interface(
    manifest: dict[str, object], *, default_max_tokens: int = 4096
) -> bool:
    existing = manifest.get("device_kv_interface")
    max_tokens = int(existing["max_tokens"]) if existing else default_max_tokens
    expected = _new_device_kv_interface(manifest, max_tokens)
    if existing is None:
        manifest["device_kv_interface"] = expected
        return True
    if existing != expected:
        raise ValueError("manifest device_kv_interface is stale or internally inconsistent")
    return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _tree_hashes(root: Path) -> dict[str, str]:
    if not root.is_dir():
        raise FileNotFoundError(f"missing staged directory: {root}")
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _stage_payload_hashes(stage_dir: Path) -> dict[str, str]:
    """Hash every file pushed to the device, excluding the provenance record itself."""

    hashes: dict[str, str] = {}
    for name in DEVICE_STAGE_ENTRIES:
        if name == "stage_provenance.json":
            continue
        entry = stage_dir / name
        if not entry.exists():
            raise FileNotFoundError(f"stage is incomplete; missing {entry}")
        files = [entry] if entry.is_file() else sorted(entry.rglob("*"))
        for path in files:
            if path.is_file():
                hashes[path.relative_to(stage_dir).as_posix()] = _sha256(path)
    return dict(sorted(hashes.items()))


def _write_f32(path: Path, values: torch.Tensor | np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(values, torch.Tensor):
        array = values.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    else:
        array = np.asarray(values, dtype=np.float32)
    array.tofile(path)


def _linear_modules(layer) -> dict[str, torch.nn.Linear]:
    modules = {
        "q_proj": layer.self_attn.q_proj,
        "k_proj": layer.self_attn.k_proj,
        "v_proj": layer.self_attn.v_proj,
        "o_proj": layer.self_attn.o_proj,
        "gate_proj": layer.mlp.gate_proj,
        "up_proj": layer.mlp.up_proj,
        "down_proj": layer.mlp.down_proj,
    }
    if tuple(modules) != LINEAR_NAMES:
        raise RuntimeError("internal linear ordering changed")
    return modules


def _enough_tokens(tokenizer, text: str, count: int) -> torch.Tensor:
    expanded = text
    for _ in range(8):
        ids = tokenizer(expanded, return_tensors="pt", add_special_tokens=True).input_ids
        if ids.shape[1] >= count:
            return ids[:, :count]
        expanded = expanded + " " + text
    raise ValueError(f"text produced only {ids.shape[1]} tokens; need {count}")


def _schedule(input_ids: torch.Tensor, prefill_tokens: int, decode_steps: int):
    yield "prefill", input_ids[:, :prefill_tokens], 0
    for index in range(decode_steps):
        position = prefill_tokens + index
        yield f"decode_{index:03d}", input_ids[:, position : position + 1], position


@contextmanager
def _capture_linear_inputs(layer, destination):
    handles = []
    for name, module in _linear_modules(layer).items():
        def hook(_module, inputs, op_name=name):
            activation = inputs[0].detach().to(torch.float32).reshape(-1, inputs[0].shape[-1])
            destination[op_name][activation.shape[0]].append(activation.cpu().contiguous().numpy())

        handles.append(module.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _run_layer_schedule(
    model,
    input_ids: torch.Tensor,
    *,
    layer_index: int,
    prefill_tokens: int,
    decode_steps: int,
    policy: str,
    output_dir: Path | None = None,
) -> list[dict[str, object]]:
    layer = model.model.layers[layer_index]
    cache = TurboQuantCache(model.config, cache_policy(policy))
    records: list[dict[str, object]] = []
    with torch.inference_mode(), CustomAttentionRouter(model):
        for name, ids, position_start in _schedule(input_ids, prefill_tokens, decode_steps):
            hidden = model.model.embed_tokens(ids).to(torch.float32)
            rows = hidden.shape[1]
            positions = torch.arange(position_start, position_start + rows).unsqueeze(0)
            cosine, sine = model.model.rotary_emb(hidden, positions)
            output = layer(
                hidden,
                position_ids=positions,
                position_embeddings=(cosine, sine),
                past_key_values=cache,
                use_cache=True,
            )
            record: dict[str, object] = {
                "name": name,
                "rows": rows,
                "position_start": position_start,
                "graph_shape": "prefill" if rows == prefill_tokens else "decode",
            }
            if output_dir is not None:
                input_path = output_dir / "inputs" / f"{name}_hidden.raw"
                cosine_path = output_dir / "inputs" / f"{name}_cos.raw"
                sine_path = output_dir / "inputs" / f"{name}_sin.raw"
                reference_path = output_dir / "reference" / f"{name}_layer_output.raw"
                _write_f32(input_path, hidden.squeeze(0))
                _write_f32(cosine_path, cosine.squeeze(0))
                _write_f32(sine_path, sine.squeeze(0))
                _write_f32(reference_path, output.squeeze(0))
                record.update(
                    {
                        "hidden": str(input_path.relative_to(output_dir)),
                        "cosine": str(cosine_path.relative_to(output_dir)),
                        "sine": str(sine_path.relative_to(output_dir)),
                        "reference": str(reference_path.relative_to(output_dir)),
                    }
                )
            records.append(record)
    if cache.layers[layer_index].get_seq_length() != prefill_tokens + decode_steps:
        raise RuntimeError("reference schedule did not preserve the layer KV cache")
    return records


def export_artifacts(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    artifact_dir = args.artifact_dir.resolve()
    if (artifact_dir / "manifest.json").exists() and not args.force:
        raise FileExistsError(f"artifact already exists: {artifact_dir}; pass --force to replace it")
    if args.force and artifact_dir.exists():
        shutil.rmtree(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    total_tokens = args.prefill_tokens + args.decode_steps
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, local_files_only=args.local_files_only
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        local_files_only=args.local_files_only,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).eval()
    model.to("cpu")
    text_config = model.config.get_text_config(decoder=True)
    if not 0 <= args.layer < text_config.num_hidden_layers:
        raise ValueError(f"layer {args.layer} is outside [0,{text_config.num_hidden_layers})")
    if args.policy != "tq4-lm-wht":
        raise ValueError("the native CPU runner currently supports only tq4-lm-wht")
    if text_config.head_dim & (text_config.head_dim - 1):
        raise ValueError("native signed-WHT requires a power-of-two head_dim")

    evaluation_ids = _enough_tokens(tokenizer, args.text, total_tokens)
    steps = _run_layer_schedule(
        model,
        evaluation_ids,
        layer_index=args.layer,
        prefill_tokens=args.prefill_tokens,
        decode_steps=args.decode_steps,
        policy=args.policy,
        output_dir=artifact_dir,
    )

    layer = model.model.layers[args.layer]
    captures = defaultdict(lambda: defaultdict(list))
    with _capture_linear_inputs(layer, captures):
        for text in CALIBRATION_TEXTS[: args.calibration_prompts]:
            calibration_ids = _enough_tokens(tokenizer, text, total_tokens)
            _run_layer_schedule(
                model,
                calibration_ids,
                layer_index=args.layer,
                prefill_tokens=args.prefill_tokens,
                decode_steps=args.decode_steps,
                policy=args.policy,
            )

    weights_dir = artifact_dir / "weights"
    calibration_dir = artifact_dir / "calibration"
    weights_dir.mkdir(parents=True, exist_ok=True)
    calibration_dir.mkdir(parents=True, exist_ok=True)
    linear_manifest: dict[str, object] = {}
    for name, module in _linear_modules(layer).items():
        weight_path = weights_dir / f"{name}.npz"
        weight = module.weight.detach().to(torch.float32).cpu().contiguous().numpy()
        bias = (
            np.zeros(0, dtype=np.float32)
            if module.bias is None
            else module.bias.detach().to(torch.float32).cpu().contiguous().numpy()
        )
        np.savez(weight_path, weight=weight, bias=bias)
        calibration_paths: dict[str, str] = {}
        for graph_shape, rows in (("prefill", args.prefill_tokens), ("decode", 1)):
            samples = captures[name][rows]
            if not samples:
                raise RuntimeError(f"no held-out {graph_shape} calibration captured for {name}")
            calibration = np.stack(samples).astype(np.float32)
            calib_path = calibration_dir / f"{graph_shape}_{name}.npy"
            np.save(calib_path, calibration)
            calibration_paths[graph_shape] = str(calib_path.relative_to(artifact_dir))
        linear_manifest[name] = {
            "in_features": module.in_features,
            "out_features": module.out_features,
            "weight": str(weight_path.relative_to(artifact_dir)),
            "calibration": calibration_paths,
        }

    static_dir = artifact_dir / "static"
    _write_f32(static_dir / "input_layernorm.raw", layer.input_layernorm.weight)
    _write_f32(static_dir / "post_attention_layernorm.raw", layer.post_attention_layernorm.weight)
    _write_f32(static_dir / "q_norm.raw", layer.self_attn.q_norm.weight)
    _write_f32(static_dir / "k_norm.raw", layer.self_attn.k_norm.weight)

    tq_cache = TurboQuantCache(model.config, cache_policy(args.policy)).layers[args.layer]
    key_quantizer = tq_cache.key_quantizer
    value_quantizer = tq_cache.value_quantizer
    if not isinstance(key_quantizer, TurboQuantizer) or not isinstance(
        value_quantizer, TurboQuantizer
    ):
        raise TypeError("native runner requires TurboQuantizer for both K and V")
    if not isinstance(key_quantizer.rotation, SignedHadamardRotation) or not isinstance(
        value_quantizer.rotation, SignedHadamardRotation
    ):
        raise TypeError("native runner requires signed-WHT rotations")
    if key_quantizer.mse_bits != 4 or value_quantizer.mse_bits != 4:
        raise ValueError("native runner requires 4-bit K and V")
    if key_quantizer.qjl is not None or value_quantizer.qjl is not None:
        raise ValueError("native runner does not support QJL")
    _write_f32(static_dir / "key_signs_in.raw", key_quantizer.rotation.signs_in)
    _write_f32(static_dir / "key_signs_out.raw", key_quantizer.rotation.signs_out)
    _write_f32(static_dir / "value_signs_in.raw", value_quantizer.rotation.signs_in)
    _write_f32(static_dir / "value_signs_out.raw", value_quantizer.rotation.signs_out)
    if not torch.equal(key_quantizer.codebook, value_quantizer.codebook):
        raise ValueError("native symmetric cache expects one shared K/V codebook")
    _write_f32(static_dir / "codebook.raw", key_quantizer.codebook)

    hidden_size = int(text_config.hidden_size)
    intermediate_size = int(text_config.intermediate_size)
    head_dim = int(text_config.head_dim)
    q_heads = int(text_config.num_attention_heads)
    kv_heads = int(text_config.num_key_value_heads)
    manifest: dict[str, object] = {
        "schema_version": 1,
        "scope": "one_decoder_layer_on_device_correctness_harness",
        "model": args.model,
        "revision": args.revision or getattr(model.config, "_commit_hash", None),
        "supported_target_models": list(TARGET_MODELS),
        "layer": args.layer,
        "model_num_hidden_layers": int(text_config.num_hidden_layers),
        "policy": args.policy,
        "weight_quantization": "W8A16_per_row",
        "batch_size": 1,
        "prefill_tokens": args.prefill_tokens,
        "decode_steps": args.decode_steps,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": float(text_config.rms_norm_eps),
        "attention_scaling": 1.0 / math.sqrt(head_dim),
        "input_ids": evaluation_ids.flatten().tolist(),
        "steps": steps,
        "linears": linear_manifest,
        "static": {
            "input_layernorm": "static/input_layernorm.raw",
            "post_attention_layernorm": "static/post_attention_layernorm.raw",
            "q_norm": "static/q_norm.raw",
            "k_norm": "static/k_norm.raw",
            "key_signs_in": "static/key_signs_in.raw",
            "key_signs_out": "static/key_signs_out.raw",
            "value_signs_in": "static/value_signs_in.raw",
            "value_signs_out": "static/value_signs_out.raw",
            "codebook": "static/codebook.raw",
        },
    }
    manifest["device_kv_interface"] = _new_device_kv_interface(
        manifest, args.max_cache_tokens
    )
    tracked = [path for path in artifact_dir.rglob("*") if path.is_file()]
    manifest["sha256"] = {
        str(path.relative_to(artifact_dir)): _sha256(path) for path in sorted(tracked)
    }
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"exported {args.model} layer {args.layer} to {artifact_dir}")
    print(f"schedule: prefill={args.prefill_tokens}, decode={args.decode_steps}")


def _load_manifest(artifact_dir: Path) -> dict[str, object]:
    path = artifact_dir / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"run export first; missing {path}")
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError(f"unsupported manifest schema: {manifest.get('schema_version')}")
    return manifest


QNN_DTYPE_NAMES = {
    QNN_DATATYPE_FLOAT_32: "QNN_DATATYPE_FLOAT_32",
    QNN_DATATYPE_UFIXED_POINT_16: "QNN_DATATYPE_UFIXED_POINT_16",
}


def _qnn_tensor_metadata(name: str, tensor: dict[str, object]) -> dict[str, object]:
    data_type = int(tensor["data_type"])
    unquantized_type = int(tensor["unquantized_data_type"])
    metadata: dict[str, object] = {
        "name": name,
        "data_format": "QNN_TENSOR_DATA_FORMAT_DENSE" if tensor["dataFormat"] == 0 else tensor["dataFormat"],
        "native_dtype": QNN_DTYPE_NAMES.get(data_type, f"QNN_DATATYPE_0x{data_type:04x}"),
        "native_dtype_value": data_type,
        "unquantized_dtype": QNN_DTYPE_NAMES.get(
            unquantized_type, f"QNN_DATATYPE_0x{unquantized_type:04x}"
        ),
        "unquantized_dtype_value": unquantized_type,
        "dimensions": [int(value) for value in tensor["dims"]],
    }
    scale_offset = tensor.get("quant_params", {}).get("scale_offset")
    if scale_offset:
        metadata["scale_offset"] = {
            "bitwidth": int(scale_offset["bitwidth"]),
            "scale": float(scale_offset["scale"]),
            "offset": int(scale_offset["offset"]),
            "dequantization": "real=(uint16+offset)*scale",
        }
    return metadata


def _inspect_dlc_io(env: QnnEnv, dlc_path: Path) -> dict[str, object]:
    tool = env.sdk_root / "bin" / "x86_64-linux-clang" / "qairt-dlc-to-json"
    if not tool.exists():
        raise FileNotFoundError(f"QAIRT DLC metadata tool missing: {tool}")
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "dlc.json"
        result = subprocess.run(
            [str(tool), "-i", str(dlc_path), "-o", str(output)],
            env=env.process_env(extra_pythonpath=True),
            text=True,
            capture_output=True,
        )
        if result.returncode != 0 or not output.exists():
            raise RuntimeError(
                f"failed to inspect {dlc_path.name}\nstdout:\n{result.stdout[-2000:]}\n"
                f"stderr:\n{result.stderr[-2000:]}"
            )
        tensors = json.loads(output.read_text())["graph"]["tensors"]
    inputs = [(name, tensor) for name, tensor in tensors.items() if tensor["type"] == 0]
    outputs = [(name, tensor) for name, tensor in tensors.items() if tensor["type"] == 1]
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(
            f"{dlc_path.name} must have one APP_WRITE input and one APP_READ output"
        )
    metadata = {
        "input": _qnn_tensor_metadata(*inputs[0]),
        "output": _qnn_tensor_metadata(*outputs[0]),
        "bridge_file_dtype": "QNN_DATATYPE_FLOAT_32",
        "bridge_file_element_bytes": 4,
        "bridge_file_alignment_bytes": 1,
        "qnn_client_buffer_alignment": "not observable through qnn-net-run",
        "dlc_sha256": _sha256(dlc_path),
    }
    for direction in ("input", "output"):
        tensor = metadata[direction]
        if tensor["native_dtype_value"] != QNN_DATATYPE_UFIXED_POINT_16:
            raise ValueError(
                f"{dlc_path.name} {direction} is {tensor['native_dtype']}, expected W8A16 uFxp16"
            )
        if tensor["data_format"] != "QNN_TENSOR_DATA_FORMAT_DENSE":
            raise ValueError(f"{dlc_path.name} {direction} is not a dense QNN tensor")
    return metadata


def _validate_qnn_tensor_contract(
    graph: str,
    direction: str,
    tensor: dict[str, object],
    *,
    expected_name: str,
    expected_dimensions: list[int],
) -> None:
    context = f"{graph} {direction}"
    if tensor.get("name") != expected_name:
        raise ValueError(
            f"{context} tensor is named {tensor.get('name')!r}, expected {expected_name!r}"
        )
    if tensor.get("data_format") != "QNN_TENSOR_DATA_FORMAT_DENSE":
        raise ValueError(f"{context} is not a dense QNN tensor")
    if int(tensor.get("native_dtype_value", -1)) != QNN_DATATYPE_UFIXED_POINT_16:
        raise ValueError(f"{context} is not native QNN uFxp16")
    if int(tensor.get("unquantized_dtype_value", -1)) != QNN_DATATYPE_FLOAT_32:
        raise ValueError(f"{context} does not expose an unquantized float32 file boundary")
    dimensions = [int(value) for value in tensor.get("dimensions", [])]
    if dimensions != expected_dimensions:
        raise ValueError(f"{context} dimensions {dimensions} != {expected_dimensions}")
    scale_offset = tensor.get("scale_offset")
    if not isinstance(scale_offset, dict):
        raise ValueError(f"{context} is missing per-tensor scale/offset metadata")
    if int(scale_offset.get("bitwidth", -1)) != 16:
        raise ValueError(f"{context} quantization bitwidth is not 16")
    scale = float(scale_offset.get("scale", float("nan")))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{context} quantization scale must be finite and positive")
    try:
        int(scale_offset["offset"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{context} has an invalid quantization offset") from error


def _validate_qnn_io_contract(manifest: dict[str, object]) -> None:
    expected_graphs = {
        f"{graph_shape}_{name}" for graph_shape in ("prefill", "decode") for name in LINEAR_NAMES
    }
    qnn_io = manifest.get("qnn_io")
    if not isinstance(qnn_io, dict) or set(qnn_io) != expected_graphs:
        raise ValueError("manifest QNN I/O metadata does not cover all 14 DLCs")
    for graph_shape, rows in (("prefill", manifest["prefill_tokens"]), ("decode", 1)):
        for name in LINEAR_NAMES:
            graph = f"{graph_shape}_{name}"
            metadata = qnn_io[graph]
            if (
                metadata.get("bridge_file_dtype") != "QNN_DATATYPE_FLOAT_32"
                or int(metadata.get("bridge_file_element_bytes", -1)) != 4
                or int(metadata.get("bridge_file_alignment_bytes", -1)) != 1
            ):
                raise ValueError(f"{graph} has an invalid qnn-net-run float32 file contract")
            linear = manifest["linears"][name]
            _validate_qnn_tensor_contract(
                graph,
                "input",
                metadata.get("input", {}),
                expected_name="x",
                expected_dimensions=[int(rows), int(linear["in_features"])],
            )
            _validate_qnn_tensor_contract(
                graph,
                "output",
                metadata.get("output", {}),
                expected_name="y",
                expected_dimensions=[int(rows), int(linear["out_features"])],
            )
            digest = str(metadata.get("dlc_sha256", ""))
            if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"{graph} has an invalid DLC SHA-256")


def build_dlcs(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    env = QnnEnv.discover(sdk_root=args.sdk_root, builder_python=args.builder_python)
    changed = _ensure_device_kv_interface(manifest)
    dlc_dir = artifact_dir / "dlc"
    dlc_dir.mkdir(parents=True, exist_ok=True)
    builder = ROOT / "src" / "turboquant_qnn" / "runtime" / "_dlc_builder.py"
    for graph_shape, rows in (("prefill", manifest["prefill_tokens"]), ("decode", 1)):
        for name in LINEAR_NAMES:
            target = dlc_dir / f"{graph_shape}_{name}.dlc"
            if target.exists() and not args.force:
                print(f"reuse {target.name}")
                continue
            linear = manifest["linears"][name]
            weight_payload = np.load(artifact_dir / linear["weight"])
            calibration = np.load(artifact_dir / linear["calibration"][graph_shape])
            with tempfile.TemporaryDirectory(dir=artifact_dir) as temp:
                payload = Path(temp) / "linear.npz"
                np.savez(
                    payload,
                    weight=weight_payload["weight"],
                    bias=weight_payload["bias"],
                    m=np.int64(rows),
                    calib=calibration,
                )
                temporary_target = Path(temp) / target.name
                command = [
                    str(env.builder_python),
                    str(builder),
                    "--npz",
                    str(payload),
                    "--out",
                    str(temporary_target),
                    "--sdk-root",
                    str(env.sdk_root),
                    "--weight-bits",
                    "8",
                    "--act-bits",
                    "16",
                ]
                print(f"build {target.name} with {calibration.shape[0]} held-out samples", flush=True)
                result = subprocess.run(command, text=True, capture_output=True)
                if result.returncode != 0 or not temporary_target.exists():
                    raise RuntimeError(
                        f"DLC build failed for {graph_shape}/{name}\n"
                        f"stdout:\n{result.stdout[-3000:]}\nstderr:\n{result.stderr[-3000:]}"
                    )
                os.replace(temporary_target, target)
    qnn_io: dict[str, object] = {}
    for graph_shape, rows in (("prefill", manifest["prefill_tokens"]), ("decode", 1)):
        for name in LINEAR_NAMES:
            key = f"{graph_shape}_{name}"
            metadata = _inspect_dlc_io(env, dlc_dir / f"{key}.dlc")
            expected_dimensions = [int(rows), int(manifest["linears"][name]["out_features"])]
            if metadata["output"]["dimensions"] != expected_dimensions:
                raise ValueError(
                    f"{key} output dimensions {metadata['output']['dimensions']} "
                    f"!= {expected_dimensions}"
                )
            qnn_io[key] = metadata
    if manifest.get("qnn_io") != qnn_io:
        manifest["qnn_io"] = qnn_io
        changed = True
    _validate_qnn_io_contract(manifest)
    if changed:
        (artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print("updated manifest with the device KV ABI and exact QNN tensor metadata")
    print(f"built and inspected 14 W8A16 HTP DLCs in {dlc_dir}")


def _compile_cpu_runner(ndk_root: Path, output: Path) -> None:
    compiler = (
        ndk_root
        / "toolchains"
        / "llvm"
        / "prebuilt"
        / "linux-x86_64"
        / "bin"
        / "aarch64-linux-android24-clang++"
    )
    if not compiler.exists():
        raise FileNotFoundError(f"Android compiler not found: {compiler}")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(compiler),
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-static-libstdc++",
        str(ROOT / "experiments" / "history" / "phase2" / "device" / "cpu_layer.cpp"),
        "-o",
        str(output),
    ]
    subprocess.run(command, check=True)


def _require_device_build_contract(manifest: dict[str, object]) -> dict[str, object]:
    if "device_kv_interface" not in manifest or "qnn_io" not in manifest:
        raise ValueError("run build to add the device KV ABI and QNN I/O metadata")
    _ensure_device_kv_interface(manifest)
    _validate_qnn_io_contract(manifest)
    return manifest["device_kv_interface"]


def _verify_dlc_artifacts(dlc_dir: Path, manifest: dict[str, object]) -> None:
    for graph_shape in ("prefill", "decode"):
        for name in LINEAR_NAMES:
            key = f"{graph_shape}_{name}"
            path = dlc_dir / f"{key}.dlc"
            if not path.exists():
                raise FileNotFoundError(f"run build first; missing {path}")
            expected = manifest["qnn_io"][key]["dlc_sha256"]
            if _sha256(path) != expected:
                raise RuntimeError(f"DLC provenance mismatch for {path}; run build again")


def _compile_host_cpu_runner(output: Path) -> None:
    compiler = shutil.which("g++")
    if compiler is None:
        raise FileNotFoundError("g++ is required for the host orchestration check")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(ROOT / "experiments" / "history" / "phase2" / "device" / "cpu_layer.cpp"),
            "-o",
            str(output),
        ],
        check=True,
    )


def _cpu_command(binary: Path, command: str, **arguments) -> None:
    argv = [str(binary), command]
    for name, value in arguments.items():
        argv.extend(("--" + name.replace("_", "-"), str(value)))
    subprocess.run(argv, check=True)


def run_host(args: argparse.Namespace) -> None:
    """Exercise the exact phone file ABI with x86 HTP before an adb deployment."""

    artifact_dir = args.artifact_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    kv_interface = _require_device_build_contract(manifest)
    _verify_dlc_artifacts(artifact_dir / "dlc", manifest)
    env = QnnEnv.discover(sdk_root=args.sdk_root)
    work = artifact_dir / "host_work"
    outputs = artifact_dir / "host_outputs"
    if work.exists():
        shutil.rmtree(work)
    if outputs.exists():
        shutil.rmtree(outputs)
    work.mkdir(parents=True)
    outputs.mkdir(parents=True)
    cpu_runner = work / "phase2_cpu_layer"
    _compile_host_cpu_runner(cpu_runner)
    cache = work / "tq_cache.bin"

    def htp(tag: str, graph_shape: str, op: str, input_path: Path, output_path: Path) -> None:
        output_dir = work / f"out_{tag}"
        input_list = work / f"input_{tag}.txt"
        input_list.write_text(f"x:={input_path}\n")
        command = [
            str(env.tool("qnn-net-run")),
            "--backend",
            str(env.backend("libQnnHtp.so")),
            "--dlc_path",
            str(artifact_dir / "dlc" / f"{graph_shape}_{op}.dlc"),
            "--input_list",
            str(input_list),
            "--output_dir",
            str(output_dir),
        ]
        result = subprocess.run(command, env=env.process_env(), text=True, capture_output=True)
        candidates = sorted(output_dir.glob("Result_0/*.raw"))
        if result.returncode != 0 or len(candidates) != 1:
            raise RuntimeError(
                f"x86 HTP failed for {tag}\nstdout:\n{result.stdout[-2000:]}\n"
                f"stderr:\n{result.stderr[-2000:]}"
            )
        os.replace(candidates[0], output_path)

    static = {name: artifact_dir / path for name, path in manifest["static"].items()}
    hidden = manifest["hidden_size"]
    intermediate = manifest["intermediate_size"]
    for step in manifest["steps"]:
        name = step["name"]
        rows = step["rows"]
        shape = step["graph_shape"]
        prefix = work / name
        normalized = Path(str(prefix) + "_norm.raw")
        _cpu_command(
            cpu_runner,
            "rmsnorm",
            input=artifact_dir / step["hidden"],
            weight=static["input_layernorm"],
            output=normalized,
            rows=rows,
            dim=hidden,
            eps=manifest["rms_norm_eps"],
        )
        q = Path(str(prefix) + "_q.raw")
        k = Path(str(prefix) + "_k.raw")
        v = Path(str(prefix) + "_v.raw")
        htp(name + "_q", shape, "q_proj", normalized, q)
        htp(name + "_k", shape, "k_proj", normalized, k)
        htp(name + "_v", shape, "v_proj", normalized, v)
        context = Path(str(prefix) + "_context.raw")
        _cpu_command(
            cpu_runner,
            "attention",
            q=q,
            k=k,
            v=v,
            q_norm_weight=static["q_norm"],
            k_norm_weight=static["k_norm"],
            cos=artifact_dir / step["cosine"],
            sin=artifact_dir / step["sine"],
            k_signs_in=static["key_signs_in"],
            k_signs_out=static["key_signs_out"],
            v_signs_in=static["value_signs_in"],
            v_signs_out=static["value_signs_out"],
            codebook=static["codebook"],
            cache=cache,
            output=context,
            rows=rows,
            num_query_heads=manifest["num_attention_heads"],
            num_kv_heads=manifest["num_key_value_heads"],
            head_dim=manifest["head_dim"],
            eps=manifest["rms_norm_eps"],
            scale=manifest["attention_scaling"],
            num_layers=kv_interface["num_layers"],
            layer_index=kv_interface["active_layer"],
            max_cache_tokens=kv_interface["max_tokens"],
            position_start=step["position_start"],
            abi_id=kv_interface["abi_id"],
        )
        projected = Path(str(prefix) + "_o.raw")
        htp(name + "_o", shape, "o_proj", context, projected)
        attention_residual = Path(str(prefix) + "_attention_residual.raw")
        mlp_input = Path(str(prefix) + "_mlp_input.raw")
        _cpu_command(
            cpu_runner,
            "add-rmsnorm",
            residual=artifact_dir / step["hidden"],
            branch=projected,
            weight=static["post_attention_layernorm"],
            residual_output=attention_residual,
            norm_output=mlp_input,
            rows=rows,
            dim=hidden,
            eps=manifest["rms_norm_eps"],
        )
        gate = Path(str(prefix) + "_gate.raw")
        up = Path(str(prefix) + "_up.raw")
        htp(name + "_gate", shape, "gate_proj", mlp_input, gate)
        htp(name + "_up", shape, "up_proj", mlp_input, up)
        gated = Path(str(prefix) + "_gated.raw")
        _cpu_command(
            cpu_runner,
            "silu-mul",
            gate=gate,
            up=up,
            output=gated,
            count=rows * intermediate,
        )
        down = Path(str(prefix) + "_down.raw")
        htp(name + "_down", shape, "down_proj", gated, down)
        _cpu_command(
            cpu_runner,
            "add",
            a=attention_residual,
            b=down,
            output=outputs / f"{name}.raw",
            count=rows * hidden,
        )
    metrics = compare_outputs(artifact_dir, outputs)
    (artifact_dir / "host_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"wrote {artifact_dir / 'host_metrics.json'}")


def _device_script(manifest: dict[str, object], remote_dir: str) -> str:
    hidden = manifest["hidden_size"]
    intermediate = manifest["intermediate_size"]
    q_heads = manifest["num_attention_heads"]
    kv_heads = manifest["num_key_value_heads"]
    head_dim = manifest["head_dim"]
    eps = manifest["rms_norm_eps"]
    scaling = manifest["attention_scaling"]
    kv_interface = _require_device_build_contract(manifest)
    abi_id = kv_interface["abi_id"]
    cache_layers = kv_interface["num_layers"]
    cache_layer = kv_interface["active_layer"]
    max_cache_tokens = kv_interface["max_tokens"]
    cache_bytes = kv_interface["packed_cache"]["total_bytes"]
    total_rows = sum(int(step["rows"]) for step in manifest["steps"])
    step_count = len(manifest["steps"])
    cpu_to_htp_bytes = total_rows * sum(
        int(manifest["linears"][name]["in_features"]) * 4 for name in LINEAR_NAMES
    )
    htp_to_cpu_bytes = total_rows * sum(
        int(manifest["linears"][name]["out_features"]) * 4 for name in LINEAR_NAMES
    )
    qnn_native_output_bytes = total_rows * sum(
        int(manifest["linears"][name]["out_features"]) * 2 for name in LINEAR_NAMES
    )
    avoidable_submission_bytes = total_rows * 3 * hidden * 4
    lines = [
        "#!/system/bin/sh",
        "set -eu",
        f"ROOT={remote_dir}",
        'cd "$ROOT"',
        'export LD_LIBRARY_PATH="$ROOT:/vendor/dsp/cdsp:/vendor/lib64:${LD_LIBRARY_PATH:-}"',
        'export ADSP_LIBRARY_PATH="$ROOT:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"',
        'rm -rf "$ROOT/work" "$ROOT/device_outputs"',
        'rm -f "$ROOT/tq_cache.bin"',
        'mkdir -p "$ROOT/work" "$ROOT/device_outputs"',
        f'echo "DEVICE_KV_ABI abi={abi_id} version=2 owner=S26_CPU '
        f'qnn_native=ufxp16 bridge=f32_file projection=BSHD attention_view=BHSD '
        f'cache=LHTC alignment=64 cache_bytes={cache_bytes} transpose_copies=0"',
        "run_htp() {",
        '  tag="$1"; dlc="$2"; input="$3"; output="$4"',
        '  out="$ROOT/work/out_${tag}"',
        '  list="$ROOT/work/input_${tag}.txt"',
        '  rm -rf "$out"',
        '  printf "x:=%s\\n" "$input" > "$list"',
        '  echo "HTP_LINEAR $tag"',
        '  "$ROOT/qnn-net-run" --backend "$ROOT/libQnnHtp.so" --dlc_path "$dlc" '
        '--input_list "$list" --output_dir "$out"',
        '  set -- "$out"/Result_0/*.raw',
        '  [ -f "$1" ] || { echo "missing HTP output for $tag" >&2; exit 1; }',
        '  mv "$1" "$output"',
        "}",
    ]
    static = manifest["static"]
    for step in manifest["steps"]:
        name = step["name"]
        rows = step["rows"]
        graph_shape = step["graph_shape"]
        prefix = f'$ROOT/work/{name}'
        rmsnorm = (
            f'"$ROOT/phase2_cpu_layer" rmsnorm --input "$ROOT/{step["hidden"]}" '
            f'--weight "$ROOT/{static["input_layernorm"]}" --output "{prefix}_norm.raw" '
            f'--rows {rows} --dim {hidden} --eps {eps}'
        )
        attention = (
            f'"$ROOT/phase2_cpu_layer" attention --q "{prefix}_q.raw" '
            f'--k "{prefix}_k.raw" --v "{prefix}_v.raw" '
            f'--q-norm-weight "$ROOT/{static["q_norm"]}" '
            f'--k-norm-weight "$ROOT/{static["k_norm"]}" '
            f'--cos "$ROOT/{step["cosine"]}" --sin "$ROOT/{step["sine"]}" '
            f'--k-signs-in "$ROOT/{static["key_signs_in"]}" '
            f'--k-signs-out "$ROOT/{static["key_signs_out"]}" '
            f'--v-signs-in "$ROOT/{static["value_signs_in"]}" '
            f'--v-signs-out "$ROOT/{static["value_signs_out"]}" '
            f'--codebook "$ROOT/{static["codebook"]}" --cache "$ROOT/tq_cache.bin" '
            f'--output "{prefix}_context.raw" --rows {rows} --num-query-heads {q_heads} '
            f'--num-kv-heads {kv_heads} --head-dim {head_dim} --eps {eps} --scale {scaling} '
            f'--num-layers {cache_layers} --layer-index {cache_layer} '
            f'--max-cache-tokens {max_cache_tokens} --position-start {step["position_start"]} '
            f'--abi-id {abi_id}'
        )
        add_rmsnorm = (
            f'"$ROOT/phase2_cpu_layer" add-rmsnorm --residual "$ROOT/{step["hidden"]}" '
            f'--branch "{prefix}_o.raw" --weight "$ROOT/{static["post_attention_layernorm"]}" '
            f'--residual-output "{prefix}_attn_residual.raw" '
            f'--norm-output "{prefix}_mlp_input.raw" --rows {rows} --dim {hidden} --eps {eps}'
        )
        silu_mul = (
            f'"$ROOT/phase2_cpu_layer" silu-mul --gate "{prefix}_gate.raw" '
            f'--up "{prefix}_up.raw" --output "{prefix}_gated.raw" '
            f'--count {rows * intermediate}'
        )
        final_add = (
            f'"$ROOT/phase2_cpu_layer" add --a "{prefix}_attn_residual.raw" '
            f'--b "{prefix}_down.raw" --output "$ROOT/device_outputs/{name}.raw" '
            f'--count {rows * hidden}'
        )
        lines.extend(
            [
                f'echo "LAYER_STEP {name} rows={rows} position={step["position_start"]}"',
                rmsnorm,
                f'run_htp "{name}_q" "$ROOT/dlc/{graph_shape}_q_proj.dlc" "{prefix}_norm.raw" "{prefix}_q.raw"',
                f'run_htp "{name}_k" "$ROOT/dlc/{graph_shape}_k_proj.dlc" "{prefix}_norm.raw" "{prefix}_k.raw"',
                f'run_htp "{name}_v" "$ROOT/dlc/{graph_shape}_v_proj.dlc" "{prefix}_norm.raw" "{prefix}_v.raw"',
                attention,
                f'run_htp "{name}_o" "$ROOT/dlc/{graph_shape}_o_proj.dlc" "{prefix}_context.raw" "{prefix}_o.raw"',
                add_rmsnorm,
                f'run_htp "{name}_gate" "$ROOT/dlc/{graph_shape}_gate_proj.dlc" '
                f'"{prefix}_mlp_input.raw" "{prefix}_gate.raw"',
                f'run_htp "{name}_up" "$ROOT/dlc/{graph_shape}_up_proj.dlc" "{prefix}_mlp_input.raw" "{prefix}_up.raw"',
                silu_mul,
                f'run_htp "{name}_down" "$ROOT/dlc/{graph_shape}_down_proj.dlc" '
                f'"{prefix}_gated.raw" "{prefix}_down.raw"',
                final_add,
            ]
        )
    lines.extend(
        [
            f'echo "DEVICE_TRANSFER_SUMMARY cpu_to_htp_calls={7 * step_count} '
            f'cpu_to_htp_bytes={cpu_to_htp_bytes} htp_to_cpu_calls={7 * step_count} '
            f'htp_to_cpu_bridge_bytes={htp_to_cpu_bytes} '
            f'htp_native_output_bytes={qnn_native_output_bytes} '
            f'avoidable_cpu_to_htp_calls={3 * step_count} '
            f'avoidable_cpu_to_htp_bytes={avoidable_submission_bytes} '
            f'output_relocation=rename explicit_output_copy_calls=0 '
            f'explicit_output_copy_bytes=0 qnn_internal_copies=unobserved '
            f'accounting=logical_payload_estimate hardware_traffic=unobserved"',
            'echo "DEVICE_LAYER_OK"',
            "",
        ]
    )
    return "\n".join(lines)


def _write_stage_provenance(
    stage_dir: Path, artifact_dir: Path, manifest: dict[str, object], remote_dir: str
) -> None:
    generated_script_hash = _sha256_bytes(_device_script(manifest, remote_dir).encode())
    actual_script_hash = _sha256(stage_dir / "run_device.sh")
    if actual_script_hash != generated_script_hash:
        raise RuntimeError("generated run_device.sh changed while assembling the Android stage")
    provenance = {
        "schema_version": STAGE_PROVENANCE_SCHEMA,
        "artifact_manifest_sha256": _sha256(artifact_dir / "manifest.json"),
        "cpu_runner_source_sha256": _sha256(
            ROOT / "experiments" / "history" / "phase2" / "device" / "cpu_layer.cpp"
        ),
        "generated_run_device_sha256": generated_script_hash,
        "remote_dir": remote_dir,
        "files": _stage_payload_hashes(stage_dir),
    }
    (stage_dir / "stage_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def _verify_stage_provenance(
    stage_dir: Path, artifact_dir: Path, manifest: dict[str, object], remote_dir: str
) -> None:
    provenance_path = stage_dir / "stage_provenance.json"
    if not provenance_path.exists():
        raise FileNotFoundError(
            f"Android stage has no provenance record; run stage again: {provenance_path}"
        )
    try:
        provenance = json.loads(provenance_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid Android stage provenance: {provenance_path}") from error
    expected_metadata = {
        "schema_version": STAGE_PROVENANCE_SCHEMA,
        "artifact_manifest_sha256": _sha256(artifact_dir / "manifest.json"),
        "cpu_runner_source_sha256": _sha256(
            ROOT / "experiments" / "history" / "phase2" / "device" / "cpu_layer.cpp"
        ),
        "generated_run_device_sha256": _sha256_bytes(
            _device_script(manifest, remote_dir).encode()
        ),
        "remote_dir": remote_dir,
    }
    actual_metadata = {key: provenance.get(key) for key in expected_metadata}
    if actual_metadata != expected_metadata:
        raise RuntimeError(
            "Android stage provenance is stale; run the stage command again "
            f"(expected {expected_metadata}, got {actual_metadata})"
        )
    actual_payload = _stage_payload_hashes(stage_dir)
    if provenance.get("files") != actual_payload:
        raise RuntimeError(
            "Android stage payload hashes do not match stage_provenance.json; run stage again"
        )
    if actual_payload.get("run_device.sh") != expected_metadata["generated_run_device_sha256"]:
        raise RuntimeError("Android run_device.sh is stale; run the stage command again")
    stage_manifest = stage_dir / "manifest.json"
    if _sha256(stage_manifest) != expected_metadata["artifact_manifest_sha256"]:
        raise RuntimeError("Android stage manifest is stale; run the stage command again")
    for directory in ("inputs", "static"):
        if _tree_hashes(stage_dir / directory) != _tree_hashes(artifact_dir / directory):
            raise RuntimeError(
                f"Android stage {directory} differ from the current artifact; run stage again"
            )


def stage_artifacts(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    _require_device_build_contract(manifest)
    _verify_dlc_artifacts(artifact_dir / "dlc", manifest)
    env = QnnEnv.discover(sdk_root=args.sdk_root)
    stage_dir = args.stage_dir.resolve()
    stage_dir.mkdir(parents=True, exist_ok=True)
    dlc_target = stage_dir / "dlc"
    if dlc_target.exists():
        shutil.rmtree(dlc_target)
    dlc_target.mkdir()
    for graph_shape in ("prefill", "decode"):
        for name in LINEAR_NAMES:
            filename = f"{graph_shape}_{name}.dlc"
            shutil.copy2(artifact_dir / "dlc" / filename, dlc_target / filename)
    for directory in ("inputs", "static"):
        target = stage_dir / directory
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(artifact_dir / directory, target)
    shutil.copy2(artifact_dir / "manifest.json", stage_dir / "manifest.json")

    ndk_root = Path(args.ndk_root or os.environ.get("ANDROID_NDK_ROOT", "")).expanduser()
    if not str(ndk_root) or not ndk_root.exists():
        raise FileNotFoundError("set ANDROID_NDK_ROOT or pass --ndk-root")
    _compile_cpu_runner(ndk_root, stage_dir / "phase2_cpu_layer")
    sdk = env.sdk_root
    runtime_files = [
        sdk / "bin" / "aarch64-android" / "qnn-net-run",
        sdk / "lib" / "aarch64-android" / "libQnnHtp.so",
        sdk / "lib" / "aarch64-android" / "libQnnHtpPrepare.so",
        sdk / "lib" / "aarch64-android" / "libQnnHtpV81Stub.so",
        sdk / "lib" / "aarch64-android" / "libQnnSystem.so",
        sdk / "lib" / "aarch64-android" / "libQnnModelDlc.so",
        sdk / "lib" / "hexagon-v81" / "unsigned" / "libQnnHtpV81Skel.so",
    ]
    for source in runtime_files:
        if not source.exists():
            raise FileNotFoundError(f"QAIRT runtime file missing: {source}")
        shutil.copy2(source, stage_dir / source.name)
    script = stage_dir / "run_device.sh"
    script.write_text(_device_script(manifest, args.remote_dir))
    script.chmod(0o755)
    _write_stage_provenance(stage_dir, artifact_dir, manifest, args.remote_dir)
    print(f"staged Android layer harness at {stage_dir}")


def _windows_path(path: Path) -> str:
    resolved = path.resolve()
    parts = resolved.parts
    if len(parts) >= 4 and parts[:3] == ("/", "mnt", parts[2]):
        drive = parts[2]
        if len(drive) == 1:
            return drive.upper() + ":/" + "/".join(parts[3:])
    text = str(resolved)
    if text.startswith("/mnt/") and len(text) > 6 and text[6] == "/":
        return text[5].upper() + ":" + text[6:]
    raise ValueError("Windows adb.exe requires --stage-dir under /mnt/<drive>")


def _adb_command(adb: Path, *arguments: str, capture: bool = False):
    return subprocess.run(
        [str(adb), *arguments],
        check=True,
        text=True,
        capture_output=capture,
    )


def compare_outputs(artifact_dir: Path, output_dir: Path) -> dict[str, object]:
    manifest = _load_manifest(artifact_dir)
    hidden = manifest["hidden_size"]
    results: dict[str, object] = {"steps": {}}
    for step in manifest["steps"]:
        rows = step["rows"]
        reference = np.fromfile(artifact_dir / step["reference"], dtype=np.float32)
        actual_path = output_dir / f"{step['name']}.raw"
        actual = np.fromfile(actual_path, dtype=np.float32)
        expected = rows * hidden
        if reference.size != expected or actual.size != expected:
            raise ValueError(
                f"{step['name']} output count mismatch: reference={reference.size}, "
                f"device={actual.size}, expected={expected}"
            )
        difference = actual - reference
        denominator = max(float(np.linalg.norm(reference)), 1e-12)
        cosine_denominator = max(
            float(np.linalg.norm(actual)) * float(np.linalg.norm(reference)), 1e-12
        )
        metrics = {
            "finite": bool(np.isfinite(actual).all()),
            "max_abs": float(np.max(np.abs(difference))),
            "relative_rms": float(np.linalg.norm(difference) / denominator),
            "cosine": float(np.dot(actual, reference) / cosine_denominator),
        }
        results["steps"][step["name"]] = metrics
        print(
            f"{step['name']}: relative_rms={metrics['relative_rms']:.2%} "
            f"cosine={metrics['cosine']:.6f} max_abs={metrics['max_abs']:.4g}"
        )
    return results


def _expected_transfer_summary(manifest: dict[str, object]) -> dict[str, int]:
    total_rows = sum(int(step["rows"]) for step in manifest["steps"])
    step_count = len(manifest["steps"])
    hidden = int(manifest["hidden_size"])
    return {
        "cpu_to_htp_calls": 7 * step_count,
        "cpu_to_htp_bytes": total_rows
        * sum(int(manifest["linears"][name]["in_features"]) * 4 for name in LINEAR_NAMES),
        "htp_to_cpu_calls": 7 * step_count,
        "htp_to_cpu_bridge_bytes": total_rows
        * sum(int(manifest["linears"][name]["out_features"]) * 4 for name in LINEAR_NAMES),
        "htp_native_output_bytes": total_rows
        * sum(int(manifest["linears"][name]["out_features"]) * 2 for name in LINEAR_NAMES),
        "avoidable_cpu_to_htp_calls": 3 * step_count,
        "avoidable_cpu_to_htp_bytes": total_rows * 3 * hidden * 4,
        "explicit_output_copy_calls": 0,
        "explicit_output_copy_bytes": 0,
    }


def _verify_device_log(manifest: dict[str, object], log: str) -> dict[str, object]:
    lines = log.splitlines()
    if "device_kv_interface" not in manifest:
        raise ValueError("manifest has no device KV interface")
    _ensure_device_kv_interface(manifest)
    kv_interface = manifest["device_kv_interface"]
    abi_id = kv_interface["abi_id"]
    active_layer = int(kv_interface["active_layer"])
    cache_bytes = int(kv_interface["packed_cache"]["total_bytes"])
    alignment = int(kv_interface["alignment_bytes"])

    abi_lines = [line for line in lines if line.startswith("DEVICE_KV_ABI ")]
    if len(abi_lines) != 1:
        raise RuntimeError(f"expected one DEVICE_KV_ABI marker, got {abi_lines}")
    abi_fields = _key_value_fields(abi_lines[0].removeprefix("DEVICE_KV_ABI "))
    expected_abi_fields = {
        "abi": str(abi_id),
        "version": "2",
        "owner": "S26_CPU",
        "qnn_native": "ufxp16",
        "bridge": "f32_file",
        "projection": "BSHD",
        "attention_view": "BHSD",
        "cache": "LHTC",
        "alignment": str(alignment),
        "cache_bytes": str(cache_bytes),
        "transpose_copies": "0",
    }
    if abi_fields != expected_abi_fields:
        raise RuntimeError(f"device KV ABI marker differs: {abi_fields}")

    expected_htp = [
        f"HTP_LINEAR {step['name']}_{tag}"
        for step in manifest["steps"]
        for tag in DEVICE_LINEAR_TAGS
    ]
    actual_htp = [line for line in lines if line.startswith("HTP_LINEAR ")]
    if actual_htp != expected_htp:
        raise RuntimeError(
            f"HTP execution markers differ: expected {expected_htp}, got {actual_htp}"
        )

    expected_cache = []
    past = 0
    for step in manifest["steps"]:
        rows = int(step["rows"])
        expected_cache.append((rows, past, past + rows))
        past += rows
    attention_matches = [
        match for line in lines if (match := ATTENTION_LOG_PATTERN.fullmatch(line))
    ]
    actual_cache = [tuple(int(match.group(index)) for index in range(1, 4)) for match in attention_matches]
    if actual_cache != expected_cache:
        raise RuntimeError(
            f"CPU TurboQuant cache markers differ: expected {expected_cache}, got {actual_cache}"
        )

    attach_matches = [
        match for line in lines if (match := DEVICE_KV_ATTACH_PATTERN.fullmatch(line))
    ]
    commit_matches = [
        match for line in lines if (match := DEVICE_KV_COMMIT_PATTERN.fullmatch(line))
    ]
    io_matches = [match for line in lines if (match := DEVICE_KV_IO_PATTERN.fullmatch(line))]
    if not (
        len(attach_matches) == len(commit_matches) == len(io_matches) == len(manifest["steps"])
    ):
        raise RuntimeError("device KV attach/commit/I/O marker count does not match the schedule")

    inodes = {int(match.group(7)) for match in attach_matches}
    inodes.update(int(match.group(9)) for match in commit_matches)
    if len(inodes) != 1 or 0 in inodes:
        raise RuntimeError(f"prefill/decode did not use one persistent KV allocation: {inodes}")
    kv_steps = []
    packed_width = int(kv_interface["packed_cache"]["packed_width"])
    kv_heads = int(manifest["num_key_value_heads"])
    q_heads = int(manifest["num_attention_heads"])
    head_dim = int(manifest["head_dim"])
    for index, (step, expected, attach, commit, io_match) in enumerate(
        zip(
            manifest["steps"],
            expected_cache,
            attach_matches,
            commit_matches,
            io_matches,
            strict=True,
        )
    ):
        rows, before, after = expected
        attach_values = (
            attach.group(1),
            int(attach.group(2)),
            int(attach.group(3)),
            int(attach.group(4)),
            int(attach.group(5)),
            int(attach.group(6)),
            int(attach.group(8)),
        )
        expected_attach = (
            abi_id,
            active_layer,
            before,
            index,
            1 if index == 0 else 0,
            cache_bytes,
            alignment,
        )
        if attach_values != expected_attach:
            raise RuntimeError(f"invalid DEVICE_KV_ATTACH for {step['name']}: {attach_values}")
        commit_values = (
            commit.group(1),
            int(commit.group(2)),
            int(commit.group(3)),
            int(commit.group(4)),
            int(commit.group(5)),
            int(commit.group(6)),
            int(commit.group(7)),
            int(commit.group(8)),
        )
        expected_commit = (
            abi_id,
            active_layer,
            int(step["position_start"]),
            rows,
            before,
            after,
            index + 1,
            cache_bytes,
        )
        if commit_values != expected_commit:
            raise RuntimeError(f"invalid DEVICE_KV_COMMIT for {step['name']}: {commit_values}")

        io = _key_value_fields(io_match.group("fields"))
        expected_io = {
            "layer": active_layer,
            "qnn_to_cpu_calls": 3,
            "qnn_to_cpu_bytes": rows * (q_heads + 2 * kv_heads) * head_dim * 4,
            "qnn_kv_bytes": rows * 2 * kv_heads * head_dim * 4,
            "cpu_to_qnn_calls": 1,
            "cpu_to_qnn_bytes": rows * q_heads * head_dim * 4,
            "layout_copy_calls": 0,
            "layout_copy_bytes": 0,
            "cache_read_bytes": before * kv_heads * 2 * (packed_width + 2),
            "cache_append_bytes": rows * kv_heads * 2 * (packed_width + 2),
            "cache_full_rewrite_bytes": 0,
        }
        for key, value in expected_io.items():
            if int(io.get(key, -1)) != value:
                raise RuntimeError(f"invalid DEVICE_KV_IO {key} for {step['name']}: {io}")
        if io.get("bridge") != "f32_file" or io.get("qnn_native") != "ufxp16":
            raise RuntimeError(f"invalid DEVICE_KV_IO dtype provenance: {io}")
        kv_steps.append({"name": step["name"], **expected_io})
        kv_steps[-1].update(
            {
                "accounting_kind": "logical_unique_payload_estimate",
                "cache_unique_prior_payload_bytes": expected_io["cache_read_bytes"],
                "hardware_cache_read_traffic": "unobserved",
            }
        )

    summary_matches = [
        match for line in lines if (match := DEVICE_TRANSFER_PATTERN.fullmatch(line))
    ]
    if len(summary_matches) != 1:
        raise RuntimeError("expected exactly one DEVICE_TRANSFER_SUMMARY marker")
    summary = _key_value_fields(summary_matches[0].group("fields"))
    expected_summary = _expected_transfer_summary(manifest)
    for key, value in expected_summary.items():
        if int(summary.get(key, -1)) != value:
            raise RuntimeError(f"invalid transfer summary {key}: {summary}")
    if (
        summary.get("output_relocation") != "rename"
        or summary.get("qnn_internal_copies") != "unobserved"
    ):
        raise RuntimeError(f"invalid transfer provenance: {summary}")
    if lines.count("DEVICE_LAYER_OK") != 1:
        raise RuntimeError("device script did not report exactly one DEVICE_LAYER_OK marker")

    versions = sorted(
        {
            line.removeprefix("qnn-net-run build version: ")
            for line in lines
            if line.startswith("qnn-net-run build version: ")
        }
    )
    return {
        "htp_linear_calls": len(actual_htp),
        "cpu_attention_steps": [
            {
                "rows": rows,
                "past": prior,
                "cache": cache,
                "milliseconds": float(match.group(4)),
            }
            for (rows, prior, cache), match in zip(actual_cache, attention_matches, strict=True)
        ],
        "qnn_net_run_versions": versions,
        "kv_interface": {
            "abi_id": abi_id,
            "inode": next(iter(inodes)),
            "file_bytes": cache_bytes,
            "alignment_bytes": alignment,
            "transpose_copy_calls": 0,
            "steps": kv_steps,
        },
        "copy_accounting": {
            **expected_summary,
            "accounting_kind": "logical_submitted_payload_estimate",
            "qnn_internal_copies": "unobserved through qnn-net-run",
            "hardware_transfer_traffic": "unobserved through qnn-net-run",
        },
        "device_script_completed": True,
    }


def _validate_output_metrics(
    metrics: dict[str, object], *, min_cosine: float, max_relative_rms: float
) -> None:
    failures = []
    for name, values in metrics["steps"].items():
        if not values["finite"]:
            failures.append(f"{name}: non-finite output")
        if values["cosine"] < min_cosine:
            failures.append(f"{name}: cosine {values['cosine']:.6f} < {min_cosine:.6f}")
        if values["relative_rms"] > max_relative_rms:
            failures.append(
                f"{name}: relative RMS {values['relative_rms']:.2%} > {max_relative_rms:.2%}"
            )
    if failures:
        raise RuntimeError("device output smoke gate failed:\n" + "\n".join(failures))


def run_device(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    stage_dir = args.stage_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    _require_device_build_contract(manifest)
    _verify_stage_provenance(stage_dir, artifact_dir, manifest, args.remote_dir)
    _verify_dlc_artifacts(stage_dir / "dlc", manifest)
    adb = args.adb.expanduser().resolve()
    stage_entries = [stage_dir / name for name in DEVICE_STAGE_ENTRIES]
    missing_entries = [path for path in stage_entries if not path.exists()]
    if missing_entries:
        raise FileNotFoundError(f"stage is incomplete; missing {missing_entries}")
    stage_for_adb = [
        _windows_path(path) if adb.suffix.lower() == ".exe" else str(path)
        for path in stage_entries
    ]
    _adb_command(adb, "devices")
    _adb_command(adb, "shell", f"mkdir -p {args.remote_dir}")
    _adb_command(adb, "push", *stage_for_adb, args.remote_dir + "/")
    shell = (
        f"chmod +x {args.remote_dir}/qnn-net-run {args.remote_dir}/phase2_cpu_layer "
        f"{args.remote_dir}/run_device.sh && {args.remote_dir}/run_device.sh"
    )
    try:
        completed = _adb_command(adb, "shell", shell, capture=True)
    except subprocess.CalledProcessError as error:
        log = (error.stdout or "") + (error.stderr or "")
        (artifact_dir / "device_run.log").write_text(log)
        if log:
            print(log, end="" if log.endswith("\n") else "\n")
        raise RuntimeError(
            f"device layer harness failed with exit status {error.returncode}; "
            f"see {artifact_dir / 'device_run.log'}"
        ) from error
    log = completed.stdout + completed.stderr
    (artifact_dir / "device_run.log").write_text(log)
    print(log, end="" if log.endswith("\n") else "\n")
    execution = _verify_device_log(manifest, log)
    pulled = stage_dir / "pulled_outputs"
    pulled.mkdir(parents=True, exist_ok=True)
    pull_target = _windows_path(pulled) if adb.suffix.lower() == ".exe" else str(pulled)
    _adb_command(adb, "pull", args.remote_dir + "/device_outputs/.", pull_target)
    pulled_cache = stage_dir / "device_tq_cache.bin"
    cache_target = _windows_path(pulled_cache) if adb.suffix.lower() == ".exe" else str(pulled_cache)
    _adb_command(adb, "pull", args.remote_dir + "/tq_cache.bin", cache_target)
    cache_report = inspect_device_kv_cache(pulled_cache, manifest["device_kv_interface"])
    active_layer = int(manifest["device_kv_interface"]["active_layer"])
    expected_sequence = int(manifest["prefill_tokens"]) + int(manifest["decode_steps"])
    if cache_report["sequence_lengths"][active_layer] != expected_sequence:
        raise RuntimeError(
            f"pulled device cache sequence is {cache_report['sequence_lengths'][active_layer]}, "
            f"expected {expected_sequence}"
        )
    execution["kv_interface"]["pulled_cache"] = cache_report
    metrics = compare_outputs(artifact_dir, pulled)
    metrics["device_execution"] = execution
    gate = {
        "passed": False,
        "min_cosine": args.min_cosine,
        "max_relative_rms": args.max_relative_rms,
    }
    metrics["smoke_gate"] = gate
    metrics_path = artifact_dir / "device_metrics.json"
    try:
        _validate_output_metrics(
            metrics,
            min_cosine=args.min_cosine,
            max_relative_rms=args.max_relative_rms,
        )
    except RuntimeError as error:
        gate["error"] = str(error)
        execution["completed"] = False
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
        raise
    gate["passed"] = True
    execution["completed"] = True
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(
        f"device smoke gate passed: cosine >= {args.min_cosine:.3f}, "
        f"relative RMS <= {args.max_relative_rms:.1%}"
    )
    print(f"wrote {metrics_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(artifact_dir=DEFAULT_ARTIFACT_DIR)
    subparsers = parser.add_subparsers(dest="command", required=True)

    export = subparsers.add_parser("export", help="export one real layer and held-out calibration")
    export.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    export.add_argument("--model", default="Qwen/Qwen3-1.7B", choices=TARGET_MODELS)
    export.add_argument("--revision")
    export.add_argument("--layer", type=int, default=0)
    export.add_argument("--policy", default="tq4-lm-wht")
    export.add_argument("--prefill-tokens", type=int, default=16)
    export.add_argument("--decode-steps", type=int, default=2)
    export.add_argument("--max-cache-tokens", type=int, default=4096)
    export.add_argument("--calibration-prompts", type=int, default=4, choices=range(1, 5))
    export.add_argument("--text", default=DEFAULT_EVAL_TEXT)
    export.add_argument("--local-files-only", action="store_true")
    export.add_argument("--force", action="store_true")
    export.set_defaults(func=export_artifacts)

    build = subparsers.add_parser("build", help="build 14 held-out-calibrated W8A16 DLCs")
    build.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    build.add_argument("--sdk-root")
    build.add_argument("--builder-python")
    build.add_argument("--force", action="store_true")
    build.set_defaults(func=build_dlcs)

    host = subparsers.add_parser(
        "run-host", help="validate the phone ABI using x86 HTP and the native CPU runner"
    )
    host.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    host.add_argument("--sdk-root")
    host.set_defaults(func=run_host)

    stage = subparsers.add_parser("stage", help="assemble Android runtime files")
    stage.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    stage.add_argument("--stage-dir", type=Path, required=True)
    stage.add_argument("--sdk-root")
    stage.add_argument("--ndk-root")
    stage.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    stage.set_defaults(func=stage_artifacts)

    run = subparsers.add_parser("run", help="push, execute on S26, pull, and compare")
    run.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    run.add_argument("--stage-dir", type=Path, required=True)
    run.add_argument("--adb", type=Path, default=Path("/mnt/c/adb/adb.exe"))
    run.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    run.add_argument("--min-cosine", type=float, default=0.95)
    run.add_argument("--max-relative-rms", type=float, default=0.30)
    run.set_defaults(func=run_device)

    compare = subparsers.add_parser("compare", help="compare already-pulled device outputs")
    compare.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    compare.add_argument("--output-dir", type=Path, required=True)
    compare.set_defaults(
        func=lambda args: print(json.dumps(compare_outputs(args.artifact_dir, args.output_dir), indent=2))
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if hasattr(args, "prefill_tokens") and args.prefill_tokens < 1:
        raise ValueError("prefill_tokens must be positive")
    if hasattr(args, "decode_steps") and args.decode_steps < 2:
        raise ValueError("decode_steps must be at least 2 so compressed cache is read twice")
    if hasattr(args, "max_cache_tokens") and args.max_cache_tokens < 1:
        raise ValueError("max_cache_tokens must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
