#!/usr/bin/env python3
"""Export, build, compose, stage, and run the Phase-5 Qwen3-1.7B S26 model.

This is intentionally separate from the one-layer Phase-2B harness.  Only
WikiText ``train`` activations calibrate W8A16 graphs; the WikiText ``test``
tokens sent to the phone never enter a quantizer.  The Android stage contains
input IDs, BF16 embedding/CPU constants, eight SM8850 context binaries, and one
persistent native runner--not host hidden states, calibration, DLCs, or raw
linear weights.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch

from turboquant_qnn.hf_cache import TurboQuantCache, cache_policy
from turboquant_qnn.phase2.attention import CURRENT_PACKED, CustomAttentionRouter
from turboquant_qnn.phase2.full_model import (
    BUILD_RECEIPT_SCHEMA,
    CONTEXT_RECEIPT_SCHEMA,
    DEFAULT_DATASET,
    DEFAULT_DATASET_CONFIG,
    DEFAULT_DATASET_REVISION,
    DEFAULT_DECODE_STEPS,
    DEFAULT_MAX_CACHE_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_MODEL_REVISION,
    DEFAULT_PREFILL_TOKENS,
    EXPECTED_NUM_LAYERS,
    FULL_MODEL_SCHEMA,
    FULL_MODEL_KV_READ_CONTRACT,
    GRAPH_SHAPES,
    LINEAR_NAMES,
    STAGE_PROVENANCE_SCHEMA,
    StageProvenance,
    assert_minimal_stage,
    build_device_plan,
    build_receipt_id,
    canonical_json,
    context_shards,
    decoder_graph_key,
    expected_graphs,
    full_model_native_source_sha256,
    full_model_kv_attention_contract,
    geometry_kv_interface,
    lm_head_graph_key,
    make_build_receipt_inputs,
    parse_remote_file_inventory,
    parse_remote_file_hashes,
    sha256_bytes,
    sha256_file,
    stage_file_hashes,
    validate_context_inventory,
    validate_dataset_provenance,
    validate_full_model_manifest,
    validate_graph_coverage,
    validate_qnn_dlc_contract,
    validate_remote_dir,
    validate_stage_source_files,
    verify_file_descriptor,
    verify_device_log,
    verify_remote_file_hashes,
    verify_pulled_outputs,
)
from turboquant_qnn.phase2.qnn_env import QnnEnv
from turboquant_qnn.quantizer import TurboQuantizer
from turboquant_qnn.rotations import SignedHadamardRotation


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_DIR = ROOT / ".phase2_full_model" / "qwen3-1.7b"
DEFAULT_REMOTE_DIR = "/data/local/tmp/turboquant-phase2-full-model"
BUILDER = ROOT / "src" / "turboquant_qnn" / "phase2" / "_dlc_builder.py"
RUNNER_SOURCE = ROOT / "device" / "phase2_full_model.cpp"
QNN_OPTIONS = {
    "weight_bits": 8,
    "activation_bits": 16,
    "per_row": True,
    "parameter_calibration": "min-max",
    "parameter_schema": "symmetric",
}


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _load_manifest(artifact_dir: Path) -> dict[str, object]:
    path = artifact_dir / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"run export first; missing {path}")
    manifest = json.loads(path.read_text())
    validate_full_model_manifest(manifest)
    return manifest


def _write_f32(path: Path, tensor: torch.Tensor) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    values.astype("<f4", copy=False).tofile(path)
    return {
        "path": path.as_posix(),
        "dtype": "IEEE_FLOAT32_LE",
        "shape": list(tensor.shape),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _write_bf16(path: Path, tensor: torch.Tensor) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    bits = values.view(torch.uint16).numpy().astype("<u2", copy=False)
    bits.tofile(path)
    return {
        "path": path.as_posix(),
        "dtype": "BFLOAT16_LE",
        "shape": list(tensor.shape),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _relative(descriptor: dict[str, object], artifact_dir: Path) -> dict[str, object]:
    result = dict(descriptor)
    result["path"] = str(Path(str(result["path"])).relative_to(artifact_dir))
    return result


def _write_i32(path: Path, values: torch.Tensor) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = values.detach().to(device="cpu", dtype=torch.int32).contiguous().numpy()
    array.astype("<i4", copy=False).tofile(path)
    return {
        "path": path.as_posix(),
        "dtype": "INT32_LE",
        "shape": list(values.shape),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _arrow_provenance(dataset) -> list[dict[str, object]]:
    records = []
    seen = set()
    for item in dataset.cache_files:
        path = Path(item["filename"]).resolve()
        if path in seen:
            continue
        seen.add(path)
        if not path.is_file() or path.suffix != ".arrow":
            raise ValueError(f"dataset cache is not a local Arrow file: {path}")
        records.append(
            {
                "filename": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if not records:
        raise ValueError("dataset exposes no local Arrow cache files")
    return sorted(records, key=lambda value: value["filename"])


def _dataset_sequences(dataset, tokenizer, *, count: int, tokens: int):
    sequences = []
    records = []
    cursor = 0
    while len(sequences) < count and cursor < len(dataset):
        indices: list[int] = []
        passages: list[str] = []
        encoded = None
        while cursor < len(dataset):
            index = cursor
            cursor += 1
            text = str(dataset[index].get("text", "")).strip()
            if not text:
                continue
            indices.append(index)
            passages.append(text)
            joined = "\n".join(passages)
            encoded = tokenizer(joined, return_tensors="pt", add_special_tokens=True).input_ids
            if encoded.shape[1] >= tokens:
                break
        if encoded is None or encoded.shape[1] < tokens:
            break
        sequence = encoded[:, :tokens].to(torch.int64).contiguous()
        text_payload = "\n".join(passages).encode("utf-8")
        token_payload = sequence.to(torch.int32).numpy().astype("<i4", copy=False).tobytes()
        records.append(
            {
                "indices": indices,
                "text_sha256": sha256_bytes(text_payload),
                "token_sha256": sha256_bytes(token_payload),
                "token_count": tokens,
            }
        )
        sequences.append(sequence)
    if len(sequences) != count:
        raise ValueError(f"dataset produced only {len(sequences)} of {count} requested sequences")
    return sequences, records


def _decoder_linears(layer) -> dict[str, torch.nn.Linear]:
    return {
        "q_proj": layer.self_attn.q_proj,
        "k_proj": layer.self_attn.k_proj,
        "v_proj": layer.self_attn.v_proj,
        "o_proj": layer.self_attn.o_proj,
        "gate_proj": layer.mlp.gate_proj,
        "up_proj": layer.mlp.up_proj,
        "down_proj": layer.mlp.down_proj,
    }


def _capture_full_model_activations(
    model, sequences: Iterable[torch.Tensor], *, prefill_tokens: int, decode_steps: int, policy: str
):
    if FULL_MODEL_KV_READ_CONTRACT != CURRENT_PACKED:
        raise RuntimeError("Phase-5 calibration is not bound to CURRENT_PACKED")
    captures = defaultdict(list)
    handles = []
    for layer_index, layer in enumerate(model.model.layers):
        for op, module in _decoder_linears(layer).items():
            def hook(_module, inputs, layer_index=layer_index, op=op):
                activation = inputs[0].detach().to(torch.float32)
                rows = activation.numel() // activation.shape[-1]
                shape = "prefill" if rows == prefill_tokens else "decode" if rows == 1 else None
                if shape is None:
                    raise RuntimeError(f"unexpected calibration rows={rows} for layer {layer_index}/{op}")
                values = activation.reshape(rows, activation.shape[-1]).cpu().contiguous().numpy()
                captures[decoder_graph_key(shape, layer_index, op)].append(values)

            handles.append(module.register_forward_pre_hook(hook))

    def lm_hook(_module, inputs):
        activation = inputs[0].detach().to(torch.float32)
        rows = activation.numel() // activation.shape[-1]
        shape = "prefill" if rows == prefill_tokens else "decode" if rows == 1 else None
        if shape is None:
            raise RuntimeError(f"unexpected LM-head calibration rows={rows}")
        captures[lm_head_graph_key(shape)].append(
            activation.reshape(rows, activation.shape[-1]).cpu().contiguous().numpy()
        )

    handles.append(model.lm_head.register_forward_pre_hook(lm_hook))
    try:
        with torch.inference_mode(), CustomAttentionRouter(
            model, kv_read_contract=FULL_MODEL_KV_READ_CONTRACT
        ):
            for sequence in sequences:
                cache = TurboQuantCache(model.config, cache_policy(policy))
                model(
                    input_ids=sequence[:, :prefill_tokens],
                    past_key_values=cache,
                    use_cache=True,
                )
                for index in range(decode_steps):
                    position = prefill_tokens + index
                    model(
                        input_ids=sequence[:, position : position + 1],
                        past_key_values=cache,
                        use_cache=True,
                    )
                if cache.get_seq_length() != prefill_tokens + decode_steps:
                    raise RuntimeError("calibration full forward did not preserve every KV step")
    finally:
        for handle in handles:
            handle.remove()
    return captures


def export_artifacts(args: argparse.Namespace) -> None:
    from datasets import DownloadConfig, load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    artifact_dir = args.artifact_dir.resolve()
    manifest_path = artifact_dir / "manifest.json"
    if manifest_path.exists() and not args.force:
        raise FileExistsError(f"artifact exists: {artifact_dir}; pass --force")
    if args.force and artifact_dir.exists():
        shutil.rmtree(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if args.model != DEFAULT_MODEL or (args.revision and args.revision != DEFAULT_MODEL_REVISION):
        raise ValueError("Phase 5 currently targets pinned Qwen3-1.7B only")
    total_tokens = args.prefill_tokens + args.decode_steps
    download = DownloadConfig(local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=args.revision or DEFAULT_MODEL_REVISION,
        local_files_only=True,
    )
    calibration_dataset = load_dataset(
        DEFAULT_DATASET,
        DEFAULT_DATASET_CONFIG,
        revision=DEFAULT_DATASET_REVISION,
        split="train",
        download_config=download,
    )
    evaluation_dataset = load_dataset(
        DEFAULT_DATASET,
        DEFAULT_DATASET_CONFIG,
        revision=DEFAULT_DATASET_REVISION,
        split="test",
        download_config=download,
    )
    calibration_ids, calibration_samples = _dataset_sequences(
        calibration_dataset,
        tokenizer,
        count=args.calibration_samples,
        tokens=total_tokens,
    )
    evaluation_ids, evaluation_samples = _dataset_sequences(
        evaluation_dataset, tokenizer, count=1, tokens=total_tokens
    )
    evaluation_input = _relative(
        _write_i32(artifact_dir / "input_ids.i32", evaluation_ids[0].flatten()), artifact_dir
    )
    calibration_token_dir = artifact_dir / "calibration" / "tokens"
    for index, values in enumerate(calibration_ids):
        _write_i32(calibration_token_dir / f"sample_{index:03d}.i32", values.flatten())

    print("loading pinned Qwen3-1.7B in BF16 (no float32 model duplicate)", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision or DEFAULT_MODEL_REVISION,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).eval()
    model.to("cpu")
    config = model.config.get_text_config(decoder=True)
    revision = getattr(model.config, "_commit_hash", None) or args.revision
    if revision != DEFAULT_MODEL_REVISION:
        raise ValueError(f"resolved model revision {revision!r} is not pinned {DEFAULT_MODEL_REVISION}")
    if int(config.num_hidden_layers) != EXPECTED_NUM_LAYERS:
        raise ValueError("pinned Phase-5 target must have exactly 28 decoder layers")
    if args.policy != "tq4-lm-wht":
        raise ValueError("native full-model runner supports tq4-lm-wht only")

    rope_parameters = (
        getattr(config, "rope_parameters", None)
        or getattr(config, "rope_scaling", None)
        or {}
    )
    rope_theta = getattr(config, "rope_theta", None) or rope_parameters.get("rope_theta")
    if rope_theta is None:
        raise ValueError("pinned Qwen3 config does not expose a RoPE theta")

    model_contract = {
        "id": args.model,
        "revision": revision,
        "source_dtype": "BFLOAT16",
        "hidden_size": int(config.hidden_size),
        "intermediate_size": int(config.intermediate_size),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_attention_heads": int(config.num_attention_heads),
        "num_key_value_heads": int(config.num_key_value_heads),
        "head_dim": int(config.head_dim),
        "vocab_size": int(config.vocab_size),
        "rms_norm_eps": float(config.rms_norm_eps),
        "rope_theta": float(rope_theta),
        "tie_word_embeddings": bool(model.config.tie_word_embeddings),
    }
    graph_contracts = expected_graphs(model_contract, prefill_tokens=args.prefill_tokens)
    print(
        f"capturing held-out full-forward activations for {len(graph_contracts)} graphs",
        flush=True,
    )
    captures = _capture_full_model_activations(
        model,
        calibration_ids,
        prefill_tokens=args.prefill_tokens,
        decode_steps=args.decode_steps,
        policy=args.policy,
    )

    static_root = artifact_dir / "static"
    embedding = _relative(
        _write_bf16(static_root / "embedding.bf16", model.model.embed_tokens.weight),
        artifact_dir,
    )
    expected_embedding_bytes = model_contract["vocab_size"] * model_contract["hidden_size"] * 2
    if embedding["bytes"] != expected_embedding_bytes:
        raise RuntimeError("BF16 embedding byte size differs from vocab*hidden*2")
    final_norm = _relative(
        _write_f32(static_root / "final_norm.f32", model.model.norm.weight), artifact_dir
    )
    tq_cache = TurboQuantCache(model.config, cache_policy(args.policy))
    layer_static = []
    weights: dict[str, dict[str, object]] = {}
    for layer_index, layer in enumerate(model.model.layers):
        layer_dir = static_root / "layers" / f"{layer_index:03d}"
        cache_layer = tq_cache.layers[layer_index]
        key_quantizer = cache_layer.key_quantizer
        value_quantizer = cache_layer.value_quantizer
        if not all(isinstance(value, TurboQuantizer) for value in (key_quantizer, value_quantizer)):
            raise TypeError("full-model runner requires TurboQuantizer K and V")
        if not all(
            isinstance(value.rotation, SignedHadamardRotation)
            for value in (key_quantizer, value_quantizer)
        ):
            raise TypeError("full-model runner requires signed-WHT rotations")
        constants = {"index": layer_index}
        tensors = {
            "input_norm": layer.input_layernorm.weight,
            "post_norm": layer.post_attention_layernorm.weight,
            "q_norm": layer.self_attn.q_norm.weight,
            "k_norm": layer.self_attn.k_norm.weight,
            "key_signs_in": key_quantizer.rotation.signs_in,
            "key_signs_out": key_quantizer.rotation.signs_out,
            "value_signs_in": value_quantizer.rotation.signs_in,
            "value_signs_out": value_quantizer.rotation.signs_out,
            "codebook": key_quantizer.codebook,
        }
        if not torch.equal(key_quantizer.codebook, value_quantizer.codebook):
            raise ValueError("native runner requires one shared K/V codebook")
        for name, tensor in tensors.items():
            constants[name] = _relative(
                _write_f32(layer_dir / f"{name}.f32", tensor), artifact_dir
            )
        layer_static.append(constants)
        for op, module in _decoder_linears(layer).items():
            path = artifact_dir / "weights" / "layers" / f"{layer_index:03d}" / f"{op}.bf16"
            descriptor = _relative(_write_bf16(path, module.weight), artifact_dir)
            descriptor.update({"bias": None, "layer": layer_index, "op": op})
            weights[f"layers/{layer_index:03d}/{op}"] = descriptor
    if not model.config.tie_word_embeddings or model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("pinned 1.7B export requires the tied embedding/LM-head weight")
    weights["lm_head"] = {
        **embedding,
        "bias": None,
        "op": "lm_head",
        "tied_to_embedding": True,
        "shared_sha256": embedding["sha256"],
    }

    calibration_dir = artifact_dir / "calibration" / "activations"
    for key, graph in graph_contracts.items():
        values = captures.get(key)
        if not values:
            raise RuntimeError(f"full forward did not capture calibration for {key}")
        calibration = np.stack(values).astype(np.float32)
        if list(calibration.shape[1:]) != graph["input_dimensions"]:
            raise RuntimeError(f"calibration shape for {key} differs: {calibration.shape}")
        path = calibration_dir / (key.replace("/", "__") + ".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, calibration)
        graph["calibration"] = {
            "path": str(path.relative_to(artifact_dir)),
            "samples": int(calibration.shape[0]),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        weight_key = "lm_head" if graph["kind"] == "lm_head" else (
            f"layers/{int(graph['layer']):03d}/{graph['op']}"
        )
        graph["weight_key"] = weight_key
        graph["weight"] = weights[weight_key]
        graph["dlc"] = f"dlc/{key.replace('/', '__')}.dlc"
        graph["build_receipt"] = f"receipts/build/{key.replace('/', '__')}.json"

    manifest: dict[str, object] = {
        "schema_version": FULL_MODEL_SCHEMA,
        "scope": "qwen3_1_7b_full_model_s26_phase5",
        "model": model_contract,
        "policy": args.policy,
        "kv_attention_contract": full_model_kv_attention_contract(),
        "schedule": {
            "batch_size": 1,
            "prefill_tokens": args.prefill_tokens,
            "decode_steps": args.decode_steps,
        },
        "calibration": {
            "dataset": DEFAULT_DATASET,
            "config": DEFAULT_DATASET_CONFIG,
            "revision": DEFAULT_DATASET_REVISION,
            "split": "train",
            "arrow_files": _arrow_provenance(calibration_dataset),
            "samples": calibration_samples,
            "kv_attention_contract": full_model_kv_attention_contract(),
        },
        "evaluation": {
            "dataset": DEFAULT_DATASET,
            "config": DEFAULT_DATASET_CONFIG,
            "revision": DEFAULT_DATASET_REVISION,
            "split": "test",
            "arrow_files": _arrow_provenance(evaluation_dataset),
            "samples": evaluation_samples,
            "input_ids": evaluation_input["path"],
            "input_ids_sha256": evaluation_input["sha256"],
        },
        "weight_quantization": "W8A16_per_row",
        "weights": weights,
        "cpu_static": {
            "embedding": embedding,
            "final_norm": final_norm,
            "layers": layer_static,
        },
        "graphs": graph_contracts,
        "context_shards": context_shards(EXPECTED_NUM_LAYERS),
        "device_kv_interface": geometry_kv_interface(
            model_contract, max_tokens=args.max_cache_tokens
        ),
    }
    validate_dataset_provenance(manifest)
    validate_graph_coverage(manifest)
    validate_full_model_manifest(manifest)
    _atomic_json(manifest_path, manifest)
    print(f"exported full model contract and held-out calibration to {artifact_dir}")
    print(f"embedding BF16 bytes: {embedding['bytes']:,}; graphs: {len(graph_contracts)}")


def _load_bf16_weight(path: Path, shape: Iterable[int]) -> np.ndarray:
    shape = tuple(int(value) for value in shape)
    bits = np.fromfile(path, dtype="<u2")
    if bits.size != int(np.prod(shape)):
        raise ValueError(f"BF16 weight size differs for {path}")
    tensor = torch.from_numpy(bits.copy()).view(torch.bfloat16).reshape(shape)
    return tensor.to(torch.float32).numpy()


def _inspect_dlc(env: QnnEnv, path: Path, graph: Mapping[str, object]) -> dict[str, object]:
    tool = env.tool("qairt-dlc-to-json")
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "dlc.json"
        result = subprocess.run(
            [str(env.builder_python), str(tool), "-i", str(path), "-o", str(output)],
            env=env.process_env(extra_pythonpath=True),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or not output.exists():
            raise RuntimeError(
                f"DLC inspection failed for {path}\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
            )
        tensors = json.loads(output.read_text())["graph"]["tensors"]
    return validate_qnn_dlc_contract(tensors, graph)


def build_dlcs(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    env = QnnEnv.discover(args.sdk_root, args.builder_python)
    sdk = {
        "version": env.sdk_root.name,
        "converter_sha256": sha256_file(env.tool("qairt-converter")),
        "quantizer_sha256": sha256_file(env.tool("qairt-quantizer")),
    }
    builder_sha = sha256_file(BUILDER)
    graphs = manifest["graphs"]
    for number, key in enumerate(sorted(graphs), 1):
        graph = graphs[key]
        target = artifact_dir / graph["dlc"]
        receipt_path = artifact_dir / graph["build_receipt"]
        weight = graph["weight"]
        calibration = graph["calibration"]
        weight_path = verify_file_descriptor(
            artifact_dir, weight, label=f"graphs[{key}].weight"
        )
        calibration_path = verify_file_descriptor(
            artifact_dir, calibration, label=f"graphs[{key}].calibration"
        )
        inputs = make_build_receipt_inputs(
            graph=graph,
            weight_sha256=str(weight["sha256"]),
            calibration_sha256=str(calibration["sha256"]),
            builder_sha256=builder_sha,
            sdk=sdk,
            options=QNN_OPTIONS,
        )
        identity = build_receipt_id(inputs)
        reusable = False
        if target.exists() and receipt_path.exists() and not args.force:
            receipt = json.loads(receipt_path.read_text())
            reusable = (
                receipt.get("receipt_id") == identity
                and receipt.get("inputs") == inputs
                and receipt.get("dlc_sha256") == sha256_file(target)
            )
        if not reusable:
            target.parent.mkdir(parents=True, exist_ok=True)
            weight_values = _load_bf16_weight(weight_path, weight["shape"])
            calibration_values = np.load(calibration_path).astype(np.float32)
            expected_calibration_shape = (
                int(calibration["samples"]),
                *[int(value) for value in graph["input_dimensions"]],
            )
            if (
                calibration_values.shape != expected_calibration_shape
                or not np.isfinite(calibration_values).all()
            ):
                raise ValueError(
                    f"calibration payload for {key} differs: "
                    f"shape={calibration_values.shape}, expected={expected_calibration_shape}"
                )
            with tempfile.TemporaryDirectory(dir=artifact_dir) as temporary:
                payload = Path(temporary) / "linear.npz"
                np.savez(
                    payload,
                    weight=weight_values,
                    bias=np.zeros(0, np.float32),
                    m=np.int64(graph["rows"]),
                    calib=calibration_values,
                )
                # The QAIRT child reloads the just-written NPZ.  Releasing the
                # float32 source arrays before spawning it avoids overlapping a
                # ~1.24 GiB LM-head copy with converter/quantizer peak memory.
                del weight_values, calibration_values
                gc.collect()
                temporary_dlc = Path(temporary) / "graph.dlc"
                command = [
                    str(env.builder_python),
                    str(BUILDER),
                    "--npz",
                    str(payload),
                    "--out",
                    str(temporary_dlc),
                    "--sdk-root",
                    str(env.sdk_root),
                    "--graph-name",
                    str(graph["graph_name"]),
                    "--weight-bits",
                    "8",
                    "--act-bits",
                    "16",
                    "--param-calibration",
                    "min-max",
                    "--param-schema",
                    "symmetric",
                ]
                print(f"[{number}/394] build {key}", flush=True)
                result = subprocess.run(command, capture_output=True, text=True)
                if result.returncode != 0 or not temporary_dlc.exists():
                    raise RuntimeError(
                        f"DLC build failed for {key}\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
                    )
                os.replace(temporary_dlc, target)
        qnn = _inspect_dlc(env, target, graph)
        receipt = {
            "schema_version": BUILD_RECEIPT_SCHEMA,
            "receipt_id": identity,
            "inputs": inputs,
            "dlc_sha256": sha256_file(target),
            "qnn_contract": qnn,
        }
        _atomic_json(receipt_path, receipt)
        graph["qnn"] = qnn
        graph["dlc_sha256"] = receipt["dlc_sha256"]
        graph["build_receipt_id"] = identity
        _atomic_json(artifact_dir / "manifest.json", manifest)
    print("built and inspected exactly 394 held-out-calibrated W8A16 graphs")


def _context_receipt_inputs(
    env: QnnEnv, shard: Mapping[str, object], graphs: Mapping[str, Mapping[str, object]]
) -> dict[str, object]:
    return {
        "schema_version": CONTEXT_RECEIPT_SCHEMA,
        "kv_attention_contract": full_model_kv_attention_contract(),
        "shard_index": shard["index"],
        "graph_names": [graphs[key]["context_graph_name"] for key in shard["graph_keys"]],
        "dlc_sha256": [graphs[key]["dlc_sha256"] for key in shard["graph_keys"]],
        "sdk_version": env.sdk_root.name,
        "generator_sha256": sha256_file(env.tool("qnn-context-binary-generator")),
        "backend_sha256": sha256_file(env.backend("libQnnHtp.so")),
        "soc": "sm8850",
        "io_mem_type": "raw",
    }


def compose_contexts(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    env = QnnEnv.discover(args.sdk_root, args.builder_python)
    graphs = manifest["graphs"]
    for key, graph in graphs.items():
        if "qnn" not in graph or "dlc_sha256" not in graph:
            raise ValueError(f"run build first; graph {key} is incomplete")
        if sha256_file(artifact_dir / graph["dlc"]) != graph["dlc_sha256"]:
            raise RuntimeError(f"DLC hash is stale for {key}")
    utility = env.tool("qnn-context-binary-utility")
    generator = env.tool("qnn-context-binary-generator")
    for shard in manifest["context_shards"]:
        target = artifact_dir / shard["binary"]
        receipt_path = target.with_suffix(target.suffix + ".receipt.json")
        inputs = _context_receipt_inputs(env, shard, graphs)
        identity = sha256_bytes(canonical_json(inputs))
        reusable = False
        if target.exists() and receipt_path.exists() and not args.force:
            receipt = json.loads(receipt_path.read_text())
            reusable = (
                receipt.get("receipt_id") == identity
                and receipt.get("inputs") == inputs
                and receipt.get("context_sha256") == sha256_file(target)
            )
        if not reusable:
            target.parent.mkdir(parents=True, exist_ok=True)
            dlcs = ",".join(str(artifact_dir / graphs[key]["dlc"]) for key in shard["graph_keys"])
            with tempfile.TemporaryDirectory(dir=artifact_dir) as temporary:
                temporary_path = Path(temporary)
                base = "lm_head" if shard["kind"] == "lm_head" else f"decoder_{int(shard['index']):02d}"
                command = [
                    str(generator),
                    "--backend",
                    str(env.backend("libQnnHtp.so")),
                    "--dlc_path",
                    dlcs,
                    "--binary_file",
                    base,
                    "--output_dir",
                    str(temporary_path),
                    "--htp_socs",
                    "sm8850",
                    "--input_output_tensor_mem_type",
                    "raw",
                ]
                print(f"compose context shard {shard['index']} ({len(shard['graph_keys'])} graphs)")
                result = subprocess.run(command, env=env.process_env(), capture_output=True, text=True)
                produced = temporary_path / f"{base}.SM8850.bin"
                if result.returncode != 0 or not produced.exists():
                    raise RuntimeError(
                        f"context generation failed for shard {shard['index']}\n"
                        f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
                    )
                os.replace(produced, target)
        with tempfile.TemporaryDirectory() as temporary:
            inventory_path = Path(temporary) / "context.json"
            result = subprocess.run(
                [str(utility), "--context_binary", str(target), "--json_file", str(inventory_path)],
                env=env.process_env(),
                capture_output=True,
                text=True,
            )
            if result.returncode != 0 or not inventory_path.exists():
                raise RuntimeError(f"context inventory failed for {target}")
            inventory = json.loads(inventory_path.read_text())
        summary = validate_context_inventory(inventory, shard, graphs)
        receipt = {
            "schema_version": CONTEXT_RECEIPT_SCHEMA,
            "receipt_id": identity,
            "inputs": inputs,
            "context_sha256": sha256_file(target),
            "context_bytes": target.stat().st_size,
            "inventory": summary,
        }
        _atomic_json(receipt_path, receipt)
        shard["context_sha256"] = receipt["context_sha256"]
        shard["context_bytes"] = receipt["context_bytes"]
        shard["receipt_id"] = identity
        _atomic_json(artifact_dir / "manifest.json", manifest)
    print("generated seven 4-layer SM8850 contexts plus one LM-head context")


def _compile_runner(sdk_root: Path, ndk_root: Path, output: Path) -> None:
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
        raise FileNotFoundError(f"Android NDK compiler missing: {compiler}")
    if not RUNNER_SOURCE.exists():
        raise FileNotFoundError(f"full-model native runner missing: {RUNNER_SOURCE}")
    subprocess.run(
        [
            str(compiler),
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wconversion",
            "-static-libstdc++",
            "-I",
            str(sdk_root / "include" / "QNN"),
            str(RUNNER_SOURCE),
            "-ldl",
            "-o",
            str(output),
        ],
        check=True,
    )


def _runtime_files(env: QnnEnv) -> list[Path]:
    sdk = env.sdk_root
    return [
        sdk / "lib" / "aarch64-android" / "libQnnHtp.so",
        sdk / "lib" / "aarch64-android" / "libQnnHtpV81Stub.so",
        sdk / "lib" / "aarch64-android" / "libQnnHtpPrepare.so",
        sdk / "lib" / "aarch64-android" / "libQnnSystem.so",
        sdk / "lib" / "hexagon-v81" / "unsigned" / "libQnnHtpV81Skel.so",
    ]


def _device_script(remote_dir: str) -> str:
    validate_remote_dir(remote_dir)
    return "\n".join(
        (
            "#!/system/bin/sh",
            "set -eu",
            f"ROOT={remote_dir}",
            'cd "$ROOT"',
            'export LD_LIBRARY_PATH="$ROOT:/vendor/dsp/cdsp:/vendor/lib64:${LD_LIBRARY_PATH:-}"',
            'export ADSP_LIBRARY_PATH="$ROOT:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"',
            'rm -rf "$ROOT/outputs"',
            'rm -f "$ROOT/tq_cache.bin"',
            'exec "$ROOT/phase2_full_model" --plan "$ROOT/full_model.plan"',
            "",
        )
    )


def stage_artifacts(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    remote_dir = validate_remote_dir(args.remote_dir)
    input_source, static_sources = validate_stage_source_files(artifact_dir, manifest)
    for shard in manifest["context_shards"]:
        path = artifact_dir / shard["binary"]
        if not path.exists() or sha256_file(path) != shard.get("context_sha256"):
            raise RuntimeError(f"run context first; stale/missing {path}")
    plan = build_device_plan(manifest)
    env = QnnEnv.discover(args.sdk_root)
    ndk_root = Path(args.ndk_root or os.environ.get("ANDROID_NDK_ROOT", "")).expanduser()
    if not ndk_root.is_dir():
        raise FileNotFoundError("set ANDROID_NDK_ROOT or pass --ndk-root")
    stage_dir = args.stage_dir.resolve()
    if stage_dir.exists() and not args.force:
        raise FileExistsError(f"stage exists: {stage_dir}; pass --force")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    for source in static_sources:
        destination = stage_dir / source.relative_to(artifact_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    input_destination = stage_dir / input_source.relative_to(artifact_dir)
    input_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_source, input_destination)
    (stage_dir / "contexts").mkdir()
    for shard in manifest["context_shards"]:
        shutil.copy2(artifact_dir / shard["binary"], stage_dir / shard["binary"])
    (stage_dir / "full_model.plan").write_text(plan)
    _compile_runner(env.sdk_root, ndk_root, stage_dir / "phase2_full_model")
    for source in _runtime_files(env):
        if not source.exists():
            raise FileNotFoundError(f"QAIRT runtime file missing: {source}")
        shutil.copy2(source, stage_dir / source.name)
    script = stage_dir / "run_device.sh"
    script.write_text(_device_script(remote_dir))
    script.chmod(0o755)
    deploy_manifest = {
        "schema_version": 1,
        "source_manifest_sha256": sha256_file(artifact_dir / "manifest.json"),
        "model": manifest["model"],
        "schedule": manifest["schedule"],
        "kv_attention_contract": manifest["kv_attention_contract"],
        "device_kv_interface": manifest["device_kv_interface"],
        "context_shards": [
            {
                "index": shard["index"],
                "binary": shard["binary"],
                "sha256": shard["context_sha256"],
                "graphs": len(shard["graph_keys"]),
            }
            for shard in manifest["context_shards"]
        ],
    }
    _atomic_json(stage_dir / "deploy_manifest.json", deploy_manifest)
    files = stage_file_hashes(stage_dir)
    assert_minimal_stage(files, require_complete=True)
    provenance = StageProvenance(
        source_manifest_sha256=sha256_file(artifact_dir / "manifest.json"),
        runner_source_sha256=full_model_native_source_sha256(ROOT),
        plan_sha256=sha256_bytes(plan.encode()),
        remote_dir=remote_dir,
        files=files,
    ).to_dict()
    _atomic_json(stage_dir / "stage_provenance.json", provenance)
    print(f"staged minimal persistent full-model runtime at {stage_dir}")


def _verify_stage(stage_dir: Path, artifact_dir: Path, remote_dir: str) -> dict[str, object]:
    provenance_path = stage_dir / "stage_provenance.json"
    if not provenance_path.exists():
        raise FileNotFoundError("stage has no provenance; run stage again")
    provenance = json.loads(provenance_path.read_text())
    expected = {
        "schema_version": STAGE_PROVENANCE_SCHEMA,
        "source_manifest_sha256": sha256_file(artifact_dir / "manifest.json"),
        "runner_source_sha256": full_model_native_source_sha256(ROOT),
        "plan_sha256": sha256_file(stage_dir / "full_model.plan"),
        "remote_dir": remote_dir,
        "files": stage_file_hashes(stage_dir),
    }
    if provenance != expected:
        raise RuntimeError("stage provenance is stale or a staged byte changed; run stage again")
    assert_minimal_stage(expected["files"], require_complete=True)
    return provenance


def _windows_path(path: Path) -> str:
    path = path.resolve()
    text = str(path)
    if text.startswith("/mnt/") and len(text) > 6 and text[6] == "/":
        return text[5].upper() + ":" + text[6:]
    raise ValueError("Windows adb.exe requires --stage-dir under /mnt/<drive>")


def _adb(adb: Path, *arguments: str, capture: bool = False):
    return subprocess.run([str(adb), *arguments], check=True, text=True, capture_output=capture)


def _getprop(adb: Path, name: str) -> str:
    completed = _adb(adb, "shell", "getprop", name, capture=True)
    values = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(values) != 1:
        raise RuntimeError(f"device property {name} is missing/ambiguous: {values}")
    return values[0]


def _require_s26_target(adb: Path) -> dict[str, str]:
    identity = {
        "product_model": _getprop(adb, "ro.product.model"),
        "soc_model": _getprop(adb, "ro.soc.model"),
    }
    if identity != {"product_model": "SM-S948N", "soc_model": "SM8850"}:
        raise RuntimeError(f"connected device is not the required S26 Ultra/SM8850: {identity}")
    return identity


def _verify_pushed_stage(
    adb: Path, remote_dir: str, expected: Mapping[str, str]
) -> None:
    paths = sorted(expected)
    command = f"cd {remote_dir} && sha256sum " + " ".join(f"./{path}" for path in paths)
    completed = _adb(adb, "shell", command, capture=True)
    verify_remote_file_hashes(expected, completed.stdout)


def _remote_stage_files(adb: Path, remote_dir: str) -> set[str]:
    special = _adb(
        adb,
        "shell",
        f"cd {remote_dir} && find . -mindepth 1 ! -type d ! -type f -print",
        capture=True,
    )
    if special.stdout:
        raise RuntimeError(
            "remote stage contains a symlink or another non-regular entry; "
            "rerun without --resume-remote to replace the isolated stage"
        )
    completed = _adb(
        adb,
        "shell",
        f"cd {remote_dir} && find . -type f -print0",
        capture=True,
    )
    return parse_remote_file_inventory(completed.stdout)


def _prepare_remote_stage(
    adb: Path, remote_dir: str, *, resume: bool
) -> None:
    quoted = shlex.quote(remote_dir)
    if not resume:
        _adb(adb, "shell", f"rm -rf {quoted} && mkdir -p {quoted}")
        return
    probe = _adb(
        adb,
        "shell",
        f"if [ -L {quoted} ]; then printf symlink; "
        f"elif [ -e {quoted} ] && [ ! -d {quoted} ]; then printf non-directory; fi",
        capture=True,
    )
    if probe.stdout:
        raise RuntimeError(
            "remote stage root is a symlink or non-directory; "
            "rerun without --resume-remote to replace it safely"
        )
    _adb(adb, "shell", f"mkdir -p {quoted}")
    verified = _adb(
        adb,
        "shell",
        f"if [ -d {quoted} ] && [ ! -L {quoted} ]; then printf directory; fi",
        capture=True,
    )
    if verified.stdout != "directory":
        raise RuntimeError("remote stage root changed while preparing resume")


def _remote_stage_hashes(
    adb: Path, remote_dir: str, paths: Iterable[str]
) -> dict[str, str]:
    canonical = sorted(set(paths))
    if not canonical:
        return {}
    command = f"cd {remote_dir} && sha256sum " + " ".join(
        shlex.quote(f"./{path}") for path in canonical
    )
    completed = _adb(adb, "shell", command, capture=True)
    return parse_remote_file_hashes(completed.stdout)


def _remove_unexpected_remote_files(
    adb: Path, remote_dir: str, unexpected: Iterable[str]
) -> None:
    paths = sorted(set(unexpected))
    if not paths:
        return
    command = f"cd {remote_dir} && rm -f " + " ".join(
        shlex.quote(f"./{path}") for path in paths
    )
    _adb(adb, "shell", command)


def _push_stage_files(
    adb: Path,
    stage_dir: Path,
    remote_dir: str,
    paths: Iterable[str],
) -> None:
    by_parent: dict[str, list[str]] = defaultdict(list)
    for path in sorted(set(paths)):
        parent = Path(path).parent.as_posix()
        by_parent[parent].append(path)
    total = sum(len(values) for values in by_parent.values())
    pushed = 0
    for parent, relative_paths in sorted(
        by_parent.items(),
        key=lambda item: max((stage_dir / path).stat().st_size for path in item[1]),
        reverse=True,
    ):
        remote_parent = remote_dir if parent == "." else f"{remote_dir}/{parent}"
        _adb(adb, "shell", f"mkdir -p {shlex.quote(remote_parent)}")
        local_paths = [
            _windows_path(stage_dir / path)
            if adb.suffix.lower() == ".exe"
            else str(stage_dir / path)
            for path in relative_paths
        ]
        print(
            f"push stage group {parent} ({len(relative_paths)} files, "
            f"{pushed + 1}-{pushed + len(relative_paths)}/{total})",
            flush=True,
        )
        _adb(adb, "push", *local_paths, remote_parent + "/")
        pushed += len(relative_paths)


def run_device(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.resolve()
    stage_dir = args.stage_dir.resolve()
    manifest = _load_manifest(artifact_dir)
    remote_dir = validate_remote_dir(args.remote_dir)
    provenance = _verify_stage(stage_dir, artifact_dir, remote_dir)
    adb = args.adb.expanduser().resolve()
    _adb(adb, "devices")
    device_identity = _require_s26_target(adb)
    _prepare_remote_stage(adb, remote_dir, resume=args.resume_remote)
    expected = provenance["files"]
    remote_files = _remote_stage_files(adb, remote_dir)
    expected_paths = set(expected)
    _remove_unexpected_remote_files(adb, remote_dir, remote_files - expected_paths)
    existing = remote_files & expected_paths
    remote_hashes = _remote_stage_hashes(adb, remote_dir, existing)
    reusable = {
        path
        for path, digest in remote_hashes.items()
        if digest == expected[path]
    }
    pending = expected_paths - reusable
    print(
        f"remote stage inventory: reuse={len(reusable)} push={len(pending)}",
        flush=True,
    )
    _push_stage_files(adb, stage_dir, remote_dir, pending)
    _verify_pushed_stage(adb, remote_dir, provenance["files"])
    shell = (
        f"chmod +x {remote_dir}/phase2_full_model {remote_dir}/run_device.sh && "
        f"{remote_dir}/run_device.sh"
    )
    try:
        completed = _adb(adb, "shell", shell, capture=True)
    except subprocess.CalledProcessError as error:
        log = (error.stdout or "") + (error.stderr or "")
        (artifact_dir / "device_run.log").write_text(log)
        raise RuntimeError("S26 full-model runner failed; see device_run.log") from error
    log = completed.stdout + completed.stderr
    (artifact_dir / "device_run.log").write_text(log)
    print(log, end="" if log.endswith("\n") else "\n")
    execution = verify_device_log(manifest, log)
    # Windows adb.exe cannot address the WSL ext4 artifact directory. Keep
    # pulled outputs beside (not inside) the /mnt/<drive> immutable stage.
    pulled = stage_dir.with_name(stage_dir.name + "-outputs")
    pulled.mkdir(exist_ok=True)
    output_target = _windows_path(pulled) if adb.suffix.lower() == ".exe" else str(pulled)
    _adb(adb, "pull", remote_dir + "/outputs/.", output_target)
    cache_path = pulled / "tq_cache.bin"
    cache_target = _windows_path(cache_path) if adb.suffix.lower() == ".exe" else str(cache_path)
    _adb(adb, "pull", remote_dir + "/tq_cache.bin", cache_target)
    outputs = verify_pulled_outputs(manifest, pulled, cache_path)
    metrics = {"device": device_identity, "device_execution": execution, **outputs}
    _atomic_json(artifact_dir / "device_phase5_metrics.json", metrics)
    print("Phase 5 S26 deployment smoke passed: no host fallback, 591 HTP calls, 28 KV layers")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    export.add_argument("--model", default=DEFAULT_MODEL)
    export.add_argument("--revision", default=DEFAULT_MODEL_REVISION)
    export.add_argument("--policy", default="tq4-lm-wht")
    export.add_argument("--prefill-tokens", type=int, default=DEFAULT_PREFILL_TOKENS)
    export.add_argument("--decode-steps", type=int, default=DEFAULT_DECODE_STEPS)
    export.add_argument("--max-cache-tokens", type=int, default=DEFAULT_MAX_CACHE_TOKENS)
    export.add_argument("--calibration-samples", type=int, default=4)
    export.add_argument("--force", action="store_true")
    export.set_defaults(func=export_artifacts)
    build = subparsers.add_parser("build")
    build.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    build.add_argument("--sdk-root")
    build.add_argument("--builder-python")
    build.add_argument("--force", action="store_true")
    build.set_defaults(func=build_dlcs)
    context = subparsers.add_parser("context")
    context.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    context.add_argument("--sdk-root")
    context.add_argument("--builder-python")
    context.add_argument("--force", action="store_true")
    context.set_defaults(func=compose_contexts)
    stage = subparsers.add_parser("stage")
    stage.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    stage.add_argument("--stage-dir", type=Path, required=True)
    stage.add_argument("--sdk-root")
    stage.add_argument("--ndk-root")
    stage.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    stage.add_argument("--force", action="store_true")
    stage.set_defaults(func=stage_artifacts)
    run = subparsers.add_parser("run")
    run.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    run.add_argument("--stage-dir", type=Path, required=True)
    run.add_argument("--adb", type=Path, default=Path("/mnt/c/adb/adb.exe"))
    run.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    run.add_argument(
        "--resume-remote",
        action="store_true",
        help="reuse only SHA-verified files already present in the remote stage",
    )
    run.set_defaults(func=run_device)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if hasattr(args, "prefill_tokens") and args.prefill_tokens != DEFAULT_PREFILL_TOKENS:
        raise ValueError("Phase 5 fixed prefill graph requires exactly 16 tokens")
    if hasattr(args, "decode_steps") and args.decode_steps != DEFAULT_DECODE_STEPS:
        raise ValueError("Phase 5 verification requires exactly two decode steps")
    if hasattr(args, "calibration_samples") and args.calibration_samples < 1:
        raise ValueError("calibration-samples must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
