from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from scripts.runtime.decoder_layer import (
    checked_source, group_context_layers, sha256, shard_graph_inventories,
    state_layout, validate_inventory,
    validate_output_location, verify_build_sources, write_static,
)
from scripts.runtime.htp_adapter import runtime_shared_libraries


def _artifact(tmp_path: Path) -> tuple[Path, dict]:
    artifact = tmp_path / "source"
    artifact.mkdir()
    model = {"hidden_size": 4, "intermediate_size": 8, "num_hidden_layers": 1,
             "head_dim": 4, "num_attention_heads": 2,
             "num_key_value_heads": 1, "rope_theta": 1e6,
             "rms_norm_eps": 1e-6}

    def save(name: str, values: np.ndarray, dtype: str) -> dict:
        path = artifact / name
        values.tofile(path)
        return {"path": name, "bytes": path.stat().st_size,
                "sha256": sha256(path), "dtype": dtype,
                "shape": list(values.shape)}

    weights = {}
    for op, shape in {"q": (8, 4), "k": (4, 4), "v": (4, 4), "o": (4, 8),
                      "gate": (8, 4), "up": (8, 4), "down": (4, 8)}.items():
        # BF16 bit patterns include sign, zero, fractions and values >1.
        values = np.resize(np.array([0x0000, 0x8000, 0x3EAB, 0xC010], "<u2"), shape)
        weights[f"layers/000/{op}_proj"] = save(f"{op}.bf16", values, "BFLOAT16_LE")
    constants = {}
    for name in ("input_norm", "post_norm", "q_norm", "k_norm", "key_signs_in",
                 "key_signs_out", "value_signs_in", "value_signs_out", "codebook"):
        constants[name] = save(f"{name}.f32", np.ones(16 if name == "codebook" else 4,
                                                     "<f4"), "IEEE_FLOAT32_LE")
    return artifact, {"model": model, "weights": weights,
                      "cpu_static": {"layers": [constants]}}


def test_static_weights_use_ieee_fp16_conversion_and_keep_matrix_order(tmp_path: Path) -> None:
    artifact, manifest = _artifact(tmp_path)
    output = tmp_path / "static"
    receipt = write_static(artifact, manifest, 0, output)
    assert len(receipt) == 7
    expected = np.resize(np.array([0.0, -0.0, 0.333984375, -2.25], "<f2"), (8, 4))
    assert (output / "q_weight.raw").read_bytes() == expected.tobytes()
    assert (output / "input_norm.raw").read_bytes() == (artifact / "input_norm.f32").read_bytes()
    assert all(entry["fp16_sha256"] for entry in receipt)


@pytest.mark.parametrize("mutation", ["checksum", "missing", "shape", "dtype"])
def test_source_weight_errors_fail_before_context_generation(tmp_path: Path, mutation: str) -> None:
    artifact, manifest = _artifact(tmp_path)
    weight = manifest["weights"]["layers/000/q_proj"]
    if mutation == "checksum":
        (artifact / weight["path"]).write_bytes(b"\x01" * weight["bytes"])
    elif mutation == "missing":
        (artifact / weight["path"]).unlink()
    elif mutation == "shape":
        weight["shape"] = [4, 8]
    else:
        weight["dtype"] = "IEEE_FLOAT16_LE"
    with pytest.raises(ValueError):
        write_static(artifact, manifest, 0, tmp_path / "static")


def test_source_descriptor_cannot_escape_artifact(tmp_path: Path) -> None:
    artifact, manifest = _artifact(tmp_path)
    descriptor = copy.deepcopy(manifest["weights"]["layers/000/q_proj"])
    descriptor["path"] = "../outside.raw"
    (tmp_path / "outside.raw").write_bytes(b"x" * descriptor["bytes"])
    descriptor["sha256"] = sha256(tmp_path / "outside.raw")
    with pytest.raises(ValueError, match="outside artifact"):
        checked_source(artifact, descriptor)


@pytest.mark.parametrize("field,value", [("dtype", "IEEE_FLOAT16_LE"),
                                         ("shape", [2, 2]), ("bytes", 8)])
def test_static_constant_contract_rejects_mismatched_metadata(
        tmp_path: Path, field: str, value: object) -> None:
    artifact, manifest = _artifact(tmp_path)
    manifest["cpu_static"]["layers"][0]["input_norm"][field] = value
    with pytest.raises(ValueError, match="constant tensor contract"):
        write_static(artifact, manifest, 0, tmp_path / "static")


def _inventory() -> tuple[dict, dict]:
    model = {"hidden_size": 4, "intermediate_size": 8, "head_dim": 4,
             "num_hidden_layers": 1,
             "num_attention_heads": 2, "num_key_value_heads": 1}

    def tensor(name: str, kind: str, dtype: str, dims: list[int]) -> dict:
        result = {"info": {"name": name, "type": f"QNN_TENSOR_TYPE_{kind}",
                           "dataType": f"QNN_DATATYPE_{dtype}", "dimensions": dims}}
        if dtype == "UFIXED_POINT_8":
            result["info"]["quantizeParams"] = {
                "quantizationEncoding": "QNN_QUANTIZATION_ENCODING_SCALE_OFFSET",
                "scaleOffset": {"scale": 1.0, "offset": 0}}
        return result

    inputs = [tensor("hidden_in", "APP_WRITE", "FLOAT_32", [1, 1, 2, 4]),
              tensor("position", "APP_WRITE", "INT_32", [1, 1, 1, 1]),
              tensor("sequence_length", "APP_WRITE", "INT_32", [1, 1, 1, 1])]
    for plane in ("packed_k", "packed_v", "norm_k", "norm_v"):
        packed = plane.startswith("packed")
        inputs.append(tensor(f"past_{plane}", "APP_WRITE",
                             "UFIXED_POINT_8" if packed else "FLOAT_16",
                             [1, 1, 32, 2 if packed else 1]))
    outputs = [tensor("hidden_out", "APP_READ", "FLOAT_32", [1, 1, 2, 4]),
               tensor("query", "APP_READ", "FLOAT_32", [1, 2, 2, 4]),
               tensor("attention_context", "APP_READ", "FLOAT_32", [1, 2, 2, 4])]
    for plane in ("packed_k", "packed_v", "norm_k", "norm_v"):
        packed = plane.startswith("packed")
        outputs.append(tensor(f"current_{plane}_h000", "APP_READ",
                              "UFIXED_POINT_8" if packed else "FLOAT_16",
                              [1, 1, 2, 2 if packed else 1]))
    return {"info": {"graphs": [{"info": {"graphName": "layer0",
                                           "graphInputs": inputs,
                                           "graphOutputs": outputs}}]}}, model


@pytest.mark.parametrize("mutation", [None, "dtype", "shape", "missing", "extra_graph", "quant"])
def test_context_inventory_gate(mutation: str | None) -> None:
    inventory, model = _inventory()
    graph = inventory["info"]["graphs"][0]["info"]
    if mutation == "dtype":
        graph["graphInputs"][0]["info"]["dataType"] = "QNN_DATATYPE_FLOAT_16"
    elif mutation == "shape":
        graph["graphOutputs"][-1]["info"]["dimensions"] = [1, 1, 64, 1]
    elif mutation == "missing":
        graph["graphOutputs"].pop()
    elif mutation == "extra_graph":
        inventory["info"]["graphs"].append(copy.deepcopy(inventory["info"]["graphs"][0]))
    elif mutation == "quant":
        graph["graphOutputs"][3]["info"]["quantizeParams"]["scaleOffset"]["scale"] = 0.5
    if mutation is None:
        validate_inventory(inventory, "layer0", model, 2, 32, False)
    else:
        with pytest.raises(ValueError):
            validate_inventory(inventory, "layer0", model, 2, 32, False)


def test_split_io_provenance_keeps_global_current_packed_plane_offsets() -> None:
    model = {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 128}
    first = state_layout(model, 0, 1024)
    second = state_layout(model, 1, 1024)
    assert first == [1, 38930944, 2560, 19466752, 18876928, 38341120,
                     8, 1024, 128, 65536, 2048, 0]
    assert second[2:6] == [first[2] + 524288, first[3] + 524288,
                           first[4] + 16384, first[5] + 16384]
    assert first[1] == second[1]  # Both graphs use slices of one global allocation.


@pytest.mark.parametrize("subpath", ["", "contexts", "new/nested/contexts"])
def test_output_cannot_write_inside_immutable_artifact(tmp_path: Path, subpath: str) -> None:
    artifact = tmp_path / "artifact"
    with pytest.raises(ValueError, match="immutable"):
        validate_output_location(artifact, artifact / subpath)
    validate_output_location(artifact, tmp_path / "derived-contexts")


@pytest.mark.parametrize("mutation", [None, "manifest.json", "model.cpp",
                                      "libOpPkgExample_x86.so",
                                      "libOpPkgExample_arm.so",
                                      "libOpPkgExample_v81skel.so",
                                      "op_package_build_receipt.json"])
def test_completion_rechecks_all_composition_sources(
        tmp_path: Path, mutation: str | None) -> None:
    names = ["manifest.json", "model.cpp", "libOpPkgExample_x86.so",
             "libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so",
             "op_package_build_receipt.json"]
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    receipt = {
        "source_manifest_sha256": sha256(tmp_path / names[0]),
        "model_source_sha256": sha256(tmp_path / names[1]),
        "op_package_sha256": sha256(tmp_path / names[2]),
        "op_package_runtime_sha256": {
            name: sha256(tmp_path / name) for name in names[3:5]},
        "op_package_build_receipt_sha256": sha256(tmp_path / names[5]),
    }
    if mutation is not None:
        (tmp_path / mutation).write_bytes(b"changed during build")
        with pytest.raises(RuntimeError, match="source changed"):
            verify_build_sources(receipt, tmp_path / names[0],
                                 tmp_path / names[1], tmp_path)
    else:
        verify_build_sources(receipt, tmp_path / names[0],
                             tmp_path / names[1], tmp_path)


def test_optional_x86_package_is_excluded_from_android_artifact_receipts(
        tmp_path: Path) -> None:
    runtime = ["libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so",
               "libqnn_tqattn_tq4_decode.so"]
    for name in [*runtime, "libOpPkgExample_x86.so", "receipt.json"]:
        (tmp_path / name).write_bytes(b"artifact")
    assert [path.name for path in runtime_shared_libraries(tmp_path)] == sorted(runtime)


def test_context_shards_keep_one_graph_per_layer_and_support_partial_diagnostics() -> None:
    assert group_context_layers(list(range(9))) == [
        (0, [0, 1, 2, 3]), (1, [4, 5, 6, 7]), (2, [8])]
    assert group_context_layers([0]) == [(0, [0])]
    assert group_context_layers([4, 5]) == [(1, [4, 5])]


@pytest.mark.parametrize("layers", [[], [1, 0], [0, 0], [-1]])
def test_context_shards_reject_ambiguous_layer_order(layers: list[int]) -> None:
    with pytest.raises(ValueError, match="increasing"):
        group_context_layers(layers)


@pytest.mark.parametrize("mutation", [None, "duplicate", "missing", "extra"])
def test_shard_inventory_preserves_exact_graph_coverage(mutation: str | None) -> None:
    inventory, model = _inventory()
    graph1 = copy.deepcopy(inventory["info"]["graphs"][0])
    graph1["info"]["graphName"] = "layer1"
    inventory["info"]["graphs"].append(graph1)
    if mutation == "duplicate":
        graph1["info"]["graphName"] = "layer0"
    elif mutation == "missing":
        inventory["info"]["graphs"].pop()
    elif mutation == "extra":
        graph2 = copy.deepcopy(graph1)
        graph2["info"]["graphName"] = "layer2"
        inventory["info"]["graphs"].append(graph2)
    if mutation is not None:
        with pytest.raises(ValueError, match="exactly"):
            shard_graph_inventories(inventory, ["layer0", "layer1"])
    else:
        graphs = shard_graph_inventories(inventory, ["layer0", "layer1"])
        for name in ("layer0", "layer1"):
            validate_inventory(graphs[name], name, model, 2, 32, False)


def test_graph_specific_static_directories_keep_layer_weights_distinct(tmp_path: Path) -> None:
    artifact, manifest = _artifact(tmp_path)
    manifest["model"]["num_hidden_layers"] = 2
    manifest["cpu_static"]["layers"].append(
        copy.deepcopy(manifest["cpu_static"]["layers"][0]))
    for op in ("q", "k", "v", "o", "gate", "up", "down"):
        descriptor = copy.deepcopy(manifest["weights"][f"layers/000/{op}_proj"])
        if op == "q":
            path = artifact / "q_layer1.bf16"
            np.full(descriptor["shape"], 0x4000, dtype="<u2").tofile(path)
            descriptor.update(path=path.name, sha256=sha256(path))
        manifest["weights"][f"layers/001/{op}_proj"] = descriptor
    first = tmp_path / "static/tq_decoder_layer_l000_r128"
    second = tmp_path / "static/tq_decoder_layer_l001_r128"
    write_static(artifact, manifest, 0, first)
    expected_first = (first / "q_weight.raw").read_bytes()
    write_static(artifact, manifest, 1, second)
    assert (first / "q_weight.raw").read_bytes() == expected_first
    assert (second / "q_weight.raw").read_bytes() != expected_first
    assert np.fromfile(second / "q_weight.raw", dtype="<f2").tolist() == [2.0] * 32
