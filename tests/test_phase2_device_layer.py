from __future__ import annotations

import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.history.phase2.scripts.device_layer import (
    LINEAR_NAMES,
    _expected_transfer_summary,
    _new_device_kv_interface,
    _validate_output_metrics,
    _verify_device_log,
)
from turboquant_qnn.config import preset
from turboquant_qnn.hf_cache import TurboQuantCacheLayer
from turboquant_qnn.runtime import DeviceKVLayout, SharedKVLayout, _dlc_builder, inspect_device_kv_cache
from turboquant_qnn.runtime.attention import turboquant_attention
from turboquant_qnn.quantizer import PackedQuantizedTensor, TurboQuantizer


ROOT = Path(__file__).resolve().parents[1]


def test_device_kv_layout_has_aligned_fixed_planes_and_exact_offsets():
    layout = DeviceKVLayout(num_layers=2, num_kv_heads=3, head_dim=8, max_tokens=5)
    offsets = (
        layout.layer_state_offset,
        layout.key_indices_offset,
        layout.key_norms_offset,
        layout.value_indices_offset,
        layout.value_norms_offset,
        layout.total_bytes,
    )
    assert all(offset % 64 == 0 for offset in offsets)
    assert offsets == tuple(sorted(offsets))
    assert layout.index_offset(key=True, layer=1, head=2, token=4, channel=7) == (
        layout.key_indices_offset
        + layout.index_layer_stride
        + 2 * layout.index_head_stride
        + 4 * layout.packed_width
        + 3
    )
    assert layout.norm_offset(key=False, layer=1, head=2, token=4) == (
        layout.value_norms_offset
        + layout.norm_layer_stride
        + 2 * layout.norm_head_stride
        + 8
    )
    with pytest.raises(IndexError):
        layout.index_offset(key=True, layer=2, head=0, token=0)


def test_device_kv_layout_rejects_cross_abi_alignment_and_invalid_wht_dimension():
    with pytest.raises(ValueError, match="fixed at 64"):
        DeviceKVLayout(
            num_layers=1,
            num_kv_heads=2,
            head_dim=8,
            max_tokens=16,
            alignment=128,
        )
    with pytest.raises(ValueError, match="power of two"):
        DeviceKVLayout(num_layers=1, num_kv_heads=2, head_dim=6, max_tokens=16)
    with pytest.raises(ValueError, match="uint32"):
        DeviceKVLayout(num_layers=1 << 32, num_kv_heads=2, head_dim=8, max_tokens=16)


def test_multi_layer_kv_manifest_keeps_invocation_layer_out_of_geometry():
    layout = DeviceKVLayout(num_layers=28, num_kv_heads=8, head_dim=128, max_tokens=4096)
    shared = layout.to_manifest()
    assert "active_layer" not in shared
    assert shared["num_layers"] == 28
    assert shared["packed_cache"]["total_bytes"] == 121112576
    assert layout.to_manifest(layer_index=27)["active_layer"] == 27


def test_projection_to_cache_mapping_is_a_zero_copy_strided_view():
    layout = SharedKVLayout(num_kv_heads=2, head_dim=4)
    projection = torch.arange(3 * 8, dtype=torch.float32).reshape(1, 3, 8)
    cache = layout.reshape_projection_to_cache(projection)
    assert cache.data_ptr() == projection.data_ptr()
    assert cache.stride() == (24, 4, 8, 1)
    for sequence in range(3):
        for head in range(2):
            torch.testing.assert_close(
                cache[0, head, sequence], projection[0, sequence, head * 4 : (head + 1) * 4]
            )


def test_device_log_verifier_requires_every_htp_and_cache_transition():
    linears = {
        "q_proj": {"in_features": 16, "out_features": 16},
        "k_proj": {"in_features": 16, "out_features": 8},
        "v_proj": {"in_features": 16, "out_features": 8},
        "o_proj": {"in_features": 16, "out_features": 16},
        "gate_proj": {"in_features": 16, "out_features": 24},
        "up_proj": {"in_features": 16, "out_features": 24},
        "down_proj": {"in_features": 24, "out_features": 16},
    }
    manifest = {
        "batch_size": 1,
        "layer": 0,
        "prefill_tokens": 3,
        "decode_steps": 2,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "linears": linears,
        "steps": [
            {"name": "prefill", "rows": 3, "position_start": 0},
            {"name": "decode_000", "rows": 1, "position_start": 3},
            {"name": "decode_001", "rows": 1, "position_start": 4},
        ],
        "qnn_io": {
            f"{shape}_{name}": {} for shape in ("prefill", "decode") for name in LINEAR_NAMES
        },
    }
    interface = _new_device_kv_interface(manifest, max_tokens=8)
    manifest["device_kv_interface"] = interface
    abi_id = interface["abi_id"]
    cache_bytes = interface["packed_cache"]["total_bytes"]
    lines = [
        f"DEVICE_KV_ABI abi={abi_id} version=2 owner=S26_CPU qnn_native=ufxp16 "
        f"bridge=f32_file projection=BSHD attention_view=BHSD cache=LHTC alignment=64 "
        f"cache_bytes={cache_bytes} transpose_copies=0"
    ]
    past = 0
    for index, step in enumerate(manifest["steps"]):
        lines.extend(
            f"HTP_LINEAR {step['name']}_{tag}"
            for tag in ("q", "k", "v", "o", "gate", "up", "down")
        )
        rows = step["rows"]
        lines.append(
            f"DEVICE_KV_ATTACH abi={abi_id} layer=0 sequence={past} generation={index} "
            f"created={1 if index == 0 else 0} file_bytes={cache_bytes} inode=123 "
            "mmap_alignment=64"
        )
        lines.append(
            f"DEVICE_KV_COMMIT abi={abi_id} layer=0 position={past} rows={rows} "
            f"before={past} after={past + rows} generation={index + 1} "
            f"file_bytes={cache_bytes} inode=123"
        )
        packed_width = interface["packed_cache"]["packed_width"]
        lines.append(
            "DEVICE_KV_IO layer=0 bridge=f32_file qnn_native=ufxp16 qnn_to_cpu_calls=3 "
            f"qnn_to_cpu_bytes={rows * (4 + 2 * 2) * 4 * 4} "
            f"qnn_kv_bytes={rows * 2 * 2 * 4 * 4} cpu_to_qnn_calls=1 "
            f"cpu_to_qnn_bytes={rows * 4 * 4 * 4} layout_copy_calls=0 layout_copy_bytes=0 "
            f"cache_read_bytes={past * 2 * 2 * (packed_width + 2)} "
            f"cache_append_bytes={rows * 2 * 2 * (packed_width + 2)} "
            "cache_full_rewrite_bytes=0"
        )
        lines.append(
            f"CPU_TQ_ATTENTION rows={rows} past={past} cache={past + rows} milliseconds=0.5"
        )
        past += rows
    summary = _expected_transfer_summary(manifest)
    lines.append(
        "DEVICE_TRANSFER_SUMMARY "
        + " ".join(f"{key}={value}" for key, value in summary.items())
        + " output_relocation=rename qnn_internal_copies=unobserved"
    )
    lines.extend(("qnn-net-run build version: v2.48", "DEVICE_LAYER_OK"))

    result = _verify_device_log(manifest, "\n".join(lines))
    assert result["htp_linear_calls"] == 21
    assert [step["past"] for step in result["cpu_attention_steps"]] == [0, 3, 4]
    assert result["kv_interface"]["inode"] == 123
    assert result["copy_accounting"]["explicit_output_copy_calls"] == 0

    with pytest.raises(RuntimeError, match="HTP execution markers differ"):
        _verify_device_log(manifest, "\n".join(lines).replace("HTP_LINEAR decode_001_down\n", ""))


def test_device_metric_smoke_gate_rejects_non_finite_or_inaccurate_outputs():
    passing = {
        "steps": {
            "prefill": {"finite": True, "cosine": 0.99, "relative_rms": 0.1},
        }
    }
    _validate_output_metrics(passing, min_cosine=0.95, max_relative_rms=0.3)
    passing["steps"]["prefill"]["cosine"] = 0.9
    with pytest.raises(RuntimeError, match="cosine"):
        _validate_output_metrics(passing, min_cosine=0.95, max_relative_rms=0.3)


def test_dlc_builder_writes_every_held_out_calibration_sample(tmp_path, monkeypatch):
    calibration = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
    captured: dict[str, object] = {}

    def fake_run(command, env, produced, what):
        del env, what
        captured["command"] = command
        input_list = Path(command[command.index("-l") + 1])
        captured["lines"] = input_list.read_text().splitlines()
        captured["samples"] = [
            np.fromfile(line.removeprefix("x:="), dtype=np.float32).reshape(2, 4)
            for line in captured["lines"]
        ]
        produced.write_bytes(b"dlc")

    monkeypatch.setattr(_dlc_builder, "_run", fake_run)
    _dlc_builder.quantize_dlc(
        tmp_path / "float.dlc",
        tmp_path / "quantized.dlc",
        calibration,
        tmp_path,
        tmp_path / "sdk",
        8,
        16,
        True,
        "min-max",
        "symmetric",
        "min-max",
        "asymmetric",
    )
    assert len(captured["lines"]) == 3
    for actual, expected in zip(captured["samples"], calibration, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert "--act_quantizer_calibration" in captured["command"]
    assert "--act_quantizer_schema" in captured["command"]


def test_dlc_builder_stores_explicit_graph_name_in_onnx(tmp_path):
    output = tmp_path / "linear.onnx"
    _dlc_builder.build_onnx(
        np.eye(2, dtype=np.float32),
        None,
        1,
        output,
        graph_name="layer_03_decode_q_proj",
    )
    model = _dlc_builder.onnx.load(output)
    assert model.graph.name == "layer_03_decode_q_proj"

    legacy_output = tmp_path / "legacy.onnx"
    _dlc_builder.build_onnx(np.eye(2, dtype=np.float32), None, 1, legacy_output)
    assert _dlc_builder.onnx.load(legacy_output).graph.name == "linear"


def test_dlc_builder_uses_graph_name_as_converter_output_stem(
    tmp_path, monkeypatch
):
    payload = tmp_path / "linear.npz"
    output = tmp_path / "arbitrary_output_name.dlc"
    np.savez(
        payload,
        weight=np.eye(2, dtype=np.float32),
        bias=np.zeros(0, dtype=np.float32),
        m=np.int64(1),
    )
    captured: dict[str, str] = {}

    def fake_convert(onnx_path, dlc_path, sdk_root, *, float_bitwidth=32):
        del sdk_root, float_bitwidth
        captured["onnx_graph"] = _dlc_builder.onnx.load(onnx_path).graph.name
        captured["dlc_stem"] = dlc_path.stem
        dlc_path.write_bytes(b"dlc")

    monkeypatch.setattr(_dlc_builder, "convert_to_dlc", fake_convert)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "_dlc_builder.py",
            "--npz",
            str(payload),
            "--out",
            str(output),
            "--sdk-root",
            str(tmp_path / "sdk"),
            "--graph-name",
            "layer_12_prefill_down_proj",
        ],
    )

    _dlc_builder.main()

    assert captured == {
        "onnx_graph": "layer_12_prefill_down_proj",
        "dlc_stem": "layer_12_prefill_down_proj",
    }
    assert output.read_bytes() == b"dlc"


def test_dlc_builder_preserves_explicit_graph_name_through_quantization(
    tmp_path, monkeypatch
):
    payload = tmp_path / "linear.npz"
    output = tmp_path / "quantized.dlc"
    np.savez(
        payload,
        weight=np.eye(2, dtype=np.float32),
        bias=np.zeros(0, dtype=np.float32),
        m=np.int64(1),
        calib=np.ones((2, 1, 2), dtype=np.float32),
    )
    captured: dict[str, str] = {}

    def fake_convert(onnx_path, dlc_path, sdk_root):
        del onnx_path, sdk_root
        captured["converter_stem"] = dlc_path.stem
        dlc_path.write_bytes(b"float-dlc")

    def fake_quantize(float_dlc, out_dlc, *args):
        del args
        captured["quantizer_input_stem"] = float_dlc.stem
        out_dlc.write_bytes(b"quantized-dlc")

    monkeypatch.setattr(_dlc_builder, "convert_to_dlc", fake_convert)
    monkeypatch.setattr(_dlc_builder, "quantize_dlc", fake_quantize)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "_dlc_builder.py",
            "--npz",
            str(payload),
            "--out",
            str(output),
            "--sdk-root",
            str(tmp_path / "sdk"),
            "--graph-name",
            "layer_12_decode_down_proj",
            "--weight-bits",
            "8",
        ],
    )

    _dlc_builder.main()

    assert captured == {
        "converter_stem": "layer_12_decode_down_proj",
        "quantizer_input_stem": "layer_12_decode_down_proj",
    }
    assert output.read_bytes() == b"quantized-dlc"


@pytest.mark.parametrize(
    "name",
    (
        "",
        "3_layer",
        "layer-3",
        "layer.3",
        "layer/q_proj",
        "한글_graph",
        "a" * 128,
    ),
)
def test_dlc_builder_rejects_unsafe_graph_names(name, tmp_path):
    with pytest.raises(ValueError, match="graph name"):
        _dlc_builder.build_onnx(
            np.eye(2, dtype=np.float32),
            None,
            1,
            tmp_path / "invalid.onnx",
            graph_name=name,
        )


@pytest.fixture(scope="module")
def cpu_runner(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is needed for the portable CPU runner test")
    output = tmp_path_factory.mktemp("phase2-cpu-runner") / "phase2_cpu_layer"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(
                ROOT
                / "experiments"
                / "history"
                / "phase2"
                / "device"
                / "cpu_layer.cpp"
            ),
            "-o",
            str(output),
        ],
        check=True,
    )
    return output


def _raw(path: Path, values: torch.Tensor) -> Path:
    values.detach().to(torch.float32).contiguous().numpy().tofile(path)
    return path


def _invoke(
    binary: Path, command: str, *, check: bool = True, **arguments
) -> subprocess.CompletedProcess:
    argv = [str(binary), command]
    for name, value in arguments.items():
        argv.extend(("--" + name.replace("_", "-"), str(value)))
    return subprocess.run(argv, check=check, text=True, capture_output=True)


def test_cpu_runner_basic_qwen_operations_match_torch(cpu_runner, tmp_path):
    generator = torch.Generator().manual_seed(9)
    rows, dim, intermediate = 3, 16, 24
    hidden = torch.randn(rows, dim, generator=generator)
    branch = torch.randn(rows, dim, generator=generator)
    weight = torch.randn(dim, generator=generator)
    eps = 1e-6
    _raw(tmp_path / "hidden.raw", hidden)
    _raw(tmp_path / "branch.raw", branch)
    _raw(tmp_path / "weight.raw", weight)

    _invoke(
        cpu_runner,
        "rmsnorm",
        input=tmp_path / "hidden.raw",
        weight=tmp_path / "weight.raw",
        output=tmp_path / "norm.raw",
        rows=rows,
        dim=dim,
        eps=eps,
    )
    actual = torch.from_numpy(np.fromfile(tmp_path / "norm.raw", dtype=np.float32).copy())
    expected = (hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + eps) * weight).flatten()
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)

    _invoke(
        cpu_runner,
        "add-rmsnorm",
        residual=tmp_path / "hidden.raw",
        branch=tmp_path / "branch.raw",
        weight=tmp_path / "weight.raw",
        residual_output=tmp_path / "residual.raw",
        norm_output=tmp_path / "post_norm.raw",
        rows=rows,
        dim=dim,
        eps=eps,
    )
    summed = hidden + branch
    np.testing.assert_allclose(
        np.fromfile(tmp_path / "residual.raw", dtype=np.float32),
        summed.flatten().numpy(),
        rtol=0,
        atol=0,
    )
    post = summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + eps) * weight
    np.testing.assert_allclose(
        np.fromfile(tmp_path / "post_norm.raw", dtype=np.float32),
        post.flatten().numpy(),
        rtol=2e-6,
        atol=2e-6,
    )

    gate = torch.randn(rows, intermediate, generator=generator)
    up = torch.randn(rows, intermediate, generator=generator)
    _raw(tmp_path / "gate.raw", gate)
    _raw(tmp_path / "up.raw", up)
    _invoke(
        cpu_runner,
        "silu-mul",
        gate=tmp_path / "gate.raw",
        up=tmp_path / "up.raw",
        output=tmp_path / "gated.raw",
        count=gate.numel(),
    )
    np.testing.assert_allclose(
        np.fromfile(tmp_path / "gated.raw", dtype=np.float32),
        (torch.nn.functional.silu(gate) * up).flatten().numpy(),
        rtol=2e-6,
        atol=2e-6,
    )


def _head_norm_and_rope(states, weight, cosine, sine, eps):
    states = states * torch.rsqrt(states.square().mean(-1, keepdim=True) + eps) * weight
    half = states.shape[-1] // 2
    rotated = torch.cat((-states[..., half:], states[..., :half]), dim=-1)
    return states * cosine[None, None, :, :] + rotated * sine[None, None, :, :]


def _python_attention_step(layer, q, k, v, q_weight, k_weight, cosine, sine, scaling, eps):
    rows, query_heads, head_dim = q.shape
    kv_heads = k.shape[1]
    query = q.permute(1, 0, 2).unsqueeze(0)
    key = k.permute(1, 0, 2).unsqueeze(0)
    value = v.permute(1, 0, 2).unsqueeze(0)
    query = _head_norm_and_rope(query, q_weight, cosine, sine, eps)
    key = _head_norm_and_rope(key, k_weight, cosine, sine, eps)
    past = layer.append(key, value)
    output = turboquant_attention(
        query,
        layer.iter_key_chunks,
        layer.iter_value_chunks,
        key,
        value,
        scaling=scaling,
        num_key_value_groups=query_heads // kv_heads,
        past_length=past,
    )
    return output.squeeze(0).permute(1, 0, 2).reshape(rows, query_heads * head_dim)


def _concatenated_payload(chunks, field):
    tensors = [getattr(chunk, field) for chunk in chunks]
    if field == "norms":
        return torch.cat(tensors, dim=-1).permute(0, 2, 1).contiguous().numpy()
    return torch.cat(tensors, dim=-2).permute(0, 2, 1, 3).contiguous().numpy()


def _assert_cache_bytes_match(
    cache_path: Path,
    layer: TurboQuantCacheLayer,
    layout: DeviceKVLayout,
    active_layer: int,
    abi_id: str,
):
    raw = cache_path.read_bytes()
    descriptor = layout.to_manifest(layer_index=active_layer)
    descriptor["abi_id"] = abi_id
    report = inspect_device_kv_cache(cache_path, descriptor)
    assert report["sequence_lengths"][active_layer] == layer.get_seq_length()
    assert all(
        sequence == 0
        for index, sequence in enumerate(report["sequence_lengths"])
        if index != active_layer
    )
    assert report["file_bytes"] == layout.total_bytes
    assert len(raw) == layout.total_bytes

    key_chunks = layer._key_stream.compressed_chunks
    value_chunks = layer._value_stream.compressed_chunks
    assert all(isinstance(chunk, PackedQuantizedTensor) for chunk in key_chunks + value_chunks)
    expected_key_norms = _concatenated_payload(key_chunks, "norms").view(np.uint16).squeeze(0)
    expected_value_norms = _concatenated_payload(value_chunks, "norms").view(np.uint16).squeeze(0)
    expected_key_indices = _concatenated_payload(key_chunks, "packed_indices").squeeze(0)
    expected_value_indices = _concatenated_payload(value_chunks, "packed_indices").squeeze(0)
    for token in range(layer.get_seq_length()):
        for head in range(layer.num_heads):
            key_norm = np.frombuffer(
                raw,
                dtype="<u2",
                count=1,
                offset=layout.norm_offset(
                    key=True, layer=active_layer, head=head, token=token
                ),
            )[0]
            value_norm = np.frombuffer(
                raw,
                dtype="<u2",
                count=1,
                offset=layout.norm_offset(
                    key=False, layer=active_layer, head=head, token=token
                ),
            )[0]
            assert key_norm == expected_key_norms[token, head]
            assert value_norm == expected_value_norms[token, head]
            key_offset = layout.index_offset(
                key=True, layer=active_layer, head=head, token=token
            )
            value_offset = layout.index_offset(
                key=False, layer=active_layer, head=head, token=token
            )
            np.testing.assert_array_equal(
                np.frombuffer(raw, dtype=np.uint8, count=layout.packed_width, offset=key_offset),
                expected_key_indices[token, head],
            )
            np.testing.assert_array_equal(
                np.frombuffer(raw, dtype=np.uint8, count=layout.packed_width, offset=value_offset),
                expected_value_indices[token, head],
            )


def test_cpu_turboquant_attention_matches_python_across_prefill_and_decode(
    cpu_runner, tmp_path
):
    torch.manual_seed(21)
    head_dim, query_heads, kv_heads = 8, 4, 2
    eps = 1e-6
    scaling = head_dim**-0.5
    config = preset("tq4-lm-wht")
    layer = TurboQuantCacheLayer(head_dim, config, layer_idx=0)
    key_quantizer = layer.key_quantizer
    value_quantizer = layer.value_quantizer
    assert isinstance(key_quantizer, TurboQuantizer)
    assert isinstance(value_quantizer, TurboQuantizer)
    q_weight = torch.randn(head_dim)
    k_weight = torch.randn(head_dim)
    static = {
        "q_norm_weight": _raw(tmp_path / "q_norm.raw", q_weight),
        "k_norm_weight": _raw(tmp_path / "k_norm.raw", k_weight),
        "k_signs_in": _raw(tmp_path / "k_si.raw", key_quantizer.rotation.signs_in),
        "k_signs_out": _raw(tmp_path / "k_so.raw", key_quantizer.rotation.signs_out),
        "v_signs_in": _raw(tmp_path / "v_si.raw", value_quantizer.rotation.signs_in),
        "v_signs_out": _raw(tmp_path / "v_so.raw", value_quantizer.rotation.signs_out),
        "codebook": _raw(tmp_path / "codebook.raw", key_quantizer.codebook),
    }
    cache_path = tmp_path / "cache.bin"
    device_layout = DeviceKVLayout(
        num_layers=2, num_kv_heads=kv_heads, head_dim=head_dim, max_tokens=5
    )
    active_layer = 1
    abi_id = "42" * 32
    cache_inode = None

    for step, rows in enumerate((3, 1, 1)):
        q = torch.randn(rows, query_heads, head_dim)
        k = torch.randn(rows, kv_heads, head_dim)
        v = torch.randn(rows, kv_heads, head_dim)
        angles = torch.randn(rows, head_dim // 2)
        cosine = torch.cat((angles.cos(), angles.cos()), dim=-1)
        sine = torch.cat((angles.sin(), angles.sin()), dim=-1)
        paths = {
            "q": _raw(tmp_path / f"q{step}.raw", q),
            "k": _raw(tmp_path / f"k{step}.raw", k),
            "v": _raw(tmp_path / f"v{step}.raw", v),
            "cos": _raw(tmp_path / f"cos{step}.raw", cosine),
            "sin": _raw(tmp_path / f"sin{step}.raw", sine),
            "cache": cache_path,
            "output": tmp_path / f"out{step}.raw",
        }
        expected = _python_attention_step(
            layer, q, k, v, q_weight, k_weight, cosine, sine, scaling, eps
        )
        completed = _invoke(
            cpu_runner,
            "attention",
            **paths,
            **static,
            rows=rows,
            num_query_heads=query_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            eps=eps,
            scale=scaling,
            num_layers=device_layout.num_layers,
            layer_index=active_layer,
            max_cache_tokens=device_layout.max_tokens,
            position_start=sum((3, 1, 1)[:step]),
            abi_id=abi_id,
        )
        assert f"past={sum((3, 1, 1)[:step])}" in completed.stdout
        assert "layout_copy_bytes=0" in completed.stdout
        assert f"file_bytes={device_layout.total_bytes}" in completed.stdout
        actual = torch.from_numpy(np.fromfile(paths["output"], dtype=np.float32).copy()).reshape_as(
            expected
        )
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
        if cache_inode is None:
            cache_inode = cache_path.stat().st_ino
        assert cache_path.stat().st_ino == cache_inode
        assert cache_path.stat().st_size == device_layout.total_bytes
        _assert_cache_bytes_match(cache_path, layer, device_layout, active_layer, abi_id)

    invalid = _invoke(
        cpu_runner,
        "attention",
        check=False,
        **paths,
        **static,
        rows=1,
        num_query_heads=query_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        eps=eps,
        scale=scaling,
        num_layers=device_layout.num_layers,
        layer_index=active_layer,
        max_cache_tokens=device_layout.max_tokens,
        position_start=0,
        abi_id=abi_id,
    )
    assert invalid.returncode == 1
    assert "does not match committed cache length" in invalid.stderr

    overflow = _invoke(
        cpu_runner,
        "attention",
        check=False,
        **paths,
        **static,
        rows=1,
        num_query_heads=query_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        eps=eps,
        scale=scaling,
        num_layers=device_layout.num_layers,
        layer_index=active_layer,
        max_cache_tokens=device_layout.max_tokens,
        position_start=5,
        abi_id=abi_id,
    )
    assert overflow.returncode == 1
    assert "capacity exceeded" in overflow.stderr

    wrong_abi = _invoke(
        cpu_runner,
        "attention",
        check=False,
        **paths,
        **static,
        rows=1,
        num_query_heads=query_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        eps=eps,
        scale=scaling,
        num_layers=device_layout.num_layers,
        layer_index=active_layer,
        max_cache_tokens=device_layout.max_tokens,
        position_start=5,
        abi_id="43" * 32,
    )
    assert wrong_abi.returncode == 1
    assert "metadata/ABI id does not match" in wrong_abi.stderr

    raw_cache = cache_path.read_bytes()
    descriptor = device_layout.to_manifest(layer_index=active_layer)
    descriptor["abi_id"] = abi_id
    state_offset = (
        device_layout.layer_state_offset + active_layer * 64
    )

    invalid_tokens = bytearray(raw_cache)
    struct.pack_into("<I", invalid_tokens, state_offset, device_layout.max_tokens + 1)
    invalid_tokens_path = tmp_path / "invalid_tokens.bin"
    invalid_tokens_path.write_bytes(invalid_tokens)
    with pytest.raises(ValueError, match="committed_tokens"):
        inspect_device_kv_cache(invalid_tokens_path, descriptor)

    invalid_generation = bytearray(raw_cache)
    header_generation = struct.unpack_from("<Q", raw_cache, 152)[0]
    struct.pack_into("<Q", invalid_generation, state_offset + 8, header_generation + 1)
    invalid_generation_path = tmp_path / "invalid_generation.bin"
    invalid_generation_path.write_bytes(invalid_generation)
    with pytest.raises(ValueError, match="generation"):
        inspect_device_kv_cache(invalid_generation_path, descriptor)

    truncated_path = tmp_path / "truncated_states.bin"
    truncated_path.write_bytes(raw_cache[: device_layout.layer_state_offset + 64])
    with pytest.raises(ValueError, match="truncated.*state"):
        inspect_device_kv_cache(truncated_path, descriptor)
