from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.phase2_device_layer import _validate_output_metrics, _verify_device_log
from turboquant_qnn.config import preset
from turboquant_qnn.hf_cache import TurboQuantCacheLayer
from turboquant_qnn.phase2 import _dlc_builder
from turboquant_qnn.phase2.attention import turboquant_attention
from turboquant_qnn.quantizer import PackedQuantizedTensor, TurboQuantizer


ROOT = Path(__file__).resolve().parents[1]


def test_device_log_verifier_requires_every_htp_and_cache_transition():
    manifest = {
        "steps": [
            {"name": "prefill", "rows": 16},
            {"name": "decode_000", "rows": 1},
            {"name": "decode_001", "rows": 1},
        ]
    }
    lines = []
    past = 0
    for step in manifest["steps"]:
        lines.extend(
            f"HTP_LINEAR {step['name']}_{tag}"
            for tag in ("q", "k", "v", "o", "gate", "up", "down")
        )
        rows = step["rows"]
        lines.append(
            f"CPU_TQ_ATTENTION rows={rows} past={past} cache={past + rows} milliseconds=0.5"
        )
        past += rows
    lines.extend(("qnn-net-run build version: v2.48", "DEVICE_LAYER_OK"))

    result = _verify_device_log(manifest, "\n".join(lines))
    assert result["htp_linear_calls"] == 21
    assert [step["past"] for step in result["cpu_attention_steps"]] == [0, 16, 17]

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
    )
    assert len(captured["lines"]) == 3
    for actual, expected in zip(captured["samples"], calibration, strict=True):
        np.testing.assert_array_equal(actual, expected)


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
            str(ROOT / "device" / "phase2_cpu_layer.cpp"),
            "-o",
            str(output),
        ],
        check=True,
    )
    return output


def _raw(path: Path, values: torch.Tensor) -> Path:
    values.detach().to(torch.float32).contiguous().numpy().tofile(path)
    return path


def _invoke(binary: Path, command: str, **arguments) -> subprocess.CompletedProcess:
    argv = [str(binary), command]
    for name, value in arguments.items():
        argv.extend(("--" + name.replace("_", "-"), str(value)))
    return subprocess.run(argv, check=True, text=True, capture_output=True)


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


def _assert_cache_bytes_match(cache_path: Path, layer: TurboQuantCacheLayer):
    raw = cache_path.read_bytes()
    magic, version, heads, head_dim, sequence = struct.unpack_from("<8sIIII", raw)
    assert magic == b"TQKV4W1\0"
    assert version == 1
    assert (heads, head_dim, sequence) == (layer.num_heads, layer.head_dim, layer.get_seq_length())
    width = head_dim // 2
    vectors = heads * sequence
    offset = struct.calcsize("<8sIIII")
    key_norms = np.frombuffer(raw, dtype=np.uint16, count=vectors, offset=offset).reshape(sequence, heads)
    offset += vectors * 2
    key_indices = np.frombuffer(raw, dtype=np.uint8, count=vectors * width, offset=offset).reshape(
        sequence, heads, width
    )
    offset += vectors * width
    value_norms = np.frombuffer(raw, dtype=np.uint16, count=vectors, offset=offset).reshape(
        sequence, heads
    )
    offset += vectors * 2
    value_indices = np.frombuffer(
        raw, dtype=np.uint8, count=vectors * width, offset=offset
    ).reshape(sequence, heads, width)
    offset += vectors * width
    assert offset == len(raw)

    key_chunks = layer._key_stream.compressed_chunks
    value_chunks = layer._value_stream.compressed_chunks
    assert all(isinstance(chunk, PackedQuantizedTensor) for chunk in key_chunks + value_chunks)
    expected_key_norms = _concatenated_payload(key_chunks, "norms").view(np.uint16).squeeze(0)
    expected_value_norms = _concatenated_payload(value_chunks, "norms").view(np.uint16).squeeze(0)
    np.testing.assert_array_equal(key_norms, expected_key_norms)
    np.testing.assert_array_equal(value_norms, expected_value_norms)
    np.testing.assert_array_equal(
        key_indices, _concatenated_payload(key_chunks, "packed_indices").squeeze(0)
    )
    np.testing.assert_array_equal(
        value_indices, _concatenated_payload(value_chunks, "packed_indices").squeeze(0)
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
        )
        assert f"past={sum((3, 1, 1)[:step])}" in completed.stdout
        actual = torch.from_numpy(np.fromfile(paths["output"], dtype=np.float32).copy()).reshape_as(
            expected
        )
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
        _assert_cache_bytes_match(cache_path, layer)
