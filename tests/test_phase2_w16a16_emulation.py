from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from turboquant_qnn.runtime.w16a16_emulation import (
    A16_QMAX,
    W16_QMAX,
    W16_QMIN,
    AffineEncoding,
    LinearGraphEncoding,
    LinearSpec,
    W16A16Controller,
    W16A16EmulatedLinear,
    a16_quantize_dequantize,
    round_half_away_from_zero,
    w16_quantize_dequantize,
    w16_row_scales,
    weight_scale_sha256,
)


def _encoding(
    *,
    key: str,
    shape: str,
    rows: int,
    input_scale: float,
    input_offset: int,
    output_scale: float,
    output_offset: int,
) -> LinearGraphEncoding:
    return LinearGraphEncoding(
        key=key,
        shape=shape,
        input=AffineEncoding(
            scale=input_scale,
            offset=input_offset,
            dimensions=(rows, 2),
        ),
        output=AffineEncoding(
            scale=output_scale,
            offset=output_offset,
            dimensions=(rows, 2),
        ),
    )


def _tiny_spec() -> LinearSpec:
    return LinearSpec(
        weight_key="layers/000/q_proj",
        module_path="model.layers.0.self_attn.q_proj",
        op="q_proj",
        weight_descriptor={"shape": [2, 2]},
        scale_sha256="0" * 64,
        graphs={
            "prefill": _encoding(
                key="prefill/layers/000/q_proj",
                shape="prefill",
                rows=2,
                input_scale=1.0,
                input_offset=-1,
                output_scale=1.0,
                output_offset=-1,
            ),
            "decode": _encoding(
                key="decode/layers/000/q_proj",
                shape="decode",
                rows=1,
                input_scale=1.0e-6,
                input_offset=0,
                output_scale=1.0e-7,
                output_offset=0,
            ),
        },
    )


def test_round_half_away_from_zero_matches_cpp_ties() -> None:
    values = torch.tensor(
        [-2.5, -1.5, -0.5, -0.49, 0.0, 0.49, 0.5, 1.5, 2.5],
        dtype=torch.float32,
    )

    actual = round_half_away_from_zero(values)

    torch.testing.assert_close(
        actual,
        torch.tensor(
            [-3.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
            dtype=torch.float32,
        ),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="NaN or Inf"):
        round_half_away_from_zero(torch.tensor([float("nan")]))


def test_a16_transport_uses_half_up_ties_and_counts_strict_clamps() -> None:
    encoding = AffineEncoding(scale=1.0, offset=0, dimensions=(1, 9))
    values = torch.tensor(
        [
            -1.0,
            0.0,
            0.49,
            0.5,
            1.5,
            A16_QMAX - 0.5,
            float(A16_QMAX),
            A16_QMAX + 0.5,
            70_000.0,
        ],
        dtype=torch.float32,
    )

    restored, low, high = a16_quantize_dequantize(values, encoding)

    torch.testing.assert_close(
        restored,
        torch.tensor(
            [0, 0, 0, 1, 2, A16_QMAX, A16_QMAX, A16_QMAX, A16_QMAX],
            dtype=torch.float32,
        ),
        rtol=0,
        atol=0,
    )
    assert low == 1
    assert high == 2

    zero_encoding = AffineEncoding(scale=0.25, offset=-4, dimensions=(1, 1))
    zero, low, high = a16_quantize_dequantize(
        torch.zeros(1, dtype=torch.float32), zero_encoding
    )
    torch.testing.assert_close(zero, torch.zeros_like(zero), rtol=0, atol=0)
    assert (low, high) == (0, 0)


def test_w16_row_scale_zero_fallback_and_signed_range_clamp() -> None:
    weight = torch.tensor([[-4.0, 2.0], [0.0, 0.0]], dtype=torch.float32)

    scales = w16_row_scales(weight)
    restored, actual_scales = w16_quantize_dequantize(weight)

    torch.testing.assert_close(
        scales,
        torch.tensor([4.0 / W16_QMAX, 1.0], dtype=torch.float32),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(actual_scales, scales, rtol=0, atol=0)
    torch.testing.assert_close(restored[1], torch.zeros(2), rtol=0, atol=0)
    assert torch.max(torch.abs(restored[0] - weight[0])) <= scales[0] / 2

    out_of_range = torch.tensor(
        [[-40_000.0, -32_768.4, -32_767.5, 32_638.5, 32_639.4, 40_000.0]],
        dtype=torch.float32,
    )
    clamped, _ = w16_quantize_dequantize(
        out_of_range, torch.ones(1, dtype=torch.float32)
    )
    torch.testing.assert_close(
        clamped,
        torch.tensor(
            [
                [
                    float(W16_QMIN),
                    float(W16_QMIN),
                    float(W16_QMIN),
                    float(W16_QMAX),
                    float(W16_QMAX),
                    float(W16_QMAX),
                ]
            ],
            dtype=torch.float32,
        ),
        rtol=0,
        atol=0,
    )


def test_weight_scale_hash_is_deterministic_little_endian_float64() -> None:
    scales = np.array([0.125, 1.0 / 3.0, 7.5], dtype=np.float32)
    expected = hashlib.sha256(scales.astype("<f8").tobytes()).hexdigest()

    assert weight_scale_sha256(scales) == expected
    assert weight_scale_sha256(torch.from_numpy(scales.copy())) == expected
    assert (
        weight_scale_sha256(np.array([0.125, 1.0 / 3.0, 7.51], dtype=np.float32))
        != expected
    )


def test_emulated_linear_requires_explicit_shape_and_records_each_graph() -> None:
    controller = W16A16Controller()
    linear = W16A16EmulatedLinear(
        torch.eye(2, dtype=torch.float32), _tiny_spec(), controller
    )

    with pytest.raises(RuntimeError, match="outside a graph-shape context"):
        linear(torch.tensor([[1.0, -1.0]], dtype=torch.float32))

    prefill_input = torch.tensor(
        [[[-1.0, 1.0], [0.0, 0.0]]], dtype=torch.float32
    )
    with controller.graph_shape("prefill"):
        prefill_output = linear(prefill_input)
        with pytest.raises(RuntimeError, match="cannot be nested"):
            with controller.graph_shape("decode"):
                pass
    torch.testing.assert_close(prefill_output, prefill_input, rtol=0, atol=0)
    assert controller.active_shape is None

    with controller.graph_shape("decode"):
        decode_output = linear(torch.tensor([[-1.0, 1.0]], dtype=torch.float32))
    torch.testing.assert_close(
        decode_output,
        torch.tensor([[0.0, A16_QMAX * 1.0e-7]], dtype=torch.float32),
        rtol=0,
        atol=1.0e-9,
    )

    assert controller.stats() == {
        "by_graph": {
            "decode/layers/000/q_proj": {
                "calls": 1,
                "rows": 1,
                "input_low": 1,
                "input_high": 1,
                "output_low": 0,
                "output_high": 1,
            },
            "prefill/layers/000/q_proj": {
                "calls": 1,
                "rows": 2,
                "input_low": 0,
                "input_high": 0,
                "output_low": 0,
                "output_high": 0,
            },
        },
        "totals": {
            "calls": 2,
            "rows": 3,
            "input_low": 1,
            "input_high": 1,
            "output_low": 0,
            "output_high": 1,
        },
    }

    controller.reset_stats()
    assert controller.stats() == {
        "by_graph": {},
        "totals": {
            "calls": 0,
            "rows": 0,
            "input_low": 0,
            "input_high": 0,
            "output_low": 0,
            "output_high": 0,
        },
    }


def test_emulated_linear_rejects_rows_for_the_wrong_selected_graph() -> None:
    controller = W16A16Controller()
    linear = W16A16EmulatedLinear(
        torch.eye(2, dtype=torch.float32), _tiny_spec(), controller
    )

    with controller.graph_shape("prefill"):
        with pytest.raises(ValueError, match="input dimensions differ"):
            linear(torch.tensor([[1.0, -1.0]], dtype=torch.float32))

    assert controller.active_shape is None
    assert controller.stats()["by_graph"] == {}
