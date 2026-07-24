from __future__ import annotations

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
import torch.nn.functional as functional

from turboquant_qnn import build_quantizer, preset, reconstruction_metrics
from turboquant_qnn.quantizer import MixedPrecisionQuantizer, PackedQuantizedTensor, QJL
from turboquant_qnn.rotations import SignedHadamardRotation


class QuantizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        generator = torch.Generator(device="cpu").manual_seed(77)
        cls.vectors = functional.normalize(torch.randn(96, 128, generator=generator), dim=-1)

    def test_fp16_baseline(self) -> None:
        quantizer = build_quantizer(128, preset("fp16"))
        compressed = quantizer.quantize(self.vectors)
        reconstructed = quantizer.dequantize(compressed)
        self.assertEqual(compressed.payload_nbytes, self.vectors.numel() * 2)
        self.assertLess(reconstruction_metrics(self.vectors, reconstructed)["mse"], 1e-6)

    def test_fp16_baseline_clamps_finite_values_before_cast(self) -> None:
        values = torch.full((1, 128), 1e10, dtype=torch.float32)
        quantizer = build_quantizer(128, preset("fp16"))
        compressed = quantizer.quantize(values)
        reconstructed = quantizer.dequantize(compressed)
        self.assertTrue(torch.isfinite(reconstructed).all())
        self.assertTrue((reconstructed == torch.finfo(torch.float16).max).all())

    def test_tq4_lloyd_max_has_expected_payload_and_distortion(self) -> None:
        quantizer = build_quantizer(128, preset("tq4-lm"))
        compressed = quantizer.quantize(self.vectors)
        reconstructed = quantizer.dequantize(compressed)
        expected_bytes = self.vectors.shape[0] * (128 * 4 // 8 + 2)
        self.assertEqual(compressed.payload_nbytes, expected_bytes)
        self.assertLess(reconstruction_metrics(self.vectors, reconstructed)["mse"], 0.02)

    def test_tq4_lloyd_max_wht_uses_only_the_accelerator_rotation(self) -> None:
        config = preset("tq4-lm-wht")
        self.assertEqual(config.codebook, "lloyd-max")
        self.assertEqual(config.rotation, "wht")

        with patch(
            "turboquant_qnn.rotations.DenseRandomRotation",
            side_effect=AssertionError("dense rotation must not be constructed"),
        ):
            quantizer = build_quantizer(128, config)
        dense_quantizer = build_quantizer(128, preset("tq4-lm"))
        self.assertIsInstance(quantizer.rotation, SignedHadamardRotation)
        self.assertFalse(hasattr(quantizer.rotation, "matrix"))
        self.assertTrue(torch.equal(quantizer.codebook, dense_quantizer.codebook))
        self.assertLess(quantizer.static_nbytes, dense_quantizer.static_nbytes)

        compressed = quantizer.quantize(self.vectors)
        reconstructed = quantizer.dequantize(compressed)
        expected_bytes = self.vectors.shape[0] * (128 * 4 // 8 + 2)
        self.assertEqual(compressed.payload_nbytes, expected_bytes)
        self.assertLess(reconstruction_metrics(self.vectors, reconstructed)["mse"], 0.02)

    def test_tq4_uniform_wht_round_trip_is_finite(self) -> None:
        quantizer = build_quantizer(128, preset("tq4-uniform"))
        compressed = quantizer.quantize(self.vectors)
        reconstructed = quantizer.dequantize(compressed)
        self.assertTrue(torch.isfinite(reconstructed).all())
        self.assertLess(reconstruction_metrics(self.vectors, reconstructed)["mse"], 0.04)

    def test_mixed_precision_freezes_outlier_channels(self) -> None:
        quantizer = build_quantizer(128, preset("tq2-4"))
        self.assertIsInstance(quantizer, MixedPrecisionQuantizer)
        first = quantizer.quantize(self.vectors)
        outliers = quantizer.high_indices.clone()
        with self.assertRaisesRegex(RuntimeError, "layout is frozen"):
            quantizer.set_outlier_indices(torch.arange(32))
        second = quantizer.quantize(self.vectors.flip(0))
        reconstructed = quantizer.dequantize(first)
        self.assertTrue(torch.equal(outliers, quantizer.high_indices))
        self.assertEqual(first.payload_nbytes, second.payload_nbytes)
        self.assertLess(first.payload_nbytes, self.vectors.numel() * 2)
        self.assertTrue(torch.isfinite(reconstructed).all())

    def test_mixed_precision_default_scales_with_head_dimension(self) -> None:
        config = preset("tq2-4")
        self.assertIsNone(config.high_channels)
        self.assertEqual(config.resolve_high_channels(64), 16)
        self.assertEqual(config.effective_bits(64), 2.5)

        quantizer = build_quantizer(64, config)
        self.assertIsInstance(quantizer, MixedPrecisionQuantizer)
        self.assertEqual(quantizer.high_channels, 16)
        self.assertEqual(quantizer.config.high_channels, 16)
        offline_indices = torch.arange(16)
        quantizer.set_outlier_indices(offline_indices)
        values = functional.normalize(
            torch.randn(4, 64, generator=torch.Generator().manual_seed(78)), dim=-1
        )
        compressed = quantizer.quantize(values)
        self.assertTrue(torch.equal(quantizer.high_indices, offline_indices))
        self.assertEqual(compressed.payload_nbytes, values.shape[0] * 24)

    def test_mixed_precision_allows_explicit_high_channel_override(self) -> None:
        config = replace(preset("tq2-4"), high_channels=32)
        self.assertEqual(config.resolve_high_channels(64), 32)
        self.assertEqual(config.effective_bits(64), 3.0)

        quantizer = build_quantizer(64, config)
        self.assertIsInstance(quantizer, MixedPrecisionQuantizer)
        self.assertEqual(quantizer.high_channels, 32)

    def test_large_norm_is_clamped_before_fp16_storage(self) -> None:
        values = torch.full((2, 128), 10_000.0, dtype=torch.float32)
        quantizer = build_quantizer(128, preset("tq4-lm"))
        compressed = quantizer.quantize(values)
        self.assertIsInstance(compressed, PackedQuantizedTensor)
        self.assertTrue(torch.isfinite(compressed.norms).all())
        self.assertTrue((compressed.norms == torch.finfo(torch.float16).max).all())
        self.assertTrue(torch.isfinite(quantizer.dequantize(compressed)).all())

    def test_non_finite_values_are_rejected(self) -> None:
        values = self.vectors[:1].clone()
        values[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "only finite values"):
            build_quantizer(128, preset("tq4-lm")).quantize(values)

    def test_optional_qjl_is_bit_packed(self) -> None:
        quantizer = build_quantizer(128, preset("tq4-lm-qjl"))
        compressed = quantizer.quantize(self.vectors[:8])
        self.assertIsInstance(compressed, PackedQuantizedTensor)
        self.assertEqual(compressed.bits, 3)
        self.assertIsNotNone(compressed.packed_qjl_signs)
        self.assertIsNotNone(compressed.residual_norms)
        reconstructed = quantizer.dequantize(compressed)
        self.assertTrue(torch.isfinite(reconstructed).all())

    def test_qjl_projection_is_deterministic_orthogonal_and_correctly_scaled(self) -> None:
        dimension = 32
        qjl = QJL(dimension, seed=123)
        repeated = QJL(dimension, seed=123)
        identity = torch.eye(dimension)

        self.assertTrue(torch.equal(qjl.projection, repeated.projection))
        self.assertEqual(qjl.projection.dtype, torch.float32)
        self.assertEqual(qjl.projection.device.type, "cpu")
        self.assertTrue(qjl.projection.is_contiguous())
        self.assertTrue(
            torch.allclose(
                qjl.projection @ qjl.projection.T,
                identity,
                atol=2e-5,
                rtol=2e-5,
            )
        )
        zero = qjl.reconstruct(torch.ones(1, dimension, dtype=torch.bool), torch.zeros(1, 1))
        self.assertTrue(torch.equal(zero, torch.zeros_like(zero)))

        vectors = functional.normalize(
            torch.randn(8, dimension, generator=torch.Generator().manual_seed(124)),
            dim=-1,
        )
        reconstructed = qjl.reconstruct(qjl.signs(vectors), torch.ones(8, 1))
        expected_norm = torch.full((8,), math.sqrt(math.pi / 2.0))
        self.assertTrue(
            torch.allclose(
                torch.linalg.vector_norm(reconstructed, dim=-1),
                expected_norm,
                atol=2e-5,
                rtol=2e-5,
            )
        )


if __name__ == "__main__":
    unittest.main()
