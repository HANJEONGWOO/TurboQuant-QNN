from __future__ import annotations

import unittest

import torch
import torch.nn.functional as functional

from turboquant_qnn import build_quantizer, preset, reconstruction_metrics
from turboquant_qnn.quantizer import MixedPrecisionQuantizer, PackedQuantizedTensor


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

    def test_tq4_lloyd_max_has_expected_payload_and_distortion(self) -> None:
        quantizer = build_quantizer(128, preset("tq4-lm"))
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
        second = quantizer.quantize(self.vectors.flip(0))
        reconstructed = quantizer.dequantize(first)
        self.assertTrue(torch.equal(outliers, quantizer.high_indices))
        self.assertEqual(first.payload_nbytes, second.payload_nbytes)
        self.assertLess(first.payload_nbytes, self.vectors.numel() * 2)
        self.assertTrue(torch.isfinite(reconstructed).all())

    def test_optional_qjl_is_bit_packed(self) -> None:
        quantizer = build_quantizer(128, preset("tq4-lm-qjl"))
        compressed = quantizer.quantize(self.vectors[:8])
        self.assertIsInstance(compressed, PackedQuantizedTensor)
        self.assertEqual(compressed.bits, 3)
        self.assertIsNotNone(compressed.packed_qjl_signs)
        self.assertIsNotNone(compressed.residual_norms)
        reconstructed = quantizer.dequantize(compressed)
        self.assertTrue(torch.isfinite(reconstructed).all())


if __name__ == "__main__":
    unittest.main()

