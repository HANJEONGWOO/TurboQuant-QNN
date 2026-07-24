from __future__ import annotations

import unittest

import torch

from turboquant_qnn import build_quantizer, preset, preset_names
from turboquant_qnn.quantizer import PackedQuantizedTensor


class QjlControlTest(unittest.TestCase):
    def test_tq3_lm_is_a_matched_mse_only_control(self) -> None:
        self.assertIn("tq3-lm", preset_names())
        control_config = preset("tq3-lm")
        qjl_config = preset("tq4-lm-qjl")
        self.assertFalse(control_config.qjl)
        self.assertTrue(qjl_config.qjl)
        self.assertEqual(control_config.bits, qjl_config.bits - 1)
        self.assertEqual(control_config.codebook, qjl_config.codebook)
        self.assertEqual(control_config.rotation, qjl_config.rotation)

        values = torch.randn(4, 128, generator=torch.Generator().manual_seed(11))
        control = build_quantizer(128, control_config).quantize(values)
        qjl = build_quantizer(128, qjl_config).quantize(values)
        self.assertIsInstance(control, PackedQuantizedTensor)
        self.assertIsInstance(qjl, PackedQuantizedTensor)
        self.assertEqual(control.bits, qjl.bits)
        self.assertTrue(torch.equal(control.packed_indices, qjl.packed_indices))
        self.assertTrue(torch.equal(control.norms, qjl.norms))
        self.assertIsNone(control.packed_qjl_signs)
        self.assertIsNotNone(qjl.packed_qjl_signs)
        self.assertLess(control.payload_nbytes, qjl.payload_nbytes)

        control_error = torch.mean(
            (values - build_quantizer(128, control_config).dequantize(control)).square()
        )
        qjl_error = torch.mean(
            (values - build_quantizer(128, qjl_config).dequantize(qjl)).square()
        )
        self.assertLess(qjl_error.item(), control_error.item())


try:
    from transformers import LlamaConfig
except ImportError:
    HAS_TRANSFORMERS = False
else:
    from turboquant_qnn.hf_cache import TurboQuantCache

    HAS_TRANSFORMERS = True


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not installed")
class CacheArchitectureLimitTest(unittest.TestCase):
    def _config(self):
        return LlamaConfig(
            vocab_size=97,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )

    def test_rejects_explicit_sliding_layer(self) -> None:
        config = self._config()
        config.layer_types = ["full_attention", "sliding_attention"]
        with self.assertRaisesRegex(ValueError, "sliding_attention"):
            TurboQuantCache(config, preset("fp16"))

    def test_rejects_implicit_sliding_window(self) -> None:
        config = self._config()
        config.layer_types = []
        config.sliding_window = 8
        with self.assertRaisesRegex(ValueError, "sliding-window or chunked attention"):
            TurboQuantCache(config, preset("fp16"))

    def test_rejects_chunked_attention(self) -> None:
        config = self._config()
        config.attention_chunk_size = 8
        with self.assertRaisesRegex(ValueError, "sliding-window or chunked attention"):
            TurboQuantCache(config, preset("fp16"))

    def test_accepts_explicit_full_attention_layers(self) -> None:
        config = self._config()
        config.layer_types = ["full_attention", "full_attention"]
        cache = TurboQuantCache(config, preset("fp16"))
        self.assertEqual(cache.is_sliding, [False, False])

    def test_accepts_explicitly_disabled_sliding_window(self) -> None:
        config = self._config()
        config.layer_types = ["full_attention", "full_attention"]
        config.sliding_window = 8
        config.use_sliding_window = False
        cache = TurboQuantCache(config, preset("fp16"))
        self.assertEqual(cache.is_sliding, [False, False])


if __name__ == "__main__":
    unittest.main()
