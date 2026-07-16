from __future__ import annotations

import unittest

import torch

try:
    from transformers import LlamaConfig, LlamaForCausalLM

    from turboquant_qnn import preset
    from turboquant_qnn.hf_cache import TurboQuantCache

    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not installed")
class HuggingFaceCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(5)
        config = LlamaConfig(
            vocab_size=97,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=64,
        )
        config._attn_implementation = "eager"
        cls.config = config
        cls.model = LlamaForCausalLM(config).eval()
        cls.prompt = torch.tensor([[1, 7, 11, 13, 17]], dtype=torch.long)
        cls.next_token = torch.tensor([[19]], dtype=torch.long)

    def _run_two_steps(self, mode: str):
        cache = TurboQuantCache(self.config, preset(mode))
        with torch.inference_mode():
            first = self.model(input_ids=self.prompt, past_key_values=cache, use_cache=True)
            second = self.model(input_ids=self.next_token, past_key_values=cache, use_cache=True)
        return cache, first, second

    def test_fp16_cache_runs_through_real_llama_attention(self) -> None:
        cache, first, second = self._run_two_steps("fp16")
        with torch.inference_mode():
            native_first = self.model(input_ids=self.prompt, use_cache=True)
            native_second = self.model(
                input_ids=self.next_token,
                past_key_values=native_first.past_key_values,
                use_cache=True,
            )
        self.assertEqual(cache.get_seq_length(), 6)
        self.assertEqual(first.logits.shape, (1, 5, 97))
        self.assertEqual(second.logits.shape, (1, 1, 97))
        self.assertTrue(torch.isfinite(second.logits).all())
        self.assertTrue(torch.allclose(first.logits, native_first.logits, atol=2e-4, rtol=2e-4))
        self.assertTrue(torch.allclose(second.logits, native_second.logits, atol=2e-4, rtol=2e-4))

    def test_tq4_cache_is_packed_and_supports_cache_operations(self) -> None:
        tq_cache, _, second = self._run_two_steps("tq4-lm")
        fp16_cache, _, _ = self._run_two_steps("fp16")
        self.assertLess(tq_cache.payload_nbytes, fp16_cache.payload_nbytes)
        self.assertTrue(torch.isfinite(second.logits).all())

        tq_cache.crop(4)
        self.assertEqual(tq_cache.get_seq_length(), 4)
        tq_cache.reorder_cache(torch.tensor([0, 0]))
        self.assertEqual(tq_cache.batch_size, 2)
        tq_cache.batch_select_indices(torch.tensor([1]))
        self.assertEqual(tq_cache.batch_size, 1)


if __name__ == "__main__":
    unittest.main()
