from __future__ import annotations

import math
import unittest
from dataclasses import replace

import torch
import torch.nn.functional as functional

try:
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
except ImportError:
    HAS_TRANSFORMERS = False
else:
    from turboquant_qnn import MixedPrecisionQuantizer, preset, preset_names
    from turboquant_qnn.hf_cache import (
        KV_READ_CURRENT_PACKED,
        KV_READ_EXACT_CURRENT,
        KVCachePolicy,
        TurboQuantCache,
        TurboQuantCacheLayer,
        cache_policy,
        cache_policy_names,
    )

    HAS_TRANSFORMERS = True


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

        # Qwen3 decouples hidden_size / num_attention_heads from head_dim.  This
        # tiny random model exercises the target head_dim=128 path without a
        # checkpoint download while still running the real HF attention code.
        torch.manual_seed(17)
        qwen_config = Qwen3Config(
            vocab_size=97,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=128,
            max_position_embeddings=64,
        )
        qwen_config._attn_implementation = "eager"
        cls.qwen_config = qwen_config
        cls.qwen_model = Qwen3ForCausalLM(qwen_config).eval()
        cls.quality_tokens = torch.tensor(
            [[1, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67]],
            dtype=torch.long,
        )

    def _run_two_steps(self, mode: str):
        cache = TurboQuantCache(self.config, cache_policy(mode))
        with torch.inference_mode():
            first = self.model(input_ids=self.prompt, past_key_values=cache, use_cache=True)
            second = self.model(input_ids=self.next_token, past_key_values=cache, use_cache=True)
        return cache, first, second

    def _run_qwen_stream(self, mode: str):
        cache = TurboQuantCache(self.qwen_config, cache_policy(mode))
        logits = []
        with torch.inference_mode():
            for position in range(self.quality_tokens.shape[1] - 1):
                output = self.qwen_model(
                    input_ids=self.quality_tokens[:, position : position + 1],
                    past_key_values=cache,
                    use_cache=True,
                )
                logits.append(output.logits[:, -1, :])

        continuation_logits = torch.cat(logits, dim=0)
        targets = self.quality_tokens[:, 1:].reshape(-1)
        nll = functional.cross_entropy(continuation_logits, targets).item()
        return cache, continuation_logits, nll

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
        self.assertEqual(tq_cache.max_batch_size, 2)
        tq_cache.batch_select_indices(torch.tensor([1]))
        self.assertEqual(tq_cache.batch_size, 1)

    def test_large_norm_stays_finite_at_fp16_attention_boundary(self) -> None:
        layer = TurboQuantCacheLayer(head_dim=128, config=preset("tq4-lm"), layer_idx=0)
        states = torch.zeros(1, 1, 1, 128, dtype=torch.float16)
        states[..., 0] = torch.finfo(torch.float16).max

        keys, values = layer.update(states, states)

        self.assertEqual(keys.dtype, torch.float16)
        self.assertEqual(values.dtype, torch.float16)
        self.assertTrue(torch.isfinite(keys).all())
        self.assertTrue(torch.isfinite(values).all())

    def test_update_returns_exact_current_chunk_but_stores_it_compressed(self) -> None:
        layer = TurboQuantCacheLayer(head_dim=16, config=preset("tq4-lm"), layer_idx=0)
        generator = torch.Generator().manual_seed(23)
        first = torch.randn(1, 2, 3, 16, generator=generator)
        returned_keys, returned_values = layer.update(first, first)
        stored_keys, stored_values = layer.materialize()

        self.assertTrue(torch.equal(returned_keys, first))
        self.assertTrue(torch.equal(returned_values, first))
        self.assertFalse(torch.equal(stored_keys, first))
        self.assertFalse(torch.equal(stored_values, first))

        current = torch.randn(1, 2, 2, 16, generator=generator)
        returned_keys, returned_values = layer.update(current, current)
        self.assertTrue(torch.equal(returned_keys[..., -2:, :], current))
        self.assertTrue(torch.equal(returned_values[..., -2:, :], current))

    def test_current_packed_returns_the_materialized_cache_including_the_new_chunk(
        self,
    ) -> None:
        """TQ4 current_packed must hand back exactly what materialize() holds."""

        policy = cache_policy("tq4-lm", kv_read_contract=KV_READ_CURRENT_PACKED)
        self.assertEqual(policy.kv_read_contract, "current_packed")
        layer = TurboQuantCacheLayer(head_dim=16, config=policy, layer_idx=0)
        generator = torch.Generator().manual_seed(23)

        first = torch.randn(1, 2, 3, 16, generator=generator)
        returned_keys, returned_values = layer.update(first, first)
        stored_keys, stored_values = layer.materialize()
        # The current chunk is the dequantized packed payload, not the input.
        self.assertTrue(torch.equal(returned_keys, stored_keys))
        self.assertTrue(torch.equal(returned_values, stored_values))
        self.assertFalse(torch.equal(returned_keys, first))
        self.assertEqual(returned_keys.shape, first.shape)

        current = torch.randn(1, 2, 2, 16, generator=generator)
        returned_keys, returned_values = layer.update(current, current)
        stored_keys, stored_values = layer.materialize()
        # Cache length still matches what the pre-update causal mask assumed.
        self.assertEqual(returned_keys.shape[-2], 5)
        self.assertTrue(torch.equal(returned_keys, stored_keys))
        self.assertTrue(torch.equal(returned_values, stored_values))
        self.assertFalse(torch.equal(returned_keys[..., -2:, :], current))

    def test_the_two_kv_read_contracts_differ_only_in_the_current_chunk(self) -> None:
        """Past positions must be identical; only the current block changes."""

        generator = torch.Generator().manual_seed(5)
        first = torch.randn(1, 2, 4, 16, generator=generator)
        current = torch.randn(1, 2, 3, 16, generator=generator)

        def run(contract: str):
            layer = TurboQuantCacheLayer(
                head_dim=16,
                config=cache_policy("tq4-lm", kv_read_contract=contract),
                layer_idx=0,
            )
            layer.update(first, first)
            return layer.update(current, current)

        packed_keys, packed_values = run(KV_READ_CURRENT_PACKED)
        exact_keys, exact_values = run(KV_READ_EXACT_CURRENT)

        self.assertEqual(packed_keys.shape, exact_keys.shape)
        self.assertTrue(torch.equal(packed_keys[..., :4, :], exact_keys[..., :4, :]))
        self.assertTrue(torch.equal(packed_values[..., :4, :], exact_values[..., :4, :]))
        self.assertTrue(torch.equal(exact_keys[..., 4:, :], current))
        self.assertFalse(torch.equal(packed_keys[..., 4:, :], current))

    def test_current_packed_rejects_exact_token_retention(self) -> None:
        """An exact bucket would silently return part of the current chunk raw."""

        packed = cache_policy("tq4-lm", kv_read_contract=KV_READ_CURRENT_PACKED)
        for field in (
            "key_sink_tokens",
            "value_sink_tokens",
            "key_recent_tokens",
            "value_recent_tokens",
        ):
            with self.assertRaisesRegex(ValueError, "exact token retention"):
                replace(packed, **{field: 4})
        mixed = KVCachePolicy(
            key_quantization=preset("tq2-4"),
            value_quantization=preset("tq2-4"),
            kv_read_contract=KV_READ_CURRENT_PACKED,
        )
        for field in ("key_calibration_tokens", "value_calibration_tokens"):
            with self.assertRaisesRegex(ValueError, "exact token retention"):
                replace(mixed, **{field: 8})
        # The same retention stays legal under exact_current, which is where it
        # is meaningful.
        self.assertEqual(
            replace(cache_policy("tq4-lm"), key_recent_tokens=4).key_recent_tokens, 4
        )
        with self.assertRaisesRegex(ValueError, "unsupported KV read contract"):
            replace(packed, kv_read_contract="packed_current")

    def test_storage_summary_records_the_kv_read_contract(self) -> None:
        config = Qwen3Config(
            hidden_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=1,
            head_dim=16,
            intermediate_size=64,
            vocab_size=64,
        )
        for contract in (KV_READ_CURRENT_PACKED, KV_READ_EXACT_CURRENT):
            summary = TurboQuantCache(
                config, cache_policy("tq4-lm", kv_read_contract=contract)
            ).storage_summary()
            self.assertEqual(summary["kv_read_contract"], contract)
        # Library default is unchanged so existing callers keep their behaviour.
        self.assertEqual(cache_policy("tq4-lm").kv_read_contract, KV_READ_EXACT_CURRENT)

    def test_kv_read_contract_preserves_cache_length_crop_and_reorder(self) -> None:
        """Contract choice must not disturb the cache's structural operations."""

        config = Qwen3Config(
            hidden_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=2,
            head_dim=16,
            intermediate_size=64,
            vocab_size=64,
        )
        generator = torch.Generator().manual_seed(11)
        for contract in (KV_READ_CURRENT_PACKED, KV_READ_EXACT_CURRENT):
            cache = TurboQuantCache(
                config, cache_policy("tq4-lm", kv_read_contract=contract)
            )
            for rows in (4, 3, 2):
                states = torch.randn(2, 2, rows, 16, generator=generator)
                for layer in range(2):
                    keys, _values = cache.update(states, states, layer)
                self.assertEqual(keys.shape[-2], cache.get_seq_length())
            self.assertEqual(cache.get_seq_length(), 9, contract)

            cache.crop(5)
            self.assertEqual(cache.get_seq_length(), 5, contract)

            cache.batch_repeat_interleave(2)
            self.assertEqual(cache.layers[0].materialize()[0].shape[0], 4, contract)
            cache.batch_select_indices(torch.tensor([0, 2]))
            self.assertEqual(cache.layers[0].materialize()[0].shape[0], 2, contract)
            self.assertEqual(cache.get_seq_length(), 5, contract)

    def test_update_rejects_device_or_dtype_changes_after_initialization(self) -> None:
        layer = TurboQuantCacheLayer(head_dim=16, config=preset("tq4-lm"), layer_idx=0)
        states = torch.randn(1, 2, 2, 16)
        layer.update(states, states)

        with self.assertRaisesRegex(ValueError, "dtype changed"):
            layer.update(states.to(torch.float16), states.to(torch.float16))
        if torch.cuda.is_available():
            with self.assertRaisesRegex(ValueError, "device changed"):
                layer.update(states.cuda(), states.cuda())

    def test_update_requires_matching_key_value_device_and_dtype(self) -> None:
        layer = TurboQuantCacheLayer(head_dim=16, config=preset("tq4-lm"), layer_idx=0)
        states = torch.randn(1, 2, 2, 16)

        with self.assertRaisesRegex(ValueError, "same dtype"):
            layer.update(states, states.to(torch.float16))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_attention_boundary_keeps_reference_payload_on_cpu(self) -> None:
        device = torch.device("cuda:0")
        layer = TurboQuantCacheLayer(head_dim=16, config=preset("tq4-lm"), layer_idx=0)
        first = torch.randn(1, 2, 3, 16, device=device, dtype=torch.float16)

        returned_keys, returned_values = layer.update(first, first)
        stored_keys, stored_values = layer.materialize()

        self.assertEqual(returned_keys.device, device)
        self.assertEqual(returned_values.device, device)
        self.assertEqual(stored_keys.device, device)
        self.assertEqual(stored_values.device, device)
        self.assertEqual(stored_keys.dtype, torch.float16)
        self.assertTrue(torch.equal(returned_keys, first))
        payload = layer._key_stream.compressed_chunks[0]
        self.assertEqual(payload.packed_indices.device.type, "cpu")
        self.assertEqual(payload.norms.device.type, "cpu")

        current = torch.randn(1, 2, 1, 16, device=device, dtype=torch.float16)
        returned_keys, returned_values = layer.update(current, current)
        self.assertEqual(returned_keys.device, device)
        self.assertTrue(torch.equal(returned_keys[..., -1:, :], current))
        self.assertTrue(torch.equal(returned_values[..., -1:, :], current))

        layer.reset()
        empty_keys, empty_values = layer.materialize()
        self.assertEqual(empty_keys.device, device)
        self.assertEqual(empty_values.device, device)
        self.assertEqual(empty_keys.shape, (1, 2, 0, 16))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_tiny_qwen_attention_runs_with_cuda_model_and_cpu_cache(self) -> None:
        device = torch.device("cuda:0")
        torch.manual_seed(43)
        model = Qwen3ForCausalLM(self.qwen_config).eval().to(device=device, dtype=torch.bfloat16)
        tokens = self.quality_tokens[:, :9].to(device)
        cache = TurboQuantCache(self.qwen_config, preset("tq4-lm"))

        with torch.inference_mode():
            first = model(input_ids=tokens[:, :8], past_key_values=cache, use_cache=True)
            second = model(input_ids=tokens[:, 8:], past_key_values=cache, use_cache=True)

        self.assertEqual(first.logits.device, device)
        self.assertEqual(second.logits.device, device)
        self.assertTrue(torch.isfinite(second.logits).all())
        self.assertEqual(cache.get_seq_length(), 9)
        self.assertEqual(
            cache.layers[0]._key_stream.compressed_chunks[0].packed_indices.device.type,
            "cpu",
        )

    def test_asymmetric_policy_preserves_key_sink_and_exact_recent_tail(self) -> None:
        policy = KVCachePolicy(
            key_quantization=preset("tq4-lm"),
            value_quantization=preset("tq4-lm"),
            key_sink_tokens=1,
            key_recent_tokens=2,
            value_recent_tokens=2,
        )
        layer = TurboQuantCacheLayer(head_dim=16, config=policy, layer_idx=0)
        generator = torch.Generator().manual_seed(29)
        first = torch.randn(1, 2, 4, 16, generator=generator)
        keys, values = layer.update(first, first)
        self.assertTrue(torch.equal(keys, first))
        self.assertTrue(torch.equal(values, first))
        keys, values = layer.materialize()

        # K keeps token 0 plus the last two positions exact; V keeps only the
        # last two.  The middle payload is actually compressed in both paths.
        expected_key = first.to(torch.float16).to(torch.float32)
        self.assertTrue(torch.equal(keys[..., 0, :], expected_key[..., 0, :]))
        self.assertTrue(torch.equal(keys[..., -2:, :], expected_key[..., -2:, :]))
        self.assertTrue(torch.equal(values[..., -2:, :], expected_key[..., -2:, :]))
        self.assertFalse(torch.equal(values[..., 0, :], expected_key[..., 0, :]))
        self.assertGreater(layer.exact_payload_nbytes, 0)

        second = torch.randn(1, 2, 2, 16, generator=generator)
        layer.update(second, second)
        self.assertEqual(layer.get_seq_length(), 6)
        layer.crop(5)
        self.assertEqual(layer.get_seq_length(), 5)
        layer.reorder_cache(torch.tensor([0, 0]))
        self.assertEqual(layer.batch_size, 2)

    def test_named_cache_modes_use_objective_aware_qjl_policy(self) -> None:
        self.assertEqual(cache_policy_names(), preset_names())
        for name in preset_names():
            with self.subTest(name=name):
                policy = cache_policy(name)
                self.assertEqual(policy.key_quantization, preset(name))
                expected_value = preset("tq4-lm") if name == "tq4-lm-qjl" else preset(name)
                self.assertEqual(policy.value_quantization, expected_value)

    def test_named_qjl_policy_packs_qjl_for_keys_and_full_mse_for_values(self) -> None:
        policy = cache_policy("tq4-lm-qjl")
        layer = TurboQuantCacheLayer(head_dim=128, config=policy, layer_idx=0)
        cache = TurboQuantCache(self.qwen_config, policy)

        self.assertEqual(layer.key_quantizer.mse_bits, 3)
        self.assertIsNotNone(layer.key_quantizer.qjl)
        self.assertEqual(layer.value_quantizer.mse_bits, 4)
        self.assertIsNone(layer.value_quantizer.qjl)
        summary = cache.storage_summary()
        self.assertEqual(summary["scheme"], "asymmetric")
        self.assertTrue(summary["key_qjl"])
        self.assertFalse(summary["value_qjl"])
        self.assertEqual(summary["qjl_projection"], "orthogonal")

        states = torch.randn(1, 1, 1, 128, generator=torch.Generator().manual_seed(31))
        layer.append(states, states)
        key_payload = layer._key_stream.compressed_chunks[0]
        value_payload = layer._value_stream.compressed_chunks[0]

        self.assertEqual(key_payload.payload_nbytes, 68)
        self.assertIsNotNone(key_payload.packed_qjl_signs)
        self.assertIsNotNone(key_payload.residual_norms)
        self.assertEqual(value_payload.payload_nbytes, 66)
        self.assertIsNone(value_payload.packed_qjl_signs)
        self.assertIsNone(value_payload.residual_norms)

    def test_explicit_symmetric_qjl_policy_remains_available(self) -> None:
        policy = KVCachePolicy.symmetric(preset("tq4-lm-qjl"))
        layer = TurboQuantCacheLayer(head_dim=128, config=policy, layer_idx=0)

        self.assertIsNotNone(layer.key_quantizer.qjl)
        self.assertIsNotNone(layer.value_quantizer.qjl)

    def test_direct_qjl_config_uses_the_objective_aware_default(self) -> None:
        layer = TurboQuantCacheLayer(
            head_dim=128,
            config=preset("tq4-lm-qjl"),
            layer_idx=0,
        )

        self.assertIsNotNone(layer.key_quantizer.qjl)
        self.assertIsNone(layer.value_quantizer.qjl)
        self.assertEqual(layer.value_quantizer.mse_bits, 4)

    def test_mixed_key_calibration_is_independent_of_input_chunking(self) -> None:
        policy = KVCachePolicy(
            key_quantization=replace(
                preset("tq2-4"), low_bits=4, high_bits=8
            ),
            value_quantization=preset("tq4-lm"),
            key_sink_tokens=1,
            key_calibration_tokens=128,
        )
        generator = torch.Generator().manual_seed(37)
        states = torch.randn(1, 2, 130, 128, generator=generator)
        whole = TurboQuantCacheLayer(head_dim=128, config=policy, layer_idx=0)
        streamed = TurboQuantCacheLayer(head_dim=128, config=policy, layer_idx=0)

        whole.update(states, states)
        for position in range(states.shape[-2]):
            streamed.update(
                states[..., position : position + 1, :],
                states[..., position : position + 1, :],
            )

        self.assertIsInstance(whole.key_quantizer, MixedPrecisionQuantizer)
        self.assertIsInstance(streamed.key_quantizer, MixedPrecisionQuantizer)
        self.assertTrue(
            torch.equal(
                whole.key_quantizer.high_indices,
                streamed.key_quantizer.high_indices,
            )
        )
        whole_keys, _ = whole.materialize()
        streamed_keys, _ = streamed.materialize()
        self.assertTrue(torch.allclose(whole_keys, streamed_keys, atol=1e-6, rtol=0.0))
        self.assertEqual(whole.payload_nbytes, streamed.payload_nbytes)

    def test_policy_rejects_negative_retention(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            KVCachePolicy(
                key_quantization=preset("tq4-lm"),
                value_quantization=preset("tq4-lm"),
                key_sink_tokens=-1,
            )

    def test_all_compressed_presets_run_qwen_attention_integration(self) -> None:
        fp16_cache, fp16_logits, fp16_nll = self._run_qwen_stream("fp16")
        self.assertEqual(fp16_cache.head_dim, 128)
        self.assertEqual(fp16_cache.get_seq_length(), self.quality_tokens.shape[1] - 1)

        for mode in preset_names():
            if mode == "fp16":
                continue
            with self.subTest(mode=mode):
                cache, logits, nll = self._run_qwen_stream(mode)
                logit_rmse = torch.mean((logits - fp16_logits).square()).sqrt().item()
                relative_perplexity_delta = abs(math.exp(nll - fp16_nll) - 1.0)

                self.assertEqual(cache.head_dim, 128)
                self.assertTrue(torch.isfinite(logits).all())
                self.assertLess(cache.payload_nbytes, fp16_cache.payload_nbytes)
                self.assertLess(logit_rmse, 0.08)
                self.assertLess(relative_perplexity_delta, 0.06)


if __name__ == "__main__":
    unittest.main()
