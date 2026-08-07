from __future__ import annotations

import math
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

try:
    import transformers  # noqa: F401
except ImportError:
    HAS_TRANSFORMERS = False
else:
    import torch
    import torch.nn.functional as functional

    from scripts.evaluate_hf import (
        DEFAULT_MODEL,
        add_fp16_deltas,
        evaluate,
        evaluation_segments,
        evaluation_source_sha256,
        load_evaluation_text,
        model_load_kwargs,
        parse_args,
        resolve_device,
        resolve_dtype,
        summed_cross_entropy,
    )
    from turboquant_qnn.hf_cache import KV_READ_CURRENT_PACKED, KV_READ_EXACT_CURRENT

    HAS_TRANSFORMERS = True


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not installed")
class HuggingFaceEvaluationScriptTest(unittest.TestCase):
    def test_qwen3_8b_is_the_default_quality_model(self) -> None:
        with patch.object(sys, "argv", ["evaluate_hf.py"]):
            args = parse_args()

        self.assertEqual(DEFAULT_MODEL, "Qwen/Qwen3-8B")
        self.assertEqual(args.model, DEFAULT_MODEL)
        self.assertEqual(args.device, "auto")
        self.assertEqual(args.dtype, "auto")
        self.assertEqual(args.prefill_tokens, 0)
        self.assertFalse(args.score_decode_only)

    def test_public_evaluator_defaults_to_the_current_packed_contract(self) -> None:
        """Phase-1's baseline condition must not depend on the caller remembering."""

        with patch.object(sys, "argv", ["evaluate_hf.py"]):
            args = parse_args()
        self.assertEqual(args.kv_read_contract, KV_READ_CURRENT_PACKED)
        self.assertEqual(args.kv_read_contract, "current_packed")

        for contract in (KV_READ_CURRENT_PACKED, KV_READ_EXACT_CURRENT):
            with patch.object(
                sys, "argv", ["evaluate_hf.py", "--kv-read-contract", contract]
            ):
                self.assertEqual(parse_args().kv_read_contract, contract)

        with patch.object(
            sys, "argv", ["evaluate_hf.py", "--kv-read-contract", "packed_current"]
        ):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_evaluate_threads_the_contract_into_the_cache_and_records_it(self) -> None:
        """The reported label must come from the cache, not from the argument."""

        from transformers import Qwen3Config, Qwen3ForCausalLM

        config = Qwen3Config(
            hidden_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=1,
            head_dim=16,
            intermediate_size=64,
            vocab_size=64,
            max_position_embeddings=32,
        )
        torch.manual_seed(3)
        model = Qwen3ForCausalLM(config).eval()
        tokens = torch.randint(0, config.vocab_size, (1, 9))

        seen: list[str] = []
        for contract in (KV_READ_CURRENT_PACKED, KV_READ_EXACT_CURRENT):
            result = evaluate(
                model, tokens, "tq4-lm", chunk_size=4, kv_read_contract=contract
            )
            self.assertEqual(result["kv_read_contract"], contract)
            self.assertTrue(math.isfinite(float(result["perplexity"])))
            seen.append(float(result["perplexity"]))
        # The two contracts must actually produce different numbers, otherwise
        # the plumbing is not reaching the cache.
        self.assertNotEqual(seen[0], seen[1])

        with self.assertRaisesRegex(ValueError, "unsupported KV read contract"):
            evaluate(model, tokens, "fp16", chunk_size=4, kv_read_contract="nope")

    def test_fp16_delta_baseline_uses_the_same_contract_as_the_modes(self) -> None:
        """A mismatched baseline would divide by a number from another experiment."""

        import ast
        import inspect

        import scripts.evaluate_hf as evaluate_hf

        source = inspect.getsource(evaluate_hf.main)
        calls = [
            node
            for node in ast.walk(ast.parse(source.lstrip()))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "evaluate"
        ]
        self.assertEqual(len(calls), 2)
        for call in calls:
            passed = [ast.unparse(argument) for argument in call.args]
            self.assertIn("args.kv_read_contract", passed, ast.unparse(call))

    def test_prefill_then_single_token_decode_schedule(self) -> None:
        self.assertEqual(
            evaluation_segments(
                target_tokens=7,
                chunk_size=1,
                prefill_tokens=3,
                score_decode_only=True,
            ),
            (
                (0, 3, False),
                (3, 4, True),
                (4, 5, True),
                (5, 6, True),
                (6, 7, True),
            ),
        )

    def test_deployment_decode_probe_schedule_matches_reported_contract(self) -> None:
        segments = evaluation_segments(
            target_tokens=255,
            chunk_size=1,
            prefill_tokens=128,
            score_decode_only=True,
        )

        self.assertEqual(len(segments), 128)
        self.assertEqual(segments[0], (0, 128, False))
        self.assertEqual(segments[1], (128, 129, True))
        self.assertEqual(segments[-1], (254, 255, True))
        self.assertEqual(sum(stop - start for start, stop, _ in segments), 255)
        self.assertEqual(
            sum(stop - start for start, stop, score in segments if score),
            127,
        )

    def test_prefill_targets_are_scored_without_decode_only_selection(self) -> None:
        segments = evaluation_segments(
            target_tokens=255,
            chunk_size=1,
            prefill_tokens=128,
            score_decode_only=False,
        )

        self.assertTrue(segments[0][2])
        self.assertEqual(
            sum(stop - start for start, stop, score in segments if score),
            255,
        )

    def test_decode_only_scoring_requires_a_prefill(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires prefill-tokens"):
            evaluation_segments(
                target_tokens=7,
                chunk_size=1,
                score_decode_only=True,
            )

    def test_evaluation_source_fingerprint_is_stable_sha256(self) -> None:
        first = evaluation_source_sha256()
        second = evaluation_source_sha256()

        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)
        int(first, 16)

    def test_auto_device_prefers_cuda_and_canonicalizes_its_index(self) -> None:
        with (
            patch("scripts.evaluate_hf.torch.cuda.is_available", return_value=True),
            patch("scripts.evaluate_hf.torch.cuda.current_device", return_value=0),
        ):
            device = resolve_device("auto")

        self.assertEqual(device, torch.device("cuda:0"))

    def test_auto_device_falls_back_to_cpu(self) -> None:
        with patch("scripts.evaluate_hf.torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), torch.device("cpu"))

    def test_explicit_unavailable_cuda_fails_before_model_loading(self) -> None:
        with (
            patch("scripts.evaluate_hf.torch.cuda.is_available", return_value=False),
            self.assertRaisesRegex(RuntimeError, "CUDA was requested"),
        ):
            resolve_device("cuda")

    def test_cuda_loading_streams_checkpoint_directly_to_the_gpu(self) -> None:
        with patch("scripts.evaluate_hf.importlib.util.find_spec", return_value=object()):
            kwargs = model_load_kwargs(torch.device("cuda:0"), torch.bfloat16)

        self.assertEqual(kwargs["dtype"], torch.bfloat16)
        self.assertEqual(kwargs["device_map"], {"": "cuda:0"})
        self.assertTrue(kwargs["low_cpu_mem_usage"])

    def test_bfloat16_cuda_capability_is_checked(self) -> None:
        with (
            patch("scripts.evaluate_hf.torch.cuda.get_device_capability", return_value=(7, 5)),
            self.assertRaisesRegex(RuntimeError, "does not support"),
        ):
            resolve_dtype("bfloat16", torch.device("cuda:0"))

    def test_checkpoint_auto_bfloat16_cuda_capability_is_checked(self) -> None:
        with (
            patch("scripts.evaluate_hf.torch.cuda.get_device_capability", return_value=(7, 5)),
            self.assertRaisesRegex(RuntimeError, "checkpoint auto dtype"),
        ):
            resolve_dtype("auto", torch.device("cuda:1"), torch.bfloat16)

    def test_adds_signed_absolute_and_relative_fp16_deltas(self) -> None:
        results = [
            {"mode": "fp16", "perplexity": 10.0},
            {"mode": "tq4-lm", "perplexity": 10.5},
        ]
        add_fp16_deltas(results, fp16_perplexity=10.0)

        self.assertEqual(results[0]["perplexity_delta_vs_fp16"], 0.0)
        self.assertAlmostEqual(results[1]["perplexity_delta_vs_fp16"], 0.5)
        self.assertAlmostEqual(results[1]["relative_perplexity_delta_vs_fp16"], 0.05)

    def test_wikitext_loader_uses_default_config_and_filters_empty_rows(self) -> None:
        calls = []

        class FakeDataset:
            column_names = ["text"]

            def __getitem__(self, rows: slice):
                if not isinstance(rows, slice):
                    raise AssertionError(f"expected a row slice, got: {rows!r}")
                return {"text": ["", "first", "  ", "second"][rows]}

        fake_datasets = ModuleType("datasets")

        def fake_load_dataset(name: str, config: str, split: str, revision: str | None):
            calls.append((name, config, split, revision))
            return FakeDataset()

        fake_datasets.load_dataset = fake_load_dataset
        args = SimpleNamespace(
            text_file=None,
            dataset="wikitext",
            dataset_config=None,
            dataset_revision=None,
            dataset_split="test",
            dataset_text_column="text",
            dataset_max_rows=4,
        )

        with patch.dict(sys.modules, {"datasets": fake_datasets}):
            text = load_evaluation_text(args)

        self.assertEqual(
            calls,
            [("Salesforce/wikitext", "wikitext-2-raw-v1", "test", None)],
        )
        self.assertEqual(text, "first\n\nsecond")

    def test_rejects_non_finite_perplexity_instead_of_failing_open(self) -> None:
        results = [{"mode": "tq4-lm", "perplexity": math.nan}]
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            add_fp16_deltas(results, fp16_perplexity=10.0)

    def test_language_model_loss_is_accumulated_from_fp32_logits(self) -> None:
        logits = torch.tensor(
            [[[8.25, -3.5, 1.125], [-2.0, 4.75, 0.5]]], dtype=torch.bfloat16
        )
        targets = torch.tensor([[0, 2]])
        measured = summed_cross_entropy(logits, targets)
        expected = functional.cross_entropy(
            logits.float().reshape(-1, 3), targets.reshape(-1), reduction="sum"
        )
        bf16_loss = functional.cross_entropy(
            logits.reshape(-1, 3), targets.reshape(-1), reduction="sum"
        )

        self.assertEqual(measured.dtype, torch.float32)
        self.assertEqual(measured.item(), expected.item())
        self.assertNotEqual(measured.item(), float(bf16_loss))


if __name__ == "__main__":
    unittest.main()
