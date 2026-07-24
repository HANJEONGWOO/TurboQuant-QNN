from __future__ import annotations

import hashlib
import json
import math
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "benchmarks" / "qwen3-8b-wikitext2.json"
HISTORICAL_REPORT_PATH = ROOT / "benchmarks" / "qwen3-0.6b-wikitext2.json"
DIAGNOSTICS_PATH = ROOT / "benchmarks" / "qwen3-0.6b-kv-diagnostics.json"
SMOKE_PATH = ROOT / "benchmarks" / "qwen3-8b-cuda-smoke.json"
DECODE_REPORT_PATHS = {
    "Qwen/Qwen3-4B": ROOT / "benchmarks" / "qwen3-4b-wikitext2-decode.json",
    "Qwen/Qwen3-1.7B": ROOT / "benchmarks" / "qwen3-1.7b-wikitext2-decode.json",
}
EXPECTED_DECODE_MODELS = {
    "Qwen/Qwen3-4B": {
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "parameters": 4022468096,
        "layers": 36,
        "query_heads": 32,
    },
    "Qwen/Qwen3-1.7B": {
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "parameters": 1720574976,
        "layers": 28,
        "query_heads": 16,
    },
}
FINGERPRINTED_SOURCES = (
    ROOT / "scripts" / "evaluate_hf.py",
    ROOT / "src" / "turboquant_qnn" / "codebooks.py",
    ROOT / "src" / "turboquant_qnn" / "config.py",
    ROOT / "src" / "turboquant_qnn" / "hf_cache.py",
    ROOT / "src" / "turboquant_qnn" / "metrics.py",
    ROOT / "src" / "turboquant_qnn" / "packing.py",
    ROOT / "src" / "turboquant_qnn" / "quantizer.py",
    ROOT / "src" / "turboquant_qnn" / "rotations.py",
)


def current_source_sha256() -> str:
    digest = hashlib.sha256()
    for path in FINGERPRINTED_SOURCES:
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


class BenchmarkReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        cls.historical_report = json.loads(
            HISTORICAL_REPORT_PATH.read_text(encoding="utf-8")
        )
        cls.diagnostics = json.loads(DIAGNOSTICS_PATH.read_text(encoding="utf-8"))
        cls.smoke = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
        cls.decode_reports = {
            model_id: json.loads(path.read_text(encoding="utf-8"))
            for model_id, path in DECODE_REPORT_PATHS.items()
        }

    def test_historical_report_keeps_its_original_provenance(self) -> None:
        # This artifact predates the Qwen3-8B/CUDA evaluator.  Its recorded
        # source hash must remain immutable rather than being relabeled as a
        # measurement from the current implementation.
        provenance = self.historical_report["provenance"]
        self.assertEqual(provenance["model_id"], "Qwen/Qwen3-0.6B")
        self.assertEqual(
            provenance["source_sha256"],
            "7d4208dfd67365a113d3fd1bfaa5bc83ff5abe4bcca563f79e41aacee89eabe4",
        )

    def test_qwen3_8b_cuda_smoke_is_loader_only_not_a_quality_gate(self) -> None:
        self.assertEqual(self.smoke["status"], "smoke-only")
        self.assertFalse(self.smoke["quality_approved"])
        self.assertEqual(self.smoke["provenance"]["model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(self.smoke["provenance"]["model_parameter_count"], 8190735360)
        self.assertEqual(len(self.smoke["provenance"]["source_sha256"]), 64)

        results = {result["mode"]: result for result in self.smoke["results"]}
        self.assertLess(results["tq4-lm"]["kv_payload_bytes"], results["fp16"]["kv_payload_bytes"])
        self.assertLess(results["tq4-lm"]["cuda_peak_reserved_bytes"], 24 * 2**30)
        self.assertAlmostEqual(
            results["tq4-lm"]["payload_reduction_vs_fp16"],
            1.0 - results["tq4-lm"]["kv_payload_bytes"] / results["fp16"]["kv_payload_bytes"],
        )

    def test_qwen3_8b_quality_report_is_primary_and_current(self) -> None:
        provenance = self.report["provenance"]
        self.assertEqual(self.report["schema_version"], 4)
        self.assertEqual(provenance["model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(provenance["model_parameter_count"], 8190735360)
        self.assertEqual(provenance["model_dtype"], "bfloat16")
        self.assertEqual(provenance["loss_dtype"], "float32")
        self.assertEqual(provenance["attention_implementation"], "sdpa")
        self.assertEqual(provenance["source_sha256"], current_source_sha256())
        self.assertEqual(self.report["evaluation"]["input_tokens"], 1024)
        self.assertEqual(self.report["evaluation"]["chunk_size"], 128)
        self.assertEqual(provenance["attention_device"], "cuda:0")
        self.assertLess(
            max(result["cuda_peak_reserved_bytes"] for result in self.report["results"]),
            24 * 2**30,
        )

    def test_report_has_finite_consistent_results_for_every_required_mode(self) -> None:
        results = {result["mode"]: result for result in self.report["results"]}
        evaluation = self.report["evaluation"]
        declared = set(evaluation["required_phase1_modes"])
        declared.update(evaluation["diagnostic_modes"])
        declared.update(evaluation["candidate_modes"])
        self.assertEqual(set(results), declared)
        self.assertNotIn("quality_modes", evaluation)

        fp16_perplexity = results["fp16"]["perplexity"]
        fp16_payload = results["fp16"]["kv_payload_bytes"]
        for result in results.values():
            perplexity = result["perplexity"]
            self.assertTrue(math.isfinite(perplexity))
            self.assertGreater(perplexity, 0.0)
            self.assertAlmostEqual(
                result["perplexity_delta_vs_fp16"], perplexity - fp16_perplexity
            )
            self.assertAlmostEqual(
                result["relative_perplexity_delta_vs_fp16"],
                perplexity / fp16_perplexity - 1.0,
            )
            self.assertAlmostEqual(
                result["payload_reduction_vs_fp16"],
                1.0 - result["kv_payload_bytes"] / fp16_payload,
            )

    def test_wht_lloyd_max_candidate_is_measured_but_not_in_phase1_gate(self) -> None:
        results = {result["mode"]: result for result in self.report["results"]}
        candidate = results["tq4-lm-wht"]
        dense = results["tq4-lm"]
        uniform = results["tq4-uniform"]

        self.assertEqual(self.report["evaluation"]["candidate_modes"], ["tq4-lm-wht"])
        self.assertNotIn("tq4-lm-wht", self.report["phase1_reference_gate"]["modes"])
        self.assertLess(candidate["relative_perplexity_delta_vs_fp16"], 0.1)
        self.assertLess(candidate["perplexity"], uniform["perplexity"])
        self.assertEqual(candidate["kv_payload_bytes"], dense["kv_payload_bytes"])
        self.assertEqual(candidate["kv_payload_bytes"], uniform["kv_payload_bytes"])
        self.assertEqual(candidate["kv_static_bytes"], uniform["kv_static_bytes"])
        self.assertLess(candidate["kv_static_bytes"], dense["kv_static_bytes"])

    def test_phase1_reference_gate_records_the_observed_results(self) -> None:
        results = {result["mode"]: result for result in self.report["results"]}
        gate = self.report["phase1_reference_gate"]
        failed_modes = {
            mode
            for mode in gate["modes"]
            if results[mode]["relative_perplexity_delta_vs_fp16"]
            > gate["max_relative_perplexity_delta"]
        }
        self.assertEqual(failed_modes, set(gate["failed_modes"]))
        self.assertEqual(gate["passed"], not failed_modes)
        self.assertTrue(self.report["phase1_reference_gate"]["passed"])
        self.assertNotIn("quality_gate", self.report)

    def test_deployment_decode_probe_provenance_and_contract(self) -> None:
        for model_id, report in self.decode_reports.items():
            with self.subTest(model_id=model_id):
                expected = EXPECTED_DECODE_MODELS[model_id]
                provenance = report["provenance"]
                model_config = provenance["model_config"]
                evaluation = report["evaluation"]

                self.assertEqual(report["schema_version"], 4)
                self.assertEqual(report["status"], "observational-decode-probe")
                self.assertFalse(report["quality_approved"])
                self.assertEqual(provenance["model_id"], model_id)
                self.assertEqual(provenance["model_revision"], expected["revision"])
                self.assertEqual(
                    provenance["model_parameter_count"], expected["parameters"]
                )
                self.assertEqual(provenance["source_sha256"], current_source_sha256())
                self.assertEqual(model_config["num_hidden_layers"], expected["layers"])
                self.assertEqual(
                    model_config["num_attention_heads"], expected["query_heads"]
                )
                self.assertEqual(model_config["num_key_value_heads"], 8)
                self.assertEqual(model_config["head_dim"], 128)
                self.assertFalse(model_config["use_sliding_window"])

                self.assertEqual(
                    evaluation["measurement_kind"],
                    "prefill_then_single_token_teacher_forced_decode",
                )
                self.assertEqual(evaluation["input_tokens"], 256)
                self.assertEqual(evaluation["processed_tokens"], 255)
                self.assertEqual(evaluation["prefill_tokens"], 128)
                self.assertEqual(evaluation["evaluated_tokens"], 127)
                self.assertEqual(evaluation["decode_steps"], 127)
                self.assertEqual(evaluation["evaluation_steps"], 128)
                self.assertEqual(evaluation["chunk_size"], 1)
                self.assertTrue(evaluation["score_decode_only"])
                self.assertTrue(evaluation["teacher_forced"])

    def test_deployment_decode_probe_packed_layout_and_result_arithmetic(self) -> None:
        bytes_per_vector = {
            "fp16": 256,
            "tq4-lm": 66,
            "tq4-lm-wht": 66,
            "tq4-uniform": 66,
            "tq2-4": 44,
            "tq3-lm": 50,
            # K uses 3-bit LM + 1-bit QJL (68 B); V uses 4-bit LM (66 B).
            # ``vectors`` counts K and V equally, so one logical vector averages 67 B.
            "tq4-lm-qjl": 67,
        }
        for model_id, report in self.decode_reports.items():
            with self.subTest(model_id=model_id):
                evaluation = report["evaluation"]
                results = {result["mode"]: result for result in report["results"]}
                declared_modes = set(evaluation["required_phase1_modes"])
                declared_modes.update(evaluation["diagnostic_modes"])
                declared_modes.update(evaluation["candidate_modes"])
                self.assertEqual(set(results), declared_modes)

                fp16_perplexity = results["fp16"]["perplexity"]
                fp16_payload = results["fp16"]["kv_payload_bytes"]
                vectors = (
                    EXPECTED_DECODE_MODELS[model_id]["layers"]
                    * 2
                    * 8
                    * evaluation["processed_tokens"]
                )
                for mode, result in results.items():
                    self.assertEqual(result["tokens"], 127)
                    self.assertEqual(result["processed_tokens"], 255)
                    self.assertEqual(result["prefill_tokens"], 128)
                    self.assertEqual(result["evaluation_steps"], 128)
                    self.assertEqual(result["chunk_size"], 1)
                    self.assertTrue(result["score_decode_only"])
                    self.assertTrue(math.isfinite(result["perplexity"]))
                    self.assertGreater(result["perplexity"], 0.0)
                    self.assertGreater(result["seconds"], 0.0)
                    self.assertAlmostEqual(
                        result["tokens_per_second"],
                        result["tokens"] / result["seconds"],
                    )
                    self.assertEqual(result["kv_exact_payload_bytes"], 0)
                    self.assertEqual(
                        result["kv_payload_bytes"], vectors * bytes_per_vector[mode]
                    )
                    self.assertAlmostEqual(
                        result["perplexity_delta_vs_fp16"],
                        result["perplexity"] - fp16_perplexity,
                    )
                    self.assertAlmostEqual(
                        result["relative_perplexity_delta_vs_fp16"],
                        result["perplexity"] / fp16_perplexity - 1.0,
                    )
                    self.assertAlmostEqual(
                        result["payload_reduction_vs_fp16"],
                        1.0 - result["kv_payload_bytes"] / fp16_payload,
                    )
                    self.assertLess(result["cuda_peak_reserved_bytes"], 24 * 2**30)

                self.assertEqual(results["tq2-4"]["key_effective_index_bits"], 2.5)
                self.assertEqual(results["tq2-4"]["value_effective_index_bits"], 2.5)
                self.assertNotIn("phase1_reference_gate", report)
                self.assertNotIn("quality_gate", report)

    def test_historical_diagnostics_record_the_0_6b_root_causes(self) -> None:
        conclusions = self.diagnostics["conclusions"]
        self.assertFalse(conclusions["real_kv_distribution_mismatch"])
        self.assertFalse(conclusions["uniform_clip_saturation_is_primary_cause"])
        self.assertTrue(conclusions["key_channel_outliers"])
        self.assertFalse(conclusions["value_channel_outliers"])
        self.assertTrue(conclusions["immediate_current_chunk_quantization_is_primary_cause"])
        self.assertFalse(conclusions["symmetric_key_value_policy_is_appropriate"])

        contract = self.diagnostics["evaluation_contract_256_tokens"]["chunk128_perplexity"]
        self.assertLess(contract["tq4_exact_current"], contract["tq4_immediate_current_quantization"])
        self.assertLess(contract["tq2_4_exact_current"], contract["tq2_4_immediate_current_quantization"])

    def test_historical_artifacts_only_report_reference_modes(self) -> None:
        self.assertNotIn("quality_gate", self.historical_report)
        self.assertNotIn("quality_modes", self.historical_report["evaluation"])
        self.assertNotIn("accepted_policies_1024_tokens", self.diagnostics)
        self.assertEqual(
            set(self.diagnostics["cross_model_check"]["perplexity"]),
            {"fp16", "tq4-lm"},
        )


if __name__ == "__main__":
    unittest.main()
