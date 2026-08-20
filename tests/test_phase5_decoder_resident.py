from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import scripts.runtime.full_model as phase2
import scripts.validation.compare_decoder as phase5_compare


ROOT = Path(__file__).resolve().parents[1]


def test_phase5_workspace_abi_is_versioned_and_single_allocation() -> None:
    header = (ROOT / "device/tq_decoder_resident_api.h").read_text()
    assert "TQ_DECODER_RESIDENT_API_VERSION UINT32_C(1)" in header
    assert "TQ_DECODER_WORKSPACE_DESCRIPTOR_V1_BYTES UINT32_C(1192)" in header
    assert "uint8_t* allocation_base" in header
    assert "TqDecoderResidentTensor hidden_a" in header
    assert "TqDecoderResidentTensor hidden_b" in header
    assert "TqDecoderResidentTensor logits" in header
    assert "host_intermediate_copies" in header
    assert "cpu_elementwise_fallbacks" in header


def test_phase5_model_contains_all_repeated_decoder_glue_ops() -> None:
    model = (ROOT / "device/tq_htp_decoder_resident_model.cpp").read_text()
    op = (ROOT / "device/tq_decoder_resident_op.cpp").read_text()
    assert "constexpr uint32_t kGraphCount = 8" in model
    for name in (
        "TqDecoderRmsNorm",
        "TqDecoderHeadNormRope",
        "TqDecoderCastF16F32",
        "TqDecoderCastF32F16",
        "TqDecoderResidualRmsNorm",
        "TqDecoderSiluMultiply",
        "TqDecoderResidual",
    ):
        assert name in model
        assert name in op


def test_phase5_runner_keeps_hidden_resident_and_orders_teardown() -> None:
    source = (ROOT / "device/runtime/turboquant_full_model.cpp").read_text()
    assert 'std::string decoder_backend = "cpu"' in source
    assert "StepResult run_step_resident(" in source
    resident = source[source.index("StepResult run_step_resident(") :]
    ordered = (
        "tq_decoder_resident_htp_attention_norm",
        "runtime->execute_resident(layer_graphs.q",
        "tq_decoder_resident_htp_qkv_postprocess",
        "tq_kv_append_htp(&append)",
        "tq_decode_attention_htp(&attention)",
        "tq_decoder_resident_htp_context_to_fp16",
        "runtime->execute_resident(layer_graphs.o",
        "tq_decoder_resident_htp_attention_residual_norm",
        "runtime->execute_resident(layer_graphs.gate",
        "runtime->execute_resident(layer_graphs.up",
        "tq_decoder_resident_htp_silu_multiply",
        "runtime->execute_resident(layer_graphs.down",
        "tq_decoder_resident_htp_mlp_residual",
    )
    positions = [resident.index(item) for item in ordered]
    assert positions == sorted(positions)
    decoder_guard = source.index("HtpDecoderResidentGuard decoder_resident_guard")
    binding_guard = source.index(
        "ResidentLinearBindingGuard resident_linear_binding_guard", decoder_guard
    )
    prepare = source.index(
        'if (options_.kv_append_backend == "htp")', binding_guard
    )
    assert decoder_guard < binding_guard < prepare
    assert "resident_region_handles_" in source
    assert "invocation_mem_registrations=0" in source


def test_phase5_output_tags_preserve_cpu_default_and_isolate_htp() -> None:
    assert phase2._attention_output_tag("fp16") == "fp16"
    assert phase2._attention_output_tag(
        "fp16",
        attention_backend="htp",
        kv_store="rpcmem",
        kv_append_backend="htp",
        decoder_backend="htp",
    ) == "fp16.htp_attention.htp_decoder"
    with pytest.raises(ValueError, match="requires HTP append"):
        phase2._attention_output_tag(
            "fp16", attention_backend="htp", decoder_backend="htp"
        )


def _summary(backend: str) -> str:
    if backend == "cpu":
        return (
            "DECODER_BACKEND_SUMMARY backend=cpu sessions_created=0 "
            "workspaces_created=0 graph_executes=0 linear_graph_executes=0 "
            "persistent_mem_registrations=0 linear_mem_registrations=0 "
            "invocation_mem_registrations=0 host_hidden_loads=0 "
            "host_hidden_load_bytes=0 host_intermediate_copies=0 "
            "cpu_elementwise_fallbacks=0 rejected_calls=0 "
            "hidden_allocation=host host_fallback=0 pid=17"
        )
    return "\n".join(
        (
            "PHASE5_DECODER_STEP step=chunk_000 rows=128 duration_ns=1 "
            "linear_graph_executes=253 decoder_glue_graph_executes=289 "
            "hidden_host_roundtrips=0 cpu_elementwise_fallbacks=0 pid=17",
            "DECODER_BACKEND_SUMMARY backend=htp sessions_created=1 "
            "workspaces_created=1 graph_executes=289 linear_graph_executes=253 "
            "persistent_mem_registrations=166 linear_mem_registrations=101 "
            "invocation_mem_registrations=0 host_hidden_loads=1 "
            "host_hidden_load_bytes=1310720 host_intermediate_copies=0 "
            "cpu_elementwise_fallbacks=0 rejected_calls=0 "
            "hidden_allocation=rpcmem host_fallback=0 pid=17",
        )
    )


@pytest.mark.parametrize("backend", ["cpu", "htp"])
def test_phase5_summary_parser_is_fail_closed(backend: str) -> None:
    manifest = {
        "model": {"num_hidden_layers": 36},
        "evaluation": {"execution_profile": "chunk_ppl_128"},
    }
    parsed = phase2._parse_decoder_backend_summary(
        _summary(backend),
        expected_backend=backend,
        execution={"kv_commits": 36, "htp_calls": 253},
        manifest=manifest,
    )
    assert parsed["backend"] == backend
    with pytest.raises(RuntimeError):
        phase2._parse_decoder_backend_summary(
            _summary(backend).replace("rejected_calls=0", "rejected_calls=1"),
            expected_backend=backend,
            execution={"kv_commits": 36, "htp_calls": 253},
            manifest=manifest,
        )


def test_phase5_comparator_requires_expected_decoder_counters() -> None:
    cpu = {
        "decoder_backend": {
            "backend": "cpu",
            **{key: 0 for key in (
                "sessions_created", "workspaces_created", "graph_executes",
                "linear_graph_executes", "persistent_mem_registrations",
                "linear_mem_registrations", "invocation_mem_registrations",
                "host_hidden_loads", "host_hidden_load_bytes",
                "host_intermediate_copies", "cpu_elementwise_fallbacks",
                "rejected_calls",
            )},
            "hidden_allocation": "host",
        }
    }
    phase5_compare._validate_decoder(cpu, "cpu", 36, 128, 2560)
    cpu["decoder_backend"]["host_intermediate_copies"] = 1
    with pytest.raises(ValueError, match="not zero"):
        phase5_compare._validate_decoder(cpu, "cpu", 36, 128, 2560)


def test_phase5_authoritative_receipt_preserves_split_verdict() -> None:
    receipt = json.loads(
        (ROOT / "benchmarks/qwen3-4b-phase5-resident-decoder.json").read_text()
    )
    assert receipt["status"] == "SUBSTANTIALLY_DONE"
    assert receipt["acceptance_scope"]["ppl_eligible"] is False
    assert receipt["results"]["fp16"]["status"] == "PASS"
    assert receipt["results"]["tq4_lm_wht"]["status"] == "FAIL"
    assert receipt["full_ppl"]["fp16"] == {
        "cpu_decoder_ppl": 9.96340900354186,
        "htp_decoder_ppl": 9.95981956814709,
        "relative_htp_vs_cpu_percent": -0.03602617732,
        "verdict": "PASS",
    }
    assert receipt["full_ppl"]["tq4_lm_wht"] == {
        "cpu_decoder_ppl": 11.906368834833234,
        "htp_decoder_ppl": 11.001205053580117,
        "relative_htp_vs_cpu_percent": -7.602349581217,
        "htp_tq4_vs_htp_fp16_percent": 10.455866979393,
        "verdict": "QUALITY_PASS_PARITY_NOT_PROVEN",
        "interpretation": (
            "The lower PPL is a real end-to-end quality result, but it does not "
            "repair the failed same-policy tensor-parity canary or prove that the "
            "numerical drift is generally beneficial."
        ),
    }
    assert receipt["expected_candidate_counters"] == {
        "linear_graph_executes": 253,
        "decoder_glue_graph_executes": 289,
        "kv_append_calls": 36,
        "kv_append_graph_executes": 576,
        "attention_calls": 36,
        "attention_graph_executes": 36,
        "decoder_sessions": 1,
        "decoder_workspaces": 1,
        "host_hidden_loads": 1,
        "host_hidden_load_bytes": 1310720,
        "host_intermediate_copies": 0,
        "invocation_mem_registrations": 0,
        "cpu_elementwise_fallbacks": 0,
        "host_fallback": False,
    }
    for evidence in (
        "fp16_comparison",
        "tq4_comparison",
        "fp16_cpu_decoder_ppl",
        "fp16_htp_decoder_ppl",
        "tq4_cpu_decoder_ppl",
        "tq4_htp_decoder_ppl",
    ):
        item = receipt["evidence"][evidence]
        path = ROOT / item["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]


def test_phase5_ppl_receipts_use_one_decoder_isolation_protocol() -> None:
    receipts = {}
    for policy in ("fp16", "tq4"):
        for decoder in ("cpu", "htp"):
            path = ROOT / (
                f"benchmarks/qwen3-4b-phase5-{policy}-{decoder}-decoder-ppl.json"
            )
            receipts[(policy, decoder)] = json.loads(path.read_text())
    metrics_hashes = set()
    for (policy, decoder), receipt in receipts.items():
        assert receipt["policy"] == (
            "fp16" if policy == "fp16" else "tq4-lm-wht"
        )
        assert receipt["decoder_backend"] == decoder
        assert receipt["kv_append_backend"] == "htp"
        assert receipt["attention_backend"] == "htp"
        assert receipt["kv_store"] == "rpcmem"
        assert receipt["cpu_attention_algorithm"] == "packed-online"
        assert receipt["attention_shadow_reference"] == "packed-online"
        assert receipt["attention_shadow_sequences"] == []
        assert receipt["evaluation"]["target_count"] == 1023
        assert receipt["evaluation"]["scored_rows"] == [128] * 7 + [127]
        summary = receipt["provenance"]["decoder_backend_summary"]
        assert summary["backend"] == decoder
        if decoder == "cpu":
            assert summary["graph_executes"] == 0
        else:
            assert summary["graph_executes"] == 2312
            assert summary["linear_graph_executes"] == 2024
            assert summary["host_hidden_loads"] == 8
            assert summary["host_intermediate_copies"] == 0
            assert summary["cpu_elementwise_fallbacks"] == 0
            assert summary["invocation_mem_registrations"] == 0
        metrics_hashes.add(
            receipt["provenance"]["run_metrics"]["sha256"]
        )
    assert len(metrics_hashes) == 4
