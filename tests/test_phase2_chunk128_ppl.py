from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as functional

import scripts.validation.chunk128_ppl as chunk_ppl
import scripts.runtime.full_model as full_model_script
from turboquant_qnn.runtime.full_model import (
    DEFAULT_MODEL,
    DEFAULT_MODEL_REVISION,
    EXPECTED_NUM_LAYERS,
    LINEAR_NAMES,
    WEIGHT_PROFILE_ALL_FP16,
    WEIGHT_PROFILE_ALL_W16A16,
    weight_quantization_contract,
)
from turboquant_qnn.runtime.w16a16_emulation import (
    AffineEncoding,
    LinearGraphEncoding,
    LinearSpec,
    W16A16Controller,
    W16A16EmulatedLinear,
)


def test_chunk_segments_cover_1023_targets_with_127_row_tail() -> None:
    segments = chunk_ppl.chunk_segments()

    assert segments == (
        (0, 128),
        (128, 256),
        (256, 384),
        (384, 512),
        (512, 640),
        (640, 768),
        (768, 896),
        (896, 1023),
    )
    assert sum(stop - start for start, stop in segments) == 1023


def test_score_logit_chunks_uses_only_scored_tail_rows() -> None:
    input_ids = torch.tensor([[0, 1, 2, 0, 1, 2, 0, 1, 2, 0]], dtype=torch.int64)
    generator = torch.Generator().manual_seed(7)
    chunks = [torch.randn(4, 3, generator=generator) for _ in range(3)]

    actual = chunk_ppl.score_logit_chunks(input_ids, chunks, chunk_size=4)

    selected = torch.cat((chunks[0], chunks[1], chunks[2][:1]), dim=0)
    expected_nll = functional.cross_entropy(
        selected.float(), input_ids[0, 1:], reduction="sum"
    ).item()
    assert actual["scored_rows"] == [4, 4, 1]
    assert actual["target_count"] == 9
    assert actual["summed_nll_fp32"] == pytest.approx(expected_nll, abs=1e-6)
    assert actual["perplexity"] == pytest.approx(np.exp(expected_nll / 9), rel=1e-7)

    changed_tail = [value.clone() for value in chunks]
    changed_tail[-1][1:] = 1.0e20
    ignored = chunk_ppl.score_logit_chunks(input_ids, changed_tail, chunk_size=4)
    assert ignored["summed_nll_fp32"] == pytest.approx(expected_nll, abs=1e-6)


def test_phase4_nll_trace_has_one_deterministic_value_per_target() -> None:
    input_ids = torch.tensor([[0, 1, 2, 0, 1, 2, 0, 1, 2, 0]], dtype=torch.int64)
    generator = torch.Generator().manual_seed(19)
    chunks = [torch.randn(4, 3, generator=generator) for _ in range(3)]

    result, trace = chunk_ppl.score_logit_chunks_with_nll_trace(
        input_ids, chunks, chunk_size=4
    )
    legacy = chunk_ppl.score_logit_chunks(input_ids, chunks, chunk_size=4)
    repeated, repeated_trace = chunk_ppl.score_logit_chunks_with_nll_trace(
        input_ids, chunks, chunk_size=4
    )
    selected = torch.cat((chunks[0], chunks[1], chunks[2][:1]), dim=0)
    expected = functional.cross_entropy(
        selected.float(), input_ids[0, 1:], reduction="none"
    ).numpy().astype("<f4")

    assert trace.dtype == np.dtype("<f4")
    assert trace.shape == (9,)
    assert trace.tobytes() == expected.tobytes() == repeated_trace.tobytes()
    assert result == repeated
    # Opting into the trace must not move any published score bit.
    for key in ("summed_nll_fp32", "target_count", "perplexity", "scored_rows"):
        assert result[key] == legacy[key]
    assert result["canonical_nll_summation"] == chunk_ppl.CANONICAL_NLL_SUMMATION
    assert len(result["canonical_chunk_summed_nll_fp32"]) == 3


def test_phase4_nll_trace_descriptor_binds_schedule_and_rejects_length(
    tmp_path: Path,
) -> None:
    descriptor = {
        "file_sha256": "1" * 64,
        "token_ids_sha256": "2" * 64,
    }
    values = np.arange(chunk_ppl.TARGET_COUNT, dtype="<f4")
    chunk_sums = [float(value) for value in range(1, 9)]
    canonical_sum = 0.0
    for value in chunk_sums:
        canonical_sum += value
    canonical_score = {
        "summed_nll_fp32": canonical_sum,
        "perplexity": chunk_ppl.math.exp(canonical_sum / chunk_ppl.TARGET_COUNT),
        "canonical_chunk_summed_nll_fp32": chunk_sums,
        "canonical_nll_summation": chunk_ppl.CANONICAL_NLL_SUMMATION,
    }
    output = tmp_path / "targets.nll.f32"
    record = chunk_ppl._write_nll_trace(
        output,
        values,
        input_descriptor=descriptor,
        scored_rows=[128] * 7 + [127],
        canonical_score=canonical_score,
        force=False,
    )

    assert output.read_bytes() == values.tobytes()
    assert record["bytes"] == chunk_ppl.TARGET_COUNT * 4
    assert record["shape"] == [chunk_ppl.TARGET_COUNT]
    assert record["target_token_indices"] == {
        "start_inclusive": 1,
        "stop_exclusive": 1024,
        "step": 1,
    }
    assert record["token_ids_sha256"] == "2" * 64
    assert record["canonical_summed_nll_fp32"] == canonical_sum
    assert record["trace_minus_canonical_summed_nll_fp32"] == (
        chunk_ppl.math.fsum(float(value) for value in values) - canonical_sum
    )
    with pytest.raises(ValueError, match="exactly 1023"):
        chunk_ppl._write_nll_trace(
            tmp_path / "short.f32",
            values[:-1],
            input_descriptor=descriptor,
            scored_rows=[128] * 7 + [126],
            canonical_score=canonical_score,
            force=False,
        )


@pytest.mark.parametrize(
    ("arm", "backend", "algorithm", "shadow_reference", "sequences"),
    [
        ("A", "cpu", "two-pass", "two-pass", ()),
        ("B", "cpu", "packed-online", "two-pass", ()),
        (
            "C",
            "htp",
            "packed-online",
            "packed-online",
            chunk_ppl.CANONICAL_PHASE4_SHADOW_SEQUENCES,
        ),
    ],
)
def test_phase4_nll_trace_requires_exact_abc_arm(
    arm: str,
    backend: str,
    algorithm: str,
    shadow_reference: str,
    sequences: tuple[int, ...],
    tmp_path: Path,
) -> None:
    args = argparse.Namespace(
        phase4_abc_arm=arm,
        nll_trace_output=tmp_path / f"{arm}.f32",
        kv_append_backend="htp",
        kv_store="rpcmem",
        attention_backend=backend,
        cpu_attention_algorithm=algorithm,
        attention_shadow_reference=shadow_reference,
        attention_shadow_sequences=sequences,
    )
    assert chunk_ppl._validate_phase4_abc_trace_contract(args) == arm

    args.kv_store = "file"
    with pytest.raises(ValueError, match=f"arm {arm}"):
        chunk_ppl._validate_phase4_abc_trace_contract(args)


def test_score_logit_chunks_rejects_bad_coverage_and_nonfinite_values() -> None:
    input_ids = torch.arange(10, dtype=torch.int64).remainder(3).reshape(1, -1)
    chunks = [torch.zeros(4, 3), torch.zeros(4, 3), torch.zeros(1, 3)]

    with pytest.raises(ValueError, match="chunk count"):
        chunk_ppl.score_logit_chunks(input_ids, chunks[:2], chunk_size=4)
    with pytest.raises(ValueError, match="insufficient rows"):
        chunk_ppl.score_logit_chunks(
            input_ids, [chunks[0], chunks[1], torch.empty(0, 3)], chunk_size=4
        )
    chunks[0][0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        chunk_ppl.score_logit_chunks(input_ids, chunks, chunk_size=4)


def test_token_hash_uses_evaluate_hf_int64_representation() -> None:
    values = np.array([1, 2, 65537, -4], dtype="<i4")
    expected = hashlib.sha256(values.astype("<i8").tobytes()).hexdigest()

    assert chunk_ppl.token_ids_sha256(values) == expected
    assert chunk_ppl.token_ids_sha256(torch.from_numpy(values.astype(np.int64))) == expected


def _prefill_only_spec(rows: int) -> LinearSpec:
    graph = LinearGraphEncoding(
        key="prefill/layers/000/q_proj",
        shape="prefill",
        input=AffineEncoding(scale=1.0, offset=-1, dimensions=(rows, 2)),
        output=AffineEncoding(scale=1.0, offset=-1, dimensions=(rows, 2)),
    )
    return LinearSpec(
        weight_key="layers/000/q_proj",
        module_path="model.layers.0.self_attn.q_proj",
        op="q_proj",
        weight_descriptor={"shape": [2, 2]},
        scale_sha256="0" * 64,
        graphs={"prefill": graph},
    )


def test_partial_rows_are_explicit_and_cannot_exceed_retained_shape() -> None:
    controller = W16A16Controller()
    linear = W16A16EmulatedLinear(
        torch.eye(2, dtype=torch.float32), _prefill_only_spec(128), controller
    )
    tail = torch.zeros(127, 2, dtype=torch.float32)

    with controller.graph_shape("prefill", rows=127):
        output = linear(tail)
    assert output.shape == (127, 2)
    assert controller.active_rows is None

    with controller.graph_shape("prefill"):
        with pytest.raises(ValueError, match="input dimensions differ"):
            linear(tail)
    with controller.graph_shape("prefill", rows=129):
        with pytest.raises(ValueError, match="input dimensions differ"):
            linear(torch.zeros(129, 2))


def _chunk_manifest() -> dict[str, object]:
    graph_count = EXPECTED_NUM_LAYERS * len(LINEAR_NAMES) + 1
    graphs = {
        f"prefill/synthetic/{index:03d}": {
            "shape": "prefill",
            "qnn": {
                "input": {"dimensions": [128, 2]},
                "output": {"dimensions": [128, 2]},
            },
        }
        for index in range(graph_count)
    }
    return {
        "execution_profile": "chunk_ppl_128",
        "schedule": {
            "kind": "chunk_ppl_128",
            "batch_size": 1,
            "prefill_tokens": 128,
            "decode_steps": 0,
            "chunk_size": 128,
            "chunks": 8,
            "target_count": 1023,
            "input_tokens": 1024,
        },
        "model": {
            "id": DEFAULT_MODEL,
            "revision": DEFAULT_MODEL_REVISION,
            "num_hidden_layers": EXPECTED_NUM_LAYERS,
            "num_key_value_heads": 8,
            "vocab_size": 3,
        },
        "weight_quantization": weight_quantization_contract(
            WEIGHT_PROFILE_ALL_W16A16
        ),
        "graphs": graphs,
    }


def test_chunk_manifest_requires_prefill_only_m128_contract(monkeypatch) -> None:
    monkeypatch.setattr(chunk_ppl, "validate_full_model_manifest", lambda _value: None)
    manifest = _chunk_manifest()

    chunk_ppl.validate_chunk_manifest(manifest)

    manifest["schedule"]["target_count"] = 1024
    with pytest.raises(ValueError, match="target_count"):
        chunk_ppl.validate_chunk_manifest(manifest)
    manifest["schedule"]["target_count"] = 1023
    first = next(iter(manifest["graphs"].values()))
    first["qnn"]["input"]["dimensions"][0] = 127
    with pytest.raises(ValueError, match="M=128"):
        chunk_ppl.validate_chunk_manifest(manifest)


def test_chunk_manifest_accepts_calibration_free_fp16_profile(monkeypatch) -> None:
    monkeypatch.setattr(chunk_ppl, "validate_full_model_manifest", lambda _value: None)
    manifest = _chunk_manifest()
    manifest["weight_quantization"] = weight_quantization_contract(
        WEIGHT_PROFILE_ALL_FP16
    )

    chunk_ppl.validate_chunk_manifest(manifest)
    assert "all_fp16" in chunk_ppl._report_scope(manifest)


def _device_execution(policy: str) -> dict[str, object]:
    return {
        "pid": 123,
        "contexts": 8,
        "file_backed_context_mmaps": 8,
        "persistent_context_configs": 8,
        "graphs_resident": 197,
        "htp_calls": 1576,
        "kv_commits": 224,
        "logits_steps": [f"chunk_{index:03d}" for index in range(8)],
        "a16_saturation": {
            "input_low": 0,
            "input_high": 0,
            "output_low": 0,
            "output_high": 0,
        },
        "host_fallback": False,
        "chunk_ppl": {
            "profile": "chunk_ppl_128",
            "kv_mode": policy,
            "chunk_size": 128,
            "chunks": 8,
            "input_tokens": 1024,
            "target_count": 1023,
            "scored_rows": [128] * 7 + [127],
        },
    }


def _attention_backend_summary(attention_backend: str) -> dict[str, object]:
    htp = attention_backend == "htp"
    return {
        "backend": attention_backend,
        "htp_attention_calls": 224 if htp else 0,
        "cpu_attention_calls": 0 if htp else 224,
        "adapter_graph_executes": 224 if htp else 0,
        "adapter_input_copies": 224 if htp else 0,
        "adapter_input_copy_bytes": 1024 if htp else 0,
        "adapter_output_copies": 224 if htp else 0,
        "adapter_output_copy_bytes": 1024 if htp else 0,
        "kv_output_staging_copies": 0,
        "adapter_sessions_created": 1 if htp else 0,
        "adapter_persistent_mem_registrations": 2 if htp else 0,
        "adapter_plane_reregistrations": 0,
        "adapter_rejected_calls": 0,
        "dispatch": "one_layer_all_heads" if htp else "cpu_reference",
        "dense_kv_materialization_bytes": 0,
        "host_fallback": False,
    }


def _kv_append_backend_summary(
    kv_append_backend: str, attention_backend: str
) -> dict[str, object]:
    htp_append = kv_append_backend == "htp"
    htp_attention = attention_backend == "htp"
    commits = 224
    return {
        "backend": kv_append_backend,
        "htp_append_calls": commits if htp_append else 0,
        "cpu_append_calls": 0 if htp_append else commits,
        "cpu_attention_calls": 0 if htp_attention else commits,
        "htp_attention_calls": commits if htp_attention else 0,
        "adapter_graph_executes": commits * 8 * 2 if htp_append else 0,
        "adapter_input_copies": commits * 8 * 2 if htp_append else 0,
        "adapter_input_copy_bytes": 1024 if htp_append else 0,
        "kv_output_staging_copies": 0,
        "adapter_sessions_created": 1 if htp_append else 0,
        "adapter_persistent_mem_registrations": 1 if htp_append else 0,
        "adapter_transient_mem_registrations": commits * 8 * 2 if htp_append else 0,
        "adapter_rejected_calls": 0,
        "host_fallback": False,
    }


def _device_evidence(
    tmp_path,
    manifest,
    policy: str = "fp16",
    attention_backend: str = "cpu",
    kv_store: str = "auto",
    cpu_attention_algorithm: str = "two-pass",
    attention_shadow_reference: str = "two-pass",
    attention_shadow_sequences: tuple[int, ...] = (),
    kv_append_backend: str = "cpu",
    decoder_backend: str = "cpu",
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    evidence_tag = chunk_ppl._device_evidence_tag(
        policy,
        attention_backend,
        kv_store,
        cpu_attention_algorithm,
        attention_shadow_reference,
        attention_shadow_sequences,
        kv_append_backend,
        decoder_backend,
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    logits_dir = tmp_path / f"stage-outputs-{evidence_tag}"
    logits_dir.mkdir()
    for index in range(8):
        np.zeros((128, 3), dtype="<f4").tofile(
            logits_dir / f"chunk_{index:03d}_logits.f32"
        )
    execution = _device_execution(policy)
    pid = int(execution["pid"])
    attention_numerics = {
        "backend": attention_backend,
        "algorithm": (
            cpu_attention_algorithm
            if attention_backend == "cpu"
            else "packed-online"
        ),
        "cpu_control_algorithm": cpu_attention_algorithm,
        "shadow_reference": (
            "none" if attention_backend == "cpu" else attention_shadow_reference
        ),
    }
    marker_lines = [
        "ATTENTION_NUMERICS "
        + " ".join(f"{key}={value}" for key, value in attention_numerics.items())
        + f" pid={pid}"
    ]
    layers = int(manifest["model"]["num_hidden_layers"])
    hidden_size = int(manifest["model"].get("hidden_size", 2560))
    steps = 8
    commits = layers * steps
    if decoder_backend == "cpu":
        decoder_summary = {
            "backend": "cpu",
            "sessions_created": 0,
            "workspaces_created": 0,
            "graph_executes": 0,
            "linear_graph_executes": 0,
            "persistent_mem_registrations": 0,
            "linear_mem_registrations": 0,
            "invocation_mem_registrations": 0,
            "host_hidden_loads": 0,
            "host_hidden_load_bytes": 0,
            "host_intermediate_copies": 0,
            "cpu_elementwise_fallbacks": 0,
            "rejected_calls": 0,
            "hidden_allocation": "host",
            "host_fallback": False,
            "pid": pid,
        }
    else:
        linears_per_step = layers * 7 + 1
        glue_per_step = layers * 8 + 1
        decoder_summary = {
            "backend": "htp",
            "sessions_created": 1,
            "workspaces_created": 1,
            "graph_executes": commits * 8 + steps,
            "linear_graph_executes": linears_per_step * steps,
            "persistent_mem_registrations": 166,
            "linear_mem_registrations": 101,
            "invocation_mem_registrations": 0,
            "host_hidden_loads": steps,
            "host_hidden_load_bytes": steps * 128 * hidden_size * 4,
            "host_intermediate_copies": 0,
            "cpu_elementwise_fallbacks": 0,
            "rejected_calls": 0,
            "hidden_allocation": "rpcmem",
            "host_fallback": False,
            "pid": pid,
        }
        marker_lines.extend(
            "PHASE5_DECODER_STEP "
            f"step=chunk_{index:03d} rows=128 duration_ns=1 "
            f"linear_graph_executes={linears_per_step} "
            f"decoder_glue_graph_executes={glue_per_step} "
            f"hidden_host_roundtrips=0 cpu_elementwise_fallbacks=0 pid={pid}"
            for index in range(steps)
        )
    marker_lines.append(
        "DECODER_BACKEND_SUMMARY "
        f"backend={decoder_summary['backend']} "
        f"sessions_created={decoder_summary['sessions_created']} "
        f"workspaces_created={decoder_summary['workspaces_created']} "
        f"graph_executes={decoder_summary['graph_executes']} "
        f"linear_graph_executes={decoder_summary['linear_graph_executes']} "
        f"persistent_mem_registrations={decoder_summary['persistent_mem_registrations']} "
        f"linear_mem_registrations={decoder_summary['linear_mem_registrations']} "
        f"invocation_mem_registrations={decoder_summary['invocation_mem_registrations']} "
        f"host_hidden_loads={decoder_summary['host_hidden_loads']} "
        f"host_hidden_load_bytes={decoder_summary['host_hidden_load_bytes']} "
        f"host_intermediate_copies={decoder_summary['host_intermediate_copies']} "
        f"cpu_elementwise_fallbacks={decoder_summary['cpu_elementwise_fallbacks']} "
        f"rejected_calls={decoder_summary['rejected_calls']} "
        f"hidden_allocation={decoder_summary['hidden_allocation']} "
        f"host_fallback=0 pid={pid}"
    )
    attention_shadow = None
    if attention_backend == "htp":
        expected_shadow_calls = EXPECTED_NUM_LAYERS * len(attention_shadow_sequences)
        sequence_text = (
            ",".join(str(value) for value in attention_shadow_sequences)
            if attention_shadow_sequences
            else "none"
        )
        coverage = {
            "mode": "selected" if attention_shadow_sequences else "disabled",
            "reference_algorithm": attention_shadow_reference,
            "requested_sequences": list(attention_shadow_sequences),
            "matched_sequences": list(attention_shadow_sequences),
            "expected_calls": expected_shadow_calls,
            "actual_calls": expected_shadow_calls,
        }
        attention_shadow = {
            "enabled": bool(attention_shadow_sequences),
            "calls": expected_shadow_calls,
            "worst_relative_rms": 0.0,
            "minimum_cosine": 1.0,
            "worst_normalized_max_abs": 0.0,
            "worst_max_abs": 0.0,
            "max_relative_rms_gate": 2.0e-4,
            "min_cosine_gate": 0.999999,
            "max_normalized_max_abs_gate": 5.0e-5,
            "coverage": coverage,
        }
        marker_lines.append(
            "ATTENTION_SHADOW_COVERAGE "
            f"mode={coverage['mode']} reference={attention_shadow_reference} "
            f"requested_sequences={sequence_text} matched_sequences={sequence_text} "
            f"expected_calls={expected_shadow_calls} actual_calls={expected_shadow_calls} "
            f"pid={pid}"
        )
    runner_log = tmp_path / f"device_run.chunk_ppl_128.{evidence_tag}.log"
    runner_log.write_text("\n".join(marker_lines) + "\n")
    cache_path = logits_dir / f"tq_cache_{evidence_tag}.bin"
    cache_path.write_bytes(b"synthetic cache")
    stage_provenance = {
        "schema_version": 1,
        "source_manifest_sha256": chunk_ppl.sha256_file(manifest_path),
        "runner_source_sha256": "3" * 64,
        "plan_sha256": "4" * 64,
        "remote_dir": "/data/local/tmp/test",
        "files": {"full_model.plan": "5" * 64},
    }
    run_metrics = tmp_path / f"device_phase5_metrics.chunk_ppl_128.{evidence_tag}.json"
    run_metrics.write_text(
        json.dumps(
            {
                "device": {"model": "SM-S948N"},
                "kv_mode": policy,
                "kv_store": kv_store,
                "kv_append_backend": _kv_append_backend_summary(
                    kv_append_backend, attention_backend
                ),
                "attention_backend": _attention_backend_summary(attention_backend),
                "decoder_backend": decoder_summary,
                "attention_numerics": attention_numerics,
                "attention_shadow": attention_shadow,
                "device_execution": execution,
                "provenance": {
                    "manifest_canonical_sha256": chunk_ppl.sha256_bytes(
                        chunk_ppl.canonical_json(manifest)
                    ),
                    "manifest_file_sha256": chunk_ppl.sha256_file(manifest_path),
                    "stage_provenance_sha256": chunk_ppl.sha256_bytes(
                        (json.dumps(stage_provenance, indent=2, sort_keys=True) + "\n").encode()
                    ),
                    "stage_provenance": stage_provenance,
                    "runner_log": {
                        "path": runner_log.name,
                        "bytes": runner_log.stat().st_size,
                        "sha256": chunk_ppl.sha256_file(runner_log),
                    },
                },
                "outputs": {
                    f"chunk_{index:03d}": {
                        "path": f"chunk_{index:03d}_logits.f32",
                        "elements": 128 * 3,
                        "bytes": 128 * 3 * 4,
                        "finite": True,
                        "sha256": chunk_ppl.sha256_file(
                            logits_dir / f"chunk_{index:03d}_logits.f32"
                        ),
                    }
                    for index in range(8)
                },
                "cache": {"sequence_lengths": [1024] * EXPECTED_NUM_LAYERS},
                "cache_artifact": {
                    "path": cache_path.name,
                    "bytes": cache_path.stat().st_size,
                    "sha256": chunk_ppl.sha256_file(cache_path),
                },
            }
        )
    )
    return logits_dir, runner_log, run_metrics, execution, manifest_path


def test_device_evidence_is_verified_and_bound_to_policy(tmp_path, monkeypatch) -> None:
    manifest = _chunk_manifest()
    logits_dir, runner_log, run_metrics, expected, manifest_path = _device_evidence(
        tmp_path, manifest
    )
    calls = []

    def verify(manifest_arg, log, **kwargs):
        calls.append((manifest_arg, log, kwargs))
        return expected

    monkeypatch.setattr(chunk_ppl, "verify_device_log", verify)
    actual, metrics = chunk_ppl._verify_device_evidence(
        manifest,
        manifest_path=manifest_path,
        policy="fp16",
        logits_dir=logits_dir,
        runner_log=runner_log,
        run_metrics=run_metrics,
    )

    assert actual == expected
    assert metrics["kv_mode"] == "fp16"
    assert metrics["attention_backend"]["backend"] == "cpu"
    assert calls == [
        (
            manifest,
            runner_log.read_text(),
            {
                "expected_kv_mode": "fp16",
                "expected_output_dir": "outputs_fp16",
            },
        )
    ]


def test_device_evidence_selects_and_verifies_htp_attention_tag(
    tmp_path, monkeypatch
) -> None:
    manifest = _chunk_manifest()
    logits_dir, runner_log, run_metrics, expected, manifest_path = _device_evidence(
        tmp_path, manifest, attention_backend="htp", kv_append_backend="htp"
    )
    calls = []

    def verify(manifest_arg, log, **kwargs):
        calls.append((manifest_arg, log, kwargs))
        return expected

    monkeypatch.setattr(chunk_ppl, "verify_device_log", verify)
    actual, metrics = chunk_ppl._verify_device_evidence(
        manifest,
        manifest_path=manifest_path,
        policy="fp16",
        logits_dir=logits_dir,
        runner_log=runner_log,
        run_metrics=run_metrics,
        attention_backend="htp",
        kv_append_backend="htp",
    )

    assert actual == expected
    assert metrics["attention_backend"]["backend"] == "htp"
    assert calls == [
        (
            manifest,
            runner_log.read_text(),
            {
                "expected_kv_mode": "fp16",
                "expected_output_dir": "outputs_fp16.htp_attention",
            },
        )
    ]


def test_device_evidence_selects_cpu_rpcmem_tag(tmp_path, monkeypatch) -> None:
    manifest = _chunk_manifest()
    logits_dir, runner_log, run_metrics, expected, manifest_path = _device_evidence(
        tmp_path, manifest, kv_store="rpcmem", kv_append_backend="htp"
    )
    calls = []

    def verify(manifest_arg, log, **kwargs):
        calls.append((manifest_arg, log, kwargs))
        return expected

    monkeypatch.setattr(chunk_ppl, "verify_device_log", verify)
    actual, metrics = chunk_ppl._verify_device_evidence(
        manifest,
        manifest_path=manifest_path,
        policy="fp16",
        logits_dir=logits_dir,
        runner_log=runner_log,
        run_metrics=run_metrics,
        attention_backend="cpu",
        kv_store="rpcmem",
        kv_append_backend="htp",
    )

    assert actual == expected
    assert metrics["kv_store"] == "rpcmem"
    assert calls == [
        (
            manifest,
            runner_log.read_text(),
            {
                "expected_kv_mode": "fp16",
                "expected_output_dir": "outputs_fp16.cpu_attention_rpcmem",
            },
        )
    ]


def test_device_evidence_distinguishes_cpu_online_and_long_shadow_tags(
    tmp_path, monkeypatch
) -> None:
    manifest = _chunk_manifest()
    packed = _device_evidence(
        tmp_path / "packed",
        manifest,
        attention_backend="cpu",
        kv_store="rpcmem",
        cpu_attention_algorithm="packed-online",
        kv_append_backend="htp",
    )
    logits_dir, runner_log, run_metrics, execution, manifest_path = packed
    monkeypatch.setattr(
        chunk_ppl, "verify_device_log", lambda *_args, **_kwargs: execution
    )
    chunk_ppl._verify_device_evidence(
        manifest,
        manifest_path=manifest_path,
        policy="fp16",
        logits_dir=logits_dir,
        runner_log=runner_log,
        run_metrics=run_metrics,
        attention_backend="cpu",
        kv_store="rpcmem",
        cpu_attention_algorithm="packed-online",
        kv_append_backend="htp",
    )
    assert logits_dir.name.endswith("outputs-fp16.cpu_packed_online.rpcmem")

    sequences = chunk_ppl.CANONICAL_PHASE4_SHADOW_SEQUENCES
    htp = _device_evidence(
        tmp_path / "htp",
        manifest,
        attention_backend="htp",
        kv_store="rpcmem",
        cpu_attention_algorithm="packed-online",
        attention_shadow_reference="packed-online",
        attention_shadow_sequences=sequences,
        kv_append_backend="htp",
    )
    logits_dir, runner_log, run_metrics, execution, manifest_path = htp
    monkeypatch.setattr(
        chunk_ppl, "verify_device_log", lambda *_args, **_kwargs: execution
    )
    chunk_ppl._verify_device_evidence(
        manifest,
        manifest_path=manifest_path,
        policy="fp16",
        logits_dir=logits_dir,
        runner_log=runner_log,
        run_metrics=run_metrics,
        attention_backend="htp",
        kv_store="rpcmem",
        cpu_attention_algorithm="packed-online",
        attention_shadow_reference="packed-online",
        attention_shadow_sequences=sequences,
        kv_append_backend="htp",
    )
    assert logits_dir.name.endswith(
        "outputs-fp16.htp_attention.shadow_packed_online."
        "s128-256-384-512-640-768-896-1024"
    )

    forged = json.loads(run_metrics.read_text())
    forged["attention_shadow"]["coverage"]["actual_calls"] = 287
    run_metrics.write_text(json.dumps(forged))
    with pytest.raises(RuntimeError, match="shadow coverage differs"):
        chunk_ppl._verify_device_evidence(
            manifest,
            manifest_path=manifest_path,
            policy="fp16",
            logits_dir=logits_dir,
            runner_log=runner_log,
            run_metrics=run_metrics,
            attention_backend="htp",
            kv_store="rpcmem",
            cpu_attention_algorithm="packed-online",
            attention_shadow_reference="packed-online",
            attention_shadow_sequences=sequences,
            kv_append_backend="htp",
        )


def test_device_evidence_rejects_attention_backend_mismatch(
    tmp_path, monkeypatch
) -> None:
    manifest = _chunk_manifest()
    logits_dir, runner_log, run_metrics, execution, manifest_path = _device_evidence(
        tmp_path, manifest, attention_backend="htp", kv_append_backend="htp"
    )
    monkeypatch.setattr(
        chunk_ppl, "verify_device_log", lambda *_args, **_kwargs: execution
    )
    metrics = json.loads(run_metrics.read_text())
    metrics["attention_backend"]["backend"] = "cpu"
    run_metrics.write_text(json.dumps(metrics))

    with pytest.raises(RuntimeError, match="attention backend counters differ"):
        chunk_ppl._verify_device_evidence(
            manifest,
            manifest_path=manifest_path,
            policy="fp16",
            logits_dir=logits_dir,
            runner_log=runner_log,
            run_metrics=run_metrics,
            attention_backend="htp",
            kv_append_backend="htp",
        )


def test_phase5_device_evidence_binds_resident_decoder_backend(
    tmp_path, monkeypatch
) -> None:
    manifest = _chunk_manifest()
    evidence = _device_evidence(
        tmp_path,
        manifest,
        attention_backend="htp",
        kv_store="rpcmem",
        kv_append_backend="htp",
        decoder_backend="htp",
    )
    logits_dir, runner_log, run_metrics, execution, manifest_path = evidence
    monkeypatch.setattr(
        chunk_ppl, "verify_device_log", lambda *_args, **_kwargs: execution
    )
    chunk_ppl._verify_device_evidence(
        manifest,
        manifest_path=manifest_path,
        policy="fp16",
        logits_dir=logits_dir,
        runner_log=runner_log,
        run_metrics=run_metrics,
        attention_backend="htp",
        kv_store="rpcmem",
        kv_append_backend="htp",
        decoder_backend="htp",
    )
    assert logits_dir.name.endswith("outputs-fp16.htp_attention.htp_decoder")

    forged = json.loads(run_metrics.read_text())
    forged["decoder_backend"]["host_intermediate_copies"] = 1
    run_metrics.write_text(json.dumps(forged))
    with pytest.raises(RuntimeError, match="decoder backend evidence differs"):
        chunk_ppl._verify_device_evidence(
            manifest,
            manifest_path=manifest_path,
            policy="fp16",
            logits_dir=logits_dir,
            runner_log=runner_log,
            run_metrics=run_metrics,
            attention_backend="htp",
            kv_store="rpcmem",
            kv_append_backend="htp",
            decoder_backend="htp",
        )


def test_device_evidence_namespaces_phase4_cpu_append_and_rejects_counter_drift(
    tmp_path, monkeypatch
) -> None:
    assert chunk_ppl._device_evidence_tag(
        "fp16", "cpu", "auto", kv_append_backend="cpu"
    ) == "fp16"
    assert chunk_ppl._device_evidence_tag(
        "tq4-lm-wht", "cpu", "file", kv_append_backend="cpu"
    ) == "tq4-lm-wht"
    canonical = chunk_ppl._device_evidence_tag(
        "fp16", "cpu", "rpcmem", kv_append_backend="htp"
    )
    diagnostic = chunk_ppl._device_evidence_tag(
        "fp16", "cpu", "rpcmem", kv_append_backend="cpu"
    )
    assert canonical == "fp16.cpu_attention_rpcmem"
    assert diagnostic == "fp16.cpu_attention_rpcmem.cpu_append"

    manifest = _chunk_manifest()
    logits_dir, runner_log, run_metrics, execution, manifest_path = _device_evidence(
        tmp_path,
        manifest,
        kv_store="rpcmem",
        kv_append_backend="htp",
    )
    monkeypatch.setattr(
        chunk_ppl, "verify_device_log", lambda *_args, **_kwargs: execution
    )
    forged = json.loads(run_metrics.read_text())
    forged["kv_append_backend"]["adapter_graph_executes"] -= 1
    run_metrics.write_text(json.dumps(forged))
    with pytest.raises(RuntimeError, match="KV append backend counters differ"):
        chunk_ppl._verify_device_evidence(
            manifest,
            manifest_path=manifest_path,
            policy="fp16",
            logits_dir=logits_dir,
            runner_log=runner_log,
            run_metrics=run_metrics,
            kv_store="rpcmem",
            kv_append_backend="htp",
        )


def test_chunk_output_tag_producer_and_scorer_match_all_valid_modes() -> None:
    for policy in ("fp16", "tq4-lm-wht"):
        for attention_backend in ("cpu", "htp"):
            sequence_sets = (
                ((), (128, 256)) if attention_backend == "htp" else ((),)
            )
            for kv_store in ("auto", "file", "rpcmem"):
                for cpu_algorithm in ("two-pass", "packed-online"):
                    for shadow_reference in ("two-pass", "packed-online"):
                        for sequences in sequence_sets:
                            for append_backend in ("cpu", "htp"):
                                producer = full_model_script._attention_output_tag(
                                    policy,
                                    attention_backend,
                                    kv_store,
                                    cpu_algorithm,
                                    shadow_reference,
                                    sequences,
                                    append_backend,
                                )
                                scorer = chunk_ppl._device_evidence_tag(
                                    policy,
                                    attention_backend,
                                    kv_store,
                                    cpu_algorithm,
                                    shadow_reference,
                                    sequences,
                                    append_backend,
                                )
                                assert producer == scorer
    assert full_model_script._attention_output_tag("fp16") == "fp16"
    assert full_model_script._attention_output_tag("tq4-lm-wht") == "tq4-lm-wht"


def test_ppl_scorer_rejects_bounded_chunk_diagnostic_metrics(
    tmp_path, monkeypatch
) -> None:
    manifest = _chunk_manifest()
    logits_dir, runner_log, run_metrics, execution, manifest_path = _device_evidence(
        tmp_path, manifest
    )
    monkeypatch.setattr(
        chunk_ppl, "verify_device_log", lambda *_args, **_kwargs: execution
    )
    metrics = json.loads(run_metrics.read_text())
    metrics.update(
        {
            "chunk_limit": 1,
            "diagnostic_only": True,
            "ppl_eligible": False,
        }
    )
    run_metrics.write_text(json.dumps(metrics))

    with pytest.raises(RuntimeError, match="not eligible for PPL"):
        chunk_ppl._verify_device_evidence(
            manifest,
            manifest_path=manifest_path,
            policy="fp16",
            logits_dir=logits_dir,
            runner_log=runner_log,
            run_metrics=run_metrics,
        )


def test_device_evidence_rejects_directory_reuse_and_stale_metrics(
    tmp_path, monkeypatch
) -> None:
    manifest = _chunk_manifest()
    logits_dir, runner_log, run_metrics, execution, manifest_path = _device_evidence(
        tmp_path, manifest
    )
    monkeypatch.setattr(chunk_ppl, "verify_device_log", lambda *_args, **_kwargs: execution)

    with pytest.raises(ValueError, match="logits directory is not policy-bound"):
        chunk_ppl._verify_device_evidence(
            manifest,
            manifest_path=manifest_path,
            policy="tq4-lm-wht",
            logits_dir=logits_dir,
            runner_log=runner_log,
            run_metrics=run_metrics,
        )

    metrics = json.loads(run_metrics.read_text())
    metrics["device_execution"]["htp_calls"] -= 1
    run_metrics.write_text(json.dumps(metrics))
    with pytest.raises(RuntimeError, match="run metrics device execution differs"):
        chunk_ppl._verify_device_evidence(
            manifest,
            manifest_path=manifest_path,
            policy="fp16",
            logits_dir=logits_dir,
            runner_log=runner_log,
            run_metrics=run_metrics,
        )


def test_device_evidence_rejects_changed_logits_and_stage_binding(
    tmp_path, monkeypatch
) -> None:
    manifest = _chunk_manifest()
    logits_dir, runner_log, run_metrics, execution, manifest_path = _device_evidence(
        tmp_path, manifest
    )
    monkeypatch.setattr(chunk_ppl, "verify_device_log", lambda *_args, **_kwargs: execution)

    changed = np.ones((128, 3), dtype="<f4")
    changed.tofile(logits_dir / "chunk_003_logits.f32")
    with pytest.raises(RuntimeError, match="output descriptor differs: chunk_003"):
        chunk_ppl._verify_device_evidence(
            manifest,
            manifest_path=manifest_path,
            policy="fp16",
            logits_dir=logits_dir,
            runner_log=runner_log,
            run_metrics=run_metrics,
        )

    np.zeros((128, 3), dtype="<f4").tofile(
        logits_dir / "chunk_003_logits.f32"
    )
    metrics = json.loads(run_metrics.read_text())
    metrics["provenance"]["stage_provenance_sha256"] = "0" * 64
    run_metrics.write_text(json.dumps(metrics))
    with pytest.raises(RuntimeError, match="stage provenance binding differs"):
        chunk_ppl._verify_device_evidence(
            manifest,
            manifest_path=manifest_path,
            policy="fp16",
            logits_dir=logits_dir,
            runner_log=runner_log,
            run_metrics=run_metrics,
        )


def test_score_device_requires_verified_policy_evidence_before_scoring(
    tmp_path, monkeypatch
) -> None:
    manifest = _chunk_manifest()
    logits_dir, runner_log, run_metrics, execution, manifest_path = _device_evidence(
        tmp_path, manifest
    )
    input_ids = torch.arange(1024, dtype=torch.int64).remainder(3).reshape(1, -1)
    input_descriptor = {
        "path": "synthetic",
        "file_sha256": "1" * 64,
        "token_ids_sha256": "2" * 64,
        "dtype": "INT32_LE",
        "shape": [1, 1024],
    }
    monkeypatch.setattr(
        chunk_ppl, "_load_manifest", lambda _root: (manifest, manifest_path)
    )
    monkeypatch.setattr(
        chunk_ppl,
        "_load_input_ids",
        lambda _path, expected_sha256: (input_ids, input_descriptor),
    )
    monkeypatch.setattr(chunk_ppl, "_validate_input_binding", lambda *_args: None)
    monkeypatch.setattr(
        chunk_ppl, "verify_device_log", lambda *_args, **_kwargs: execution
    )
    output = tmp_path / "score.json"
    args = argparse.Namespace(
        phase5_artifact_dir=tmp_path,
        input_ids=tmp_path / "input_ids.i32",
        expected_token_sha256="2" * 64,
        output=output,
        logits_dir=logits_dir,
        policy="fp16",
        runner_log=runner_log,
        run_metrics=run_metrics,
        device_execution_seconds=1.25,
        force=False,
    )

    chunk_ppl.run_score_device(args)

    report = json.loads(output.read_text())
    assert report["result"]["target_count"] == 1023
    assert report["provenance"]["verified_device_execution"] == execution
    assert report["provenance"]["run_metrics"]["path"] == str(run_metrics)
    assert report["provenance"]["attention_backend_summary"] == json.loads(
        run_metrics.read_text()
    )["attention_backend"]
    assert "phase4_abc_arm" not in report
    assert "nll_trace" not in report

    monkeypatch.setattr(
        chunk_ppl,
        "verify_device_log",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("bad device log")),
    )
    args.output = tmp_path / "must-not-exist.json"
    with pytest.raises(RuntimeError, match="bad device log"):
        chunk_ppl.run_score_device(args)
    assert not args.output.exists()


def test_score_device_phase4_arm_emits_receipt_bound_nll_trace(
    tmp_path, monkeypatch
) -> None:
    manifest = _chunk_manifest()
    logits_dir, runner_log, run_metrics, execution, manifest_path = _device_evidence(
        tmp_path / "arm-a",
        manifest,
        kv_store="rpcmem",
        kv_append_backend="htp",
    )
    input_ids = torch.arange(1024, dtype=torch.int64).remainder(3).reshape(1, -1)
    input_descriptor = {
        "path": "synthetic",
        "file_sha256": "1" * 64,
        "token_ids_sha256": "2" * 64,
        "dtype": "INT32_LE",
        "shape": [1, 1024],
    }
    monkeypatch.setattr(
        chunk_ppl, "_load_manifest", lambda _root: (manifest, manifest_path)
    )
    monkeypatch.setattr(
        chunk_ppl,
        "_load_input_ids",
        lambda _path, expected_sha256: (input_ids, input_descriptor),
    )
    monkeypatch.setattr(chunk_ppl, "_validate_input_binding", lambda *_args: None)
    monkeypatch.setattr(
        chunk_ppl, "verify_device_log", lambda *_args, **_kwargs: execution
    )
    output = tmp_path / "phase4-a.json"
    trace = tmp_path / "phase4-a.nll.f32"
    args = argparse.Namespace(
        phase5_artifact_dir=tmp_path,
        input_ids=tmp_path / "input_ids.i32",
        expected_token_sha256="2" * 64,
        output=output,
        logits_dir=logits_dir,
        policy="fp16",
        kv_append_backend="htp",
        attention_backend="cpu",
        kv_store="rpcmem",
        cpu_attention_algorithm="two-pass",
        attention_shadow_reference="two-pass",
        attention_shadow_sequences=(),
        phase4_abc_arm="A",
        nll_trace_output=trace,
        runner_log=runner_log,
        run_metrics=run_metrics,
        device_execution_seconds=1.25,
        force=False,
    )

    chunk_ppl.run_score_device(args)

    report = json.loads(output.read_text())
    assert report["phase4_abc_arm"] == "A"
    assert trace.stat().st_size == 1023 * 4
    assert report["nll_trace"]["sha256"] == hashlib.sha256(
        trace.read_bytes()
    ).hexdigest()
    assert report["nll_trace"]["token_ids_sha256"] == "2" * 64
    raw_values = np.fromfile(trace, dtype="<f4")
    trace_sum = chunk_ppl.math.fsum(float(value) for value in raw_values)
    canonical_sum = 0.0
    for value in report["result"]["canonical_chunk_summed_nll_fp32"]:
        canonical_sum += value
    assert report["result"]["summed_nll_fp32"] == canonical_sum
    assert report["nll_trace"]["trace_math_fsum_summed_nll_fp32"] == trace_sum
    assert report["nll_trace"]["trace_minus_canonical_summed_nll_fp32"] == (
        trace_sum - canonical_sum
    )
