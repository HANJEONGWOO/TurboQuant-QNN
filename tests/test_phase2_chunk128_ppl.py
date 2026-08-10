from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as functional

import scripts.phase2_chunk128_ppl as chunk_ppl
from turboquant_qnn.phase2.full_model import (
    DEFAULT_MODEL,
    DEFAULT_MODEL_REVISION,
    EXPECTED_NUM_LAYERS,
    LINEAR_NAMES,
    WEIGHT_PROFILE_ALL_FP16,
    WEIGHT_PROFILE_ALL_W16A16,
    weight_quantization_contract,
)
from turboquant_qnn.phase2.w16a16_emulation import (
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


def _device_evidence(tmp_path, manifest, policy: str = "fp16"):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    logits_dir = tmp_path / f"stage-outputs-{policy}"
    logits_dir.mkdir()
    for index in range(8):
        np.zeros((128, 3), dtype="<f4").tofile(
            logits_dir / f"chunk_{index:03d}_logits.f32"
        )
    runner_log = tmp_path / f"device_run.chunk_ppl_128.{policy}.log"
    runner_log.write_text("synthetic log\n")
    execution = _device_execution(policy)
    cache_path = logits_dir / f"tq_cache_{policy}.bin"
    cache_path.write_bytes(b"synthetic cache")
    stage_provenance = {
        "schema_version": 1,
        "source_manifest_sha256": chunk_ppl.sha256_file(manifest_path),
        "runner_source_sha256": "3" * 64,
        "plan_sha256": "4" * 64,
        "remote_dir": "/data/local/tmp/test",
        "files": {"full_model.plan": "5" * 64},
    }
    run_metrics = tmp_path / f"device_phase5_metrics.chunk_ppl_128.{policy}.json"
    run_metrics.write_text(
        json.dumps(
            {
                "device": {"model": "SM-S948N"},
                "kv_mode": policy,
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
    assert calls == [
        (
            manifest,
            "synthetic log\n",
            {
                "expected_kv_mode": "fp16",
                "expected_output_dir": "outputs_fp16",
            },
        )
    ]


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

    monkeypatch.setattr(
        chunk_ppl,
        "verify_device_log",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("bad device log")),
    )
    args.output = tmp_path / "must-not-exist.json"
    with pytest.raises(RuntimeError, match="bad device log"):
        chunk_ppl.run_score_device(args)
    assert not args.output.exists()
