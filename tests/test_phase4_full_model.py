from __future__ import annotations

import json
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import scripts.runtime.full_model as phase2_script
import scripts.runtime.htp_adapter as phase4_script

from turboquant_qnn.runtime.full_model import (
    optional_attention_stage_files,
    optional_stage_files,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/runtime/htp_adapter.py"


def test_phase4_runner_has_independent_attention_dispatch_contract() -> None:
    source = (ROOT / "device/runtime/turboquant_full_model.cpp").read_text()
    assert 'std::string attention_backend = "cpu"' in source
    assert '"--attention-backend htp requires --attention-adapter-dir"' in source
    assert "tq_decode_attention_htp_prepare" in source
    assert "append_status" in source
    step = source[source.index("StepResult run_step") :]
    assert step.index("append_status") < step.index("attention_status")
    assert step.index("attention_status") < step.index(
        "tq_commit_application_buffer"
    )
    assert "ATTENTION_BACKEND_SUMMARY backend=htp" in source
    assert "dispatch=one_layer_all_heads" in source
    assert "dense_kv_materialization_bytes=0" in source
    assert "options_.dump_intermediates || chunk_canary_mode()" in source
    assert "kAttentionShadowMaxNormalizedMaxAbs" in source
    assert 'cpu_attention_algorithm = "two-pass"' in source
    assert "tq_decode_attention_packed_online_cpu" in source
    assert "ATTENTION_SHADOW_COVERAGE" in source


def test_phase4_compare_can_require_online_control_and_long_shadow() -> None:
    args = phase4_script.parser().parse_args(
        [
            "compare",
            "--reference-dir",
            "reference",
            "--candidate-dir",
            "candidate",
            "--reference-metrics",
            "reference.json",
            "--candidate-metrics",
            "candidate.json",
            "--manifest",
            "manifest.json",
            "--gate-profile",
            "chunk-ppl",
            "--output",
            "comparison.json",
            "--reference-attention-algorithm",
            "packed-online",
            "--require-shadow-reference",
            "packed-online",
            "--require-shadow-sequences",
            "128,256,384,512,640,768,896,1024",
        ]
    )
    assert args.reference_attention_algorithm == "packed-online"
    assert args.require_shadow_reference == "packed-online"
    assert args.require_shadow_sequences == (
        128,
        256,
        384,
        512,
        640,
        768,
        896,
        1024,
    )
    with pytest.raises(SystemExit):
        phase4_script.parser().parse_args(
            [
                "compare",
                "--reference-dir",
                "reference",
                "--candidate-dir",
                "candidate",
                "--reference-metrics",
                "reference.json",
                "--candidate-metrics",
                "candidate.json",
                "--manifest",
                "manifest.json",
                "--gate-profile",
                "chunk-ppl",
                "--output",
                "comparison.json",
                "--require-shadow-sequences",
                "256,128",
            ]
        )


def test_chunk_ppl_compare_forwards_each_arm_numerical_algorithm() -> None:
    source = phase4_script.compare_outputs.__code__
    assert "reference_attention_algorithm" in source.co_names
    compare_text = Path(phase4_script.__file__).read_text()
    canonical_call = compare_text[
        compare_text.index("parsed_attention = _parse_canonical_4b_attention_summary") :
        compare_text.index(
            "recorded_attention = metrics_document.get",
            compare_text.index("parsed_attention = _parse_canonical_4b_attention_summary"),
        )
    ]
    assert '(args.reference_attention_algorithm or "two-pass")' in canonical_call
    assert 'if label == "reference"' in canonical_call
    assert 'else "packed-online"' in canonical_call


def test_chunk_ppl_compare_requires_exact_htp_append_for_both_arms() -> None:
    metrics = {
        "device_execution": {"kv_commits": 288, "host_fallback": False},
        "kv_append_backend": {
            "backend": "htp",
            "htp_append_calls": 288,
            "cpu_append_calls": 0,
            "adapter_graph_executes": 4608,
            "kv_output_staging_copies": 0,
            "adapter_sessions_created": 1,
            "adapter_rejected_calls": 0,
            "host_fallback": False,
        },
    }
    phase4_script._require_canonical_htp_append(
        metrics, expected_calls=288, kv_heads=8, label="reference"
    )
    for key, forged_value in (
        ("backend", "cpu"),
        ("htp_append_calls", 287),
        ("cpu_append_calls", 1),
        ("adapter_graph_executes", 4592),
        ("kv_output_staging_copies", 1),
        ("adapter_sessions_created", 0),
        ("adapter_rejected_calls", 1),
        ("host_fallback", True),
    ):
        forged = json.loads(json.dumps(metrics))
        forged["kv_append_backend"][key] = forged_value
        with pytest.raises(ValueError, match="HTP KV append contract"):
            phase4_script._require_canonical_htp_append(
                forged, expected_calls=288, kv_heads=8, label="candidate"
            )


def test_joint_htp_append_attention_shares_one_custom_op_runtime() -> None:
    runner = (ROOT / "device/runtime/turboquant_full_model.cpp").read_text()
    append = (ROOT / "device/tq_kv_append_htp.cpp").read_text()
    attention = (ROOT / "device/tq_decode_attention_htp.cpp").read_text()
    header = (ROOT / "device/turboquant_custom_op_api.h").read_text()

    # The attention build's ARM package is intentionally combined: it owns
    # append + attention op definitions for the shared custom-op backend.
    assert (
        'options_.attention_adapter_dir + "/libOpPkgExample_arm.so"'
        in runner
    )
    append_prepare = runner.index("tq_kv_append_htp_prepare(")
    borrow = runner.index("tq_kv_append_htp_borrow_runtime(", append_prepare)
    shared_configure = runner.index(
        "tq_decode_attention_htp_configure_shared(", borrow
    )
    attention_prepare = runner.index(
        "tq_decode_attention_htp_prepare(", shared_configure
    )
    assert append_prepare < borrow < shared_configure < attention_prepare
    assert "runtime=shared_append" in runner
    # Reverse C++ destruction order releases the attention borrower before the
    # append owner; the lease still makes an accidental opposite order safe.
    assert runner.index("HtpAppendAdapterGuard adapter_guard;") < runner.index(
        "HtpAttentionAdapterGuard attention_adapter_guard;"
    )

    # Borrowing is permitted only from an adapter-owned, prepared runtime.
    assert "!session.owns_backend" in append
    assert "tq_kv_append_htp_borrow_runtime" in append
    assert "tq_kv_append_htp_release_runtime" in append
    assert "runtime_borrowers" in append
    assert "g_shutdown_pending" in append
    # The borrower frees contexts/memhandles but never the owner's backend.
    assert "bool owns_runtime = true" in attention
    assert "if (owns_runtime)" in attention
    assert "shared_provider = nullptr" in attention
    assert "release_shared_runtime_lease" in attention
    assert "__attribute__((weak))" in attention  # attention-only link preserved
    assert "HtpAppendRuntimeLeaseGuard" in runner
    assert "tq_decode_attention_htp_configure_shared" in header


def test_shared_runtime_owner_lifetime_misuse_is_fail_closed() -> None:
    append = (ROOT / "device/tq_kv_append_htp.cpp").read_text()
    attention = (ROOT / "device/tq_decode_attention_htp.cpp").read_text()

    configure = append[append.index("tq_kv_append_htp_configure(") :]
    assert configure.index("has_active_runtime_borrowers()") < configure.index(
        "g_sessions.clear()"
    )

    shutdown = append[append.index("tq_kv_append_htp_shutdown(void)") :]
    assert shutdown.index("has_active_runtime_borrowers()") < shutdown.index(
        "teardown_append_runtime()"
    )
    assert "g_shutdown_pending = true" in shutdown

    release = append[append.index("tq_kv_append_htp_release_runtime(") :]
    assert "matched->runtime_borrowers == 0" in release
    assert release.index("--matched->runtime_borrowers") < release.index(
        "teardown_append_runtime()"
    )

    attention_shutdown = attention[
        attention.index("tq_decode_attention_htp_shutdown(void)") :
    ]
    assert attention_shutdown.index("g_sessions.clear()") < attention_shutdown.index(
        "release_shared_runtime_lease("
    )


def test_tq4_profile_k_decode_bucket_includes_sign_and_norm_reconstruction() -> None:
    source = (ROOT / "device/tq_decode_attention_fused_op.cpp").read_text()
    tq4 = source[source.index("tqDecodeAttentionTq4Impl(") :]
    apply_sign_and_norm = tq4.index(
        "tq_reconstruction_scale(key, k_signs_in, k_scale, head_dim);"
    )
    close_k_decode_bucket = tq4.index("tq_add_ticks(&profile[2], stage_started);")
    qk_dot = tq4.index("tq_dot(q, key, head_dim)")
    close_qk_bucket = tq4.index("tq_add_ticks(&profile[3], stage_started);")
    assert apply_sign_and_norm < close_k_decode_bucket < qk_dot < close_qk_bucket
    adapter = (ROOT / "device/tq_decode_attention_htp.cpp").read_text()
    runner = (ROOT / "device/runtime/turboquant_full_model.cpp").read_text()
    assert "call_profile[8] < component_ticks" in adapter
    assert "profile[8] < component_ticks" in runner


def test_attention_prepares_every_layer_slice_and_only_selects_at_execute() -> None:
    adapter = (ROOT / "device/tq_decode_attention_htp.cpp").read_text()
    kernel = (ROOT / "device/tq_decode_attention_fused_op.cpp").read_text()
    model = (ROOT / "device/tq_htp_decode_attention_model.cpp").read_text()

    prepare = adapter[adapter.index("bool prepare_buffers(") :]
    execute = adapter[adapter.index('extern "C" uint32_t tq_decode_attention_htp(') :]
    assert "for (uint32_t layer = 0; layer < buffer.num_layers; ++layer)" in prepare
    assert "packed_k_layer_handles" in prepare
    assert "packed_v_layer_handles" in prepare
    assert "k_metadata_layer_handles" in prepare
    assert "v_metadata_layer_handles" in prepare
    assert "register_layer_slices" in prepare
    assert "register_region(" not in execute
    assert "buffers.packed_k_layer_handles[actual_layer].get()" in execute
    assert "buffers.packed_v_layer_handles[actual_layer].get()" in execute
    assert "scalars[0] = 0" in execute
    assert "transform_sources" in execute  # actual invocation-layer constants
    assert "static uint32_t packed_dims[] = {1, TQ_ATTN_KV_HEADS" in model
    assert "k_layers != 1" in kernel
    assert "layer_i32 != 0" in kernel


def test_attention_stage_is_complete_or_absent_and_separate_from_append() -> None:
    attention = optional_attention_stage_files()
    append = optional_stage_files()
    assert attention
    assert attention.isdisjoint(append - {"libOpPkgExample_v81skel.so"})
    assert "kv_attention/libqnn_tqattn_fp16_decode.so" in attention
    assert "kv_attention/libqnn_tqattn_tq4_prefill_r128.so" in attention
    assert "kv_attention/attention_build_receipt.json" in attention


def _attention_receipt_stage(
    root: Path, *, profile: bool = False, capacity_mode: str = "active"
) -> dict[str, object]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "full_model.plan").write_text("audited plan\n")
    artifacts: dict[str, str] = {}
    for relative in optional_attention_stage_files():
        if not relative.endswith(".so"):
            continue
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"artifact:{path.name}".encode())
        artifacts[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = {
        "schema_version": 1,
        "profile_instrumented": profile,
        "plan": {
            "path": "/build/full_model.plan",
            "sha256": hashlib.sha256(
                (root / "full_model.plan").read_bytes()
            ).hexdigest(),
        },
        "geometry": {
            "layers": 2,
            "query_heads": 4,
            "kv_heads": 2,
            "head_dim": 8,
            "capacity_mode": capacity_mode,
            "fp16_capacity": 18,
            "tq4_capacity": 64 if capacity_mode == "plan" else 32,
            "row_shapes": [1, 16, 128],
        },
        "artifact_sha256": artifacts,
    }
    receipt_path = root / "kv_attention/attention_build_receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    return receipt


def test_attention_build_receipt_separates_canonical_and_profile_artifacts(
    tmp_path: Path,
) -> None:
    manifest = {
        "model": {
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
        },
        "schedule": {"prefill_tokens": 16, "decode_steps": 2},
        "device_kv_interface": {"max_tokens": 64},
    }
    receipt = _attention_receipt_stage(tmp_path)
    assert phase2_script._validate_attention_build_receipt(
        tmp_path, manifest, performance=False, kv_capacity="active"
    ) == receipt
    with pytest.raises(RuntimeError, match="does not match --performance"):
        phase2_script._validate_attention_build_receipt(
            tmp_path, manifest, performance=True, kv_capacity="active"
        )

    profile_stage = tmp_path / "profile"
    profile_receipt = _attention_receipt_stage(profile_stage, profile=True)
    assert phase2_script._validate_attention_build_receipt(
        profile_stage, manifest, performance=True, kv_capacity="active"
    ) == profile_receipt
    with pytest.raises(RuntimeError, match="does not match --performance"):
        phase2_script._validate_attention_build_receipt(
            profile_stage, manifest, performance=False, kv_capacity="active"
        )


def test_attention_build_receipt_rejects_capacity_plan_and_artifact_drift(
    tmp_path: Path,
) -> None:
    manifest = {
        "model": {
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
        },
        "schedule": {"prefill_tokens": 16, "decode_steps": 2},
        "device_kv_interface": {"max_tokens": 64},
    }
    _attention_receipt_stage(tmp_path, capacity_mode="active")
    with pytest.raises(RuntimeError, match="geometry/capacity"):
        phase2_script._validate_attention_build_receipt(
            tmp_path, manifest, performance=False, kv_capacity="plan"
        )
    artifact = tmp_path / "kv_attention/libqnn_tqattn_fp16_decode.so"
    artifact.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="differ from their build receipt"):
        phase2_script._validate_attention_build_receipt(
            tmp_path, manifest, performance=False, kv_capacity="active"
        )


def test_phase4_builder_encodes_smoke_acceptance_and_profile_split() -> None:
    source = SCRIPT.read_text()
    assert "same_policy_cpu_vs_htp_end_to_end_propagation" in source
    assert "profile_instrumented" in source
    assert "packed_k_load_decode_ticks" in source
    assert "one_layer_all_heads_one_graph_execute" in source
    assert "current_packed_direct_tiles" in source
    assert "row_shapes\": [1, 16, 128]" in source


def test_phase4_same_policy_comparator_passes_and_rejects(tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    values = np.linspace(-2.0, 2.0, 128, dtype=np.float32)
    for name in (
        "prefill_logits.f32",
        "prefill_layer_000_attention_context.f32",
        "prefill_layer_000_hidden.f32",
    ):
        values.tofile(reference / name)
        (values + np.float32(1.0e-5)).tofile(candidate / name)
    common = {
        "kv_mode": "fp16",
        "kv_store": "rpcmem",
        "kv_capacity": "active",
        "dump_intermediates": True,
        "device": {"serial": "S26"},
        "kv_append_backend": {"backend": "cpu"},
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "model": {
                    "id": "Qwen/Test",
                    "revision": "test-revision",
                    "num_hidden_layers": 1,
                    "num_attention_heads": 1,
                    "head_dim": 128,
                    "hidden_size": 128,
                    "vocab_size": 128,
                },
                "schedule": {"prefill_tokens": 1, "decode_steps": 0},
            }
        )
    )
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    common["provenance"] = {
        "manifest_canonical_sha256": "a" * 64,
        "manifest_file_sha256": manifest_sha,
        "stage_provenance_sha256": "b" * 64,
    }
    reference_metrics = tmp_path / "reference.json"
    candidate_metrics = tmp_path / "candidate.json"
    reference_log = tmp_path / "reference.log"
    candidate_log = tmp_path / "candidate.log"
    reference_log.write_text("reference runner log\n")
    candidate_log.write_text("candidate runner log\n")

    def provenance_with_log(path: Path) -> dict[str, object]:
        return {
            **common["provenance"],
            "runner_log": {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            },
        }

    def artifact_inventory(directory: Path) -> dict[str, object]:
        return {
            "outputs": {
                "prefill": {
                    "path": "prefill_logits.f32",
                    "bytes": (directory / "prefill_logits.f32").stat().st_size,
                    "sha256": hashlib.sha256(
                        (directory / "prefill_logits.f32").read_bytes()
                    ).hexdigest(),
                }
            },
            "intermediate_artifacts": {
                name: {
                    "bytes": (directory / name).stat().st_size,
                    "sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest(),
                }
                for name in (
                    "prefill_layer_000_attention_context.f32",
                    "prefill_layer_000_hidden.f32",
                )
            },
        }
    reference_metrics.write_text(
        json.dumps(
            {
                **common,
                **artifact_inventory(reference),
                "provenance": provenance_with_log(reference_log),
                "attention_backend": {"backend": "cpu"},
            }
        )
    )
    candidate_metrics.write_text(
        json.dumps(
            {
                **common,
                **artifact_inventory(candidate),
                "provenance": provenance_with_log(candidate_log),
                "attention_backend": {"backend": "htp"},
                "attention_shadow": {
                    "enabled": True,
                    "calls": 1,
                    "worst_relative_rms": 1.0e-6,
                    "minimum_cosine": 1.0,
                    "worst_normalized_max_abs": 1.2e-6,
                    "max_relative_rms_gate": 2.0e-4,
                    "min_cosine_gate": 0.999999,
                    "max_normalized_max_abs_gate": 5.0e-5,
                },
            }
        )
    )
    report = tmp_path / "pass.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "compare",
            "--reference-dir",
            str(reference),
            "--candidate-dir",
            str(candidate),
            "--reference-metrics",
            str(reference_metrics),
            "--candidate-metrics",
            str(candidate_metrics),
            "--manifest",
            str(manifest),
            "--gate-profile",
            "smoke",
            "--output",
            str(report),
        ],
        cwd=ROOT,
        check=True,
    )
    assert json.loads(report.read_text())["summary"]["passed"] is True

    reference_log.write_text("overwritten\n")
    stale_log = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "compare",
            "--reference-dir",
            str(reference),
            "--candidate-dir",
            str(candidate),
            "--reference-metrics",
            str(reference_metrics),
            "--candidate-metrics",
            str(candidate_metrics),
            "--manifest",
            str(manifest),
            "--gate-profile",
            "smoke",
            "--output",
            str(tmp_path / "stale-log.json"),
        ],
        cwd=ROOT,
        check=False,
    )
    assert stale_log.returncode != 0
    reference_log.write_text("reference runner log\n")

    candidate_document = json.loads(candidate_metrics.read_text())
    candidate_document["attention_shadow"]["worst_normalized_max_abs"] = 5.1e-5
    candidate_metrics.write_text(json.dumps(candidate_document))
    shadow_rejected = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "compare",
            "--reference-dir",
            str(reference),
            "--candidate-dir",
            str(candidate),
            "--reference-metrics",
            str(reference_metrics),
            "--candidate-metrics",
            str(candidate_metrics),
            "--manifest",
            str(manifest),
            "--gate-profile",
            "smoke",
            "--output",
            str(tmp_path / "shadow-fail.json"),
        ],
        cwd=ROOT,
        check=False,
    )
    assert shadow_rejected.returncode != 0
    candidate_document["attention_shadow"]["worst_normalized_max_abs"] = 1.2e-6
    candidate_metrics.write_text(json.dumps(candidate_document))

    (-values).tofile(candidate / "prefill_logits.f32")
    rejected = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "compare",
            "--reference-dir",
            str(reference),
            "--candidate-dir",
            str(candidate),
            "--reference-metrics",
            str(reference_metrics),
            "--candidate-metrics",
            str(candidate_metrics),
            "--manifest",
            str(manifest),
            "--gate-profile",
            "smoke",
            "--output",
            str(tmp_path / "fail.json"),
        ],
        cwd=ROOT,
        check=False,
    )
    assert rejected.returncode != 0


def test_4b_chunk_canary_comparator_is_bounded_and_ppl_ineligible(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    values = np.linspace(-1.0, 1.0, 128 * 4, dtype=np.float32)
    values.tofile(reference / "chunk_000_logits.f32")
    (values + np.float32(1.0e-6)).tofile(candidate / "chunk_000_logits.f32")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "model": {
                    "id": "Qwen/Qwen3-4B",
                    "revision": "test-revision",
                    "num_hidden_layers": 36,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "hidden_size": 2560,
                    "vocab_size": 4,
                },
                "schedule": {
                    "kind": "chunk_ppl_128",
                    "chunk_size": 128,
                    "chunks": 8,
                    "input_tokens": 1024,
                    "target_count": 1023,
                },
            },
            sort_keys=True,
        )
    )
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    reference_log = tmp_path / "reference.log"
    candidate_log = tmp_path / "candidate.log"
    reference_log.write_text("bounded CPU attention canary\n")
    candidate_log.write_text("bounded HTP attention canary\n")
    stage_sha = "b" * 64
    canary = {
        "profile": "chunk_canary_1",
        "source_profile": "chunk_ppl_128",
        "kv_mode": "fp16",
        "chunk_size": 128,
        "chunk_limit": 1,
        "input_tokens": 128,
        "diagnostic_target_count": 127,
        "ppl_eligible": False,
    }

    def metrics_document(
        directory: Path, log: Path, *, attention_backend: str
    ) -> dict[str, object]:
        htp = attention_backend == "htp"
        output = directory / "chunk_000_logits.f32"
        document = {
            "device": {"product_model": "SM-S948N", "soc_model": "SM8850"},
            "kv_mode": "fp16",
            "kv_store": "rpcmem",
            "kv_capacity": "active",
            "chunk_limit": 1,
            "diagnostic_only": True,
            "ppl_eligible": False,
            "dump_intermediates": False,
            "kv_append_backend": {
                "backend": "htp",
                "htp_append_calls": 36,
                "cpu_append_calls": 0,
                "adapter_graph_executes": 576,
                "kv_output_staging_copies": 0,
                "adapter_sessions_created": 1,
                "adapter_rejected_calls": 0,
                "host_fallback": False,
            },
            "attention_backend": {
                "backend": attention_backend,
                "htp_attention_calls": 36 if htp else 0,
                "cpu_attention_calls": 0 if htp else 36,
                "adapter_graph_executes": 36 if htp else 0,
                "kv_output_staging_copies": 0,
                "adapter_persistent_mem_registrations": 77 if htp else 0,
                "adapter_plane_reregistrations": 0,
                "host_fallback": False,
            },
            "device_execution": {
                "htp_calls": 253,
                "kv_commits": 36,
                "logits_steps": ["chunk_000"],
                "host_fallback": False,
                "chunk_canary": canary,
            },
            "outputs": {
                "chunk_000": {
                    "path": output.name,
                    "bytes": output.stat().st_size,
                    "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                }
            },
            "provenance": {
                "manifest_canonical_sha256": "a" * 64,
                "manifest_file_sha256": manifest_sha,
                "stage_provenance_sha256": stage_sha,
                "runner_log": {
                    "path": log.name,
                    "bytes": log.stat().st_size,
                    "sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
                },
            },
        }
        if htp:
            document["attention_shadow"] = {
                "enabled": True,
                "calls": 36,
                "worst_relative_rms": 1.0e-6,
                "minimum_cosine": 1.0,
                "worst_normalized_max_abs": 1.0e-6,
                "max_relative_rms_gate": 2.0e-4,
                "min_cosine_gate": 0.999999,
                "max_normalized_max_abs_gate": 5.0e-5,
            }
        return document

    reference_metrics = tmp_path / "reference.json"
    candidate_metrics = tmp_path / "candidate.json"
    reference_metrics.write_text(
        json.dumps(metrics_document(reference, reference_log, attention_backend="cpu"))
    )
    candidate_metrics.write_text(
        json.dumps(metrics_document(candidate, candidate_log, attention_backend="htp"))
    )

    def command(output: Path) -> list[str]:
        return [
            sys.executable,
            str(SCRIPT),
            "compare",
            "--reference-dir",
            str(reference),
            "--candidate-dir",
            str(candidate),
            "--reference-metrics",
            str(reference_metrics),
            "--candidate-metrics",
            str(candidate_metrics),
            "--manifest",
            str(manifest),
            "--gate-profile",
            "chunk-canary",
            "--output",
            str(output),
        ]

    report = tmp_path / "canary.json"
    subprocess.run(command(report), cwd=ROOT, check=True)
    result = json.loads(report.read_text())
    assert result["summary"]["passed"] is True
    assert result["gate_profile"] == "chunk-canary"
    assert result["ppl_eligible"] is False
    assert result["diagnostic_target_count"] == 127

    forged = json.loads(candidate_metrics.read_text())
    forged["ppl_eligible"] = True
    candidate_metrics.write_text(json.dumps(forged))
    assert subprocess.run(
        command(tmp_path / "forged.json"), cwd=ROOT, check=False
    ).returncode != 0

    counter_drift = metrics_document(
        candidate, candidate_log, attention_backend="htp"
    )
    counter_drift["kv_append_backend"]["adapter_graph_executes"] = 575
    candidate_metrics.write_text(json.dumps(counter_drift))
    assert subprocess.run(
        command(tmp_path / "counter-drift.json"), cwd=ROOT, check=False
    ).returncode != 0

    shadow_drift = metrics_document(
        candidate, candidate_log, attention_backend="htp"
    )
    shadow_drift["attention_shadow"]["calls"] = 35
    candidate_metrics.write_text(json.dumps(shadow_drift))
    assert subprocess.run(
        command(tmp_path / "shadow-drift.json"), cwd=ROOT, check=False
    ).returncode != 0


def _phase2_performance_fixture_module() -> ModuleType:
    path = ROOT / "tests/test_phase2_performance.py"
    spec = importlib.util.spec_from_file_location(
        "phase2_performance_fixture_for_phase4", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _profile_fixture(
    tmp_path: Path, *, policy: str = "fp16", current_mode_marker: bool = False
) -> tuple[Path, Path, Path, Path]:
    fixture = _phase2_performance_fixture_module()
    manifest_value = fixture._manifest()
    manifest_value["model"].update(
        {
            "id": "Qwen/Qwen3-1.7B",
            "revision": "test-revision",
        }
    )
    manifest_value["schedule"] = {
        "prefill_tokens": 16,
        "decode_steps": 2,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(manifest_value, sort_keys=True))

    pid = 4321
    persistent_registrations = 124 if policy == "fp16" else 248
    policy_label = "fp16" if policy == "fp16" else "tq4"
    profile_lines = [
        "ATTENTION_BACKEND_SUMMARY backend=htp htp_attention_calls=84 "
        "cpu_attention_calls=0 adapter_graph_executes=84 "
        "adapter_input_copies=84 adapter_input_copy_bytes=1048576 "
        "adapter_output_copies=84 adapter_output_copy_bytes=1048576 "
        "kv_output_staging_copies=0 adapter_sessions_created=1 "
        f"adapter_persistent_mem_registrations={persistent_registrations} "
        "adapter_plane_reregistrations=0 adapter_rejected_calls=0 "
        "dispatch=one_layer_all_heads dense_kv_materialization_bytes=0 "
        f"host_fallback=0 pid={pid}",
        "ATTENTION_BACKEND_TIMING backend=htp execute_ns=8400 "
        "input_copy_ns=840 transform_copy_ns=0 output_copy_ns=840 "
        f"mem_register_ns=140 total_ns=12600 pid={pid}",
        "PHASE4_ATTENTION_DSP_PROFILE backend=htp collect_performance=1 "
        "schema=1 qtimer_hz=19200000 packed_k_load_decode_ticks=30 "
        "qk_ticks=60 softmax_ticks=90 packed_v_load_decode_ticks=120 "
        f"pv_ticks=150 normalize_ticks=180 total_ticks=750 pid={pid}",
    ]
    for sequence_length in (16, 17, 18):
        profile_lines.append(
            "PHASE4_ATTENTION_SEQUENCE_BUCKET backend=htp "
            f"sequence_length={sequence_length} calls=28 execute_ns=2800 "
            "total_ns=4200 schema=1 qtimer_hz=19200000 "
            "packed_k_load_decode_ticks=10 qk_ticks=20 softmax_ticks=30 "
            "packed_v_load_decode_ticks=40 pv_ticks=50 normalize_ticks=60 "
            f"total_ticks=250 pid={pid}"
        )
    log = tmp_path / f"device_run.{policy}.htp_attention.log"
    performance_log = fixture._performance_log(
        manifest_value,
        pid=pid,
        policy=policy,
        decode_steps=2,
        attention_backend="htp",
    )
    if current_mode_marker:
        performance_log = performance_log.replace(
            "dump_intermediates=0 input_ids=",
            "dump_intermediates=0 cpu_attention_algorithm=two-pass "
            "attention_shadow_reference=two-pass "
            "attention_shadow_sequences=none input_ids=",
            1,
        )
    log.write_text(performance_log + "\n" + "\n".join(profile_lines) + "\n")

    stage_value = {
        "schema_version": 1,
        "files": {
            "turboquant_full_model": "1" * 64,
            "run_device.sh": "2" * 64,
            "kv_attention/attention_build_receipt.json": "3" * 64,
            "kv_attention/libOpPkgExample_arm.so": "4" * 64,
            "kv_attention/libOpPkgExample_v81skel.so": "5" * 64,
            f"kv_attention/libqnn_tqattn_{policy_label}_decode.so": "6" * 64,
            f"kv_attention/libqnn_tqattn_{policy_label}_prefill_r16.so": "7" * 64,
        },
    }
    stage = tmp_path / "stage_provenance.json"
    stage.write_text(json.dumps(stage_value, sort_keys=True))
    manifest_canonical = json.dumps(
        manifest_value, sort_keys=True, separators=(",", ":")
    ).encode()
    attention_summary = {
        "backend": "htp",
        "htp_attention_calls": 84,
        "cpu_attention_calls": 0,
        "adapter_graph_executes": 84,
        "adapter_input_copies": 84,
        "adapter_input_copy_bytes": 1048576,
        "adapter_output_copies": 84,
        "adapter_output_copy_bytes": 1048576,
        "kv_output_staging_copies": 0,
        "adapter_sessions_created": 1,
        "adapter_persistent_mem_registrations": persistent_registrations,
        "adapter_plane_reregistrations": 0,
        "adapter_rejected_calls": 0,
        "dispatch": "one_layer_all_heads",
        "dense_kv_materialization_bytes": 0,
        "host_fallback": False,
    }
    metrics_value = {
        "device": {"product_model": "SM-S948N", "soc_model": "SM8850"},
        "kv_mode": policy,
        "kv_store": "rpcmem",
        "kv_capacity": "active",
        "dump_intermediates": False,
        "performance": True,
        "decode_steps_override": None,
        "attention_backend": attention_summary,
        "device_execution": {
            "pid": pid,
            "kv_commits": 84,
            "host_fallback": False,
        },
        "provenance": {
            "manifest_file_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "manifest_canonical_sha256": hashlib.sha256(
                manifest_canonical
            ).hexdigest(),
            "stage_provenance_sha256": hashlib.sha256(stage.read_bytes()).hexdigest(),
            "stage_provenance": stage_value,
            "runner_log": {
                "path": log.name,
                "bytes": log.stat().st_size,
                "sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
            },
        },
    }
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(metrics_value, sort_keys=True))
    return log, metrics, manifest, stage


def _parse_profile_command(
    log: Path, metrics: Path, manifest: Path, stage: Path, output: Path
) -> list[str]:
    return [
        sys.executable,
        str(SCRIPT),
        "parse-profile",
        "--log",
        str(log),
        "--metrics",
        str(metrics),
        "--manifest",
        str(manifest),
        "--stage-provenance",
        str(stage),
        "--output",
        str(output),
    ]


def test_profile_parser_binds_evidence_and_reconciles_short_smoke(
    tmp_path: Path,
) -> None:
    log, metrics, manifest, stage = _profile_fixture(tmp_path)
    output = tmp_path / "profile.json"
    subprocess.run(
        _parse_profile_command(log, metrics, manifest, stage, output),
        cwd=ROOT,
        check=True,
    )
    result = json.loads(output.read_text())
    assert result["qtimer_hz"] == 19_200_000
    assert "not canonical 4B" in result["warning"]
    assert result["stages"]["total"]["ticks"] == 750
    assert result["sequence_buckets"][0]["sequence_length"] == 16
    assert result["sequence_buckets"][0]["mean_dispatch_execute_ns"] == 100
    assert result["sequence_buckets"][-1]["sequence_length"] == 18
    assert result["dispatch"]["graph_executes"] == 84
    assert result["memory_registration"]["plane_reregistrations"] == 0
    assert result["memory_registration"]["persistent_registrations"] == 124
    assert result["client_transfers"]["cpu_to_htp_bytes"] == 1048576
    assert result["end_to_end_latency"]["tpot_ns"] > 0
    assert result["end_to_end_latency"]["token_per_second"] > 0
    assert result["evidence"]["raw_log"]["sha256"] == hashlib.sha256(
        log.read_bytes()
    ).hexdigest()


def test_profile_parser_accepts_current_full_model_mode_marker(
    tmp_path: Path,
) -> None:
    log, metrics, manifest, stage = _profile_fixture(
        tmp_path, current_mode_marker=True
    )
    output = tmp_path / "current-mode-profile.json"
    subprocess.run(
        _parse_profile_command(log, metrics, manifest, stage, output),
        cwd=ROOT,
        check=True,
    )
    result = json.loads(output.read_text())
    assert result["policy"] == "fp16"
    assert result["dispatch"]["graph_executes"] == 84


def test_profile_parser_requires_tq4_per_layer_slice_registration_count(
    tmp_path: Path,
) -> None:
    log, metrics, manifest, stage = _profile_fixture(
        tmp_path, policy="tq4-lm-wht"
    )
    output = tmp_path / "tq4-profile.json"
    subprocess.run(
        _parse_profile_command(log, metrics, manifest, stage, output),
        cwd=ROOT,
        check=True,
    )
    result = json.loads(output.read_text())
    assert result["policy"] == "tq4-lm-wht"
    assert result["memory_registration"]["persistent_registrations"] == 248


@pytest.mark.parametrize(
    ("target", "old", "new"),
    (
        ("log", "schema=1 qtimer_hz=19200000", "schema=0 qtimer_hz=19200000"),
        ("log", "sequence_length=17 calls=28", "sequence_length=17 calls=27"),
        ("log", "qk_ticks=60 softmax_ticks=90", "qk_ticks=61 softmax_ticks=90"),
        ("metrics", '"adapter_graph_executes": 84', '"adapter_graph_executes": 83'),
        (
            "metrics",
            '"adapter_persistent_mem_registrations": 124',
            '"adapter_persistent_mem_registrations": 123',
        ),
        (
            "stage",
            '"turboquant_full_model": "111',
            '"turboquant_full_model": "011',
        ),
    ),
)
def test_profile_parser_fails_closed_on_evidence_or_reconciliation_drift(
    tmp_path: Path, target: str, old: str, new: str
) -> None:
    log, metrics, manifest, stage = _profile_fixture(tmp_path)
    paths = {"log": log, "metrics": metrics, "stage": stage}
    path = paths[target]
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))
    if target == "log":
        # Preserve the outer evidence binding so the deeper DSP/bucket
        # reconciliation check is what rejects the tampered marker.
        metrics_value = json.loads(metrics.read_text())
        metrics_value["provenance"]["runner_log"].update(
            {
                "bytes": log.stat().st_size,
                "sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
            }
        )
        metrics.write_text(json.dumps(metrics_value, sort_keys=True))
    rejected = subprocess.run(
        _parse_profile_command(
            log, metrics, manifest, stage, tmp_path / "rejected.json"
        ),
        cwd=ROOT,
        check=False,
    )
    assert rejected.returncode != 0


def test_profile_parser_rejects_4b_as_smoke_profile_scope(tmp_path: Path) -> None:
    log, metrics, manifest, stage = _profile_fixture(tmp_path)
    manifest_value = json.loads(manifest.read_text())
    manifest_value["model"]["id"] = "Qwen/Qwen3-4B"
    manifest_value["model"]["num_hidden_layers"] = 36
    manifest.write_text(json.dumps(manifest_value, sort_keys=True))
    rejected = subprocess.run(
        _parse_profile_command(
            log, metrics, manifest, stage, tmp_path / "rejected-4b.json"
        ),
        cwd=ROOT,
        check=False,
    )
    assert rejected.returncode != 0


def test_authoritative_phase4_receipt_binds_repo_evidence() -> None:
    receipt = json.loads(
        (ROOT / "benchmarks/qwen3-4b-phase4-htp-attention.json").read_text()
    )
    assert receipt["status"] in ("PASS_HARDWARE", "SUBSTANTIALLY_DONE")
    assert receipt["results"]["fp16"]["correctness"]["passed"] is True
    assert receipt["results"]["fp16"]["same_invocation_shadow"]["passed"] is True
    assert (
        receipt["results"]["tq4_lm_wht"]["same_invocation_shadow"]["passed"]
        is True
    )
    assert receipt["implementation_contract"]["correctness_gate"] == (
        "B_cpu_packed_online_vs_C_htp_packed_online"
    )
    assert receipt["implementation_contract"]["recurrence_diagnostic"] == (
        "A_cpu_two_pass_vs_B_cpu_packed_online"
    )
    assert receipt["implementation_contract"]["combined_diagnostic"] == (
        "A_cpu_two_pass_vs_C_htp_packed_online"
    )
    qwen4b = receipt["evidence"]["qwen3_4b"]
    for key in (
        "fp16_cpu_packed_online_attention_ppl",
        "fp16_recurrence_plus_backend_comparison",
        "fp16_backend_only_comparison",
        "tq4_cpu_packed_online_attention_ppl",
        "tq4_recurrence_plus_backend_comparison",
        "tq4_backend_only_comparison",
    ):
        assert key in qwen4b
    tq4_passed = receipt["results"]["tq4_lm_wht"]["correctness"]["passed"]
    assert (receipt["status"] == "PASS_HARDWARE") is tq4_passed
    if tq4_passed:
        assert receipt["phase_verdict"]["phase4b_tq4"] == "PASS_HARDWARE"
        assert receipt["phase_verdict"]["overall"] == "PASS_HARDWARE"

    bound: list[dict[str, str]] = [
        receipt["negative_control"],
        receipt["fault_retry"],
        receipt["positive_evidence"],
        *[
            value
            for value in qwen4b.values()
            if isinstance(value, dict)
        ],
        *receipt["evidence"]["qwen3_1_7b_diagnostics"].values(),
    ]
    for evidence in bound:
        path = ROOT / evidence.get("path", evidence.get("repo_path", ""))
        assert path.is_file(), evidence
        assert hashlib.sha256(path.read_bytes()).hexdigest() == evidence["sha256"]

    negative = json.loads(
        (ROOT / "benchmarks/qwen3-4b-phase4-negative-control.json").read_text()
    )
    assert negative["evidence"]["stage_provenance"]["sha256"] == qwen4b[
        "stage_provenance_sha256"
    ]
    raw_log = ROOT / negative["evidence"]["raw_log"]["repo_path"]
    assert raw_log.stat().st_size == negative["evidence"]["raw_log"]["bytes"]
    assert (
        hashlib.sha256(raw_log.read_bytes()).hexdigest()
        == negative["evidence"]["raw_log"]["sha256"]
    )

    fault_retry = json.loads(
        (ROOT / "benchmarks/phase4_attention_fault_retry_receipt.json").read_text()
    )
    assert fault_retry["status"] == "PASS_HARDWARE"


def test_attention_summary_is_rederived_not_trusted() -> None:
    line = (
        "ATTENTION_BACKEND_SUMMARY backend=htp htp_attention_calls=224 "
        "cpu_attention_calls=0 adapter_graph_executes=224 "
        "adapter_input_copies=224 adapter_input_copy_bytes=1048576 "
        "adapter_output_copies=224 adapter_output_copy_bytes=1048576 "
        "kv_output_staging_copies=0 adapter_sessions_created=1 "
        "adapter_persistent_mem_registrations=18 "
        "adapter_plane_reregistrations=0 adapter_rejected_calls=0 "
        "dispatch=one_layer_all_heads dense_kv_materialization_bytes=0 "
        "host_fallback=0 pid=9\n"
    )
    parsed = phase2_script._parse_attention_backend_summary(
        line, expected_backend="htp", execution={"kv_commits": 224}
    )
    assert parsed["adapter_graph_executes"] == 224
    with pytest.raises(RuntimeError, match="counters differ"):
        phase2_script._parse_attention_backend_summary(
            line.replace("adapter_graph_executes=224", "adapter_graph_executes=223"),
            expected_backend="htp",
            execution={"kv_commits": 224},
        )
    with pytest.raises(RuntimeError, match="exactly one"):
        phase2_script._parse_attention_backend_summary(
            "", expected_backend="htp", execution={"kv_commits": 224}
        )
