"""Kernel overlays require complete, hash-bound numeric execution evidence."""
import copy
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest

from scripts.runtime import htp_adapter
from scripts.validation import decode_benchmark as benchmark
from test_decode_metrics import evidence
from test_decode_report import measured_case
from turboquant_qnn.runtime.decode_metrics import parse_decode_metrics


def package_contract():
    return {
        "source_sha256": {
            "tq_decoder_resident_op.cpp": "old-decoder",
            "tq_decode_attention_fused_op.cpp": "old-attention",
            "tq_kv_encode_append_allhead_op.cpp": "unchanged-codec",
            "tq_tq4_raw_kernels.h": "unchanged-abi",
        },
        "compile_definitions": {
            "TQ_PREFILL_REUSE": 0,
            "TQ_EA_DDR_ONLY": 1,
            "TQ_USE_TENSOR_PROPERTIES": 1,
        },
    }


def test_prefill_scope_permits_only_its_sources_and_defines():
    original = package_contract()
    updated = copy.deepcopy(original)
    updated["source_sha256"]["tq_decoder_resident_op.cpp"] = "new-decoder"
    updated["compile_definitions"].update(TQ_PREFILL_REUSE=1, TQ_PREFILL_FAST=1)
    benchmark.validate_package_delta(original, updated, "prefill")
    # An explicitly disabled new option is backward compatible, provided the
    # underlying attention source itself has not changed.
    updated["compile_definitions"]["TQ_ATTN_HVX_RECON"] = 0
    benchmark.validate_package_delta(original, updated, "prefill")


def test_attention_source_change_requires_explicit_broader_scope():
    original = package_contract()
    updated = copy.deepcopy(original)
    updated["source_sha256"]["tq_decode_attention_fused_op.cpp"] = "new-attention"
    updated["compile_definitions"]["TQ_ATTN_HVX_RECON"] = 1
    with pytest.raises(ValueError, match="outside"):
        benchmark.validate_package_delta(original, updated, "prefill")
    benchmark.validate_package_delta(original, updated, "packed-reconstruction")


@pytest.mark.parametrize("scope", ["prefill", "packed-reconstruction"])
@pytest.mark.parametrize("field,name", [
    ("source_sha256", "tq_kv_encode_append_allhead_op.cpp"),
    ("source_sha256", "tq_tq4_raw_kernels.h"),
    ("compile_definitions", "TQ_EA_DDR_ONLY"),
    ("compile_definitions", "TQ_USE_TENSOR_PROPERTIES"),
])
def test_overlay_cannot_change_codec_abi_or_memory_contract(scope, field, name):
    original = package_contract()
    updated = copy.deepcopy(original)
    updated[field][name] = "changed" if field == "source_sha256" else 0
    with pytest.raises(ValueError, match="outside"):
        benchmark.validate_package_delta(original, updated, scope)


def test_unknown_overlay_scope_rejected():
    with pytest.raises(ValueError, match="unknown"):
        benchmark.validate_package_delta(package_contract(), package_contract(), "all")


@pytest.mark.parametrize("options,match", [
    ({"prefill_kernel_mode": "scalar", "prefill_fast": True}, "requires"),
    ({"prefill_kernel_mode": "unknown"}, "prefill kernel mode"),
    ({"attention_reconstruction_mode": "unknown"}, "attention reconstruction mode"),
    ({"attention_row_block": 3}, "attention row block"),
])
def test_invalid_builder_options_fail_before_build(tmp_path, options, match):
    with pytest.raises(ValueError, match=match):
        htp_adapter.build_package(SimpleNamespace(**options), tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


def test_package_only_does_not_rebuild_models(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(htp_adapter, "read_plan", lambda path: {})
    monkeypatch.setattr(htp_adapter, "build_package", lambda args, out: calls.append("package"))
    monkeypatch.setattr(htp_adapter, "build_models", lambda *args: pytest.fail("model rebuild"))
    htp_adapter.build_adapter(SimpleNamespace(plan=tmp_path/"full_model.plan", output_dir=tmp_path/"overlay",
                                              force=False, package_only=True))
    assert calls == ["package"]


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def write_numeric_case(directory, receipt, runner_sha, package_sha):
    directory.mkdir()
    log = evidence().replace("diagnostic_logits=0", "diagnostic_logits=1")
    (directory / "native.log").write_text(log)
    settings = {
        "stage_receipt": receipt,
        "runner_sha256": runner_sha,
        "runtime_package": {"receipt_sha256": package_sha},
        "measurement_settings": {
            "generated_tokens": 3, "warmup_runs": 0, "warmup_generated_tokens": 3,
            "measurement_runs": 1, "diagnostic_logits": True, "profile": False,
            "runner_args": ["--graph-residency", "retained"],
        },
    }
    write_json(directory / "settings.json", settings)
    (directory / "ar_000_tokens.i32").write_bytes(struct.pack("<iii", 10, 11, 12))
    (directory / "ar_000_kv.bin").write_bytes(b"complete-kv-allocation")
    for index in range(3):
        (directory / f"ar_000_token_{index:03d}_logits.f32").write_bytes(
            struct.pack("<ff", float(index), float(index + 1)))
    metric = parse_decode_metrics(log)
    metric["evidence"] = {path.name: benchmark.sha256(path)
                          for path in directory.iterdir() if path.is_file()}
    write_json(directory / "metrics.json", metric)
    return metric


@pytest.fixture
def parity_case(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    write_json(package / "op_package_build_receipt.json", package_contract())
    receipt = {
        "plan": "decoder-layer-fused-encode-attention",
        "model": {"id": "Qwen/Qwen3-1.7B", "num_hidden_layers": 28},
        "source_manifest_sha256": "source-sha", "prefill_tokens": 128, "capacity": 1024,
        "files": {"input_ids.i32": {"sha256": "prompt-sha"}},
    }
    runner_sha = "runner-sha"
    reference = tmp_path / "reference"
    write_numeric_case(reference, receipt, "control-runner", "control-package")
    source = tmp_path / "candidate"
    metric = write_numeric_case(source, receipt, runner_sha,
                                benchmark.sha256(package / "op_package_build_receipt.json"))
    metric.update(reference_logits_kv_byte_exact=True, reference_tokens_checked=3,
                  numeric_reference={"path": str(reference),
                                     "metrics_sha256": benchmark.sha256(reference / "metrics.json")})
    write_json(source / "metrics.json", metric)
    args = SimpleNamespace(
        runtime_kernel_scope="packed-reconstruction", runtime_package_dir=package,
        kernel_parity_result=source, diagnostic_logits=False, reference=None,
        runner_args=["--graph-residency", "retained"], generated_tokens=128,
    )
    return SimpleNamespace(args=args, receipt=receipt, runner_sha=runner_sha,
                           source=source, reference=reference, package=package)


def check(case):
    benchmark.validate_kernel_timing_gate(case.args, case.receipt, case.runner_sha)


def refresh_file_hash(directory, name):
    metric = read_json(directory / "metrics.json")
    metric["evidence"][name] = benchmark.sha256(directory / name)
    write_json(directory / "metrics.json", metric)


def test_complete_matching_numeric_evidence_allows_timing(parity_case):
    check(parity_case)


def test_timing_gate_returns_hash_bound_provenance(parity_case):
    result = benchmark.validate_kernel_timing_gate(
        parity_case.args, parity_case.receipt, parity_case.runner_sha)
    assert result == {
        "path": str(parity_case.source.resolve()),
        "metrics_sha256": benchmark.sha256(parity_case.source / "metrics.json"),
    }


def test_parity_receipt_changed_during_validation_rejected(parity_case, monkeypatch):
    original = benchmark.read_numeric_evidence

    def change_after_read(directory):
        result = original(directory)
        if directory == parity_case.source:
            metric = read_json(directory / "metrics.json")
            metric["changed_after_validation_started"] = True
            write_json(directory / "metrics.json", metric)
        return result

    monkeypatch.setattr(benchmark, "read_numeric_evidence", change_after_read)
    with pytest.raises(ValueError, match="during validation"):
        check(parity_case)


@pytest.mark.parametrize("option,value", [("--current-slot-registration", "rolling"),
    ("--mem-registration", "batched"), ("--graph-retain-count", "4")])
def test_eager_parity_does_not_authorize_a_different_runtime_policy(parity_case, option, value):
    parity_case.args.runner_args += [option, value]
    with pytest.raises(ValueError, match="bind"):
        check(parity_case)


def test_explicit_default_policy_matches_omitted_default(parity_case):
    parity_case.args.runner_args += ["--current-slot-registration", "eager"]
    check(parity_case)


def test_settings_only_forged_pass_is_rejected(parity_case):
    metric = read_json(parity_case.source / "metrics.json")
    metric["evidence"] = {"settings.json": metric["evidence"]["settings.json"]}
    write_json(parity_case.source / "metrics.json", metric)
    with pytest.raises(ValueError):
        check(parity_case)


@pytest.mark.parametrize("name", [
    "native.log", "settings.json", "ar_000_tokens.i32", "ar_000_kv.bin",
    "ar_000_token_000_logits.f32", "ar_000_token_002_logits.f32",
])
def test_every_numeric_artifact_must_be_hash_bound(parity_case, name):
    metric = read_json(parity_case.source / "metrics.json")
    del metric["evidence"][name]
    write_json(parity_case.source / "metrics.json", metric)
    with pytest.raises(ValueError):
        check(parity_case)


@pytest.mark.parametrize("field,value", [
    ("timing_eligible", True), ("reference_logits_kv_byte_exact", False),
    ("reference_tokens_checked", 2), ("reference_tokens_checked", 99),
    ("schema_version", 999),
])
def test_derived_summary_tampering_is_rejected(parity_case, field, value):
    metric = read_json(parity_case.source / "metrics.json")
    metric[field] = value
    write_json(parity_case.source / "metrics.json", metric)
    with pytest.raises(ValueError):
        check(parity_case)


def test_rehashed_native_log_must_still_match_stored_metrics(parity_case):
    path = parity_case.source / "native.log"
    path.write_text(path.read_text().replace("pid=17", "pid=18"))
    refresh_file_hash(parity_case.source, path.name)
    with pytest.raises(ValueError):
        check(parity_case)


@pytest.mark.parametrize("binding", ["runner", "stage", "package"])
def test_timing_candidate_must_match_tested_identity(parity_case, binding):
    if binding == "runner":
        parity_case.runner_sha = "different-runner"
    elif binding == "stage":
        parity_case.receipt = {**parity_case.receipt, "capacity": 2048}
    else:
        write_json(parity_case.package / "op_package_build_receipt.json", {"different": True})
    with pytest.raises(ValueError):
        check(parity_case)


@pytest.mark.parametrize("directory", ["source", "reference"])
@pytest.mark.parametrize("name", ["ar_000_kv.bin", "ar_000_token_002_logits.f32"])
def test_changed_numeric_file_rejected(parity_case, directory, name):
    target = getattr(parity_case, directory) / name
    target.write_bytes(target.read_bytes() + b"changed")
    with pytest.raises(ValueError):
        check(parity_case)


@pytest.mark.parametrize("name", ["ar_000_kv.bin", "ar_000_token_002_logits.f32"])
def test_rehashed_candidate_must_still_equal_numeric_reference(parity_case, name):
    target = parity_case.source / name
    target.write_bytes(target.read_bytes() + b"changed")
    refresh_file_hash(parity_case.source, name)
    with pytest.raises(ValueError):
        check(parity_case)


def test_missing_numeric_reference_binding_rejected(parity_case):
    metric = read_json(parity_case.source / "metrics.json")
    del metric["numeric_reference"]
    write_json(parity_case.source / "metrics.json", metric)
    with pytest.raises(ValueError):
        check(parity_case)


def test_modified_reference_receipt_rejected(parity_case):
    metric = read_json(parity_case.reference / "metrics.json")
    metric["unrelated_edit"] = True
    write_json(parity_case.reference / "metrics.json", metric)
    with pytest.raises(ValueError):
        check(parity_case)


def test_diagnostic_requires_reference_but_not_prior_candidate(parity_case):
    parity_case.args.diagnostic_logits = True
    parity_case.args.kernel_parity_result = None
    with pytest.raises(ValueError, match="reference"):
        check(parity_case)
    parity_case.args.reference = parity_case.reference
    check(parity_case)


def test_packed_kernel_timing_requires_package_and_prior_parity(parity_case):
    parity_case.args.kernel_parity_result = None
    with pytest.raises(ValueError, match="parity"):
        check(parity_case)
    parity_case.args.runtime_package_dir = None
    with pytest.raises(ValueError, match="package"):
        check(parity_case)


def profile_mode(**overrides):
    args = dict(profile=True, diagnostic_logits=False, warmup_runs=1,
                warmup_generated_tokens=3, measurement_runs=1, generated_tokens=128,
                reference=Path("unprofiled-128"))
    args.update(overrides)
    return SimpleNamespace(**args)


def test_profiled_long_workload_does_not_require_logit_dump():
    benchmark.validate_benchmark_mode(profile_mode(), "decoder-layer-fused-encode-attention")


@pytest.mark.parametrize("overrides", [
    {"diagnostic_logits": True}, {"warmup_runs": 0}, {"measurement_runs": 2}, {"reference": None},
])
def test_profile_workload_and_numeric_diagnostic_modes_remain_distinct(overrides):
    with pytest.raises(ValueError):
        benchmark.validate_benchmark_mode(profile_mode(**overrides), "decoder-layer-fused-encode-attention")


def test_existing_short_profiled_numeric_diagnostic_remains_valid():
    benchmark.validate_benchmark_mode(
        profile_mode(diagnostic_logits=True, warmup_runs=0, generated_tokens=3),
        "decoder-layer-fused-encode-attention")


def test_layer_layer_cannot_claim_integrated_qnn_profile_coverage():
    with pytest.raises(ValueError, match="integrated"):
        benchmark.validate_benchmark_mode(profile_mode(), "layer-layer")


def test_profiled_long_workload_requires_separate_numeric_gate_even_in_prefill_scope(parity_case):
    parity_case.args.profile = True
    parity_case.args.runtime_kernel_scope = "prefill"
    parity_case.args.kernel_parity_result = None
    with pytest.raises(ValueError, match="parity"):
        check(parity_case)


def profile_schedule():
    metrics = parse_decode_metrics(evidence(warmups=1), profiling=True)
    invocations = []
    for run in metrics["runs"]:
        for token in run["tokens"]:
            for layer in range(28):
                invocations.append({"layer": layer, "rows": token["rows"], "position": token["position"],
                                    "sequence_length": token["sequence_length"],
                                    "graph_ns": 17 if layer < 27 else 41, "collection_ns": 3})
    return {"invocation_count": len(invocations), "invocations": invocations}, metrics


def test_qnn_profile_coverage_maps_warmup_and_measured_tokens():
    profile, metrics = profile_schedule()
    result = benchmark.validate_profile_coverage(profile, metrics)
    assert result["autoregressive"] == {
        "warmup_invocations": 84, "measured_invocations": 84,
        "measured_prefill_invocations": 28, "measured_decode_invocations": 56,
        "measured_graph_wall_ns_total": 1500, "measured_collection_ns_total": 252,
    }
    assert result["invocations"][0]["warmup"] is True
    assert result["invocations"][84]["warmup"] is False
    assert result["invocations"][84]["iteration"] == 1
    assert result["invocations"][-1]["token_index"] == 2


@pytest.mark.parametrize("mutation", ["count", "missing", "layer", "position", "rows", "graph_ns"])
def test_qnn_profile_coverage_rejects_incomplete_or_misaligned_schedule(mutation):
    profile, metrics = profile_schedule()
    if mutation == "count":
        profile["invocation_count"] -= 1
    elif mutation == "missing":
        profile["invocations"].pop()
    else:
        profile["invocations"][85][mutation] += 1
    with pytest.raises(ValueError, match="profile"):
        benchmark.validate_profile_coverage(profile, metrics)


@pytest.fixture
def profile_reference_case(measured_case):
    package = measured_case / "package"
    package.mkdir()
    write_json(package / "op_package_build_receipt.json", package_contract())
    settings_path = measured_case / "settings.json"
    settings = read_json(settings_path)
    settings["runtime_package"] = {
        "receipt_sha256": benchmark.sha256(package / "op_package_build_receipt.json"),
        "receipt": package_contract(),
    }
    settings["measurement_settings"]["runner_args"] = ["--graph-residency", "retained"]
    write_json(settings_path, settings)
    refresh_file_hash(measured_case, "settings.json")
    args = profile_mode(generated_tokens=3, reference=measured_case, runtime_package_dir=package,
                        runner_args=["--graph-residency", "retained"],
                        max_ap=35, max_battery=32.5, max_skin=34)
    return SimpleNamespace(args=args, receipt=settings["stage_receipt"], runner_sha=settings["runner_sha256"])


def test_profile_pairs_with_complete_identical_unprofiled_workload(profile_reference_case):
    case = profile_reference_case
    result = benchmark.validate_profile_reference(case.args, case.receipt, case.runner_sha)
    assert result == {"path": str(case.args.reference.resolve()),
                      "metrics_sha256": benchmark.sha256(case.args.reference / "metrics.json")}


@pytest.mark.parametrize("mutation", ["workload", "policy", "thermal", "runner", "stage", "package"])
def test_profile_pairing_rejects_confounded_reference(profile_reference_case, mutation):
    case = profile_reference_case
    if mutation == "workload":
        case.args.generated_tokens = 128
    elif mutation == "policy":
        case.args.runner_args += ["--current-slot-registration", "rolling"]
    elif mutation == "thermal":
        case.args.max_ap = 36
    elif mutation == "runner":
        case.runner_sha = "other-runner"
    elif mutation == "stage":
        case.receipt = {**case.receipt, "modified": True}
    else:
        write_json(case.args.runtime_package_dir / "op_package_build_receipt.json", {"changed": True})
    with pytest.raises(ValueError, match="profile"):
        benchmark.validate_profile_reference(case.args, case.receipt, case.runner_sha)


def diagnostic_contracts():
    """The measured HVX/REUSE baseline predates explicit ROW4/diagnostic=0."""
    original = package_contract()
    original.update(profile_instrumented=False, decoder_attention_memory="ddr",
                    prefill_kernel_mode="reuse", attention_reconstruction_mode="hvx",
                    prefill_fast=False)
    original["source_sha256"].update({
        "tq_encode_append_attention_state_op.cpp": "old-state",
        "tq_encode_append_attention_chunk.xml": "unchanged-chunk-signature",
        "turboquant_custom_op_api.h": "unchanged-public-abi",
    })
    original["compile_definitions"].update(TQ_PREFILL_REUSE=1, TQ_PREFILL_FAST=0,
                                           TQ_ATTN_HVX_RECON=1)
    updated = copy.deepcopy(original)
    updated.update(kernel_diagnostic=True, kernel_diagnostic_transport="farf-v2", attention_row_block=4)
    updated["source_sha256"].update({
        "tq_decode_attention_fused_op.cpp": "diagnostic-attention",
        "tq_encode_append_attention_state_op.cpp": "diagnostic-state",
        "tq_kernel_diagnostic.h": "new-diagnostic-header",
    })
    updated["compile_definitions"].update(TQ_KERNEL_DIAGNOSTIC=1, TQ_ATTN_ROW_BLOCK=4)
    return original, updated


def check_diagnostic_identity(original, updated):
    benchmark.validate_profile_package_identity(
        {"receipt_sha256": "new-package", "receipt": updated},
        {"receipt_sha256": "old-package", "receipt": original},
        kernel_diagnostic=True)


@pytest.mark.parametrize("scope", ["prefill", "packed-reconstruction"])
def test_ordinary_overlay_accepts_only_default_off_diagnostic_definition(scope):
    original = package_contract()
    updated = copy.deepcopy(original)
    updated["compile_definitions"]["TQ_KERNEL_DIAGNOSTIC"] = 0
    benchmark.validate_package_delta(original, updated, scope)
    updated["compile_definitions"]["TQ_KERNEL_DIAGNOSTIC"] = 1
    with pytest.raises(ValueError, match="outside"):
        benchmark.validate_package_delta(original, updated, scope)


@pytest.mark.parametrize("scope", ["prefill", "packed-reconstruction"])
@pytest.mark.parametrize("source", ["tq_encode_append_attention_state_op.cpp", "tq_kernel_diagnostic.h"])
def test_diagnostic_source_changes_require_explicit_diagnostic_scope(scope, source):
    original = package_contract()
    updated = copy.deepcopy(original)
    updated["compile_definitions"]["TQ_KERNEL_DIAGNOSTIC"] = 0
    updated["source_sha256"][source] = "changed-even-if-default-disabled"
    with pytest.raises(ValueError, match="outside"):
        benchmark.validate_package_delta(original, updated, scope)


@pytest.mark.parametrize("explicit_defaults", [False, True])
def test_kernel_diagnostic_preserves_baseline_and_legacy_default_contract(explicit_defaults):
    original, updated = diagnostic_contracts()
    if explicit_defaults:
        original["kernel_diagnostic"] = False
        original["attention_row_block"] = 4
        original["compile_definitions"].update(TQ_KERNEL_DIAGNOSTIC=0, TQ_ATTN_ROW_BLOCK=4)
    benchmark.validate_package_delta(original, updated, "kernel-diagnostic")
    check_diagnostic_identity(original, updated)


@pytest.mark.parametrize("define,value", [
    ("TQ_PREFILL_REUSE", 0), ("TQ_PREFILL_FAST", 1),
    ("TQ_ATTN_HVX_RECON", 0), ("TQ_ATTN_ROW_BLOCK", 8),
])
def test_kernel_diagnostic_cannot_change_baseline_arithmetic(define, value):
    original, updated = diagnostic_contracts()
    updated["compile_definitions"][define] = value
    with pytest.raises(ValueError, match="arithmetic"):
        check_diagnostic_identity(original, updated)


@pytest.mark.parametrize("field,name", [
    ("source_sha256", "tq_kv_encode_append_allhead_op.cpp"),
    ("source_sha256", "tq_tq4_raw_kernels.h"),
    ("source_sha256", "tq_encode_append_attention_chunk.xml"),
    ("source_sha256", "turboquant_custom_op_api.h"),
    ("compile_definitions", "TQ_EA_DDR_ONLY"),
    ("compile_definitions", "TQ_USE_TENSOR_PROPERTIES"),
])
def test_kernel_diagnostic_keeps_codec_chunk_abi_and_memory_immutable(field, name):
    original, updated = diagnostic_contracts()
    updated[field][name] = "changed" if field == "source_sha256" else 0
    with pytest.raises(ValueError, match="outside"):
        check_diagnostic_identity(original, updated)


def test_kernel_diagnostic_cannot_change_resident_decoder_source():
    original, updated = diagnostic_contracts()
    updated["source_sha256"]["tq_decoder_resident_op.cpp"] = "changed-resident"
    with pytest.raises(ValueError, match="resident decoder source"):
        check_diagnostic_identity(original, updated)


@pytest.mark.parametrize("name,value", [
    ("decoder_attention_memory", "vtcm"), ("prefill_kernel_mode", "scalar"),
    ("attention_reconstruction_mode", "scalar"), ("prefill_fast", True),
])
def test_kernel_diagnostic_cannot_change_package_configuration(name, value):
    original, updated = diagnostic_contracts()
    updated[name] = value
    with pytest.raises(ValueError, match="package configuration"):
        check_diagnostic_identity(original, updated)


@pytest.mark.parametrize("mutation", ["missing-enabled-metadata", "disabled-define", "legacy-profile"])
def test_kernel_diagnostic_requires_consistent_side_channel_receipt(mutation):
    original, updated = diagnostic_contracts()
    if mutation == "missing-enabled-metadata":
        updated.pop("kernel_diagnostic")
    elif mutation == "disabled-define":
        updated["compile_definitions"]["TQ_KERNEL_DIAGNOSTIC"] = 0
    else:
        updated["profile_instrumented"] = True
    with pytest.raises(ValueError, match="side-channel"):
        check_diagnostic_identity(original, updated)


@pytest.mark.parametrize("mutation", ["metadata", "legacy-profile", "enabled-define"])
def test_kernel_diagnostic_reference_must_really_be_uninstrumented(mutation):
    original, updated = diagnostic_contracts()
    if mutation == "metadata":
        original["kernel_diagnostic"] = True
    elif mutation == "legacy-profile":
        original["profile_instrumented"] = True
    else:
        original["compile_definitions"]["TQ_KERNEL_DIAGNOSTIC"] = 1
    with pytest.raises(ValueError, match="uninstrumented"):
        check_diagnostic_identity(original, updated)


@pytest.mark.parametrize("scope,profile", [
    ("prefill", False), ("prefill", True),
    ("packed-reconstruction", False), ("packed-reconstruction", True),
    ("kernel-diagnostic", False),
])
@pytest.mark.parametrize("enabled_marker", ["both", "metadata-only", "define-only"])
def test_enabled_kernel_diagnostic_cannot_escape_explicit_profile_scope(
        tmp_path, monkeypatch, scope, profile, enabled_marker):
    original, updated = diagnostic_contracts()
    if enabled_marker == "metadata-only":
        updated["compile_definitions"].pop("TQ_KERNEL_DIAGNOSTIC")
    elif enabled_marker == "define-only":
        updated.pop("kernel_diagnostic")
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    base.mkdir()
    candidate.mkdir()
    names = ("libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so")
    original["artifact_sha256"] = {name: "bound-stage-artifact" for name in names}
    write_json(base / "op_package_build_receipt.json", original)
    write_json(candidate / "op_package_build_receipt.json", updated)
    receipt = {"remote_dir": "/device/immutable-stage", "files": {
        "kv_attention/" + name: {"sha256": "bound-stage-artifact"} for name in names}}
    args = SimpleNamespace(runtime_package_dir=candidate, base_package_dir=base,
                           runtime_kernel_scope=scope, profile=profile)
    monkeypatch.setattr(benchmark, "shell", lambda *a: pytest.fail("unexpected device access"))
    with pytest.raises(ValueError, match="explicit scope and --profile"):
        benchmark.package_overlay(args, receipt)


def test_builder_cannot_combine_signature_changing_and_side_channel_profiles(tmp_path):
    with pytest.raises(ValueError, match="legacy --profile"):
        htp_adapter.build_package(SimpleNamespace(kernel_diagnostic=True, profile=True), tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


@pytest.fixture
def kernel_timer_parity_case(parity_case):
    # Use complete real-schema raw QNN/AR records with synthetic clocks. This
    # exercises the actual parser, never a monkeypatched "coverage=True" stub.
    from test_kernel_diagnostic_parser import logs, farf_lines
    native, profile, records = logs(warmups=0)
    native = native.replace("diagnostic_logits=0", "diagnostic_logits=1")
    case = parity_case
    case.args.runtime_kernel_scope = "kernel-diagnostic"
    case.args.profile = True
    write_json(case.package / "op_package_build_receipt.json", diagnostic_contracts()[1])
    (case.source / "native.log").write_text(native)
    (case.source / "profile.log").write_text("\n".join(profile) + "\n")
    (case.source / "kernel.log").write_text("\n".join(frame for item in records for frame in farf_lines(item)) + "\n")
    write_json(case.source / "kernel_log_collection.json", {
        "schema_version": 1, "transport": "adb-logcat-farf-v2", "success": True,
        "errors": [], "stderr_bytes": 0, "started_unix_ns": 1, "ended_unix_ns": 2,
        "device_start_timestamp": "2026-05-31 10:58:42.881",
        "started_monotonic_ns": 1, "ended_monotonic_ns": 2,
        "kernel_log_sha256": benchmark.sha256(case.source / "kernel.log"),
        "filtered_record_lines": len(records) * 6,
    })
    settings = read_json(case.source / "settings.json")
    settings["measurement_settings"]["profile"] = True
    settings["runtime_package"]["receipt_sha256"] = benchmark.sha256(
        case.package / "op_package_build_receipt.json")
    write_json(case.source / "settings.json", settings)
    metric = read_json(case.source / "metrics.json")
    metric.update(parse_decode_metrics(native, profiling=True))
    metric["profiling"] = {
        "mode": "qnn_detailed", "scope": "decoder_layer_graphs",
        "kernel_side_channel": True, "kernel_record_coverage_complete": True,
    }
    for name in ("native.log", "profile.log", "settings.json", "kernel.log", "kernel_log_collection.json"):
        metric["evidence"][name] = benchmark.sha256(case.source / name)
    write_json(case.source / "metrics.json", metric)
    return case


def test_complete_hardware_timer_evidence_allows_profiled_128_gate(kernel_timer_parity_case):
    case = kernel_timer_parity_case
    result = benchmark.validate_kernel_timing_gate(case.args, case.receipt, case.runner_sha)
    assert result["metrics_sha256"] == benchmark.sha256(case.source / "metrics.json")
    assert read_json(case.source / "metrics.json")["timing_eligible"] is False


@pytest.mark.parametrize("completion", [None, False, 1, "true"])
def test_incomplete_pilot_cannot_authorize_kernel_128(kernel_timer_parity_case, completion):
    case = kernel_timer_parity_case
    case.args.runtime_kernel_scope = "kernel-diagnostic"
    case.args.profile = True
    metric = read_json(case.source / "metrics.json")
    metric["profiling"] = {"kernel_record_coverage_complete": completion}
    write_json(case.source / "metrics.json", metric)
    with pytest.raises(ValueError, match="hardware timer evidence"):
        check(case)


@pytest.mark.parametrize("mutation", ["absent", "missing", "duplicate", "failed", "counter"])
def test_forged_completion_still_reparses_actual_kernel_records(kernel_timer_parity_case, mutation):
    case = kernel_timer_parity_case
    path = case.source / "kernel.log"
    rows = path.read_text().splitlines()
    indices = [index for index, text in enumerate(rows) if "TQ_KERNEL_DIAG " in text]
    if mutation == "absent":
        rows = [text for text in rows if "TQ_KERNEL_DIAG " not in text]
    elif mutation == "missing":
        rows.pop(indices[0])
    elif mutation == "duplicate":
        rows.append(rows[indices[0]])
    elif mutation == "failed":
        index = next(index for index in indices if " st=0 " in rows[index])
        rows[index] = rows[index].replace(" st=0 ", " st=1 ")
    else:
        index = next(index for index in indices if " nn=256 " in rows[index])
        rows[index] = rows[index].replace(" nn=256 ", " nn=257 ")
    path.write_text("\n".join(rows) + "\n")
    refresh_file_hash(case.source, "kernel.log")
    collection = read_json(case.source / "kernel_log_collection.json")
    collection["kernel_log_sha256"] = benchmark.sha256(path)
    collection["filtered_record_lines"] = len(rows)
    write_json(case.source / "kernel_log_collection.json", collection)
    refresh_file_hash(case.source, "kernel_log_collection.json")
    assert read_json(case.source / "metrics.json")["profiling"]["kernel_record_coverage_complete"] is True
    with pytest.raises(ValueError):
        check(case)


@pytest.mark.parametrize("name", ["profile.log", "kernel.log", "kernel_log_collection.json"])
def test_kernel_raw_profile_must_be_in_bound_evidence_inventory(kernel_timer_parity_case, name):
    case = kernel_timer_parity_case
    metric = read_json(case.source / "metrics.json")
    del metric["evidence"][name]
    write_json(case.source / "metrics.json", metric)
    with pytest.raises(ValueError):
        check(case)


def test_kernel_diagnostic_cannot_claim_ordinary_latency_eligibility(kernel_timer_parity_case):
    case = kernel_timer_parity_case
    metric = read_json(case.source / "metrics.json")
    metric["timing_eligible"] = True
    write_json(case.source / "metrics.json", metric)
    with pytest.raises(ValueError, match="native log"):
        check(case)


def test_profiled_warmed_normal_package_is_not_an_ordinary_latency_sample(measured_case):
    from scripts.validation.decode_report import read_case
    settings = read_json(measured_case / "settings.json")
    settings["measurement_settings"]["profile"] = True
    write_json(measured_case / "settings.json", settings)
    metric = read_json(measured_case / "metrics.json")
    metric.update(parse_decode_metrics((measured_case / "native.log").read_text(), profiling=True))
    metric["evidence"]["settings.json"] = benchmark.sha256(measured_case / "settings.json")
    write_json(measured_case / "metrics.json", metric)
    with pytest.raises(ValueError, match="latency comparison"):
        read_case("profiled normal package", measured_case)


@pytest.mark.parametrize("key,value", [
    ("success", False), ("success", 1), ("errors", ["dropped"]), ("stderr_bytes", 1),
    ("kernel_log_sha256", "changed"), ("filtered_record_lines", 1),
    ("ended_monotonic_ns", 0), ("device_start_timestamp", "1"),
])
def test_kernel_collector_receipt_cannot_hide_failure_or_dropped_frames(kernel_timer_parity_case, key, value):
    case = kernel_timer_parity_case
    path = case.source / "kernel_log_collection.json"
    collection = read_json(path)
    collection[key] = value
    write_json(path, collection)
    refresh_file_hash(case.source, path.name)
    with pytest.raises(ValueError):
        check(case)


def test_farf_selector_is_fresh_overlay_only_and_hash_bound(tmp_path, monkeypatch):
    import hashlib
    original, updated = diagnostic_contracts()
    names = ("libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so")
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    base.mkdir()
    candidate.mkdir()
    original["artifact_sha256"] = dict.fromkeys(names, "original-stage-sha")
    updated["artifact_sha256"] = {}
    for name in names:
        (candidate / name).write_bytes(name.encode())
        updated["artifact_sha256"][name] = benchmark.sha256(candidate / name)
    write_json(base / "op_package_build_receipt.json", original)
    write_json(candidate / "op_package_build_receipt.json", updated)
    remote = "/data/local/tmp/tq-ar-test"
    receipt = {"remote_dir": remote, "plan": "decoder-layer-fused-encode-attention",
               "files": {"kv_attention/" + name: {"sha256": "original-stage-sha"} for name in names}}
    commands = []

    def device_shell(adb, command):
        commands.append(command)
        if command.startswith("sha256sum "):
            name = Path(command.split()[1]).name
            digest = hashlib.sha256(b"").hexdigest() if name.endswith(".farf") else updated["artifact_sha256"][name]
            return digest + "  file\n"
        return ""

    monkeypatch.setattr(benchmark, "shell", device_shell)
    monkeypatch.setattr(benchmark.runtime, "_adb", lambda *a, **k: None)
    monkeypatch.setattr(benchmark.runtime, "_windows_path", str)
    args = SimpleNamespace(runtime_package_dir=candidate, base_package_dir=base,
                           runtime_kernel_scope="kernel-diagnostic", profile=True, adb=Path("unused-adb"))
    target, package = benchmark.package_overlay(args, receipt)
    assert target.startswith(remote + "/runtime_packages/")
    assert package["files"]["turboquant_full_model.farf"] == hashlib.sha256(b"").hexdigest()
    selector_commands = [command for command in commands if "touch " in command]
    assert selector_commands == [f"test ! -e {target}/turboquant_full_model.farf && touch {target}/turboquant_full_model.farf"]
    assert not (base / "turboquant_full_model.farf").exists()
    assert not (candidate / "turboquant_full_model.farf").exists()
