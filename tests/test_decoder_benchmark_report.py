"""Synthetic report evidence: no device timings or quality claims originate here."""
import json

import pytest

from scripts.validation.decoder_benchmark import ORDER
from scripts.validation.decoder_benchmark_report import report
from tests.test_benchmark_metrics import evidence
from turboquant_qnn.runtime.benchmark_metrics import parse_benchmark_metrics
from turboquant_qnn.runtime.full_model import sha256_file


def write(path, value):
    path.write_text(json.dumps(value))


def bundle(root):
    artifact = root / "artifact"
    artifact.mkdir()
    _, arguments = evidence()
    write(artifact / "manifest.json", {"model": arguments["model"]})
    stages = {}
    for kind in ("separate", "fused"):
        path = root / kind
        path.mkdir()
        stages[kind] = path
        write(path / "stage_provenance.json", {"files": {
            "runner": "same-binary", "kv_attention/decoder_layer/context": kind}})
    results = root / "results"
    results.mkdir()
    write(results / "settings.json", {"artifact_dir": str(artifact),
        "stage_separate": str(stages["separate"]), "stage_fused": str(stages["fused"]),
        "repetitions": 1, "sustained_repeats": 1})
    quality = {"perplexity": 11.0, "target_count": 1023, "summed_nll_fp32": 2453.0}
    reference = root / "reference.json"
    write(reference, {"result": quality})
    for plan in ORDER:
        case = results / f"{plan}-run000"
        case.mkdir()
        log, arguments = evidence(plan)
        log_path = case / "device_run.mock.log"
        log_path.write_text(log)
        stage_path = stages["separate" if plan == ORDER[1] else "fused"] / "stage_provenance.json"
        metrics = arguments["runtime_metrics"]
        metrics.update(device_execution={"pid": 7}, provenance={
            "stage_provenance": json.loads(stage_path.read_text())})
        metrics_path = case / "device_phase5_metrics.mock.json"
        write(metrics_path, metrics)
        outputs = case / "outputs_mock"
        outputs.mkdir()
        logits = []
        for i in range(8):
            path = outputs / f"chunk_{i:03d}_logits.f32"
            path.write_bytes(b"mock-float-bytes" + bytes([i]))
            logits.append({"path": str(path), "sha256": sha256_file(path)})
        (outputs / f"tq_cache_{plan}.bin").write_bytes(b"same-mock-kv")
        write(case / "ppl.json", {"result": quality, "logits": logits})
        parsed = parse_benchmark_metrics(log, **arguments)
        parsed["provenance"] = {key: sha256_file(path) for key, path in (
            ("runner_log_sha256", log_path), ("runtime_metrics_sha256", metrics_path),
            ("ppl_sha256", case / "ppl.json"), ("manifest_sha256", artifact / "manifest.json"),
            ("stage_provenance_sha256", stage_path))}
        parsed["telemetry_errors"] = []
        write(case / "seven_metrics.json", parsed)
        write(case / "thermal.jsonl", {"native_pid": "7", "utc": "synthetic",
            "thermal_status": 0, "temperatures_c": {"AP": 34.0, "BAT": 32.0}})
    return results, reference


def test_report_rechecks_raw_evidence_and_preserves_plan_order(tmp_path):
    results, reference = bundle(tmp_path)
    receipt, markdown = report(results, reference)
    assert [row["plan"] for row in receipt["rows"]] == list(ORDER)
    assert receipt["shared_stage_file_count"] == 1
    assert "Preparation" in markdown and "N/A" in markdown
    assert "not pure DSP" in markdown


def test_recovery_evidence_is_bound_to_original_log_and_collector(tmp_path):
    results, reference = bundle(tmp_path)
    case = results / f"{ORDER[0]}-run000"
    script = case / "collect_existing.py"
    script.write_text('# synthetic collector\n')
    recovery = {'raw_log_sha256_before_and_after': sha256_file(case / 'device_run.mock.log'),
                'native_rerun': False, 'native_pid': 7, 'collector_script_sha256': sha256_file(script)}
    write(case / 'collection-recovery.json', recovery)
    assert report(results, reference)[0]['rows'][0]['collection_recovery']['observation'] == recovery
    script.write_text('# changed collector\n')
    with pytest.raises(ValueError, match='recovery binding'):
        report(results, reference)


@pytest.mark.parametrize("target", ["raw-log", "derived-metrics", "kv", "logits", "reference-ppl", "stage"])
def test_report_rejects_changed_evidence(tmp_path, target):
    results, reference = bundle(tmp_path)
    case = results / f"{ORDER[1]}-run000"
    if target == "raw-log":
        with (case / "device_run.mock.log").open("a") as output:
            output.write("\nchanged\n")
    elif target == "derived-metrics":
        path = case / "seven_metrics.json"
        value = json.loads(path.read_text())
        value["baseline"]["cpu_user_ns"] += 1
        write(path, value)
    elif target == "reference-ppl":
        write(reference, {"result": {"perplexity": 12.0, "target_count": 1023}})
    elif target == "stage":
        write(tmp_path / "separate" / "stage_provenance.json", {"files": {"runner": "changed"}})
    else:
        outputs = case / "outputs_mock"
        path = next(outputs.glob("tq_cache_*.bin")) if target == "kv" else outputs / "chunk_007_logits.f32"
        path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        report(results, reference)
