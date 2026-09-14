from __future__ import annotations

import json
from pathlib import Path
import re
import struct

import pytest

from scripts.validation.decoder_bottleneck_report import build_report, main, render, sha256
from turboquant_qnn.runtime.decode_metrics import parse_decode_metrics
from test_decode_metrics import evidence


HASH = "a" * 64


def _profile(metrics: dict) -> str:
    lines = []
    for run in metrics["runs"]:
        for token in run["tokens"]:
            for layer in range(28):
                identity = {"layer": layer, "position": token["position"], "rows": token["rows"]}
                prefix = " ".join(f"{key}={value}" for key, value in identity.items())
                lines.append(f"DECODER_LAYER_PROFILE_EXECUTE {prefix} sequence_length={token['sequence_length']} "
                             "level=2 graph_ns=1000 status=0")
                values = [(1, None, 0, 3003, 3, 100, "accelerator"),
                          (2, 1, 1, 404, 3, 10, "q_proj:OpId_31 (cycles)"),
                          (3, 1, 1, 404, 3, 20, "encode_attention:OpId_48 (cycles)"),
                          (4, None, 0, 3004, 1, 1, "accelerator time"),
                          (5, None, 0, 3012, 1, 0, "accelerator excluding wait"),
                          (6, None, 0, 3001, 1, 1, "host RPC")]
                for event_id, parent, depth, kind, unit, value, name in values:
                    lines.append("DECODER_LAYER_PROFILE_EVENT " + json.dumps({**identity, "id": event_id,
                        "parent": parent, "depth": depth, "type": kind, "unit": unit, "value": value, "identifier": name}))
                lines.append(f"DECODER_LAYER_PROFILE_SUMMARY {prefix} events=6 collection_ns=10 complete=1")
    return "\n".join(lines)


def _reseal(directory: Path) -> None:
    settings = json.loads((directory / "settings.json").read_text())
    metrics = parse_decode_metrics((directory / "native.log").read_text(),
                                   profiling=settings["measurement_settings"]["profile"])
    metrics["evidence"] = {path.name: sha256(path) for path in directory.iterdir()
                           if path.is_file() and path.name != "metrics.json"}
    (directory / "metrics.json").write_text(json.dumps(metrics))


def _result(directory: Path, *, profiling: bool, diagnostic: bool = False) -> Path:
    directory.mkdir()
    log = evidence(warmups=1).replace("AR_CONFIG ", "AR_CONFIG setup_ns=100 hidden_size=16 ")
    log = log.replace("vocab_size=151936", "vocab_size=16")
    log = log.replace("diagnostic_logits=0", f"diagnostic_logits={int(diagnostic)}")
    log = re.sub(r"(ready_ns|interval_ns|ttft_ns|decode_ns)=([0-9]+)",
                 lambda match: f"{match[1]}={int(match[2])*1000}", log)
    log = log.replace("graph_ns=500", "graph_ns=28000").replace("integrated_ns=500", "integrated_ns=28000")
    lines = []
    for line in log.splitlines():
        if line.startswith("AR_TOKEN "):
            line += " cpu_user_ns=1 cpu_system_ns=2 storage_read_bytes=3 minor_faults=4 major_faults=5"
        lines.append(line)
    log = "\n".join(lines)
    (directory / "native.log").write_text(log)
    settings = {"runner_sha256": HASH, "runner_sources": {"native.cpp": HASH}, "runtime_package": None,
        "stage_receipt": {"model": {"id": "Qwen/Qwen3-1.7B", "num_hidden_layers": 28},
            "plan": "decoder-layer-fused-encode-attention", "source_manifest_sha256": HASH,
            "prefill_tokens": 128, "capacity": 1024,
            "files": {"input_ids.i32": {"sha256": HASH, "bytes": 512},
                      **{f"contexts/{index}.SM8850.bin": {"sha256": HASH, "bytes": 100}
                         for index in range(16)}}},
        "measurement_settings": {"generated_tokens": 3, "warmup_runs": 1, "warmup_generated_tokens": 3,
            "measurement_runs": 1, "diagnostic_logits": diagnostic, "profile": profiling,
            "max_ap": 35., "max_battery": 32.5, "max_skin": 34., "runner_args": []}}
    (directory / "settings.json").write_text(json.dumps(settings))
    for index in range(2):
        (directory / f"ar_{index:03d}_tokens.i32").write_bytes(struct.pack("<iii", 10, 11, 12))
    (directory / "ar_001_kv.bin").write_bytes(b"full-final-KV")
    if diagnostic:
        for index in range(3):
            (directory / f"ar_001_token_{index:03d}_logits.f32").write_bytes(struct.pack("<16f", *range(16)))
    if profiling:
        (directory / "profile.log").write_text(_profile(parse_decode_metrics(log, profiling=True)))
    _reseal(directory)
    return directory


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    return _result(tmp_path / "baseline", profiling=False), _result(tmp_path / "profile", profiling=True)


def test_complete_schedule_work_groups_and_overhead_only(pair) -> None:
    report = build_report(*pair)
    assert report["same_runtime_package"]
    assert len(report["outputs_including_warmup"]) == 6
    decode = report["measured_phases"]["decode"]
    assert decode["decoder_graph_calls"] == 56 and decode["all_graph_calls"] == 60
    assert decode["integrated_host_wall_ns"] == 56000
    assert decode["profile_collection_ns"] == 560
    assert decode["os_counters"]["cpu_user_ns"] == 2
    assert decode["node_work_groups"][0]["work_by_category"]["projection"] == 560
    assert decode["node_work_groups"][0]["work_by_category"]["encode_append_attention"] == 1120
    assert "queue_wait" in decode["not_reported_sdk_categories"]
    assert report["numerical_gate"] == "ALL_GENERATED_TOKENS_AND_FULL_KV_BYTE_EXACT"
    markdown = render(report)
    assert "not a new performance baseline" in markdown and "not latency" in markdown
    assert "Not reported (not zero)" in markdown


@pytest.mark.parametrize("name", ["native.log", "settings.json", "profile.log", "ar_001_kv.bin", "ar_000_tokens.i32"])
def test_changed_raw_evidence_is_rejected(pair, name) -> None:
    path = pair[1] / name
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA mismatch"):
        build_report(*pair)


@pytest.mark.parametrize("name", ["profile.log", "ar_001_kv.bin", "ar_000_tokens.i32"])
def test_missing_hash_binding_is_rejected(pair, name) -> None:
    path = pair[1] / "metrics.json"
    metrics = json.loads(path.read_text()); del metrics["evidence"][name]
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="hash-bound"):
        build_report(*pair)


@pytest.mark.parametrize("mutation", ["order", "missing", "timer"])
def test_rehashed_profile_must_match_actual_ar_schedule(pair, mutation) -> None:
    path = pair[1] / "profile.log"; text = path.read_text()
    if mutation == "order":
        # A self-consistent profile invocation with the wrong layer still fails the AR join.
        text = text.replace("layer=0 position=0", "layer=1 position=0", 2)
        text = text.replace('"layer": 0, "position": 0', '"layer": 1, "position": 0', 6)
    elif mutation == "missing":
        text = text[text.index("DECODER_LAYER_PROFILE_EXECUTE", 1):]
    else:
        text = text.replace("graph_ns=1000", "graph_ns=1001", 1)
    path.write_text(text); _reseal(pair[1])
    with pytest.raises(ValueError, match="QNN profile"):
        build_report(*pair)


@pytest.mark.parametrize("kind", ["runner", "sources", "contexts", "runtime", "thermal", "kv"])
def test_rehashed_comparison_identity_and_numerics_are_checked(pair, kind) -> None:
    path = pair[1] / "settings.json"; settings = json.loads(path.read_text())
    if kind == "runner": settings["runner_sha256"] = "b" * 64
    elif kind == "sources": settings["runner_sources"]["native.cpp"] = "b" * 64
    elif kind == "contexts": settings["stage_receipt"]["files"]["contexts/0.SM8850.bin"]["sha256"] = "b" * 64
    elif kind == "runtime": settings["measurement_settings"]["runner_args"] = ["--graph-residency", "retained"]
    elif kind == "thermal": settings["measurement_settings"]["max_battery"] = 36.
    else: (pair[1] / "ar_001_kv.bin").write_bytes(b"different-full-KV")
    path.write_text(json.dumps(settings)); _reseal(pair[1])
    with pytest.raises(ValueError, match="differs|differ"):
        build_report(*pair)


def test_explicit_instrumented_package_difference_is_not_qnn_only_overhead(pair) -> None:
    path = pair[1] / "settings.json"; settings = json.loads(path.read_text())
    settings["runtime_package"] = {"path": "irrelevant", "receipt_sha256": HASH,
                                    "files": {"skel.so": HASH}}
    path.write_text(json.dumps(settings)); _reseal(pair[1])
    with pytest.raises(ValueError, match="package differs"):
        build_report(*pair)
    report = build_report(*pair, allow_package_difference=True)
    assert report["same_runtime_package"] is False
    assert any("package change" in text for text in report["limits"])


def test_separate_complete_logits_diagnostic(pair, tmp_path) -> None:
    left = _result(tmp_path / "diag-base", profiling=False, diagnostic=True)
    right = _result(tmp_path / "diag-profile", profiling=True, diagnostic=True)
    report = build_report(*pair, diagnostic_baseline=left, diagnostic_profile=right)
    assert report["logits_diagnostic"]["verdict"] == "ALL_LOGITS_TOKENS_AND_FULL_KV_BYTE_EXACT"
    logits = right / "ar_001_token_002_logits.f32"
    logits.write_bytes(b"x" * 64); _reseal(right)
    with pytest.raises(ValueError, match="logits differ"):
        build_report(*pair, diagnostic_baseline=left, diagnostic_profile=right)


def test_cli_preserves_evidence_and_uses_fresh_external_outputs(pair, tmp_path) -> None:
    target = tmp_path / "report.json"; markdown = tmp_path / "report.md"
    args = ["--baseline", str(pair[0]), "--profile", str(pair[1]),
            "--output-json", str(target), "--output-markdown", str(markdown)]
    assert main(args) == 0
    assert json.loads(target.read_text())["provenance"]["profile"]["evidence"]["profile.log"] == sha256(pair[1] / "profile.log")
    before = target.read_bytes()
    with pytest.raises(SystemExit): main(args)
    assert target.read_bytes() == before
    with pytest.raises(SystemExit):
        main(args[:-4] + ["--output-json", str(pair[1] / "new.json"),
                         "--output-markdown", str(tmp_path / "new.md")])
