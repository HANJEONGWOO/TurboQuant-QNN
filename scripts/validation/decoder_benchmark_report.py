"""Revalidate raw seven-metric evidence and write comparison tables (no device IO)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from scripts.validation.decoder_benchmark import ORDER, write_json
from turboquant_qnn.runtime.benchmark_metrics import parse_benchmark_metrics
from turboquant_qnn.runtime.full_model import sha256_file


def report(results: Path, reference_ppl: Path) -> tuple[dict, str]:
    settings = json.loads((results / "settings.json").read_text())
    manifest_path = Path(settings["artifact_dir"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    reference = json.loads(reference_ppl.read_text())
    rows = []
    baseline_files = None
    shared_files = None
    for repeat in range(settings["repetitions"]):
        for plan in ORDER:
            directory = results / f"{plan}-run{repeat:03d}"
            saved = json.loads((directory / "seven_metrics.json").read_text())
            metrics_path, = directory.glob("device_phase5_metrics*.json")
            log_path, = directory.glob("device_run*.log")
            metrics = json.loads(metrics_path.read_text())
            observed = parse_benchmark_metrics(
                log_path.read_text(), plan=plan, model=manifest["model"],
                pid=metrics["device_execution"]["pid"], expected_replays=settings["sustained_repeats"],
                runtime_metrics=metrics)
            if observed != {k: v for k, v in saved.items() if k not in ("provenance", "telemetry_errors")}:
                raise ValueError(f"derived metrics were modified: {directory}")
            for key, path in (("runner_log_sha256", log_path), ("runtime_metrics_sha256", metrics_path),
                              ("ppl_sha256", directory / "ppl.json"), ("manifest_sha256", manifest_path)):
                if saved["provenance"][key] != sha256_file(path):
                    raise ValueError(f"provenance mismatch: {key}")
            score = json.loads((directory / "ppl.json").read_text())
            if (score["result"] != reference["result"] or score["result"]["target_count"] != 1023):
                raise ValueError(f"PPL regression: {directory}")
            stage = metrics["provenance"]["stage_provenance"]
            stage_path = Path(settings["stage_separate"] if plan == ORDER[1] else settings["stage_fused"]) / "stage_provenance.json"
            if (saved["provenance"]["stage_provenance_sha256"] != sha256_file(stage_path) or
                    json.loads(stage_path.read_text()) != stage):
                raise ValueError("stage provenance differs from measured evidence")
            common = {k: v for k, v in stage["files"].items()
                      if not k.startswith("kv_attention/decoder_layer/") and k not in ("run_device.sh", "deploy_manifest.json")}
            if shared_files is None:
                shared_files = common
            if common != shared_files:
                raise ValueError("common runner/package/model stage hashes differ")
            logits_dir, = directory.glob("outputs_*")
            files = {path.name: sha256_file(path) for path in logits_dir.iterdir()
                     if path.name.endswith("_logits.f32") or path.name.startswith("tq_cache_")}
            # Cache filenames contain the plan; compare the allocation under one key.
            normalized = {"kv_allocation" if k.startswith("tq_cache_") else k: v for k, v in files.items()}
            if set(normalized) != {"kv_allocation", *(f"chunk_{i:03d}_logits.f32" for i in range(8))}:
                raise ValueError("baseline output coverage differs")
            if baseline_files is None:
                baseline_files = normalized
            if normalized != baseline_files:
                raise ValueError("KV/logits bytes differ across execution plans")
            for item in score["logits"]:
                if files[Path(item["path"]).name] != item["sha256"]:
                    raise ValueError("PPL output hash binding differs")
            samples = [json.loads(line) for line in (directory / "thermal.jsonl").read_text().splitlines()]
            samples = [s for s in samples if str(metrics["device_execution"]["pid"]) in s["native_pid"].split()]
            thermal = {"samples": len(samples), "errors": saved["telemetry_errors"]}
            if samples:
                thermal.update({"first_utc": samples[0]["utc"], "last_utc": samples[-1]["utc"],
                    "max_thermal_status": max(s["thermal_status"] for s in samples),
                    "ap_min_c": min(s["temperatures_c"]["AP"] for s in samples),
                    "ap_max_c": max(s["temperatures_c"]["AP"] for s in samples),
                    "battery_min_c": min(s["temperatures_c"]["BAT"] for s in samples),
                    "battery_max_c": max(s["temperatures_c"]["BAT"] for s in samples)})
            rows.append({"plan": plan, "repeat": repeat, "result_dir": str(directory),
                         "metrics": saved, "ppl": score["result"], "thermal": thermal,
                         "output_sha256": normalized})
            recovery_path = directory / "collection-recovery.json"
            if recovery_path.is_file():
                recovery = json.loads(recovery_path.read_text())
                if (recovery["raw_log_sha256_before_and_after"] != sha256_file(log_path) or
                        recovery["native_rerun"] is not False or
                        recovery["native_pid"] != metrics["device_execution"]["pid"] or
                        recovery["collector_script_sha256"] != sha256_file(directory / "collect_existing.py")):
                    raise ValueError("collection recovery binding differs")
                rows[-1]["collection_recovery"] = {"sha256": sha256_file(recovery_path),
                    "observation": recovery}
    receipt = {"schema_version": 1, "settings": settings, "rows": rows,
               "shared_stage_file_count": len(shared_files or {}), "common_stage_files": shared_files,
               "reference_ppl": {"path": str(reference_ppl), "sha256": sha256_file(reference_ppl)},
               "correctness": "exact PPL/NLL; identical SHA256 for whole KV and all eight logits files"}
    clock_path = results / "device-clock.json"
    if clock_path.is_file():
        receipt["clock_observation"] = {"path": str(clock_path), "sha256": sha256_file(clock_path),
                                        "observation": json.loads(clock_path.read_text())}
    labels = dict(zip(ORDER, ("Layer-Layer", "Separate Encode–Attention", "Fused Encode–Attention")))
    text = ["# S26 decoder seven-metric comparison", "",
            "Qwen3-4B · FP16 linear · TQ4-LM-WHT KV · CURRENT_PACKED · 1024 tokens (8 × 128 teacher-forced chunks).",
            "Initial evaluation plus same-process resident replay; no extra warmup, no M=1/TPOT, energy or DRAM traffic claim.", "",
            "## Initial evaluation", "",
            "| Plan | Decoder (s) | Reduction vs Layer-Layer | QNN wall (s) | CPU user (s) | CPU system (s) | QNN calls | Explicit payload copies (MiB) | PPL |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        metric = row["metrics"]; base = metric["baseline"]; timing = base["timing"]
        reference_ns = next(r["metrics"]["baseline"]["timing"]["duration_ns"] for r in rows
                            if r["plan"] == ORDER[0] and r["repeat"] == row["repeat"])
        text.append(f"| {labels[row['plan']]} | {timing['duration_ns']/1e9:.3f} | {(1-timing['duration_ns']/reference_ns)*100:.2f}% | "
                    f"{timing['qnn_execute_ns']/1e9:.3f} | {base['cpu_user_ns']/1e9:.3f} | {base['cpu_system_ns']/1e9:.3f} | "
                    f"{sum(s['qnn_calls'] for s in timing['steps'])} | {metric['copies']['measured_payload_copy_bytes']/2**20:.3f} | {row['ppl']['perplexity']:.12f} |")
    text += ["", "## Process memory and owned allocation subset", "",
             "| Plan | Prepare sampled peak RSS (MiB) | Inference sampled peak RSS (MiB) | Process lifetime HWM (MiB) | KV allocation (MiB) | Decoder workspace (MiB) |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        metric = row["metrics"]; mem = metric["memory"]; allocation = metric["allocation_subset"]
        text.append(f"| {labels[row['plan']]} | {mem['prepare']['sampled_peak_rss_kib']/1024:.2f} | {mem['inference']['sampled_peak_rss_kib']/1024:.2f} | "
                    f"{max(v['lifetime_hwm_kib'] for v in mem.values())/1024:.2f} | {allocation['kv_bytes']/2**20:.2f} | {allocation['workspace_bytes']/2**20:.2f} |")
    text += ["", "RSS is sampled, HWM is process-lifetime (including replay); neither is total HTP memory. Owned allocations are not added to RSS.", "",
             "## Preparation and measurement overhead", "",
             "| Plan | Native preparation (s) | Preparation CPU user+system (s) | Memory sampler CPU, whole run (s) | Setup-copy bytes |",
             "| --- | ---: | ---: | ---: | --- |"]
    for row in rows:
        metric = row["metrics"]; prepare = metric["phases"]["prepare"]
        text.append(f"| {labels[row['plan']]} | {prepare['wall_ns']/1e9:.3f} | "
                    f"{(prepare['cpu_user_ns']+prepare['cpu_system_ns'])/1e9:.3f} | "
                    f"{metric['sampler_cpu_ns']/1e9:.3f} | N/A |")
    text += ["", "Preparation includes native loading/context setup; host build/upload/cooling are excluded. Sampler CPU is included in raw process CPU, not subtracted.", "",
             "## Later resident replay", "",
             "| Plan | Replay | Decoder (s) | Duration change vs initial | CPU user+system (s) | KV reset (ms) | Observed native AP range (°C) | Max thermal status |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for row in rows:
        thermal = row["thermal"]
        for replay in row["metrics"]["sustained"]:
            ap = f"{thermal['ap_min_c']:.1f}–{thermal['ap_max_c']:.1f}" if thermal["samples"] else "N/A"
            text.append(f"| {labels[row['plan']]} | {replay['iteration']+1} | {replay['timing']['duration_ns']/1e9:.3f} | "
                        f"{replay['duration_increase_vs_initial_pct']:+.2f}% | {(replay['cpu_user_ns']+replay['cpu_system_ns'])/1e9:.3f} | "
                        f"{replay['reset_ns']/1e6:.3f} | {ap} | {thermal.get('max_thermal_status', 'N/A')} |")
    text += ["", "Thermal ranges cover the native process, not only replay. Initial-to-later change includes warm-cache/DVFS/thermal effects; it does not establish a thermal steady state.",
             "", "## Caveats", "",
             f"- Threshold-gated comparisons use {settings['repetitions']} fresh process(es) per plan; a single observation is not a confidence interval or proof of a small ranking difference.",
             "- QNN wall includes dispatch/waiting and internal transfers; it is not pure DSP kernel time.",
             "- Explicit copies include initial hidden loads, which are outside the decoder timer. Logits conversion writes are separate; adapter setup copies are N/A.",
             "- Baseline PPL/NLL and all eight logits plus whole KV allocation match exactly across plans. Replay full-logit FNV-1a checks are diagnostic, not cryptographic byte proof.",
             "- Existing context binaries/op packages and historical result files were preserved. No commit/tag was made.", ""]
    if "clock_observation" in receipt:
        text += ["Device wall clock differs from host UTC. Elapsed times use native steady_clock; host UTC timestamps and hashes, not device file dates, identify this session.", ""]
    return receipt, "\n".join(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--reference-ppl", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()
    receipt, markdown = report(args.results_dir, args.reference_ppl)
    write_json(args.output_json, receipt)
    with args.output_markdown.open("x") as output:
        output.write(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
