#!/usr/bin/env python3
"""Hash-bound decoder profiling analysis; node work is not wall-time attribution."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import struct

from scripts.validation.decoder_layer_profile import EVENT_TYPES, WORK_CATEGORIES, parse_profile
from turboquant_qnn.runtime.decode_metrics import parse_decode_metrics


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(), object_pairs_hook=_object)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _digest(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("invalid SHA-256 provenance")
    return value


def _inventory(settings: dict) -> dict:
    stage = settings["stage_receipt"]
    files = {}
    for name, entry in stage["files"].items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("unsafe stage inventory path")
        files[name] = {"sha256": _digest(entry["sha256"]), "bytes": entry["bytes"]}
        if type(entry["bytes"]) is not int or entry["bytes"] < 0:
            raise ValueError("invalid stage inventory size")
    contexts = {name: entry for name, entry in files.items() if name.endswith(".SM8850.bin")}
    prompts = [name for name in files if name.endswith("input_ids.i32")]
    if not contexts or len(prompts) != 1:
        raise ValueError("stage must contain contexts and one prompt identity")
    return {"model": stage["model"], "plan": stage["plan"],
            "source_manifest_sha256": _digest(stage["source_manifest_sha256"]),
            "prefill_tokens": stage["prefill_tokens"], "capacity": stage["capacity"],
            "files": files, "context_binary_count": len(contexts)}


def _package(settings: dict) -> dict | None:
    package = settings.get("runtime_package")
    if package is None:
        return None  # Immutable stage files identify the original package.
    _digest(package["receipt_sha256"])
    for digest in package["files"].values():
        _digest(digest)
    # Deployment paths change without changing any code or compilation option.
    return {key: value for key, value in package.items() if key != "path"}


def read_result(directory: Path) -> dict:
    """Reparse raw evidence; do not trust stored derived profile aggregations."""
    directory = directory.resolve()
    stored = _json(directory / "metrics.json")
    evidence = stored.get("evidence", {})
    if not {"native.log", "settings.json"}.issubset(evidence):
        raise ValueError("missing hash-bound native/settings evidence")
    for name, digest in evidence.items():
        path = directory / name
        if Path(name).name != name or path.is_symlink() or not path.is_file():
            raise ValueError("unsafe or missing evidence file")
        if sha256(path) != _digest(digest):
            raise ValueError(f"evidence SHA mismatch: {name}")
    settings = _json(directory / "settings.json")
    measured = settings["measurement_settings"]
    if type(measured["profile"]) is not bool:
        raise ValueError("profile setting must be boolean")
    profiling = measured["profile"]
    parsed = parse_decode_metrics((directory / "native.log").read_text(), profiling=profiling)
    for key in ("schema_version", "config", "runs", "ppl", "scope", "timing_eligible"):
        if stored.get(key) != parsed[key]:
            raise ValueError(f"stored metrics differ from raw log: {key}")
    for key in ("process_memory", "resources_including_warmup"):
        if key in stored and stored[key] != parsed.get(key):
            raise ValueError(f"stored metrics differ from raw log: {key}")
    _digest(settings["runner_sha256"])
    if not settings.get("runner_sources"):
        raise ValueError("missing native source identity")
    for digest in settings["runner_sources"].values():
        _digest(digest)
    runner = directory / "turboquant_full_model"
    if runner.exists() and sha256(runner) != settings["runner_sha256"]:
        raise ValueError("runner SHA differs from recorded execution")
    inventory = _inventory(settings)
    config = parsed["config"]
    if config["plan"] == "layer-layer" or config["plan"] != inventory["plan"]:
        raise ValueError("integrated decoder plan required")
    expected = {"prefill_tokens": inventory["prefill_tokens"], "capacity": inventory["capacity"],
                "layers": inventory["model"]["num_hidden_layers"],
                **{key: measured[key] for key in ("generated_tokens", "warmup_runs",
                                                   "warmup_generated_tokens", "measurement_runs")},
                "diagnostic_logits": int(measured["diagnostic_logits"])}
    if any(int(config[key]) != value for key, value in expected.items()):
        raise ValueError("requested settings differ from native configuration")
    runs = []
    for run in parsed["runs"]:
        prefix = f"ar_{run['iteration']:03d}"
        name = prefix + "_tokens.i32"
        if name not in evidence:
            raise ValueError("missing hash-bound token artifact")
        raw = (directory / name).read_bytes()
        values = [token["token"] for token in run["tokens"]]
        if len(raw) != 4 * len(values) or list(struct.unpack(f"<{len(values)}i", raw)) != values:
            raise ValueError("token artifact differs from native schedule")
        artifacts = {"tokens": values, "tokens_sha256": evidence[name]}
        if not run["warmup"]:
            kv_name = prefix + "_kv.bin"
            if kv_name not in evidence:
                raise ValueError("missing hash-bound final KV")
            artifacts.update(kv_sha256=evidence[kv_name], kv_bytes=(directory / kv_name).stat().st_size)
            if measured["diagnostic_logits"]:
                logits = []
                for index in range(run["generated_tokens"]):
                    name = prefix + f"_token_{index:03d}_logits.f32"
                    if name not in evidence or (directory / name).stat().st_size != int(config["vocab_size"]) * 4:
                        raise ValueError("missing or malformed hash-bound diagnostic logits")
                    logits.append(evidence[name])
                artifacts["logits_sha256"] = logits
        runs.append({"iteration": run["iteration"], "warmup": run["warmup"], **artifacts})
    profile = None
    if profiling:
        if "profile.log" not in evidence:
            raise ValueError("missing hash-bound QNN profile log")
        profile = parse_profile((directory / "profile.log").read_text())
    return {"directory": str(directory), "metrics_sha256": sha256(directory / "metrics.json"),
            "evidence": evidence, "settings": settings, "inventory": inventory,
            "package": _package(settings), "metrics": parsed, "numerical_runs": runs,
            "profile": profile}


def compare_identity(baseline: dict, candidate: dict, *, allow_package_difference: bool = False) -> bool:
    if baseline["inventory"] != candidate["inventory"]:
        raise ValueError("model/prompt/context/stage identity differs")
    for key in ("runner_sha256", "runner_sources"):
        if baseline["settings"][key] != candidate["settings"][key]:
            raise ValueError(f"native execution identity differs: {key}")
    for key in ("generated_tokens", "warmup_runs", "warmup_generated_tokens", "measurement_runs",
                "diagnostic_logits", "max_ap", "max_battery", "max_skin", "runner_args"):
        if baseline["settings"]["measurement_settings"][key] != candidate["settings"]["measurement_settings"][key]:
            raise ValueError(f"workload/runtime/thermal setting differs: {key}")
    if baseline["numerical_runs"] != candidate["numerical_runs"]:
        raise ValueError("generated tokens, full KV or diagnostic logits differ")
    package_equal = baseline["package"] == candidate["package"]
    if not package_equal and not allow_package_difference:
        raise ValueError("runtime package differs; explicit instrumentation comparison required")
    return package_equal


def correlate_profile(case: dict) -> list[dict]:
    profile = case["profile"]
    if profile is None:
        raise ValueError("QNN profiling is required")
    layers = int(case["metrics"]["config"]["layers"])
    invocations = profile["invocations"]
    expected = sum(run["generated_tokens"] for run in case["metrics"]["runs"]) * layers
    if len(invocations) != expected:
        raise ValueError("QNN profile invocation count differs from full AR schedule")
    result, index = [], 0
    for run in case["metrics"]["runs"]:
        for token in run["tokens"]:
            selected = invocations[index:index + layers]
            for layer, invocation in enumerate(selected):
                wanted = {"layer": layer, "rows": token["rows"], "position": token["position"],
                          "sequence_length": token["sequence_length"]}
                if any(invocation[key] != value for key, value in wanted.items()):
                    raise ValueError("QNN profile layer/position/row order differs from AR schedule")
            if sum(item["graph_ns"] for item in selected) != token["integrated_ns"]:
                raise ValueError("QNN profile wall-time sum differs from AR integrated timer")
            result.append({"iteration": run["iteration"], "warmup": bool(run["warmup"]),
                           "token_index": token["index"], "phase": "prefill" if token["index"] == 0 else "decode",
                           "position": token["position"], "rows": token["rows"], "token": token,
                           "invocations": selected})
            index += layers
    return result


def _phase_summary(outputs: list[dict]) -> dict:
    work_groups, sdk = {}, {}
    reload_observed = 0
    for output in outputs:
        for invocation in output["invocations"]:
            # A load-binary family is one observed invocation, not three reloads.
            reload_observed += int(any(event["type"] in (1002, 1003, 1004)
                                       for event in invocation["events"]))
            ordinals = {}
            for group in invocation["node_work_groups"]:
                kind = (group["scope_category"], group["unit"])
                ordinal = ordinals.get(kind, 0)
                ordinals[kind] = ordinal + 1
                # Two same-type roots can be alternative representations. Do
                # not collapse them simply because their category/unit match.
                key = (*kind, ordinal)
                item = work_groups.setdefault(key, {"scope_category": key[0], "unit": key[1],
                    "tree_ordinal_within_invocation": ordinal,
                    "unit_name": group["unit_name"], "invocation_groups": 0, "leaf_node_count": 0,
                    "work_by_category": dict.fromkeys(WORK_CATEGORIES, 0)})
                item["invocation_groups"] += 1; item["leaf_node_count"] += len(group["nodes"])
                for category, value in group["work_by_category"].items():
                    item["work_by_category"][category] += value
            for event in invocation["events"]:
                if event["type"] == 404:
                    continue
                # Retain tree depth and unit. These are independent, possibly
                # inclusive observations, never a disjoint wall-time breakdown.
                key = (event["category"], event["effective_unit_name"], event["depth"])
                item = sdk.setdefault(key, {"category": key[0], "unit_name": key[1], "depth": key[2],
                    "event_count": 0, "observed_value_sum": 0})
                item["event_count"] += 1; item["observed_value_sum"] += event["value"]
    for item in work_groups.values():
        total = sum(item["work_by_category"].values())
        item["leaf_node_work_sum"] = total
        item["work_share_by_category"] = {
            key: value / total if total else None for key, value in item["work_by_category"].items()}
    optional_cpu = ("cpu_user_ns", "cpu_system_ns", "storage_read_bytes", "minor_faults", "major_faults")
    cpu = {key: sum(out["token"][key] for out in outputs) if outputs and
           all(key in out["token"] for out in outputs) else None for key in optional_cpu}
    optional_events = (405, 406, 407, 408, 1002, 1003, 1004, 3001, 3002, 3003, 3004,
                       3005, 3006, 3007, 3008, 3009, 3010, 3011, 3012, 4001, 4002,
                       4003, 5001, 5002, 5003, 5004, 5005, 5006, 6001)
    reported = {key[0] for key in sdk}
    return {"output_count": len(outputs), "decoder_graph_calls": sum(len(out["invocations"]) for out in outputs),
            "all_graph_calls": sum(out["token"]["graph_calls"] for out in outputs),
            "token_intervals_ns": sum(out["token"]["interval_ns"] for out in outputs),
            "qnn_host_wall_ns": sum(out["token"]["graph_ns"] for out in outputs),
            "integrated_host_wall_ns": sum(out["token"]["integrated_ns"] for out in outputs),
            "lm_head_host_wall_ns": sum(out["token"]["lm_head_ns"] for out in outputs),
            "final_norm_host_wall_ns": sum(out["token"]["glue_ns"] for out in outputs),
            "profile_collection_ns": sum(inv["collection_ns"] for out in outputs for inv in out["invocations"]),
            "os_counters": cpu, "node_work_groups": list(work_groups.values()),
            "sdk_event_observations": list(sdk.values()),
            "not_reported_sdk_categories": [EVENT_TYPES[value] for value in optional_events
                                              if EVENT_TYPES[value] not in reported],
            "load_binary_event_invocations": reload_observed,
            "reload_observation_scope": "reported QNN events only; absence does not prove no eviction or context cost",
            "sdk_observation_scope": "separate units/depth; values may overlap and must not be summed across categories"}


def build_report(baseline_dir: Path, profile_dir: Path, *, allow_package_difference: bool = False,
                 diagnostic_baseline: Path | None = None, diagnostic_profile: Path | None = None) -> dict:
    baseline, candidate = read_result(baseline_dir), read_result(profile_dir)
    if baseline["profile"] is not None or candidate["profile"] is None:
        raise ValueError("require unprofiled baseline and profiled candidate")
    if (not baseline["metrics"]["timing_eligible"] or
            baseline["settings"]["measurement_settings"]["diagnostic_logits"] or
            candidate["settings"]["measurement_settings"]["diagnostic_logits"]):
        raise ValueError("main pair requires warmed full generation without diagnostic logits")
    package_equal = compare_identity(baseline, candidate, allow_package_difference=allow_package_difference)
    outputs = correlate_profile(candidate)
    phases = {phase: _phase_summary([out for out in outputs if not out["warmup"] and out["phase"] == phase])
              for phase in ("prefill", "decode")}
    baseline_runs = [run for run in baseline["metrics"]["runs"] if not run["warmup"]]
    candidate_runs = [run for run in candidate["metrics"]["runs"] if not run["warmup"]]
    overhead = []
    for before, after in zip(baseline_runs, candidate_runs):
        overhead.append({"iteration": before["iteration"], "baseline_ttft_ns": before["ttft_ns"],
                         "profiled_ttft_ns": after["ttft_ns"], "baseline_tpot_mean_ns": before["tpot_mean_ns"],
                         "profiled_tpot_mean_ns": after["tpot_mean_ns"],
                         "ttft_observed_difference_ns": after["ttft_ns"] - before["ttft_ns"],
                         "tpot_observed_difference_ns": after["tpot_mean_ns"] - before["tpot_mean_ns"],
                         "scope": "diagnostic overhead observation, not a performance ranking or causal profiler cost"})
    diagnostic = None
    if (diagnostic_baseline is None) != (diagnostic_profile is None):
        raise ValueError("both diagnostic directories are required")
    if diagnostic_baseline is not None:
        left, right = read_result(diagnostic_baseline), read_result(diagnostic_profile)
        if not all(case["settings"]["measurement_settings"]["diagnostic_logits"] for case in (left, right)):
            raise ValueError("diagnostic pair requires complete logits artifacts")
        compare_identity(left, right, allow_package_difference=allow_package_difference)
        for diagnostic_case, main_case in ((left, baseline), (right, candidate)):
            for key in ("inventory", "package"):
                if diagnostic_case[key] != main_case[key]:
                    raise ValueError("diagnostic pair is not the corresponding model/package")
            for key in ("runner_sha256", "runner_sources"):
                if diagnostic_case["settings"][key] != main_case["settings"][key]:
                    raise ValueError("diagnostic native identity differs from main pair")
        diagnostic = {"baseline": str(diagnostic_baseline.resolve()), "profile": str(diagnostic_profile.resolve()),
                      "baseline_metrics_sha256": left["metrics_sha256"], "profile_metrics_sha256": right["metrics_sha256"],
                      "verdict": "ALL_LOGITS_TOKENS_AND_FULL_KV_BYTE_EXACT", "runs": right["numerical_runs"]}
    def provenance(case: dict) -> dict:
        return {key: case[key] for key in ("directory", "metrics_sha256", "evidence", "settings", "inventory")}
    return {"schema_version": 1, "scope": "diagnostic integrated decoder bottleneck profiling",
            "provenance": {"baseline": provenance(baseline), "profile": provenance(candidate),
                           "analyzer_sha256": sha256(Path(__file__)),
                           "profile_parser_sha256": sha256(Path(__file__).with_name("decoder_layer_profile.py"))},
            "same_runtime_package": package_equal, "package_difference_explicitly_allowed": allow_package_difference,
            "numerical_gate": "ALL_GENERATED_TOKENS_AND_FULL_KV_BYTE_EXACT",
            "numerical_runs": candidate["numerical_runs"], "logits_diagnostic": diagnostic,
            "diagnostic_overhead_observations": overhead, "measured_phases": phases,
            "outputs_including_warmup": outputs,
            "limits": ["Node work shares are not wall-time shares; alternate trees and units are separate.",
                       "RPC, accelerator and resource event observations can be inclusive/overlapping.",
                       "Host-minus-accelerator difference is not attributed to dispatch or memory.",
                       "LM head/final norm have host timers only; detailed QNN events cover decoder layers.",
                       "Detailed profiling changes timing; collection is counted separately but create/free are not isolated.",
                       "Storage reads are not DRAM traffic; input/output nodes are not measured copy bytes.",
                       "Load-binary events do not provide complete eviction/context-switch observability.",
                       "Same launch thresholds do not establish equal DVFS clocks or statistical significance.",
                       "A permitted package change prevents isolating QNN-profiler-only overhead."]}


def render(report: dict) -> str:
    model = report["provenance"]["baseline"]["inventory"]["model"]["id"]
    lines = ["# Decoder bottleneck diagnostic", "", f"Model: {model}. Tokens and full final KV: byte-exact.",
             "Profiled timings below are diagnostic observations, not a new performance baseline.", "",
             "| Phase | Outputs | All graph calls | Integrated host wall (s) | LM head host wall (s) | Final norm host wall (s) | Collection (s) | Process CPU (s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for phase, values in report["measured_phases"].items():
        cpu = values["os_counters"]
        cpu_text = (f"{(cpu['cpu_user_ns']+cpu['cpu_system_ns'])/1e9:.6f}"
                    if cpu['cpu_user_ns'] is not None and cpu['cpu_system_ns'] is not None else "not reported")
        lines.append(f"| {phase} | {values['output_count']} | {values['all_graph_calls']} | "
                     f"{values['integrated_host_wall_ns']/1e9:.6f} | {values['lm_head_host_wall_ns']/1e9:.6f} | "
                     f"{values['final_norm_host_wall_ns']/1e9:.6f} | {values['profile_collection_ns']/1e9:.6f} | {cpu_text} |")
    for phase, values in report["measured_phases"].items():
        lines += ["", f"## {phase}: node work", ""]
        if not values["node_work_groups"]:
            lines.append("Per-node work: not reported.")
        for group in values["node_work_groups"]:
            lines += [f"Tree: {group['scope_category']} #{group['tree_ordinal_within_invocation']}; unit: {group['unit_name']}. Shares are of leaf-node work, not latency.", "",
                      "| Category | Work | Work share |", "|---|---:|---:|"]
            for category, value in group["work_by_category"].items():
                share = group["work_share_by_category"][category]
                lines.append(f"| {category} | {value} | {'n/a' if share is None else f'{share*100:.2f}%'} |")
            lines.append("")
        lines += ["SDK observations below may overlap. Their sums are not additive wall-time components.", "",
                  "| SDK event | Unit | Depth | Observations | Sum of observed values |",
                  "|---|---|---:|---:|---:|"]
        for event in sorted(values["sdk_event_observations"], key=lambda item: (item['category'], item['unit_name'], item['depth'])):
            lines.append(f"| {event['category']} | {event['unit_name']} | {event['depth']} | "
                         f"{event['event_count']} | {event['observed_value_sum']} |")
        lines += ["", "Not reported (not zero): " + ", ".join(values["not_reported_sdk_categories"]) + ".",
                  f"Invocations reporting load-binary events: {values['load_binary_event_invocations']}. No complete eviction inference is made."]
    lines += ["", "## Profiling overhead observations", "",
              "| Run | Baseline TTFT (s) | Profiled TTFT (s) | Baseline TPOT (s) | Profiled TPOT (s) |",
              "|---|---:|---:|---:|---:|"]
    for value in report["diagnostic_overhead_observations"]:
        lines.append(f"| {value['iteration']} | {value['baseline_ttft_ns']/1e9:.6f} | "
                     f"{value['profiled_ttft_ns']/1e9:.6f} | {value['baseline_tpot_mean_ns']/1e9:.6f} | "
                     f"{value['profiled_tpot_mean_ns']/1e9:.6f} |")
    lines += ["", *[f"- {limit}" for limit in report["limits"]], ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--allow-package-difference", action="store_true")
    parser.add_argument("--diagnostic-baseline", type=Path)
    parser.add_argument("--diagnostic-profile", type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-markdown", required=True, type=Path)
    args = parser.parse_args(argv)
    outputs = (args.output_json.resolve(), args.output_markdown.resolve())
    if outputs[0] == outputs[1] or any(path.exists() for path in outputs):
        parser.error("use two fresh, distinct report paths")
    sources = [path.resolve() for path in (args.baseline, args.profile, args.diagnostic_baseline,
                                          args.diagnostic_profile) if path is not None]
    if any(path.is_relative_to(source) for path in outputs for source in sources):
        parser.error("report outputs must be outside evidence directories")
    try:
        report = build_report(args.baseline, args.profile, allow_package_difference=args.allow_package_difference,
                              diagnostic_baseline=args.diagnostic_baseline, diagnostic_profile=args.diagnostic_profile)
        markdown = render(report)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    args.output_markdown.write_text(markdown)
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
