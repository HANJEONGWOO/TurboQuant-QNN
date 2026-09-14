"""Render hash-verified M=1 measurements; never mix diagnostic/profiled timing."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import struct

from scripts.validation.decode_benchmark import sha256
from turboquant_qnn.runtime.decode_metrics import parse_decode_metrics


def read_case(label: str, directory: Path) -> dict:
    stored = json.loads((directory / "metrics.json").read_text())
    evidence = stored.get("evidence", {})
    if not {"native.log", "settings.json"}.issubset(evidence):
        raise ValueError("benchmark evidence lacks native log/settings")
    for name, digest in evidence.items():
        if Path(name).name != name or sha256(directory/name) != digest:
            raise ValueError("changed/unsafe benchmark evidence")
    parsed = parse_decode_metrics((directory/"native.log").read_text())
    settings = json.loads((directory/"settings.json").read_text())
    if not parsed["timing_eligible"] or settings["measurement_settings"]["profile"]:
        raise ValueError("diagnostic data cannot enter the latency comparison")
    # New derived resource/memory fields can be added to an older schema-2
    # receipt without rewriting it. Its original log is SHA-verified above.
    for key in ("schema_version", "config", "runs", "ppl", "scope", "timing_eligible"):
        value = parsed[key]
        if value != stored.get(key): raise ValueError("stored metrics differ from original log")
    for key in ("process_memory", "resources_including_warmup"):
        if key in stored and stored[key] != parsed.get(key): raise ValueError("stored resource metrics differ")
    runs = [r for r in parsed["runs"] if not r["warmup"]]
    if len(runs) != 1: raise ValueError("single-measurement report requires exactly one measured run")
    run = runs[0]; tokens = run["tokens"]
    token_file = f"ar_{run['iteration']:03d}_tokens.i32"
    kv_file = f"ar_{run['iteration']:03d}_kv.bin"
    if not {token_file, kv_file}.issubset(evidence):
        raise ValueError("benchmark evidence lacks measured tokens/KV")
    token_data = (directory / token_file).read_bytes()
    if (len(token_data) != len(tokens) * 4 or
        list(struct.unpack(f"<{len(tokens)}i", token_data)) != [t["token"] for t in tokens]):
        raise ValueError("measured token artifact differs from native log")
    inference = [v for k,v in parsed["process_memory"].items() if k in ("ar_prefill","ar_decode")]
    if len(inference) != 2: raise ValueError("missing measured inference memory phases")
    return {"label":label, "directory":str(directory.resolve()), "metrics_sha256":sha256(directory/"metrics.json"),
            "model":settings["stage_receipt"]["model"], "source_manifest_sha256":settings["stage_receipt"]["source_manifest_sha256"],
            "prompt_sha256":next(v["sha256"] for k,v in settings["stage_receipt"]["files"].items() if k.endswith("input_ids.i32")),
            "runner_sha256":settings["runner_sha256"], "config":parsed["config"],
            "settings":settings["measurement_settings"], "runtime_package":settings["runtime_package"],
            "kernel_parity_result":settings.get("kernel_parity_result"),
            "setup_s":int(parsed["config"]["setup_ns"])/1e9,
            "ttft_s":run["ttft_ns"]/1e9, "tpot_s":run["tpot_mean_ns"]/1e9,
            "tpot_p95_s":run["tpot_p95_ns"]/1e9, "decode_tokens_per_s":run["decode_tokens_per_s"],
            "decode_s":run["decode_ns"]/1e9, "qnn_host_wall_s":sum(t["graph_ns"] for t in tokens)/1e9,
            "graph_calls":sum(t["graph_calls"] for t in tokens),
            "cpu_s":sum(t["cpu_user_ns"]+t["cpu_system_ns"] for t in tokens)/1e9,
            "storage_read_bytes":sum(t["storage_read_bytes"] for t in tokens),
            "sampled_inference_peak_rss_kib":max(v["sampled_peak_rss_kib"] for v in inference),
            "hidden_copy_bytes":sum(t["hidden_copy_bytes"] for t in tokens),
            "logits_conversion_output_bytes":sum(t["logits_conversion_bytes"] for t in tokens),
            "kv_bytes":(directory/kv_file).stat().st_size,
            "kv_sha256":sha256(directory/kv_file),
            "registration": parsed.get("resources_including_warmup"),
            "setup_plus_measured_generation_s":
                (int(parsed["config"]["setup_ns"]) + run["ttft_ns"] + run["decode_ns"]) / 1e9,
            "tokens":[t["token"] for t in tokens], "ppl":None}


def compare(cases: list[dict]) -> None:
    if not cases: raise ValueError("no cases")
    first=cases[0]
    for case in cases[1:]:
        for key in ("model","source_manifest_sha256","prompt_sha256","runner_sha256","tokens","kv_bytes","kv_sha256"):
            if case[key] != first[key]: raise ValueError(f"comparison differs in {key}")
        for key in ("prefill_tokens","generated_tokens","warmup_runs","warmup_generated_tokens","measurement_runs","capacity"):
            if case["config"][key] != first["config"][key]: raise ValueError("workload mismatch")
        for key in ("max_ap","max_battery","max_skin"):
            if case["settings"][key] != first["settings"][key]: raise ValueError("thermal launch gate mismatch")


def render(cases: list[dict]) -> str:
    compare(cases)
    config = cases[0]["config"]
    lines=["# M=1 decode runtime optimization", "",
           f"Model: {cases[0]['model']['id']}; FP16 linear, TQ4-LM-WHT, CURRENT_PACKED.",
           "Execution plans: "+", ".join(sorted({c["config"]["plan"] for c in cases}))+".",
           f"{config['prefill_tokens']} prompt tokens, {config['generated_tokens']} generated outputs "
           f"({int(config['generated_tokens'])-1} M=1 calls), warmup: {config['warmup_generated_tokens']} outputs, one measured run per case.", "",
           "| Case | Setup (s) | TTFT (s) | TPOT (s) | TPOT p95 (s) | Decode token/s | CPU (s) | Sampled inference peak RSS (MiB) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in cases:
        lines.append(f"| {c['label']} | {c['setup_s']:.3f} | {c['ttft_s']:.3f} | {c['tpot_s']:.3f} | {c['tpot_p95_s']:.3f} | {c['decode_tokens_per_s']:.3f} | {c['cpu_s']:.3f} | {c['sampled_inference_peak_rss_kib']/1024:.1f} |")
    lines += ["", "| Case | QNN host wall (s) | Graph calls | Process storage reads (GiB) | KV (MiB) | Hidden copies (MiB) | Logits conversion writes (MiB) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for c in cases:
        lines.append(f"| {c['label']} | {c['qnn_host_wall_s']:.3f} | {c['graph_calls']} | {c['storage_read_bytes']/2**30:.3f} | {c['kv_bytes']/2**20:.3f} | {c['hidden_copy_bytes']/2**20:.3f} | {c['logits_conversion_output_bytes']/2**20:.3f} |")
    if all(c.get("registration") and "slot_live_handles" in c["registration"] for c in cases):
        lines += ["", "| Case | Setup + measured generation (s) | Cumulative integrated registrations | Registration API time (s) | Rolling slot peak live handles | Rolling deregistration API time (s) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for c in cases:
            r = c["registration"]
            lines.append(f"| {c['label']} | {c['setup_plus_measured_generation_s']:.3f} | {r['integrated_registrations']} | {r['integrated_registration_ns']/1e9:.3f} | {r['slot_peak_handles']} | {r['slot_deregistration_ns']/1e9:.3f} |")
        lines += ["", "Setup + measured generation excludes warmup, reset and post-run output writes; it is not cold-start TTFT.",
                  "Registration counters/timers include setup, warmup and measurement. Rolling slot gauges exclude stable/eager bindings; zero means rolling mode is off, not zero total handles.",
                  "Rolling moves some registration/deregistration into token intervals; those costs remain included in TTFT/TPOT, not hidden outside the measurement."]
    lines += ["", "TTFT starts from ready token IDs and excludes setup. CPU/QNN/copies/storage cover the measured prefill plus decode, not warmup.",
              "QNN host wall is not pure NPU compute. Storage reads are not DRAM traffic. RSS is not total device/HTP memory.",
              "The copy columns cover named boundaries, not every system copy. Conversion writes are not memcpy.",
              "All generated token IDs and full final KV SHA-256 match. This generation run does not measure PPL or energy.",
              "Single observations under the same launch gates do not establish statistical significance or equal DVFS clocks.", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True, help="LABEL=RESULT_DIRECTORY, in display order")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args=parser.parse_args()
    if args.output_json.exists() or args.output_markdown.exists(): raise FileExistsError("use fresh report paths")
    cases=[read_case(label,Path(path)) for label,path in (v.split("=",1) for v in args.case)]
    markdown=render(cases)
    args.output_json.write_text(json.dumps({"schema_version":1,"cases":cases},indent=2)+"\n")
    args.output_markdown.write_text(markdown)
    print(markdown)

if __name__ == "__main__": main()
