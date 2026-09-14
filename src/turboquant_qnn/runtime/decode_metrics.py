"""Strict autoregressive timing protocol. Generation is not a PPL measurement."""
from __future__ import annotations

import math

COMPONENTS = ("projection", "mlp", "lm_head", "glue", "append", "attention", "integrated")


def fields(line: str) -> dict:
    result = {}
    for item in line.split()[1:]:
        key, value = item.split("=", 1)
        if key in result:
            raise ValueError(f"duplicate field: {key}")
        result[key] = value
    return result


def percentile(values: list[int], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def parse_decode_metrics(log: str, *, profiling: bool = False) -> dict:
    """Parse native protocol; profiling comes from the hash-bound run settings.

    QNN profiling is configured outside AR_CONFIG. Its event collection and
    logging occur inside token intervals, so a profiled run is never eligible
    for the ordinary latency table even when its generation schedule matches.
    The collecting harness independently verifies complete profiling events.
    """
    if type(profiling) is not bool:
        raise ValueError("profiling context must be boolean")
    configs, tokens, summaries, endings = [], [], [], []
    for line in log.splitlines():
        if "AR_" in line and not line.startswith("AR_"):
            # Ignore ordinary filenames, not embedded protocol markers.
            if any(marker in line for marker in ("AR_CONFIG ", "AR_TOKEN ", "AR_RUN ", "AR_OK ")):
                raise ValueError("interleaved AR protocol")
        for marker, target in (("AR_CONFIG ", configs), ("AR_TOKEN ", tokens),
                               ("AR_RUN ", summaries), ("AR_OK ", endings)):
            if line.startswith(marker):
                target.append(fields(line))
    if len(configs) != 1 or len(endings) != 1 or "FULL_MODEL_OK " not in log:
        raise ValueError("incomplete autoregressive evidence")
    config, end = configs[0], endings[0]
    slot_mode = config.get("current_slot_registration", "eager")
    if slot_mode not in ("eager", "rolling"):
        raise ValueError("invalid current slot registration policy")
    prompt, count, layers = (int(config[k]) for k in ("prefill_tokens", "generated_tokens", "layers"))
    warmups, measurements = int(config["warmup_runs"]), int(config["measurement_runs"])
    if not 1 < prompt <= 128 or count < 2 or measurements < 1 or warmups < 0:
        raise ValueError("invalid AR geometry")
    allowed = ("layer-layer", "decoder-layer-separate-encode-attention", "decoder-layer-fused-encode-attention")
    if config["plan"] not in allowed or config["clock"] != "steady_clock":
        raise ValueError("unsupported AR plan/clock")
    if slot_mode == "rolling" and (config["plan"] == "layer-layer" or int(config.get("kv_heads", 0)) <= 0):
        raise ValueError("rolling slots require integrated decoder and KV geometry")
    expected_calls = layers * 17 + 2 if config["plan"] == "layer-layer" else layers + 2
    if len(summaries) != warmups + measurements:
        raise ValueError("missing AR repetitions")
    runs, consumed = [], 0
    for iteration, raw in enumerate(summaries):
        summary = {k: int(v) for k, v in raw.items()}
        n = summary["generated_tokens"]
        planned = min(count, int(config["warmup_generated_tokens"])) if iteration < warmups else count
        if summary["iteration"] != iteration or summary["warmup"] != int(iteration < warmups):
            raise ValueError("AR iteration ordering mismatch")
        if not 1 <= n <= planned or (config["ignore_eos"] == "1" and n != planned):
            raise ValueError("AR token count mismatch")
        rows = tokens[consumed:consumed+n]
        if len(rows) != n:
            raise ValueError("missing AR token")
        parsed = [{k: int(v) for k, v in row.items()} for row in rows]
        ready, previous_token = 0, -1
        for i, row in enumerate(parsed):
            expected = {"iteration": iteration, "warmup": int(iteration < warmups), "index": i,
                        "rows": prompt if i == 0 else 1, "position": 0 if i == 0 else prompt + i - 1,
                        "input": previous_token, "graph_calls": expected_calls, "pid": int(config["pid"])}
            if any(row[k] != value for k, value in expected.items()):
                raise ValueError("AR schedule/greedy feedback mismatch")
            interval = row["ready_ns"] - ready
            if interval <= 0 or row["interval_ns"] != interval or not 0 < row["graph_ns"] <= interval:
                raise ValueError("AR timing mismatch")
            if row["graph_ns"] != sum(row[k + "_ns"] for k in COMPONENTS):
                raise ValueError("AR component timing mismatch")
            if row["sequence_length"] != row["position"] + row["rows"] or not 0 <= row["token"] < int(config["vocab_size"]):
                raise ValueError("AR sequence/token mismatch")
            if any(v < 0 for k, v in row.items() if k != "input"):
                raise ValueError("negative AR counter")
            ready, previous_token = row["ready_ns"], row["token"]
        if n < planned and parsed[-1]["token"] not in map(int, config["eos_ids"].split(",")):
            raise ValueError("AR early termination without EOS")
        if summary["ttft_ns"] != parsed[0]["ready_ns"] or summary["decode_ns"] != ready - summary["ttft_ns"]:
            raise ValueError("AR summary clock mismatch")
        expected_summary = {"decode_calls": n - 1, "committed_tokens": prompt + n - 1,
                            "generation": n * layers, "context_reprepare": 0, "kv_reset": 1}
        if any(summary[k] != v for k, v in expected_summary.items()):
            raise ValueError("AR commit/reset mismatch")
        intervals = [row["interval_ns"] for row in parsed[1:]]
        runs.append({**summary, "tokens": parsed, "tpot_mean_ns": sum(intervals)/len(intervals) if intervals else None,
                     "tpot_p50_ns": percentile(intervals, .5), "tpot_p95_ns": percentile(intervals, .95),
                     "decode_tokens_per_s": (n-1)*1e9/summary["decode_ns"] if intervals else None})
        consumed += n
    expected_end = {"steps": consumed, "htp_append_calls": consumed*layers, "htp_attention_calls": consumed*layers,
                    "cpu_append_calls": 0, "cpu_attention_calls": 0, "host_fallback": 0,
                    "persistent_contexts": 1, "timing_file_writes": 0, "timing_logits_hashes": 0}
    if consumed != len(tokens) or any(int(end[k]) != v for k, v in expected_end.items()):
        raise ValueError("AR backend evidence mismatch")
    result = {"schema_version": 2, "config": config, "runs": runs, "ppl": None,
            "scope": "token_ids_ready_to_selected_token; setup and file output excluded",
            "timing_eligible": warmups > 0 and config["diagnostic_logits"] == "0" and not profiling}
    resource_lines = [fields(line) for line in log.splitlines() if line.startswith("AR_RESOURCES ")]
    if resource_lines:
        if len(resource_lines) != 1:
            raise ValueError("duplicate AR resource evidence")
        raw = resource_lines[0]
        if raw.pop("scope") != "all_runs_including_warmup":
            raise ValueError("AR resource scope mismatch")
        resources = {k: int(v) for k,v in raw.items()}
        integrated = config["plan"] != "layer-layer"
        slot_rebindings = 0
        if slot_mode == "rolling":
            last_position = prompt  # prepare registers the first M=1 slot
            for run in runs:
                for token in run["tokens"][1:]:
                    if token["position"] != last_position:
                        slot_rebindings += layers * int(config["kv_heads"]) * 4
                    last_position = token["position"]
        expected = {"integrated_executes":consumed*layers if integrated else 0,
                    "append_executes":0 if integrated else consumed*layers,
                    "attention_executes":0 if integrated else consumed*layers,
                    "linear_executes":consumed*(1 if integrated else 7*layers+1),
                    "glue_executes":consumed*(1 if integrated else 8*layers+1),
                    "invocation_registrations":slot_rebindings, "intermediate_copies":0, "staging_copies":0,
                    "pid":int(config["pid"]),
                    "hidden_copy_bytes":sum(t["hidden_copy_bytes"] for r in runs for t in r["tokens"])}
        if integrated:
            expected.update({k:0 for k in ("append_input_copy_bytes", "attention_input_copy_bytes", "attention_output_copy_bytes")})
        slot_counters = ("slot_live_handles", "slot_peak_handles", "slot_registrations", "slot_deregistrations")
        if slot_mode == "rolling":
            live = layers * int(config["kv_heads"]) * 4
            expected.update(zip(slot_counters, (live, live, live + slot_rebindings, slot_rebindings)))
            if resources["integrated_registrations"] < resources["slot_registrations"]:
                raise ValueError("slot registrations exceed total integrated registrations")
            if resources["slot_registration_ns"] > resources["integrated_registration_ns"]:
                raise ValueError("slot registration time exceeds total registration time")
        elif any(k in resources for k in slot_counters):
            expected.update({k:0 for k in (*slot_counters, "slot_registration_ns", "slot_deregistration_ns")})
        if any(v < 0 for v in resources.values()) or any(resources[k] != v for k,v in expected.items()):
            raise ValueError("AR resource/copy schedule mismatch")
        for run in runs:
            for token in run["tokens"]:
                if (token["hidden_copy_bytes"] != token["rows"]*int(config["hidden_size"])*4 or
                    token["logits_conversion_bytes"] != token["rows"]*int(config["vocab_size"])*4):
                    raise ValueError("AR boundary copy geometry mismatch")
                for field in ("cpu_user_ns", "cpu_system_ns", "storage_read_bytes", "minor_faults", "major_faults"):
                    if token[field] < 0: raise ValueError("invalid AR OS counter")
        result["resources_including_warmup"] = resources
    elif slot_mode == "rolling":
        raise ValueError("rolling slots require complete registration accounting")
    # Older diagnostic receipts predate AR_RESOURCES; do not manufacture its
    # missing counters. Memory remains sampled process RSS, not total DSP RAM.
    memory = {}
    for line in log.splitlines():
        if not line.startswith("BENCH_MEMORY "): continue
        raw = fields(line); phase = raw.pop("phase")
        sample = {k:int(v) for k,v in raw.items()}
        if (phase in memory or sample["pid"] != int(config["pid"]) or sample["samples"] < 1 or
            sample["sampled_peak_rss_kib"] <= 0 or sample["lifetime_hwm_kib"] < sample["sampled_peak_rss_kib"] or
            not 100 <= sample["interval_ms"] <= 10000):
            raise ValueError("invalid AR memory evidence")
        memory[phase] = sample
    result["process_memory"] = memory
    return result
