"""Seven-metric evidence; elapsed time, CPU time and memory scopes stay separate."""
from __future__ import annotations

from .decoder_timing import _fields, _integer, parse_decoder_timings


def _records(log: str, prefix: str, pid: int) -> list[dict[str, str]]:
    result = []
    for line in log.splitlines():
        if line.split(maxsplit=1)[:1] != [prefix]:
            continue
        fields = _fields(line)
        if _integer(fields, "pid") != pid:
            raise ValueError(f"{prefix} PID mismatch")
        result.append(fields)
    return result


def _one(log: str, prefix: str, pid: int) -> dict[str, str]:
    records = _records(log, prefix, pid)
    if len(records) != 1:
        raise ValueError(f"expected one {prefix}")
    return records[0]


def _steps(log: str, *, plan: str, model: dict, pid: int, replay: bool) -> dict:
    timing = parse_decoder_timings(
        log, plan=plan, layers=model["num_hidden_layers"],
        kv_heads=model["num_key_value_heads"], query_heads=model["num_attention_heads"],
        pid=pid, steps=8)
    if timing is None or timing["profiled"]:
        raise ValueError("missing or profiled benchmark timings")
    names = [item["step"] for item in timing["steps"]]
    cpus = _records(log, "BENCH_CPU", pid)
    copies = _records(log, "BENCH_BOUNDARY_COPY", pid)
    if [r.get("step") for r in cpus] != names or [r.get("step") for r in copies] != names:
        raise ValueError("CPU/copy step coverage differs")
    for item in cpus:
        if item.get("scope") != "decoder_step":
            raise ValueError("CPU timer scope differs")
    for item in copies:
        if (_integer(item, "hidden_load_calls") != 1 or
                _integer(item, "hidden_load_bytes") != 128 * model["hidden_size"] * 4 or
                _integer(item, "logits_conversion_output_bytes") != 128 * model["vocab_size"] * 4 or
                _integer(item, "replay") != int(replay)):
            raise ValueError("boundary copy geometry/scope differs")
    return {"timing": timing,
            "cpu_user_ns": sum(_integer(item, "user_ns") for item in cpus),
            "cpu_system_ns": sum(_integer(item, "system_ns") for item in cpus),
            "hidden_load_calls": len(copies),
            "hidden_load_bytes": sum(_integer(item, "hidden_load_bytes") for item in copies),
            "logits_conversion_output_bytes": sum(_integer(item, "logits_conversion_output_bytes") for item in copies),
            "logits_fnv1a64": [_integer(item, "logits_fnv1a64") for item in copies]}


def parse_benchmark_metrics(log: str, *, plan: str, model: dict, pid: int,
                            expected_replays: int, runtime_metrics: dict) -> dict:
    baseline = _steps(log, plan=plan, model=model, pid=pid, replay=False)
    if baseline["timing"] != runtime_metrics["decoder_timings"]:
        raise ValueError("baseline timings differ from canonical runtime metrics")
    allocation = _one(log, "BENCH_ALLOCATION", pid)
    if (allocation.get("coverage") != "application_kv_and_decoder_workspace_subset" or
            _integer(allocation, "additive_to_rss") != 0):
        raise ValueError("memory coverage differs")
    allocations = {key: _integer(allocation, key) for key in ("kv_bytes", "workspace_bytes")}
    if min(allocations.values()) <= 0:
        raise ValueError("missing resident allocation")
    memories = _records(log, "BENCH_MEMORY", pid)
    memory = {}
    for item in memories:
        phase = item.get("phase")
        if phase in memory:
            raise ValueError("duplicate memory phase")
        value = {key: _integer(item, key) for key in
                 ("sampled_peak_rss_kib", "lifetime_hwm_kib", "samples", "interval_ms")}
        if (value["samples"] == 0 or value["sampled_peak_rss_kib"] == 0 or
                value["lifetime_hwm_kib"] < value["sampled_peak_rss_kib"] or
                not 100 <= value["interval_ms"] <= 10000):
            raise ValueError("invalid memory sample evidence")
        memory[phase] = value
    if not {"prepare", "inference", "postrun"}.issubset(memory):
        raise ValueError("missing memory phases")
    monitor = _one(log, "BENCH_MONITOR", pid)
    if any(item["interval_ms"] != _integer(monitor, "interval_ms") for item in memory.values()):
        raise ValueError("memory sampling intervals differ")
    phases = _records(log, "BENCH_PHASE", pid)
    if len({r.get("phase") for r in phases}) != len(phases):
        raise ValueError("duplicate phase accounting")
    phase_metrics = {r["phase"]: {key: _integer(r, key) for key in
                     ("wall_ns", "cpu_user_ns", "cpu_system_ns")} for r in phases}
    if not {"prepare", "inference", "postrun"}.issubset(phase_metrics):
        raise ValueError("missing phase CPU accounting")
    prep_copy = _one(log, "BENCH_PREP_COPY", pid)
    if prep_copy.get("available") != "0" or prep_copy.get("reason") != "adapter_setup_copies_not_instrumented":
        raise ValueError("unknown preparation copy coverage")
    append = runtime_metrics["kv_append_backend"]
    attention = runtime_metrics["attention_backend"]
    decoder = runtime_metrics["decoder_backend"]
    if decoder["host_hidden_load_bytes"] != baseline["hidden_load_bytes"]:
        raise ValueError("hidden copy counter mismatch")
    copies = {
        "scope": "inference_adapter_payload_copies_including_boundary_hidden_load",
        "prepare_copy_bytes": None,
        "prepare_unavailable_reason": prep_copy["reason"],
        "hidden_load_bytes": baseline["hidden_load_bytes"],
        "append_input_bytes": append["adapter_input_copy_bytes"],
        "attention_input_bytes": attention["adapter_input_copy_bytes"],
        "attention_output_bytes": attention["adapter_output_copy_bytes"],
        "host_intermediate_copies": decoder["host_intermediate_copies"],
        "kv_output_staging_copies": append["kv_output_staging_copies"] + attention["kv_output_staging_copies"],
        "logits_conversion_output_bytes_not_memcpy": baseline["logits_conversion_output_bytes"],
    }
    copies["measured_payload_copy_bytes"] = sum(copies[k] for k in
        ("hidden_load_bytes", "append_input_bytes", "attention_input_bytes", "attention_output_bytes"))
    copies["measured_payload_copy_calls"] = (baseline["hidden_load_calls"] +
        append["adapter_input_copies"] + attention["adapter_input_copies"] + attention["adapter_output_copies"])
    if copies["host_intermediate_copies"] or copies["kv_output_staging_copies"]:
        raise ValueError("unexpected intermediate/staging copies")
    cycles = _records(log, "BENCH_SUSTAINED_CYCLE", pid)
    if len(cycles) != expected_replays:
        raise ValueError("sustained cycle coverage differs")
    replay_logs: dict[int, list[str]] = {}
    for line in log.splitlines():
        if line.startswith("BENCH_REPLAY_LOG "):
            _, iteration, content = line.split(" ", 2)
            key, separator, value = iteration.partition("=")
            if key != "iteration" or not separator or not value.isdecimal():
                raise ValueError("invalid replay marker")
            replay_logs.setdefault(int(value), []).append(content)
    if sorted(replay_logs) != list(range(expected_replays)):
        raise ValueError("replay log coverage differs")
    sustained = []
    for index, cycle in enumerate(cycles):
        if _integer(cycle, "iteration") != index or _integer(cycle, "context_reprepare") != 0:
            raise ValueError("invalid resident replay order")
        result = _steps("\n".join(replay_logs[index]), plan=plan, model=model, pid=pid, replay=True)
        if (result["logits_fnv1a64"] != baseline["logits_fnv1a64"] or
                result["timing"]["duration_ns"] != _integer(cycle, "decoder_ns") or
                _integer(cycle, "reset_bytes") != allocations["kv_bytes"] - 256 or
                _integer(cycle, "wall_ns") < _integer(cycle, "decoder_ns") + _integer(cycle, "reset_ns")):
            raise ValueError("sustained timing/reset/logits mismatch")
        result.update(iteration=index, reset_ns=_integer(cycle, "reset_ns"),
                      wall_ns=_integer(cycle, "wall_ns"), context_reprepare=False)
        result["duration_increase_vs_initial_pct"] = (
            result["timing"]["duration_ns"] / baseline["timing"]["duration_ns"] - 1) * 100
        sustained.append(result)
    if expected_replays:
        begin = _one(log, "BENCH_SUSTAINED_BEGIN", pid)
        end = _one(log, "BENCH_SUSTAINED_END", pid)
        if (begin.get("kv_reset") != "full_payload_and_sequence" or
                _integer(begin, "context_reprepare") != 0 or _integer(begin, "chunks") != 8 or
                _integer(begin, "rows") != 128 or _integer(begin, "baseline_outputs_preserved") != 1 or
                _integer(begin, "repeats") != expected_replays or _integer(end, "repeats") != expected_replays or
                "sustained" not in memory):
            raise ValueError("sustained protocol differs")
    return {"schema_version": 1, "baseline": baseline, "memory": memory,
            "memory_scope": "sampled_process_RSS_and_lifetime_HWM_not_total_HTP_memory",
            "allocation_subset": allocations, "copies": copies, "phases": phase_metrics,
            "sampler_cpu_ns": _integer(monitor, "sampler_cpu_ns"), "sustained": sustained,
            "replay_correctness": "full_logits_FNV1a64_match_not_cryptographic_byte_proof"}
