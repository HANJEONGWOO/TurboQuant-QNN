#!/usr/bin/env python3
"""Validate per-slice HTP diagnostic clocks; slice work is not op wall time."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from scripts.validation.decode_benchmark import validate_profile_coverage
from scripts.validation.decoder_layer_profile import parse_profile
from turboquant_qnn.runtime.decode_metrics import parse_decode_metrics

PREFIX = "TQ_KERNEL_DIAG"
HZ = 19_200_000
QTIMER_LIMIT = 1 << 56
UINT64_MAX = (1 << 64) - 1
STAGES = ("k", "qk", "softmax", "v", "pv", "normalize")
TIMESTAMPS = ("start", "enc0", "enc1", "att0", "end")
FIELDS = {"schema", "target", "kind", "rows", "position", "sequence", "slice", "slices", "kv",
          *TIMESTAMPS, *STAGES, "token_visits", "normalizations", "timer_reads", "calibration_pairs",
          "calibration_min", "calibration_sum", "status", "hz"}
GEOMETRY = {"query_heads": 16, "kv_heads": 8, "head_dim": 128, "row_block": 4}
FARF_PART_FIELDS = (
    {"t", "r", "pos", "seq", "ns"}, {"kv", "st", "hz", "e0"},
    {"e1", "a0", "end"}, {"k", "qk", "sm"}, {"vv", "pv", "no", "tv"},
    {"nn", "tr", "cp", "cm", "cs"},
)


def _farf_records(log: str) -> list[dict]:
    groups = {}
    for line_number, line in enumerate(log.splitlines(), 1):
        if line.count(PREFIX) != 1:
            raise ValueError("FARF evidence requires exactly one kernel marker per line")
        prefix, payload = line.split(PREFIX, 1)
        if not payload.startswith(" "):
            raise ValueError("malformed FARF kernel marker")
        values = {}
        for field in payload.split():
            match = re.fullmatch(r"([a-z][a-z0-9]*)=([A-Za-z0-9_]+)", field)
            if not match or match[1] in values:
                raise ValueError("malformed or duplicate FARF field")
            key, value = match[1], match[2]
            if key == "t":
                values[key] = value
            else:
                if not value.isascii() or not value.isdigit() or int(value) > UINT64_MAX:
                    raise ValueError("FARF field must be uint64")
                values[key] = int(value)
        if (values.get("v") != 2 or values.get("n") != 6
                or values.get("p") not in range(6)):
            raise ValueError("unsupported FARF frame version/count/part")
        part = values["p"]
        if set(values) != {"v", "id", "s", "p", "n"} | FARF_PART_FIELDS[part]:
            raise ValueError("missing or unknown FARF part fields")
        if values["id"] >= QTIMER_LIMIT or values["s"] >= 1 << 32:
            raise ValueError("invalid FARF frame identity")
        parts = groups.setdefault((values["id"], values["s"]), {})
        if part in parts:
            raise ValueError("duplicate FARF frame part")
        parts[part] = (values, {"part": part, "arrival_line": line_number, "transport_prefix": prefix})
    records = []
    for (start, slice_index), parts in groups.items():
        if set(parts) != set(range(6)):
            raise ValueError("incomplete FARF frame group")
        values = {key: value for part, _ in parts.values() for key, value in part.items()
                  if key not in {"v", "id", "s", "p", "n"}}
        record = {"schema": 1, "target": values["t"], "kind": "chunk", "rows": values["r"],
                  "position": values["pos"], "sequence": values["seq"], "slices": values["ns"],
                  "slice": slice_index, "start": start, "kv": values["kv"], "status": values["st"],
                  "hz": values["hz"], "enc0": values["e0"], "enc1": values["e1"], "att0": values["a0"],
                  "end": values["end"], "k": values["k"], "qk": values["qk"], "softmax": values["sm"],
                  "v": values["vv"], "pv": values["pv"], "normalize": values["no"],
                  "token_visits": values["tv"], "normalizations": values["nn"], "timer_reads": values["tr"],
                  "calibration_pairs": values["cp"], "calibration_min": values["cm"], "calibration_sum": values["cs"]}
        if record["target"] != "htp":
            raise ValueError("FARF requires real HTP records")
        _validate_record(record)
        record["transport_parts"] = [parts[part][1] for part in range(6)]
        record["arrival_line"] = min(part[1]["arrival_line"] for part in parts.values())
        records.append(record)
    if not records:
        raise ValueError("absent FARF diagnostics")
    return records


def _records(log: str, *, farf: bool = False) -> list[dict]:
    if farf:
        return _farf_records(log)
    records = []
    for line_number, line in enumerate(log.splitlines(), 1):
        if PREFIX not in line:
            continue
        if line.count(PREFIX) != 1:
            raise ValueError(f"line {line_number}: duplicate kernel markers")
        if not line.startswith(PREFIX + " "):
            raise ValueError(f"line {line_number}: embedded or malformed kernel marker")
        values = {}
        for field in line.split()[1:]:
            match = re.fullmatch(r"([a-z][a-z0-9_]*)=([A-Za-z0-9_]+)", field)
            if not match or match[1] in values:
                raise ValueError(f"line {line_number}: malformed or duplicate kernel field")
            values[match[1]] = match[2]
        if set(values) != FIELDS:
            raise ValueError(f"line {line_number}: missing or unknown kernel fields")
        if values["target"] != "htp" or values["kind"] != "chunk":
            raise ValueError("real HTP chunk diagnostics required; host timings are not measurements")
        record = {"target": values.pop("target"), "kind": values.pop("kind")}
        for key, value in values.items():
            if not value.isascii() or not value.isdigit():
                raise ValueError(f"line {line_number}: kernel counters must be unsigned integers")
            number = int(value)
            if number > UINT64_MAX:
                raise ValueError("kernel integer exceeds uint64")
            record[key] = number
        _validate_record(record)
        record["arrival_line"] = line_number
        records.append(record)
    if not records:
        raise ValueError("absent kernel diagnostics")
    return records


def _validate_record(record: dict) -> None:
    if record["schema"] != 1 or record["status"] != 0 or record["hz"] != HZ:
        raise ValueError("unsupported/failed kernel diagnostic or wrong timer frequency")
    if (record["rows"] not in (1, 128) or record["sequence"] != record["position"] + record["rows"]
            or record["sequence"] > 1024 or record["kv"] == 0
            or not 0 < record["slices"] < 1 << 32 or not 0 <= record["slice"] < record["slices"]):
        raise ValueError("invalid kernel geometry, pointer or slice count")
    stamps = [record[key] for key in TIMESTAMPS]
    if any(tick >= QTIMER_LIMIT for tick in stamps) or stamps != sorted(stamps):
        raise ValueError("invalid 56-bit qtimer interval; wrap is not inferred")
    work = sum(record[key] for key in STAGES)
    if work > record["end"] - record["att0"]:
        raise ValueError("slice stage work exceeds its attention interval")
    # QHPI may assign more slices than KV heads. Idle slices are legitimate,
    # but their attention loop counters and stage work must all be zero.
    owned_heads = len(range(record["slice"], GEOMETRY["kv_heads"], record["slices"]))
    visits = owned_heads * sum(record["position"] + min(base + GEOMETRY["row_block"], record["rows"])
                               for base in range(0, record["rows"], GEOMETRY["row_block"]))
    normalizations = owned_heads * record["rows"] * (GEOMETRY["query_heads"] // GEOMETRY["kv_heads"])
    if (record["token_visits"] != visits or record["normalizations"] != normalizations
            or record["timer_reads"] != 5 + 10 * visits + 2 * normalizations):
        raise ValueError("kernel visit/normalization/timer-read counts differ from geometry")
    if owned_heads == 0 and work != 0:
        raise ValueError("idle kernel slice reports stage work")
    if (record["calibration_pairs"] != 16 or record["calibration_min"] >= QTIMER_LIMIT
            or record["calibration_sum"] < 16 * record["calibration_min"]
            or record["calibration_sum"] >= 16 * QTIMER_LIMIT):
        raise ValueError("invalid timer-pair calibration")


def _groups(records: list[dict]) -> list[dict]:
    # Synchronous graphExecute finishes every slice before the next graph can
    # execute. Thus complete groups are contiguous by GLOBAL DSP start time,
    # even when rawlog delivers records much later or in arbitrary order.
    ordered = sorted(records, key=lambda record: (record["start"], record["end"], record["slice"]))
    if max(record["end"] for record in ordered) - ordered[0]["start"] >= QTIMER_LIMIT // 2:
        raise ValueError("ambiguous qtimer epoch/wrap across capture")
    result, cursor, previous_end = [], 0, -1
    while cursor < len(ordered):
        first = ordered[cursor]
        count = first["slices"]
        if count > len(ordered) - cursor:
            raise ValueError("incomplete kernel slice group")
        selected = ordered[cursor:cursor + count]
        identity = ("rows", "position", "sequence", "slices", "kv")
        if any(any(record[key] != first[key] for key in identity) for record in selected):
            raise ValueError("kernel interval group mixes different invocations")
        if {record["slice"] for record in selected} != set(range(count)):
            raise ValueError("missing or duplicate kernel slices")
        start, end = first["start"], max(record["end"] for record in selected)
        if start < previous_end or end <= start:
            raise ValueError("overlapping/empty sequential kernel invocation envelopes")
        stage_work = {key: sum(record[key] for record in selected) for key in STAGES}
        calibration_pairs = sum(record["calibration_pairs"] for record in selected)
        calibration_sum = sum(record["calibration_sum"] for record in selected)
        result.append({
            "rows": first["rows"], "position": first["position"], "sequence_length": first["sequence"],
            "slices": count, "kv_association": first["kv"], "start_tick": start, "end_tick": end,
            "op_envelope_ticks": end - start,
            "encode_slice_elapsed_ticks": sum(record["enc1"] - record["enc0"] for record in selected),
            "attention_slice_elapsed_ticks": sum(record["end"] - record["att0"] for record in selected),
            "stage_work_ticks": stage_work,
            "token_visits": sum(record["token_visits"] for record in selected),
            "normalizations": sum(record["normalizations"] for record in selected),
            "instrumentation_timer_reads": sum(record["timer_reads"] for record in selected),
            "calibration": {"pairs": calibration_pairs, "sum_ticks": calibration_sum,
                            "minimum_pair_ticks": min(record["calibration_min"] for record in selected),
                            "mean_pair_ticks": calibration_sum / calibration_pairs,
                            "additional_timer_reads": 2 * calibration_pairs},
            "slice_records": sorted(selected, key=lambda record: record["slice"]),
        })
        previous_end = end
        cursor += count
    return result


def _summary(groups: list[dict]) -> dict:
    stages = {key: sum(group["stage_work_ticks"][key] for group in groups) for key in STAGES}
    denominator = sum(stages.values())
    pairs = sum(group["calibration"]["pairs"] for group in groups)
    calibration_sum = sum(group["calibration"]["sum_ticks"] for group in groups)
    envelope = sum(group["op_envelope_ticks"] for group in groups)
    return {
        "invocations": len(groups), "slice_records": sum(group["slices"] for group in groups),
        "sum_op_envelope_ticks": envelope, "sum_op_envelope_ms": envelope * 1000 / HZ,
        "encode_slice_elapsed_ms": sum(group["encode_slice_elapsed_ticks"] for group in groups) * 1000 / HZ,
        "attention_slice_elapsed_ms": sum(group["attention_slice_elapsed_ticks"] for group in groups) * 1000 / HZ,
        "stage_work_ticks": stages, "stage_work_denominator_ticks": denominator,
        "stage_work_ms": {key: value * 1000 / HZ for key, value in stages.items()},
        "stage_share_of_instrumented_stage_work_percent": {
            key: value * 100 / denominator if denominator else None for key, value in stages.items()},
        "token_visits": sum(group["token_visits"] for group in groups),
        "normalizations": sum(group["normalizations"] for group in groups),
        "instrumentation_timer_reads": sum(group["instrumentation_timer_reads"] for group in groups),
        "calibration": {"pairs": pairs, "sum_ticks": calibration_sum,
                        "minimum_pair_ticks": min((group["calibration"]["minimum_pair_ticks"] for group in groups), default=None),
                        "mean_pair_ticks": calibration_sum / pairs if pairs else None,
                        "additional_timer_reads": 2 * pairs},
    }


def parse_kernel_diagnostic(profile_log: str, native_log: str, kernel_log: str | None = None) -> dict:
    """Parse complete raw logs, not arrival-order or pointer-to-layer guesses."""
    metrics = parse_decode_metrics(native_log, profiling=True)
    config = metrics["config"]
    if (config["plan"] != "decoder-layer-fused-encode-attention"
            or int(config["layers"]) != 28 or int(config.get("hidden_size", 0)) != 2048
            or int(config.get("kv_heads", 0)) != 8 or int(config["prefill_tokens"]) != 128):
        raise ValueError("kernel parser requires Qwen3-1.7B fused QH16/KVH8/D128/M128+M1")
    profile = validate_profile_coverage(parse_profile(profile_log), metrics)
    if kernel_log is not None and PREFIX in profile_log:
        raise ValueError("mixed stderr/FARF kernel record sources")
    records = _records(profile_log if kernel_log is None else kernel_log, farf=kernel_log is not None)
    groups = _groups(records)
    if len(groups) != profile["invocation_count"]:
        raise ValueError("kernel group count differs from complete QNN/AR schedule")
    # Qtimer and host clocks need not share an epoch. Only DSP chronological
    # order is joined to the synchronous QNN/AR order; durations share time
    # units, but QNN cycle counters are never converted using this frequency.
    tick_ns_ceiling = (1_000_000_000 + HZ - 1) // HZ
    for index, (group, invocation) in enumerate(zip(groups, profile["invocations"])):
        if any(group[key] != invocation[key] for key in ("rows", "position", "sequence_length")):
            raise ValueError("chronological DSP invocation differs from QNN/AR schedule")
        if group["op_envelope_ticks"] * 1_000_000_000 > (invocation["graph_ns"] + tick_ns_ceiling) * HZ:
            raise ValueError("DSP work envelope exceeds containing QNN Graph wall interval")
        group.update(invocation_index=index, layer=invocation["layer"], iteration=invocation["iteration"],
                     warmup=invocation["warmup"], token_index=invocation["token_index"],
                     phase="prefill" if invocation["token_index"] == 0 else "decode",
                     qnn_graph_wall_ns=invocation["graph_ns"])
    measured = [group for group in groups if not group["warmup"]]
    return {
        "schema_version": 1, "timer": {"source": "HAP_perf_get_qtimer_count", "bits": 56, "hz": HZ},
        "geometry": GEOMETRY, "timing_eligible": False,
        "scope": "instrumented fused encode-append-attention only; not full decoder wall attribution",
        "warnings": [
            "Records are correlated by global DSP intervals, never log arrival order or kv pointer as layer.",
            "Op envelope is max(slice end)-min(slice start). Slice work sums overlap and are not additive wall time.",
            "Stage shares use only the six instrumented slice-stage work sums as denominator.",
            "Calibration is measured after work and never subtracted. It and logging may perturb peer slices.",
            "Envelope ends before final slice calibration/logging; graph execution includes these extra costs.",
            "Qtimer ticks are 19.2MHz elapsed time, not NPU compute cycles. No energy, PPL or unprofiled latency claim.",
        ],
        "input_sha256": {"profile_log": hashlib.sha256(profile_log.encode()).hexdigest(),
                         "native_log": hashlib.sha256(native_log.encode()).hexdigest(),
                         **({"kernel_log": hashlib.sha256(kernel_log.encode()).hexdigest()}
                            if kernel_log is not None else {})},
        "transport": "farf-v2-logcat" if kernel_log is not None else "raw-stderr",
        "transport_record_lines": sum(len(record.get("transport_parts", [None])) for record in records),
        "invocation_count": len(groups), "slice_record_count": sum(group["slices"] for group in groups),
        "warmup": _summary([group for group in groups if group["warmup"]]),
        "measured": _summary(measured),
        "measured_prefill": _summary([group for group in measured if group["phase"] == "prefill"]),
        "measured_decode": _summary([group for group in measured if group["phase"] == "decode"]),
        "invocations": groups,
    }


def render(report: dict) -> str:
    lines = ["# Instrumented HTP Encode-Append-Attention", "",
             "56-bit global qtimer, 19.2 MHz. Diagnostic measurements only.", "",
             "| Measured phase | Op envelopes summed (ms) | Encode slice elapsed sum (ms) | Attention slice elapsed sum (ms) | Timer reads |",
             "|---|---:|---:|---:|---:|"]
    for name in ("measured_prefill", "measured_decode"):
        item = report[name]
        lines.append(f"| {name.removeprefix('measured_')} | {item['sum_op_envelope_ms']:.3f} | {item['encode_slice_elapsed_ms']:.3f} | {item['attention_slice_elapsed_ms']:.3f} | {item['instrumentation_timer_reads']} |")
    lines += ["", "The two slice-sum columns overlap across slices and must not be added to or compared as shares of op wall time.", "",
              "| Stage | Measured slice-stage work (ms) | Share of instrumented stage work (%) |",
              "|---|---:|---:|"]
    for stage in STAGES:
        value = report["measured"]["stage_share_of_instrumented_stage_work_percent"][stage]
        share = "n/a" if value is None else f"{value:.3f}"
        lines.append(f"| {stage} | {report['measured']['stage_work_ms'][stage]:.3f} | {share} |")
    calibration = report["measured"]["calibration"]
    lines += ["", f"Calibration: {calibration['pairs']} empty timer pairs; minimum {calibration['minimum_pair_ticks']} ticks; mean {calibration['mean_pair_ticks']} ticks. Its {calibration['additional_timer_reads']} additional timer reads are separate from stage instrumentation reads. No correction/subtraction is applied.", ""]
    lines.extend(f"- {warning}" for warning in report["warnings"])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-log", type=Path, required=True)
    parser.add_argument("--native-log", type=Path, required=True)
    parser.add_argument("--kernel-log", type=Path, help="separate filtered FARF logcat records")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path)
    args = parser.parse_args(argv)
    outputs = [args.output_json] + ([args.output_markdown] if args.output_markdown else [])
    inputs = {args.profile_log.resolve(), args.native_log.resolve()}
    if args.kernel_log:
        inputs.add(args.kernel_log.resolve())
    if (len({path.resolve() for path in outputs}) != len(outputs)
            or any(path.exists() or path.resolve() in inputs for path in outputs)):
        parser.error("use fresh, distinct output paths outside input files")
    try:
        # Preserve raw newline bytes so recorded SHA256 values bind the actual
        # input files even when a log was copied through a CRLF environment.
        report = parse_kernel_diagnostic(args.profile_log.read_bytes().decode("utf-8"),
                                         args.native_log.read_bytes().decode("utf-8"),
                                         args.kernel_log.read_bytes().decode("utf-8") if args.kernel_log else None)
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as error:
        parser.error(str(error))
    report["provenance"] = {"profile_log": str(args.profile_log.resolve()), "native_log": str(args.native_log.resolve())}
    if args.kernel_log:
        report["provenance"]["kernel_log"] = str(args.kernel_log.resolve())
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    if args.output_markdown:
        args.output_markdown.write_text(render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
