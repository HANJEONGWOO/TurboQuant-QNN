"""Synthetic DSP clocks validate correlation, not hardware performance claims."""
from __future__ import annotations

import copy
import hashlib
import json
import random
import re

import pytest

from scripts.validation.kernel_diagnostic import (
    HZ, QTIMER_LIMIT, STAGES, _groups, _records, main,
    parse_kernel_diagnostic, render,
)
from test_decode_metrics import evidence


def record(*, start=1_000_000, rows=128, position=0, slice_index=0, slices=8):
    owned = len(range(slice_index, 8, slices))
    visits = owned * sum(position + min(base + 4, rows) for base in range(0, rows, 4))
    normalizations = owned * rows * 2
    return {
        "schema": 1, "target": "htp", "kind": "chunk", "rows": rows,
        "position": position, "sequence": position + rows,
        "slice": slice_index, "slices": slices,
        # Deliberately the SAME association for every layer and repetition.
        "kv": 12345678, "start": start, "enc0": start + 10,
        "enc1": start + 1010, "att0": start + 1020, "end": start + 20_000,
        **dict.fromkeys(STAGES[:-1], visits), "normalize": normalizations,
        "token_visits": visits, "normalizations": normalizations,
        "timer_reads": 5 + 10 * visits + 2 * normalizations,
        "calibration_pairs": 16, "calibration_min": 1, "calibration_sum": 16,
        "status": 0, "hz": HZ,
    }


def line(item):
    return "TQ_KERNEL_DIAG " + " ".join(f"{key}={value}" for key, value in item.items())


def farf_lines(item, prefix="SDK-prefix "):
    parts = [
        {"t": item["target"], "r": item["rows"], "pos": item["position"], "seq": item["sequence"], "ns": item["slices"]},
        {"kv": item["kv"], "st": item["status"], "hz": item["hz"], "e0": item["enc0"]},
        {"e1": item["enc1"], "a0": item["att0"], "end": item["end"]},
        {"k": item["k"], "qk": item["qk"], "sm": item["softmax"]},
        {"vv": item["v"], "pv": item["pv"], "no": item["normalize"], "tv": item["token_visits"]},
        {"nn": item["normalizations"], "tr": item["timer_reads"], "cp": item["calibration_pairs"],
         "cm": item["calibration_min"], "cs": item["calibration_sum"]},
    ]
    return [prefix + line({"v": 2, "id": item["start"], "s": item["slice"], "p": index, "n": 6, **part})
            for index, part in enumerate(parts)]


def invocation_records(index=0, *, rows=128, position=0, slices=8):
    return [record(start=1_000_000 + index * 50_000 + slice_index * 3,
                   rows=rows, position=position, slice_index=slice_index, slices=slices)
            for slice_index in range(slices)]


def logs(*, warmups=1, slices=8):
    native = evidence(warmups=warmups).replace(
        "AR_CONFIG ", "AR_CONFIG hidden_size=2048 kv_heads=8 ")
    native = re.sub(r"\b(ready_ns|interval_ns|ttft_ns|decode_ns|graph_ns|integrated_ns)=(\d+)",
                    lambda match: f"{match[1]}={int(match[2]) * 1_000_000}", native)
    profile_lines, records = [], []
    for iteration in range(warmups + 1):
        for token in range(3):
            position, rows = (0, 128) if token == 0 else (127 + token, 1)
            for layer in range(28):
                index = (iteration * 3 + token) * 28 + layer
                graph_ns = 500_000_000 // 28
                if layer == 27:
                    graph_ns += 500_000_000 % 28
                identity = f"layer={layer} position={position} rows={rows}"
                profile_lines.append(
                    f"DECODER_LAYER_PROFILE_EXECUTE {identity} sequence_length={position + rows}"
                    f" level=2 graph_ns={graph_ns} status=0")
                event = {"layer": layer, "position": position, "rows": rows,
                         "id": 1, "parent": None, "depth": 0, "type": 3003,
                         "unit": 3, "value": 1, "identifier": "Accelerator"}
                profile_lines.append("DECODER_LAYER_PROFILE_EVENT " + json.dumps(event))
                profile_lines.append(
                    f"DECODER_LAYER_PROFILE_SUMMARY {identity} events=1 collection_ns=3 complete=1")
                records.extend(invocation_records(index, rows=rows, position=position, slices=slices))
    return native, profile_lines, records


def profile_log(profile_lines, records, *, shuffle=True):
    records = list(records)
    if shuffle:
        random.Random(117).shuffle(records)
    # Async delivery can lag far behind QNN events and invert slice order.
    return "\n".join([*profile_lines, *(line(item) for item in records)]) + "\n"


@pytest.fixture(scope="module")
def complete_logs():
    native, profile, records = logs()
    return native, profile_log(profile, records)


def test_global_dsp_order_correlates_shuffled_slices_and_repeated_warmups(complete_logs):
    native, profile = complete_logs
    parsed = parse_kernel_diagnostic(profile, native)
    assert parsed["timing_eligible"] is False
    assert parsed["timer"] == {"source": "HAP_perf_get_qtimer_count", "bits": 56, "hz": HZ}
    assert parsed["invocation_count"] == 168
    assert parsed["slice_record_count"] == 168 * 8
    assert parsed["warmup"]["invocations"] == parsed["measured"]["invocations"] == 84
    assert parsed["measured_prefill"]["invocations"] == 28
    assert parsed["measured_decode"]["invocations"] == 56
    assert [item["layer"] for item in parsed["invocations"]] == list(range(28)) * 6
    assert {item["kv_association"] for item in parsed["invocations"]} == {12345678}
    for index in (0, 84):
        item = parsed["invocations"][index]
        assert item["position"] == 0
        assert item["iteration"] == index // 84
        assert item["warmup"] is (index == 0)
        assert item["phase"] == "prefill"
        assert [entry["slice"] for entry in item["slice_records"]] == list(range(8))
    assert parsed["input_sha256"]["profile_log"] == hashlib.sha256(profile.encode()).hexdigest()
    assert parsed["input_sha256"]["native_log"] == hashlib.sha256(native.encode()).hexdigest()


def test_stage_work_shares_never_use_parallel_op_wall_as_denominator(complete_logs):
    parsed = parse_kernel_diagnostic(complete_logs[1], complete_logs[0])
    first = parsed["invocations"][0]
    assert first["op_envelope_ticks"] == 20_021
    assert sum(first["stage_work_ticks"].values()) > first["op_envelope_ticks"]
    summary = parsed["measured"]
    assert sum(summary["stage_share_of_instrumented_stage_work_percent"].values()) == pytest.approx(100)
    assert summary["stage_work_denominator_ticks"] == sum(summary["stage_work_ticks"].values())
    assert summary["calibration"]["pairs"] == 84 * 8 * 16
    assert summary["calibration"]["mean_pair_ticks"] == 1
    assert summary["calibration"]["additional_timer_reads"] == 84 * 8 * 32
    assert "No correction/subtraction" in render(parsed)


def test_idle_slices_and_equal_qtimer_ticks_are_valid():
    native, profile, records = logs(warmups=0, slices=12)
    for item in records:
        if item["slice"] >= 8:
            assert item["timer_reads"] == 5
            assert all(item[key] == 0 for key in (*STAGES, "token_visits", "normalizations"))
            item.update(enc0=item["start"], enc1=item["start"], att0=item["start"], end=item["start"])
            item.update(calibration_min=0, calibration_sum=0)
    parsed = parse_kernel_diagnostic(profile_log(profile, records), native)
    assert parsed["slice_record_count"] == 84 * 12
    assert parsed["measured"]["calibration"]["minimum_pair_ticks"] == 0
    assert parsed["warmup"]["invocations"] == 0


@pytest.mark.parametrize("field,value", [
    ("schema", 2), ("target", "host_test"), ("kind", "decode"), ("status", 1),
    ("hz", 1_000_000_000), ("rows", 16), ("position", 1), ("sequence", 129),
    ("kv", 0), ("slices", 0), ("slices", 1 << 32), ("slice", 8),
    ("start", QTIMER_LIMIT), ("enc0", 999999), ("end", 1_000_500),
    ("k", 20_000), ("token_visits", 2111), ("normalizations", 255),
    ("timer_reads", 21636), ("calibration_pairs", 15),
    ("calibration_min", QTIMER_LIMIT), ("calibration_sum", 15),
    ("calibration_sum", 16 * QTIMER_LIMIT), ("kv", 1 << 64),
])
def test_invalid_raw_record_fields_are_rejected(field, value):
    item = record()
    item[field] = value
    with pytest.raises(ValueError):
        _records(line(item))


@pytest.mark.parametrize("change", [
    lambda text: text.replace("schema=1 ", ""),
    lambda text: text + " schema=1",
    lambda text: text + " mystery=1",
    lambda text: text.replace("slice=0 ", "slice=-1 "),
    lambda text: text.replace("kv=12345678", "kv=1.5"),
    lambda text: text.replace("kv=12345678", "kv=nan"),
    lambda text: "interleaved " + text,
    lambda text: "TQ_KERNEL_DIAG",
])
def test_malformed_or_embedded_records_rejected(change):
    with pytest.raises(ValueError):
        _records(change(line(record())))


def test_absent_records_rejected():
    with pytest.raises(ValueError, match="absent"):
        _records("ordinary log")


def test_idle_slice_must_have_no_instrumented_work():
    item = record(slices=12, slice_index=8)
    item["k"] = 1
    with pytest.raises(ValueError, match="idle"):
        _records(line(item))


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "kv", "overlap", "epoch"])
def test_incomplete_or_ambiguous_chronological_groups_rejected(mutation):
    records = invocation_records() + invocation_records(1)
    if mutation == "missing":
        records.pop(3)
    elif mutation == "duplicate":
        records[3] = copy.deepcopy(records[2])
    elif mutation == "kv":
        records[3]["kv"] += 1
    elif mutation == "overlap":
        for item in records[8:]:
            for key in ("start", "enc0", "enc1", "att0", "end"):
                item[key] -= 40_000
    elif mutation == "epoch":
        for item in records[8:]:
            for key in ("start", "enc0", "enc1", "att0", "end"):
                item[key] += QTIMER_LIMIT - 2_000_000
    with pytest.raises(ValueError):
        _groups(_records("\n".join(map(line, records))))


def test_group_count_binds_complete_qnn_schedule():
    native, profile, records = logs()
    with pytest.raises(ValueError, match="group count"):
        parse_kernel_diagnostic(profile_log(profile, records[:-8]), native)


def test_dsp_schedule_cannot_be_mapped_only_by_repeated_positions():
    native, profile, records = logs()
    for index in range(8):
        records[index] = record(start=records[index]["start"], rows=1, position=128, slice_index=index)
    with pytest.raises(ValueError, match="chronological"):
        parse_kernel_diagnostic(profile_log(profile, records), native)


def test_qnn_event_coverage_binds_native_token_times():
    native, profile, records = logs()
    profile[0] = profile[0].replace("graph_ns=17857142", "graph_ns=17857143")
    with pytest.raises(ValueError, match="AR integrated"):
        parse_kernel_diagnostic(profile_log(profile, records), native)


def test_op_envelope_cannot_exceed_containing_graph_time():
    native, profile, records = logs()
    # Preserve all valid DSP internal relationships, but enlarge the time scale.
    for item in records:
        for key in ("start", "enc0", "enc1", "att0", "end"):
            item[key] *= 100
    with pytest.raises(ValueError, match="containing QNN"):
        parse_kernel_diagnostic(profile_log(profile, records), native)


@pytest.mark.parametrize("before,after", [
    ("hidden_size=2048", "hidden_size=2560"), ("kv_heads=8", "kv_heads=4"),
    ("hidden_size=2048 ", ""),
    ("decoder-layer-fused-encode-attention", "decoder-layer-separate-encode-attention"),
])
def test_wrong_model_or_kernel_plan_rejected(complete_logs, before, after):
    native, profile = complete_logs
    with pytest.raises(ValueError):
        parse_kernel_diagnostic(profile, native.replace(before, after))


def test_cli_writes_fresh_raw_hash_bound_report(tmp_path, complete_logs):
    native, profile = complete_logs
    native_path, profile_path = tmp_path / "native.log", tmp_path / "profile.log"
    native_path.write_text(native)
    profile_path.write_text(profile)
    output, markdown = tmp_path / "result.json", tmp_path / "result.md"
    args = ["--native-log", str(native_path), "--profile-log", str(profile_path),
            "--output-json", str(output), "--output-markdown", str(markdown)]
    assert main(args) == 0
    parsed = json.loads(output.read_text())
    assert parsed["provenance"]["profile_log"] == str(profile_path.resolve())
    assert parsed["input_sha256"]["profile_log"] == hashlib.sha256(profile_path.read_bytes()).hexdigest()
    assert "not additive wall time" in markdown.read_text()
    with pytest.raises(SystemExit):
        main(args)
    with pytest.raises(SystemExit):
        main(["--native-log", str(native_path), "--profile-log", str(profile_path),
              "--output-json", str(profile_path)])


def test_cli_hashes_actual_crlf_log_bytes(tmp_path, complete_logs):
    native, profile = complete_logs
    native_path, profile_path = tmp_path / "native.log", tmp_path / "profile.log"
    native_path.write_bytes(native.replace("\n", "\r\n").encode())
    profile_path.write_bytes(profile.replace("\n", "\r\n").encode())
    output = tmp_path / "report.json"
    assert main(["--native-log", str(native_path), "--profile-log", str(profile_path),
                 "--output-json", str(output)]) == 0
    parsed = json.loads(output.read_text())
    assert parsed["input_sha256"]["profile_log"] == hashlib.sha256(profile_path.read_bytes()).hexdigest()
    assert parsed["input_sha256"]["native_log"] == hashlib.sha256(native_path.read_bytes()).hexdigest()


def test_farf_prefixes_are_preserved_without_changing_qnn_log():
    native, profile, records = logs(warmups=0)
    qnn = "\n".join(profile) + "\n"
    random.Random(51).shuffle(records)
    frames = [frame for item in records for frame in farf_lines(item, "file.cpp:99 DSP[123]: ")]
    random.Random(18).shuffle(frames)
    farf = "\n".join(frames) + "\n"
    result = parse_kernel_diagnostic(qnn, native, farf)
    assert result["transport"] == "farf-v2-logcat"
    assert result["slice_record_count"] == len(records)
    assert result["transport_record_lines"] == len(records) * 6
    assert result["input_sha256"]["kernel_log"] == hashlib.sha256(farf.encode()).hexdigest()
    assert result["input_sha256"]["profile_log"] == hashlib.sha256(qnn.encode()).hexdigest()
    assert result["invocations"][0]["slice_records"][0]["transport_parts"][0]["transport_prefix"] == "file.cpp:99 DSP[123]: "


@pytest.mark.parametrize("transform", [
    lambda text: text + " TQ_KERNEL_DIAG",
    lambda text: text + " arbitrary-suffix",
    lambda text: text.rsplit(" ", 1)[0],
    lambda text: text.replace("v=2", "v=2 v=2"),
    lambda text: "unrelated app message\n" + text,
])
def test_farf_transport_does_not_relax_record_schema(transform):
    with pytest.raises(ValueError):
        _records(transform("\n".join(farf_lines(record()))), farf=True)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unknown", "identity", "version", "old-schema"])
def test_farf_v2_requires_complete_unique_parts(mutation):
    frames = farf_lines(record())
    if mutation == "missing":
        frames.pop()
    elif mutation == "duplicate":
        frames.append(frames[0])
    elif mutation == "unknown":
        frames[0] = frames[0].replace("p=0", "p=6")
    elif mutation == "identity":
        frames[0] = frames[0].replace("id=1000000", "id=1000001")
    elif mutation == "version":
        frames[0] = frames[0].replace("v=2", "v=3")
    else:
        frames = ["SDK-prefix " + line(record())]
    with pytest.raises(ValueError):
        _records("\n".join(frames), farf=True)


def test_farf_and_stderr_records_cannot_be_silently_mixed(complete_logs):
    native, profile = complete_logs
    with pytest.raises(ValueError, match="mixed"):
        parse_kernel_diagnostic(profile, native, line(record()))
