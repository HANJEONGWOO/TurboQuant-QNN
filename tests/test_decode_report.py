import copy
import json
import struct
import pytest
from scripts.validation.decode_report import compare, read_case
from scripts.validation.decode_benchmark import sha256
from test_decode_metrics import evidence
from turboquant_qnn.runtime.decode_metrics import parse_decode_metrics


def case():
    return {"model":{"id":"Qwen/Qwen3-1.7B"},"source_manifest_sha256":"source", "prompt_sha256":"prompt",
            "runner_sha256":"runner","tokens":[1,2,3],"kv_bytes":4096,"kv_sha256":"cache",
            "config":{k:"128" for k in ("prefill_tokens","generated_tokens","warmup_runs",
                      "warmup_generated_tokens","measurement_runs","capacity")},
            "settings":{"max_ap":35,"max_battery":32.5,"max_skin":34}}


def test_equivalent_measured_conditions():
    compare([case(),case()])


@pytest.mark.parametrize("key",["model","source_manifest_sha256","prompt_sha256","runner_sha256",
                              "tokens","kv_bytes","kv_sha256","capacity","max_battery"])
def test_invalid_comparisons_rejected(key):
    original=case(); other=copy.deepcopy(original)
    if key=="capacity": other["config"][key]="1024"
    elif key=="max_battery": other["settings"][key]=36
    else: other[key]="different"
    with pytest.raises(ValueError): compare([original,other])


@pytest.fixture
def measured_case(tmp_path):
    # Original schema-2 style: no kernel_parity_result, slot-registration
    # fields or new optional resource aggregates are needed for old reports.
    log = evidence(warmups=1).replace("AR_CONFIG ", "AR_CONFIG setup_ns=100 hidden_size=2048 ")
    lines = []
    for line in log.splitlines():
        if line.startswith("AR_TOKEN "):
            rows = 128 if "index=0 " in line else 1
            line += (f" hidden_copy_bytes={rows * 2048 * 4} logits_conversion_bytes={rows * 151936 * 4}"
                     " cpu_user_ns=1 cpu_system_ns=2 storage_read_bytes=3 minor_faults=4 major_faults=5")
        lines.append(line)
    for phase in ("ar_prefill", "ar_decode"):
        lines.append(f"BENCH_MEMORY phase={phase} sampled_peak_rss_kib=100 lifetime_hwm_kib=110"
                     " samples=2 interval_ms=1000 pid=17")
    log = "\n".join(lines)
    (tmp_path / "native.log").write_text(log)
    settings = {
        "stage_receipt": {"model": {"id": "Qwen/Qwen3-1.7B"}, "source_manifest_sha256": "source",
                          "files": {"input_ids.i32": {"sha256": "prompt"}}},
        "runner_sha256": "runner", "runtime_package": None,
        "measurement_settings": {"profile": False, "max_ap": 35, "max_battery": 32.5, "max_skin": 34},
    }
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    (tmp_path / "ar_001_tokens.i32").write_bytes(struct.pack("<iii", 10, 11, 12))
    (tmp_path / "ar_001_kv.bin").write_bytes(b"whole-measured-kv")
    metric = parse_decode_metrics(log)
    metric["evidence"] = {p.name: sha256(p) for p in tmp_path.iterdir() if p.is_file()}
    (tmp_path / "metrics.json").write_text(json.dumps(metric))
    return tmp_path


def test_historical_schema2_case_remains_readable(measured_case):
    parsed = read_case("historical", measured_case)
    assert parsed["tokens"] == [10, 11, 12]
    assert parsed["kv_bytes"] == len(b"whole-measured-kv")
    assert parsed["registration"] is None


def test_profiled_warmed_workload_cannot_enter_ordinary_report(measured_case):
    settings_path = measured_case / "settings.json"
    settings = json.loads(settings_path.read_text())
    settings["measurement_settings"]["profile"] = True
    settings_path.write_text(json.dumps(settings))
    metric_path = measured_case / "metrics.json"
    metric = json.loads(metric_path.read_text())
    metric["timing_eligible"] = False
    metric["evidence"]["settings.json"] = sha256(settings_path)
    metric_path.write_text(json.dumps(metric))
    with pytest.raises(ValueError, match="diagnostic data"):
        read_case("profiled", measured_case)


@pytest.mark.parametrize("name", ["native.log", "settings.json", "ar_001_tokens.i32", "ar_001_kv.bin"])
def test_report_requires_hash_binding_for_every_measured_input(measured_case, name):
    metric_path = measured_case / "metrics.json"
    metric = json.loads(metric_path.read_text())
    del metric["evidence"][name]
    metric_path.write_text(json.dumps(metric))
    with pytest.raises(ValueError, match="evidence lacks"):
        read_case("invalid", measured_case)


@pytest.mark.parametrize("token_data", [
    struct.pack("<iii", 10, 11, 13),
    struct.pack("<ii", 10, 11),
    struct.pack("<iii", 10, 11, 12) + b"x",
])
def test_rehashed_token_file_must_match_native_exactly(measured_case, token_data):
    token_path = measured_case / "ar_001_tokens.i32"
    token_path.write_bytes(token_data)
    metric_path = measured_case / "metrics.json"
    metric = json.loads(metric_path.read_text())
    metric["evidence"][token_path.name] = sha256(token_path)
    metric_path.write_text(json.dumps(metric))
    with pytest.raises(ValueError, match="token artifact"):
        read_case("invalid", measured_case)
