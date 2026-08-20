#!/usr/bin/env python3
"""Run and verify Phase-7 cold-process performance measurements on S26.

The Phase-5 runtime and deployment stage are immutable inputs.  Each measured
run starts a fresh native process, creates a unique output/cache scope, and
uses TurboQuant KV with greedy decoding.  There is deliberately no separate
warmup run: model/context loading is part of every process-cold measurement.

Battery and thermal sampling is observational.  In particular, battery
current is never converted to watts, and USB-powered runs are explicitly
marked as unavailable for power measurement.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from types import ModuleType
from typing import Mapping, Sequence

from turboquant_qnn.runtime.correctness import (
    file_descriptor,
    verify_descriptor,
)
from turboquant_qnn.runtime.deployment_correctness import (
    DEPLOYMENT_QUALIFICATION_SCOPE,
    validate_deployment_qualification,
)
from turboquant_qnn.runtime.full_model import (
    canonical_json,
    full_model_native_source_sha256,
    sha256_bytes,
    sha256_file,
    validate_full_model_manifest,
    validate_remote_dir,
)
from turboquant_qnn.runtime.performance import (
    aggregate_performance_runs,
    parse_performance_log,
    validate_performance_metrics,
)


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ARTIFACT_DIR = (
    ROOT / ".phase2_performance" / "qwen3-1.7b-all-w16a16-v81"
)
DEFAULT_PHASE5_ARTIFACT_DIR = (
    ROOT / ".phase2_full_model" / "qwen3-1.7b-all-w16a16-v81"
)
DEFAULT_PHASE6_DEPLOYMENT_ARTIFACT_DIR = (
    ROOT / ".phase2_correctness" / "qwen3-1.7b-all-w16a16-v81"
)
DEFAULT_STAGE_DIR = Path(
    "/mnt/d/TurboQuant-QNN/stages/tq-full-model-stage-all-w16a16-v81"
)
DEFAULT_ADB = Path("/mnt/c/adb/adb.exe")
DEFAULT_REMOTE_DIR = "/data/local/tmp/turboquant-phase2-all-w16a16-v81"
PARSER_SOURCE = ROOT / "src" / "turboquant_qnn" / "runtime" / "performance.py"
DEPLOYMENT_QUALIFICATION_SOURCES = (
    ROOT / "experiments" / "history" / "phase2" / "scripts" / "deployment_correctness.py",
    ROOT / "experiments" / "history" / "phase2" / "scripts" / "correctness.py",
    ROOT / "experiments" / "history" / "phase2" / "scripts" / "w16a16_reference.py",
    ROOT
    / "src"
    / "turboquant_qnn"
    / "runtime"
    / "deployment_correctness.py",
    ROOT / "src" / "turboquant_qnn" / "runtime" / "correctness.py",
    ROOT / "src" / "turboquant_qnn" / "runtime" / "w16a16_emulation.py",
)

PHASE7_INDEX_SCHEMA = 2
PHASE7_TELEMETRY_SCHEMA = 1
PHASE7_SCOPE = "qwen3_1_7b_s26_cold_process_performance"
DEFAULT_DECODE_STEPS = 8
DEFAULT_MEASURED_RUNS = 3
DEFAULT_TELEMETRY_PERIOD_SECONDS = 2.0
POLICY = "tq4-lm-wht"
TOKEN_MODE = "greedy"
INPUT_IDS = "input_ids.i32"
REMOTE_SCOPE = "phase7"
OBSERVER_EFFECT = (
    "A separate adb shell samples framework battery/thermal state once per period; "
    "binder calls, sysfs reads, adb transport, and scheduling can perturb the measured run."
)

_HAL_TEMPERATURE_RE = re.compile(
    r"^Temperature\{mValue=([-+0-9.eE]+), mType=(\d+), "
    r"mName=([^,}]+), mStatus=(\d+)\}$"
)
_STATUS_FIELDS = {"VmRSS:": "vm_rss_kb", "VmHWM:": "vm_hwm_kb"}
_TELEMETRY_SAMPLE_FIELDS = {
    "schema_version",
    "kind",
    "run_index",
    "sequence",
    "runner_pid",
    "device_uptime_seconds",
    "host_monotonic_ns",
    "battery",
    "thermal",
    "process_memory",
    "cpu",
    "collector_duration_ns",
}
_BATTERY_FIELDS = {
    "usb_powered",
    "status_raw",
    "level_raw",
    "voltage_mv_raw",
    "temperature_tenths_c_raw",
    "current_now_ua_raw",
    "charge_counter_uah_raw",
}


def _phase6_script() -> ModuleType:
    path = ROOT / "experiments" / "history" / "phase2" / "scripts" / "correctness.py"
    spec = importlib.util.spec_from_file_location("phase2_correctness_reuse", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Phase-6 deployment helpers: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _safe_replace_root(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing to replace a symlinked artifact directory: {path}")
    resolved = path.resolve()
    forbidden = {
        Path("/").resolve(),
        Path.home().resolve(),
        ROOT.resolve(),
        ROOT.parent.resolve(),
    }
    if resolved in forbidden or len(resolved.parts) < 4:
        raise ValueError(f"refusing to replace a broad artifact directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def _load_phase5(path: Path) -> tuple[dict[str, object], Path]:
    manifest_path = path.expanduser().resolve() / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise FileNotFoundError(f"Phase-5 manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    validate_full_model_manifest(manifest)
    return manifest, manifest_path


def _deployment_evaluator_source_sha256() -> str:
    sources = {
        str(source.relative_to(ROOT)): sha256_file(source)
        for source in DEPLOYMENT_QUALIFICATION_SOURCES
    }
    return sha256_bytes(canonical_json(sources))


def _qualification(
    path: Path,
    *,
    phase5_manifest_sha256: str,
) -> tuple[dict[str, object], dict[str, object]]:
    metrics_path = (
        path.expanduser().resolve() / "phase6_deployment_metrics.json"
    )
    if not metrics_path.is_file() or metrics_path.is_symlink():
        raise FileNotFoundError(
            f"Phase-6 deployment metrics are missing: {metrics_path}"
        )
    metrics = json.loads(metrics_path.read_text())
    validate_deployment_qualification(metrics)
    bindings = metrics.get("bindings")
    if (
        not isinstance(bindings, Mapping)
        or bindings.get("phase5_manifest_sha256")
        != phase5_manifest_sha256
    ):
        raise RuntimeError(
            "Phase-6 deployment qualification uses another Phase-5 manifest"
        )
    if (
        bindings.get("evaluator_source_sha256")
        != _deployment_evaluator_source_sha256()
    ):
        raise RuntimeError(
            "Phase-6 deployment evaluator source changed; regenerate the qualification"
        )
    passed_value = metrics.get("passed")
    if type(passed_value) is not bool:
        raise TypeError("Phase-6 deployment passed must be a boolean")
    passed = passed_value
    qualification = {
        "phase6_deployment_metrics_sha256": sha256_file(metrics_path),
        "phase6_deployment_passed": passed,
        "deployment_phase5_manifest_sha256": phase5_manifest_sha256,
        "deployment_qualification_scope": str(metrics.get("scope")),
        "benchmark_blocked": False,
        "accuracy_qualified": passed,
    }
    if (
        qualification["deployment_qualification_scope"]
        != DEPLOYMENT_QUALIFICATION_SCOPE
    ):
        raise ValueError(
            "Phase-6 deployment qualification scope differs from the pinned contract"
        )
    source = {
        "path": str(metrics_path),
        "bytes": metrics_path.stat().st_size,
        "sha256": qualification["phase6_deployment_metrics_sha256"],
    }
    return qualification, source


def _getprop(adb: Path, name: str) -> str:
    result = subprocess.run(
        [str(adb), "shell", "getprop", name],
        check=True,
        text=True,
        capture_output=True,
    )
    values = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(values) != 1:
        raise RuntimeError(f"device property {name} is missing or ambiguous: {values}")
    return values[0]


def _device_identity(adb: Path) -> dict[str, str]:
    device = {
        "product_model": _getprop(adb, "ro.product.model"),
        "soc_model": _getprop(adb, "ro.soc.model"),
        "build_fingerprint": _getprop(adb, "ro.build.fingerprint"),
    }
    if device["product_model"] != "SM-S948N" or device["soc_model"] != "SM8850":
        raise RuntimeError(f"connected target is not S26 Ultra/SM8850: {device}")
    return device


def _run_no_check(adb: Path, command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(adb), "shell", command],
        check=False,
        text=True,
        capture_output=True,
    )


def _runner_pids(adb: Path) -> list[int]:
    result = _run_no_check(adb, "pidof phase2_full_model")
    if result.returncode not in (0, 1):
        raise RuntimeError(f"pidof failed: {result.stdout}{result.stderr}")
    values = result.stdout.strip().split()
    if any(not value.isdigit() for value in values):
        raise RuntimeError(f"pidof returned malformed PIDs: {values}")
    return [int(value) for value in values]


def _wait_for_runner_pid(
    adb: Path, process: subprocess.Popen[bytes], *, timeout_seconds: float = 20.0
) -> int:
    deadline = time.monotonic() + timeout_seconds
    while process.poll() is None and time.monotonic() < deadline:
        values = _runner_pids(adb)
        if len(values) == 1:
            return values[0]
        if len(values) > 1:
            raise RuntimeError(f"multiple phase2_full_model processes are running: {values}")
        time.sleep(0.1)
    raise RuntimeError("native runner PID did not appear before timeout/exit")


def _telemetry_command(pid: int) -> str:
    if pid <= 0:
        raise ValueError("telemetry PID must be positive")
    return f"""
echo __UPTIME__
cut -d' ' -f1 /proc/uptime
echo __BATTERY__
dumpsys battery | grep -E '^  (USB powered|status|level|voltage|temperature|current now|charge counter):'
echo __THERMAL__
dumpsys thermalservice | awk '
  /^Thermal Status:/ {{ print; next }}
  /^Current temperatures from HAL:/ {{ active=1; next }}
  /^Current cooling devices from HAL:/ {{ active=0 }}
  active && /Temperature\\{{/ {{ print }}'
echo __ZONES__
for z in /sys/class/thermal/thermal_zone*; do
  type=$(cat "$z/type" 2>/dev/null) || continue
  case "$type" in
    battery|sys-therm-*|cpu-*|cpullc-*|nsphvx-*|nsphmx-*)
      temp=$(cat "$z/temp" 2>/dev/null) || continue
      echo "$(basename "$z")|$type|$temp"
      ;;
  esac
done
echo __COOLING__
for c in /sys/class/thermal/cooling_device*; do
  type=$(cat "$c/type" 2>/dev/null) || continue
  case "$type" in
    cdsp*)
      cur=$(cat "$c/cur_state" 2>/dev/null) || continue
      max=$(cat "$c/max_state" 2>/dev/null) || continue
      echo "$(basename "$c")|$type|$cur|$max"
      ;;
  esac
done
echo __PROCESS__
if [ -r /proc/{pid}/status ]; then
  grep -E '^(VmRSS|VmHWM):' /proc/{pid}/status
fi
echo __CPU__
head -n 1 /proc/stat
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  [ -r "$p/scaling_cur_freq" ] || continue
  echo "$(basename "$p")|$(cat "$p/scaling_cur_freq")"
done
echo __END__
""".strip()


def _sectioned(text: str) -> dict[str, list[str]]:
    names = {
        "__UPTIME__": "uptime",
        "__BATTERY__": "battery",
        "__THERMAL__": "thermal",
        "__ZONES__": "zones",
        "__COOLING__": "cooling",
        "__PROCESS__": "process",
        "__CPU__": "cpu",
        "__END__": "end",
    }
    sections = {value: [] for value in names.values() if value != "end"}
    current: str | None = None
    ended = False
    for raw in text.splitlines():
        line = raw.strip()
        if line in names:
            name = names[line]
            if name == "end":
                ended = True
                current = None
            else:
                current = name
            continue
        if current is not None and line:
            sections[current].append(line)
    if not ended:
        raise RuntimeError("telemetry shell output is truncated")
    return sections


def _parse_int(value: str, label: str) -> int:
    try:
        return int(value.strip())
    except ValueError as error:
        raise RuntimeError(f"invalid telemetry integer for {label}: {value!r}") from error


def _strict_integer(value: object, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}, not bool/coerced text")
    return value


def _strict_number(value: object, *, label: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric, not bool/coerced text")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{label} must be finite and >= {minimum}")
    return result


def _exact_mapping(value: object, fields: set[str], *, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(f"{label} fields differ")
    return value


def _validate_telemetry_sample(
    sample: object, *, run_index: int, sequence: int, expected_pid: int
) -> tuple[float, int]:
    value = _exact_mapping(sample, _TELEMETRY_SAMPLE_FIELDS, label="telemetry sample")
    if (
        _strict_integer(value.get("schema_version"), label="sample.schema_version")
        != PHASE7_TELEMETRY_SCHEMA
        or value.get("kind") != "sample"
        or _strict_integer(value.get("run_index"), label="sample.run_index") != run_index
        or _strict_integer(value.get("sequence"), label="sample.sequence") != sequence
        or _strict_integer(value.get("runner_pid"), label="sample.runner_pid", minimum=1)
        != expected_pid
    ):
        raise RuntimeError("telemetry sample identity/sequence differs")
    uptime = _strict_number(
        value.get("device_uptime_seconds"), label="sample.device_uptime_seconds"
    )
    host_monotonic = _strict_integer(
        value.get("host_monotonic_ns"), label="sample.host_monotonic_ns", minimum=1
    )
    _strict_integer(
        value.get("collector_duration_ns"), label="sample.collector_duration_ns", minimum=1
    )

    battery = _exact_mapping(value.get("battery"), _BATTERY_FIELDS, label="sample.battery")
    if not isinstance(battery.get("usb_powered"), bool):
        raise ValueError("sample.battery.usb_powered must be boolean")
    for field in _BATTERY_FIELDS - {"usb_powered"}:
        minimum = 0 if field not in {"current_now_ua_raw", "temperature_tenths_c_raw"} else -(1 << 63)
        _strict_integer(battery.get(field), label=f"sample.battery.{field}", minimum=minimum)

    thermal = _exact_mapping(
        value.get("thermal"), {"status", "hal_current", "zones", "cdsp_cooling"},
        label="sample.thermal",
    )
    _strict_integer(thermal.get("status"), label="sample.thermal.status")
    hal = thermal.get("hal_current")
    if not isinstance(hal, list) or not hal:
        raise ValueError("sample.thermal.hal_current must be a non-empty list")
    for index, item in enumerate(hal):
        checked = _exact_mapping(
            item, {"value_c", "type", "name", "status"}, label=f"hal_current[{index}]"
        )
        _strict_number(checked.get("value_c"), label=f"hal_current[{index}].value_c", minimum=-273.15)
        _strict_integer(checked.get("type"), label=f"hal_current[{index}].type")
        _strict_integer(checked.get("status"), label=f"hal_current[{index}].status")
        if not isinstance(checked.get("name"), str) or not checked["name"]:
            raise ValueError(f"hal_current[{index}].name must be non-empty text")
    zones = thermal.get("zones")
    if not isinstance(zones, list) or not zones:
        raise ValueError("sample.thermal.zones must be a non-empty list")
    for index, item in enumerate(zones):
        checked = _exact_mapping(
            item,
            {"zone", "type", "temp_millicelsius_raw"},
            label=f"zones[{index}]",
        )
        for field in ("zone", "type"):
            if not isinstance(checked.get(field), str) or not checked[field]:
                raise ValueError(f"zones[{index}].{field} must be non-empty text")
        _strict_integer(
            checked.get("temp_millicelsius_raw"),
            label=f"zones[{index}].temp_millicelsius_raw",
            minimum=-273_150,
        )
    cooling = thermal.get("cdsp_cooling")
    if not isinstance(cooling, list) or not cooling:
        raise ValueError("sample.thermal.cdsp_cooling must be a non-empty list")
    for index, item in enumerate(cooling):
        checked = _exact_mapping(
            item,
            {"device", "type", "cur_state", "max_state"},
            label=f"cdsp_cooling[{index}]",
        )
        for field in ("device", "type"):
            if not isinstance(checked.get(field), str) or not checked[field]:
                raise ValueError(f"cdsp_cooling[{index}].{field} must be non-empty text")
        current = _strict_integer(
            checked.get("cur_state"), label=f"cdsp_cooling[{index}].cur_state"
        )
        maximum = _strict_integer(
            checked.get("max_state"), label=f"cdsp_cooling[{index}].max_state"
        )
        if current > maximum:
            raise ValueError("CDSP cooling current state exceeds maximum state")

    memory = value.get("process_memory")
    if not isinstance(memory, Mapping) or set(memory) not in (
        set(), {"vm_rss_kb", "vm_hwm_kb"}
    ):
        raise ValueError("sample.process_memory fields differ")
    for field in memory:
        _strict_integer(memory[field], label=f"sample.process_memory.{field}")
    if memory and int(memory["vm_rss_kb"]) > int(memory["vm_hwm_kb"]):
        raise ValueError("sample VmRSS exceeds VmHWM")

    cpu = _exact_mapping(
        value.get("cpu"), {"proc_stat", "scaling_cur_freq_khz"}, label="sample.cpu"
    )
    proc_stat = cpu.get("proc_stat")
    if not isinstance(proc_stat, list) or len(proc_stat) < 4:
        raise ValueError("sample.cpu.proc_stat is incomplete")
    for index, item in enumerate(proc_stat):
        _strict_integer(item, label=f"sample.cpu.proc_stat[{index}]")
    frequencies = cpu.get("scaling_cur_freq_khz")
    if not isinstance(frequencies, Mapping) or not frequencies:
        raise ValueError("sample CPU frequency policies are missing")
    for policy, frequency in frequencies.items():
        if not isinstance(policy, str) or re.fullmatch(r"policy\d+", policy) is None:
            raise ValueError("sample CPU policy name is malformed")
        _strict_integer(frequency, label=f"sample.cpu.{policy}", minimum=1)
    return uptime, host_monotonic


def _parse_sample(text: str, *, run_index: int, sequence: int, pid: int) -> dict[str, object]:
    sections = _sectioned(text)
    if len(sections["uptime"]) != 1:
        raise RuntimeError("telemetry uptime sample is missing/ambiguous")
    uptime = float(sections["uptime"][0])
    if not math.isfinite(uptime) or uptime < 0:
        raise RuntimeError("telemetry device uptime is invalid")

    battery: dict[str, object] = {}
    battery_names = {
        "USB powered": "usb_powered",
        "status": "status_raw",
        "level": "level_raw",
        "voltage": "voltage_mv_raw",
        "temperature": "temperature_tenths_c_raw",
        "current now": "current_now_ua_raw",
        "charge counter": "charge_counter_uah_raw",
    }
    for line in sections["battery"]:
        if ":" not in line:
            continue
        name, value = (part.strip() for part in line.split(":", 1))
        key = battery_names.get(name)
        if key is None:
            continue
        if key == "usb_powered":
            if value not in ("true", "false"):
                raise RuntimeError("battery USB state is not boolean")
            battery[key] = value == "true"
        else:
            battery[key] = _parse_int(value, name)
    if set(battery) != set(battery_names.values()):
        raise RuntimeError(f"battery telemetry fields differ: {sorted(battery)}")

    thermal_status: int | None = None
    hal: list[dict[str, object]] = []
    for line in sections["thermal"]:
        if line.startswith("Thermal Status:"):
            thermal_status = _parse_int(line.split(":", 1)[1], "thermal status")
            continue
        match = _HAL_TEMPERATURE_RE.fullmatch(line)
        if match is None:
            raise RuntimeError(f"malformed HAL temperature: {line}")
        value = float(match.group(1))
        if not math.isfinite(value):
            raise RuntimeError("HAL temperature is non-finite")
        hal.append(
            {
                "value_c": value,
                "type": int(match.group(2)),
                "name": match.group(3),
                "status": int(match.group(4)),
            }
        )
    if thermal_status is None or not hal:
        raise RuntimeError("current HAL thermal telemetry is incomplete")

    zones = []
    for line in sections["zones"]:
        fields = line.split("|")
        if len(fields) != 3:
            raise RuntimeError(f"malformed thermal-zone row: {line}")
        zones.append(
            {
                "zone": fields[0],
                "type": fields[1],
                "temp_millicelsius_raw": _parse_int(fields[2], "thermal zone"),
            }
        )
    cooling = []
    for line in sections["cooling"]:
        fields = line.split("|")
        if len(fields) != 4:
            raise RuntimeError(f"malformed CDSP cooling row: {line}")
        cooling.append(
            {
                "device": fields[0],
                "type": fields[1],
                "cur_state": _parse_int(fields[2], "cooling current state"),
                "max_state": _parse_int(fields[3], "cooling maximum state"),
            }
        )
    if not zones or not cooling:
        raise RuntimeError("selected thermal-zone/CDSP cooling telemetry is empty")

    process_memory: dict[str, int] = {}
    for line in sections["process"]:
        fields = line.split()
        if len(fields) >= 2 and fields[0] in _STATUS_FIELDS:
            process_memory[_STATUS_FIELDS[fields[0]]] = _parse_int(fields[1], fields[0])

    cpu_lines = sections["cpu"]
    if not cpu_lines or not cpu_lines[0].startswith("cpu "):
        raise RuntimeError("/proc/stat CPU telemetry is missing")
    cpu_total = [_parse_int(value, "/proc/stat") for value in cpu_lines[0].split()[1:]]
    frequencies: dict[str, int] = {}
    for line in cpu_lines[1:]:
        fields = line.split("|")
        if len(fields) != 2:
            raise RuntimeError(f"malformed CPU-frequency row: {line}")
        frequencies[fields[0]] = _parse_int(fields[1], "scaling_cur_freq")

    return {
        "schema_version": PHASE7_TELEMETRY_SCHEMA,
        "kind": "sample",
        "run_index": run_index,
        "sequence": sequence,
        "runner_pid": pid,
        "device_uptime_seconds": uptime,
        "host_monotonic_ns": time.monotonic_ns(),
        "battery": battery,
        "thermal": {
            "status": thermal_status,
            "hal_current": hal,
            "zones": zones,
            "cdsp_cooling": cooling,
        },
        "process_memory": process_memory,
        "cpu": {"proc_stat": cpu_total, "scaling_cur_freq_khz": frequencies},
    }


def _collect_sample(adb: Path, *, run_index: int, sequence: int, pid: int) -> dict[str, object]:
    started = time.monotonic_ns()
    result = _run_no_check(adb, _telemetry_command(pid))
    if result.returncode != 0:
        raise RuntimeError(f"telemetry sampler failed: {result.stdout}{result.stderr}")
    sample = _parse_sample(result.stdout, run_index=run_index, sequence=sequence, pid=pid)
    sample["collector_duration_ns"] = time.monotonic_ns() - started
    return sample


def _write_jsonl_line(stream, value: Mapping[str, object]) -> None:
    stream.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    stream.flush()


def _telemetry_summary(samples: Sequence[Mapping[str, object]]) -> dict[str, object]:
    if not samples:
        raise ValueError("a performance run must contain telemetry samples")
    usb_any = any(bool(sample["battery"]["usb_powered"]) for sample in samples)
    hal_max: dict[str, float] = {}
    zone_max: dict[str, int] = {}
    cooling_max: dict[str, int] = {}
    rss = []
    hwm = []
    for sample in samples:
        thermal = sample["thermal"]
        for item in thermal["hal_current"]:
            hal_max[str(item["name"])] = max(
                hal_max.get(str(item["name"]), -math.inf), float(item["value_c"])
            )
        for item in thermal["zones"]:
            zone_max[str(item["type"])] = max(
                zone_max.get(str(item["type"]), -(1 << 63)),
                int(item["temp_millicelsius_raw"]),
            )
        for item in thermal["cdsp_cooling"]:
            cooling_max[str(item["type"])] = max(
                cooling_max.get(str(item["type"]), -1), int(item["cur_state"])
            )
        memory = sample["process_memory"]
        if "vm_rss_kb" in memory:
            rss.append(int(memory["vm_rss_kb"]))
        if "vm_hwm_kb" in memory:
            hwm.append(int(memory["vm_hwm_kb"]))
    return {
        "sample_count": len(samples),
        "first_device_uptime_seconds": float(samples[0]["device_uptime_seconds"]),
        "last_device_uptime_seconds": float(samples[-1]["device_uptime_seconds"]),
        "usb_powered_any": usb_any,
        "power_available": not usb_any,
        "power_unavailable_reason": (
            "USB power was connected; battery current is not total device or HTP power."
            if usb_any
            else None
        ),
        "thermal_status_max": max(int(sample["thermal"]["status"]) for sample in samples),
        "hal_temperature_max_c": dict(sorted(hal_max.items())),
        "zone_temperature_max_millicelsius_raw": dict(sorted(zone_max.items())),
        "cdsp_cooling_state_max": dict(sorted(cooling_max.items())),
        "observed_vm_rss_kb_max": max(rss) if rss else None,
        "observed_vm_hwm_kb_max": max(hwm) if hwm else None,
        "collector_duration_ns_max": max(int(sample["collector_duration_ns"]) for sample in samples),
    }


def _read_telemetry(
    path: Path, *, run_index: int, expected_pid: int
) -> tuple[list[dict[str, object]], dict[str, object]]:
    values = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if (
        len(values) < 3
        or not isinstance(values[0], Mapping)
        or not isinstance(values[-1], Mapping)
        or values[0].get("kind") != "metadata"
        or values[-1].get("kind") != "end"
    ):
        raise RuntimeError(f"telemetry metadata/sample/end coverage differs: {path}")
    start, end = values[0], values[-1]
    _exact_mapping(
        start,
        {
            "schema_version",
            "kind",
            "run_index",
            "runner_pid",
            "sample_period_seconds",
            "observer_effect",
            "host_monotonic_start_ns",
        },
        label="telemetry start metadata",
    )
    period = _strict_number(
        start.get("sample_period_seconds"), label="telemetry sample period", minimum=1.0
    )
    start_ns = _strict_integer(
        start.get("host_monotonic_start_ns"), label="telemetry start timestamp", minimum=1
    )
    if (
        _strict_integer(start.get("schema_version"), label="telemetry start schema")
        != PHASE7_TELEMETRY_SCHEMA
        or start.get("kind") != "metadata"
        or _strict_integer(start.get("run_index"), label="telemetry start run") != run_index
        or _strict_integer(start.get("runner_pid"), label="telemetry start PID", minimum=1)
        != expected_pid
        or period not in (1.0, 2.0)
        or start.get("observer_effect") != OBSERVER_EFFECT
    ):
        raise RuntimeError("telemetry start metadata differs")
    samples = values[1:-1]
    previous_uptime = -math.inf
    previous_host = start_ns
    for sequence, sample in enumerate(samples):
        uptime, host_timestamp = _validate_telemetry_sample(
            sample, run_index=run_index, sequence=sequence, expected_pid=expected_pid
        )
        if uptime < previous_uptime or host_timestamp <= previous_host:
            raise RuntimeError("telemetry device/host timestamps are non-monotonic")
        previous_uptime = uptime
        previous_host = host_timestamp
    _exact_mapping(
        end,
        {
            "schema_version",
            "kind",
            "run_index",
            "runner_pid",
            "runner_return_code",
            "sample_count",
            "host_monotonic_end_ns",
            "host_elapsed_ns",
        },
        label="telemetry end metadata",
    )
    end_ns = _strict_integer(
        end.get("host_monotonic_end_ns"), label="telemetry end timestamp", minimum=1
    )
    elapsed = _strict_integer(
        end.get("host_elapsed_ns"), label="telemetry elapsed duration", minimum=1
    )
    if (
        _strict_integer(end.get("schema_version"), label="telemetry end schema")
        != PHASE7_TELEMETRY_SCHEMA
        or end.get("kind") != "end"
        or _strict_integer(end.get("run_index"), label="telemetry end run") != run_index
        or _strict_integer(end.get("runner_pid"), label="telemetry end PID", minimum=1)
        != expected_pid
        or _strict_integer(end.get("runner_return_code"), label="runner return code") != 0
        or _strict_integer(end.get("sample_count"), label="telemetry sample count", minimum=1)
        != len(samples)
        or end_ns <= previous_host
        or elapsed != end_ns - start_ns
    ):
        raise RuntimeError("telemetry end metadata differs")
    return samples, _telemetry_summary(samples)


def _runner_command(remote_dir: str, run_index: int, decode_steps: int) -> tuple[str, str, str]:
    root = shlex.quote(remote_dir)
    run_root = f"{REMOTE_SCOPE}/run_{run_index:03d}"
    output_dir = f"{run_root}/outputs"
    cache_path = f"{run_root}/cache.bin"
    command = " && ".join(
        (
            f"cd {root}",
            'export LD_LIBRARY_PATH="$PWD:/vendor/dsp/cdsp:/vendor/lib64:${LD_LIBRARY_PATH:-}"',
            'export ADSP_LIBRARY_PATH="$PWD:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"',
            f"rm -rf {shlex.quote(run_root)}",
            "exec ./phase2_full_model "
            "--plan full_model.plan "
            f"--kv-mode {POLICY} --token-mode {TOKEN_MODE} "
            f"--decode-steps {decode_steps} --input-ids {INPUT_IDS} "
            f"--output-dir {shlex.quote(output_dir)} "
            f"--cache-path {shlex.quote(cache_path)} "
            "--dump-intermediates 0 --performance 1",
        )
    )
    return command, output_dir, cache_path


def _run_once(
    adb: Path,
    artifact_dir: Path,
    manifest: Mapping[str, object],
    *,
    run_index: int,
    decode_steps: int,
    telemetry_period_seconds: float,
    remote_dir: str,
) -> dict[str, object]:
    if _runner_pids(adb):
        raise RuntimeError("refusing to benchmark while phase2_full_model is already running")
    run_dir = artifact_dir / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"run_{run_index:03d}.log"
    telemetry_path = run_dir / f"run_{run_index:03d}.telemetry.jsonl"
    command, output_dir, cache_path = _runner_command(remote_dir, run_index, decode_steps)
    started = time.monotonic_ns()
    with log_path.open("wb", buffering=0) as log_stream:
        process = subprocess.Popen(
            [str(adb), "shell", command],
            stdout=log_stream,
            stderr=subprocess.STDOUT,
        )
        try:
            pid = _wait_for_runner_pid(adb, process)
        except Exception:
            process.wait()
            raise
        samples: list[dict[str, object]] = []
        telemetry_error: Exception | None = None
        with telemetry_path.open("w") as telemetry_stream:
            _write_jsonl_line(
                telemetry_stream,
                {
                    "schema_version": PHASE7_TELEMETRY_SCHEMA,
                    "kind": "metadata",
                    "run_index": run_index,
                    "runner_pid": pid,
                    "sample_period_seconds": telemetry_period_seconds,
                    "observer_effect": OBSERVER_EFFECT,
                    "host_monotonic_start_ns": started,
                },
            )
            deadline = time.monotonic()
            sequence = 0
            try:
                while process.poll() is None:
                    sample = _collect_sample(
                        adb, run_index=run_index, sequence=sequence, pid=pid
                    )
                    samples.append(sample)
                    _write_jsonl_line(telemetry_stream, sample)
                    sequence += 1
                    deadline += telemetry_period_seconds
                    delay = deadline - time.monotonic()
                    if delay > 0 and process.poll() is None:
                        time.sleep(delay)
            except Exception as error:
                telemetry_error = error
            return_code = process.wait()
            ended = time.monotonic_ns()
            _write_jsonl_line(
                telemetry_stream,
                {
                    "schema_version": PHASE7_TELEMETRY_SCHEMA,
                    "kind": "end",
                    "run_index": run_index,
                    "runner_pid": pid,
                    "runner_return_code": return_code,
                    "sample_count": len(samples),
                    "host_monotonic_end_ns": ended,
                    "host_elapsed_ns": ended - started,
                },
            )
    if telemetry_error is not None:
        raise RuntimeError(f"Phase-7 telemetry failed for run {run_index}") from telemetry_error
    if return_code != 0:
        raise RuntimeError(f"Phase-7 native run {run_index} failed with rc={return_code}: {log_path}")
    text = log_path.read_text()
    summary = parse_performance_log(
        manifest,
        text,
        policy=POLICY,
        token_mode=TOKEN_MODE,
        decode_steps=decode_steps,
        output_dir=output_dir,
        cache_path=cache_path,
    )
    if int(summary.get("pid", -1)) != pid:
        raise RuntimeError("native performance PID differs from sampled runner PID")
    _, telemetry_summary = _read_telemetry(
        telemetry_path, run_index=run_index, expected_pid=pid
    )
    return {
        "run_index": run_index,
        "policy": POLICY,
        "token_mode": TOKEN_MODE,
        "decode_steps": decode_steps,
        "dump_intermediates": False,
        "performance": True,
        "remote_output_dir": output_dir,
        "remote_cache_path": cache_path,
        "return_code": return_code,
        "host_elapsed_ns": ended - started,
        "log": file_descriptor(log_path, artifact_dir, dtype="UTF8", shape=[log_path.stat().st_size]),
        "telemetry": file_descriptor(
            telemetry_path,
            artifact_dir,
            dtype="UTF8",
            shape=[telemetry_path.stat().st_size],
        ),
        "telemetry_summary": telemetry_summary,
        "log_summary": summary,
    }


def _provenance(
    manifest: Mapping[str, object],
    manifest_path: Path,
    stage_dir: Path,
    stage: Mapping[str, object],
    device: Mapping[str, str],
    *,
    measured_runs: int,
    telemetry_period_seconds: float,
) -> dict[str, object]:
    return {
        "phase5_manifest_sha256": sha256_file(manifest_path),
        "phase5_manifest_canonical_sha256": sha256_bytes(canonical_json(manifest)),
        "stage_provenance_sha256": sha256_file(stage_dir / "stage_provenance.json"),
        "stage_files_sha256": sha256_bytes(canonical_json(stage["files"])),
        "runner_source_sha256": full_model_native_source_sha256(ROOT),
        "runner_binary_sha256": sha256_file(stage_dir / "phase2_full_model"),
        "device": dict(device),
        "cold_process_runs": True,
        "warmup_runs": 0,
        "measured_runs": measured_runs,
        "telemetry_sample_period_seconds": telemetry_period_seconds,
        "telemetry_observer_effect": OBSERVER_EFFECT,
    }


def _source_hashes() -> dict[str, str]:
    sources = {
        Path(__file__).resolve(),
        PARSER_SOURCE,
        *DEPLOYMENT_QUALIFICATION_SOURCES,
    }
    return {
        str(source.relative_to(ROOT)): sha256_file(source)
        for source in sorted(sources)
    }


def _build_metrics(index: Mapping[str, object]) -> dict[str, object]:
    summaries = [run["log_summary"] for run in index["runs"]]
    metrics = aggregate_performance_runs(
        summaries,
        provenance=index["provenance"],
        qualification=index["qualification"],
    )
    validate_performance_metrics(metrics)
    return metrics


def _verify_index(
    artifact_dir: Path,
    phase5_dir: Path,
    phase6_deployment_dir: Path,
    stage_dir: Path,
    remote_dir: str,
) -> tuple[dict[str, object], dict[str, object]]:
    index_path = artifact_dir / "performance_index.json"
    if not index_path.is_file() or index_path.is_symlink():
        raise FileNotFoundError(f"Phase-7 index is missing: {index_path}")
    index = json.loads(index_path.read_text())
    if set(index) != {
        "schema_version",
        "scope",
        "schedule",
        "source_sha256",
        "phase6_deployment_metrics_source",
        "provenance",
        "qualification",
        "runs",
    }:
        raise ValueError("Phase-7 index fields differ")
    if (
        _strict_integer(index["schema_version"], label="index.schema_version")
        != PHASE7_INDEX_SCHEMA
        or index["scope"] != PHASE7_SCOPE
    ):
        raise ValueError("Phase-7 index schema/scope differs")
    manifest, manifest_path = _load_phase5(phase5_dir)
    phase6 = _phase6_script()
    stage = phase6._verify_stage(stage_dir, manifest_path, remote_dir)
    qualification, qualification_source = _qualification(
        phase6_deployment_dir,
        phase5_manifest_sha256=sha256_bytes(canonical_json(manifest)),
    )
    if (
        index["qualification"] != qualification
        or index["phase6_deployment_metrics_source"]
        != qualification_source
    ):
        raise RuntimeError("Phase-7 deployment qualification is stale")
    if index["source_sha256"] != _source_hashes():
        raise RuntimeError("Phase-7 orchestrator/parser source changed")
    schedule = index["schedule"]
    schedule_fields = {
        "policy",
        "token_mode",
        "decode_steps",
        "measured_runs",
        "warmup_runs",
        "cold_process_runs",
        "dump_intermediates",
        "performance",
        "telemetry_period_seconds",
    }
    if (
        not isinstance(schedule, Mapping)
        or set(schedule) != schedule_fields
        or schedule.get("policy") != POLICY
        or schedule.get("token_mode") != TOKEN_MODE
        or schedule.get("dump_intermediates") is not False
        or schedule.get("performance") is not True
        or schedule.get("cold_process_runs") is not True
        or _strict_integer(schedule.get("warmup_runs"), label="schedule.warmup_runs") != 0
        or _strict_integer(
            schedule.get("measured_runs"), label="schedule.measured_runs", minimum=2
        )
        < 2
        or _strict_integer(schedule.get("decode_steps"), label="schedule.decode_steps", minimum=1)
        < 1
        or _strict_number(
            schedule.get("telemetry_period_seconds"),
            label="schedule.telemetry_period_seconds",
            minimum=1.0,
        )
        not in (1.0, 2.0)
    ):
        raise ValueError("Phase-7 schedule differs")
    runs = index["runs"]
    if not isinstance(runs, list) or len(runs) != int(schedule["measured_runs"]):
        raise ValueError("Phase-7 measured-run coverage differs")
    device = index["provenance"].get("device", {})
    if (
        device.get("product_model") != "SM-S948N"
        or device.get("soc_model") != "SM8850"
        or not str(device.get("build_fingerprint", ""))
    ):
        raise ValueError("Phase-7 stored S26 identity differs")
    expected_provenance = _provenance(
        manifest,
        manifest_path,
        stage_dir,
        stage,
        device,
        measured_runs=len(runs),
        telemetry_period_seconds=float(schedule["telemetry_period_seconds"]),
    )
    if index["provenance"] != expected_provenance:
        raise RuntimeError("Phase-7 stage/runner/manifest provenance is stale")
    run_fields = {
        "run_index",
        "policy",
        "token_mode",
        "decode_steps",
        "dump_intermediates",
        "performance",
        "remote_output_dir",
        "remote_cache_path",
        "return_code",
        "host_elapsed_ns",
        "log",
        "telemetry",
        "telemetry_summary",
        "log_summary",
    }
    descriptor_fields = {"path", "dtype", "shape", "bytes", "sha256"}
    for run_index, run in enumerate(runs):
        expected_paths = {
            "log": f"runs/run_{run_index:03d}.log",
            "telemetry": f"runs/run_{run_index:03d}.telemetry.jsonl",
            "remote_output_dir": f"phase7/run_{run_index:03d}/outputs",
            "remote_cache_path": f"phase7/run_{run_index:03d}/cache.bin",
        }
        if (
            not isinstance(run, Mapping)
            or set(run) != run_fields
            or _strict_integer(run.get("run_index"), label="run.run_index") != run_index
            or run.get("policy") != POLICY
            or run.get("token_mode") != TOKEN_MODE
            or _strict_integer(run.get("decode_steps"), label="run.decode_steps", minimum=1)
            != schedule["decode_steps"]
            or run.get("dump_intermediates") is not False
            or run.get("performance") is not True
            or _strict_integer(run.get("return_code"), label="run.return_code") != 0
            or _strict_integer(run.get("host_elapsed_ns"), label="run.host_elapsed_ns", minimum=1)
            < 1
            or run.get("remote_output_dir") != expected_paths["remote_output_dir"]
            or run.get("remote_cache_path") != expected_paths["remote_cache_path"]
            or not isinstance(run.get("log"), Mapping)
            or set(run["log"]) != descriptor_fields
            or not isinstance(run.get("telemetry"), Mapping)
            or set(run["telemetry"]) != descriptor_fields
            or run.get("log", {}).get("path") != expected_paths["log"]
            or run.get("telemetry", {}).get("path") != expected_paths["telemetry"]
        ):
            raise ValueError(f"Phase-7 run {run_index} identity/path differs")
        log_path = verify_descriptor(artifact_dir, run["log"], label=f"run {run_index} log")
        telemetry_path = verify_descriptor(
            artifact_dir, run["telemetry"], label=f"run {run_index} telemetry"
        )
        summary = parse_performance_log(
            manifest,
            log_path.read_text(),
            policy=POLICY,
            token_mode=TOKEN_MODE,
            decode_steps=int(schedule["decode_steps"]),
            output_dir=expected_paths["remote_output_dir"],
            cache_path=expected_paths["remote_cache_path"],
        )
        if summary != run["log_summary"]:
            raise RuntimeError(f"Phase-7 run {run_index} log summary is stale")
        _, telemetry_summary = _read_telemetry(
            telemetry_path, run_index=run_index, expected_pid=int(summary["pid"])
        )
        if telemetry_summary != run["telemetry_summary"]:
            raise RuntimeError(f"Phase-7 run {run_index} telemetry summary is stale")
    return index, _build_metrics(index)


def run_benchmark(args: argparse.Namespace) -> None:
    requested = args.artifact_dir.expanduser()
    if requested.is_symlink():
        raise ValueError(f"refusing to replace a symlinked artifact directory: {requested}")
    artifact_dir = requested.resolve()
    if artifact_dir.exists():
        if not args.force:
            raise FileExistsError(f"performance artifact exists: {artifact_dir}; pass --force")
        _safe_replace_root(artifact_dir)
    artifact_dir.mkdir(parents=True)
    manifest, manifest_path = _load_phase5(args.phase5_artifact_dir)
    qualification, qualification_source = _qualification(
        args.phase6_deployment_artifact_dir,
        phase5_manifest_sha256=sha256_bytes(canonical_json(manifest)),
    )
    remote_dir = validate_remote_dir(args.remote_dir)
    stage_dir = args.stage_dir.expanduser().resolve()
    phase6 = _phase6_script()
    stage = phase6._verify_stage(stage_dir, manifest_path, remote_dir)
    adb = args.adb.expanduser().resolve()
    subprocess.run([str(adb), "devices"], check=True)
    device = _device_identity(adb)
    phase6._deploy_stage(
        adb, stage_dir, remote_dir, stage["files"], resume=args.resume_remote
    )
    runs = []
    try:
        for run_index in range(args.measured_runs):
            print(f"S26 Phase-7 process-cold run {run_index + 1}/{args.measured_runs}", flush=True)
            runs.append(
                _run_once(
                    adb,
                    artifact_dir,
                    manifest,
                    run_index=run_index,
                    decode_steps=args.decode_steps,
                    telemetry_period_seconds=args.telemetry_period_seconds,
                    remote_dir=remote_dir,
                )
            )
    finally:
        quoted = shlex.quote(remote_dir)
        cleanup = _run_no_check(adb, f"cd {quoted} && rm -rf {shlex.quote(REMOTE_SCOPE)}")
        if cleanup.returncode != 0:
            raise RuntimeError(f"failed to remove scoped remote Phase-7 outputs: {cleanup.stderr}")
    schedule = {
        "policy": POLICY,
        "token_mode": TOKEN_MODE,
        "decode_steps": args.decode_steps,
        "measured_runs": args.measured_runs,
        "warmup_runs": 0,
        "cold_process_runs": True,
        "dump_intermediates": False,
        "performance": True,
        "telemetry_period_seconds": args.telemetry_period_seconds,
    }
    provenance = _provenance(
        manifest,
        manifest_path,
        stage_dir,
        stage,
        device,
        measured_runs=args.measured_runs,
        telemetry_period_seconds=args.telemetry_period_seconds,
    )
    index = {
        "schema_version": PHASE7_INDEX_SCHEMA,
        "scope": PHASE7_SCOPE,
        "schedule": schedule,
        "source_sha256": _source_hashes(),
        "phase6_deployment_metrics_source": qualification_source,
        "provenance": provenance,
        "qualification": qualification,
        "runs": runs,
    }
    _atomic_json(artifact_dir / "performance_index.json", index)
    metrics = _build_metrics(index)
    _atomic_json(artifact_dir / "phase7_metrics.json", metrics)
    print(
        "Phase 7 process-cold performance artifacts complete; "
        f"accuracy_qualified={qualification['accuracy_qualified']}",
        flush=True,
    )


def verify_existing(args: argparse.Namespace) -> None:
    artifact_dir = args.artifact_dir.expanduser().resolve()
    index, metrics = _verify_index(
        artifact_dir,
        args.phase5_artifact_dir,
        args.phase6_deployment_artifact_dir,
        args.stage_dir.expanduser().resolve(),
        validate_remote_dir(args.remote_dir),
    )
    metrics_path = artifact_dir / "phase7_metrics.json"
    if not metrics_path.is_file() or metrics_path.is_symlink():
        raise FileNotFoundError(f"Phase-7 metrics are missing: {metrics_path}")
    stored = json.loads(metrics_path.read_text())
    validate_performance_metrics(stored)
    if stored != metrics:
        raise RuntimeError("stored Phase-7 metrics differ from recomputed metrics")
    print(
        "Phase 7 logs, telemetry, hashes, provenance, and metrics verified; "
        f"runs={len(index['runs'])}",
        flush=True,
    )


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument(
        "--phase5-artifact-dir", type=Path, default=DEFAULT_PHASE5_ARTIFACT_DIR
    )
    parser.add_argument(
        "--phase6-deployment-artifact-dir",
        type=Path,
        default=DEFAULT_PHASE6_DEPLOYMENT_ARTIFACT_DIR,
    )
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    _common(run)
    run.add_argument("--adb", type=Path, default=DEFAULT_ADB)
    run.add_argument("--decode-steps", type=int, default=DEFAULT_DECODE_STEPS)
    run.add_argument("--measured-runs", type=int, default=DEFAULT_MEASURED_RUNS)
    run.add_argument(
        "--resume-remote",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reuse only SHA-verified unchanged Phase-5 stage files on S26",
    )
    run.add_argument(
        "--telemetry-period-seconds",
        type=float,
        choices=(1.0, 2.0),
        default=DEFAULT_TELEMETRY_PERIOD_SECONDS,
    )
    run.add_argument("--force", action="store_true")
    run.set_defaults(func=run_benchmark)
    verify = subparsers.add_parser("verify")
    _common(verify)
    verify.set_defaults(func=verify_existing)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if hasattr(args, "decode_steps") and args.decode_steps < 1:
        raise ValueError("decode-steps must be positive")
    if hasattr(args, "measured_runs") and args.measured_runs < 2:
        raise ValueError("measured-runs must be at least two")
    args.func(args)


if __name__ == "__main__":
    main()
