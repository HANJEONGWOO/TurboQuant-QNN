"""Matched-start seven-metric S26 comparison; preserves historical artifacts."""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time

from scripts.runtime import full_model as runtime
from turboquant_qnn.runtime.benchmark_metrics import parse_benchmark_metrics

ORDER = ("layer-layer", "decoder-layer-separate-encode-attention", "decoder-layer-fused-encode-attention")


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path: Path, value: object) -> None:
    with path.open("x") as output:
        json.dump(value, output, indent=2)
        output.write("\n")


def validate_resume_settings(saved: dict, current: dict) -> None:
    """A resumed result bundle must not silently mix measurement protocols."""
    changes = [key for key, value in current.items()
               if key not in ("resume", "only_plan") and saved.get(key) != value]
    if changes:
        raise ValueError(f"resume settings differ; use a new results directory: {changes}")


def parse_thermal(thermal: str, battery: str, power: str) -> dict:
    current = thermal.split("Current temperatures from HAL:", 1)[1].split("Current cooling devices", 1)[0]
    temperatures = {name: float(value) for value, name in re.findall(
        r"Temperature\{mValue=([0-9.]+), mType=\d+, mName=([^,}]+), mStatus=\d+\}", current)}
    status = re.search(r"^Thermal Status: (\d+)", thermal, re.MULTILINE)
    if status is None or not {"AP", "BAT", "SKIN"}.issubset(temperatures):
        raise ValueError("required thermal telemetry unavailable")
    return {"utc": utc(), "temperatures_c": temperatures, "thermal_status": int(status[1]),
            "usb_powered": bool(re.search(r"^  USB powered: true$", battery, re.MULTILINE)),
            "screen_inactive": bool(re.search(r"mWakefulness=(Dozing|Asleep)", power))}


class Session:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.original_adb = runtime._adb
        self.destination: Path | None = None
        self.plan = ""
        self.telemetry_errors: list[str] = []

    def record(self, event: str, **data: object) -> None:
        row = {"utc": utc(), "plan": self.plan, "event": event, **data}
        with (self.args.results_dir / "session.jsonl").open("a") as output:
            output.write(json.dumps(row) + "\n")
        print(json.dumps(row), file=sys.__stdout__, flush=True)

    def snapshot(self) -> dict:
        def shell(command: str) -> str:
            return self.original_adb(self.args.adb, "shell", command, capture=True).stdout
        thermal = shell("dumpsys thermalservice")
        battery = shell(r"dumpsys battery | sed '/^\[EventLogBuffer\]/,$d'")
        power = shell("dumpsys power | sed -n '/mWakefulness=/p; /mIsPowered=/p'")
        row = parse_thermal(thermal, battery, power)
        row["native_pid"] = shell("pidof turboquant_full_model || true").strip()
        row["thermal_raw"] = thermal
        row["battery_raw"] = battery
        row["power_raw"] = power
        assert self.destination is not None
        with (self.destination / "thermal.jsonl").open("a") as output:
            output.write(json.dumps(row) + "\n")
        return row

    def cooling(self) -> None:
        start = time.monotonic()
        good = 0
        while time.monotonic() - start < self.args.cooling_timeout:
            row = self.snapshot()
            if row["native_pid"]:
                raise RuntimeError("another full-model native process is running")
            ready = (row["thermal_status"] == 0 and row["usb_powered"] and row["screen_inactive"]
                     and row["temperatures_c"]["AP"] <= self.args.max_ap
                     and row["temperatures_c"]["BAT"] <= self.args.max_battery
                     and row["temperatures_c"]["SKIN"] <= self.args.max_skin)
            good = good + 1 if ready else 0
            self.record("COOLING", good=good, temperatures_c=row["temperatures_c"],
                        thermal_status=row["thermal_status"])
            if good >= 3:
                self.record("READY", waited_s=time.monotonic() - start)
                return
            time.sleep(30)
        raise RuntimeError("matched-start cooling gate timed out")

    def guarded_adb(self, adb: Path, *arguments: str, **kwargs):
        execute = (len(arguments) == 2 and arguments[0] == "shell" and
                   arguments[1].startswith("chmod +x ") and "/run_device.sh tq4-lm-wht " in arguments[1])
        if not execute:
            return self.original_adb(adb, *arguments, **kwargs)
        self.cooling()
        prefix, command = arguments[1].split(" && ", 1)
        command = (prefix + " && " + f"TQ_BENCHMARK_SAMPLE_MS={self.args.sample_ms} "
                   f"TQ_BENCHMARK_REPLAYS={self.args.sustained_repeats} " + command)
        stop = threading.Event()
        def monitor() -> None:
            while not stop.wait(self.args.thermal_interval):
                try:
                    row = self.snapshot()
                    self.record("TELEMETRY", temperatures_c=row["temperatures_c"],
                                thermal_status=row["thermal_status"], pid=row["native_pid"])
                except Exception as error:
                    self.telemetry_errors.append(str(error))
                    self.record("TELEMETRY_ERROR", detail=str(error))
        thread = threading.Thread(target=monitor, daemon=True)
        self.record("NATIVE_START", command=command)
        thread.start()
        try:
            return self.original_adb(adb, "shell", command, **kwargs)
        finally:
            stop.set()
            thread.join(timeout=30)
            if thread.is_alive():
                raise RuntimeError("telemetry monitor failed to stop")
            self.record("NATIVE_END", state=self.snapshot())

    def preserve_outputs(self, adb: Path, remote_dir: str, unexpected: set[str]) -> None:
        if not unexpected:
            return
        tops = sorted({name.split("/", 1)[0] for name in unexpected})
        for name in tops:
            if not re.fullmatch(r"(outputs_tq4-lm-wht\.[a-z0-9_.]+|tq_cache_tq4-lm-wht\.[a-z0-9_.]+\.bin)", name):
                raise RuntimeError(f"refusing to move unknown remote file: {name}")
        assert self.destination is not None
        backup = self.args.backup_remote + "/" + self.destination.name
        quoted = shlex.quote(backup)
        command = f"test ! -e {quoted} && mkdir -p {quoted} && mv "
        command += " ".join(shlex.quote(remote_dir + "/" + name) for name in tops) + " " + quoted + "/"
        self.original_adb(adb, "shell", command)
        self.record("PRESERVED_REMOTE_OUTPUTS", path=backup, entries=tops)

    def run(self) -> None:
        args = self.args
        manifest = json.loads((args.artifact_dir / "manifest.json").read_text())
        runtime._adb = self.guarded_adb
        runtime._remove_unexpected_remote_files = self.preserve_outputs
        for repeat in range(args.repetitions):
            for plan in ORDER:
                if args.only_plan and plan != args.only_plan:
                    continue
                self.plan = plan
                self.destination = args.results_dir / f"{plan}-run{repeat:03d}"
                if self.destination.exists():
                    if args.resume and (self.destination / "seven_metrics.json").is_file():
                        self.record("SKIP_VALIDATED_CASE", path=str(self.destination))
                        continue
                    raise FileExistsError(f"unfinished/existing case; preserve before retry: {self.destination}")
                self.destination.mkdir()
                self.telemetry_errors = []
                separate = plan == ORDER[1]
                stage = args.stage_separate if separate else args.stage_fused
                remote = args.remote_separate if separate else args.remote_fused
                argv = ["run", "--artifact-dir", str(args.artifact_dir), "--stage-dir", str(stage),
                        "--results-dir", str(self.destination), "--remote-dir", remote, "--adb", str(args.adb),
                        "--resume-remote", "--kv-mode", "tq4-lm-wht", "--kv-store", "rpcmem",
                        "--kv-capacity", "active", "--kv-append-backend", "htp", "--attention-backend", "htp",
                        "--decoder-backend", "htp", "--decoder-execution-plan", plan]
                self.record("RUN", argv=argv)
                sys.argv = ["turboquant_full_model.py", *argv]
                with (self.destination / "command.log").open("x", buffering=1) as output:
                    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                        runtime.main()
                metrics_path, = self.destination.glob("device_phase5_metrics*.json")
                log_path, = self.destination.glob("device_run*.log")
                metrics = json.loads(metrics_path.read_text())
                parsed = parse_benchmark_metrics(
                    log_path.read_text(), plan=plan, model=manifest["model"],
                    pid=metrics["device_execution"]["pid"], expected_replays=args.sustained_repeats,
                    runtime_metrics=metrics)
                logits_dir, = self.destination.glob("outputs_*")
                score = [sys.executable, "scripts/turboquant_ppl.py", "score-device",
                         "--phase5-artifact-dir", str(args.artifact_dir), "--output", str(self.destination / "ppl.json"),
                         "--logits-dir", str(logits_dir), "--policy", "tq4-lm-wht", "--runner-log", str(log_path),
                         "--run-metrics", str(metrics_path), "--kv-append-backend", "htp", "--attention-backend", "htp",
                         "--decoder-backend", "htp", "--kv-store", "rpcmem", "--decoder-execution-plan", plan]
                self.record("SCORE", argv=score)
                with (self.destination / "score.log").open("x") as output:
                    subprocess.run(score, stdout=output, stderr=subprocess.STDOUT, check=True)
                parsed["provenance"] = {"runner_log_sha256": runtime.sha256_file(log_path),
                    "runtime_metrics_sha256": runtime.sha256_file(metrics_path),
                    "ppl_sha256": runtime.sha256_file(self.destination / "ppl.json"),
                    "stage_provenance_sha256": runtime.sha256_file(stage / "stage_provenance.json"),
                    "manifest_sha256": runtime.sha256_file(args.artifact_dir / "manifest.json")}
                parsed["telemetry_errors"] = self.telemetry_errors.copy()
                write_json(self.destination / "seven_metrics.json", parsed)
                self.record("CASE_VALIDATED", path=str(self.destination))
        self.record("SESSION_COMPLETE")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("artifact-dir", "stage-separate", "stage-fused", "results-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("remote-separate", "remote-fused", "backup-remote"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--adb", type=Path, default=Path("/mnt/c/adb/adb.exe"))
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--sustained-repeats", type=int, default=1)
    parser.add_argument("--sample-ms", type=int, default=1000)
    parser.add_argument("--thermal-interval", type=float, default=10)
    parser.add_argument("--cooling-timeout", type=float, default=1800)
    parser.add_argument("--max-ap", type=float, default=35)
    parser.add_argument("--max-battery", type=float, default=32.5)
    parser.add_argument("--max-skin", type=float, default=34)
    parser.add_argument("--only-plan", choices=ORDER)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.repetitions <= 100 or not 0 <= args.sustained_repeats <= 100:
        parser.error("invalid repeat count")
    if not 100 <= args.sample_ms <= 10000 or args.thermal_interval < 1 or args.cooling_timeout < 60:
        parser.error("invalid telemetry interval/timeout")
    for remote in (args.remote_separate, args.remote_fused, args.backup_remote):
        runtime.validate_remote_dir(remote)
    args.results_dir.mkdir(parents=True, exist_ok=args.resume)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if args.resume:
        validate_resume_settings(json.loads((args.results_dir / "settings.json").read_text()), settings)
    else:
        write_json(args.results_dir / "settings.json", {**settings, "warmup": "no extra warmup; baseline precedes resident replay",
            "sustained_protocol": "same process and contexts, full KV reset, identical 1024-token workload",
            "order": ORDER, "created_utc": utc()})
    Session(args).run()


if __name__ == "__main__":
    main()
