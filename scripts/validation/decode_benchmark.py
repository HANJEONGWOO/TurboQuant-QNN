"""Run a hash-bound M=1 companion stage without modifying its model artifacts.

Existing decode_stage_receipt v1 artifacts remain reusable. New native runners
are installed at hash-addressed paths; their source identity is recorded.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import threading
import time
import uuid
import re

import numpy as np
from scripts.runtime import full_model as runtime
from scripts.validation.decoder_benchmark import Session, write_json
from scripts.validation.decoder_layer_profile import parse_profile
from turboquant_qnn.runtime.decode_metrics import parse_decode_metrics
from turboquant_qnn.runtime.full_model import full_model_native_source_hashes

ROOT = Path(__file__).resolve().parents[2]
KERNEL_MARKER = b"TQ_KERNEL_DIAG"


def validate_logcat_timestamp(value: str) -> None:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}", value):
        raise ValueError("invalid device logcat start timestamp")
    datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")


class KernelLogCollector:
    """Store only diagnostic FARF records, without clearing Android logcat.

    logcat filters on-device and the reader filters again before writing. Raw
    matching prefixes are retained for provenance; unrelated messages and
    stderr contents are never persisted. Complete coverage is checked later.
    """
    def __init__(self, adb: Path, destination: Path, *, drain_grace: float = 1.0):
        if not 0 <= drain_grace <= 1:
            raise ValueError("kernel log drain grace must be between zero and one second")
        self.adb = adb
        self.command = None
        self.device_start_timestamp = None
        self.destination = destination
        self.drain_grace = drain_grace
        self.process = None
        self.threads = []
        self.errors = []
        self.stderr_bytes = 0
        self.records = 0
        self.started_ns = None
        self.started_monotonic_ns = None
        self._stopping = threading.Event()
        self._receipt = None
        self._stream = None

    def start(self) -> None:
        self.started_ns, self.started_monotonic_ns = time.time_ns(), time.monotonic_ns()
        self._stream = self.destination.open("xb")
        try:
            result = subprocess.run([str(self.adb), "shell", "date '+%Y-%m-%d %H:%M:%S.%3N'"],
                                    capture_output=True, text=True, timeout=10, check=True)
            if result.stderr:
                raise RuntimeError("device clock query wrote stderr")
            self.device_start_timestamp = result.stdout.strip()
            validate_logcat_timestamp(self.device_start_timestamp)
            self.command = [str(self.adb), "logcat", "-v", "raw", "-T", self.device_start_timestamp,
                            "-e", KERNEL_MARKER.decode()]
            self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.threads = [threading.Thread(target=self._read_stdout, daemon=True),
                            threading.Thread(target=self._read_stderr, daemon=True)]
            for thread in self.threads:
                thread.start()
            if self.process.poll() is not None:
                raise RuntimeError("kernel log collector exited before native launch")
        except Exception:
            self.errors.append("collector startup failed")
            raise

    def _read_stdout(self) -> None:
        try:
            while True:
                line = self.process.stdout.readline(65537)
                if not line:
                    if not self._stopping.is_set():
                        self.errors.append("collector stdout ended before requested stop")
                    break
                if len(line) > 65536:
                    self.errors.append("oversized logcat record")
                if KERNEL_MARKER in line:
                    self._stream.write(line)
                    self.records += 1
                    if not line.endswith(b"\n"):
                        self.errors.append("unterminated kernel log record")
        except Exception:
            # Do not persist exception strings that may quote another log.
            self.errors.append("collector stdout read/write failed")
        finally:
            try:
                self._stream.close()
            except Exception:
                self.errors.append("collector output flush failed")

    def _read_stderr(self) -> None:
        try:
            while True:
                data = self.process.stderr.read(4096)
                if not data:
                    break
                self.stderr_bytes += len(data)
        except Exception:
            self.errors.append("collector stderr read failed")

    def stop(self) -> dict:
        if self._receipt is not None:
            return self._receipt
        # Give asynchronous DSP/FastRPC records a short drain window after
        # native exit; then bound terminate/kill/drain cleanup to < 8 seconds.
        if self.process is not None:
            time.sleep(self.drain_grace)
            if self.process.poll() is not None:
                self.errors.append("collector exited before requested stop")
            self._stopping.set()
            if self.process.poll() is None:
                try:
                    self.process.terminate()
                    self.process.wait(timeout=1.5)
                except (subprocess.TimeoutExpired, OSError):
                    self.errors.append("collector termination failed or timed out")
                if self.process.poll() is None:
                    try:
                        self.process.kill()
                        self.process.wait(timeout=1.5)
                    except (subprocess.TimeoutExpired, OSError):
                        self.errors.append("collector failed to terminate")
            deadline = time.monotonic() + 2.0
            for thread in self.threads:
                if thread.ident is not None:
                    thread.join(timeout=max(0, deadline - time.monotonic()))
            if any(thread.is_alive() for thread in self.threads):
                self.errors.append("collector pipes failed to drain")
            else:
                self.process.stdout.close()
                self.process.stderr.close()
        elif self._stream is not None:
            self._stream.close()
        if self.stderr_bytes:
            self.errors.append("collector wrote stderr")
        if not self.records:
            self.errors.append("collector captured no kernel records")
        ended_ns, ended_monotonic_ns = time.time_ns(), time.monotonic_ns()
        self._receipt = {
            "schema_version": 1, "transport": "adb-logcat-farf-v2", "command": self.command,
            "device_start_timestamp": self.device_start_timestamp,
            "started_unix_ns": self.started_ns, "ended_unix_ns": ended_ns,
            "started_monotonic_ns": self.started_monotonic_ns, "ended_monotonic_ns": ended_monotonic_ns,
            "drain_grace_seconds": self.drain_grace, "filtered_record_lines": self.records,
            "stderr_bytes": self.stderr_bytes, "errors": self.errors.copy(),
            "returncode": self.process.poll() if self.process is not None else None,
            "success": not self.errors,
            "kernel_log_sha256": sha256(self.destination) if self.destination.exists() else None,
        }
        return self._receipt


def read_kernel_collection(directory: Path, evidence: dict) -> dict:
    if not {"profile.log", "kernel.log", "kernel_log_collection.json"}.issubset(evidence):
        raise ValueError("kernel diagnostic requires hash-bound raw profile/kernel logs and collection receipt")
    collection = json.loads((directory / "kernel_log_collection.json").read_text())
    if (collection.get("schema_version") != 1 or collection.get("transport") != "adb-logcat-farf-v2"
            or collection.get("success") is not True or collection.get("errors") != []
            or collection.get("stderr_bytes") != 0
            or collection.get("kernel_log_sha256") != sha256(directory / "kernel.log")
            or type(collection.get("filtered_record_lines")) is not int or collection["filtered_record_lines"] <= 0):
        raise ValueError("kernel diagnostic log collection failed or changed")
    validate_logcat_timestamp(collection.get("device_start_timestamp", ""))
    for start, end in (("started_unix_ns", "ended_unix_ns"), ("started_monotonic_ns", "ended_monotonic_ns")):
        if (type(collection.get(start)) is not int or type(collection.get(end)) is not int
                or not 0 < collection[start] <= collection[end]):
            raise ValueError("invalid kernel log collection interval")
    return collection


def adsp_library_path_assignment(package_root: str, remote: str, *, kernel_diagnostic: bool = False) -> str:
    paths = [package_root + "/kv_attention", package_root + "/kv_append", package_root, remote,
             "/vendor/dsp/cdsp", "/vendor/lib/rfsa/adsp", "/system/lib/rfsa/adsp", "/dsp"]
    # SDK rpc.html documents semicolon-delimited DSP paths. Preserve historical
    # ordinary-run behavior here; only the explicit FARF diagnostic enables
    # the watcher with the documented delimiter and a shell-quoted value.
    return "ADSP_LIBRARY_PATH=" + shlex.quote((";" if kernel_diagnostic else ":").join(paths))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_results_location(destination: Path, *sources: Path) -> None:
    target = destination.resolve()
    for source in sources:
        if target.is_relative_to(source.resolve()):
            raise ValueError("results must be outside immutable stages, source artifacts and references")


def shell(adb: Path, command: str) -> str:
    return runtime._adb(adb, "shell", command, capture=True).stdout


def verify_stage(adb: Path, stage: Path, receipt: dict) -> None:
    remote = receipt["remote_dir"]
    if not re.fullmatch(r"/data/local/tmp/tq-ar-[A-Za-z0-9_-]+", remote):
        raise ValueError("expected an existing task-owned AR stage")
    expected = receipt["files"]
    for name, entry in expected.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("unsafe stage inventory")
        source = stage / name
        if source.stat().st_size != entry["bytes"] or sha256(source) != entry["sha256"]:
            raise ValueError(f"host stage SHA mismatch: {name}")
    names = " ".join(shlex.quote(name) for name in expected)
    result = shell(adb, f"cd {shlex.quote(remote)} && sha256sum -- {names}")
    actual = {}
    for line in result.splitlines():
        digest, name = line.split(None, 1)
        actual[name.lstrip('*')] = digest
    if actual != {name: entry["sha256"] for name, entry in expected.items()}:
        raise ValueError("device stage inventory/SHA mismatch")

def validate_runner_args(values: list[str]) -> None:
    allowed = {"--graph-residency", "--graph-retain-count", "--graph-retain-contexts",
               "--graph-retain-phase", "--mem-registration", "--current-slot-registration"}
    if len(values) % 2 or len(set(values[::2])) != len(values[::2]) or set(values[::2]) - allowed:
        raise ValueError("runner overrides may only select retention and memory registration policy")


def effective_runtime_policy(values: list[str]) -> dict[str, str]:
    validate_runner_args(values)
    policy = {"--graph-residency": "switching", "--graph-retain-count": "1",
              "--graph-retain-contexts": "1", "--graph-retain-phase": "decode",
              "--mem-registration": "individual", "--current-slot-registration": "eager"}
    policy.update(zip(values[::2], values[1::2]))
    return policy


def validate_measurement_plan(model_id: str, plan: str, diagnostic: bool) -> None:
    # The new 1.7B Separate context is internally reproducible but fails the
    # Layer-Layer/Fused KV+logit cross-check even with all optimizations off.
    # Keep diagnostics available; never promote it to a speed baseline.
    if (model_id == "Qwen/Qwen3-1.7B" and
        plan == "decoder-layer-separate-encode-attention" and not diagnostic):
        raise ValueError("1.7B Separate is diagnostic-only: unresolved cross-plan KV/logit mismatch")

def validate_package_delta(original: dict, package: dict, scope: str = "prefill") -> None:
    if scope not in ("prefill", "packed-reconstruction", "kernel-diagnostic"):
        raise ValueError("unknown runtime kernel scope")
    sources = {"tq_decoder_resident_op.cpp"}
    defines = {"TQ_PREFILL_REUSE", "TQ_PREFILL_FAST"}
    if scope in ("packed-reconstruction", "kernel-diagnostic"):
        sources.add("tq_decode_attention_fused_op.cpp")
        defines.add("TQ_ATTN_HVX_RECON")
        defines.add("TQ_ATTN_ROW_BLOCK")
    if scope == "kernel-diagnostic":
        if (package.get("kernel_diagnostic") is not True or
                package["compile_definitions"].get("TQ_KERNEL_DIAGNOSTIC") != 1 or
                package.get("kernel_diagnostic_transport") != "farf-v2" or
                package.get("profile_instrumented")):
            raise ValueError("kernel diagnostic requires the side-channel-only package")
        sources.update(("tq_encode_append_attention_state_op.cpp", "tq_kernel_diagnostic.h"))
        defines.add("TQ_KERNEL_DIAGNOSTIC")
    stable_sources = lambda value: {k:v for k,v in value["source_sha256"].items() if k not in sources}
    # A new explicitly disabled flag does not change old compile contracts.
    stable_defines = lambda value: {k:v for k,v in value["compile_definitions"].items()
                                    if k not in defines and not (k in ("TQ_ATTN_HVX_RECON", "TQ_KERNEL_DIAGNOSTIC") and v == 0)}
    if stable_sources(original) != stable_sources(package) or stable_defines(original) != stable_defines(package):
        raise ValueError("overlay changes sources/defines outside the selected kernel ablation")


def read_numeric_evidence(directory: Path) -> tuple[dict, dict]:
    metric = json.loads((directory / "metrics.json").read_text())
    evidence = metric.get("evidence", {})
    if not {"native.log", "settings.json"}.issubset(evidence):
        raise ValueError("numeric evidence lacks native log/settings")
    for name, expected in evidence.items():
        if Path(name).name != name or sha256(directory / name) != expected:
            raise ValueError("numeric raw evidence changed")
    parsed = parse_decode_metrics((directory / "native.log").read_text())
    for key in ("schema_version", "config", "runs", "ppl", "scope", "timing_eligible"):
        if metric.get(key) != parsed[key]:
            raise ValueError("numeric summary differs from native log")
    config = parsed["config"]
    if (config["diagnostic_logits"] != "1" or int(config["warmup_runs"]) != 0 or
        int(config["measurement_runs"]) != 1 or int(config["generated_tokens"]) < 3):
        raise ValueError("numeric evidence must be a three-or-more-output diagnostic")
    count = parsed["runs"][0]["generated_tokens"]
    required = {"ar_000_tokens.i32", "ar_000_kv.bin"} | {
        f"ar_000_token_{i:03d}_logits.f32" for i in range(count)}
    if not required.issubset(evidence):
        raise ValueError("numeric evidence lacks complete tokens/logits/KV")
    tokens = np.fromfile(directory / "ar_000_tokens.i32", "<i4").tolist()
    if tokens != [t["token"] for t in parsed["runs"][0]["tokens"]]:
        raise ValueError("numeric token artifact differs from native log")
    return metric, json.loads((directory / "settings.json").read_text())


def validate_kernel_timing_gate(args, receipt: dict, runner_sha: str) -> dict | None:
    profile_measurement = bool(getattr(args, "profile", False)) and not args.diagnostic_logits
    if (getattr(args, "runtime_kernel_scope", "prefill") not in ("packed-reconstruction", "kernel-diagnostic")
            and not profile_measurement):
        return
    if args.runtime_package_dir is None:
        raise ValueError("packed reconstruction scope requires an explicit runtime package")
    if args.diagnostic_logits:
        if args.reference is None:
            raise ValueError("packed reconstruction diagnostic requires a numeric reference")
        return
    source = getattr(args, "kernel_parity_result", None)
    if source is None:
        raise ValueError("packed reconstruction timing requires --kernel-parity-result")
    source = source.resolve()
    source_metric_sha = sha256(source / "metrics.json")
    metric, settings = read_numeric_evidence(source)
    if getattr(args, "runtime_kernel_scope", "prefill") == "kernel-diagnostic":
        collection = read_kernel_collection(source, metric.get("evidence", {}))
        if metric.get("profiling", {}).get("kernel_record_coverage_complete") is not True:
            raise ValueError("kernel diagnostic requires complete hardware timer evidence")
        from scripts.validation.kernel_diagnostic import parse_kernel_diagnostic
        kernel = parse_kernel_diagnostic((source / "profile.log").read_bytes().decode(),
                                         (source / "native.log").read_bytes().decode(),
                                         (source / "kernel.log").read_bytes().decode())
        if kernel["transport_record_lines"] != collection["filtered_record_lines"]:
            raise ValueError("kernel log collection count differs from raw coverage")
    if (metric.get("timing_eligible") is not False or
        metric.get("reference_logits_kv_byte_exact") is not True or
        metric.get("reference_tokens_checked", 0) != metric["runs"][0]["generated_tokens"] or
        metric.get("evidence", {}).get("settings.json") != sha256(source / "settings.json") or
        settings.get("stage_receipt") != receipt or settings.get("runner_sha256") != runner_sha or
        effective_runtime_policy(settings.get("measurement_settings", {}).get("runner_args", [])) !=
            effective_runtime_policy(args.runner_args) or
        settings.get("runtime_package", {}).get("receipt_sha256") !=
            sha256(args.runtime_package_dir / "op_package_build_receipt.json")):
        raise ValueError("kernel parity evidence does not bind this stage, package and runner")
    binding = metric.get("numeric_reference")
    if not binding:
        raise ValueError("kernel parity lacks a bound numeric reference")
    reference = Path(binding["path"])
    if sha256(reference / "metrics.json") != binding["metrics_sha256"]:
        raise ValueError("kernel numeric reference receipt changed")
    reference_metric, _ = read_numeric_evidence(reference)
    if reference_metric["runs"][0]["generated_tokens"] != metric["runs"][0]["generated_tokens"]:
        raise ValueError("kernel numeric reference length differs")
    for name, expected in metric["evidence"].items():
        if name.startswith("ar_000_") and reference_metric["evidence"].get(name) != expected:
            raise ValueError("kernel numeric reference output differs")
    if sha256(source / "metrics.json") != source_metric_sha:
        raise ValueError("kernel parity receipt changed during validation")
    # Persist this in the measured run, rather than relying on a shell command
    # or a directory label to identify which diagnostic authorized its timing.
    # The diagnostic receipt also binds its settings and numeric reference.
    return {"path": str(source), "metrics_sha256": source_metric_sha}


def validate_benchmark_mode(args, plan: str) -> None:
    if args.diagnostic_logits and (args.warmup_runs != 0 or args.measurement_runs != 1):
        raise ValueError("logits diagnostic uses zero warmup and one measurement")
    if args.profile and plan == "layer-layer":
        raise ValueError("QNN decoder profiling requires an integrated decoder plan")
    if args.profile and not args.diagnostic_logits:
        if args.warmup_runs < 1 or args.measurement_runs != 1:
            raise ValueError("profile measurement requires warmup and one measured run")
        if args.reference is None:
            raise ValueError("profile measurement requires an unprofiled workload reference")


def validate_profile_package_identity(candidate: dict, reference: dict, *, kernel_diagnostic: bool = False) -> None:
    """QNN-only profiling is exact; side-channel instrumentation is explicit."""
    if not kernel_diagnostic:
        if candidate["receipt_sha256"] != (reference or {}).get("receipt_sha256"):
            raise ValueError("profile reference uses a different runtime package")
        return
    new, old = candidate["receipt"], (reference or {}).get("receipt", {})
    if (old.get("kernel_diagnostic", False) or old.get("profile_instrumented", False) or
            old.get("compile_definitions", {}).get("TQ_KERNEL_DIAGNOSTIC", 0)):
        raise ValueError("kernel diagnostic reference must be uninstrumented")
    validate_package_delta(old, new, "kernel-diagnostic")
    # Unlike the broader overlay against the original stage, this comparison
    # must preserve the measured baseline's reconstruction/prefill settings.
    defaults = {"TQ_PREFILL_REUSE": 0, "TQ_PREFILL_FAST": 0,
                "TQ_ATTN_HVX_RECON": 0, "TQ_ATTN_ROW_BLOCK": 4}
    for name, default in defaults.items():
        if new["compile_definitions"].get(name, default) != old["compile_definitions"].get(name, default):
            raise ValueError("kernel diagnostic changes baseline arithmetic configuration")
    if new["source_sha256"].get("tq_decoder_resident_op.cpp") != old["source_sha256"].get("tq_decoder_resident_op.cpp"):
        raise ValueError("kernel diagnostic changes resident decoder source")
    for name in ("decoder_attention_memory", "prefill_kernel_mode", "attention_reconstruction_mode", "prefill_fast"):
        if new.get(name) != old.get(name):
            raise ValueError("kernel diagnostic changes baseline package configuration")


def validate_profile_reference(args, receipt: dict, runner_sha: str) -> dict | None:
    if not args.profile or args.diagnostic_logits:
        return None
    # Import locally: the ordinary report reader imports this module's hash
    # helper. It rejects profiled/nonwarmed or incomplete reference evidence.
    from scripts.validation.decode_report import read_case
    directory = args.reference.resolve()
    original_sha = sha256(directory / "metrics.json")
    reference = read_case("unprofiled reference", directory)
    settings = json.loads((directory / "settings.json").read_text())
    if settings["stage_receipt"] != receipt or settings["runner_sha256"] != runner_sha:
        raise ValueError("profile reference stage/runner differs")
    if effective_runtime_policy(settings["measurement_settings"].get("runner_args", [])) != effective_runtime_policy(args.runner_args):
        raise ValueError("profile reference runtime policy differs")
    for key in ("generated_tokens", "warmup_runs", "warmup_generated_tokens", "measurement_runs"):
        if int(reference["config"][key]) != getattr(args, key):
            raise ValueError("profile reference workload differs")
    for key in ("max_ap", "max_battery", "max_skin"):
        if reference["settings"][key] != getattr(args, key):
            raise ValueError("profile reference thermal launch gate differs")
    package_path = args.runtime_package_dir / "op_package_build_receipt.json"
    validate_profile_package_identity(
        {"receipt_sha256": sha256(package_path), "receipt": json.loads(package_path.read_text())},
        settings.get("runtime_package"),
        kernel_diagnostic=getattr(args, "runtime_kernel_scope", "prefill") == "kernel-diagnostic")
    if sha256(directory / "metrics.json") != original_sha:
        raise ValueError("profile reference changed during validation")
    return {"path": str(directory), "metrics_sha256": original_sha}


def validate_profile_coverage(profile: dict, metrics: dict) -> dict:
    """Join every QNN invocation to the independently parsed AR schedule."""
    layers = int(metrics["config"]["layers"])
    if metrics["config"]["plan"] == "layer-layer":
        raise ValueError("profile coverage requires integrated decoder graphs")
    invocations = profile["invocations"]
    expected_count = sum(run["generated_tokens"] for run in metrics["runs"]) * layers
    if len(invocations) != expected_count or profile["invocation_count"] != expected_count:
        raise ValueError("profile invocation count differs from AR schedule")
    cursor = 0
    summary = {"warmup_invocations": 0, "measured_invocations": 0,
               "measured_prefill_invocations": 0, "measured_decode_invocations": 0,
               "measured_graph_wall_ns_total": 0, "measured_collection_ns_total": 0}
    for run in metrics["runs"]:
        for token in run["tokens"]:
            graph_ns = 0
            for layer in range(layers):
                invocation = invocations[cursor]
                expected = {"layer": layer, "position": token["position"], "rows": token["rows"],
                            "sequence_length": token["sequence_length"]}
                if any(invocation[key] != value for key, value in expected.items()):
                    raise ValueError("profile invocation differs from AR token/layer schedule")
                invocation.update(iteration=run["iteration"], warmup=bool(run["warmup"]), token_index=token["index"])
                graph_ns += invocation["graph_ns"]
                if run["warmup"]:
                    summary["warmup_invocations"] += 1
                else:
                    summary["measured_invocations"] += 1
                    summary["measured_prefill_invocations" if token["index"] == 0 else "measured_decode_invocations"] += 1
                    summary["measured_graph_wall_ns_total"] += invocation["graph_ns"]
                    summary["measured_collection_ns_total"] += invocation["collection_ns"]
                cursor += 1
            if graph_ns != token["integrated_ns"]:
                raise ValueError("profile graph time differs from AR integrated time")
    profile["autoregressive"] = summary
    return profile


def package_overlay(args, receipt: dict) -> tuple[str, dict | None]:
    remote = receipt["remote_dir"]
    if args.runtime_package_dir is None: return remote, None
    source = args.runtime_package_dir.resolve()
    package = json.loads((source / "op_package_build_receipt.json").read_text())
    if package.get("profile_instrumented") or package.get("decoder_attention_memory") != "ddr":
        raise ValueError("runtime package overlay must preserve unprofiled DDR tensor signatures")
    names = ("libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so")
    base_dir = getattr(args, "base_package_dir", None)
    if base_dir is None:
        original_source = receipt["files"]["kv_attention/"+names[0]].get("source_path")
        if original_source is None:
            raise ValueError("legacy stage overlay requires --base-package-dir with its original package receipt")
        base_dir = Path(original_source).parent
    original_path = Path(base_dir) / "op_package_build_receipt.json"
    original = json.loads(original_path.read_text())
    for name in names:
        if original["artifact_sha256"][name] != receipt["files"]["kv_attention/"+name]["sha256"]:
            raise ValueError("original package receipt is not bound to this stage")
    # Broader kernel work is explicit and separately byte-parity gated. It is
    # never permission to replace the codec, Chunk ABI, or memory signatures.
    scope = getattr(args, "runtime_kernel_scope", "prefill")
    if (scope == "kernel-diagnostic" or package.get("kernel_diagnostic", False) or
            package.get("compile_definitions", {}).get("TQ_KERNEL_DIAGNOSTIC", 0)):
        if scope != "kernel-diagnostic" or not args.profile:
            raise ValueError("kernel diagnostic packages require explicit scope and --profile")
    validate_package_delta(original, package, scope)
    for name in names:
        if sha256(source / name) != package["artifact_sha256"][name]: raise ValueError("package SHA mismatch")
    digest = sha256(source / "op_package_build_receipt.json")
    target = remote + "/runtime_packages/" + digest + "-" + uuid.uuid4().hex[:8]
    shell(args.adb, f"test ! -e {target} && mkdir -p {target}/kv_append {target}/kv_attention")
    for name, entry in receipt["files"].items():
        # FastRPC resolves the SDK skel against the process working directory
        # as well as the custom-package skel. Keep both in the isolated root.
        if "/" not in name and name.startswith("libQnn") and name.endswith(".so"):
            shell(args.adb, f"ln -s {shlex.quote(remote+'/'+name)} {shlex.quote(target+'/'+name)}")
        if name.startswith(("kv_append/", "kv_attention/")) and name.endswith(".so"):
            if Path(name).name not in names:
                shell(args.adb, f"ln -s {shlex.quote(remote+'/'+name)} {shlex.quote(target+'/'+name)}")
    for folder in ("kv_append", "kv_attention"):
        for name in names:
            runtime._adb(args.adb, "push", runtime._windows_path(source / name), target+"/"+folder+"/"+name)
    runtime._adb(args.adb, "push", runtime._windows_path(source / names[1]), target+"/"+names[1])
    if receipt["plan"] != "layer-layer":
        shell(args.adb, f"ln -s {remote}/kv_attention/decoder_layer {target}/kv_attention/decoder_layer")
    hashes = {folder+"/"+name:package["artifact_sha256"][name] for folder in ("kv_append", "kv_attention") for name in names}
    hashes[names[1]] = package["artifact_sha256"][names[1]]
    if scope == "kernel-diagnostic":
        # The documented static FARF selector belongs only to this fresh
        # overlay. Never enable logging by modifying the immutable stage.
        name = "turboquant_full_model.farf"
        shell(args.adb, f"test ! -e {target}/{name} && touch {target}/{name}")
        hashes[name] = hashlib.sha256(b"").hexdigest()
    for name, expected in hashes.items():
        if shell(args.adb, f"sha256sum {target}/{name}").split()[0] != expected:
            raise ValueError("package transfer SHA mismatch")
    return target, {"path": target, "receipt_sha256": digest, "receipt": package, "files": hashes,
                    "original_receipt_sha256": sha256(original_path),
                    "kernel_scope": scope,
                    "context_binaries_rebuilt": False, "requires_numeric_parity": True}


def execute(args: argparse.Namespace) -> None:
    validate_runner_args(args.runner_args)
    destination, stage = args.results_dir.resolve(), args.stage_dir.resolve()
    if destination.exists():
        raise ValueError("use a fresh results directory")
    receipt = json.loads((stage / "decode_stage_receipt.json").read_text())
    validate_measurement_plan(receipt["model"]["id"], receipt["plan"], args.diagnostic_logits)
    validate_results_location(destination, stage, Path(receipt.get("source_artifact", stage)),
                              *([args.reference] if args.reference else []))
    if not 2 <= args.generated_tokens <= receipt["generated_tokens"]:
        raise ValueError("generation exceeds the prepared artifact")
    validate_benchmark_mode(args, receipt["plan"])
    device = runtime._require_s26_target(args.adb)
    verify_stage(args.adb, stage, receipt)
    destination.mkdir(parents=True)
    runner = destination / "turboquant_full_model"
    before_sources = full_model_native_source_hashes(ROOT)
    runtime._compile_runner(args.sdk_root, args.ndk_root, runner)
    if full_model_native_source_hashes(ROOT) != before_sources:
        raise ValueError("native sources changed during compilation")
    digest = sha256(runner)
    kernel_parity = validate_kernel_timing_gate(args, receipt, digest)
    profile_reference = validate_profile_reference(args, receipt, digest)
    remote = receipt["remote_dir"]
    runner_dir = remote + "/runner_overrides/" + digest
    shell(args.adb, f"test ! -L {runner_dir} && mkdir -p {runner_dir}")
    runtime._adb(args.adb, "push", runtime._windows_path(runner), runner_dir + "/turboquant_full_model")
    if shell(args.adb, f"sha256sum {runner_dir}/turboquant_full_model").split()[0] != digest:
        raise ValueError("runner transfer SHA mismatch")
    session = Session(args); session.destination = destination; session.plan = receipt["plan"]
    package_root, package = package_overlay(args, receipt)
    session.cooling()
    output = "runs/opt-" + uuid.uuid4().hex[:16]
    native = [runner_dir + "/turboquant_full_model", "--plan", remote+"/full_model.plan", "--kv-mode", "tq4-lm-wht",
              "--kv-store", "rpcmem", "--kv-capacity", "plan", "--token-mode", "greedy",
              "--decode-steps", str(args.generated_tokens - 1), "--decode-benchmark", "1",
              "--benchmark-ignore-eos", "1", "--warmup-runs", str(args.warmup_runs),
              "--warmup-generated-tokens", str(args.warmup_generated_tokens),
              "--measurement-runs", str(args.measurement_runs), "--benchmark-logits", str(int(args.diagnostic_logits)),
              "--output-dir", output, "--cache-path", output + "/kv.bin",
              "--kv-append-backend", "htp", "--kv-append-adapter-dir", package_root+"/kv_append",
              "--attention-backend", "htp", "--attention-adapter-dir", package_root+"/kv_attention",
              "--decoder-backend", "htp", "--decoder-adapter-dir", package_root+"/kv_attention",
              "--decoder-execution-plan", receipt["plan"]]
    native += args.runner_args
    kernel_enabled = bool(package and package["receipt"].get("kernel_diagnostic"))
    dsp_assignment = adsp_library_path_assignment(package_root, remote, kernel_diagnostic=kernel_enabled)
    environment = f"LD_LIBRARY_PATH={package_root}:{remote}:/vendor/dsp/cdsp:/vendor/lib64 {dsp_assignment} TQ_BENCHMARK_SAMPLE_MS={args.sample_ms} "
    if args.profile:
        environment += "TQ_DECODER_LAYER_PROFILE=detailed "
    if package and package["receipt"].get("kernel_diagnostic"):
        environment += "TQ_KERNEL_DIAGNOSTIC_LOG=1 "
    command = f"cd {package_root} && mkdir -p {remote}/{output} && chmod +x {native[0]} && " + environment + shlex.join(native)
    command += f" >{remote}/{output}/native.log 2>{remote}/{output}/profile.log"
    settings = {"device": device, "stage": str(stage), "stage_receipt_sha256": sha256(stage / "decode_stage_receipt.json"),
                "stage_receipt": receipt, "runner_sha256": digest, "runner_sources": before_sources, "runtime_package": package,
                "kernel_parity_result": kernel_parity,
                "profile_reference": profile_reference,
                "command": command, "remote_output": remote + "/" + output,
                "measurement_settings": {k: getattr(args, k) for k in ("generated_tokens", "warmup_runs", "warmup_generated_tokens",
                    "measurement_runs", "diagnostic_logits", "profile", "max_ap", "max_battery", "max_skin", "runner_args")}}
    if kernel_enabled:
        settings["kernel_diagnostic_environment"] = {
            "transport": "farf-v2", "adsp_library_path_assignment": dsp_assignment,
            "adsp_path_separator": ";", "ordinary_path_separator": ":",
            "same_search_directories_and_order": True,
            "note": "diagnostic transport changes the ADSP path delimiter; not a latency-only intervention",
        }
    write_json(destination / "settings.json", settings)
    stop = threading.Event()
    def monitor():
        while not stop.wait(args.thermal_interval):
            try:
                session.snapshot()
            except Exception as error:
                session.telemetry_errors.append(str(error))
    thread = threading.Thread(target=monitor, daemon=True)
    collector = (KernelLogCollector(args.adb, destination / "kernel.log")
                 if package and package["receipt"].get("kernel_diagnostic") else None)
    collection = None
    try:
        if collector:
            collector.start()
        thread.start()
        session.record("NATIVE_START", command=command)
        result = subprocess.run([str(args.adb), "shell", command], text=True, capture_output=True)
    finally:
        stop.set()
        if collector:
            collection = collector.stop()
            write_json(destination / "kernel_log_collection.json", collection)
        if thread.ident is not None:
            thread.join(timeout=30)
    session.record("NATIVE_END", returncode=result.returncode)
    for name in ("native.log", "profile.log"):
        runtime._pull_device_file(args.adb, remote + "/" + output + "/" + name, destination / name)
    if result.returncode or thread.is_alive() or session.telemetry_errors:
        raise RuntimeError("native execution/telemetry failed; raw evidence preserved")
    if collection is not None and collection["success"] is not True:
        raise RuntimeError("kernel log transport failed; filtered raw evidence preserved")
    metrics = parse_decode_metrics((destination / "native.log").read_text(), profiling=bool(args.profile))
    c = metrics["config"]
    expected_config = {"plan": receipt["plan"], "generated_tokens": str(args.generated_tokens),
                       "prefill_tokens": str(receipt["prefill_tokens"]), "layers": str(receipt["model"]["num_hidden_layers"]),
                       "warmup_runs": str(args.warmup_runs), "measurement_runs": str(args.measurement_runs),
                       "diagnostic_logits": str(int(args.diagnostic_logits)), "ignore_eos": "1",
                       "current_slot_registration": effective_runtime_policy(args.runner_args)["--current-slot-registration"]}
    if any(c[k] != v for k, v in expected_config.items()):
        raise ValueError("native configuration differs from requested settings")
    for run in metrics["runs"]:
        prefix = f"ar_{run['iteration']:03d}"
        names = [prefix + "_tokens.i32"]
        if not run["warmup"]:
            names += [prefix + "_kv.bin"]
            if args.diagnostic_logits:
                names += [prefix + f"_token_{i:03d}_logits.f32" for i in range(run["generated_tokens"])]
        for name in names:
            runtime._pull_device_file(args.adb, remote + "/" + output + "/" + name, destination / name)
        if np.fromfile(destination / (prefix + "_tokens.i32"), "<i4").tolist() != [t["token"] for t in run["tokens"]]:
            raise ValueError("token artifact differs from native evidence")
    measured = [r for r in metrics["runs"] if not r["warmup"]][0]
    for run in metrics["runs"]:
        n = min(run["generated_tokens"], measured["generated_tokens"])
        if [t["token"] for t in run["tokens"][:n]] != [t["token"] for t in measured["tokens"][:n]]:
            raise ValueError("warmup/repetition token prefix mismatch")
    if args.reference:
        reference = Path(args.reference)
        reference_settings = json.loads((reference / "settings.json").read_text())
        reference_receipt = reference_settings["stage_receipt"]
        if any(reference_receipt[key] != receipt[key] for key in ("model", "source_manifest_sha256", "prefill_tokens", "capacity")):
            raise ValueError("reference model/prompt geometry/source identity differs")
        for name, entry in receipt["files"].items():
            if name.endswith("input_ids.i32") and reference_receipt["files"][name]["sha256"] != entry["sha256"]:
                raise ValueError("reference prompt differs")
        reference_iteration = 0
        if (reference / "metrics.json").exists():
            rm = json.loads((reference / "metrics.json").read_text())
            if rm.get("schema_version") == 2:
                reference_iteration = next(r["iteration"] for r in rm["runs"] if not r["warmup"])
        reference_prefix = f"ar_{reference_iteration:03d}"
        candidate_prefix = f"ar_{measured['iteration']:03d}"
        reference_tokens = np.fromfile(reference / (reference_prefix+"_tokens.i32"), "<i4").tolist()
        n = min(len(reference_tokens), measured["generated_tokens"])
        if n == 0 or reference_tokens[:n] != [t["token"] for t in measured["tokens"][:n]]:
            raise ValueError("reference token mismatch")
        metrics["reference_tokens_checked"] = n
        if args.diagnostic_logits:
            for i in range(n):
                name = candidate_prefix + f"_token_{i:03d}_logits.f32"
                reference_file = reference / (reference_prefix+f"_token_{i:03d}_logits.f32")
                if not reference_file.exists():
                    reference_file = reference / (reference_prefix+f"_{i:03d}_logits.f32")
                if (destination / name).read_bytes() != reference_file.read_bytes():
                    raise ValueError("reference logits mismatch")
            if sha256(destination / (candidate_prefix+"_kv.bin")) != sha256(reference / (reference_prefix+"_kv.bin")):
                raise ValueError("reference KV mismatch")
            metrics["reference_logits_kv_byte_exact"] = True
            if getattr(args, "runtime_kernel_scope", "prefill") in ("packed-reconstruction", "kernel-diagnostic"):
                read_numeric_evidence(reference)
                metrics["numeric_reference"] = {"path": str(reference.resolve()),
                                                "metrics_sha256": sha256(reference / "metrics.json")}
        elif args.profile:
            if n != measured["generated_tokens"] or len(reference_tokens) != n:
                raise ValueError("profile reference generated-token length differs")
            if sha256(destination / (candidate_prefix + "_kv.bin")) != sha256(reference / (reference_prefix + "_kv.bin")):
                raise ValueError("profile reference KV mismatch")
            if validate_profile_reference(args, receipt, digest) != profile_reference:
                raise ValueError("profile workload reference changed during execution")
            metrics["reference_tokens_kv_byte_exact"] = True
    if args.profile:
        profile = validate_profile_coverage(parse_profile((destination / "profile.log").read_text()), metrics)
        write_json(destination / "profile.json", profile)
        metrics["profiling"] = {"mode": "qnn_detailed", "scope": "decoder_layer_graphs",
                                "kernel_side_channel": bool(package and package["receipt"].get("kernel_diagnostic")),
                                "log_writes_in_token_intervals": True,
                                "graph_ns_excludes_event_collection": True,
                                "autoregressive": profile["autoregressive"]}
        if metrics["profiling"]["kernel_side_channel"]:
            # Import only after module initialization (the parser reuses the
            # independent AR/QNN coverage validator above).
            from scripts.validation.kernel_diagnostic import parse_kernel_diagnostic
            kernel = parse_kernel_diagnostic((destination / "profile.log").read_bytes().decode(),
                                             (destination / "native.log").read_bytes().decode(),
                                             (destination / "kernel.log").read_bytes().decode())
            if kernel["transport_record_lines"] != collection["filtered_record_lines"]:
                raise ValueError("kernel log collection count differs from raw coverage")
            write_json(destination / "kernel_profile.json", kernel)
            metrics["profiling"]["kernel_transport"] = collection
            metrics["profiling"]["kernel_record_coverage_complete"] = True
    elif any(marker in (destination / "profile.log").read_text()
             for marker in ("DECODER_LAYER_PROFILE_", "TQ_KERNEL_DIAG")):
        raise ValueError("unexpected QNN/kernel profiling in an unprofiled run")
    verify_stage(args.adb, stage, receipt)
    if shell(args.adb, f"sha256sum {native[0]}").split()[0] != digest:
        raise ValueError("runner changed during execution")
    if package:
        for name, expected in package["files"].items():
            if shell(args.adb, f"sha256sum {package_root}/{name}").split()[0] != expected:
                raise ValueError("runtime package changed during execution")
    metrics["evidence"] = {p.name: sha256(p) for p in destination.iterdir() if p.is_file() and p.name != "turboquant_full_model"}
    write_json(destination / "metrics.json", metrics)
    print(json.dumps({k: measured[k] for k in ("ttft_ns", "tpot_mean_ns", "tpot_p50_ns", "tpot_p95_ns")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--runtime-package-dir", type=Path,
                        help="explicit hash-bound runtime-only package ablation; original stage is unchanged")
    parser.add_argument("--base-package-dir", type=Path,
                        help="original package receipt for a legacy stage that lacks source_path metadata")
    parser.add_argument("--runtime-kernel-scope", choices=("prefill", "packed-reconstruction", "kernel-diagnostic"), default="prefill")
    parser.add_argument("--kernel-parity-result", type=Path,
                        help="same-stage/package/runner diagnostic required before packed-kernel timing")
    parser.add_argument("--adb", type=Path, default=Path("/mnt/c/adb/adb.exe"))
    parser.add_argument("--sdk-root", type=Path, default=Path("/home/hjw/qairt/2.48.0.260626"))
    parser.add_argument("--ndk-root", type=Path, default=Path("/home/hjw/android-ndk-r26c"))
    parser.add_argument("--generated-tokens", type=int, default=128)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--warmup-generated-tokens", type=int, default=3)
    parser.add_argument("--measurement-runs", type=int, default=1)
    parser.add_argument("--diagnostic-logits", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--max-ap", type=float, default=35.)
    parser.add_argument("--max-battery", type=float, default=32.5)
    parser.add_argument("--max-skin", type=float, default=34.)
    parser.add_argument("--cooling-timeout", type=float, default=1800.)
    parser.add_argument("--thermal-interval", type=float, default=10.)
    parser.add_argument("--sample-ms", type=int, default=1000)
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.runner_args[:1] == ["--"]:
        args.runner_args = args.runner_args[1:]
    execute(args)

if __name__ == "__main__":
    main()
