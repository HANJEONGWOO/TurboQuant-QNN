"""Run a hash-bound M=1 companion stage without modifying its model artifacts.

Existing decode_stage_receipt v1 artifacts remain reusable. New native runners
are installed at hash-addressed paths; their source identity is recorded.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import threading
import uuid
import re

import numpy as np
from scripts.runtime import full_model as runtime
from scripts.validation.decoder_benchmark import Session, write_json
from scripts.validation.decoder_layer_profile import parse_profile
from turboquant_qnn.runtime.decode_metrics import parse_decode_metrics
from turboquant_qnn.runtime.full_model import full_model_native_source_hashes

ROOT = Path(__file__).resolve().parents[2]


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
               "--graph-retain-phase", "--mem-registration"}
    if len(values) % 2 or len(set(values[::2])) != len(values[::2]) or set(values[::2]) - allowed:
        raise ValueError("runner overrides may only select retention and memory registration policy")


def validate_measurement_plan(model_id: str, plan: str, diagnostic: bool) -> None:
    # The new 1.7B Separate context is internally reproducible but fails the
    # Layer-Layer/Fused KV+logit cross-check even with all optimizations off.
    # Keep diagnostics available; never promote it to a speed baseline.
    if (model_id == "Qwen/Qwen3-1.7B" and
        plan == "decoder-layer-separate-encode-attention" and not diagnostic):
        raise ValueError("1.7B Separate is diagnostic-only: unresolved cross-plan KV/logit mismatch")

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
    # This switch is a resident-glue ablation, not permission to replace the
    # KV codec/attention algorithms or their tensor-memory contracts.
    stable_sources = lambda value: {k:v for k,v in value["source_sha256"].items() if k != "tq_decoder_resident_op.cpp"}
    stable_defines = lambda value: {k:v for k,v in value["compile_definitions"].items() if k != "TQ_PREFILL_REUSE"}
    if stable_sources(original) != stable_sources(package) or stable_defines(original) != stable_defines(package):
        raise ValueError("overlay changes sources/defines outside the prefill glue ablation")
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
    for name, expected in hashes.items():
        if shell(args.adb, f"sha256sum {target}/{name}").split()[0] != expected:
            raise ValueError("package transfer SHA mismatch")
    return target, {"path": target, "receipt_sha256": digest, "receipt": package, "files": hashes,
                    "original_receipt_sha256": sha256(original_path),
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
    if args.profile and not args.diagnostic_logits:
        raise ValueError("QNN profiling must be marked diagnostic")
    if args.diagnostic_logits and (args.warmup_runs != 0 or args.measurement_runs != 1):
        raise ValueError("logits diagnostic uses zero warmup and one measurement")
    device = runtime._require_s26_target(args.adb)
    verify_stage(args.adb, stage, receipt)
    destination.mkdir(parents=True)
    runner = destination / "turboquant_full_model"
    before_sources = full_model_native_source_hashes(ROOT)
    runtime._compile_runner(args.sdk_root, args.ndk_root, runner)
    if full_model_native_source_hashes(ROOT) != before_sources:
        raise ValueError("native sources changed during compilation")
    digest = sha256(runner)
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
    environment = f"LD_LIBRARY_PATH={package_root}:{remote}:/vendor/dsp/cdsp:/vendor/lib64 ADSP_LIBRARY_PATH={package_root}/kv_attention:{package_root}/kv_append:{package_root}:{remote}:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp TQ_BENCHMARK_SAMPLE_MS={args.sample_ms} "
    if args.profile:
        environment += "TQ_DECODER_LAYER_PROFILE=detailed "
    command = f"cd {package_root} && mkdir -p {remote}/{output} && chmod +x {native[0]} && " + environment + shlex.join(native)
    command += f" >{remote}/{output}/native.log 2>{remote}/{output}/profile.log"
    settings = {"device": device, "stage": str(stage), "stage_receipt_sha256": sha256(stage / "decode_stage_receipt.json"),
                "stage_receipt": receipt, "runner_sha256": digest, "runner_sources": before_sources, "runtime_package": package,
                "command": command, "remote_output": remote + "/" + output,
                "measurement_settings": {k: getattr(args, k) for k in ("generated_tokens", "warmup_runs", "warmup_generated_tokens",
                    "measurement_runs", "diagnostic_logits", "profile", "max_ap", "max_battery", "max_skin", "runner_args")}}
    write_json(destination / "settings.json", settings)
    stop = threading.Event()
    def monitor():
        while not stop.wait(args.thermal_interval):
            try:
                session.snapshot()
            except Exception as error:
                session.telemetry_errors.append(str(error))
    thread = threading.Thread(target=monitor, daemon=True); thread.start()
    session.record("NATIVE_START", command=command)
    try:
        result = subprocess.run([str(args.adb), "shell", command], text=True, capture_output=True)
    finally:
        stop.set(); thread.join(timeout=30)
    session.record("NATIVE_END", returncode=result.returncode)
    for name in ("native.log", "profile.log"):
        runtime._pull_device_file(args.adb, remote + "/" + output + "/" + name, destination / name)
    if result.returncode or thread.is_alive() or session.telemetry_errors:
        raise RuntimeError("native execution/telemetry failed; raw evidence preserved")
    metrics = parse_decode_metrics((destination / "native.log").read_text())
    c = metrics["config"]
    expected_config = {"plan": receipt["plan"], "generated_tokens": str(args.generated_tokens),
                       "prefill_tokens": str(receipt["prefill_tokens"]), "layers": str(receipt["model"]["num_hidden_layers"]),
                       "warmup_runs": str(args.warmup_runs), "measurement_runs": str(args.measurement_runs),
                       "diagnostic_logits": str(int(args.diagnostic_logits)), "ignore_eos": "1"}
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
    if args.profile:
        write_json(destination / "profile.json", parse_profile((destination / "profile.log").read_text()))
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
