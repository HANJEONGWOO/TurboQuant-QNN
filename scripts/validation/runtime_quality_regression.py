"""Read-only model-stage, isolated runner/package WikiText regression.

Uses the canonical FP32 chunk scorer and strict existing native validators.
This is quality evidence, not an M=1 latency measurement.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import threading
import uuid

import numpy as np
import torch
from scripts.validation import decode_benchmark as decode
from scripts.validation.decoder_benchmark import Session, write_json
from scripts.validation.chunk128_ppl import score_logit_chunks
from scripts.runtime import full_model as runtime
from turboquant_qnn.runtime.full_model import full_model_native_source_hashes, verify_device_log, verify_pulled_outputs


def reference_capacity(reference: dict) -> str:
    # The original plan reserves 4096 tokens, but the published 4B chunk gate
    # used active=1024. Its model signatures and final KV bytes require that
    # exact allocation; do not substitute plan capacity during recollection.
    if reference.get("kv_capacity") != "active" or reference.get("cache", {}).get("max_tokens") != 1024:
        raise ValueError("quality reference must use active 1024-token KV capacity")
    return "active"


def execute(args):
    stage, out = args.stage_dir.resolve(), args.results_dir.resolve()
    if out.exists(): raise FileExistsError("use a fresh quality result directory")
    decode.validate_results_location(out, stage, args.artifact_dir, args.reference)
    provenance = json.loads((stage/"stage_provenance.json").read_text())
    manifest = runtime._load_manifest(args.artifact_dir.resolve())
    manifest_sha = decode.sha256(args.artifact_dir/"manifest.json")
    reference_metric,=args.reference.glob("device_phase5_metrics*.json")
    reference=json.loads(reference_metric.read_text())
    kv_capacity=reference_capacity(reference)
    if reference["provenance"]["manifest_file_sha256"] != manifest_sha:
        raise ValueError("reference uses a different source artifact")
    if manifest_sha != provenance["source_manifest_sha256"]: raise ValueError("source manifest differs")
    if manifest["model"]["id"] != "Qwen/Qwen3-4B": raise ValueError("this gate validates the representative 4B model")
    original_remote = provenance["remote_dir"]
    runtime.validate_remote_dir(original_remote)
    inventory = provenance["files"]
    if (inventory["input_ids.i32"] != manifest["evaluation"]["input_ids_sha256"] or
        decode.sha256(args.artifact_dir/"input_ids.i32") != inventory["input_ids.i32"]):
        raise ValueError("WikiText input IDs are not bound to the source manifest")
    def verify_original():
        for name, digest in inventory.items():
            if Path(name).is_absolute() or ".." in Path(name).parts or decode.sha256(stage/name) != digest:
                raise ValueError("original stage content differs")
        names = " ".join(shlex.quote(n) for n in inventory)
        response = decode.shell(args.adb, f"cd {original_remote} && sha256sum -- {names}")
        actual = {line.split(None,1)[1]:line.split(None,1)[0] for line in response.splitlines()}
        if actual != inventory: raise ValueError("original device stage differs")
        if decode.sha256(args.artifact_dir/"manifest.json") != manifest_sha: raise ValueError("manifest changed")
    device = runtime._require_s26_target(args.adb)
    verify_original()
    free_kib = int(decode.shell(args.adb,"df -k /data").splitlines()[-1].split()[3])
    required_bytes = 8*128*manifest["model"]["vocab_size"]*4 + 39*1024*1024 + 100*1024*1024
    if free_kib*1024 < required_bytes:
        raise RuntimeError("insufficient device space for eight logits and KV snapshot; no files were deleted")
    out.mkdir(parents=True)
    # Alias immutable assets, but copy the plan/token file for native path safety.
    # Runner, runtime package and results belong solely to this new regression.
    remote = "/data/local/tmp/tq-ar-quality-"+uuid.uuid4().hex[:16]
    decode.shell(args.adb, f"mkdir {remote}")
    for name in ("contexts","static","kv_append","kv_attention",
                 "libQnnHtp.so","libQnnHtpPrepare.so","libQnnHtpV81Skel.so","libQnnHtpV81Stub.so","libQnnSystem.so",
                 "libOpPkgExample_v81skel.so"):
        decode.shell(args.adb, f"ln -s {original_remote}/{name} {remote}/{name}")
    for name in ("full_model.plan","input_ids.i32"):
        runtime._adb(args.adb,"push",runtime._windows_path(stage/name),remote+"/"+name)
        if decode.shell(args.adb,f"sha256sum {remote}/{name}").split()[0] != inventory[name]:
            raise ValueError("plan/input transfer failed")
    plan = "decoder-layer-fused-encode-attention"
    receipt = {"remote_dir":remote,"plan":plan,"files":{
        n:{"sha256":h} for n,h in inventory.items()}}
    package_root, package = decode.package_overlay(args,receipt)
    runner = out/"turboquant_full_model"
    sources = full_model_native_source_hashes(decode.ROOT)
    runtime._compile_runner(args.sdk_root,args.ndk_root,runner)
    if sources != full_model_native_source_hashes(decode.ROOT): raise ValueError("runner source changed during compile")
    runner_sha = decode.sha256(runner)
    runtime._adb(args.adb,"push",runtime._windows_path(runner),remote+"/turboquant_full_model")
    if decode.shell(args.adb,f"sha256sum {remote}/turboquant_full_model").split()[0] != runner_sha:
        raise ValueError("runner transfer failed")
    session=Session(args); session.destination=out; session.plan=plan
    session.cooling()
    native=[remote+"/turboquant_full_model","--plan",remote+"/full_model.plan",
            "--kv-mode","tq4-lm-wht","--kv-store","rpcmem","--kv-capacity",kv_capacity,
            "--chunk-size","128","--token-mode","teacher",
            "--output-dir","outputs","--cache-path","kv.bin","--decoder-execution-plan",plan,
            "--kv-append-backend","htp","--kv-append-adapter-dir",package_root+"/kv_append",
            "--attention-backend","htp","--attention-adapter-dir",package_root+"/kv_attention",
            "--decoder-backend","htp","--decoder-adapter-dir",package_root+"/kv_attention",
            "--mem-registration","batched"]
    env=f"LD_LIBRARY_PATH={package_root}:{remote}:/vendor/dsp/cdsp:/vendor/lib64 ADSP_LIBRARY_PATH={package_root}/kv_attention:{package_root}/kv_append:{package_root}:{remote}:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp "
    command=f"cd {package_root} && chmod +x {native[0]} && "+env+shlex.join(native)+f" >{remote}/native.log 2>{remote}/profile.log"
    write_json(out/"settings.json",{"device":device,"command":command,"remote":remote,"source_stage":str(stage),
        "source_provenance":provenance,"source_manifest_sha256":manifest_sha,"runner_sha256":runner_sha,
        "runner_sources":sources,"runtime_package":package,"reference":str(args.reference.resolve()),"kv_capacity":kv_capacity,
        "launch_limits":{k:getattr(args,k) for k in ("max_ap","max_battery","max_skin","cooling_timeout","thermal_interval")}})
    stop=threading.Event()
    def monitor():
        while not stop.wait(args.thermal_interval):
            try: session.snapshot()
            except Exception as error: session.telemetry_errors.append(str(error))
    thread=threading.Thread(target=monitor,daemon=True); thread.start()
    session.record("NATIVE_START",command=command)
    try: result=subprocess.run([str(args.adb),"shell",command],text=True,capture_output=True)
    finally: stop.set();thread.join(timeout=30)
    session.record("NATIVE_END",returncode=result.returncode)
    for name in ("native.log","profile.log"):
        runtime._pull_device_file(args.adb,remote+"/"+name,out/name)
    if result.returncode or thread.is_alive() or session.telemetry_errors: raise RuntimeError("quality execution/telemetry failed")
    log=(out/"native.log").read_text()
    execution=verify_device_log(manifest,log,expected_kv_mode="tq4-lm-wht",expected_output_dir="outputs",execution_plan=plan)
    summaries={}
    for name, parser in (("append",runtime._parse_kv_append_backend_summary),("attention",runtime._parse_attention_backend_summary),
                        ("decoder",runtime._parse_decoder_backend_summary)):
        summaries[name]=parser(log,expected_backend="htp",execution=execution,manifest=manifest,execution_plan=plan)
    summaries["integrated"]=runtime._parse_decoder_layer_summary(log,execution=execution,manifest=manifest,execution_plan=plan,capacity=1024)
    outputs=out/"outputs";outputs.mkdir()
    for index in range(8):
        name=f"chunk_{index:03d}_logits.f32"
        runtime._pull_device_file(args.adb,remote+"/outputs/"+name,outputs/name)
    runtime._pull_device_file(args.adb,remote+"/kv.bin",outputs/"kv.bin")
    validated=verify_pulled_outputs(manifest,outputs,outputs/"kv.bin",kv_mode="tq4-lm-wht",kv_capacity=kv_capacity,chunk_limit=None)
    reference_outputs,=args.reference.glob("outputs_*")
    for index in range(8):
        name=f"chunk_{index:03d}_logits.f32"
        if decode.sha256(outputs/name) != decode.sha256(reference_outputs/name): raise ValueError("quality logits are not byte-exact")
    reference_cache = reference["cache_artifact"]
    cache_name = reference_cache["path"]
    if Path(cache_name).name != cache_name: raise ValueError("unsafe reference cache path")
    if (decode.sha256(reference_outputs/cache_name) != reference_cache["sha256"] or
        decode.sha256(outputs/"kv.bin") != reference_cache["sha256"]):
        raise ValueError("quality KV snapshot differs")
    ids=torch.from_numpy(np.fromfile(args.artifact_dir/"input_ids.i32",dtype="<i4").astype(np.int64)[None,:])
    vocab=manifest["model"]["vocab_size"]
    tensors=[torch.from_numpy(np.fromfile(outputs/f"chunk_{i:03d}_logits.f32",dtype="<f4").reshape(128,vocab)) for i in range(8)]
    score=score_logit_chunks(ids,tensors)
    if score["perplexity"] != 11.001205053580117 or score["summed_nll_fp32"] != 2453.1589279174805:
        raise ValueError("representative PPL regression")
    verify_original()
    if decode.shell(args.adb,f"sha256sum {native[0]}").split()[0] != runner_sha: raise ValueError("runner changed")
    for name,digest in package["files"].items():
        if decode.shell(args.adb,f"sha256sum {package_root}/{name}").split()[0] != digest: raise ValueError("package changed")
    write_json(out/"quality.json",{"schema_version":1,"score":score,"execution":execution,"backends":summaries,
        "outputs":validated,"reference_metrics_sha256":decode.sha256(reference_metric),"logits_kv_byte_exact":True,
        "evidence":{p.name:decode.sha256(p) for p in out.iterdir() if p.is_file() and p.name!="turboquant_full_model"}})
    print(json.dumps(score),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("artifact-dir","stage-dir","results-dir","reference","runtime-package-dir","base-package-dir"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--adb",type=Path,default=Path("/mnt/c/adb/adb.exe"))
    parser.add_argument("--sdk-root",type=Path,default=Path("/home/hjw/qairt/2.48.0.260626"))
    parser.add_argument("--ndk-root",type=Path,default=Path("/home/hjw/android-ndk-r26c"))
    for name,default in (("max-ap",35.),("max-battery",32.5),("max-skin",34.),("cooling-timeout",1800.),("thermal-interval",10.)):
        parser.add_argument("--"+name,type=float,default=default)
    execute(parser.parse_args())

if __name__ == "__main__": main()
