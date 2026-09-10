"""Native FP16 M=1/prefill companions for immutable Qwen3 source artifacts.

The source precision is not relabelled: only its hash-verified BF16 weights,
FP32 constants, and prompt are consumed. No calibration/DLC conversion occurs.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import shlex
import tempfile

import numpy as np
from scripts.runtime import decoder_layer as decoder
from scripts.runtime import full_model as runtime
from scripts.runtime.htp_adapter import runtime_shared_libraries
from turboquant_qnn.runtime.full_model import (
    pinned_model_contract, full_model_native_source_hashes, geometry_kv_interface,
)
from turboquant_qnn.runtime.qnn_env import QnnEnv

ROOT = Path(__file__).resolve().parents[2]
MODEL_SOURCE = ROOT / "device/tq_htp_native_linear_model.cpp"
PLANS = ("layer-layer", "decoder-layer-separate-encode-attention", "decoder-layer-fused-encode-attention")

def write_json(path: Path, value: object):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

def specifications(manifest: dict, phase: str, rows: int) -> list[dict]:
    model = manifest["model"]
    layers = model["num_hidden_layers"]
    h, width = model["hidden_size"], model["intermediate_size"]
    q, k = model["num_attention_heads"]*model["head_dim"], model["num_key_value_heads"]*model["head_dim"]
    shapes = {"q": [q,h], "k": [k,h], "v": [k,h], "o": [h,q],
              "gate": [width,h], "up": [width,h], "down": [h,width]}
    result = []
    for layer in range(layers):
        for op in decoder.PROJECTIONS:
            weight = manifest["weights"][f"layers/{layer:03d}/{op}_proj"]
            if weight["shape"] != shapes[op]: raise ValueError("source projection geometry differs from model")
            result.append({"name": f"tq_{phase}_l{layer:03d}_{op}_proj", "layer": layer,
                           "op": op + "_proj", "context": layer // 4, "rows": rows,
                           "weight": weight, "in": weight["shape"][1], "out": weight["shape"][0]})
    weight = manifest["weights"]["lm_head"]
    result.append({"name": f"tq_{phase}_lm_head", "layer": None, "op": "lm_head",
                   "context": (layers + 3)//4, "rows": rows, "weight": weight,
                   "in": model["hidden_size"], "out": model["vocab_size"]})
    return result

def make_plan(manifest: dict, prefill: int = 128, generated: int = 128, capacity: int = 1024) -> str:
    if not 1 < prefill <= 128 or not 2 <= generated or prefill+generated-1 > capacity or capacity % 128:
        raise ValueError("invalid M=1 schedule/capacity")
    model, static = manifest["model"], manifest["cpu_static"]
    if model != pinned_model_contract(model["id"], model["revision"]):
        raise ValueError("source model differs from the pinned model contract")
    if manifest["kv_attention_contract"]["abi"] != "tq_custom_op_current_packed_v1":
        raise ValueError("source KV contract must be CURRENT_PACKED v1")
    values = {"schema": 1, "kv_attention.abi": "tq_custom_op_current_packed_v1",
              "cache.abi_id": geometry_kv_interface(model, max_tokens=capacity)["abi_id"],
              "cache.path": "tq_cache.bin", "embedding.path": static["embedding"]["path"],
              "final_norm.path": static["final_norm"]["path"],
              "input_ids.path": manifest["evaluation"]["input_ids"],
              "input_ids.count": manifest["evaluation"]["input_ids_count"]}
    fields = {"hidden_size": "hidden_size", "intermediate_size": "intermediate_size",
              "num_layers": "num_hidden_layers", "num_query_heads": "num_attention_heads",
              "num_kv_heads": "num_key_value_heads", "head_dim": "head_dim",
              "vocab_size": "vocab_size", "rms_eps": "rms_norm_eps", "rope_theta": "rope_theta"}
    values.update({"model."+k:model[v] for k,v in fields.items()})
    for layer in static["layers"]:
        for name, descriptor in layer.items():
            if isinstance(descriptor, dict) and "path" in descriptor:
                values[f"layer.{layer['index']:03d}.{name}"] = descriptor["path"]
    contexts = (manifest["model"]["num_hidden_layers"] + 3)//4 + 1
    values.update({"execution.profile": "autoregressive_decode", "model.prefill_tokens": prefill,
                   "model.decode_steps": generated-1, "cache.max_tokens": capacity,
                   "context.count": 2*contexts, "weight_quantization.profile": "all_fp16",
                   "activation_transport.abi": "fp16_ieee_direct_v1",
                   "activation_transport.method": "direct_ieee_fp16",
                   "activation_transport.dtype": "QNN_DATATYPE_FLOAT_16",
                   "activation_transport.rounding": "IEEE_RNE"})
    for phase, rows, base in (("prefill", prefill, 0), ("decode", 1, contexts)):
        for index in range(contexts):
            values[f"context.{base+index}.path"] = f"{phase}_contexts/{phase}_{index:02d}.SM8850.bin"
        for spec in specifications(manifest, phase, rows):
            prefix = (f"graph.{phase}.lm_head" if spec["layer"] is None else
                      f"graph.{phase}.layer.{spec['layer']:03d}.{spec['op']}")
            fields = {"name": spec["name"], "context": base+spec["context"],
                      "input_name": "x", "output_name": "y", "input_dtype": 534, "output_dtype": 534,
                      "input_dims": f"{rows},{spec['in']}", "output_dims": f"{rows},{spec['out']}",
                      "input_rows": rows, "input_features": spec["in"], "output_features": spec["out"],
                      "weight_bits": 16, "numeric_format": "fp16"}
            values.update({prefix + "." + k:v for k,v in fields.items()})
    return "".join(f"{k}={v}\n" for k,v in sorted(values.items()))

def validate_linear_inventory(inventory: dict, specs: list[dict]) -> None:
    graphs = inventory.get("info", {}).get("graphs", [])
    if len(graphs) != len(specs) or {x["info"]["graphName"] for x in graphs} != {s["name"] for s in specs}:
        raise ValueError("native linear graph inventory mismatch")
    by_name = {x["info"]["graphName"]: x["info"] for x in graphs}
    for spec in specs:
        for field, name, width, kind in (("graphInputs", "x", spec["in"], "APP_WRITE"),
                                         ("graphOutputs", "y", spec["out"], "APP_READ")):
            tensors = by_name[spec["name"]][field]
            if len(tensors) != 1:
                raise ValueError("native linear IO count mismatch")
            tensor = tensors[0]["info"]
            if (tensor["name"] != name or tensor["dataType"] != "QNN_DATATYPE_FLOAT_16" or
                tensor["type"] != "QNN_TENSOR_TYPE_" + kind or tensor["dimensions"] != [spec["rows"], width]):
                raise ValueError("native linear FP16 IO contract mismatch")

def build_linears(args):
    artifact, output = args.artifact_dir.resolve(), args.output_dir.resolve()
    decoder.validate_output_location(artifact, output)
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    # Validate the pinned source contract without consuming its old QNN files.
    plan = make_plan(manifest)
    (output / "full_model.plan").write_text(plan)
    sdk = QnnEnv.discover(args.sdk_root)
    env = sdk.process_env(extra_pythonpath=True)
    env["PATH"] = f"{sdk.host_bin}:{env.get('PATH', '')}"
    phase = "decode" if args.rows == 1 else "prefill"
    specs = specifications(manifest, phase, args.rows)
    if args.scope == "lm-head":
        specs = [s for s in specs if s["layer"] is None]
    receipt = {"schema_version": 2, "status": "BUILDING", "model": manifest["model"], "rows": args.rows,
               "scope": args.scope, "numeric_format": "fp16", "source_weights_only": True,
               "source_manifest_sha256": decoder.sha256(manifest_path), "contexts": [],
               "model_source_sha256": decoder.sha256(MODEL_SOURCE),
               "builder_source_sha256": decoder.sha256(Path(__file__)), "sdk_version": sdk.sdk_root.name}
    write_json(output / "native_linear_receipt.json", receipt)
    for index in sorted({s["context"] for s in specs}):
        group = [s for s in specs if s["context"] == index]
        base = f"{phase}_{index:02d}"
        print(f"building {base}: {len(group)} native FP16 graphs", flush=True)
        with tempfile.TemporaryDirectory(prefix=base+"-", dir=output) as temporary:
            work = Path(temporary)
            static = work / "static"; static.mkdir()
            env["TQ_LINEAR_STATIC_DIR"] = str(static)
            sources = []
            for spec in group:
                weight = spec["weight"]
                source = decoder.checked_source(artifact, weight)
                if weight["dtype"] != "BFLOAT16_LE" or weight["shape"] != [spec["out"], spec["in"]]:
                    raise ValueError("source weight type/shape mismatch")
                bits = np.fromfile(source, dtype="<u2")
                if bits.size != spec["in"] * spec["out"]:
                    raise ValueError("source matrix byte count mismatch")
                fp16 = (bits.astype(np.uint32) << 16).view(np.float32).astype("<f2")
                if not np.isfinite(fp16).all() or not np.any(fp16):
                    raise ValueError("invalid FP16 source weight")
                target = static / (spec["name"] + ".raw"); fp16.tofile(target)
                sources.append({**weight, "fp16_sha256": decoder.sha256(target)})
            definitions = ",".join('{"%s",%d,%d}' % (s["name"], s["in"], s["out"]) for s in group)
            source = work / "model.cpp"
            source.write_text(f"#define TQ_LINEAR_ROWS {args.rows}\n#define TQ_LINEAR_SPECS {definitions}\n" + MODEL_SOURCE.read_text())
            decoder.run([str(sdk.tool("qnn-model-lib-generator")), "-c", str(source), "-t", "x86_64-linux-clang",
                         "-l", base, "-o", str(work / "lib")], env, output / (base+".model.log"), work)
            names = [s["name"] for s in group]
            target = work / "target.json"
            write_json(target, {"devices": [{"device_id": 0, "soc_id": 87, "dsp_arch": "v81"}],
                                "graphs": [{"graph_names": names, "vtcm_mb": 4}]})
            wrapper = work / "wrapper.json"
            write_json(wrapper, {"backend_extensions": {"shared_library_path": str(sdk.backend("libQnnHtpNetRunExtensions.so")),
                                                        "config_file_path": str(target)}})
            decoder.run([str(sdk.tool("qnn-context-binary-generator")), "--backend", str(sdk.backend("libQnnHtp.so")),
                         "--model", str(work / "lib/x86_64-linux-clang" / f"lib{base}.so"),
                         "--config_file", str(wrapper), "--htp_socs", "sm8850", "--input_output_tensor_mem_type", "memhandle",
                         "--binary_file", base, "--output_dir", str(work)], env, output / (base+".context.log"), work)
            binary = work / (base+".SM8850.bin")
            if not binary.exists(): binary = work / (base+".bin")
            inventory_path = work / "inventory.json"
            decoder.run([str(sdk.tool("qnn-context-binary-utility")), "--context_binary", str(binary),
                         "--json_file", str(inventory_path)], env, output / (base+".inventory.log"))
            inventory = json.loads(inventory_path.read_text())
            validate_linear_inventory(inventory, group)
            entry = {"index": index, "binary": base+".SM8850.bin", "sha256": decoder.sha256(binary),
                     "bytes": binary.stat().st_size, "graph_names": names, "inventory": inventory, "source_weights": sources}
            os.replace(binary, output / entry["binary"])
            receipt["contexts"].append(entry)
            write_json(output / "native_linear_receipt.json", receipt)
    if decoder.sha256(manifest_path) != receipt["source_manifest_sha256"] or decoder.sha256(MODEL_SOURCE) != receipt["model_source_sha256"]:
        raise RuntimeError("source changed during build")
    receipt["status"] = "BUILT_REQUIRES_HARDWARE_CORRECTNESS"
    write_json(output / "native_linear_receipt.json", receipt)

def checked_receipt(directory: Path, name: str, manifest: dict, source_sha: str) -> dict:
    value = json.loads((directory / name).read_text())
    if (value.get("status") != "BUILT_REQUIRES_HARDWARE_CORRECTNESS" or
        value.get("model") != manifest["model"] or value.get("source_manifest_sha256") != source_sha):
        raise ValueError(f"incomplete/wrong-model build receipt: {directory}")
    return value

def stage(args):
    artifact, destination = args.artifact_dir.resolve(), args.stage_dir.resolve()
    decoder.validate_output_location(artifact, destination)
    if destination.exists(): raise FileExistsError("use a fresh AR stage")
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text()); source_sha = decoder.sha256(manifest_path)
    plan = make_plan(manifest, generated=args.generated_tokens)
    adapter = args.adapter_dir.resolve()
    adapter_receipt = json.loads((adapter / "attention_build_receipt.json").read_text())
    geometry = adapter_receipt["geometry"]
    m = manifest["model"]
    if (geometry["layers"] != m["num_hidden_layers"] or geometry["query_heads"] != m["num_attention_heads"] or
        geometry["kv_heads"] != m["num_key_value_heads"] or geometry["head_dim"] != m["head_dim"] or
        geometry["tq4_capacity"] != 1024 or adapter_receipt["profile_instrumented"]):
        raise ValueError("adapter geometry/profile does not match AR workload")
    expected_packages = json.loads((adapter / "op_package_build_receipt.json").read_text())["artifact_sha256"]
    package_sha = {n:expected_packages[n] for n in ("libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so")}
    files = {}
    destination.mkdir(parents=True)
    def add(source: Path, name: str, expected: str | None = None, copy: bool = False):
        if Path(name).is_absolute() or ".." in Path(name).parts or name in files:
            raise ValueError("unsafe/duplicate stage path")
        digest = decoder.sha256(source)
        if expected is not None and digest != expected: raise ValueError(f"stage source SHA mismatch: {source}")
        target = destination / name; target.parent.mkdir(parents=True, exist_ok=True)
        if copy or not str(source.resolve()).startswith("/mnt/"): shutil.copy2(source, target)
        else: target.symlink_to(source.resolve())
        files[name] = {"bytes": source.stat().st_size, "sha256": digest, "source_path": str(source.resolve()),
                       "remote_link_target": None}
    for descriptor in [manifest["cpu_static"]["embedding"], manifest["cpu_static"]["final_norm"],
                       *[v for layer in manifest["cpu_static"]["layers"] for v in layer.values() if isinstance(v, dict)]]:
        source = decoder.checked_source(artifact, descriptor)
        add(source, descriptor["path"], descriptor["sha256"])
    evaluation = manifest["evaluation"]
    inp = {"path": evaluation["input_ids"], "sha256": evaluation["input_ids_sha256"], "bytes": evaluation["input_ids_bytes"]}
    input_path = decoder.checked_source(artifact, inp)
    add(input_path, inp["path"], inp["sha256"])
    if input_path.stat().st_size != evaluation["input_ids_count"] * 4:
        raise ValueError("input token count mismatch")
    receipts = {}
    for phase, rows, directory in (("prefill", 128, args.prefill_linears), ("decode", 1, args.decode_linears)):
        directory = directory.resolve()
        r = checked_receipt(directory, "native_linear_receipt.json", manifest, source_sha)
        if r.get("rows") != rows or r.get("numeric_format") != "fp16": raise ValueError("linear precision/rows mismatch")
        specs = specifications(manifest, phase, rows)
        expected_contexts = sorted({s["context"] for s in specs})
        if args.plan != "layer-layer": expected_contexts = expected_contexts[-1:]
        selected = [c for c in r["contexts"] if c["index"] in expected_contexts]
        if [c["index"] for c in selected] != expected_contexts: raise ValueError("missing or duplicate linear contexts")
        for entry in selected:
            group = [s for s in specs if s["context"] == entry["index"]]
            validate_linear_inventory(entry["inventory"], group)
            add(directory / entry["binary"], f"{phase}_contexts/{phase}_{entry['index']:02d}.SM8850.bin", entry["sha256"])
        receipts[phase+"_linear"] = r
    for library in runtime_shared_libraries(adapter):
        expected = {**adapter_receipt.get("head_append_artifact_sha256", {}), **adapter_receipt["artifact_sha256"]}.get(library.name)
        if expected is None: raise ValueError(f"unreceipted adapter library: {library.name}")
        for folder in ("kv_append", "kv_attention"):
            add(library, folder+"/"+library.name, expected)
    add(adapter / "libOpPkgExample_v81skel.so", "libOpPkgExample_v81skel.so", package_sha["libOpPkgExample_v81skel.so"])
    if args.plan != "layer-layer":
        for rows, directory in ((128, args.prefill_decoder), (1, args.decode_decoder)):
            if directory is None: raise ValueError("integrated plan requires both row-shape decoder directories")
            directory = directory.resolve()
            r = checked_receipt(directory, "decoder_layer_receipt.json", manifest, source_sha)
            if (r["rows"] != rows or r["capacity"] != 1024 or r["debug_outputs"] or r["context_shard_layers"] != 4 or
                r["requested_layers"] != list(range(m["num_hidden_layers"])) or r["execution_plan"] != args.plan or
                r["op_package_runtime_sha256"] != package_sha or r["kv_state_contract"] != "current_packed_split_io_slots_v1"):
                raise ValueError("integrated decoder receipt contract mismatch")
            if [c["layer"] for c in r["contexts"]] != r["requested_layers"]: raise ValueError("decoder layer coverage mismatch")
            binaries = {}
            for entry in r["contexts"]:
                decoder.validate_inventory(entry["io"], entry["graph_name"], m, rows, 1024, False)
                if entry["context_index"] != entry["layer"]//4: raise ValueError("decoder shard mapping mismatch")
                if entry["state_layout"] != decoder.state_layout(m, entry["layer"], 1024): raise ValueError("decoder KV layout mismatch")
                pair = (entry["sha256"], entry["bytes"])
                if binaries.setdefault(entry["binary"], pair) != pair: raise ValueError("conflicting shared binary receipt")
            for name, (digest, size) in binaries.items():
                if (directory / name).stat().st_size != size: raise ValueError("decoder size mismatch")
                add(directory / name, "kv_attention/decoder_layer/"+name, digest)
            receipts[f"decoder_r{rows}"] = r
    sdk = QnnEnv.discover(args.sdk_root)
    for source in runtime._runtime_files(sdk): add(source, source.name)
    (destination / "full_model.plan").write_text(plan)
    files["full_model.plan"] = {"sha256": decoder.sha256(destination / "full_model.plan"),
                                "bytes": len(plan.encode()), "remote_link_target": None}
    if decoder.sha256(manifest_path) != source_sha: raise ValueError("source manifest changed during stage")
    receipt = {"schema_version": 2, "model_role": "optimization" if m["id"] == "Qwen/Qwen3-1.7B" else "validation",
               "representative_quality_baseline": "Qwen/Qwen3-4B", "model": m,
               "source_manifest_sha256": source_sha, "source_artifact": str(artifact),
               "numeric_format": "fp16", "source_precision_contexts_reused": False,
               "plan": args.plan, "prefill_tokens": 128, "generated_tokens": args.generated_tokens,
               "capacity": 1024, "remote_dir": args.remote_dir, "files": files, "build_receipts": receipts}
    write_json(destination / "decode_stage_receipt.json", receipt)
    print(f"staged {m['id']} {args.plan}: {sum(f['bytes'] for f in files.values())} bytes", flush=True)

def deploy(args):
    directory = args.stage_dir.resolve()
    receipt = json.loads((directory / "decode_stage_receipt.json").read_text())
    remote = receipt["remote_dir"]
    if not remote.startswith("/data/local/tmp/tq-ar-") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_/" for c in remote) or ".." in remote:
        raise ValueError("unsafe remote directory")
    runtime._require_s26_target(args.adb)
    shared = {}
    if args.reuse_stage_dir is not None:
        if args.resume: raise ValueError("reuse is selected only for a fresh deployment")
        reuse = json.loads((args.reuse_stage_dir / "decode_stage_receipt.json").read_text())
        reuse_remote = reuse["remote_dir"]
        import re
        if not re.fullmatch(r"/data/local/tmp/tq-ar-[A-Za-z0-9_-]+", reuse_remote) or reuse_remote == remote:
            raise ValueError("unsafe/shared deployment root")
        # Reuse only exact content, never a similarly named model or context.
        for name, entry in receipt["files"].items():
            original = reuse["files"].get(name)
            # Native context/token safety gates forbid final-path symlinks;
            # Android may also forbid hardlinks. Copy these files normally.
            if (original and original["sha256"] == entry["sha256"] and
                Path(name).name != "input_ids.i32" and not name.endswith(".SM8850.bin")):
                shared[name] = reuse_remote+"/"+name
    actual = {}
    if args.resume:
        bound = runtime._adb(args.adb, "shell", f"sha256sum {remote}/full_model.plan", capture=True).stdout.split()[0]
        if bound != receipt["files"]["full_model.plan"]["sha256"]:
            raise ValueError("resume target belongs to another plan")
        known = sorted(receipt["files"])
        if any(Path(n).is_absolute() or ".." in Path(n).parts for n in known):
            raise ValueError("unsafe resume inventory")
        # Runtime overlays/results may contain legitimate symlinks. Inspect
        # only immutable inventory entries; never remove unrelated run files.
        command = (f"cd {remote} && for entry in "+" ".join(shlex.quote(n) for n in known)+
                   '; do if [ -e "$entry" ] || [ -L "$entry" ]; then sha256sum -- "$entry" || exit 1; fi; done')
        result = runtime._adb(args.adb,"shell",command,capture=True)
        actual = {line.split(None,1)[1]:line.split(None,1)[0] for line in result.stdout.splitlines()}
    else:
        runtime._adb(args.adb, "shell", f"test ! -e {remote} && mkdir {remote}", capture=True)
    for name, entry in receipt["files"].items():
        path = directory / name
        if Path(name).is_absolute() or ".." in Path(name).parts or decoder.sha256(path) != entry["sha256"]:
            raise ValueError("stage inventory/source mismatch")
        if name in actual:
            if actual[name] != entry["sha256"]: raise ValueError("resume refuses to overwrite a changed remote file")
            continue
        target = remote+"/"+name
        parent = str(Path(target).parent)
        # A missing file beneath an externally linked directory must never be
        # uploaded into the source stage through that link.
        components = Path(name).parts[:-1]
        parents = [remote+"/"+"/".join(components[:i]) for i in range(1,len(components)+1)]
        guard = " && ".join("test ! -L "+shlex.quote(p) for p in [remote,*parents])
        runtime._adb(args.adb, "shell", guard+" && mkdir -p " + shlex.quote(parent))
        if name in shared:
            source = shared[name]
            digest = runtime._adb(args.adb, "shell", "sha256sum "+shlex.quote(source), capture=True).stdout.split()[0]
            if digest != entry["sha256"]: raise ValueError("shared device content differs")
            runtime._adb(args.adb, "shell", "ln -s "+shlex.quote(source)+" "+shlex.quote(target))
        else:
            runtime._adb(args.adb, "push", runtime._windows_path(path), target)
    from scripts.validation.decode_benchmark import verify_stage
    verify_stage(args.adb, directory, receipt)
    print("AR stage deployed and SHA verified", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    build = commands.add_parser("build-linears")
    build.add_argument("--artifact-dir", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--sdk-root", type=Path)
    build.add_argument("--rows", type=int, choices=(1, 128), required=True)
    build.add_argument("--scope", choices=("all", "lm-head"), default="all")
    build.set_defaults(func=build_linears)
    staging = commands.add_parser("stage")
    staging.add_argument("--artifact-dir", type=Path, required=True)
    staging.add_argument("--stage-dir", type=Path, required=True)
    staging.add_argument("--adapter-dir", type=Path, required=True)
    staging.add_argument("--prefill-linears", type=Path, required=True)
    staging.add_argument("--decode-linears", type=Path, required=True)
    staging.add_argument("--prefill-decoder", type=Path)
    staging.add_argument("--decode-decoder", type=Path)
    staging.add_argument("--plan", choices=PLANS, required=True)
    staging.add_argument("--generated-tokens", type=int, default=128)
    staging.add_argument("--remote-dir", required=True)
    staging.add_argument("--sdk-root", type=Path)
    staging.set_defaults(func=stage)
    upload = commands.add_parser("deploy")
    upload.add_argument("--stage-dir", type=Path, required=True)
    upload.add_argument("--adb", type=Path, default=Path("/mnt/c/adb/adb.exe"))
    upload.add_argument("--resume", action="store_true", help="verify and skip existing files; copy missing files only")
    upload.add_argument("--reuse-stage-dir", type=Path,
                        help="fresh deployment: share immutable library/static files; context binaries and token IDs are copied")
    upload.set_defaults(func=deploy)
    args = parser.parse_args(); args.func(args)

if __name__ == "__main__": main()
