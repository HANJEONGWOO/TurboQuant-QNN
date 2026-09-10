import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.runtime.autoregressive import make_plan, specifications, validate_linear_inventory
from scripts.validation import decode_benchmark
from turboquant_qnn.runtime.full_model import pinned_model_contract


def manifest(model_id="Qwen/Qwen3-1.7B"):
    model = pinned_model_contract(model_id)
    h, i, d = model["hidden_size"], model["intermediate_size"], model["head_dim"]
    q, k = model["num_attention_heads"]*d, model["num_key_value_heads"]*d
    weights = {}
    for layer in range(model["num_hidden_layers"]):
        for op, shape in {"q":[q,h],"k":[k,h],"v":[k,h],"o":[h,q],"gate":[i,h],"up":[i,h],"down":[h,i]}.items():
            weights[f"layers/{layer:03d}/{op}_proj"] = {"shape":shape}
    weights["lm_head"] = {"shape":[model["vocab_size"],h]}
    return {"model":model, "weights":weights,
            "kv_attention_contract":{"abi":"tq_custom_op_current_packed_v1"},
            "cpu_static":{"embedding":{"path":"embedding.f32"}, "final_norm":{"path":"norm.f32"}, "layers":[]},
            "evaluation":{"input_ids":"input_ids.i32", "input_ids_count":1024}}


@pytest.mark.parametrize("model_id,layers,contexts", [("Qwen/Qwen3-1.7B",28,16),("Qwen/Qwen3-4B",36,20)])
def test_two_model_ar_plan_and_row_shapes(model_id, layers, contexts):
    source = manifest(model_id); original = copy.deepcopy(source)
    plan = dict(line.split("=",1) for line in make_plan(source).splitlines())
    assert plan["context.count"] == str(contexts)
    assert plan["model.num_layers"] == str(layers)
    assert plan["execution.profile"] == "autoregressive_decode"
    assert plan["graph.decode.layer.000.q_proj.input_rows"] == "1"
    assert plan["graph.prefill.layer.000.q_proj.input_rows"] == "128"
    assert plan["graph.decode.lm_head.numeric_format"] == "fp16"
    assert source == original


@pytest.mark.parametrize("change", ["model", "contract", "projection"])
def test_ar_source_contract_tampering_rejected(change):
    source = manifest()
    if change == "model": source["model"]["num_hidden_layers"] = 36
    elif change == "contract": source["kv_attention_contract"]["abi"] = "host_storage_only"
    else: source["weights"]["layers/000/q_proj"]["shape"] = [1,1]
    with pytest.raises(ValueError): make_plan(source)


@pytest.mark.parametrize("options", [{"prefill":0},{"prefill":129},{"generated":1},{"generated":1000},{"capacity":1000}])
def test_ar_schedule_rejected(options):
    with pytest.raises(ValueError): make_plan(manifest(), **options)


def test_linear_inventory_requires_exact_fp16_shapes_and_coverage():
    spec = specifications(manifest(), "decode", 1)[0]
    graph = {"graphName":spec["name"]}
    for field, name, width, kind in (("graphInputs","x",spec["in"],"APP_WRITE"), ("graphOutputs","y",spec["out"],"APP_READ")):
        graph[field] = [{"info":{"name":name,"type":"QNN_TENSOR_TYPE_"+kind,
                                 "dataType":"QNN_DATATYPE_FLOAT_16", "dimensions":[1,width]}}]
    inventory = {"info":{"graphs":[{"info":graph}]}}
    validate_linear_inventory(inventory,[spec])
    graph["graphInputs"][0]["info"]["dimensions"][0] = 128
    with pytest.raises(ValueError): validate_linear_inventory(inventory,[spec])


def test_package_overlay_mirrors_sdk_skel_at_process_cwd(tmp_path, monkeypatch):
    import json
    package = {"profile_instrumented":False, "decoder_attention_memory":"ddr", "artifact_sha256":{},
               "source_sha256":{},"compile_definitions":{}}
    for name in ("libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so"):
        (tmp_path/name).write_bytes(name.encode())
        package["artifact_sha256"][name] = decode_benchmark.sha256(tmp_path/name)
    (tmp_path/"op_package_build_receipt.json").write_text(json.dumps(package))
    commands=[]
    def shell(adb, command):
        commands.append(command)
        if command.startswith("sha256sum "):
            return package["artifact_sha256"][Path(command.split()[-1]).name]+"  file"
        return ""
    monkeypatch.setattr(decode_benchmark,"shell",shell)
    monkeypatch.setattr(decode_benchmark.runtime,"_windows_path",str)
    monkeypatch.setattr(decode_benchmark.runtime,"_adb",lambda *args,**kwargs:None)
    root = "/data/local/tmp/tq-ar-test"
    decode_benchmark.package_overlay(SimpleNamespace(runtime_package_dir=tmp_path,adb=Path("adb")),
        {"remote_dir":root,"plan":"layer-layer","files":{"libQnnHtpV81Skel.so":{},"libQnnHtp.so":{},
          **{"kv_attention/"+name:{"source_path":str(tmp_path/name),"sha256":digest}
             for name,digest in package["artifact_sha256"].items()}}})
    assert any(c.startswith(f"ln -s {root}/libQnnHtpV81Skel.so ") for c in commands)


def test_shared_deployment_copies_native_safe_token_file(tmp_path, monkeypatch):
    import json
    from scripts.runtime import autoregressive as ar
    stage=tmp_path/"stage"; stage.mkdir()
    old=tmp_path/"old"; old.mkdir()
    files={}
    for name in ("input_ids.i32","full_model.plan","libQnnHtp.so","lm.SM8850.bin"):
        (stage/name).write_bytes(name.encode())
        files[name]={"sha256":decode_benchmark.sha256(stage/name),"bytes":len(name)}
    receipt={"remote_dir":"/data/local/tmp/tq-ar-new","files":files}
    (stage/"decode_stage_receipt.json").write_text(json.dumps(receipt))
    (old/"decode_stage_receipt.json").write_text(json.dumps({**receipt,"remote_dir":"/data/local/tmp/tq-ar-old"}))
    commands=[]
    def adb(*args,**kwargs):
        commands.append(args)
        command=args[-1]
        if isinstance(command,str) and command.startswith("sha256sum "):
            return SimpleNamespace(stdout=files[Path(command.split()[-1]).name]["sha256"]+"  name")
        return SimpleNamespace(stdout="")
    monkeypatch.setattr(ar.runtime,"_adb",adb)
    monkeypatch.setattr(ar.runtime,"_require_s26_target",lambda *args:None)
    monkeypatch.setattr(ar.runtime,"_windows_path",str)
    monkeypatch.setattr(decode_benchmark,"verify_stage",lambda *args:None)
    ar.deploy(SimpleNamespace(stage_dir=stage,reuse_stage_dir=old,resume=False,adb=Path("adb")))
    assert any(args[1]=="push" and args[-1].endswith("/input_ids.i32") for args in commands)
    assert not any("ln -s" in str(args) and "input_ids.i32" in str(args) for args in commands)
    assert any("ln -s" in str(args) and "libQnnHtp.so" in str(args) for args in commands)
    assert any(args[1]=="push" and args[-1].endswith("/lm.SM8850.bin") for args in commands)
    assert not any("ln " in str(args) and "lm.SM8850.bin" in str(args) for args in commands)


@pytest.mark.parametrize("relative", ["", "results", "child/results"])
def test_results_cannot_mutate_immutable_source_tree(tmp_path, relative):
    source=tmp_path/"source"
    with pytest.raises(ValueError):
        decode_benchmark.validate_results_location(source/relative,source)
    decode_benchmark.validate_results_location(tmp_path/"results",source)


def test_unvalidated_17b_separate_cannot_enter_timing_table():
    check=decode_benchmark.validate_measurement_plan
    separate="decoder-layer-separate-encode-attention"
    with pytest.raises(ValueError, match="diagnostic-only"):
        check("Qwen/Qwen3-1.7B",separate,False)
    check("Qwen/Qwen3-1.7B",separate,True)
    check("Qwen/Qwen3-4B",separate,False)
    check("Qwen/Qwen3-1.7B","decoder-layer-fused-encode-attention",False)


def test_quality_gate_preserves_reference_active_capacity():
    from scripts.validation.runtime_quality_regression import reference_capacity
    assert reference_capacity({"kv_capacity":"active","cache":{"max_tokens":1024}})=="active"
    for mode, capacity in (("plan",4096),("plan",1024),("active",4096)):
        with pytest.raises(ValueError,match="active 1024"):
            reference_capacity({"kv_capacity":mode,"cache":{"max_tokens":capacity}})
