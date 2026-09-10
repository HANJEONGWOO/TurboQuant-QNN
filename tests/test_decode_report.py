import copy
import pytest
from scripts.validation.decode_report import compare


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
