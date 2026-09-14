import pytest
from turboquant_qnn.runtime.decode_metrics import parse_decode_metrics, COMPONENTS
from scripts.validation.decode_benchmark import validate_runner_args

def evidence(plan="decoder-layer-fused-encode-attention", warmups=0):
    config = {"prefill_tokens":128, "generated_tokens":3, "layers":28, "warmup_runs":warmups,
              "measurement_runs":1, "warmup_generated_tokens":3, "ignore_eos":1,
              "diagnostic_logits":0, "plan":plan, "clock":"steady_clock", "pid":17,
              "vocab_size":151936, "capacity":1024, "eos_ids":"151643,151645"}
    def line(tag, fields): return tag+" "+" ".join(f"{k}={v}" for k,v in fields.items())
    lines = [line("AR_CONFIG", config)]
    for iteration in range(warmups+1):
        for i in range(3):
            token = {"iteration":iteration, "warmup":int(iteration<warmups), "index":i,
                     "rows":128 if i==0 else 1, "position":0 if i==0 else 127+i,
                     "sequence_length":128+i, "input":-1 if i==0 else i+9, "token":i+10,
                     "graph_calls":478 if plan=="layer-layer" else 30, "ready_ns":1000*(i+1),
                     "interval_ns":1000, "graph_ns":500, "pid":17,
                     **{k+"_ns":500 if k=="integrated" else 0 for k in COMPONENTS}}
            lines.append(line("AR_TOKEN", token))
        lines.append(line("AR_RUN", {"iteration":iteration, "warmup":int(iteration<warmups),
                     "generated_tokens":3, "ttft_ns":1000, "decode_ns":2000,
                     "decode_calls":2, "committed_tokens":130, "generation":84,
                     "context_reprepare":0, "kv_reset":1, "pid":17}))
    steps=(warmups+1)*3
    lines.append(line("AR_OK", {"steps":steps, "htp_append_calls":steps*28, "htp_attention_calls":steps*28,
                 "cpu_append_calls":0, "cpu_attention_calls":0, "host_fallback":0,
                 "persistent_contexts":1, "timing_file_writes":0, "timing_logits_hashes":0}))
    lines.append("FULL_MODEL_OK pid=17")
    return "\n".join(lines)

@pytest.mark.parametrize("plan", ["layer-layer", "decoder-layer-separate-encode-attention", "decoder-layer-fused-encode-attention"])
def test_decode_protocol_requires_actual_m1_feedback(plan):
    parsed = parse_decode_metrics(evidence(plan, 1))
    assert parsed["timing_eligible"] and parsed["ppl"] is None
    assert parsed["runs"][1]["tpot_mean_ns"] == 1000


def test_profiled_same_workload_is_not_latency_baseline():
    log = evidence(warmups=1)
    ordinary = parse_decode_metrics(log)
    profiled = parse_decode_metrics(log, profiling=True)
    assert ordinary["timing_eligible"] is True
    assert profiled["timing_eligible"] is False
    assert ordinary["runs"] == profiled["runs"]
    assert ordinary["config"] == profiled["config"]


@pytest.mark.parametrize("invalid", [None, "false", 1])
def test_profile_context_must_be_explicit_boolean(invalid):
    with pytest.raises(ValueError, match="boolean"):
        parse_decode_metrics(evidence(), profiling=invalid)

@pytest.mark.parametrize("before,after", [
    ("rows=1 ", "rows=128 "), ("input=10 ", "input=77 "),
    ("position=128 ", "position=127 "), ("graph_calls=30", "graph_calls=29"),
    ("graph_ns=500", "graph_ns=501"), ("integrated_ns=500", "integrated_ns=499"),
    ("generation=84", "generation=83"), ("context_reprepare=0", "context_reprepare=1"),
    ("kv_reset=1", "kv_reset=0"), ("host_fallback=0", "host_fallback=1"),
    ("htp_append_calls=84", "htp_append_calls=0"), ("interval_ns=1000", "interval_ns=999"),
    ("FULL_MODEL_OK pid=17", ""), ("AR_TOKEN ", "interleaved AR_TOKEN "),
])
def test_tampered_decode_evidence_rejected(before, after):
    log = evidence()
    assert before in log
    with pytest.raises(ValueError): parse_decode_metrics(log.replace(before, after, 1))

@pytest.mark.parametrize("args", [["--decode-steps","999"], ["--plan","other"],
                                  ["--graph-residency"], ["--mem-registration","batched","--mem-registration","individual"]])
def test_workload_overrides_rejected(args):
    with pytest.raises(ValueError): validate_runner_args(args)

def test_only_optimization_overrides_allowed():
    validate_runner_args(["--graph-residency","retained","--graph-retain-count","4",
                          "--mem-registration","batched"])


def resource_evidence():
    log = evidence().replace("prefill_tokens=128", "hidden_size=2048 prefill_tokens=128")
    lines=[]
    for line in log.splitlines():
        if line.startswith("AR_TOKEN "):
            rows = 128 if "index=0 " in line else 1
            line += (f" hidden_copy_bytes={rows*2048*4} logits_conversion_bytes={rows*151936*4}"
                     " cpu_user_ns=1 cpu_system_ns=2 storage_read_bytes=3 minor_faults=4 major_faults=5")
        lines.append(line)
    lines.append("AR_RESOURCES scope=all_runs_including_warmup integrated_executes=84"
                 " integrated_registrations=2924 integrated_registration_ns=1 append_executes=0"
                 " attention_executes=0 glue_executes=3 linear_executes=3 hidden_copy_bytes=1064960"
                 " append_input_copy_bytes=0 attention_input_copy_bytes=0 attention_output_copy_bytes=0"
                 " invocation_registrations=0 intermediate_copies=0 staging_copies=0 pid=17")
    lines.append("BENCH_MEMORY phase=ar_decode sampled_peak_rss_kib=100 lifetime_hwm_kib=110 samples=2 interval_ms=1000 pid=17")
    return "\n".join(lines)


def test_resource_scope_and_sampled_memory():
    result = parse_decode_metrics(resource_evidence())
    assert result["resources_including_warmup"]["integrated_executes"] == 84
    assert result["process_memory"]["ar_decode"]["sampled_peak_rss_kib"] == 100


def rolling_resource_evidence():
    return (resource_evidence()
        .replace("AR_CONFIG ", "AR_CONFIG current_slot_registration=rolling kv_heads=8 ")
        .replace("invocation_registrations=0", "invocation_registrations=896")
        .replace("AR_RESOURCES ", "AR_RESOURCES slot_live_handles=896 slot_peak_handles=896 "
                 "slot_registrations=1792 slot_deregistrations=896 slot_registration_ns=1 slot_deregistration_ns=2 "))


def test_rolling_slot_counts_independently_derived():
    parsed = parse_decode_metrics(rolling_resource_evidence())
    assert parsed["resources_including_warmup"]["slot_registrations"] == 1792


@pytest.mark.parametrize("before,after", [
    ("slot_live_handles=896", "slot_live_handles=895"),
    ("slot_peak_handles=896", "slot_peak_handles=1792"),
    ("slot_registrations=1792", "slot_registrations=896"),
    ("slot_deregistrations=896", "slot_deregistrations=0"),
    ("invocation_registrations=896", "invocation_registrations=0"),
    ("slot_registration_ns=1", "slot_registration_ns=2"),
    ("integrated_registrations=2924", "integrated_registrations=0"),
    ("current_slot_registration=rolling", "current_slot_registration=eager"),
    ("kv_heads=8", "kv_heads=4"),
])
def test_rolling_registration_tampering_rejected(before, after):
    with pytest.raises(ValueError):
        parse_decode_metrics(rolling_resource_evidence().replace(before, after))


@pytest.mark.parametrize("before,after", [("linear_executes=3","linear_executes=2"),
    ("staging_copies=0","staging_copies=1"), ("integrated_executes=84","integrated_executes=83"),
    ("attention_input_copy_bytes=0","attention_input_copy_bytes=4"),
    ("hidden_copy_bytes=1048576","hidden_copy_bytes=4"),
    ("sampled_peak_rss_kib=100","sampled_peak_rss_kib=111"), ("samples=2","samples=0")])
def test_resource_evidence_mutations_rejected(before, after):
    with pytest.raises(ValueError): parse_decode_metrics(resource_evidence().replace(before,after))
