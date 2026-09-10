from __future__ import annotations
import shutil
import subprocess
import re
from pathlib import Path

import pytest
from turboquant_qnn.runtime.benchmark_metrics import parse_benchmark_metrics
from tests.test_decoder_timing_parser import _markers, _parse
from scripts.validation.decoder_benchmark import parse_thermal, validate_resume_settings


def evidence(plan="layer-layer", replays=1):
    model = {"num_hidden_layers": 36, "num_key_value_heads": 8, "num_attention_heads": 32,
             "hidden_size": 2560, "vocab_size": 151936}
    def cycle(replay):
        lines = []
        for i in range(8):
            name = f"chunk_{i:03d}"
            lines += _markers(plan, step=name)
            lines += [f"BENCH_CPU step={name} user_ns=10 system_ns=20 scope=decoder_step pid=7",
                      f"BENCH_BOUNDARY_COPY step={name} hidden_load_calls=1 hidden_load_bytes=1310720 "
                      f"logits_conversion_output_bytes=77791232 logits_fnv1a64={i} replay={replay} pid=7"]
        return lines
    lines = cycle(0)
    metrics = {"decoder_timings": _parse("\n".join(lines), plan=plan, steps=8),
               "kv_append_backend": {"adapter_input_copy_bytes": 0, "adapter_input_copies": 0, "kv_output_staging_copies": 0},
               "attention_backend": {"adapter_input_copy_bytes": 0, "adapter_output_copy_bytes": 0,
                   "adapter_input_copies": 0, "adapter_output_copies": 0, "kv_output_staging_copies": 0},
               "decoder_backend": {"host_hidden_load_bytes": 10485760, "host_intermediate_copies": 0}}
    lines += ["BENCH_ALLOCATION kv_bytes=38930944 workspace_bytes=1024 coverage=application_kv_and_decoder_workspace_subset additive_to_rss=0 pid=7",
              "BENCH_PREP_COPY available=0 reason=adapter_setup_copies_not_instrumented pid=7",
              "BENCH_MONITOR sampler_cpu_ns=42 interval_ms=1000 pid=7"]
    for phase in ("prepare", "inference", "postrun", *(('sustained',) if replays else ())):
        lines += [f"BENCH_MEMORY phase={phase} sampled_peak_rss_kib=1024 lifetime_hwm_kib=2048 samples=2 interval_ms=1000 pid=7",
                  f"BENCH_PHASE phase={phase} wall_ns=100 cpu_user_ns=10 cpu_system_ns=20 pid=7"]
    if replays:
        lines += [f"BENCH_SUSTAINED_BEGIN repeats={replays} chunks=8 rows=128 context_reprepare=0 kv_reset=full_payload_and_sequence baseline_outputs_preserved=1 pid=7"]
        for i in range(replays):
            lines += [f"BENCH_REPLAY_LOG iteration={i} {line}" for line in cycle(1)]
            duration = metrics['decoder_timings']['duration_ns']
            lines += [f"BENCH_SUSTAINED_CYCLE iteration={i} decoder_ns={duration} reset_ns=100 reset_bytes=38930688 wall_ns={duration+1000} context_reprepare=0 pid=7"]
        lines += [f"BENCH_SUSTAINED_END repeats={replays} wall_ns=1000000 pid=7"]
    return "\n".join(lines), dict(plan=plan, model=model, pid=7, expected_replays=replays, runtime_metrics=metrics)


@pytest.mark.parametrize("plan", ["layer-layer", "decoder-layer-separate-encode-attention", "decoder-layer-fused-encode-attention"])
@pytest.mark.parametrize("replays", [0, 1, 2])
def test_seven_metrics_have_explicit_scopes(plan, replays):
    log, arguments = evidence(plan, replays)
    result = parse_benchmark_metrics(log, **arguments)
    assert result['baseline']['cpu_user_ns'] == 80
    assert result['baseline']['cpu_system_ns'] == 160
    assert result['copies']['measured_payload_copy_bytes'] == 10485760
    assert result['copies']['prepare_copy_bytes'] is None
    assert len(result['sustained']) == replays
    assert all(item['duration_increase_vs_initial_pct'] == 0 for item in result['sustained'])


@pytest.mark.parametrize("old,new", [
    ('user_ns=10 system_ns=20 scope=decoder_step pid=7', 'user_ns=10 system_ns=20 scope=decoder_step pid=8'),
    ('scope=decoder_step', 'scope=whole_process'),
    ('hidden_load_bytes=1310720', 'hidden_load_bytes=1'),
    ('logits_conversion_output_bytes=77791232', 'logits_conversion_output_bytes=1'),
    ('logits_fnv1a64=0 replay=1', 'logits_fnv1a64=1 replay=1'),
    ('reset_bytes=38930688', 'reset_bytes=0'),
    ('context_reprepare=0', 'context_reprepare=1'),
    ('sampled_peak_rss_kib=1024', 'sampled_peak_rss_kib=4096'),
    ('samples=2', 'samples=0'),
    ('additive_to_rss=0', 'additive_to_rss=1'),
    ('BENCH_MONITOR sampler_cpu_ns=42 interval_ms=1000', 'BENCH_MONITOR sampler_cpu_ns=42 interval_ms=100'),
    ('BENCH_SUSTAINED_END', 'BROKEN_SUSTAINED_END'),
])
def test_forged_or_partial_measurements_are_rejected(old, new):
    log, arguments = evidence()
    assert old in log
    with pytest.raises(ValueError):
        parse_benchmark_metrics(log.replace(old, new), **arguments)


def test_host_sampler_build_and_phase_reporting(tmp_path):
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('C++ compiler required')
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / 'benchmark_metrics_mock'
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-Wconversion',
                    '-pthread', '-I', str(root / 'device'), str(root / 'tests/fixtures/benchmark_metrics_mock.cpp'),
                    '-o', str(binary)], check=True, capture_output=True)
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    for phase in ('prepare', 'inference', 'postrun'):
        assert f'BENCH_MEMORY phase={phase} ' in result.stdout
        assert f'BENCH_PHASE phase={phase} ' in result.stdout
    assert 'BENCH_MONITOR sampler_cpu_ns=' in result.stdout
    inference = next(line for line in result.stdout.splitlines() if line.startswith('BENCH_MEMORY phase=inference '))
    assert int(re.search(r'samples=(\d+)', inference)[1]) >= 3


def test_thermal_parser_uses_current_hal_not_historical_callbacks():
    thermal = ('Thermal Status: 0\nCached temperatures:\n'
               'Temperature{mValue=99.0, mType=0, mName=AP, mStatus=0}\n'
               'Current temperatures from HAL:\n' + '\n'.join(
                   f'Temperature{{mValue={value}, mType=0, mName={name}, mStatus=0}}'
                   for name, value in [('AP', 34.0), ('BAT', 32.0), ('SKIN', 33.0)]) +
               '\nCurrent cooling devices from HAL:')
    result = parse_thermal(thermal, '  USB powered: true\n', 'mWakefulness=Dozing')
    assert result['temperatures_c']['AP'] == 34.0
    assert result['usb_powered'] and result['screen_inactive']
    with pytest.raises(ValueError):
        parse_thermal(thermal.replace('mName=BAT', 'mName=UNKNOWN'), '', '')


def test_resume_cannot_mix_measurement_settings():
    saved = {'sample_ms': 1000, 'sustained_repeats': 1, 'stage_fused': '/original',
             'resume': False, 'only_plan': None}
    resumed = {**saved, 'resume': True, 'only_plan': 'layer-layer'}
    validate_resume_settings(saved, resumed)
    for key, value in [('sample_ms', 2000), ('sustained_repeats', 0), ('stage_fused', '/changed')]:
        with pytest.raises(ValueError, match='resume settings differ'):
            validate_resume_settings(saved, {**resumed, key: value})
