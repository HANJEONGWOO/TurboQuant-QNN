# Decoder benchmark: seven measured quantities

Compare `layer-layer`, `decoder-layer-separate-encode-attention`, then
`decoder-layer-fused-encode-attention` on S26. The workload is Qwen3-4B,
all-FP16 linear, TQ4-LM-WHT KV, CURRENT_PACKED, capacity 1024, batch 1,
eight teacher-forced chunks of 128 tokens. This is not M=1 decode or TPOT.
No arithmetic, graph topology, KV layout or default execution plan changes
are part of the instrumentation.

## September 10 measured result

The completed [comparison tables](../benchmarks/qwen3-4b-decoder-seven-metrics-20260910.md)
and [machine-readable receipt](../benchmarks/qwen3-4b-decoder-seven-metrics-20260910.json)
bind the retained raw logs, stage provenance, output hashes, thermal samples,
and canonical PPL scores. Results use one fresh process plus one resident
replay per plan, in the order above; no native case was rerun after either
collection-only failure described below.

All three initial evaluations reproduce PPL **11.001205053580117**, summed
FP32 NLL **2453.1589279174805** for **1023 targets**, and identical SHA-256
digests for all eight logits files and the entire KV allocation. Layer-Layer
also matches the retained earlier result byte-for-byte. Decoder times are
1011.139 / 942.749 / 933.503 s; later identical-workload replays change duration
by -0.05% / +0.78% / +0.89%. These single observations do not establish a
statistically significant Separate-versus-Fused ranking or thermal steady state.

The original two timing receipts and source model manifest remained unchanged.
Raw evidence is under
`/mnt/d/TurboQuant-QNN/stages/decoder-seven-metrics-20260910/results`.

## Scopes

| Quantity | Scope and limitations |
| --- | --- |
| Decoder time | Sum of all eight decoder steps, all 36 layers plus final norm and LM head. Initial embedding/hidden load and logits file writes are outside this existing timer. |
| QNN time and calls | Same eight steps. Synchronous host wall around graphExecute, not pure DSP cycles. Independent expected call counts remain 4912 / 304 / 304. |
| CPU time | Process user and system CPU time sampled with getrusage around each decoder step. Includes CPU work inside QNN and all process threads, not blocked waiting time. Multi-core CPU time may exceed wall time. Preparation/window-wide CPU times are separate. |
| Process memory | VmRSS sampled every 1000 ms by default, plus phase-boundary samples. Phase peak RSS is sampled, not an exact peak. VmHWM is a process-lifetime high-water mark, not a phase-local peak. PSS and total HTP/device memory are not inferred. |
| Managed allocations | KV allocation and decoder workspace bytes are reported as a known subset. These are not added to RSS, which may already account for mapped/shared pages. Other QNN/HTP allocations remain unobserved. |
| Explicit copies | Existing append/attention payload copy counters plus the actual decoder hidden-load counter. Initial hidden loads are outside the decoder timer but included in this explicitly named inference-boundary copy scope. The resident-glue `host_intermediate_copies` and KV-output staging counters must stay zero; this does not imply zero append/attention input/output copies. Logits FP16-to-FP32 conversion writes are reported separately, not mislabeled as memcpy. |
| Preparation copies | Complete adapter setup-copy accounting is unavailable and is reported as N/A, not zero. Existing op packages/context artifacts are unchanged. |
| Quality | Canonical WikiText scorer, 1023 targets, summed FP32 NLL and PPL. Baseline logits and whole KV snapshots are retained for independent SHA/byte comparison. |
| Sustained performance | After the initial evaluation and its output snapshot, replay the identical full 1024-token workload in the same native process. Reset KV payload and sequence metadata, retain the allocation identity, model, QNN contexts and persistent handles. No context reprepare. |

The native sampler reports its own thread CPU time. It is part of total process
CPU time, not silently subtracted. FNV-1a scans of full logits are outside the
decoder timer in both initial and replay segments; replay hash agreement is a
diagnostic check, not a cryptographic proof of byte identity. Replay logs are
prefixed `BENCH_REPLAY_LOG`, so they cannot masquerade as additional PPL evidence.
Replay does not overwrite baseline logits or cache snapshots. KV clearing time
and bytes are separately recorded and excluded from decoder-step time.

The initial evaluation and later resident replay are separate timing segments,
not independent process launches. Initial-to-later change includes warm-cache,
DVFS and thermal effects; it is not attributed solely to temperature. One replay
does not establish a thermal steady-state plateau or statistical confidence.

## Reproduction

Rebuild/restage the native runner from current sources, using the original
matching op packages and Separate/Fused contexts. Model/DLC/context regeneration
is not required. The new instrumentation header is part of the runner source
identity. Use fresh host stage/result directories; do not hard-link mutable
runner logs, metrics or scripts to historical evidence.

```bash
PYTHONPATH=.:src venv/bin/python scripts/validation/decoder_benchmark.py \
  --artifact-dir .phase2_full_model/qwen3-4b-all-fp16-chunk128-v81 \
  --stage-separate /mnt/d/path/to/new-stage-separate \
  --stage-fused /mnt/d/path/to/new-stage-fused \
  --remote-separate /data/local/tmp/tq-stage-separate \
  --remote-fused /data/local/tmp/tq-stage-fused \
  --backup-remote /data/local/tmp/tq-benchmark-preserved-unique-session \
  --results-dir /mnt/d/path/to/new-results \
  --repetitions 1 --sustained-repeats 1 \
  --sample-ms 1000 --thermal-interval 10
```

`--repetitions` controls fresh-process comparisons per plan; `--sustained-repeats`
controls additional identical workloads within each process. The latter can be
zero to omit the sustained diagnostic. No additional pre-measurement HTP warmup
or OS page-cache flush is performed. Shapes and context length remain fixed;
this tool does not claim arbitrary context-length or M=1 support.

After stage upload/hash verification, the default launch gate requires three
samples at least 30 seconds apart with AP <=35 C, battery <=32.5 C, skin <=34 C,
thermal status 0, USB power, inactive screen and no other full-model process.
Thresholds, thermal sampling period and cooling timeout are configurable and
stored in settings.json. Telemetry failures are recorded, never replaced by
zero temperatures. Thermal status 0 is not proof of identical clocks or absence
of all throttling. Detailed QNN profiling/shadow/dumps are not enabled.

Historical remote outputs are moved to the explicitly chosen backup root;
unknown files cause a failure rather than deletion. For each case, preserve
command.log, the canonical runner log/metrics, baseline outputs, ppl.json,
thermal.jsonl and seven_metrics.json. `--resume` skips only completed cases;
it does not overwrite an unfinished case. The parser independently validates
CPU/copy coverage, graph counts, memory phases, replay reset and timing sums.

Generate tables only after all three cases complete. This command re-reads
the original logs, verifies metric/provenance hashes, checks exact reference
PPL/NLL and SHA-256 agreement for all eight logits and the full KV allocation:

```bash
PYTHONPATH=.:src venv/bin/python scripts/validation/decoder_benchmark_report.py \
  --results-dir /mnt/d/path/to/new-results \
  --reference-ppl /mnt/d/path/to/retained-reference/ppl.json \
  --output-json /path/to/new-comparison.json \
  --output-markdown /path/to/new-comparison.md
```

Output report paths must be new; existing reports are not overwritten. The
JSON retains per-chunk timings, CPU/memory phase scopes and copy categories,
so the rendered tables are not the only evidence.

Energy and actual DRAM traffic are outside this experiment. Faster execution,
lower CPU time, lower RSS or less explicit copying is not an energy measurement.

Elapsed timers use native `steady_clock`; telemetry uses host UTC. In the
2026-09-10 session, the phone's wall clock was incorrect (2026-05-30), recorded
in `device-clock.json`. Device file timestamps are not used to establish
freshness. The clock was not changed during the experiment.

The first native Layer-Layer run completed successfully, but collection
initially rejected replay-prefixed `DECODER_HOST_TIMING` as a fallback. The
host validator now allows only that exact numbered replay timing token and
still rejects `HOST_` in its payload. Collection was recovered from the
unchanged original raw log and device outputs, without a native rerun;
`collection-recovery.json` records the original log hash and recovery script.

Separate also completed both native segments successfully, but Windows ADB
could not create the long-named local KV snapshot path. Single-file pulls now
use a short temporary path when necessary, then rename locally under WSL;
failed transfers do not replace an existing destination. Its original logits
were retained under `recovery-preserved/` before recollection. The completed
native run was not repeated, and its recovery record binds the unchanged raw
log and the collector script.
