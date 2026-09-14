# Decoder benchmark: seven measured quantities

The chunk128 benchmark below and the [M=1 companion](#m1-decode-runtime-optimization)
are separate workloads; neither timing table substitutes for the other.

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

## M=1 decode runtime optimization

### September 11: 1.7B development measurements

The [four-arm result table](../benchmarks/qwen3-1.7b-m1-runtime-optimization-20260911.md)
and [receipt](../benchmarks/qwen3-1.7b-m1-runtime-optimization-20260911.json)
compare **Fused against itself**, changing retention, prefill reuse and then
registration batching. This is not a Layer-Layer/Separate/Fused speed ranking.
All four runs use the same runner binary, row-shape contexts and source weights;
the package overlay changes only prefill glue. Each arm is one observation.

- Switching to retained decode graphs reduces observed TPOT from 3.134 to
  1.166 s; the complete opt-in combination records 1.147 s. Generated 128-token
  sequences and the complete final KV allocation are identical in all four runs.
- Prefill reuse changes observed TTFT from 27.442 to 23.125 s in the retained
  arms. The final combined arm records 21.464 s versus 29.932 s initially.
  Differences between close values must not be presented as significant.
- Batching registers the same 114,996 integrated handles. It groups 112,896
  additional slot bindings into 448 API calls; the other bindings retain their
  existing setup path. Setup is still 67.893 s, versus 71.913 s in the preceding
  arm and 66.447 s initially. **It does not solve expensive registration setup.**
- Short, separately profiled three-output diagnostics show load-binary events
  in 21 then 28 decoder-layer invocations for the two switching M=1 steps,
  versus zero in both retained steps. Those diagnostics also check exact logits
  and KV bytes; their latency does not enter the warmed 128-output table.

The table binds runner SHA `61391318f414484afcafbb6bf190637b51fa1b6cabea04391f54d21b6c40d6d5`.
A subsequent prepare-only hardening publishes the active row-session pointer
after successful map insertion, preventing a dangling pointer on allocation
failure. It changes neither graph math nor the measured normal execution path;
final-source smoke evidence is kept separately rather than rewriting these runs.

These 1.7B results do not establish 4B full residency or a 4B latency improvement.
1.7B remains the development model; the existing 4B quality baseline is unchanged.
The final-source 4B Fused M=1 smoke (2 retained graphs in 1 decode context,
prefill reuse, batched registration) matches all three diagnostic logits,
generated tokens and the complete KV allocation of its earlier scalar control.
This short un-warmed check is not a new 4B timing baseline.

The final-source 4B WikiText regression also **passes on S26**: all eight
chunk logits and the complete 38,930,944-byte KV allocation are byte-identical
to the retained September 10 Fused reference. The canonical scorer returns
PPL **11.001205053580117**, summed FP32 NLL **2453.1589279174805**, 1023 targets.
The run uses FP16 linears, TQ4-LM-WHT, CURRENT_PACKED, prefill reuse and batched
registration with switching for this prefill-only workload. It reports 288
integrated decoder executes, zero invocation registrations, zero intermediate
copies and no CPU fallback. Original source-stage hashes pass before and after.
See the [final validation receipt](../benchmarks/runtime-optimization-validation-20260911.json)
for the separate successful checks and the deliberately unaccepted 1.7B
Separate/full-retention experiments. Host tests: 883 passed, 8 skipped
(69 subtests); native final-source smoke runner SHA is `6b3bf3136f70178dad5a4432425bf023f341ea240bf5a7e86f2c1409b87ec12a`.

After validation, the 1.7B Fused device stage was restored and SHA-verified.
Layer-Layer and Separate context copies were rotated off the device; their
complete host stages and all host measurement outputs remain available.
Only hash-verified device copies were removed, including the explicitly approved
old 4B Separate M=1 contexts. Device `/data` has 584,756 KiB free after restoration;
another large deployment requires a deliberate storage rotation, not deleting
the host evidence or original 4B baseline.

### Model roles and reproduction

Use Qwen3-1.7B for development and bottleneck isolation; keep Qwen3-4B as the
representative quality baseline and final validation target. Both use the same
runtime code, model-derived geometry and command-line options. A smaller model
is not a guarantee of graph residency: verify QNN load events independently.
Its weaker TQ4 PPL also does not become the project's representative quality result.

`scripts/runtime/autoregressive.py` creates **derived, native IEEE-FP16**
companions for rows 128 and 1. It consumes hash-verified BF16 weights and FP32
constants only, even when the source artifact contains older W16A16 graphs.
No old quantized DLC/context is relabelled as FP16; no calibration or model
download is needed when those source weights are already present. Source
artifacts remain immutable, and contexts are inventoried for exact names,
row shapes, IO types and sizes. Integrated plans need only two linear LM-head
contexts; their projections are already in the decoder-layer contexts.

```bash
# Repeat with --rows 128; use --scope all for Layer-Layer.
PYTHONPATH=.:src venv/bin/python -m scripts.runtime.autoregressive build-linears \
  --artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-chunk128-v81 \
  --output-dir /mnt/d/path/to/new-decode-linears --rows 1 --scope lm-head

# For each integrated row shape, the existing decoder builder accepts the
# explicit --source-weights-only option. It still verifies all consumed weights.
PYTHONPATH=.:src venv/bin/python -m scripts.runtime.autoregressive stage --help
PYTHONPATH=.:src venv/bin/python -m scripts.runtime.autoregressive deploy --help
```

`stage --plan` selects `layer-layer`, `decoder-layer-separate-encode-attention`
or `decoder-layer-fused-encode-attention`; supply both row-shape decoder
directories for an integrated plan. `deploy --resume` skips SHA-matching files
and refuses changed files. A fresh deployment may use `--reuse-stage-dir`
to share identical library/static content from an existing device stage using
symlinks. Context binaries and token IDs are always copied: native context mmap
uses `O_NOFOLLOW`, and this Android device refuses hardlinks. No logs/results
are shared, and deployment refuses to overwrite changed files. Do not remove
the source stage while symlink dependents remain; this is a disk-space optimization, not
sharing of live QNN contexts between processes. No automatic old-artifact deletion.

```bash
PYTHONPATH=.:src venv/bin/python -m scripts.validation.decode_benchmark \
  --stage-dir /mnt/d/path/to/stage-fused \
  --results-dir /mnt/d/path/to/new-result \
  --generated-tokens 128 --warmup-runs 1 --warmup-generated-tokens 3 \
  --measurement-runs 1 -- \
  --graph-residency retained --graph-retain-count 4 \
  --graph-retain-contexts 7 --graph-retain-phase decode \
  --mem-registration batched
```

These are **explicit experimental settings**, not changed defaults:

| Option | Baseline/default | Opt-in behavior |
|---|---|---|
| `--graph-residency` | `switching` | `retained` requests a bounded ordered graph set using QNN GRAPH_RETENTION_ORDER. |
| `--graph-retain-count` | Used only with `retained` | Graphs per eligible context. Integrated 1.7B has 4 decoder graphs/context; Layer-Layer has 28 projection graphs/context. |
| `--graph-retain-contexts` | Used only with `retained` | Eligible contexts per runtime owner, not a global byte budget. Integrated decoder coverage is 7 contexts for 1.7B, versus 9 for 4B; its LM head has a separate owner. Layer-Layer has 8/10 linear contexts including the LM head. |
| `--graph-retain-phase` | `decode` | `all` also selects prefill graphs, increasing memory pressure. |
| `--mem-registration` | `individual` | `batched` groups setup-time current-output registrations; it does not change their number, offsets or registered bytes. |
| `htp_adapter --prefill-kernel-mode` | `scalar` | `reuse` reuses RoPE sin/cos across heads and memoizes exact FP16-input SiLU values within a prefill invocation. |
| `htp_adapter --attention-reconstruction-mode` | `scalar` | `hvx` vectorizes TQ4 nibble/LUT, inverse WHT and sign/norm reconstruction, preserving butterfly order and intermediate FP32 rounding. Existing QK/PV HVX math is unchanged. |
| `htp_adapter --attention-row-block` | `4` | Experimental `8` increases bounded K/V reuse across prefill query rows. Values 1/4/8/16 are buildable; each nondefault needs numeric and device resource validation. |
| `htp_adapter --prefill-fast` | Off | Requires `--prefill-kernel-mode reuse`; uses an exact SiLU sentinel memo and combines prefill residual production with its ordered RMS sum. M=1 arithmetic is unchanged. |
| `--current-slot-registration` | `eager` | `rolling` retains one current-output slot per layer for integrated M=1 only. Past planes/workspace stay registered and prefill remains eager. Registration and deregistration occur inside token intervals. |

QNN may evict requested retained graphs under memory/VA pressure. Persistent
binary mapping is retained in both modes. The legacy log's
`memory_limit_hint_mb=512` name is misleading: on this SDK a nonzero hint
enables graph switching; it is **not an enforced 512 MiB budget**. No alternate
unbounded residency policy or silent fallback is substituted.

Full graph coverage is not a validated universal preset. On the new 1.7B
Layer-Layer companion, requesting 28 graphs across 8 decode contexts produced
weight-buffer mapping/allocation errors and graphExecute 5005 at the first
prefill gate projection. The same context binaries pass with switching and
match the Fused diagnostic logits/KV exactly. Keep this failed experiment
separate from the successful integrated Fused 4-graphs × 7-context result;
use a bounded, independently validated retention set for each execution plan.
The final-source Layer-Layer smoke passes with 4 retained graphs in 1 decode
context, prefill reuse and batched registration: three generated tokens, all
three logits and the complete KV allocation match its switching/scalar control.
The control also matches the Fused diagnostic. These are correctness checks,
not entries in the warmed performance table.

The new 1.7B Separate context is **diagnostic-only**, not an accepted speed or
quality baseline. Its optimized and switching/scalar runs have byte-identical
three-token logits/KV, but both differ from Layer-Layer/Fused (first differing
cache data: layer 0, K head 6; first final-logit max absolute difference 4.988).
Matching the three greedy tokens does not waive that failed cross-plan gate.
The timing runner rejects nondiagnostic 1.7B Separate runs. Existing 4B Separate
results remain untouched; this failure does not establish a 4B regression.

Prefill reuse preserves scalar evaluation/rounding order, uses a private
270,336-byte SiLU lookup workspace per active prefill invocation and keeps M=1
scalar. It is not a quantization approximation. Build a separate unprofiled
DDR package and pass `decode_benchmark --runtime-package-dir`; the original
stage and context binaries stay unchanged. Both the QNN SDK skel and custom
package skel must be visible at the overlay process's cwd. Unrelated package
source/define changes are rejected. Gate each math/package change using
`--generated-tokens 3 --warmup-runs 0 --diagnostic-logits --reference RESULT`:
all selected logits and the complete KV snapshot must be byte-identical.
Add `--profile` only for a separate diagnostic; it cannot enter the timing table.

The subsequent kernel/rolling experiment is **1.7B-only** at the user's request;
do not apply its performance or quality conclusions to 4B. Context grouping
remains four decoder graphs per context, with seven decode contexts retained.
No model/context regeneration, KV layout change, input mutation, full-cache
reconstruction, host staging, or CPU fallback is introduced.

Build an op-package overlay without rebuilding model libraries or contexts:

```bash
PYTHONPATH=.:src venv/bin/python -m scripts.runtime.htp_adapter build-adapter \
  --plan /path/to/stage-fused/full_model.plan --output-dir /path/to/new-package \
  --package-only --prefill-kernel-mode reuse --prefill-fast \
  --attention-reconstruction-mode hvx --attention-row-block 8
```

Packages containing the new attention source, including its disabled scalar
control, need explicit `decode_benchmark --runtime-kernel-scope packed-reconstruction`.
First run a three-output `--diagnostic-logits --warmup-runs 0 --reference EXISTING_DIAGNOSTIC`.
For timed runs, pass `--kernel-parity-result THAT_DIAGNOSTIC`; the gate verifies
native logs, complete tokens/logits/KV hashes, the original numeric reference,
stage/package/runner identities and matching effective runtime policies.
It does not accept eager parity as evidence for rolling execution. Source or
compile-definition changes outside these named kernel files remain rejected.
The row-block option does not reconstruct the full KV cache. For 128 prefill
rows and eight KV heads, block 4 performs 33,792 individual K/V vector
reconstructions, while block 8 performs 17,408 (two vectors per token pair).
This is an analytic reconstruction-count reduction, not a claimed
48.5% latency gain; per-query QK/softmax/PV work remains. Each output observes
the same causal token order. Worst-case scalar row state (64 GQA groups) rises
from 5 KiB to 10 KiB per slice, plus decoded vectors and other stack data.
The V81 compiler reports TQ4 raw-function stack frames of 8,320 / 13,440 /
23,680 bytes for blocks 4 / 8 / 16, excluding caller/QHPI frames. Block 16
is not device-validated; the bounded block-8 experiment does not establish
that every supported shape or larger block is safe on the DSP worker stack.

**Rolling registration reduces live handles, not total registration work.**
For the 1.7B 128-output schedule, eager prepares 114,996 integrated handles;
rolling prepares 2,100, including 896 rolling current-slot handles. With a
three-output warmup followed by 128 measured outputs, slot changes and the
warmup reset result in 116,788 cumulative registrations, 114,688 of them during
invocations. A peak/live count is not a cumulative count. Batched mode groups
both registration and release of the 32 per-layer current-slot handles.
Registration/release failures occur before the next graph execution, and
same-position retry plus backward position resets preserve the logical commit
contract. Eager keeps its original zero-invocation-registration guarantee.

The SDK binds shared-buffer offsets at registration, not per graph execution;
Qnn_TensorV2_t has no mutable memhandle offset. `APP_READWRITE` context tensors
do not establish legal partial-output/in-place state semantics within this
graph. Rolling therefore deliberately preserves the existing current-slot
outputs instead of assuming unsupported whole-plane input/output aliasing.

The [1.7B kernel/registration measurement](../benchmarks/qwen3-1.7b-kernel-optimization-20260911.md)
keeps all context binaries and the four-graph grouping unchanged. Under the
same original thermal launch thresholds, the scalar reconstruction control
measures TTFT 22.514 s / TPOT 1.145 s, HVX alone 17.751 / 0.745 s, and
HVX + prefill FAST + row8 with eager registration 17.349 / 0.730 s. The small
extra prefill difference is not statistically established by one observation.
Using that same FAST + row8 package with `--current-slot-registration rolling`
cuts setup from 67.458 to 4.405 s, but increases TPOT to 0.821 s (TTFT 15.506 s).
Choose eager for sustained generation, or rolling when the reduced initial
setup matters more; this experiment does not justify claiming both are faster
in every latency metric. All four three-output logits/KV gates and 128-output
token/final-KV comparisons pass byte-exact. No new PPL or 4B result is implied.

The measured workload is 128 prompt tokens, then 128 selected outputs: the
first output comes from prefill and the remaining 127 require actual greedy
M=1 feedback. EOS is deliberately ignored to keep work equal. Warmup executes
prefill and two M=1 steps in the same process; KV is reset without context
reprepare before measurement. TTFT starts at ready prompt IDs and ends after
first-token selection; setup/tokenization/file output are outside it. TPOT
uses actual consecutive selected-token timestamps, not chunk128 time divided
by 128. Mean/p50/p95 and decode token/s are reported.

The original cooling gates above are unchanged. CPU time, process storage
reads (not DRAM traffic), page faults, graph wall/calls, sampled phase RSS,
named copy boundaries and setup registration counters remain separately
scoped. Diagnostic logit copies/hash scans/file writes are disabled in timing
runs. `AR_RESOURCES` covers **warmup plus measurement**, while per-token counters
allow measured-only aggregation. PPL is `null`: WikiText teacher forcing needs
its own quality regression. No energy claim follows from these counters.

`scripts/validation/decode_report.py --case LABEL=RESULT ... --output-json NEW
--output-markdown NEW` re-parses hash-bound evidence, rejects profiled/nonwarmed
data, checks identical workloads, launch thresholds, generated tokens and full
KV hashes, and renders setup/TTFT/TPOT/memory/CPU/IO tables. Compare observations
as single measurements, not statistically established rankings.

### Decoder bottleneck diagnostics

Keep ordinary speed runs separate from profiling. `decode_benchmark --profile`
now accepts the normal warmed 128-output workload without dumping logits. It
requires `--reference` to a matching **unprofiled** result and a hash-bound
`--kernel-parity-result` from the separate three-output logits/KV gate. The
profiled result is always `timing_eligible=false`; all generated tokens and the
entire final KV must match the reference. The harness joins every QNN graph
invocation, including warmup, to the native token/layer schedule and verifies
that per-token integrated graph timers sum exactly.

Use `scripts.validation.decoder_bottleneck_report` with `--baseline DIR`,
`--profile DIR`, and fresh `--output-json` / `--output-markdown` paths. Optional
`--diagnostic-baseline DIR --diagnostic-profile DIR` binds the full-logits gate.
The analyzer reparses hash-verified raw files instead of trusting an edited
summary. It separates projection, MLP (including SiLU/multiply), fused
encode/attention, other norm/RoPE/residual work, conversion/layout/I/O, and
unclassified nodes. Per-node cycles are **work shares, not latency shares**.
QNN RPC/accelerator/resource events can overlap and are reported separately;
unreported dispatch, copy, DRAM or eviction costs are not assigned a zero or
estimated by subtracting host and DSP timers. LM head and final norm retain
their existing host timers; detailed QNN coverage is the 28 decoder graphs.

For finer fused-kernel attribution, build a **separate package** using
`scripts.runtime.htp_adapter build-adapter --package-only --kernel-diagnostic`,
keeping the measured baseline's `--prefill-kernel-mode`,
`--attention-reconstruction-mode`, `--attention-row-block` and FAST option.
Deploy it only with `decode_benchmark --profile --runtime-kernel-scope
kernel-diagnostic`; pass the same immutable stage and original base-package
receipt. This default-off side channel preserves tensor signatures, QHPI
threading, arithmetic, context binaries, and CURRENT_PACKED ownership. Do not
use the older package builder's `--profile`: that mode changes the output ABI.
The current internal-stage parser is deliberately limited to Qwen3-1.7B,
QH16/KVH8/D128, prefill128 + M=1, and row block4. It does not silently accept
other geometry or reconstruct missing counters. The harness enables
`TQ_KERNEL_DIAGNOSTIC_LOG=1` only for this package and requires complete timer
records before accepting the result. Integrated decoder graphs borrow the
append adapter's shared backend, whose normal ERROR-level callback discards
messages. This opt-in selects a non-truncating stderr callback on that actual
backend. Enabling a logger only on the separate linear runtime is insufficient.
Normal runs retain the existing no-op callback, and the diagnostic callback
requires `TQ_DECODER_LAYER_PROFILE=detailed`.

Diagnostic `TQ_KERNEL_DIAG` records use the SDK's global 19.2 MHz qtimer and
contain per-slice encode, K reconstruction, QK, softmax, V reconstruction, PV,
and normalization counters. Their FastRPC/FARF transport is independent of
QNN's log callback. The harness places an empty `turboquant_full_model.farf`
only in the fresh overlay root, and collects marker-filtered Android logcat
into a separate `kernel.log`; `profile.log` remains the original QNN stderr.
It does not clear logcat or store unrelated application logs. Format v2 uses
six short fragments per slice to accommodate relay buffer limits. Missing,
duplicate, malformed or truncated fragments are rejected, not interpolated.
Capture starts from a queried device timestamp (not the host clock), and its
bounded shutdown, record count and raw-file hash are bound in
`kernel_log_collection.json`. Only this diagnostic mode uses the SDK's
semicolon-separated `ADSP_LIBRARY_PATH`, with unchanged directory order, to
enable FARF discovery. The environment deviation is explicit in settings;
ordinary runs keep their existing environment.
Asynchronous record delivery is not execution order. The parser reconstructs
complete records, validates slice groups and the AR/QNN schedule;
the operation span is `max(end) - min(start)`, not summed slice durations.
Stage sums describe aggregate slice elapsed work and must not be added to
host graph time or interpreted as disjoint whole-operation latency. Empty
timer-pair calibration is reported, never automatically subtracted. Both
logging and timer reads can perturb execution: this package is diagnostic
only and must pass its own numerical gate before a full profile run.

Hardware status (2026-09-11): the warmed QNN-detailed 128-output profile and
ordinary control completed with matching tokens/KV, and their separate
three-output logits gate passed. The finer kernel side channel is still
**experimental and hardware-blocked**: rawlog attempts produced no records;
the FARF-v2 pilot also produced no records and stopped on context-from-binary
error 5005, with preceding weight-buffer mapping/allocation errors 8003/1002.
Neither missing records nor successful partial node execution is a passed
internal-timing gate. The resource failure and missing transport have not been
shown to share a root cause. No full 128-output kernel-timer run was accepted.
See the [measured report](../benchmarks/qwen3-1.7b-decoder-bottleneck-20260911.md)
for the completed QNN attribution and explicitly unresolved fields.

For the separate 4B quality gate, `scripts/validation/runtime_quality_regression.py`
reuses the immutable chunk128 Fused stage through a new isolated root. It verifies
all original host/device bytes before and after execution, binds the new runner
and runtime package, checks existing backend/commit validators, compares all
eight logits and the full KV snapshot with the retained reference, and runs the
same canonical FP32 chunk scorer. This gate does not replace its own outcome with
the historical PPL. It requires enough free device storage for the outputs and
never deletes previous stages automatically. See `--help` for explicit source,
reference and original/runtime package paths.
The reference uses **active=1024**, although the immutable plan says 4096. The
harness checks this reference capacity explicitly before deployment and uses it
for both native execution and output validation. An initial harness attempt
incorrectly selected plan capacity and failed during adapter preparation;
it produced no quality result and is not part of the accepted evidence.
