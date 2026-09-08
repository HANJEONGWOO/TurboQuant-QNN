# One QNN graph per decoder layer

`--decoder-execution-plan decoder-layer` composes the complete repeated decoder
layer into one QNN graph. The graph contains multiple existing custom ops and
native FullyConnected ops; it is not a single custom op.

```text
RMSNorm -> Q/K/V Projection -> Q/K HeadNorm + RoPE
        -> TurboQuant Encode-and-Append + Packed Attention
        -> O Projection -> Residual -> RMSNorm
        -> Gate/Up Projection -> SiLU * Up -> Down Projection -> Residual
```

The minimal supported configuration is an all-FP16 linear artifact, TQ4-LM-WHT
KV, CURRENT_PACKED, batch 1, head dimension 128, and the chunk128 profile.
Qwen3-4B is the measurement model. Existing `layer-layer` and `layer-fused`
execution remain available; `encode-attention` is an alias for `layer-fused`.
The `auto` default is unchanged.

Four consecutive layer graphs share one context binary (36 graphs / 9 decoder
contexts for 4B). This is context packaging, not fusion across layers. QNN's
nonzero memory-limit hint enables graph switching; its numeric value is not a
hard memory cap. One context per complete layer exhausted available device
memory during prepare, so that packaging is rejected by the production receipt.

## Numerical and memory contract

The builder reads SHA-verified BF16 source matrices, converts them to IEEE
FP16, and supplies them directly as native QNN FullyConnected static tensors.
It does not use the previous failed FP16-DLC integration path or run activation
calibration. RMSNorm, Q/K HeadNorm, RoPE, residual, casts, and SiLU/Multiply
reuse the existing decoder custom ops. Constants remain FP32 and hidden state
remains FP32; graph fusion introduces no extra precision conversion.

Each graph covers all Query/KV heads. Four read-only past-KV inputs bind to
the selected layer's planes in the application-owned rpcmem allocation.
The Encode-and-Append/Attention op completely writes only the current chunk's
K/V/norm outputs, separately bound to each head's destination slots. Attention
reads prior tokens from the inputs and current tokens from these new outputs.
There is still only one graph execution per layer, not per head. This split-IO
contract leaves CURRENT_PACKED layout and logical commit metadata unchanged.
All output-slot handles for the eight chunk128 positions are registered during
prepare; execution selects existing handles and performs no host staging copy.
For 4B this is 260 layer-specific registrations plus six shared bindings per
context (9,414 total), checked independently by the native runner and log
verifier. Identical IO regions are registered once per context; QNN rejects
duplicate registration there. These are setup costs, not per-step calls.
This bounded implementation does not yet provide single-token decode support.
Hidden state alternates between two persistent workspace regions across layers.
Only position and sequence length are host-written graph controls. The original
decoder projection contexts are not loaded in this plan; final RMSNorm and the
separate LM-head context still run after the last integrated layer.

Query and attention context remain exposed outputs bound to the existing
workspace so that the strict CPU attention shadow can verify each invocation.
This shadow checks attention, not Projection/MLP correctness: those require
independent intermediate/hidden/logit comparisons. A nonzero-position probe
also checks committed bytes, untouched tails, other layers, and retry parity.
An output-only whole-plane prototype failed this test: first-chunk hidden
values matched, but QNN reused temporary output storage and overwrote old/tail
bytes. A whole-allocation destructive-input prototype could not finalize
because QNN requested more TCM than available. Neither prototype is accepted
by the runtime's split-IO receipt gate. Adapter copy counters do not measure
unobserved internal QNN DMA or layout transformations.

## Reproduction

Use an existing verified FP16 chunk128 artifact and a stage generated from that
artifact. The paths below are examples for the current S26 setup. Keep build
and result directories separate from the source artifact. Windows `adb.exe`
requires staged and pulled files under `/mnt/<drive>/`.

```bash
export QNN_SDK_ROOT=/home/hjw/qairt/2.48.0.260626
export HEXAGON_SDK_ROOT=/home/hjw/Hexagon_SDK/6.6.0.0
export ANDROID_NDK_ROOT=/home/hjw/android-ndk-r26c
TQ_ARTIFACT="$PWD/.phase2_full_model/qwen3-4b-all-fp16-chunk128-v81"
TQ_BASE_STAGE=/mnt/d/TurboQuant-QNN/stages/decoder-layer-minimal-sharded-final-20260907
TQ_WORK=/mnt/d/TurboQuant-QNN/stages/decoder-layer-experiment
TQ_ADAPTER="$TQ_WORK/adapter"
TQ_CONTEXTS="$TQ_WORK/contexts"
TQ_STAGE="$TQ_WORK/runtime"
TQ_RESULTS="$TQ_WORK/results"

venv/bin/python scripts/turboquant_adapter.py build-adapter \
  --plan "$TQ_BASE_STAGE/full_model.plan" \
  --output-dir "$TQ_ADAPTER" --kv-capacity active --build-x86 \
  --decoder-attention-memory ddr
```

`--build-x86` builds the offline package from the same sources as the ARM
provider and V81 skel. Normal adapter builds need not enable it.

`--decoder-attention-memory ddr` is the package-builder default. It explicitly
keeps the state-safe fused attention tensors Flat/DDR, using both the kernel
signature and QNN's prepare-side tensor properties. A signature alone does not
prevent QNN's placement pass from inserting incompatible TCM conversions.
The properties are registered on both x86 offline preparation and Android
preparation; runtime-only V81 code does not call the prepare API. Use `auto`
to rebuild the original DDR/TCM automatic-placement ablation in a separate
directory. This is a **build-time** choice: regenerate decoder contexts and
stage the matching package together. Package receipts hash the injected
definitions and record the selected mode. Model weights, precision, KV format,
arithmetic and graph dispatch count are unchanged.

```bash
venv/bin/python scripts/runtime/decoder_layer.py \
  --artifact-dir "$TQ_ARTIFACT" --output-dir "$TQ_CONTEXTS" \
  --adapter-dir "$TQ_ADAPTER" --rows 128 --capacity 1024 --layers all

venv/bin/python scripts/turboquant_full_model.py stage \
  --artifact-dir "$TQ_ARTIFACT" --stage-dir "$TQ_STAGE" \
  --sdk-root "$QNN_SDK_ROOT" --ndk-root "$ANDROID_NDK_ROOT" \
  --kv-append-adapter-dir "$TQ_ADAPTER" \
  --attention-adapter-dir "$TQ_ADAPTER" \
  --decoder-layer-dir "$TQ_CONTEXTS"
```

The stage accepts only a completed schema-v2 receipt containing every layer in order,
matching source-manifest/model-source hashes, and matching context hashes and
sizes. It checks the four-layer shard mapping and hashes/copies each shared
binary once. It also checks the state layout and exact runtime op-package hashes.
A partial `--layers 0` build or `--debug-outputs` build cannot be staged
as a full-model production context set. Use separate directories for those
layer-0 diagnostic builds. Existing output directories require an intentional
`--force` rebuild.

Run each selected plan once with the same flags:

```bash
for TQ_PLAN in layer-layer encode-attention decoder-layer; do
  venv/bin/python scripts/turboquant_full_model.py run \
    --artifact-dir "$TQ_ARTIFACT" --stage-dir "$TQ_STAGE" \
    --results-dir "$TQ_RESULTS/$TQ_PLAN" \
    --adb /mnt/c/adb/adb.exe --resume-remote \
    --kv-mode tq4-lm-wht --kv-store rpcmem --kv-capacity active \
    --kv-append-backend htp --attention-backend htp --decoder-backend htp \
    --decoder-execution-plan "$TQ_PLAN"
done
```

This runs eight 128-token chunks (1024 input tokens / 1023 scored targets),
without profiling, intermediate dumps or CPU attention shadow. Score each
run from its own log, metrics and output directory. For example:

```bash
TQ_PLAN=decoder-layer
TQ_TAG=tq4-lm-wht.htp_attention.htp_decoder.plan_decoder_layer
venv/bin/python scripts/turboquant_ppl.py score-device \
  --phase5-artifact-dir "$TQ_ARTIFACT" \
  --logits-dir "$TQ_RESULTS/$TQ_PLAN/outputs_$TQ_TAG" \
  --output "$TQ_RESULTS/$TQ_PLAN/ppl.json" --policy tq4-lm-wht \
  --kv-append-backend htp --attention-backend htp --decoder-backend htp \
  --decoder-execution-plan "$TQ_PLAN" --kv-store rpcmem \
  --cpu-attention-algorithm two-pass --attention-shadow-reference two-pass \
  --runner-log "$TQ_RESULTS/$TQ_PLAN/device_run.chunk_ppl_128.$TQ_TAG.log" \
  --run-metrics "$TQ_RESULTS/$TQ_PLAN/device_phase5_metrics.chunk_ppl_128.$TQ_TAG.json"
```

For a separate one-chunk correctness canary, add `--chunk-limit 1` and use a
new results directory. That mode enables mandatory CPU attention shadow and
is not PPL-eligible. Do not mix its step time with the unshadowed full-eight
comparison above.

`--results-dir` redirects runner logs, metrics, pulled logits/intermediates, and
KV snapshots away from historical artifact evidence. Omitting it preserves the
older default locations. For independent layer-0 reference dumps, use a
separate baseline diagnostic run with `--dump-intermediates --chunk-limit 1`;
do not use that dump-enabled run as the timing reference.

The two-chunk diagnostic is `device/tq_decoder_layer_probe.cpp`. Build it with
the Android NDK, then place it beside the layer-0 context, QNN runtime libraries,
and the matching ARM/V81 op packages on the device:

```bash
"$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++" \
  -std=c++17 -O2 -static-libstdc++ -Wall -Wextra -Werror -Wconversion -Wshadow \
  -I"$QNN_SDK_ROOT/include/QNN" -Idevice \
  device/tq_decoder_layer_probe.cpp device/tq_decoder_layer_htp.cpp \
  -ldl -o "$TQ_WORK/tq_decoder_layer_probe"
```

Run from that device directory with `LD_LIBRARY_PATH=.:/vendor/lib64` and
`ADSP_LIBRARY_PATH=.`. Pass `--contexts . --hidden hidden_in.f32
--reference-hidden reference_hidden.f32 --arm ./libOpPkgExample_arm.so
--v81 ./libOpPkgExample_v81skel.so`. The two hidden files come from the
independent baseline layer-0 dump. Default geometry is Qwen3-4B, rows128,
capacity1024, with the canonical 36-layer cache layout. The probe deliberately
sentinels unused storage and checks positions0/128, committed-write rejection,
capacity rejection, and byte-identical replay of an uncommitted chunk.

## Correctness and timing

Layer-0 production and debug graphs have passed the independent hardware
comparison, including byte-identical layer output and nonzero outputs from all
seven FullyConnected operations. That local check alone does not establish
full-model correctness. The full-eight-chunk gate reported below additionally
compares all logits and the complete KV allocation against the independently
verified HTP baseline; it does not claim unmeasured per-layer hidden parity.

`PHASE5_DECODER_STEP` measures the full step across all decoder layers plus
final normalization/LM head. In chunk-canary mode it includes the mandatory
CPU attention shadow. `DECODER_LAYER_TIMING` and `DECODER_LAYER_SUMMARY` measure
the QNN calls for the integrated decoder layers, with scope
`full_decoder_layer`. This includes Projection and MLP, so it is not directly
comparable to the old pure Encode-and-Append + Attention graph-time column.
One 128-token chunk is a prefill measurement, not single-token decode TPOT.

The resident runner also emits `DECODER_QNN_TIMING` for every step, without
enabling the incompatible legacy `--performance` mode. Its scope is identical
for all plans: all repeated layer operations **plus final RMSNorm and LM head**.
The seven disjoint columns are Projection, MLP, LM head, glue, append,
attention, and integrated decoder layer. Fused Encode-Append-Attention is
counted only in attention; a full decoder-layer graph is counted only in
integrated. Zero columns in a fused plan mean "included in the fused column",
not "free". For 4B the total graph counts per chunk are 614 / 578 / 38 for
layer-layer / encode-attention / decoder-layer respectively.

These are host wall times immediately around synchronous `graphExecute` calls,
not DSP-only kernel times. They can include dispatch, waiting, graph switching,
and internal transfers. `DECODER_HOST_TIMING` separates same-step CPU shadow and
logits recovery/argmax from time outside QNN calls. Embedding/hidden loading,
initial context preparation and final logits file writes remain outside the
decoder-step timer. Intermediate dumps, when enabled, remain inside it.
The Python runner independently checks timing sums, call counts and identity;
old uninstrumented logs have no detailed timing result.

### Baseline validity

The September 8 optimization audit found that the previous all-head append
model exposed complete KV planes as output-only tensors, while its kernel
wrote only the current chunk. QNN can materialize these outputs in temporary
storage, so later appends overwrote previously committed tokens. The first
chunk alone was byte-identical and did not reveal this defect. A fresh original
`layer-layer` 1024-token run produced PPL 42606.645494166616 rather than the
historically verified 11.001205053580117; it is diagnostic failure evidence,
not a valid performance/correctness baseline.

Both standalone layer append and fused Encode-Append-Attention now use fully
written current-slot outputs. Fused attention also receives the four past
planes as read-only inputs, as the integrated decoder graph already did.
All actual `(rows, position)` slots are registered before execution. Unprepared
positions fail closed; the runtime neither copies a whole cache nor registers
output handles in the decoder loop. FP16 uses 16 current-head outputs and TQ4
uses 32 (plus context for fused attention). One graph/one op is retained.
New model libraries and op packages must be deployed together; the retired
whole-plane fused model ABI is rejected. Historical receipts and logs are
preserved. The new multi-chunk validation receipt is
[`qwen3-4b-decoder-layer-optimization.json`](../benchmarks/qwen3-4b-decoder-layer-optimization.json).
Current tokens are still quantized before attention: the repair changes output
ownership, not CURRENT_PACKED semantics or quantization arithmetic.

### Opt-in QNN diagnostics

Set `TQ_DECODER_LAYER_PROFILE=basic` or `detailed` **in the Android process
environment** of the probe or runner. No environment variable means the normal
unprofiled path; empty or unknown values fail rather than silently disabling
profiling. The existing context binaries and op package can be reused.

Each integrated graph emits a wall-time marker, a JSON event tree retaining QNN
units/parent relationships, and a completion marker. Context-create and event
collection times are separate. Profile creation, collection and destruction
are outside the graph wall timer, but profiling itself can perturb execution:
use these runs for diagnosis, not the final speed table. Retry executions can
reuse both position and event IDs; they are separate invocation records.

```bash
venv/bin/python scripts/validation/decoder_layer_profile.py \
  --runner-log "$TQ_WORK/profile.log" --output "$TQ_WORK/profile.json"
```

The report preserves raw events and separates alternate inclusive profiling
trees. Leaf operation work cycles may overlap and are not elapsed critical-path
time. Missing per-op events are reported as unavailable, not estimated.

## September 8 hardware results

All three plans used the same verified final stage on S26 Ultra / SM8850,
Qwen3-4B, all-FP16 linear weights/activations, TQ4-LM-WHT KV, CURRENT_PACKED,
rpcmem capacity 1024, batch 1 and eight teacher-forced chunks of 128 tokens.
Each plan was measured once, with no profiling, CPU shadow or intermediate
dumps. The following sums include all 36 layers and final RMSNorm/LM head in
each of the eight steps; preparation and file transfers are excluded.

| Execution plan | Decoder-step sum (s) | All QNN graphExecute wall (s) | QNN calls | Step reduction vs Layer-Layer |
| --- | ---: | ---: | ---: | ---: |
| `layer-layer` | 1015.280 | 1013.593 | 4912 | — |
| `encode-attention` | 1005.588 | 1003.846 | 4624 | 0.95% |
| `decoder-layer` | 942.039 | 941.457 | 304 | 7.21% |

Decoder-Layer reduced the same-scope QNN wall sum by 7.12% versus Layer-Layer,
and the decoder-step sum by 6.32% versus Encode-Attention. Fewer calls do not
imply a proportional latency reduction: the fused graphs still perform the
attention, projection and MLP work. The approximately 1% EA difference is a
single-run observation, not a statistically established effect.

The disjoint graph-time breakdown is retained in the receipt:

| Plan | Projection (s) | MLP (s) | Glue (s) | Encode-Append (s) | Attention (s) | Integrated layer (s) | LM head (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Layer-Layer | 57.077 | 86.389 | 275.783 | 9.725 | 583.924 | — | 0.695 |
| Encode-Attention | 57.855 | 86.064 | 276.093 | included | 583.104 (fused) | — | 0.729 |
| Decoder-Layer | included | included | 0.302 (final norm only) | included | included | 940.462 | 0.693 |

Every plan reproduced PPL **11.001205053580117** and summed NLL
**2453.1589279174805** over 1023 targets. All eight logits files and the entire
38,930,944-byte KV allocation were byte-identical to the historical HTP
golden, including argmax and sequence metadata. No numeric threshold was
relaxed. The independent scorer, log/counter parsers and direct byte comparisons
all passed. The source Phase-2 manifest and historical evidence were not edited.

Layer-Layer initially completed on-device but its new `DECODER_HOST_TIMING`
marker was incorrectly rejected by the old broad `HOST_` fallback detector.
The detector now exempts only that exact line-start token and still rejects
fallback text in its payload. Its retained original log and genuinely pulled
outputs were reprocessed through the canonical validators; there was no second
native execution or output alteration. The receipt binds this recovery audit
and the unchanged original log SHA/PID.

### Matched historical one-chunk Decoder-Layer comparison

The previous successful minimal implementation measured one 128-token chunk
with mandatory CPU attention shadow. A separate new run used the same workload,
all 36 shadow calls, no dumps/profiling, four graphs/context and nine contexts.
Weights, tokens, the full logits file and the whole KV allocation matched.

| Decoder-Layer version | Decoder step including CPU shadow (s) | 36 integrated graphExecute calls (s) |
| --- | ---: | ---: |
| Historical minimal implementation | 96.385 | 77.500 |
| DDR/tensor-property optimization | 70.099 | 49.728 |
| Observed reduction | 27.27% | 35.84% |

The integrated column excludes final normalization, LM head and CPU shadow;
it is not the 38-call all-QNN total. The new CPU shadow took 20.173s and matched
the old error/coverage gates exactly. This is a historical single-run comparison,
not a same-session repeated experiment or a full 1024-token before/after speedup.
An unused standalone adapter's setup registration count changed 158→157; the
integrated adapter retained 9414 persistent registrations and zero invocation
registrations. No CPU-shadow duration was retrospectively estimated for the old run.

### Regression coverage and limits

- CPU-decoder canary: logits and complete KV matched its own historical CPU
  reference byte-for-byte, with 36 successful attention shadows. This does not
  assert CPU-versus-HTP decoder parity; that historical comparison is separate.
- Final-package layer-append probes: FP16 and TQ4, rows 1/16/128, two chunks and
  two layers each; four whole-allocation byte comparisons per case passed,
  with zero transient registrations and rejection of unprepared positions.
- Layer-0 placement diagnostics retained byte-identical first hidden output,
  untouched committed/tail/metadata bytes and byte-identical retry. Slice-count
  controls observed six slices in both memory variants in that diagnostic scope;
  they do not isolate every scheduling/cache/clock effect.
- Host suite: 707 passed, 8 skipped, 69 subtests. Android production builds and
  diagnostic probes passed their strict warning flags. No commit or tag was made.

The runtime default remains unchanged; the three plans remain selectable by
flag. DDR placement is the adapter-builder default, with `auto` available as
an explicit rebuild-time ablation. Integrated single-token decode, other
integrated model/dtype profiles, energy, and complete device/HTP memory usage
were not measured. Process RSS alone is not total accelerator memory.
