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
TQ_BASE_STAGE=/mnt/d/TurboQuant-QNN/stages/decoder-layer-minimal-final-20260907
TQ_WORK=/mnt/d/TurboQuant-QNN/stages/decoder-layer-experiment
TQ_ADAPTER="$TQ_WORK/adapter"
TQ_CONTEXTS="$TQ_WORK/contexts"
TQ_STAGE="$TQ_WORK/runtime"
TQ_RESULTS="$TQ_WORK/results"

venv/bin/python scripts/turboquant_adapter.py build-adapter \
  --plan "$TQ_BASE_STAGE/full_model.plan" \
  --output-dir "$TQ_ADAPTER" --kv-capacity active --build-x86
```

`--build-x86` builds the offline package from the same sources as the ARM
provider and V81 skel. Normal adapter builds need not enable it.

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
    --decoder-execution-plan "$TQ_PLAN" --chunk-limit 1
done
```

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
seven FullyConnected operations. This does not establish full-model correctness.
The full-model gate must also compare logits/argmax, KV state, and per-layer
hidden outputs where needed, with thresholds fixed before measurement.

`PHASE5_DECODER_STEP` measures the full step across all decoder layers plus
final normalization/LM head. In chunk-canary mode it includes the mandatory
CPU attention shadow. `DECODER_LAYER_TIMING` and `DECODER_LAYER_SUMMARY` measure
the QNN calls for the integrated decoder layers, with scope
`full_decoder_layer`. This includes Projection and MLP, so it is not directly
comparable to the old pure Encode-and-Append + Attention graph-time column.
One 128-token chunk is a prefill measurement, not single-token decode TPOT.

TODO: record the full-model correctness verdict and matched one-run timing
table after device verification. No speedup or full-model PASS is claimed here.
