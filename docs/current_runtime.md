# Current TurboQuant QNN runtime

## Canonical scope

The current product path is the Qwen3-4B Phase-5 HTP-resident decoder. Phase
numbers describe the validation history; they are not independent runtime
versions. Phase 5 depends on the linear runtime introduced in Phase 2, KV
append introduced in Phase 3, and packed attention introduced in Phase 4.

New commands use these stable entry points:

```text
scripts/turboquant_full_model.py  export/build/context/stage/run
scripts/turboquant_adapter.py     unified HTP package/model build and profile
scripts/turboquant_ppl.py         WikiText PPL scoring
scripts/turboquant_compare.py     CPU-decoder versus HTP-resident comparison
```

The integrated native implementation is
`device/runtime/turboquant_full_model.cpp` and the staged binary is
`turboquant_full_model`. Old receipts retain their captured historical paths;
new stages and source fingerprints use only the canonical names.

## Runtime profiles

`htp-resident` is the canonical production/measurement profile:

```text
linear                HTP
KV append             HTP
packed attention      HTP
decoder glue          HTP
KV/hidden backing     rpcmem
KV capacity           active schedule
CPU fallback          forbidden
```

`cpu-decoder-reference` changes only decoder glue and hidden recurrence to the
CPU. Linear, KV append and packed attention remain HTP, so it is not a pure CPU
model. Tokenization, prompt/position control, embedding seed, final token
selection and evidence/PPL processing remain host responsibilities in both
profiles.

Backend-by-backend combinations remain available through explicit flags on the
canonical command. Earlier milestone harnesses live under
`experiments/history/`.

## Encode/attention dispatch ablation

`--decoder-execution-plan` selects the encode/attention graph boundaries. The
first four plans vary the two granularities independently; `layer-fused`
executes both operations inside one graph and one custom op per layer:

| plan | TurboQuant KV Encode-and-Append | packed Attention |
|---|---:|---:|
| `head-head` | 2 × KV-head graph executes/layer | Query-head graph executes/layer |
| `head-layer` | 2 × KV-head graph executes/layer | 1 all-head graph execute/layer |
| `layer-head` | 1 all-head op/graph execute/layer | Query-head graph executes/layer |
| `layer-layer` | 1 all-head op/graph execute/layer | 1 all-head graph execute/layer |
| `layer-fused` | joint fused TQ4 graph/op per layer | same joint fused graph/op |

All five cases are runtime-selectable without rebuilding the runner:

```text
--decoder-execution-plan auto
--decoder-execution-plan head-head
--decoder-execution-plan head-layer
--decoder-execution-plan layer-head
--decoder-execution-plan layer-layer
--decoder-execution-plan layer-fused
--decoder-execution-plan encode-attention
--decoder-execution-plan decoder-layer
```

`encode-attention` aliases `layer-fused`. The opt-in `decoder-layer` plan
requires prebuilt full-layer contexts and an FP16-linear/TQ4 chunk128 HTP
decoder run. Stage them with `stage --decoder-layer-dir DIR`; write new run
evidence outside the immutable artifact with `run --results-dir DIR`.
See [decoder-layer.md](decoder-layer.md) for its graph scope and reproduction.

`auto` is the default. It selects `layer-layer` for both FP16 and TQ4 whenever
append and attention both use HTP, and retains `head-layer` for CPU-backed or
mixed-backend compatibility runs. `layer-fused` remains an explicit TQ4-only
ablation; selecting it with FP16 or without both HTP backends fails closed.

“Attention head” always means a
Query head (32 for Qwen3-4B), while encode-and-append uses KV heads (8, with
separate K and V graphs). Layer-wise append is one all-head custom op that
encodes K and V and writes their complete CURRENT_PACKED layer planes directly.
`layer-fused` calls that encoder and direct-packed online-softmax attention
inside one QHPI kernel, without a dense KV materialization or an intermediate
graph dispatch. All five plans retain CURRENT_PACKED, the same
application-owned allocation, no CPU fallback, and the same logical commit
boundary. Each run emits `TQ_EXECUTION_PLAN` plus independently checked
per-backend execute counters, and non-default output names include the plan.
The current Qwen3-4B TQ4 S26 measurements and interpretation are recorded in
[`qwen3-4b-tq4-dispatch-ablation-report.md`](qwen3-4b-tq4-dispatch-ablation-report.md).

## Active source map

```text
device/runtime/turboquant_full_model.cpp  integrated runner implementation
device/tq_kv_append_htp.cpp               HTP CURRENT_PACKED append adapter
device/tq_decode_attention_htp.cpp        HTP packed-attention adapter
device/tq_decode_attention_fused_op.cpp   fused attention custom op
device/tq_kv_encode_append_allhead_op.cpp       one-op all-head encode/append kernel
device/tq_htp_kv_encode_append_allhead_model.cpp  one-node layer append graph
device/tq_encode_append_attention_fused_op.cpp    fused TQ4 encode/append/attention op
device/tq_htp_encode_append_attention_model.cpp  one-node fused layer graph
device/tq_decoder_resident_htp.cpp        resident decoder adapter/workspace
device/tq_decoder_resident_op.cpp         resident decoder custom ops
device/tq_htp_decoder_resident_model.cpp  decoder glue graph models
device/tq_decoder_resident_api.h          resident workspace ABI
device/tq_htp_decoder_layer_model.cpp     complete native FP16/TQ4 decoder-layer graph
device/tq_encode_append_attention_state_op.cpp  typed past/current-chunk KV op
device/tq_tq4_raw_kernels.h               shared TQ4 arithmetic entry points
device/tq_decoder_layer_htp.cpp           precompiled layer contexts and persistent bindings
device/tq_decoder_layer_api.h             integrated layer adapter API
device/turboquant_custom_op_api.h         KV/attention ABI
scripts/runtime/decoder_layer.py          offline full-layer context builder
```

The active Python implementation lives under `turboquant_qnn.runtime`.
Historical source paths remain readable in old receipts but are not importable
runtime aliases.

## Validation and history

CPU attention/decoder oracles, PPL scoring, fault injection and hardware
comparators live under `scripts/validation/`. Standalone feasibility probes and
earlier measurements are historical. The curated inventories are in:

- `scripts/README.md`
- `device/runtime/README.md`
- `experiments/history/README.md`
- `docs/history/README.md`

Current ownership is encoded by directory: `runtime`, `validation`, or
`experiments/history`.

## Change and verification policy

Runtime refactors must preserve both profiles and must run, at minimum:

1. Python/unit and strict native compilation checks.
2. One CPU-decoder-reference device smoke.
3. One HTP-resident device smoke with the same model, KV policy and backing.
4. Counter checks proving no fallback and no invocation-time registrations.

Published Phase receipts remain historical evidence for their captured source
hashes. A source reorganization creates a new source identity and must not
silently rewrite those receipts.
