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

## Active source map

```text
device/runtime/turboquant_full_model.cpp  integrated runner implementation
device/tq_kv_append_htp.cpp               HTP CURRENT_PACKED append adapter
device/tq_decode_attention_htp.cpp        HTP packed-attention adapter
device/tq_decode_attention_fused_op.cpp   fused attention custom op
device/tq_decoder_resident_htp.cpp        resident decoder adapter/workspace
device/tq_decoder_resident_op.cpp         resident decoder custom ops
device/tq_htp_decoder_resident_model.cpp  decoder glue graph models
device/tq_decoder_resident_api.h          resident workspace ABI
device/turboquant_custom_op_api.h         KV/attention ABI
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
