# Phase 3 — HTP custom-op KV append

Goal: move KV **append/packing** off the CPU and onto the S26 HTP as a custom
op-package, while keeping decode attention on the CPU, so that projection/MLP,
KV append, and attention all share **one application-owned KV allocation** with
no extra copies.

Target execution split:

| Stage | Backend |
|---|---|
| projection / MLP | existing S26 HTP graph |
| KV append / packing | **new** S26 HTP custom op (`tq_kv_append_htp`) — Phase 3B |
| decode attention | existing CPU Native C++ (`tq_decode_attention_cpu`) |
| KV cache | application-owned single shared allocation |

Intended per-step flow: `tq_kv_append_htp` → completion fence → CPU
`tq_decode_attention_cpu` → success → application commits position /
sequence_length / generation. Moving attention onto HTP is **Phase 4**, out of
scope here.

Baseline: Qwen3-1.7B, profile `all_w16a16_per_row_v1`, SM8850 / Hexagon V81,
QAIRT 2.48.0.260626, Hexagon SDK 6.6.0.0 (tools 19.0.07), NDK r26c. Phase-2 S26
teacher-forced PPL baselines this must not regress: fp16 = 10.6969,
tq4-lm-wht = 18.4571 (`benchmarks/qwen3-1.7b-s26-w16a16-ppl.json`).

---

## Status

| Work unit | Status | Evidence |
|---|---|---|
| **3A-execute** — custom op-package executes on V81 HTP, no fallback | **PASS (hardware)** | exact relu output; DSP `qhpi_registry` kernel match; 2 negative controls fail |
| **3A-probe** — HTP op writes app-owned shared allocation, CPU zero-copy readback | **PASS (hardware)** | `tq_htp_shared_probe`: passes 6/6, guards intact, copies 0 |
| **3B conversion primitive** — HTP fp16 conversion (built-in Cast) == CPU `float_to_half` | **PASS (hardware)** | Cast fp32→fp16: in-range byte-exact 7669/7669 (ties/denormals/negatives). Scope: the Cast primitive, **not** the custom-op store path |
| **3B full** — `tq_kv_append_htp` FP16 op (clamp+convert kernel, KV-slot write) + full-buffer parity | not built | — |
| **3C** — tq4-lm-wht append parity | not started | — |
| **3D** — `phase2_full_model` integration, `--kv-append-backend cpu\|htp`, fail-closed completion-fence verifier, gates | not started | — |

The two 3A gates were the genuine unknowns: **can a custom op-package load and
execute on a production S26 CDSP at all, and can an HTP op write into
application-managed KV memory that the CPU then reads without a copy?** Both are
now answered **yes** on real hardware. 3B–3D are implementation work on top of a
de-risked foundation; they are **not** yet done, and Phase 3 as a whole is
therefore **substantially in progress, not complete.**

Full machine-readable receipt (SHA256s, toolchain versions, exact commands):
`benchmarks/phase3_htp_feasibility_receipt.json`.
Reproduce: `scripts/phase3_htp_canary.sh all`.

---

## 3A-execute — custom op on the V81 HTP

Harness: `qnn-net-run` with a one-node graph
(`device/tq_htp_canary_model.cpp`, package `examples.OpPackage`, op `Relu`) and
the op-package registered as ARM prepare `:CPU` + V81 skel `:HTP`.

- **Positive**: input `[-2,-1,-0.5,0,0.5,1,2,3]` → output
  `[0,0,0,0,0.5,1,2,3]` = exact `relu`. DSP log:
  `qhpi_registry.cc:360 Matched kernel 'examples.OpPackage::reluImplFp16<Flat4<Float16>>', creating PluginOp!`
  → `Graph canary_graph execution finished with result 0`.
- **Negative-1** (no `--op_packages`): `EXIT=14`,
  `MODEL_GRAPH_OP_VALIDATION_ERROR` — the op cannot even validate without the
  package.
- **Negative-2** (ARM `:CPU` only, no V81 `:HTP`): `EXIT=17`, `Graph Execution
  failure`, no output — execution **requires** the V81 HTP skel. There is no
  silent CPU fallback.

The `:CPU` ARM entry is the op-package **prepare/validation** registration used
during graph build, not a CPU execution path; Negative-2 proves execution comes
only from the V81 HTP skel.

### Root causes fixed to get here

1. **Wrong op-package interface.** The classic macro-based example built a skel
   with no `qhpi_init`; the V81 HTP framework rejected it with DSP
   `Undefined symbol "qhpi_init"`. QAIRT 2.48 on V81 uses the **QHPI** interface
   (`examples/QNN/OpPackage/HTP/QHPI`, exports `qhpi_init`, imports
   `qhpi_register_ops_v1` from the device base skel). Rebuilding from the QHPI
   sources fixed the load.
2. **Absolute skel path mangling.** Passing the V81 skel by absolute path in
   `--op_packages` made the DSP loader concatenate `ADSP_LIBRARY_PATH` with the
   absolute path (`.../dsp/cdsp//data/local/.../skel.so`, not found) → SSR /
   "Failed to connect to the skel". Referencing the V81 skel **by basename**
   lets the DSP resolve it on its own search path (same as the base skel).
3. **SDK/tool version pins.** Stock Makefile pins (SDK 6.4.0 / tools 19.0.04)
   mismatched the installed 6.6.0.0 / 19.0.07. Overriding
   `HEXAGON_SDK_ROOT_V*` and `HEXAGON_TOOLS_VERSION_*` on the make command line
   builds a V81 skel cleanly — **no SDK downgrade needed.**

---

## 3A-probe — HTP writes app-managed shared memory, CPU reads it back

`device/tq_htp_shared_probe.cpp` composes the canary graph, then backs its I/O
tensors with **application-owned rpcmem allocations** registered as ION
memhandles, and uses the HTP op as a sentinel writer (`output = relu(input)`):

```
rpcmem_alloc -> rpcmem_to_fd -> Qnn_MemDescriptor{QNN_MEM_TYPE_ION, fd}
             -> QnnMem_register -> tensor.memType = MEMHANDLE
```

Per trial: poison the whole output allocation (`0xA5`), execute on HTP
(`QnnGraph_execute` is synchronous — its return **is** the completion barrier),
then the CPU reads back **directly from the same rpcmem pointer**.

Result — `passes=6/6, total_staging_copies=0` across `nonalias`,
`nonalias_offset_a/b` (allocation-size / address variation), `alias_inplace`
(input and output the same allocation), and repeated runs. Every trial:
`sentinel_ok=1` (HTP wrote the correct relu output into the app allocation),
`guard_ok=1` (**trailing** bytes past the tensor extent stayed `0xA5` — the
write did not overrun; a leading guard is not testable since the memhandle maps
from the allocation base), `copies=0` **by construction** (not a runtime-measured
counter: the CPU reads the same rpcmem pointer that backs the tensor memhandle,
so the HTP→CPU readback path contains no memcpy). The `*_offset_a/b` trials vary
the **allocation size** (address/layout), not a KV token-slot offset.

This proves the physical premise of HTP KV append: a custom HTP op can write
into an application-managed shared allocation that the CPU reads with no copy,
bounded and repeatable. **Not** proven here (deferred to 3B, because it lives
inside the append op itself): intra-allocation slot-offset addressing (token N →
offset `N*stride` within one persistent KV allocation).

---

## 3B — FP16 append: conversion primitive verified, full op remaining

The FP16 KV store is exactly `float_to_half(clamp(x, ±65504))` per head/token
(`tq_store_vector_cpu`, `TQ_KV_ENCODING_FLOAT16`) — no transform, no metadata.
The one non-trivial numeric step is the fp16 conversion. The built-in
`Cast(fp32→fp16)` op on the HTP over a 7672-value stress set (round-to-even
ties, fp16 denormals, negatives, near/over fp16-max) is **byte-identical to the
CPU `float_to_half` for all 7669 in-range values**
(`device/tq_htp_cast_fp16_model.cpp`, `scripts/phase3_fp16_rounding_parity.py`;
qnn-net-run widens the fp16 output to fp32 losslessly, so the compare runs in
fp32 space). The only divergence is `|x|>65504`, where raw Cast yields `±inf`
while the CPU clamps to `±65504` — so `TqKvAppendFp16` must apply the `±65504`
clamp **before** conversion to be byte-exact (head-normalized / RoPE'd K/V never
actually reach this range).

**Scope caveat:** this validates the fp16 rounding **primitive** (the built-in
Cast), not the `TqKvAppendFp16` custom-op store path. The custom op's own fp16
store must be re-verified byte-for-byte when it is built; this result makes that
likely but does not prove it.

**Remaining for full 3B:** author the `TqKvAppendFp16` QHPI op (clamp+convert
kernel), have it write each head's `head_dim` fp16 values into the KV-cache
memhandle at `packed_{k,v}_offset + layer*layer_stride + head*head_stride +
(position+row)*token_bytes`, and a harness that compares the whole packed buffer
byte-for-byte against `tq_kv_append_cpu`. The op-package build recipe (3A),
shared-memhandle KV mechanism (3A-probe), and fp16 rounding (above) are all
proven; what remains is assembling them into the op and its parity test.

## Contracts to preserve in 3B–3D (unchanged)

`TQ_CUSTOM_OP_API_VERSION=1`; ABI id `tq_custom_op_current_packed_v1`;
`CURRENT_PACKED` semantics; existing `TqKvAppendInvocation` struct/meaning;
packed K/V + metadata physical layout; nibble order; head/layer/token order;
application commit of position/sequence_length/generation; **CPU and HTP share
the same KV allocation** (no separate CPU/HTP cache, no full-cache copy, no
per-append HTP→CPU copy). `tq_kv_append_cpu` stays as the differential
reference. 3B adds `extern "C" uint32_t tq_kv_append_htp(const
TqKvAppendInvocation*)` and a `--kv-append-backend cpu|htp` switch;
HTP-mode failure must **fail closed**, never auto-fall back to CPU.
