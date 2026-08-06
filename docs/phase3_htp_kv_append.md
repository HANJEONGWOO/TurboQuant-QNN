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
`chunk_size=128` teacher-forced PPL baselines this must not regress:
fp16 = 10.7100, tq4-lm-wht = 22.9564
(`benchmarks/qwen3-1.7b-s26-w16a16-ppl.json`).

---

## Status

| Work unit | Status | Evidence |
|---|---|---|
| **3A-execute** — custom op-package executes on V81 HTP, no fallback | **PASS (hardware)** | exact relu output; DSP `qhpi_registry` kernel match; 2 negative controls fail |
| **3A-probe** — HTP op writes app-owned shared allocation, CPU zero-copy readback | **PASS (hardware)** | `tq_htp_shared_probe`: passes 6/6, guards intact, copies 0 |
| **3B conversion primitive** — HTP fp16 conversion (built-in Cast) == CPU `float_to_half` | **PASS (hardware)** | Cast fp32→fp16: in-range byte-exact 7669/7669 (ties/denormals/negatives) |
| **3B full op** — `TqKvAppendFp16` custom op + full-buffer parity vs **real** `tq_kv_append_cpu` | **PASS (hardware)** | `mismatches=0` over 524672 bytes; M=1 decode + M=16 prefill incl. capacity boundary; guards intact; NaN/Inf fail-closed; negative control + kernel match |
| **3C** — `TqKvAppendTq4` custom op + full-buffer parity (packed + FP16 norm) vs **real** `tq_kv_append_cpu` | **PASS (hardware)** | `mismatches=0`; M=1 decode + M=16 prefill; random/zero/impulse/outlier/boundary; guards; NaN/Inf; negative control + kernel match |
| **3D** — `phase2_full_model` integration, `--kv-append-backend cpu\|htp`, fail-closed completion-fence verifier, gates | not started | — |

The 3A gates answered the genuine unknowns — **can a custom op-package load and
execute on a production S26 CDSP, and can an HTP op write into
application-managed KV memory that the CPU then reads without a copy?** — both
**yes** on hardware. **3B and 3C are now complete**: the `TqKvAppendFp16` and
`TqKvAppendTq4` custom ops are full-buffer byte-exact vs the real
`tq_kv_append_cpu` (FP16, and the full tq4-lm-wht packed indices + FP16 norm
metadata), writing the correct strided KV slots in one shared allocation. **3D
remains** (integration + gates), so Phase 3 as a whole is **substantially in
progress, not complete.**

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
Cast), not the `TqKvAppendFp16` custom-op store path — which is proven next.

## 3B full op — `TqKvAppendFp16` + full-buffer byte parity

The custom op `examples.OpPackage::TqKvAppendFp16`
(`device/tq_kv_append_fp16_op.cpp`) is a dense fp32→fp16 kernel:
`out = Float16(clamp(in, ±65504))`. The one authoring subtlety: the fp16 store
must use raw access (`Flat4<Float16>::get_raw` + `Float16(v)` IEEE round-to-even),
**not** `operator()=`, which applies `round(v/stepsize)` and quantizes an
IEEE-fp16 tensor to integers (an early build did exactly this — every
non-integer channel was wrong; caught by the parity harness).

The reference is the **actual production kernel** `tq_kv_append_cpu`, linked in
from `device/phase2_full_model.cpp` built with `-DTQ_KV_APPEND_NO_MAIN
-DTQ_KV_APPEND_TEST_SUPPORT` (a guarded test factory builds the cache via the
production `MappedFp16KvCache` — no re-implemented reference, no drift). The
harness (`device/tq_htp_kv_append_probe.cpp`) appends the same K/V two ways —
`tq_kv_append_cpu(&invocation)` and the HTP op writing each head's slot **in
place** via a `QnnMemHtp` shared-buffer memhandle at
`slot = {k,v}_offset + layer*layer_stride + head*head_stride + token*token_bytes`
(`QnnMemHtp_Descriptor_t.sharedBufferConfig.offset`, `QNN_MEM_TYPE_CUSTOM`) — and
byte-compares the whole allocation.

Verified on S26 (`scripts/phase3_kv_append_fp16.sh all`, fail-closed — asserts
exit code, `mismatches=0`, `memcmp=0`, guard `corrupted=0`, and execute count;
logs preserved under the stage `evidence/`):

- **M=1 decode** graph (`[1,1,1,128]`): layer 0/1, pos 0/5/63.
- **M=16 prefill** graph (`[1,1,16,128]`, 16 contiguous tokens/head/execute): pos
  0 (tokens 0–15) at layer 0/1, and **capacity boundary** pos 48 (tokens 48–63).
- Every config: **`mismatches=0` over 524672 bytes**; test vectors include
  `±70000`/`90000` to exercise the `±65504` clamp.
- **Leading + trailing guard** (4096 B each, *outside* the KV buffer):
  `corrupted=0` — the HTP writes stay in bounds.
- **NaN/Inf fail-closed:** a non-finite input makes `tq_kv_append_cpu` return
  `TQ_STATUS_EXECUTION_ERROR` ("FP16 KV append received a non-finite value"); the
  HTP dispatch path applies the same finiteness pre-check and refuses to execute
  — **both fail closed, no commit / attention.**
- **Negative control:** `qnn-net-run` with ARM `:CPU` only (no V81 `:HTP`) →
  `EXIT=17 Graph Execution failure`, no output. **Kernel match:**
  `qhpi_registry.cc:360: Matched kernel 'examples.OpPackage::tqKvAppendFp16Impl',
  creating PluginOp!`.

**Staging-copy accounting:** there is **no KV-output staging, no full-cache copy,
and no HTP→CPU copy** — the CPU reads the KV slots straight from the rpcmem the
HTP op wrote. There **is** a small per-head **FP32 input copy** (gathering
`k_new`/`v_new` into the op's input rpcmem buffer); that is on the input path,
not the KV read path.

Not covered here (→ 3D): batched multi-slot execution (one `graphExecute` per
slot in the harness) and wiring the op into `phase2_full_model` with a persistent
KV memhandle and the `--kv-append-backend cpu|htp` switch.

## 3C — tq4-lm-wht append: `TqKvAppendTq4` + full-buffer byte parity

The tq4 store is the full TurboQuant path: per head-vector — non-finite check →
L2 norm → normalize → `signs_in` → **signed WHT** (butterfly then `×1/sqrt(D)`) →
`signs_out` → Lloyd-Max midpoint boundaries + `lower_bound` → 4-bit codes (even
channel → low nibble, odd → high nibble) → and the **FP16 norm** stored to the
separate metadata plane. Byte-exactness demands the HTP kernel reproduce the
CPU's exact FP32 arithmetic *order*; `device/tq_kv_append_tq4_op.cpp` does
(sequential norm sum, the same butterfly + `1/sqrtf(D)` scale, `v/norm*signs_in`
left-to-right, `lower_bound` = first boundary `≥ r[ch]`, `Float16(min(norm,
65504))`).

The op has 4 inputs (`values`, `signs_in`, `signs_out`, `codebook`) and 2
outputs (`packed` ufixed8, `norm` fp16); the harness
(`device/tq_htp_kv_append_tq4_probe.cpp`) writes the packed slot **and** the
FP16-norm slot in place via two `QnnMemHtp` offset memhandles, and compares the
whole allocation against the **real** `tq_kv_append_cpu` (encoding
`TQ_KV_ENCODING_TURBOQUANT4`, cache built by the production `MappedKvCache`
factory). Reproduce: `scripts/phase3_kv_append_tq4.sh all`.

Verified on S26 (fail-closed script, exit 0) — every config
`mismatches=0, memcmp=0` over the whole 135552-byte allocation (packed **and**
norm metadata), guards `corrupted=0`, **byte-exact on the first hardware run, no
tolerance**:

- **M=1 decode**: layer 1/pos 5 × {random, zero, impulse, outlier, boundary};
  random at layer 0/pos 0 and layer 1/pos 63.
- **M=16 prefill**: layer 1/pos 0 × {random, boundary, outlier}; random at layer
  0/pos 48 (capacity boundary).
- The **boundary** category is a *near*-boundary stress (it drives many `rotated`
  channels close to the Lloyd-Max midpoints); the **exact center tie** is covered
  by the **zero** input — with norm ≈ 0 every `rotated[ch]` is exactly `0.0f`,
  which lands on the codebook's central boundary (`≈ 0`) and exercises the
  `lower_bound` tie identically on CPU and HTP.
- **NaN/Inf fail-closed**: `tq_kv_append_cpu` returns `TQ_STATUS_EXECUTION_ERROR`
  ("TurboQuant KV append received a non-finite value") and the HTP dispatch
  refuses to execute — both fail closed, no commit/attention.
- **Negative control**: no V81 `:HTP` → `EXIT=17 Graph Execution failure`, no
  output. **Kernel match**: `Matched kernel
  'examples.OpPackage::tqKvAppendTq4Impl', creating PluginOp!`.

**Staging-copy accounting:** no KV-output staging, no full-cache copy, no
HTP→CPU copy. Per run `input_copies=22` (16 per-head FP32 `values` gathers + 6
one-time FP32 transform copies — `signs_in`/`signs_out`/`codebook` × K/V), all on
the input path. `input_copy_bytes` = **10,368 for M=1 decode** (16×512 values +
2,176 transform) and **133,248 for M=16 prefill** (16×8,192 values + 2,176
transform); the harness prints the exact count each run.

Not covered here (→ 3D): the deployed per-layer signs/codebook come from the
manifest (the harness uses deterministic valid test transforms), and integration
into `phase2_full_model` with a persistent KV memhandle + `--kv-append-backend`
+ completion-fence verifier + PPL gates.

## Contracts to preserve in 3B–3D (unchanged)

`TQ_CUSTOM_OP_API_VERSION=1`; ABI id `tq_custom_op_current_packed_v1`;
`CURRENT_PACKED` semantics; existing `TqKvAppendInvocation` struct/meaning;
packed K/V + metadata physical layout; nibble order; head/layer/token order;
application commit of position/sequence_length/generation; **CPU and HTP share
the same KV allocation** (no separate CPU/HTP cache, no full-cache copy, no
per-append HTP→CPU copy). `tq_kv_append_cpu` stays as the differential
reference. 3D must add `extern "C" uint32_t tq_kv_append_htp(const
TqKvAppendInvocation*)` and a `--kv-append-backend cpu|htp` switch;
HTP-mode failure must **fail closed**, never auto-fall back to CPU.
