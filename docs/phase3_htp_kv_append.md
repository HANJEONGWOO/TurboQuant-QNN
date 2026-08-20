# Phase 3 — HTP custom-op KV append

Goal: move KV **append/packing** off the CPU and onto the S26 HTP as a custom
op-package, while keeping decode attention on the CPU, so that projection/MLP,
KV append, and attention all share **one application-owned KV allocation** with
no extra copies.

Target execution split:

| Stage | Backend |
|---|---|
| projection / MLP / LM head | existing S26 HTP graph |
| KV append / packing | **new** S26 HTP custom op (`tq_kv_append_htp`) — Phase 3B |
| decode attention | existing CPU Native C++ (`tq_decode_attention_cpu`) |
| KV cache | application-owned single shared allocation |

Intended per-step flow: `tq_kv_append_htp` → completion fence → CPU
`tq_decode_attention_cpu` → success → application commits position /
sequence_length / generation. Moving attention onto HTP is **Phase 4**, out of
scope here. Its all-head/persistent-plane/direct-packed foundation is now
hardware-verified separately in
[`phase4_htp_attention_foundation.md`](phase4_htp_attention_foundation.md);
the Phase-3 full-model runner itself still uses CPU attention.

Representative baseline: Qwen3-4B, default profile `all_fp16_v1`, SM8850 /
Hexagon V81, QAIRT 2.48.0.260626, Hexagon SDK 6.6.0.0 (tools 19.0.07), NDK
r26c. Phase-2 S26 `chunk_size=128` teacher-forced PPL baselines this must not
regress are fp16 = 9.9623 and tq4-lm-wht = 10.9300. The retained
`all_w16a16_per_row_v1` comparison is 10.0003 / 11.7211. The former Qwen3-1.7B baseline
(10.7100 / 22.9564) remains a historical and M=16/M=1 shape-regression result.

---

## Status

| Work unit | Status | Evidence |
|---|---|---|
| **3A-execute** — custom op-package executes on V81 HTP, no fallback | **PASS (hardware)** | exact relu output; DSP `qhpi_registry` kernel match; 2 negative controls fail |
| **3A-probe** — HTP op writes app-owned shared allocation, CPU zero-copy readback | **PASS (hardware)** | `tq_htp_shared_probe`: passes 6/6, guards intact, copies 0 |
| **3B conversion primitive** — HTP fp16 conversion (built-in Cast) == CPU `float_to_half` | **PASS (hardware)** | Cast fp32→fp16: in-range byte-exact 7669/7669 (ties/denormals/negatives) |
| **3B full op** — `TqKvAppendFp16` custom op + full-buffer parity vs **real** `tq_kv_append_cpu` | **PASS (hardware)** | `mismatches=0` over 524672 bytes; M=1 decode + M=16 prefill incl. capacity boundary; guards intact; NaN/Inf fail-closed; negative control + kernel match |
| **3C** — `TqKvAppendTq4` custom op + full-buffer parity (packed + FP16 norm) vs **real** `tq_kv_append_cpu` | **PASS (hardware)** | `mismatches=0`; M=1 decode + M=16 prefill; random/zero/impulse/outlier/boundary; guards; NaN/Inf; negative control + kernel match |
| **3D-A** — production `tq_kv_append_htp` adapter (both encodings) vs **real** `tq_kv_append_cpu` | **PASS (hardware)** | 15 positive + 21 pre-execute negative + 2 mid-execute/retry cases; whole-allocation parity and 3B/3C regressions green |
| **3D-B** — `phase2_full_model` integration, rpcmem KV store, `--kv-append-backend cpu\|htp`, full-model parity + PPL gate | **PASS (hardware)** | Qwen3-4B FP16/W16A16 chunk_ppl_128: 288 appends/4608 executes and both policies `BYTE_EXACT`; prior Qwen3-1.7B default prefill+decode: 84 appends, M=16 then M=1, 1344 executes and `BYTE_EXACT`; 0 CPU appends and 0 staging copies throughout; 3 fail-closed controls + mid-execute failure/retry proven |

The 3A gates answered the genuine unknowns — **can a custom op-package load and
execute on a production S26 CDSP, and can an HTP op write into
application-managed KV memory that the CPU then reads without a copy?** — both
**yes** on hardware. **3B and 3C are complete**: the `TqKvAppendFp16` and
`TqKvAppendTq4` custom ops are full-buffer byte-exact vs the real
`tq_kv_append_cpu` (FP16, and the full tq4-lm-wht packed indices + FP16 norm
metadata), writing the correct strided KV slots in one shared allocation.
**3D-A is complete**: the production `tq_kv_append_htp` adapter is hardened and
hardware-verified for both encodings with 21 rejected-before-execute controls
and two partial-write/retry controls.
**3D-B is complete for the representative quality profile and both supported
row shapes**: the 4B full-model runner drives all 288 KV appends in a chunk128
run through
the HTP adapter over one application-owned rpcmem/ION allocation, byte-exact
against the CPU backend for both KV policies and reproducing both 4B Phase-2
perplexity baselines exactly. The earlier 1.7B M=16 plus M=1 run continues to
prove row-shape switching. Phase 3 is therefore **complete for its stated
scope**; what it does not cover is listed at the end of the 3D-B section.

Final machine-readable receipts (source/artifact SHA256s, correctness and
performance evidence):
`benchmarks/phase3d_kv_append_adapter_receipt.json`,
`benchmarks/qwen3-4b-s26-fp16-phase23-baseline.json`,
`benchmarks/qwen3-4b-phase3-kv-append-final.json`, and the former baseline
`benchmarks/qwen3-1.7b-phase3-kv-append-final.json`. The earlier
`benchmarks/phase3_htp_feasibility_receipt.json` is retained only as the
historical 3A/3B checkpoint. Reproduce the adapter gate with
`scripts/validation/kv_append_adapter.sh all`.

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
(`device/tq_htp_cast_fp16_model.cpp`, `scripts/validation/fp16_rounding_parity.py`;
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
from `device/runtime/turboquant_full_model.cpp` built with `-DTQ_KV_APPEND_NO_MAIN
-DTQ_KV_APPEND_TEST_SUPPORT` (a guarded test factory builds the cache via the
production `MappedFp16KvCache` — no re-implemented reference, no drift). The
harness (`device/tq_htp_kv_append_probe.cpp`) appends the same K/V two ways —
`tq_kv_append_cpu(&invocation)` and the HTP op writing each head's slot **in
place** via a `QnnMemHtp` shared-buffer memhandle at
`slot = {k,v}_offset + layer*layer_stride + head*head_stride + token*token_bytes`
(`QnnMemHtp_Descriptor_t.sharedBufferConfig.offset`, `QNN_MEM_TYPE_CUSTOM`) — and
byte-compares the whole allocation.

Verified on S26 (`scripts/validation/kv_append_fp16.sh all`, fail-closed — asserts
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
slot in the harness) and wiring the op into `phase2_full_model` with the
`--kv-append-backend cpu|htp` switch. Persistent whole-plane output registration
is a later performance optimization, not a 3B correctness claim.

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
factory). Reproduce: `scripts/validation/kv_append_tq4.sh all`.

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
into `phase2_full_model` with `--kv-append-backend`, a completion-fence verifier
and PPL gates. Persistent whole-plane output registration is tracked separately
as a performance optimization.

## 3D-A — production `tq_kv_append_htp` adapter

`device/tq_kv_append_htp.cpp` implements the public entry point

```c
extern "C" uint32_t tq_kv_append_htp(const TqKvAppendInvocation* invocation);
```

It dispatches on the descriptor's encoding to the byte-exact 3B/3C kernels
(`TqKvAppendFp16` / `TqKvAppendTq4`), writing packed payload — and, for TQ4, the
FP16 norm metadata — in place into the application-owned rpcmem/ION KV
allocation through `QnnMemHtp` shared-buffer memhandles at the CURRENT_PACKED
slot offsets. It never calls `tq_kv_append_cpu`, never falls back to CPU, and
never touches `sequence_length` / `committed_tokens` / `generation`.

**One contract, no drift.** The CPU kernel's validation block was factored into
`tq_validate_kv_append_invocation()` and exposed as
`extern "C" tq_kv_append_validate(...)`; `tq_kv_append_cpu` now calls it and so
does the adapter, *before* it dereferences any transform. That is why the
negative controls below are rejected with the CPU contract's own message strings
(`TQ_KV_APPEND_CPU exceeds KV capacity`, `TurboQuant codebook is invalid`, …)
rather than an adapter-local approximation. On top of it the adapter adds:
encoding support, value/transform finiteness **before** the first execute (so a
rejected append writes nothing at all), and the rpcmem/ION backing check.

**Resource safety.** Memhandles and rpcmem are RAII (`MemHandle`, `RpcBuf`), so
every early return — including an exception — deregisters before it frees. Each
`extern "C"` entry point has a top-level catch-all. Teardown follows the QAIRT
header/sample rules: deregister memhandles while the context is alive → free
their rpcmem → `QnnModel_freeGraphsInfo` → `QnnContext_free` → `dlclose` model
libs → `QnnDevice_free` → `QnnBackend_free` → `QnnLog_free` → `dlclose` backend.

**What is actually persistent** (stated precisely, because it is easy to
overclaim): a `Session`, keyed by KV allocation identity, persistently owns the
QNN backend, device, context, op-package registration, the composed+finalized
graphs, and the FP32 **input** rpcmem buffers with their memhandles. The KV
**output slot** memhandles are per-append: they are position-dependent, and
persistent per-slot handles would mean ~458k live registrations over a
1024-token 28-layer run. Persisting them needs a whole-plane tensor plus a
position input — a separate change, not claimed here. No QNN handle, memhandle,
fd or pointer is ever stored in the KV header.

Verified on S26 (`scripts/validation/kv_append_adapter.sh all`, exit 0):

- **15 positive** cases — fp16 and tq4, decode M=1 and prefill M=16, categories
  random/zero/impulse, layer 0/1, position 0/5/63 and the capacity boundary,
  plus a repeat configure/shutdown cycle. Every one: whole-allocation
  `mismatches=0` vs the **real** `tq_kv_append_cpu`, `calls=1`,
  `executes=kv_heads*2`, `kv_output_staging=0`.
- **21 pre-execute negative** cases — `nan`, `bad-descriptor`, `bad-struct-version`,
  `bad-element-count`, `bad-collect-perf`, `bad-position`, `overflow-rows`,
  `null-metrics`, `not-rpcmem`, `missing-package`, `missing-model`,
  `bad-transform-null`, `bad-transform-count`, `bad-codebook-unsorted`,
  `bad-codebook-nonfinite`. Each asserts, as a real check, that the status is
  non-OK, the **entire** KV allocation (payload + TQ4 norm metadata + header +
  sequence metadata) is byte-identical to the pre-call snapshot, and neither
  `htp_append_calls` nor `graph_executes` advanced.

**Copy accounting.** `kv_output_staging_copies` is 0 structurally — no
KV-output staging, no full-cache copy, no HTP→CPU copy. The FP32 **input**
copies are real and reported, never zeroed: 16 copies / 8,192 B for fp16 decode
M=1, 22 / 10,368 B for tq4 decode M=1 (16 per-head value gathers + 6 per-layer
transform stages), 22 / 133,248 B for tq4 prefill M=16.

**Timing (single cold run).** `execute_ns` ≈ 14.6 ms (fp16 M=1), 17.2 ms (tq4
M=1), 32.2 ms (tq4 M=16) for the 16 per-slot executes; `input_copy_ns` is
5.8–43.8 µs. `append_total_ns` ≈ 0.34 s is dominated by one-time session setup
in a cold single-append process and is amortized in a real decode loop. At
~15 ms per append × 28 layers the current one-execute-per-(head, K|V) structure
is functional but not fast; batching heads into one execute is a deliberately
deferred optimization.

Machine-readable receipt: `benchmarks/phase3d_kv_append_adapter_receipt.json`.

## 3D-B full-model integration (complete, hardware-verified)

`phase2_full_model` gains `--kv-append-backend cpu|htp` (default `cpu`),
`--kv-append-adapter-dir DIR` and the negative-control override
`--kv-store auto|file|rpcmem`. Attention stays `tq_decode_attention_cpu` in
both cases.

* **rpcmem/ION KV store.** `MappedKvCache` / `MappedFp16KvCache` take a
  `KvBacking` (`kFile` | `kRpcmem`). The rpcmem variant allocates the *same*
  geometry, header, sequence metadata and offset/stride table through
  `rpcmem_alloc`, so `packed_K`, `packed_V`, the TQ4 norm metadata and the
  sequence metadata still share one allocation that CPU attention reads
  directly. `allocation_identity` becomes the rpcmem fd. No second cache, no
  full-cache copy, no HTP→CPU copy. Durability differs by construction: the
  file store msyncs; the rpcmem store writes one explicit **post-run snapshot**
  (`KV_POST_RUN_SNAPSHOT`), a verification artifact, not runtime staging —
  `kv_output_staging_copies` stays 0.
* **Adapter lifetime.** The adapter owns a *second* backend handle from the
  same single `libQnnHtp.so`. Its backend, context, graphs and persistent input
  buffers are built once by `tq_kv_append_htp_prepare` **before any linear graph
  executes**, and an RAII guard shuts it down on every exit path. One session
  serves the whole run (`adapter_sessions_created=1`).
* **Order.** append → HTP completion → CPU attention → application metadata
  commit. An append failure aborts before attention and before the commit;
  there is no CPU fallback.

### What the earlier "mutually exclusive" claim got wrong

An earlier revision of this document concluded that op-package registration and
`contextCreateFromBinary` were mutually exclusive on this stack. That was a
wrong generalisation from single-backend experiments.
`device/tq_two_backend_probe.cpp` settles it: one `dlopen` of `libQnnHtp.so`,
**two** backend handles — A deserializing the real Phase-2 context shards, B
registering the op packages and composing, finalizing and *executing* an append
into rpcmem. Both creation orders return `TWO_BACKENDS_COEXIST`, including with
all eight shards (3,461,140,744 bytes) resident.

The actual cause of the `4007` failures was mundane: **the CDSP resolves an
op-package skel relative to the process working directory**, the device script
runs the runner from the stage root, and the skel was staged only under
`kv_append/`. Bisected with the probe holding everything else fixed —
`cwd=<probe dir>` → `rc=0`, `cwd=<stage root>` → `rc=4007`, while backend path,
ARM package path, `LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH` were each proven
irrelevant. The fix is to stage `libOpPkgExample_v81skel.so` at the stage root
beside `libQnnHtpV81Skel.so`. No context binary regeneration was required. The
Phase-2 model inputs remain the same bytes; the historical execution-evidence
correction is documented under Artifact isolation below.

### Representative measured result (real S26, Qwen3-4B, 1024 tokens, `chunk_size=128`)

For each precision profile and KV policy, the Phase-2 CPU-append run and
Phase-3 HTP-append run use the same 4B model, context, token IDs and scoring
code. The two runs differ in append backend and its required KV backing only
(CPU/file versus HTP/rpcmem). No tolerance is applied.

| counter | value |
| --- | ---: |
| `htp_append_calls` | 288 |
| `cpu_append_calls` | 0 |
| `cpu_attention_calls` | 288 |
| HTP projection/MLP/LM-head calls | 2024 |
| `adapter_graph_executes` | 4608 |
| `kv_output_staging_copies` | 0 |
| `adapter_sessions_created` | 1 |
| `host_fallback` | false |

| HTP linear profile | KV policy | CPU append PPL | HTP append PPL | allocation compared | parity |
| --- | --- | ---: | ---: | ---: | :---: |
| `all_fp16_v1` (default) | `fp16` | 9.962310750844026 | 9.962310750844026 | 150,997,504 B | `BYTE_EXACT` |
| `all_fp16_v1` (default) | `tq4-lm-wht` | 10.929988319258289 | 10.929988319258289 | 155,716,096 B | `BYTE_EXACT` |
| `all_w16a16_per_row_v1` | `fp16` | 10.000276744639326 | 10.000276744639326 | 150,997,504 B | `BYTE_EXACT` |
| `all_w16a16_per_row_v1` | `tq4-lm-wht` | 11.721134306292383 | 11.721134306292383 | 155,716,096 B | `BYTE_EXACT` |

The comparison covers the whole allocation, sequence metadata, all eight
logits files and argmax; the TQ4 comparison also covers both FP16 norm planes.
Summed FP32 NLL is exactly equal too (FP16 profile: 2351.681655883789 and
2446.5149688720703; W16A16 profile: 2355.5728607177734 and
2518.005615234375). The FP16 profile reports direct IEEE FP16 transport with
no calibration; all 2024 W16A16 HTP linear calls report zero A16 endpoint
saturation. Machine-readable scores, evidence hashes, counters and verdict are
in `benchmarks/qwen3-4b-s26-fp16-phase23-baseline.json` and
`benchmarks/qwen3-4b-phase3-kv-append-final.json`.

This makes 4B the Phase-3 quality baseline. The default-profile M=16/M=1 shape
switch remains covered by the earlier 1.7B hardware run below because the KV
head geometry and append op are the same; building a second 506-graph 4B
artifact is not required for the baseline switch.

### Previous measured result (real S26, Qwen3-1.7B, 1024 tokens, `chunk_size=128`)

Counters, identical for both KV policies and enforced fail-closed by the runner
*and* re-derived independently by `scripts/turboquant_full_model.py`:

| counter | value |
| --- | ---: |
| `htp_append_calls` | 224 |
| `cpu_append_calls` | 0 |
| `cpu_attention_calls` | 224 |
| HTP projection/MLP/LM-head calls | 1576 |
| `adapter_graph_executes` | 3584 |
| `kv_output_staging_copies` | 0 |
| `adapter_sessions_created` | 1 |
| `host_fallback` | false |

28-layer CPU↔HTP byte parity (`scripts/validation/compare_kv.py`, no tolerance).
Note what the two sides actually are: the CPU-append run uses the **file-backed**
KV store and the HTP-append run uses the **rpcmem/ION** one, because the adapter
requires an rpcmem fd. So this compares *append backend + KV backing together*,
not the backend in isolation. `--kv-store rpcmem` exists to run the CPU backend
on rpcmem as well if a backing-controlled comparison is wanted; the byte-exact
result below already bounds the combined difference at zero:

| policy | allocation | planes compared | verdict |
| --- | ---: | --- | --- |
| `fp16` | 117,442,560 B | allocation, packed K/V, sequence metadata, 8× logits, argmax | `BYTE_EXACT` |
| `tq4-lm-wht` | 121,112,576 B | the above **plus** norm K/V metadata planes | `BYTE_EXACT` |

S26 PPL gate against the Phase-2 CPU-append baseline (same model, artifact,
tokens and scoring protocol):

| policy | CPU append | HTP append | baseline | identical |
| --- | ---: | ---: | ---: | :---: |
| `fp16` | 10.709991109391739 | 10.709991109391739 | 10.709991109391739 | ✔ |
| `tq4-lm-wht` | 22.95641327949997 | 22.95641327949997 | 22.95641327949997 | ✔ |

Summed NLL matches too (`2425.714126586914` and `3205.670082092285`).

### Failure contract (logical commit, not byte rollback)

One append issues `kv_heads*2` sequential executes, so a failure reported after
*N* successful executes can leave exactly those *N* target slots written. That
is deliberate — undoing it would mean copying the plane. The guarantee is
logical:

* committed sequence metadata (`committed_tokens` / `generation`) is never
  written by the append kernel at all;
* already-committed token regions are never touched, because writes only target
  slots at `position >= committed_tokens`;
* on any append failure the application runs neither attention nor the commit;
* a retry rewrites the whole target slot range, so a completed retry is
  byte-identical to a clean first attempt.

Everything checkable before the first execute *is* checked first (descriptor,
geometry, capacity, transforms, and value/transform finiteness), so a *rejected*
append writes no payload at all.

### Fail-closed negative controls (real device)

| control | status | effect |
| --- | --- | --- |
| non-rpcmem allocation (`--kv-store file`) | non-OK, "KV allocation is not an rpcmem/ION buffer" | no logits; `committed_tokens=0`, `generation=0` in every layer state; no CPU fallback |
| missing append model | non-OK, "dlopen(append model) failed" | fails in prepare, before the run starts; no cache, no outputs |
| missing op-package skel in cwd | non-OK, `QnnContext_create failed rc=4007` | fails in prepare; no cache, no outputs (this is the regression test for the root cause above) |

### Artifact isolation

The Phase-2 **model inputs** are currently pristine: weights, calibration,
DLCs, context binaries and `manifest.json` retain their baseline bytes
(`manifest.json` SHA-256
`32f22aa58a5a912e34e75d998e1883972bee8e712c0786eb7be1c8b7c6485a24`, canonical
`6481d7375a037ae0b0faa36acf08b21a131984228a510fc5b4ba682ce40d180d`).
The Phase-3 derivative intentionally still shares immutable model payload
inodes; its mutable manifest, runner logs and metrics are separate files.

The original Phase-2 runner logs and metrics were overwritten through an
earlier `cp -al` hardlink and cannot be recovered. They were replaced by
CPU-append remeasurements that reproduce both PPL values bit-exactly, but the
published receipt's original log hashes (`231e1e23…`, `576555ac…`) and metrics
hashes (`2a655206…`, `318676de…`) no longer bind the replacement evidence. This
loss is preserved explicitly rather than silently re-stamping the historical
receipt.

### Default prefill + decode profile

The other execution profile (M=16 prefill then M=1 decode steps, 28 layers →
84 appends) runs on HTP too, byte-exact against the CPU backend for both KV
policies: `tq_cache.bin`, `prefill_logits.f32`, `decode_000_logits.f32` and
`decode_001_logits.f32` all identical, with `htp_append_calls=84`,
`cpu_append_calls=0`, `adapter_graph_executes=1344`,
`kv_output_staging_copies=0`, `adapter_sessions_created=1`.

Getting there exposed three real defects, all fixed:

1. `prepare` was handed `config_.chunk_size`, which is **0** outside
   `chunk_ppl_128`, and the adapter rejects `rows==0`. The default profile was
   not merely unmeasured — it could not run. The runner now prepares every row
   shape the profile issues (`chunk_size`, or `prefill_tokens` plus `1`).
2. Every append model declares the same graph name, so composing two row shapes
   into one context failed with `MODEL_GRAPH_ERROR`. Each `{encoding, rows}`
   graph now owns its own QNN context.
3. Prefill append models are row-shape specific, so the runner selects
   `libqnn_*_prefill_r{rows}.so` and both `r16` and `r128` are staged.

### Mid-execute failure and retry

The script builds two probes: the normal 15 positive and 21 pre-execute
negative cases use the production adapter, while only the two retry cases use
a test adapter compiled with `TQ_KV_APPEND_FAULT_INJECTION`. That test adapter
accepts `TQ_KV_APPEND_HTP_FAIL_AFTER_EXECUTES=N`; production builds contain no
such hook. For both encodings the automated device test reports failure after
exactly 8 of 16 successful HTP executes, requires `payload_touched=1`, verifies
`outside_target_touched=0` and `committed_metadata_touched=0`, then clears the
fault and retries on the same live session. The completed retry must report
`mismatches=0` against `tq_kv_append_cpu`. The adapter probe proves the physical
write/metadata/retry portion; the full-model runner's fail branch guarantees
that a non-OK append returns before attention and application commit.

### Exact-current-source re-verification

The final production source and runner were rebuilt and rerun after the fault
hook and test hardening changes, closing the earlier source/evidence identity
gap. The run is bound to native-source SHA-256 `b3585134…`, runner SHA-256
`cc0a5c26…`, and V81 op-package SHA-256 `876df4e6…`.

- **chunk_ppl_128, fp16 and tq4-lm-wht:** 224 HTP appends, 0 CPU appends,
  3,584 adapter graph executes, 0 KV-output staging copies. The entire KV
  allocation, all eight logits files and argmax are byte-exact against the CPU
  backend. PPL remains exactly `10.709991109391739` and
  `22.95641327949997`.
- **default M=16 + 2×M=1, both policies:** 84 HTP appends, 0 CPU appends,
  1,344 adapter graph executes. The cache plus prefill/decode logits have the
  same SHA-256 values as the CPU reference.

All exact hashes are in
`benchmarks/qwen3-1.7b-phase3-kv-append-final.json`.

### Performance characterization and deferred output-handle optimization

One prepared-process S26 performance run separated KV append time from context
and graph setup. Values below are the sum across all 28 decoder layers; the
decode value is the mean of two M=1 steps.

| KV policy | M=16 prefill append | M=1 decode append | Per-layer decode append |
| --- | ---: | ---: | ---: |
| fp16 | 2,049.334 ms | 2,128.798 ms | 76.028 ms |
| tq4-lm-wht | 3,322.147 ms | 3,473.277 ms | 124.046 ms |

The current graph executes K/V separately for eight heads and registers
position-specific output-slot memhandles per append. Backend/context/graphs and
FP32 input memhandles are persistent, but KV output handles are deliberately
transient. A genuine persistent design requires a whole-plane output tensor and
an explicit position input; otherwise a 1,024-token, 28-layer decode would need
hundreds of thousands of live registrations. This ABI change and head batching
are therefore **deferred performance work**, not silently claimed as Phase-3
functionality.

For the same layer/head/token count, a head vector uses 256 B in fp16 versus
66 B in tq4-lm-wht (64 B indices + 2 B norm): **3.879× compression and 74.219%
less logical KV payload**. Across 1,024 tokens this is 117,440,512 B versus
30,277,632 B. Total reserved cache allocations must not be compared directly,
because the current fp16 and tq4 ABIs reserve different capacities.

Physical DRAM traffic remains explicitly **unobserved**: the stock device shell
cannot read the LLCC PMU (`Permission denied`), and system-wide `simpleperf`
requires root. Logical payload bytes are not relabeled as hardware traffic.
Exact timings, end-to-end TTFT/TPOT, log hashes, and the measurement boundary
are preserved in the final benchmark JSON above.

### Not covered

Multi-allocation or threaded serving and a dedicated greedy-mode smoke are not
part of the single-session teacher-forced acceptance scope. Performance is now
measured, but not optimized: transient output-slot memhandle registration,
head-wise dispatch and the FP32 input gather remain follow-up work. Therefore
the implementation must not be described as production-performance-ready.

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
