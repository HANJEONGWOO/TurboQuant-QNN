# M=1 decode runtime optimization

Model: Qwen/Qwen3-1.7B; FP16 linear, TQ4-LM-WHT, CURRENT_PACKED.
Execution plans: decoder-layer-fused-encode-attention.
128 prompt tokens, 128 generated outputs (127 M=1 calls), warmup: 3 outputs, one measured run per case.

Rows are cumulative additions to the retained + prefill-reuse + batched-registration
control. Context grouping stays at four decoder graphs per context, with seven
decode contexts retained. All 16 context binaries and the native executable are
identical across cases; only the declared package and current-slot policy vary.

| Case | Setup (s) | TTFT (s) | TPOT (s) | TPOT p95 (s) | Decode token/s | CPU (s) | Sampled inference peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control (retained + reuse + batched) | 64.534 | 22.514 | 1.145 | 1.309 | 0.874 | 6.145 | 2217.4 |
| + HVX reconstruction | 64.869 | 17.751 | 0.745 | 0.794 | 1.343 | 5.673 | 2195.9 |
| + Prefill FAST + row8 | 67.458 | 17.349 | 0.730 | 0.788 | 1.370 | 5.539 | 2245.5 |
| + Rolling current slots | 4.405 | 15.506 | 0.821 | 0.894 | 1.218 | 17.361 | 2188.8 |

| Case | QNN host wall (s) | Graph calls | Process storage reads (GiB) | KV (MiB) | Hidden copies (MiB) | Logits conversion writes (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Control (retained + reuse + batched) | 167.147 | 3840 | 1.701 | 28.877 | 1.992 | 147.795 |
| + HVX reconstruction | 111.613 | 3840 | 1.698 | 28.877 | 1.992 | 147.795 |
| + Prefill FAST + row8 | 109.402 | 3840 | 1.708 | 28.877 | 1.992 | 147.795 |
| + Rolling current slots | 106.042 | 3840 | 0.657 | 28.877 | 1.992 | 147.795 |

| Case | Setup + measured generation (s) | Cumulative integrated registrations | Registration API time (s) | Rolling slot peak live handles | Rolling deregistration API time (s) |
|---|---:|---:|---:|---:|---:|
| Control (retained + reuse + batched) | 232.404 | 114996 | 59.824 | 0 | 0.000 |
| + HVX reconstruction | 177.177 | 114996 | 59.748 | 0 | 0.000 |
| + Prefill FAST + row8 | 177.499 | 114996 | 62.706 | 0 | 0.000 |
| + Rolling current slots | 124.205 | 116788 | 12.109 | 896 | 0.663 |

Setup + measured generation excludes warmup, reset and post-run output writes; it is not cold-start TTFT.
Registration counters/timers include setup, warmup and measurement. Rolling slot gauges exclude stable/eager bindings; zero means rolling mode is off, not zero total handles.
Rolling moves some registration/deregistration into token intervals; those costs remain included in TTFT/TPOT, not hidden outside the measurement.

TTFT starts from ready token IDs and excludes setup. CPU/QNN/copies/storage cover the measured prefill plus decode, not warmup.
QNN host wall is not pure NPU compute. Storage reads are not DRAM traffic. RSS is not total device/HTP memory.
The copy columns cover named boundaries, not every system copy. Conversion writes are not memcpy.
All generated token IDs and full final KV SHA-256 match. This generation run does not measure PPL or energy.
Single observations under the same launch gates do not establish statistical significance or equal DVFS clocks.

## Interpretation and operating choices

- HVX reconstruction alone reduces observed TTFT by 21.2% and TPOT by 34.9%
  relative to Control, with unchanged graph count, KV bytes and generated tokens.
- Prefill FAST + row8 adds only a 2.3% observed TTFT reduction over HVX. The two
  prefill changes were measured together, and this small single-run difference
  is not an established independent speedup. M=1 arithmetic is unchanged.
- Rolling reduces initial integrated registrations from 114,996 to 2,100
  (stable/prefill bindings plus 896 current-slot handles). Compared with the same
  FAST + row8 kernel under eager registration, setup falls from 67.458 to 4.405 s,
  but TPOT rises from 0.730 to 0.821 s/token (+12.5%). Measured CPU time also rises
  from 5.539 to 17.361 s. Registration/deregistration is real runtime work.
- Prefer **eager** when sustained generation speed is the priority or setup is
  amortized over repeated work. **Rolling** is an explicit fast-setup option,
  not an unconditional TPOT optimization. Existing defaults remain unchanged.
- The setup + measured-generation sum falls from 177.499 to 124.205 s under
  rolling for this workload. This sum excludes warmup, reset, output writes and
  cleanup; it is not a measured cold-start end-to-end latency.

Each final package/policy passes a separate three-output diagnostic with all
logits and the complete KV allocation byte-exact. All 128 measured output IDs
and the final KV allocation also match. No new WikiText PPL, energy or 4B result
is claimed. Host tests: 1,022 passed, 8 skipped, 69 subtests passed.

See [validation receipt](kernel-optimization-validation-20260911.json) for
diagnostic/timing/source hashes, observed thermal conditions and scope limits;
see [runtime options](../docs/decoder-benchmark.md#m1-decode-runtime-optimization)
for the package-only build and policy switches. The Control run predates the
parity-binding field in timing settings; its unchanged original settings are
preserved, and its final diagnostic binding is revalidated in that receipt.
