# S26 decoder seven-metric comparison

Qwen3-4B · FP16 linear · TQ4-LM-WHT KV · CURRENT_PACKED · 1024 tokens (8 × 128 teacher-forced chunks).
Initial evaluation plus same-process resident replay; no extra warmup, no M=1/TPOT, energy or DRAM traffic claim.

## Initial evaluation

| Plan | Decoder (s) | Reduction vs Layer-Layer | QNN wall (s) | CPU user (s) | CPU system (s) | QNN calls | Explicit payload copies (MiB) | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Layer-Layer | 1011.139 | 0.00% | 1009.551 | 17.048 | 42.089 | 4912 | 1451.201 | 11.001205053580 |
| Separate Encode–Attention | 942.749 | 6.76% | 942.188 | 8.423 | 26.913 | 304 | 10.000 | 11.001205053580 |
| Fused Encode–Attention | 933.503 | 7.68% | 932.954 | 8.075 | 26.515 | 304 | 10.000 | 11.001205053580 |

## Process memory and owned allocation subset

| Plan | Prepare sampled peak RSS (MiB) | Inference sampled peak RSS (MiB) | Process lifetime HWM (MiB) | KV allocation (MiB) | Decoder workspace (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer-Layer | 828.93 | 5770.43 | 5812.57 | 37.13 | 57.34 |
| Separate Encode–Attention | 975.61 | 4895.28 | 4937.60 | 37.13 | 57.34 |
| Fused Encode–Attention | 1011.95 | 4484.82 | 4936.27 | 37.13 | 57.34 |

RSS is sampled, HWM is process-lifetime (including replay); neither is total HTP memory. Owned allocations are not added to RSS.

## Preparation and measurement overhead

| Plan | Native preparation (s) | Preparation CPU user+system (s) | Memory sampler CPU, whole run (s) | Setup-copy bytes |
| --- | ---: | ---: | ---: | --- |
| Layer-Layer | 2.130 | 1.694 | 0.672 | N/A |
| Separate Encode–Attention | 3.069 | 2.311 | 0.592 | N/A |
| Fused Encode–Attention | 2.877 | 2.259 | 0.633 | N/A |

Preparation includes native loading/context setup; host build/upload/cooling are excluded. Sampler CPU is included in raw process CPU, not subtracted.

## Later resident replay

| Plan | Replay | Decoder (s) | Duration change vs initial | CPU user+system (s) | KV reset (ms) | Observed native AP range (°C) | Max thermal status |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Layer-Layer | 1 | 1010.647 | -0.05% | 66.582 | 0.795 | 33.7–35.2 | 0 |
| Separate Encode–Attention | 1 | 950.089 | +0.78% | 35.950 | 0.867 | 33.6–35.5 | 0 |
| Fused Encode–Attention | 1 | 941.792 | +0.89% | 36.255 | 0.707 | 33.7–35.7 | 0 |

Thermal ranges cover the native process, not only replay. Initial-to-later change includes warm-cache/DVFS/thermal effects; it does not establish a thermal steady state.

## Caveats

- Threshold-gated comparisons use 1 fresh process(es) per plan; a single observation is not a confidence interval or proof of a small ranking difference.
- QNN wall includes dispatch/waiting and internal transfers; it is not pure DSP kernel time.
- Explicit copies include initial hidden loads, which are outside the decoder timer. Logits conversion writes are separate; adapter setup copies are N/A.
- Baseline PPL/NLL and all eight logits plus whole KV allocation match exactly across plans. Replay full-logit FNV-1a checks are diagnostic, not cryptographic byte proof.
- Existing context binaries/op packages and historical result files were preserved. No commit/tag was made.

Device wall clock differs from host UTC. Elapsed times use native steady_clock; host UTC timestamps and hashes, not device file dates, identify this session.
