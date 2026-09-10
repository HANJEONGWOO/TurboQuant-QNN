# M=1 decode runtime optimization

Model: Qwen/Qwen3-1.7B; FP16 linear, TQ4-LM-WHT, CURRENT_PACKED.
Execution plans: decoder-layer-fused-encode-attention.
128 prompt tokens, 128 generated outputs (127 M=1 calls), warmup: 3 outputs, one measured run per case.

| Case | Setup (s) | TTFT (s) | TPOT (s) | TPOT p95 (s) | Decode token/s | CPU (s) | Sampled inference peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Switching | 66.447 | 29.932 | 3.134 | 3.372 | 0.319 | 166.224 | 4373.7 |
| Retained | 86.830 | 27.442 | 1.166 | 1.323 | 0.858 | 5.945 | 2179.8 |
| Retained + prefill reuse | 71.913 | 23.125 | 1.155 | 1.334 | 0.866 | 5.774 | 2209.0 |
| Retained + prefill reuse + batched registration | 67.893 | 21.464 | 1.147 | 1.324 | 0.872 | 4.972 | 2430.5 |

| Case | QNN host wall (s) | Graph calls | Process storage reads (GiB) | KV (MiB) | Hidden copies (MiB) | Logits conversion writes (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Switching | 427.270 | 3840 | 3.254 | 28.877 | 1.992 | 147.795 |
| Retained | 174.813 | 3840 | 0.715 | 28.877 | 1.992 | 147.795 |
| Retained + prefill reuse | 169.128 | 3840 | 1.712 | 28.877 | 1.992 | 147.795 |
| Retained + prefill reuse + batched registration | 166.526 | 3840 | 0.664 | 28.877 | 1.992 | 147.795 |

TTFT starts from ready token IDs and excludes setup. CPU/QNN/copies/storage cover the measured prefill plus decode, not warmup.
QNN host wall is not pure NPU compute. Storage reads are not DRAM traffic. RSS is not total device/HTP memory.
The copy columns cover named boundaries, not every system copy. Conversion writes are not memcpy.
All generated token IDs and full final KV SHA-256 match. This generation run does not measure PPL or energy.
Single observations under the same launch gates do not establish statistical significance or equal DVFS clocks.
