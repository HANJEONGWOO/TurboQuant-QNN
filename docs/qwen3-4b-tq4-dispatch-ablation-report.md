# Qwen3-4B TurboQuant dispatch/fusion 실기기 보고서

## 목적과 측정 조건

TurboQuant KV Encode-and-Append와 packed Attention의 실행 단위를 각각
head-wise 또는 layer-wise로 바꾼 네 계획에, 두 연산을 layer별 **1 QNN
Graph / 1 fused custom op**로 합친 다섯 번째 계획을 추가해 S26 실기기에서
측정했다. 기존 네 계획의 측정값은 변경하지 않았다.

모델은 Qwen3-4B, KV 정책은 `tq4-lm-wht`다. 128-token teacher-forced
prefill 한 step, 36 layers, 32 Query heads, 8 KV heads, head dimension 128,
`rpcmem`, HTP-resident decoder 조건이다. 기존 네 계획은 독립 프로세스 3회
중앙값이며, 요청에 따라 새 Layer-Fused 계획만 1회 측정했다. 따라서 fused
결과는 기능과 개선 방향을 확인하기에는 유효하지만, 3회 중앙값과 동일한
통계적 강도로 해석하면 안 된다.

`전체 Decoder Step`은 runner의 `PHASE5_DECODER_STEP duration_ns`다.
chunk-canary 계약이 36-layer CPU attention shadow를 강제하므로 이 수치에는
검증 oracle 시간이 포함된다. `순수 HTP Graph Execute`는 CPU shadow와
adapter copy를 제외하고, 별도 계획에서는 Encode-and-Append와 Attention의
`execute_ns` 합, fused 계획에서는 공동 graph의 `execute_ns`다. Projection,
decoder glue, LM head graph 시간은 포함하지 않는다.

## 실행계획과 결과

| 실행계획 | TQ Encode-and-Append | Attention | Append executes | Attention/fused executes |
|---|---|---|---:|---:|
| Head / Head | head, 1 graph / 1 op | head | 576 | 1,152 |
| Head / Layer | head, 1 graph / 1 op | layer | 576 | 36 |
| Layer / Head | layer, **1 graph / 1 all-head op** | head | 36 | 1,152 |
| Layer / Layer | layer, **1 graph / 1 all-head op** | layer | 36 | 36 |
| Layer-Fused | **layer, 공동 fused graph/op** | **layer, 공동 fused graph/op** | 0 (별도) | 36 (fused) |

### 전체 Decoder Step

| 실행계획 | 대표값 (s) | 측정 방식 | Head/Head 대비 단축 |
|---|---:|---|---:|
| Head / Head | 189.001 | 3회 중앙값 (187.196–189.929) | 기준 |
| Head / Layer | 84.165 | 3회 중앙값 (83.514–84.529) | 55.47% |
| Layer / Head | 183.264 | 3회 중앙값 (182.945–184.005) | 3.04% |
| Layer / Layer | 80.155 | 3회 중앙값 (79.815–82.210) | 57.59% |
| Layer-Fused | **76.698** | **1회** | **59.42%** |

### 순수 HTP Graph Execute: TQ Encode-and-Append + Attention

| 실행계획 | TQ Encode-and-Append (s) | Attention (s) | 순수 HTP 합/fused (s) | Head/Head 대비 단축 |
|---|---:|---:|---:|---:|
| Head / Head | 4.897 | 111.102 | 116.083 | 기준 |
| Head / Layer | 4.876 | 9.344 | 14.225 | 87.75% |
| Layer / Head | 1.194 | 111.422 | 112.616 | 2.99% |
| Layer / Layer | 1.196 | 9.374 | 10.570 | 90.89% |
| Layer-Fused | — (fused에 포함) | — (fused에 포함) | **10.480** | **90.97%** |

기존 네 계획의 component와 합은 각각 3회 중앙값이므로 표시값이 정확히
합산되지 않을 수 있다. 합은 매 실행에서 두 값을 먼저 더한 뒤 중앙값을
취했다. Layer-Fused의 10.480초는 분리할 수 없는 공동 graph execute 1회 값이다.

## 해석

가장 큰 효과는 Attention을 query-head별 1,152회에서 layer별 36회로 줄일 때
발생했다. Head/Head에서 Head/Layer로 바꾸면 순수 HTP 시간이 87.75% 줄고
전체 Step도 55.47% 줄었다. 반면 Encode-and-Append만 all-head 1-op로 바꾼
Layer/Head는 순수 HTP가 2.99%, 전체 Step이 3.04% 줄었다. 현재 workload에서
head-wise Attention dispatch가 지배적 병목이라는 직접적인 증거다.

Layer-Fused는 Layer/Layer의 72회 별도 graph execute를 36회 fused execute로
줄였다. 1회 관측 기준 Layer/Layer 대비 전체 Step은 4.31%, 순수 HTP 구간은
0.86% 추가 단축됐다. 즉 fusion의 이득은 확인됐지만, 이미 all-head dispatch로
대부분의 launch overhead를 제거한 뒤라 추가 순수 HTP 이득은 작다.

정확도 조건도 유지됐다. 총 13회 모두 CPU fallback 0, staging copy 0,
36-layer CPU shadow PASS, argmax 419를 기록했다. 다섯 계획의 최종 logits는
SHA-256 `4228217e…575b8`, 전체 TQ4 cache는 `2031dd35…ddf6`으로 각각
byte-exact 일치했다. 따라서 성능 차이는 수치 결과가 아니라 동일한
CURRENT_PACKED 결과를 만드는 dispatch/fusion 구조 차이로 해석할 수 있다.

현재 최고 관측 구성은 **Layer-Fused**다. 다만 논문용 최종 수치에는 동일
온도 조건의 반복 측정과 중앙값/분산을 추가해야 한다. 절대 production
latency를 보고하려면 CPU shadow가 없는 별도 고정 workload도 사용해야 하며,
이번 canary 전체 Step 수치를 그대로 TPOT로 해석해서는 안 된다.

기존 네 계획의 원시 로그와 checksum은
`/mnt/d/TurboQuant-QNN/stages/qwen3-4b-allhead-execution-plan-results-20260821`,
Layer-Fused 로그·metrics는 `.phase2_full_model/qwen3-4b-all-fp16-chunk128-v81/`
아래 `plan_layer_fused` 파일에 있다. 구조화된 결과는
`benchmarks/qwen3-4b-tq4-dispatch-ablation.json`에 보존한다.
