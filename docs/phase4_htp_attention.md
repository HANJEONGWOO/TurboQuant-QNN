# Phase 4 HTP fused Attention

이 문서는 Phase 4의 production 통합 상태와 검증 기준을 설명합니다. 먼저 고정한
실행·메모리 계약은 [foundation 문서](phase4_htp_attention_foundation.md)에,
각 실행의 원시 수치와 provenance는 `benchmarks/`의 JSON receipt에 보존합니다.

현재 source의 Qwen3-4B 최종 판정은 A/B/C 통제 비교로 완료했습니다. FP16의
backend-only B↔C gate는 통과했습니다. TQ4는 모든 sequence boundary와 layer의
same-invocation shadow를 통과했지만 독립 B↔C end-to-end gate를 통과하지 못했습니다.
따라서 Phase 4A는 PASS, Phase 4B와 Phase 4 전체는 `SUBSTANTIALLY_DONE`입니다. 아래
1.7B 결과는 빠른 결함 검출·계측용이며 Phase 2/3의 4B 대표 PPL baseline을 대체하지
않습니다.

## 구현 범위

| 구분 | 구현 | 현재 검증 상태 |
| --- | --- | --- |
| Phase 4A | FP16 K/V direct load → QK → online softmax → PV | **4B full gate PASS** |
| Phase 4B | TQ4 nibble/Lloyd-Max decode + inverse WHT → fused Attention | all-boundary op-local PASS / 4B B↔C end-to-end FAIL |
| Phase 4C | dispatch·memory registration·K/V decode·QK·softmax·PV 계측 | current-source 1.7B instrumented short run 완료; production 성능 baseline 아님 |
| 최종 acceptance | Qwen3-4B, 36 layer, 1,024 tokens | **FP16 PASS / TQ4 FAIL / 전체 SUBSTANTIALLY_DONE** |

production adapter는 상위 decoder loop의 `TqDecodeAttentionKernel` 계약을 유지한 채
`tq_decode_attention_cpu`를 `tq_decode_attention_htp`로 교체합니다. Phase 3 HTP
append와 Phase 4 HTP Attention은 하나의 custom-op backend와 package registration을
공유하므로, 같은 full-model process에서 선형 graph, append와 Attention을 함께
실행할 수 있습니다. 실패 시 CPU fallback 없이 attention과 application commit 전에
중단합니다.

한 layer 실행은 다음 조건을 지킵니다.

- 모든 Query/KV head를 HTP graph execute 1회로 처리
- application-owned `CURRENT_PACKED`의 모든 layer-plane slice를 prepare 시
  persistent 등록해 전체 logical cache를 덮고 invocation 중 재등록하지 않음
- layer, position과 sequence length만 invocation마다 변경
- packed K/V tile을 직접 읽고 전체 dense FP16 K/V cache를 만들지 않음
- append와 Attention이 성공한 뒤에만 sequence metadata commit

KV-output/full-cache HTP→CPU staging과 dense KV materialization은 0입니다. 다만 현재
adapter는 Query FP32 입력과 context FP32 출력을 invocation마다 전달합니다. 따라서
“KV staging 0”을 CPU↔HTP 전송 전체가 0이라는 뜻으로 해석하면 안 됩니다.

## 판정 축을 분리하는 이유

Phase 4는 다음 세 실행 arm을 고정합니다. Linear, HTP append, rpcmem backing, token
schedule과 artifact는 동일하고 Attention recurrence/backend만 바꿉니다.

| arm | Attention backend | recurrence | 역할 |
| --- | --- | --- | --- |
| A | CPU | two-pass | 기존 Phase 2/3 수치 기준선 |
| B | CPU | packed-online | recurrence-only 통제군 |
| C | HTP | packed-online | production 후보 |

다음 판정 축을 섞지 않습니다.

| 비교 | 확인하는 것 | 판정 방법 |
| --- | --- | --- |
| 같은 KV policy의 B ↔ C | recurrence를 통제한 backend 구현 정확성 | 독립 실행의 8개 logits·argmax와 C 실행의 all-boundary/all-layer same-invocation context shadow |
| 같은 KV policy의 A ↔ B | two-pass→packed-online recurrence 영향 | PPL/NLL 변화, 구현 판정과 분리 |
| 같은 KV policy의 A ↔ C | recurrence+backend 복합 전파 | 진단값으로만 보존, 구현 판정에 사용하지 않음 |
| HTP FP16 KV ↔ HTP TQ4-LM-WHT KV | 4-bit KV 압축에 따른 모델 품질 변화 | PPL·생성 token 등, Qwen3-4B 최종 실행 |

첫 비교가 통과해도 TQ4가 FP16과 같은 출력을 낼 필요는 없습니다. 반대로 FP16 대비
TQ4 품질 변화만으로 HTP Attention 구현의 정오를 판정하지 않습니다.
`same-invocation shadow`는 동일한 실제 Query와 동일 cache를 CPU oracle과 HTP op에
동시에 넣어 한 호출의 수치 차이를 격리합니다. end-to-end 비교는 그 작은 차이가
다음 layer와 다음 token의 TQ4 code 선택을 거치며 누적되는 효과까지 포함합니다.

## Qwen3-1.7B 빠른 smoke

실기기 조건은 SM-S948N / SM8850 / V81, Qwen3-1.7B 28 layer,
M=16 prefill + M=1 decode 2회입니다. HTP KV append와 HTP Attention을 함께 사용하고,
동일 rpcmem cache 조건의 CPU Attention 실행과 비교했습니다.
여기서 FP16/TQ4는 **KV policy**이며, projection·MLP·LM head는 기존 1.7B
`all_w16a16_per_row_v1` HTP artifact를 사용했습니다.

| KV policy | same-invocation 최악 relative RMS / 최소 cosine | end-to-end 최악 relative RMS / 최소 cosine | argmax | 판정 |
| --- | ---: | ---: | ---: | --- |
| FP16 | `1.49e-6 / 1.000000` | `0.0209 / 0.99987` | `100.00%` | smoke PASS |
| TQ4-LM-WHT | `1.61e-6 / 1.000000` | `7.359 / -0.0558` | `77.78%` | end-to-end FAIL |

두 policy 모두 84 Attention 호출이 84 graph execute로 처리됐고 CPU fallback은
없었습니다. FP16은 고정 smoke threshold(relative RMS 3% 이하, cosine 99.95% 이상,
normalized max-absolute error 4% 이하, argmax 99% 이상)를 통과했고 실제 argmax는
100%였습니다.

TQ4는 같은 invocation 안의 CPU oracle과 HTP op가 매우 가깝지만, 독립 실행의 짧은
end-to-end 비교는 누적 전파 gate를 통과하지 못했습니다.
first-divergence 진단에서는 layer-0 `CURRENT_PACKED` cache가 byte-exact였고 최초
float-bit 차이는 prefill layer 0 row 1, 최초 packed-index 변화는 layer 1 token 2의
인접 code 선택이었습니다. 이는 codebook-boundary amplification과 일치하지만,
quantization 직전 rotated scalar가 없어 실제 boundary crossing은 직접 증명되지
않았습니다. 이 행은 4B 품질 판정을 대신하지 않습니다.

근거:

- [FP16 smoke comparison](../benchmarks/qwen3-1.7b-phase4-fp16-smoke-comparison.json)
- [TQ4 smoke diagnostic](../benchmarks/qwen3-1.7b-phase4-tq4-smoke-comparison.json)
- [TQ4 first-divergence diagnostic](../benchmarks/qwen3-1.7b-phase4-tq4-first-divergence.json)

## Phase 4C 계측 결과

아래 수치는 같은 1.7B M=16 + 2×M=1 짧은 실행에서 현재 HVX/per-layer-slice
구현에 DSP timer를 켠 결과입니다. profile graph는 stage counter의 경쟁을 피하기
위해 단일 slice로 실행하므로 canonical 4B 성능이나 비계측 production TPOT가
아닙니다.

| KV policy | TTFT | TPOT | token/s | Attention 호출 / graph execute | persistent 등록 / 재등록 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 7.264 s | 7.393 s | 0.135 | 84 / 84 | 124 / 0 |
| TQ4-LM-WHT | 9.324 s | 8.124 s | 0.123 | 84 / 84 | 248 / 0 |

DSP fused-op 내부 시간 비중은 다음과 같습니다.

| KV policy | K load/decode | V load/decode | QK | softmax | PV | normalize |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 22.64% | 22.81% | 19.78% | 14.74% | 7.37% | 7.30% |
| TQ4-LM-WHT | 42.17% | 42.20% | 5.78% | 4.03% | 2.04% | 2.31% |

현재 TQ4 profile에서는 K/V load·decode가 계측 DSP 시간의 약 84.37%입니다. 이
표는 최적화 우선순위를 보여 주지만 “HTP가 CPU보다 빠르다” 또는 “TQ4가 FP16보다
빠르다”는 결론을 지지하지 않습니다.

근거:

- [FP16 instrumented profile](../benchmarks/qwen3-1.7b-phase4-fp16-profile.json)
- [TQ4 instrumented profile](../benchmarks/qwen3-1.7b-phase4-tq4-profile.json)

## Qwen3-4B 최종 acceptance

Phase 2/3 대표 모델인 Qwen3-4B의 대상 geometry는 36 layer, Query/KV head 32/8,
head dimension 128, `chunk_size=128`, 1,024 tokens입니다. 최소 요구 조건을 다음처럼
고정합니다.

1. FP16과 TQ4 각각에서 같은 packed-online recurrence의 B↔C backend gate
2. A↔B recurrence-only PPL/NLL과 A↔C 복합 진단을 backend verdict와 분리
3. 모든 layer에서 one-layer/all-head 1회 dispatch, persistent plane 재등록 0
4. CPU fallback, dense KV materialization, KV-output/full-cache staging 0
5. FP16/TQ4 각각의 PPL과 FP16 대비 TQ4 품질 차이 기록
6. fail-closed negative control, mid-execute 실패·동일 graph 재시도와 evidence SHA 보존

세 arm 모두 HTP linear와 HTP append, rpcmem cache를 사용합니다.

현재 source의 FP16/TQ4 A/B/C 결과는 다음과 같습니다. 이 표의 판정은 B↔C만
사용하며 A↔B는 recurrence 진단입니다.

| KV policy | A CPU two-pass | B CPU packed-online | C HTP packed-online | A→B | B→C | B↔C rel-RMS / cosine / norm max-abs / argmax | 판정 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FP16 | 9.9623108 | 9.9620323 | 9.9634090 | -0.00280% | +0.01382% | `0.01091 / 0.99995 / 0.00400 / 100.00%` | **PASS** |
| TQ4-LM-WHT | 10.9299883 | 11.0363961 | 11.9063688 | +0.97354% | +7.88276% | `1.07729 / 0.69225 / 0.39723 / 95.21%` | **FAIL** |

기존 A↔C receipt는 recurrence+backend 복합 진단으로 보존합니다.

| KV policy | A PPL | C PPL | A→C | rel-RMS | cosine | normalized max-abs | argmax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 9.9623 | 9.9634 | +0.011% | 0.0204 | 0.99980 | 0.0081 | 99.90% |
| TQ4-LM-WHT | 10.9300 | 11.9064 | +8.933% | 1.6127 | 0.33458 | 0.4362 | 95.21% |

두 policy의 세 arm은 HTP linear 2,024회, HTP append 288회/graph 4,608회로
실행됐고 C의 HTP Attention은 288회/graph 288회입니다. CPU fallback·dense KV
materialization·KV staging·plane 재등록은 0회이고 persistent attention registration은
FP16 77, TQ4 155입니다.

두 C 실행 모두 sequence length `128,256,…,1024`의 8개 boundary와 36 layer의
Cartesian product, 총 288회 packed-online CPU shadow를 실행했습니다. FP16/TQ4의
최악 rel-RMS는 `1.54e-6`/`1.35e-6`, 최소 cosine은 모두 `1.0`, normalized max-abs는
`3.37e-6`/`3.51e-6`로 op-local gate를 통과했습니다. 그럼에도 TQ4 독립 B↔C 실행은
rel-RMS `1.077`, cosine `0.692`, argmax `95.21%`, PPL `+7.883%`로 end-to-end gate를
실패했습니다. 이는 작은 local 수치 차이가 뒤이은 TQ4 재양자화 경계를 거치며
증폭되는 현상과 일치하지만 정확한 증폭 원인을 하나로 확정하지 않습니다. 임계값은
완화하지 않았습니다.

별도 fault-enabled binary의 실기기 gate에서는 실제 HTP graphExecute 성공 뒤 결과
publication 전에 실패를 주입했습니다. FP16/TQ4 모두 application context·metrics·KV,
downstream·commit·fallback이 불변이었고, 같은 live prepared graph에서 session 생성과
persistent 재등록 0회로 재시도해 CPU reference와 일치했습니다. production binary에는
compile guard로 fault hook이 없습니다.

file-backed KV를 현재 A/B/C와 같은 4B stage의 joint HTP 경로에 전달한 negative
control은 rpcmem 준비 단계에서 non-OK로 종료됐고 commit, attention, logits, CPU
fallback은 발생하지 않았습니다. authoritative 판정과 모든 하위 SHA는
[Qwen3-4B Phase 4 receipt](../benchmarks/qwen3-4b-phase4-htp-attention.json), 대조군은
[negative-control receipt](../benchmarks/qwen3-4b-phase4-negative-control.json)에
보존합니다. 실패·재시도 근거는
[fault/retry receipt](../benchmarks/phase4_attention_fault_retry_receipt.json)에
보존합니다. 6개 A/B/C raw log·metrics·NLL trace와 manifest/build/stage/plan은
[durable positive evidence](../benchmarks/qwen3-4b-phase4-positive-evidence.json)에
압축 보존했습니다. HVX vectorization은 구현했지만 추가 성능 tuning은 correctness
판정과 분리해 후속 benchmark로 기록합니다.

## 코드와 도구

- ABI와 descriptor: `device/turboquant_custom_op_api.h`
- production adapter: `device/tq_decode_attention_htp.cpp`
- FP16/TQ4 fused V81 op: `device/tq_decode_attention_fused_op.cpp`
- all-head QNN graph: `device/tq_htp_decode_attention_model.cpp`
- full-model dispatch: `device/runtime/turboquant_full_model.cpp`
- build, same-policy comparison과 profile parser: `scripts/turboquant_adapter.py`

foundation probe 재현은 다음 명령을 사용합니다.

```bash
bash scripts/validation/attention_foundation.sh all
```

production adapter build, comparison과 profile receipt 생성 인자는 다음 도움말에서
확인할 수 있습니다.

```bash
python scripts/turboquant_adapter.py build-adapter --help
python scripts/turboquant_adapter.py compare --help
python scripts/turboquant_adapter.py parse-profile --help
```
