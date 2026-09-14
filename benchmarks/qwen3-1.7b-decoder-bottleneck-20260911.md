# Qwen3-1.7B Decoder 병목 진단 — 2026-09-11

QNN profile과 짝을 이루는 비프로파일 기준값은 **TTFT 17.796초, TPOT 0.744020초(1.344 token/s)**이다. 이후 최종 native 재확인 값은 17.324초/0.753440초이며 아래 별도 절에 기록했다. 상세 QNN profile에서는 Encode-and-Append + Attention과 MLP의 node cycle work가 가장 컸다. 다만 cycle 비중은 지연시간 비중이 아니며, warmup과 본 측정의 큰 TTFT 차이는 아직 설명되지 않았다. 이 보고서는 새 최적화의 성능 비교가 아니라 다음 조사 대상을 찾는 진단이다.

## 조건과 검증

- S26 Ultra/SM-S948N, SM8850, QAIRT 2.48.0.260626, Qwen3-1.7B, FP16 linear, TQ4-LM-WHT, `CURRENT_PACKED`.
- `decoder-layer-fused-encode-attention`, HVX reconstruction, prefill reuse, FAST 비활성. 기존 context binary 16개를 변경하지 않았다.
- Decode 우선 retention: graph 4개/context, decode context 7개; batched/eager mem registration. Capacity 1,024.
- Prompt 128 tokens → 생성 128개: prefill 출력 1개 + M=1 decode 출력 127개. Warmup은 별도 3개 출력 1회, 본 측정은 조건별 1회.
- 시작 기준 AP≤35°C, 배터리≤32.5°C, 표면≤34°C. 같은 시작 기준이 실행 중 클록·전원 상태까지 같다는 뜻은 아니다.
- 비프로파일/profile의 모델·prompt·context·native·op package가 동일하다. 128개 생성 token 및 최종 KV 30,279,680 bytes가 byte-exact이고, 별도 3-output 진단의 모든 logits·token·최종 KV도 byte-exact이다. 이번 진단에서 WikiText PPL은 재측정하지 않았다.

## QNN profile과 짝을 이루는 비프로파일 기준값

| 항목 | 측정값 |
|---|---:|
| TTFT: token ID 준비 이후 첫 token 선택까지, setup 제외 | 17.796429초 |
| TPOT: 127회 M=1 decode 평균 | 744.019563 ms/token |
| TPOT p50 / p95 | 751.883 / 793.184 ms/token |
| 생성 속도: 127 / decode 소요시간 | 1.344051 token/s |
| 본 측정 Graph 호출 | Prefill 30회 + decode 3,810회 |

아래 네 구간은 같은 비프로파일 decode 127개 출력의 host wall timer로 계산했다. Integrated graph에는 28개 layer 전체가 들어간다. Graph timer는 순수 NPU 연산 시간이 아니라 동기식 `graphExecute` 호출 구간이다.

| Decode 시간 구간 | 평균 ms/token | TPOT 비중 |
|---|---:|---:|
| Integrated decoder graph 28회 | 657.808206 | 88.4128% |
| LM head graph 1회 | 76.111117 | 10.2297% |
| Final norm graph 1회 | 5.333312 | 0.7168% |
| 위 graph timer 밖의 처리 | 4.766927 | 0.6407% |
| 합계 | 744.019563 | 100% |

자료원: 비프로파일 `native.log`의 본 측정 `AR_TOKEN` 127개. 마지막 행의 graph 밖 시간을 dispatch 비용으로 해석하면 안 된다. CPU 시간 역시 graph wall에 더할 수 없다.

## QNN node cycle work: 본 측정만

> 자료원: `qnn-128/profile.log`, type 3003 아래 type 404 leaf node. Prefill 28회, decode 3,556회의 integrated graph; 각 invocation에 독립 tree 1개, node 29개, 미분류 work 0. LM head/final norm은 이 상세 profile 범위 밖이다. 백분율 분모는 해당 phase의 leaf cycle 합이며 **TPOT 비중이나 예상 가속률이 아니다**.

| Node 분류 | Prefill cycle work 비중 | M=1 decode cycle work 비중 |
|---|---:|---:|
| Encode-and-Append + Attention | 50.392051% | 46.893155% |
| MLP: gate/up/down + SiLU·Multiply | 21.030153% | 35.223178% |
| Q/K/V/O Projection | 0.266790% | 8.009204% |
| 기타 norm/RoPE/residual | 24.417344% | 7.484273% |
| Cast/reshape 및 Input/Output node | 3.893662% | 2.390191% |
| 미분류 | 0% | 0% |
| Cycle work 합 | 8,295,741,796 | 46,021,453,198 |

MLP를 더 나누면 decode에서 up 9.783501%, gate 8.352932%, down 8.339708%, SiLU·Multiply 8.747036%이다. Prefill에서는 SiLU·Multiply 단독이 전체 work의 19.526104%를 차지한다. 즉 MLP를 projection만으로 보거나, prefill 문제를 attention만으로 설명하면 빠지는 부분이 있다.

SDK 문서는 병렬 op 실행 때문에 detailed cycle을 µs로 직접 변환할 수 없다고 명시한다. 노드 cycle 비중과 위 host wall 표의 비중을 서로 곱해 커널별 실행시간으로 추정하지 않는다.

## 별도 관측: QNN SDK 시간과 resource event

> 자료원: 같은 `qnn-128/profile.log`의 본 측정만 합산. 각 값은 SDK가 보고한 독립·중첩 가능 관측치이며, 아래 행들을 합해서 실행시간을 만들 수 없다. µs event만 초로 환산했다. 기본 관측 수는 prefill 28회, decode 3,556회이다.

| SDK event | Prefill 관측 합(초) | Decode 관측 합(초) |
|---|---:|---:|
| Host RPC | 13.609888 | 116.459717 |
| HTP RPC | 13.496399 | 101.937168 |
| Accelerator: wait/resource acquisition 포함 | 12.722590 | 68.415906 |
| Accelerator: wait/resource acquisition 제외 | 12.692230 | 67.096781 |
| Initial VTCM acquire | 0.078068 | 10.434836 |
| Resource power-up | 0.370957 | 1.815447 |
| Load-binary host RPC | 0.386688 (28회) | 미보고 |
| Graph deinit host RPC | 0.572914 (28회) | 미보고 |

- SDK yield count는 두 phase 모두 0이었다. HVX thread 수는 매 graph 8개로 보고됐다. 호출별 thread 수를 합산해 동시 thread 수로 해석하지 않는다.
- Prefill에서는 실제 load/deinit 이벤트가 보인다. Decode 미보고는 eviction·재로딩이 절대 없다는 증명이 아니다. Application `context_reprepare=0` 또한 SDK 내부 상주를 보증하지 않는다.
- Host RPC−accelerator 차이를 dispatch, memory, idle로 배분할 근거는 없다. Queue/preprocess/postprocess 및 linting wait/overlap event도 이 profile에는 없다.
- SDK retention은 우선순위이며 메모리 압박 시 retained graph도 unload될 수 있다. `memory_limit_hint`의 nonzero 값은 switching 활성화이지 지정된 MB 예산이 아니다.

## CPU·메모리·준비 비용

| 비프로파일 본 측정의 계측 항목 | Prefill 1회 | M=1 decode 127회 |
|---|---:|---:|
| Process CPU user + system | 1.751733초 | 4.056531초 |
| `/proc` storage read bytes | 1,755,492,352 B | 72,753,152 B |
| 계측된 hidden load/copy 대상 | 1,048,576 B | 1,040,384 B |
| FP16→FP32 logits 변환 대상(FP32 크기) | 77,791,232 B | 77,183,488 B |

CPU 사용 시간은 host thread의 CPU 소비량이며 HTP/driver 전체 사용량이 아니다. Storage read는 저장장치 I/O이고 DRAM 트래픽이 아니다. Copy·변환 값은 native가 shape와 수행 경로로 계측한 논리적 byte 수이며, read+write bus traffic 총량이 아니다. 전체 실행(warmup 포함)에서 `intermediate_copies`, `staging_copies`, 별도 append/attention input/output copy byte 카운터는 모두 0이었다. 이는 위 hidden load나 logits 변환까지 없다는 뜻은 아니다.

- Setup 65.768048초 중 integrated mem registration 61.036063초, 누적 등록 114,996개. `eager`이므로 invocation 중 신규 등록은 0개이며 registration 시간은 TTFT 밖 setup에 포함된다. 이 보고서는 rolling 모드의 성능 재측정이 아니다.
- Process RSS sample peak: prefill 2,253,572 KiB, decode 2,215,076 KiB(1초 간격). Lifetime HWM은 2,273,592 KiB. DSP/시스템 전체 메모리나 정확한 순간 최대치를 뜻하지 않는다.

## 아직 설명되지 않은 차이와 다음 조사

| 동일 프로세스의 Prefill TTFT | Warmup | 본 측정 |
|---|---:|---:|
| 비프로파일 | 5.009323초 | 17.796429초 |
| QNN detailed profile | 4.874783초 | 19.011192초 |

QNN prefill leaf cycle 합은 warmup 8.791B에서 본 측정 8.296B로 감소했지만, SDK accelerator-excluding-wait 관측은 2.762초에서 12.692초로 증가했다. 관측된 load/deinit 시간만으로 TTFT 증가 전체를 설명할 수 없다. 실행 중 HTP clock/power/resource 상태를 분리 계측하지 않았으므로 DVFS·전원·메모리가 원인이라고 확정하지 않는다.

QNN profile을 켠 본 측정 TPOT는 1.043110초였다(비프로파일 0.744020초). Event collection 합은 prefill 0.009543초, decode 2.371230초로 별도 집계했다. Profile create/free와 SDK 내부 계측 영향은 완전히 분리되지 않았으므로 이 차이를 최적화 성능이나 순수 profiler 비용으로 제시하지 않는다.

다음 조사 우선순위:

1. **Encode-and-Append + Attention 내부**: encode, unpack/reconstruction, QK, softmax, PV의 실제 시간을 분리한다. 현재는 합쳐진 node work만 확인됐다.
2. **MLP와 SiLU·Multiply**: decode projection들과 prefill SiLU를 구분해 조사한다. 높은 cycle work가 곧 같은 비율의 latency 절감 가능성을 뜻하지는 않는다.
3. **전원·클록·resource 상태와 LM head**: warmup→본 측정 TTFT 차이를 설명할 관측을 확보하고, 별도로 확인된 LM head 76.111 ms/token을 조사한다.

내부 custom-kernel stage timer는 아래 실기기 진단 실패로 **HARDWARE_DIAGNOSTIC_BLOCKED** 상태다. 유효한 stage 시간 결과는 없으며, QNN node work 분석과 구분해야 한다. 단일 측정이므로 통계적 우열, 전력량, 새로운 PPL 결과를 주장하지 않는다.

## 별도 확인: 최종 native의 비프로파일 control

아래 값은 `final-control-128`의 새 실행이며 앞선 QNN 표의 수치를 교체하지 않는다. Native SHA가 `782a30d1…`에서 `a6b46bfc…`로 변경됐다. Captured source 차이는 `device/tq_kv_append_htp.cpp`의 opt-in diagnostic logger 추가 한 파일이며, 이 control에서는 진단 logging을 켜지 않았다.

- 기존과 모델·prompt·16개 context·op package·측정 설정·thermal 시작 기준이 동일하다. Retention 4×7 decode, batched/eager 등록도 그대로다.
- Warmup 및 생성 128개 token/최종 KV가 기존과 byte-exact이다. 같은 최종 native로 별도 실행한 `final-control-diag`의 3개 logits/token/KV도 이전 진단과 byte-exact이다.
- 단일 측정의 소폭 차이를 속도 향상이나 회귀로 판정하지 않는다. 앞선 cycle/SDK event/overhead 표는 원래 native-identical QNN pair의 결과로 유지한다.

| 최종 native control 항목 | 측정값 |
|---|---:|
| TTFT / TPOT 평균 | 17.324157초 / 753.440220 ms/token |
| Integrated decoder 28개 graph | 666.282905 ms/token |
| LM head / Final norm graph | 77.119138 / 5.228942 ms/token |
| 위 graph timer 밖의 처리 | 4.809236 ms/token |
| Setup / 그중 integrated 등록 | 65.114502초 / 60.504572초 |
| 누적 integrated 등록 / invocation 중 등록 | 114,996개 / 0개 |

Warmup TTFT 4.955967초 → 본 측정 17.324157초의 설명되지 않은 차이도 지속된다. 내부 FARF stage 분석은 이 control 결과에 포함되지 않는다. 새 원본 SHA와 최종 native/source identity는 receipt의 `final_source_control_recheck`에 별도 결합했다.

## 내부 stage 계측: 구현은 있으나 실기기 진단 미완료

- Timer·엄격 parser·FARF-v2 수집 경로는 기본 비활성인 실험 기능이다. **QNN의 5개 work category 분석은 완료됐지만 encode/unpack/QK/softmax/PV별 실측은 완료되지 않았다.**
- 최종 `farf-v2-diag`는 native rc=1로 종료됐다. Prefill layer 0–4의 QNN 실행은 성공했으나 layer 5에서 deserialize/execute 오류 5005가 발생했다. 앞선 준비 구간에도 mapping 8003 및 persistent weights buffer 할당 실패/1002가 기록됐다.
- `kernel.log`는 0 bytes이며 수집 receipt는 `success=false`, record 0개다. Collector 자체 stderr는 없지만, 이는 수집 성공을 뜻하지 않는다. `metrics.json`과 유효한 내부 stage 결과는 생성되지 않았고 전체 logits/token/KV gate에도 도달하지 못했다.
- Diagnostic package와 `.farf` 파일, native, 원본 로그, settings, 수집 receipt의 SHA를 모두 결합했다. 이 시도는 FARF 전달을 위해 ADSP 검색 경로 구분자도 `:`에서 문서화된 `;`로 바꿨으므로 단일 변수 latency 실험이 아니다.
- Logging/relay 설정 문제와 resource 상태·계측 영향의 인과관계는 분리하지 못했다. 이전 `shared-kernel-diag`에도 mapping 8003 경고가 있었으므로 **FARF가 할당 실패를 유발했다고 단정하지 않는다.**
- 이전 `kernel-diag`, `logger-kernel-diag`, `shared-kernel-diag`도 내부 marker를 하나도 수집하지 못했다. 특히 이전 `kernel-diag/metrics.json`의 존재는 내부 stage 계측 완료의 증거가 아니다. 기존 결과는 보존하되 이 범위의 성공 결과로 사용하지 않는다.
- 다음 진단은 작은 독립 DSP logging canary가 적절하다. 이번 실패 이후 full-model timer 재시도는 중단했다.
- 실패 이후 기존 HVX package·최종 native로 실행한 `post-diagnostic-control`은 rc=0, integrated graph 84회/전체 graph 90회를 통과했고, 3개 logits/token/최종 KV가 `final-control-diag`와 byte-exact이었다. **Ordinary 실행 경로의 수치 정상 동작 확인일 뿐**, warmup 없는 3-output 진단의 시간을 새로운 TTFT/TPOT 결과로 사용하지 않는다. 이 smoke가 내부 계측 blocker를 해결한 것도 아니다.

프로젝트 전체 검증 결과는 1,254 passed / 8 skipped / 69 subtests passed로 보고됐으며 기존 immutable manifest는 유지됐다. 이 테스트 결과가 미완료인 내부 stage 하드웨어 계측을 대신하지는 않는다.

## 증거

- [기계 판독 receipt](qwen3-1.7b-decoder-bottleneck-20260911.json): 원본 로그·settings·token·KV SHA, native/source/package/context identity, 정확한 합계와 범위.
- [외부 전체 QNN 보고서](/mnt/d/TurboQuant-QNN/stages/decoder-profile-20260911.dtcdS3/report-qnn.json): 149,226,105 bytes, SHA-256 `ed92068c6d0557027bef457bff64b38adb4af8b780af89ca3f58c0dd969f1a7f`. 큰 invocation 원본은 저장소에 넣지 않았다.
- 원본 디렉터리: 위 외부 보고서와 같은 위치의 `unprofiled-128`, `qnn-128`; logits 검증은 `qnn-diag-v2`와 이전 `kernel-optimization-20260911.2qnQzV/hvx-final-diag`이다.
- SDK 근거: `QnnHtpProfile.h`의 event 3001–3012 및 QAIRT `htp_backend.html`의 Detailed/Linting Profiling, Multi-Graph Switching 설명. 파일 경로·SHA는 receipt에 기록했다.
