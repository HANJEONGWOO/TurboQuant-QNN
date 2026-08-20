# Phase 7: S26 실기기 성능 기준선

Phase 7은 Phase 5의 Qwen3-1.7B all-W16A16 전체 모델 runtime을 S26 Ultra에서 직접
계측합니다. 호스트 PyTorch 시간이나 x86 HTP 에뮬레이터 시간은 실기기 기준선으로
사용하지 않습니다.

현재 Phase 6의 host-W16A16 대 S26 deployment gate가 통과하지 않았으므로 이 단계의 결과는
`accuracy_qualified=false`인 **잠정 성능 기준선**입니다. 성능 artifact가 구조적으로
완전하다는 사실은 모델 정확도가 승인됐다는 뜻이 아닙니다.

Phase 7의 공식 accuracy qualification 입력은
`.phase2_correctness/qwen3-1.7b-all-w16a16-v81/phase6_deployment_metrics.json`입니다. 이 파일은
`validate_deployment_qualification()`으로 fail-closed 검증한 뒤 `passed`를 그대로
`accuracy_qualified`에 반영합니다. BF16 비교용 `phase6_metrics.json`은 품질 진단으로만
남으며 Phase 7의 공식 accuracy gate가 아닙니다.

## 기본 측정 프로토콜

- device: `SM-S948N`, SoC `SM8850`
- model: pinned `Qwen/Qwen3-1.7B`
- batch: 1
- prefill: 16 token
- decode: greedy M=1, 기본 8 token
- KV: S26 CPU 소유 `tq4-lm-wht`
- linear/LM head: S26 HTP all-W16A16
- 반복: 기본 3개의 독립 process-cold run
- clock: native `std::chrono::steady_clock`, nanosecond 정수
- percentile: 표본을 정렬한 nearest-rank p50/p95

각 run은 같은 stage/context를 사용하지만 새 PID에서 context를 다시 적재하고 fresh cache를
만듭니다. 따라서 model-load/TTFT 변동을 포함하는 process-level 기준선입니다. 한 PID에서
여러 request를 처리하는 production steady-state server throughput과 혼동하면 안 됩니다.

## 실행

native 계측 코드가 바뀌었으므로 context/DLC를 다시 만들 필요는 없지만 Android stage의
runner와 provenance는 다시 생성해야 합니다.

```bash
source venv/bin/activate
export PYTHONPATH="$PWD/src"

python scripts/turboquant_full_model.py stage \
  --artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81 \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/tq-full-model-stage-all-w16a16-v81 \
  --remote-dir /data/local/tmp/turboquant-phase2-all-w16a16-v81 --force

python experiments/history/phase2/scripts/performance.py run \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/tq-full-model-stage-all-w16a16-v81 \
  --phase6-deployment-artifact-dir .phase2_correctness/qwen3-1.7b-all-w16a16-v81 \
  --adb /mnt/c/adb/adb.exe \
  --measured-runs 3 --decode-steps 8 --force

python experiments/history/phase2/scripts/performance.py verify \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/tq-full-model-stage-all-w16a16-v81 \
  --phase6-deployment-artifact-dir .phase2_correctness/qwen3-1.7b-all-w16a16-v81
```

배포는 stage SHA-256이 같은 4 GiB context/static 파일을 재사용하고 바뀐 runner만 다시
전송할 수 있습니다. clean push가 필요한 경우에만 `--no-resume-remote`를 사용합니다.

## 지표의 정확한 의미

| 지표 | 측정 경계 |
| --- | --- |
| model loading | native `main()` 진입부터 CPU asset 적재, page touch, QNN runtime/context 적재와 graph inventory 완료까지 |
| TTFT | prefill embedding 시작부터 첫 logits argmax 준비까지; logits 파일 저장 제외 |
| TPOT | 각 M=1 decode embedding 시작부터 argmax 준비까지 |
| token/s | 모든 측정 decode token 수 / decode step 시간 합계 |
| CPU attention | Q/K norm·RoPE, KV append, 현재 token을 포함한 cache-only score/value 계산, application commit의 native wall time |
| HTP projection/MLP | synchronous QNN `graphExecute()` 호출 wall time |
| CPU boundary | float32→QNN uFxp16 client-buffer 준비와 uFxp16→float32 복원 시간 및 논리 payload byte |
| KV memory | mmap/file reserved byte와 현재 token에 해당하는 active packed payload byte를 분리 |
| peak RAM | `/proc/self/status`의 `VmHWM`; CDSP/HTP remote memory 전체를 포함한다고 볼 수 없음 |

`graphExecute()`에는 backend scheduling, QNN 내부 staging/전송, context switching, HTP 실행과
output 동기화가 함께 들어갈 수 있습니다. 현재 QNN API 경로에서는 실제 DMA/FastRPC 시간이나
hardware bus traffic을 따로 관측할 수 없으므로 이를 0으로 기록하지 않고 `unobserved`로
표시합니다. CPU boundary byte 역시 RAW client-buffer의 논리 payload이지 실제 bus traffic이
아닙니다.

`cpu_attention_total_ns`는 Q/K 전처리 직전부터 append/attention dispatch와 application
commit이 반환할 때까지의 바깥 wall time입니다. 다섯 component는 그 구간의 핵심 계산만
분리해 잰 값이므로 합계가 total보다 작을 수 있습니다. 차이는 ABI descriptor/argument 검증,
dispatch, context 준비와 결과 검증 같은 실제 runtime overhead이며 total에서 제외하지
않습니다.

TurboQuant cache의 현재 durability 계약은 layer commit에서 동기식 `MS_SYNC`를 수행합니다.
Phase 7은 이 시간을 attention 계산과 분리해 기록하지만, TTFT/TPOT에는 실제 현재 runtime
비용으로 포함합니다. 향후 volatile/deferred persistence 최적화와 비교할 때 이 기준을 유지해야
합니다.

`cpu_attention_logical_read_bytes`는 `CURRENT_PACKED` attention이 실제로 읽은 모든 logical
K/V vector를 포함합니다. 따라서 prefill도 0이 아니며 16-token prefill에서는 query row별
causal 길이 `1+...+16`을, M=1 decode에서는 현재 token을 포함한 전체 sequence length를
계수합니다. `KV_CACHE_SUMMARY prior_*`는 이전 step에서 commit된 과거 위치만 세는 별도의
correctness 증거이므로 두 값은 같지 않습니다.

## 열과 전력

측정 중 device monotonic uptime과 함께 Android thermal status, HAL temperature, 읽을 수 있는
thermal zone/CDSP cooling state를 보조 telemetry로 저장합니다. host와 S26의 wall clock은 서로
다를 수 있으므로 절대 시각을 latency 계산에 사용하지 않습니다.

USB adb가 연결된 상태의 battery current는 충전기·배터리 사이의 net 값이며 S26 전체 전력이나
HTP 전력이 아닙니다. 이런 조건에서는 raw battery 값만 보존하고 `power_available=false`로
기록합니다. 논문용 전력 수치는 wireless adb로 USB를 분리하거나 외부 전력계를 사용하고 idle
baseline을 빼서 별도로 측정해야 합니다.

## 완료 조건과 산출물

Phase 7에는 임의 성능 threshold를 두지 않습니다. 다음 구조 조건을 모두 만족하면
`complete=true`입니다.

- 모든 measured run이 S26/SM8850 한 PID 안에서 prefill 1회와 decode 8회를 완료
- step마다 HTP graph 197회(28×7 linear + LM head)와 CPU attention 28회 계측
- 양수인 TTFT/TPOT와 정확한 token/s 재계산
- model-load, HTP/CPU/boundary/KV/RSS marker coverage와 단위 일치
- stage, runner, Phase 5 manifest, Phase 6 deployment qualification, log와 telemetry SHA-256 검증
- host fallback 및 관측하지 않은 내부 copy를 0으로 주장하는 기록이 없음

기본 artifact는 `.phase2_performance/qwen3-1.7b-all-w16a16-v81`이며 index, 집계 metrics, run별 native log와
telemetry JSON을 포함합니다. 생성 artifact는 Git에 커밋하지 않습니다.
