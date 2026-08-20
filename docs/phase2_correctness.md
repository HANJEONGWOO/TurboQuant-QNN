# Phase 6: S26 end-to-end correctness 검증

Phase 6는 Phase 5에서 만든 Qwen3-1.7B QNN A16 graph 394개와 SM8850 context
8개를 다시 빌드하지 않고, 그 온디바이스 실행 결과를 동일 KV policy의
Host W16A16 graph-boundary oracle과 수치적으로 비교합니다. 현재 primary device
baseline은 모든 linear와 LM head가 W16A16인
`all_w16a16_per_row_v1`입니다. Pinned Host BF16 reference는 원 모델 대비
quality 진단과 평가 입력 고정에만 사용하며 deployment `passed`에는 반영하지
않습니다. 단순히 실행이 끝났거나 logits가 finite라는 사실만으로는 성공하지
않습니다.

검증 대상은 다음 네 case입니다.

| KV cache | token 입력 | 목적 |
| --- | --- | --- |
| FP16 | teacher | 같은 평가 token을 사용한 layer/logits 직접 비교 |
| `tq4-lm-wht` | teacher | 현재 token을 포함한 압축 KV를 읽는 layer/logits 직접 비교 |
| FP16 | greedy | 직전 argmax가 다음 decode 입력으로 돌아가는지 검증 |
| `tq4-lm-wht` | greedy | 압축 KV를 사용한 실제 greedy feedback 검증 |

각 case는 prefill 16 token과 M=1 decode 8회를 실행합니다. `teacher`와 `greedy`를
혼동하면 안 됩니다. Teacher-forced run은 reference와 device가 항상 같은 token history를
사용하므로 tensor를 직접 비교할 수 있습니다. Greedy run은 device가 예측한 token을 실제
다음 입력으로 사용하며, reference와 history가 갈라진 이후의 logits끼리는 같은 입력에 대한
결과가 아니므로 생성 token 일치율과 exact prefix로 평가합니다.

## 고정된 통과 기준

Phase 6 threshold는 실기기 결과를 본 뒤 낮출 수 없는 고정 계약입니다.

| 항목 | 기준 |
| --- | ---: |
| 각 row의 cosine | 0.99 이상 |
| 각 row의 relative RMS | 0.15 이하 |
| teacher argmax 일치율 | 0.95 이상 |
| greedy token 일치율 | 0.90 이상 |

cosine과 relative RMS는 prefill/decode별 최종 logits뿐 아니라 28개 decoder layer의
완성된 residual output에 대해 row별로 계산합니다. 전체 tensor를 한 번에 flatten한 평균값만
사용하지 않으므로 특정 token 또는 layer의 큰 오류가 정상 row에 가려지지 않습니다. reference와
device 양쪽의 NaN/Inf, 0-norm 또는 degenerate logits, shape·dtype·파일 크기 불일치는 threshold와
관계없이 실패합니다.

고정 수치 기준은 각 S26 실행을 **동일 KV policy의 Host W16A16 oracle**과
비교할 때 적용합니다. FP16↔TurboQuant 상호 비교와 BF16↔W16A16 비교의
cosine/RMS/argmax는 각각 압축 영향과 원 모델 대비 수치 변화 진단값입니다.
Native API는 현재 K/V도 먼저 cache에 저장하는 `CURRENT_PACKED` 계약이므로
prefill부터 policy 차이가 생길 수 있습니다. 구조 gate는 decode에서 실제 policy
효과가 관측되는지 확인합니다.

여기서 BF16은 호스트 reference model의 계산 dtype이고, W16A16은 S26 HTP graph의
weight/activation 정밀도입니다. FP16과 `tq4-lm-wht`는 다시 별도의 KV-cache
정책입니다. 세 축을 하나의 quantization 설정으로 해석하면 안 됩니다.

판정과 품질 해석은 다음 두 축으로 분리합니다.

```text
model-quality diagnostic:
  Host BF16 + 동일 KV policy
    ↔ Host W16A16 graph-boundary emulator + 동일 KV policy

deployment compatibility gate:
  Host W16A16 graph-boundary emulator + 동일 KV policy
    ↔ S26 all-W16A16 + 동일 KV policy
```

그 뒤 `qkv-W16 / 나머지 W8 → all-W8A16` 순서로 weight quantization을
위치별로 적용합니다. QNN linear W8은 TurboQuant KV 알고리즘의 일부가 아닙니다.
Host emulator는 공개되지 않은 HTP accumulator/requantization을 재현하지 않는
graph-boundary oracle이므로, 이 gate의 통과는 원 BF16 모델 또는 HTP 내부와
bit-exact하다는 뜻이 아닙니다.

다음 구조 조건도 모두 만족해야 합니다.

- `fp16`, `tq4-lm-wht`와 `teacher`, `greedy` 네 case가 각각 정확히 한 번 존재
- prefill 뒤 decode 8회를 token 하나씩 실행
- 모든 decode와 28개 layer에서 과거 K/V의 실제 load 횟수 및 byte 수가 계약과 일치
- 모든 layer checkpoint, logits, predicted token 파일의 정확한 inventory와 SHA-256 일치
- greedy run에서 직전 `TOKEN_PREDICTION`이 다음 `TOKEN_FEEDBACK`과 정확히 일치
- FP16과 TurboQuant가 서로 다른 cache path, inode, ABI 및 storage dtype을 사용
- append 뒤 attention이 현재 K/V의 별도 dense operand 없이 application-managed cache만 읽음
- decode에서 적어도 한 logits 또는 layer checkpoint가 달라 실제 policy 전환이 관측됨
- context/weights가 상주한 뒤 한 S26 PID에서 실행되고 host fallback이 없음
- 네 matched W16A16 case 모두 수치 gate를 통과한 경우에만 deployment
  최상위 `passed`가 `true`

`KV commit` 또는 최종 sequence length만 맞는 것은 과거 cache를 읽었다는 증거가 아닙니다.
검증기는 실제 FP16 load 및 TurboQuant decode 지점에서 기록된 `KV_PRIOR_READ`를 요구합니다.
이 marker는 이전 step의 위치만 계수합니다. 현재 step을 포함한 전체 cache read는 Phase 7의
`cpu_attention_logical_read_bytes`에서 별도로 계수합니다.

## 사전 조건

먼저 Phase 5의 export, 정밀도 profile build, context 생성과 Android stage 준비가
완료되어야 합니다. 아래는 현재 primary all-W16A16 artifact 기준 명령입니다.

```bash
source venv/bin/activate
export PYTHONPATH="$PWD/src"

python scripts/turboquant_full_model.py build \
  --artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81
python scripts/turboquant_full_model.py context \
  --artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81
python scripts/turboquant_full_model.py stage \
  --artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81 \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/tq-full-model-stage-all-w16a16-v81 \
  --remote-dir /data/local/tmp/turboquant-phase2-all-w16a16-v81
```

기본 CLI 경로는 여전히 W8 대조군인 `.phase2_full_model/qwen3-1.7b`와
`.phase2_correctness/qwen3-1.7b`입니다. all-W16A16 비교에서는 각각
`.phase2_full_model/qwen3-1.7b-all-w16a16-v81`와
`.phase2_correctness/qwen3-1.7b-all-w16a16-v81`를 명시해야 합니다. Phase 6
manifest는 Phase 5 manifest, graph/context receipt와 stage의 SHA-256에 연결됩니다.
Phase 5 artifact를 변경했다면 이전 reference나 device output을 재사용하지 않고 다시
생성해야 합니다.

## 1. 독립 BF16 quality diagnostic 생성

```bash
python experiments/history/phase2/scripts/correctness.py reference \
  --phase5-artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81 \
  --artifact-dir .phase2_correctness/qwen3-1.7b-all-w16a16-v81 \
  --threads 8 --force
```

`reference`는 로컬 cache의 pinned Qwen3-1.7B BF16 모델과 pinned WikiText-2
`test` split을 사용합니다. Phase 5의 held-out `train` sample은 QNN A16 encoding
calibration용이며, reference의 text/token hash가 그것과 겹치면 실패합니다.
두 KV policy 각각에 대해 teacher layer output, final logits와 greedy token
sequence를 만들고, 모든 파일의 shape, dtype, byte 수와 SHA-256을 correctness
manifest에 기록합니다. 이 artifact는 Host W16A16 oracle의 독립 평가 입력과
원 모델 quality 진단을 제공하지만, BF16↔S26 수치는 deployment gate에 들어가지
않습니다. Reference도 `TQ_KV_APPEND → TQ_DECODE_ATTENTION` 순서와
`CURRENT_PACKED` 의미를 사용합니다.

현재 device index와 Host W16A16 manifest가 evaluation token/run identity를 이
BF16 manifest SHA-256에 결합하므로 BF16 artifact 자체는 provenance 입력으로
계속 필요합니다. 이는 BF16 numerical pass/fail을 deployment boolean에 사용하는
것과는 구분됩니다.

이 reference는 S26에서 회수한 결과나 W8A16/W16A16 graph output으로 만들지
않습니다. reference tensor는 device stage에도 포함되지 않습니다. 따라서 같은
잘못된 device 결과를 정답으로 복사해 비교하는 순환 검증을 방지합니다.

## 1A. Host W16A16 graph-boundary deployment oracle

Phase 5 all-W16A16 artifact와 위 BF16 평가 입력이 있으면 다음 독립 oracle을
생성합니다.

```bash
python experiments/history/phase2/scripts/w16a16_reference.py generate \
  --phase5-artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81 \
  --phase6-artifact-dir .phase2_correctness/qwen3-1.7b-all-w16a16-v81 \
  --artifact-dir .phase2_host_w16a16/qwen3-1.7b-all-w16a16-v81 \
  --threads 8 --force

python experiments/history/phase2/scripts/w16a16_reference.py verify \
  --phase5-artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81 \
  --phase6-artifact-dir .phase2_correctness/qwen3-1.7b-all-w16a16-v81 \
  --artifact-dir .phase2_host_w16a16/qwen3-1.7b-all-w16a16-v81
```

이 보조 실험은 Phase 5 artifact의 정확한 BF16 weight payload, 197개
QAIRT per-row W16 scale/hash, prefill/decode별 A16 scale·offset과 per-row
absmax transport를 호스트에서 재현합니다. 모든 linear는 W16 Q/DQ weight와 A16
Q/DQ activation을 사용한 FP32 matmul로 계산하고, embedding은 BF16 source
table에서 읽은 뒤 FP32로 전달합니다. FP16 및 `tq4-lm-wht` KV 각각의
teacher/greedy 네 case를 기존 BF16 reference와 같은 24-token 입력으로 실행합니다.

공개되지 않은 HTP accumulator 분할, fixed-point requantization, 내부
rounding/scheduling은 재현하지 못하므로 **HTP bit-exact simulator가 아닙니다**.
목적은 `Host BF16↔Host W16A16`의 model-quality 변화와
`Host W16A16↔S26`의 deployment 차이를 분리하는 것입니다. 생성기의 기존
`host_w16a16_metrics.json`은 두 비교를 함께 기록하는 진단 artifact로 유지하고,
별도 qualification 단계가 W16A16↔S26만 공식 gate로 라우팅합니다.

`--include-device`가 기본값입니다. matching `device_index.json`이 없으면 host-only
diagnostic을 기록하며, 의도적으로 device 비교를 생략할 때는
`--no-include-device`를 사용합니다. 주요 산출물은 다음과 같습니다.

- `host_w16a16_manifest.json`: Phase 5/6 hash binding, 수치 계약, 197개 weight
  scale 검증과 네 case descriptor
- `reference_w16a16/<policy>/<mode>/...`: host W16A16 layer/logits/token
- `host_w16a16_metrics.json`: BF16↔W16A16, 선택적 W16A16↔S26 및 W16A16
  KV-policy 진단

## 2. S26 실행과 즉시 검증

먼저 연결된 기기가 S26 Ultra인지 확인합니다.

```bash
/mnt/c/adb/adb.exe devices

python experiments/history/phase2/scripts/correctness.py run \
  --phase5-artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81 \
  --artifact-dir .phase2_correctness/qwen3-1.7b-all-w16a16-v81 \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/tq-full-model-stage-all-w16a16-v81 \
  --adb /mnt/c/adb/adb.exe \
  --remote-dir /data/local/tmp/turboquant-phase2-all-w16a16-v81 \
  --resume-remote
```

기존 `device_index.json`을 의도적으로 교체하는 재실행에만 `run --force`를 추가합니다.
기본적으로 원격 Phase 5 runtime은 SHA-256이 일치하는 파일만 재사용합니다. clean push가
필요하면 `--no-resume-remote`를 사용합니다.

`run`은 stage와 reference provenance를 다시 검사한 뒤 네 case를 실행합니다. 각 case는 fresh
output directory와 fresh cache를 사용합니다. 원격 파일은 실행 전 exact inventory와 SHA-256으로
확인하며 symlink, FIFO, 예상 밖 파일과 이전 run의 stale output을 허용하지 않습니다.

이 명령은 기존 schema의 `phase6_metrics.json`도 쓰므로 BF16 quality 기준에서
실패 종료할 수 있습니다. 네 device artifact와 `device_index.json`이 완성됐다면
그 종료값은 legacy BF16 진단 결과이며, 아래 W16A16 deployment qualification의
판정이 아닙니다.

Teacher run은 각 step의 `layer_000`부터 `layer_027` hidden과 logits를 기록합니다. Greedy run은
prefill의 마지막-row argmax를 시작으로 직전 예측 token을 다음 M=1 graph 입력으로 되먹임하고,
그 recurrence를 device log에서 다시 확인합니다. 두 cache는 완료 후 pull하여 storage contract와
28개 layer의 최종 sequence length도 검사합니다.

## 3. 동일 W16A16 조건의 공식 deployment 재검증

기기를 다시 실행하지 않고 Host W16A16 oracle과 pull된 S26 산출물을 공식
deployment 조건으로 재검증하려면 다음 명령을 사용합니다.

```bash
python experiments/history/phase2/scripts/w16a16_reference.py verify \
  --phase5-artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81 \
  --phase6-artifact-dir .phase2_correctness/qwen3-1.7b-all-w16a16-v81 \
  --artifact-dir .phase2_host_w16a16/qwen3-1.7b-all-w16a16-v81

python experiments/history/phase2/scripts/deployment_correctness.py evaluate \
  --phase5-artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81 \
  --phase6-artifact-dir .phase2_correctness/qwen3-1.7b-all-w16a16-v81 \
  --deployment-oracle-dir .phase2_host_w16a16/qwen3-1.7b-all-w16a16-v81 \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/tq-full-model-stage-all-w16a16-v81

python experiments/history/phase2/scripts/deployment_correctness.py verify \
  --phase5-artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81 \
  --phase6-artifact-dir .phase2_correctness/qwen3-1.7b-all-w16a16-v81 \
  --deployment-oracle-dir .phase2_host_w16a16/qwen3-1.7b-all-w16a16-v81 \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/tq-full-model-stage-all-w16a16-v81
```

`evaluate`는 원본 payload에서 공식 metrics를 생성하고, `verify`는 같은 계산을
다시 수행한 뒤 저장 JSON과 일치하는지 확인합니다. 두 명령 모두 파일 이름이나
저장된 `passed` 값을 신뢰하지 않습니다. Phase 5 manifest, BF16 input/diagnostic,
Host W16A16 manifest, device index 및 evaluator source hash를 결합하고, device
log/cache/inventory와 payload SHA-256을 다시 검증한 뒤 layer/logits metric,
argmax 및 greedy feedback의 pass를 처음부터 계산합니다. BF16 비교는 pass flag를
제거한 상태로 `bf16_quality_diagnostics`에만 저장됩니다.

기본 경로가 아닌 artifact를 사용할 때는 모든 subcommand에 Phase 5 artifact와 correctness artifact
override를 함께 지정해야 합니다. 실제 option 이름은 `--help`에서도 확인할 수 있습니다.

```bash
python experiments/history/phase2/scripts/correctness.py reference \
  --phase5-artifact-dir /path/to/phase5 \
  --artifact-dir /path/to/phase6 \
  --force

python experiments/history/phase2/scripts/deployment_correctness.py evaluate \
  --phase5-artifact-dir /path/to/phase5 \
  --phase6-artifact-dir /path/to/phase6 \
  --deployment-oracle-dir /path/to/host-w16a16-oracle \
  --stage-dir /path/to/the-same-phase5-stage
```

## 산출물과 실패 해석

수치 gate까지 실행된 경우 Phase 6 artifact에는 provenance, reference descriptor, device log와
성공 또는 실패 metric이 남습니다. native 실행이나 구조 검증이 더 일찍 실패하면 완료된
case의 log만 남을 수 있으므로 오류 메시지가 지시한 첫 실패 artifact부터 확인합니다.
대표 파일은 다음과 같습니다.

- `reference_manifest.json`: immutable source, schedule, threshold와 reference inventory
- `reference/<policy>/...`: host BF16 layer/logits 및 greedy token reference
- `device/cases/<policy>_<mode>/...`: S26에서 pull한 layer/logits, token과 cache
- `device/logs/<policy>_<mode>.log`: 각 case의 실제 실행 marker
- `device_index.json`: 네 case의 log/output/cache descriptor와 실행 provenance
- `phase6_metrics.json`: 기존 BF16↔S26 model-quality 진단
- `phase6_deployment_metrics.json`: Host W16A16↔S26 공식 deployment
  compatibility gate

`phase6_deployment_metrics.json`의 최상위 `passed`가 `true`이고 matched
W16A16 네 case 각각도 통과해야 Phase 6 deployment compatibility가 완료됩니다.
실행이 끝났더라도 layer 하나, decode 하나, policy 하나 또는 generation feedback
하나라도 실패하면 **미완료**입니다. BF16 diagnostic 실패를 official gate에 넣거나,
threshold를 낮추거나, 실패 case를 제외해서 완료로 기록하면 안 됩니다.

## 현재 all-W16A16 측정 결과

### 1,024-token 대표 PPL baseline

Qwen3-1.7B, WikiText-2 raw test의 동일한 1,024 token
(`ae46131c…`)을 `CURRENT_PACKED`, `chunk_size=128`의 8개 causal chunk로
실행했습니다. scored row는 `[128, 128, 128, 128, 128, 128, 128, 127]`이며
1,023개 target을 채점했습니다. KV-cache·Attention 열의 `fp16`과
`tq4-lm-wht`는 KV-cache policy이며 PPL은 낮을수록 좋습니다.

| 실행 환경 | Projection·MLP | KV-cache·Attention | PPL | 같은 환경의 FP16 KV 대비 |
| --- | --- | --- | ---: | ---: |
| Host | Host W16A16 graph-boundary emulator | Host CPU (`fp16`) | 10.70 | 0.00% |
| Host | Host W16A16 graph-boundary emulator | Host CPU (`tq4-lm-wht`) | 17.48 | +63.31% |
| S26 | S26 HTP (`all_w16a16_per_row_v1`) | S26 CPU (`fp16`) | 10.71 | 0.00% |
| S26 | S26 HTP (`all_w16a16_per_row_v1`) | S26 CPU (`tq4-lm-wht`) | 22.96 | +114.35% |

Matching Host emulator도 큰 TQ4 열화를 재현하므로 W16A16 수치 변화와 4-bit
KV/attention 민감도의 결합이 공통 원인이라는 설명은 지지됩니다. 다만 S26 TQ4
PPL은 Host emulator보다 31.37% 높으므로, 이 표만으로 추가 device-path gap이
없다고 판정할 수 없습니다. 이 결과는 Phase 3 differential regression baseline이며,
동일 W16A16 tensor/token gate의 `passed=false`를 변경하지 않습니다. 표보다 정밀한
보존 수치는
[`benchmarks/qwen3-1.7b-s26-w16a16-ppl.json`](../benchmarks/qwen3-1.7b-s26-w16a16-ppl.json)에
보존합니다.

### 24-token BF16 model-quality diagnostic

S26 `all_w16a16_per_row_v1`를 각 KV policy의 독립 Host BF16 reference와
비교한 기존 값은 다음과 같습니다. 원 모델 대비 quality 변화 진단이며 공식
deployment pass/fail에는 반영하지 않습니다.

| case/metric | 측정값 | BF16 quality 진단 |
| --- | --- | --- |
| FP16 teacher hidden cosine 평균 / 최소 | `0.9999089308 / 0.986911267` | 최소 실패 |
| FP16 teacher hidden relative RMS 평균 / 최대 | `0.013112314 / 0.216787336` | 최대 실패 |
| FP16 teacher logits cosine 평균 / 최소 | `0.999868446 / 0.997341627` | 통과 |
| FP16 teacher logits relative RMS 평균 / 최대 | `0.016345279 / 0.191296318` | 최대 실패 |
| FP16 teacher argmax | `23/24 = 0.95833` | 통과 |
| FP16 greedy | `9/9` exact | 통과 |
| TurboQuant teacher hidden 최소 cosine / 최대 relative RMS | `0.229409681 / 1.824333279` | 실패 |
| TurboQuant teacher logits 최소 cosine / 최대 relative RMS | `0.868855965 / 0.805403529` | 실패 |
| TurboQuant teacher argmax | `15/24 = 0.625` | 실패 |
| TurboQuant greedy | `1/9` | 실패 |

### Host W16A16 deployment compatibility 결과

동일 입력으로 생성한 Host W16A16 artifact의 teacher row별 최소 cosine/최대
relative RMS와 token 일치율은 다음과 같습니다. BF16↔W16A16 행은 비판정
quality 진단이고, W16A16↔S26 행은 공식 deployment gate입니다.

| 비교 | KV | hidden 최소 cosine / 최대 relative RMS | logits 최소 cosine / 최대 relative RMS | teacher argmax | greedy | 역할/판정 |
| --- | --- | --- | --- | ---: | ---: | --- |
| Host BF16 ↔ Host W16A16 emulator | FP16 | `99.12% / 17.49%` | `99.85% / 14.99%` | `23/24` (`95.83%`) | `9/9` (`100.00%`) | quality 진단 |
| Host BF16 ↔ Host W16A16 emulator | TurboQuant | `23.71% / 191.91%` | `89.58% / 50.65%` | `19/24` (`79.17%`) | `4/9` (`44.44%`) | quality 진단 |
| Host W16A16 emulator ↔ S26 | FP16 | `99.93% / 4.41%` | `99.94% / 5.69%` | `24/24` (`100.00%`) | `9/9` (`100.00%`) | deployment 통과 |
| Host W16A16 emulator ↔ S26 | TurboQuant | `66.58% / 79.99%` | `90.37% / 61.41%` | `19/24` (`79.17%`) | `1/9` (`11.11%`) | deployment 실패 |

네 W16A16 case에서 각각 1,773개, 총 7,092개 linear call의 A16 input/output
saturation은 0입니다. FP16 KV의 host W16A16↔S26는 hidden 최소 cosine `99.93%`, 최대
relative RMS `4.41%`로 가까워졌습니다. 반면 host BF16↔host W16A16 변화는
FP16 KV보다 TurboQuant KV에서 크게 증폭됐습니다. 따라서 작은 W16A16
graph-boundary 수치 변화가 4-bit KV와 attention을 거치며 증폭된다는 가설은
지지됩니다.

그러나 host W16A16↔S26 TurboQuant에도 hidden 최대 relative RMS `79.99%`가
남습니다. W16A16 차이 하나만으로 device 결과 전체를 설명할 수는 없습니다.
bit-exact가 아닌 emulator와 HTP 내부 requantization의 작은 차이가 lossy
KV/softmax에서 다시 증폭됐을 가능성도 포함되므로, 이번 결과를 바로 native
버그로 판정하지 않습니다. Native C++ 추가 검증은 이번 작업 범위에서 제외했고,
필요하면 동일 Q/K/V 입력의 packed bytes, norm, 복원 K/V, QK logits를 단계별
비교하는 후속 실험으로 분리합니다.

재현 provenance:

- host W16A16 manifest SHA-256:
  `e86b43dc31f97671955b909095476b9f9fd4fc74fafe5c0dd504f2a402516f7f`
- host W16A16 metrics SHA-256:
  `12495de23856979ed1b7b8543aa03da6d27deb47a3854a0ac5f71972985f3538`

BF16↔S26 FP16 teacher hidden의 최소 cosine과 최대 relative RMS는 모두
`prefill/layer_027` row 0입니다. scratch tensor 분해에서 이 row의 한 채널은 host
BF16 reference의 down-projection outlier `-8640`과 residual `+10176`이 상쇄되어
최종 hidden `1536`이 됐습니다. 즉 큰 중간 항 두 개의 작은 경로 차이가 상쇄 뒤
최종 relative metric에서 크게 보일 수 있습니다. 이는 극값을 설명하는 유력한 수치
진단이지만, 아직 특정 RoPE/RMSNorm/HTP 구현 버그 또는 다른 단일 원인으로 확정한
결과는 아닙니다. 이 BF16 row 진단은 deployment pass에 반영하지 않습니다.

공식 `phase6_deployment_metrics.json.passed=false`입니다. 동일 W16A16 조건의
FP16 teacher/greedy는 통과했지만 TurboQuant teacher/greedy가 실패했습니다.
Phase 5에서 394 graph, 591 HTP 호출,
`host_fallback=false`, native A16 saturation counter 0, context mmap 8개와
5.250 GiB high-water mark를 확인한 것과 Phase 6 통과 여부는 별개입니다.

재현 provenance:

- Phase 5 manifest SHA-256:
  `5080aad4917e0fc134d3640fdaf0d53a4bf0a529ab8aa3b62fb07b668086b084`
- reference manifest SHA-256:
  `4769c2448460b7423b2816a9425fb195a1b41820a7b0f4ca10704f6d06554a79`
- Legacy BF16 diagnostic metrics SHA-256:
  `d1547db02206444fcb72ce745a0f3989f398b0a72e94874df4ba01d5378bab66`
- W16A16 deployment metrics SHA-256:
  `77c4c9018bf94037a5700a744e3f7b0a2e9f09a29579b0c181f04bc9d9345a0f`

`.phase2_correctness/`, `.phase2_host_w16a16/`와
`/mnt/d/TurboQuant-QNN/stages/`의 stage/pull 디렉터리는 생성 산출물이며
Git에서 제외합니다. reference tensor, context binary, cache, logits, device log와
metrics를 커밋하지 않습니다. 커밋 대상은 검증 코드, 테스트와 문서뿐입니다.

Phase 6는 end-to-end 수치 정확성 검증입니다. latency, token/s, peak RSS, CPU↔HTP copy와 전력은
Phase 7 성능 기준선의 범위이며 이 gate에 포함되지 않습니다.
