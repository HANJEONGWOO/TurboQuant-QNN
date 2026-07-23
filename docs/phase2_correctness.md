# Phase 6: S26 end-to-end correctness 검증

Phase 6는 Phase 5에서 만든 Qwen3-1.7B W8A16 graph 394개와 SM8850 context 8개를
다시 빌드하지 않고, 그 온디바이스 실행 결과를 pinned BF16 reference와 수치적으로
비교합니다. 단순히 실행이 끝났거나 logits가 finite라는 사실만으로는 성공하지 않습니다.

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

고정 수치 기준은 각 S26 실행을 **동일 KV policy의 host BF16 reference**와 비교할 때
적용합니다. FP16↔TurboQuant 상호 비교의 cosine/RMS/argmax는 압축 영향을 보여 주는
진단값입니다. Native API는 현재 K/V도 먼저 cache에 저장하는 `CURRENT_PACKED` 계약이므로
prefill부터 policy 차이가 생길 수 있습니다. 구조 gate는 decode에서 실제 policy 효과가
관측되는지 확인합니다.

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
- 네 case 모두 수치 gate를 통과한 경우에만 최상위 `passed`가 `true`

`KV commit` 또는 최종 sequence length만 맞는 것은 과거 cache를 읽었다는 증거가 아닙니다.
검증기는 실제 FP16 load 및 TurboQuant decode 지점에서 기록된 `KV_PRIOR_READ`를 요구합니다.
이 marker는 이전 step의 위치만 계수합니다. 현재 step을 포함한 전체 cache read는 Phase 7의
`cpu_attention_logical_read_bytes`에서 별도로 계수합니다.

## 사전 조건

먼저 Phase 5의 export, W8A16 build, context 생성과 Android stage 준비가 완료되어야 합니다.

```bash
source venv/bin/activate
export PYTHONPATH="$PWD/src"

python scripts/phase2_full_model.py export
python scripts/phase2_full_model.py build
python scripts/phase2_full_model.py context
python scripts/phase2_full_model.py stage \
  --stage-dir /mnt/c/tq-full-model-stage
```

기본 Phase 5 artifact는 `.phase2_full_model/qwen3-1.7b`, Phase 6 artifact는
`.phase2_correctness/qwen3-1.7b`입니다. Phase 6 manifest는 Phase 5 manifest, graph/context
receipt와 stage의 SHA-256에 연결됩니다. Phase 5 artifact를 변경했다면 이전 reference나
device output을 재사용하지 않고 다시 생성해야 합니다.

## 1. 독립 reference 생성

```bash
python scripts/phase2_correctness.py reference --force
```

`reference`는 로컬 cache의 pinned Qwen3-1.7B BF16 모델과 pinned WikiText-2 `test` split을
사용합니다. Phase 5 calibration의 `train` sample과 text/token hash가 겹치면 실패합니다.
두 KV policy 각각에 대해 teacher layer output, final logits와 greedy token sequence를 만들고,
모든 파일의 shape, dtype, byte 수와 SHA-256을 correctness manifest에 기록합니다.
reference도 `TQ_KV_APPEND → TQ_DECODE_ATTENTION` 순서와 `CURRENT_PACKED` 의미를 사용합니다.
이 변경 전 생성된 schema 1 reference는 재사용할 수 없으며 `reference --force`로 다시
생성해야 합니다.

이 reference는 S26에서 회수한 결과나 W8A16 graph output으로 만들지 않습니다. reference
tensor는 device stage에도 포함되지 않습니다. 따라서 같은 잘못된 device 결과를 정답으로
복사해 비교하는 순환 검증을 방지합니다.

## 2. S26 실행과 즉시 검증

먼저 연결된 기기가 S26 Ultra인지 확인합니다.

```bash
/mnt/c/adb/adb.exe devices

python scripts/phase2_correctness.py run \
  --stage-dir /mnt/c/tq-full-model-stage \
  --adb /mnt/c/adb/adb.exe
```

기존 `device_index.json`을 의도적으로 교체하는 재실행에만 `run --force`를 추가합니다.
기본적으로 원격 Phase 5 runtime은 SHA-256이 일치하는 파일만 재사용합니다. clean push가
필요하면 `--no-resume-remote`를 사용합니다.

`run`은 stage와 reference provenance를 다시 검사한 뒤 네 case를 실행합니다. 각 case는 fresh
output directory와 fresh cache를 사용합니다. 원격 파일은 실행 전 exact inventory와 SHA-256으로
확인하며 symlink, FIFO, 예상 밖 파일과 이전 run의 stale output을 허용하지 않습니다.

Teacher run은 각 step의 `layer_000`부터 `layer_027` hidden과 logits를 기록합니다. Greedy run은
prefill의 마지막-row argmax를 시작으로 직전 예측 token을 다음 M=1 graph 입력으로 되먹임하고,
그 recurrence를 device log에서 다시 확인합니다. 두 cache는 완료 후 pull하여 storage contract와
28개 layer의 최종 sequence length도 검사합니다.

## 3. 저장된 결과 재검증

기기를 다시 실행하지 않고 동일 reference와 pull된 산출물을 재검증하려면 다음 명령을 사용합니다.

```bash
python scripts/phase2_correctness.py verify
```

`verify`는 파일 이름만 신뢰하지 않습니다. correctness manifest에 고정된 Phase 5 source hash,
run identity, reference/device descriptor와 실제 byte의 SHA-256을 다시 계산하고, log event 순서,
cache read, layer/logits metric, argmax 및 greedy feedback을 처음부터 재검사합니다.

기본 경로가 아닌 artifact를 사용할 때는 모든 subcommand에 Phase 5 artifact와 correctness artifact
override를 함께 지정해야 합니다. 실제 option 이름은 `--help`에서도 확인할 수 있습니다.

```bash
python scripts/phase2_correctness.py reference \
  --phase5-artifact-dir /path/to/phase5 \
  --artifact-dir /path/to/phase6 \
  --force

python scripts/phase2_correctness.py verify \
  --phase5-artifact-dir /path/to/phase5 \
  --artifact-dir /path/to/phase6 \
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
- `phase6_metrics.json`: layer/logits/argmax/generation/cache-policy 비교와 최종 gate

`phase6_metrics.json`의 최상위 `passed`가 `true`이고 네 case 각각도 통과해야 Phase 6가
완료된 것입니다. 실행이 끝났더라도 layer 하나, decode 하나, policy 하나 또는 generation
feedback 하나라도 실패하면 Phase 6는 **미완료**입니다. threshold를 낮추거나 실패 case를
제외해서 완료로 기록하면 안 됩니다.

`.phase2_correctness/`와 `/mnt/c` stage/pull 디렉터리는 생성 산출물이며 Git에서 제외합니다.
reference tensor, context binary, cache, logits, device log와 metrics를 커밋하지 않습니다. 커밋 대상은
검증 코드, 테스트와 문서뿐입니다.

Phase 6는 end-to-end 수치 정확성 검증입니다. latency, token/s, peak RSS, CPU↔HTP copy와 전력은
Phase 7 성능 기준선의 범위이며 이 gate에 포함되지 않습니다.
