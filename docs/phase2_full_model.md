# Phase 5: Qwen3-4B/1.7B 전체 모델 graph 변환 및 S26 배포

이 경로는 단일 decoder layer 하네스를 선택한 Qwen3 모델의 전체 decoder layer와
LM head로 확장합니다. 대표 baseline은 Qwen3-4B이고, Qwen3-1.7B도 같은 명령의
`--model Qwen/Qwen3-1.7B`와 별도 `--artifact-dir`로 유지합니다. 실행 중 호스트는
모델 연산에 참여하지 않습니다. S26 CPU가 embedding,
RMSNorm, RoPE, TurboQuant attention/KV cache, residual과 elementwise MLP를 실행하고,
S26 HTP가 모든 projection/MLP와 LM head를 선택한 FP16, W8A16 또는 W16A16 graph로
실행합니다.

현재 Phase 2 S26 기본 profile은 activation calibration이 필요 없는
`all_fp16_v1`입니다. `all_w16a16_per_row_v1`을 포함한 A16 profile은 양자화
비교를 위해 그대로 지원합니다.

## 고정된 실행 계약

- 대표 모델: `Qwen/Qwen3-4B`, pinned revision, decoder layer 36개
- 호환 모델: `Qwen/Qwen3-1.7B`, pinned revision, decoder layer 28개
- linear encoding: 기본 FP16은 calibration 없음; A16 profile만 pinned WikiText-2
  `train`의 4B 32개 독립 sequence(1.7B는 16개)를 사용
- evaluation: 같은 pinned dataset의 `test`; A16 calibration과 겹치면 즉시 실패
- shape: prefill `M=16`, decode `M=1` 두 step
- decoder graph: `36 layers × 7 linears × 2 shapes = 504`
- LM head graph: `2 shapes`
- 합계: 이름이 서로 다른 QNN graph 506개
- context: decoder layer 4개씩 9 shard(각 최대 56 graph)와 LM-head shard 1개
- 기대 HTP 호출: `(36 × 7 + 1) × 3 steps = 759`
- KV commit: `36 layers × 3 steps = 108`, 최종 committed length 18
- Native KV API: `tq_custom_op_current_packed_v1`
- dispatch: `tq_kv_append_cpu` + `tq_decode_attention_cpu`

지원하는 HTP weight profile은 다음과 같습니다. KV policy의 FP16/TurboQuant 선택은
이 표와 독립적입니다.

| profile | Q/K/V | O projection | MLP | LM head | activation calibration | 상태/용도 |
| --- | --- | --- | --- | --- | --- | --- |
| `all_fp16_v1` | FP16 | FP16 | FP16 | FP16 | 불필요 | **기본값** |
| `all_w8a16_per_row_v1` | W8A16 | W8A16 | W8A16 | W8A16 | 필요 | 기존 대조군 |
| `qkv_w16a16_rest_w8a16_per_row_v1` | W16A16 | W8A16 | W8A16 | W8A16 | 필요 | mixed-precision 원인 분리 |
| `all_w16a16_per_row_v1` | W16A16 | W16A16 | W16A16 | W16A16 | 필요 | 양자화 비교 baseline |

Artifact는 기존 DLC hardlink 재사용을 위해 W8→mixed→all-W16 순서로 만들 수
있습니다. 정확도 실험은 반대로 all-W16부터 시작하여 mixed, all-W8 순서로
weight quantization을 늘립니다. 이때 profile 비교는 동일 KV policy, evaluation
token, QAIRT/V81 target과 A16 transport를 유지해야 합니다.

FP16 profile은 IEEE FP16 graph boundary를 직접 사용하므로 activation scale·offset을
정하지 않습니다. A16 profile은 native runner가 각 linear 입력 row를 abs-max
1로 정규화한 뒤 출력을 같은 row scale로 복원합니다. held-out activation 표본은
QAIRT가 이 QNN A16 input/output의 asymmetric min-max scale·offset을 정할 때
사용합니다(`calibration_range_guard=2.0`). 이는 `tq4-lm-wht` KV quantizer가
calibration을 요구한다는 뜻이 아닙니다.

`chunk_ppl_128` artifact의 held-out train calibration은 각 source sequence를
`sample_index % 8` 위치에 배정합니다. 따라서 128-token graph는 position 0의
첫 chunk만이 아니라 1024-token 실행의 8개 chunk 위치를 모두 포함합니다.
이는 TurboQuant calibration이 아니라 QNN A16 graph-boundary 범위를 정하기
위한 것으로, WikiText-2 test 평가 입력과는 계속 분리됩니다.

전체 순서는 다음과 같습니다.

```text
S26 CPU  token IDs → BF16 embedding
  ├─ layer 0..35
  │    CPU RMSNorm
  │    HTP q/k/v projection (profile별 FP16 또는 W8/W16-A16)
  │    CPU q/k norm + RoPE
  │    CPU TQ_KV_APPEND → cache-only TQ_DECODE_ATTENTION
  │    application KV sequence commit
  │    HTP o projection (profile별 FP16 또는 W8/W16-A16)
  │    CPU residual + RMSNorm
  │    HTP gate/up projection (profile별 FP16 또는 W8/W16-A16)
  │    CPU SiLU(gate) * up
  │    HTP down projection (profile별 FP16 또는 W8/W16-A16)
  │    CPU residual
  └─ CPU final RMSNorm → HTP LM head (profile별 FP16 또는 W8/W16-A16) → logits
```

한 native 프로세스가 10개 SM8850 offline context를 먼저 모두 불러오고, static CPU
tensor와 36-layer KV cache를 준비한 뒤 graph 실행을 시작합니다. 호스트
activation 파일이나 `qnn-net-run` subprocess를 사용하지 않습니다. context binary는
read-only file-backed `mmap`으로 전달되고 QNN context/graph handle이 살아 있는 동안
mapping과 FD도 유지됩니다. 역직렬화 뒤 clean file page에는 `MADV_DONTNEED`를 적용해
상주 RSS를 줄입니다. 각 QNN context는 persistent-binary config와 512 MiB
memory-limit hint로 생성하며, HTP는 준비된 context에서 현재 필요한 graph로 lazy
switching합니다.

두 CPU operation은 향후 HTP kernel과 같은 공개 POD/function-pointer 계약을 사용합니다.
K/V payload와 metadata는 하나의 application-owned allocation을 공유하고, CPU용과 HTP용
cache를 따로 만들지 않습니다. 현재 token까지 먼저 pack한 뒤 attention이 같은 cache만
읽는 `CURRENT_PACKED` 의미, commit 책임과 Phase 3/4 교체 방법은
[Native custom-op 호환 API](phase2_custom_op_api.md)에 정의되어 있습니다.

## 사전 준비

모델과 WikiText dataset은 미리 로컬 cache에 내려받아야 합니다. export는 네트워크
fallback 없이 pinned revision만 엽니다. QAIRT는 `--sdk-root`, `$QNN_SDK_ROOT`, 또는
`~/qairt/<version>` 중 최신 버전에서 찾고, DLC builder Python은 기본
`~/qnn-venv/bin/python`을 사용합니다. Android NDK는 `$ANDROID_NDK_ROOT` 또는
`--ndk-root`로 지정합니다.

```bash
source venv/bin/activate
export PYTHONPATH="$PWD/src"
```

## 1. 전체 모델 export와 선택적 QNN A16 calibration 수집

```bash
python scripts/turboquant_full_model.py export
```

기본 `all_fp16_v1` export는 BF16 모델을 한 번만 적재하여 embedding과 선택한
모델의 모든 layer에 대한
7개 linear weight,
norm/rotation/codebook 상수를 기록하고 activation capture는 건너뜁니다. A16 profile을
명시한 경우에만 실제 full-forward activation을 기록합니다. 그 표본은 QNN A16 graph
encoding에만 사용하며 첫 평가 입력을 재사용하지 않습니다.
dataset 이름/config/revision/split, Arrow 파일 SHA-256, 원문·token SHA-256과 source
index가 manifest에 남고 calibration/evaluation 교집합은 fail-closed입니다.

calibration forward도 device runner와 같은 `CURRENT_PACKED` 순서를 사용합니다. 즉 각
layer에서 현재 K/V를 cache에 먼저 append한 뒤, attention이 별도의 exact-current
operand 없이 그 cache를 읽어 다음 linear의 activation을 만듭니다. 이 의미는
structured A16 Phase 5 manifest schema 4의 최상위와 calibration provenance 양쪽에
`tq_custom_op_current_packed_v1`로 기록됩니다.

기본 artifact 위치는 `.phase2_full_model/qwen3-4b-all-fp16-v81`입니다. 1.7B를 선택하면
`.phase2_full_model/qwen3-1.7b`를 사용합니다. 기존 artifact를 다시
만들 때만 `--force`를 사용합니다.

> 현재 legacy W8 manifest는 schema 3, structured A16 manifest는 schema 4,
> calibration-free FP16 manifest는 schema 5이며 DLC build/context receipt는
> schema 3입니다. 그보다 오래된
> exact-current artifact는 호환되지 않으므로 `export --force`부터 다시 생성해야
> 합니다. 기존 stage도 새 manifest/plan hash 검증에 실패합니다.

## 2. 정밀도 profile 파생과 DLC 빌드

```bash
python scripts/turboquant_full_model.py build
```

기본 export artifact는 calibration-free `all_fp16_v1`입니다. A16 양자화 비교는
별도 artifact에 profile을 명시하여 생성합니다.

```bash
python scripts/turboquant_full_model.py export \
  --artifact-dir .phase2_full_model/qwen3-4b-all-w16a16-v81 \
  --linear-profile all_w16a16_per_row_v1
python scripts/turboquant_full_model.py build \
  --artifact-dir .phase2_full_model/qwen3-4b-all-w16a16-v81
```

FP16 graph는 static weight와 input/output 모두 native IEEE FP16이어야 합니다.
A16 graph는 profile에 따라 static weight의 output-row axis 0별 signed symmetric
int8 또는 int16과 native uFxp16 input/output을 가져야 합니다. W16 graph는
SM8850/V81에서 검증한 `--restrict-quantization-steps "-0x8000 0x7F7F"` 계약도
포함합니다. DLC inspection이 dtype, shape, scale/offset, weight axis와 scale 수를
확인합니다. build receipt에는 raw weight, 선택적인 QNN A16 calibration, builder,
converter/quantizer SDK, 옵션 hash와 KV attention semantic ABI가 들어갑니다. raw
weight나 calibration의 bytes/SHA가 export manifest와 다르면 새 receipt로 승인하지
않고 빌드 전에 실패합니다.

4B 기본 프로필의 506개 graph 빌드는 시간과 저장 공간을 많이 사용합니다.
`chunk_ppl_128` 프로필은 고정 M=128 shape 하나만 사용하므로 253개입니다.
`derive-precision`은
정밀도 계약이 같은 DLC/static/calibration을 hardlink하고 달라진 graph만 다시
빌드하도록 manifest를 만듭니다. 각 성공 graph 뒤 manifest와 receipt를 원자적으로
갱신하므로, 정상 receipt와 DLC hash가 남아 있으면 재실행 시 그 graph를 재사용합니다.

4B `chunk_ppl_128`의 calibration-free FP16 artifact를 기존 검증된 BF16
weight/static에서 파생한 실측은 DLC 253개 25분 43초, context 10개 55초, stage
구성 약 2분입니다. 기존 A16의 모델 적재·static export·32-sequence activation
capture를 합친 export 구간은 약 1시간 54분이었습니다. FP16은 activation capture를
생략하지만, 위 시간은 static 재사용 결과이므로 완전한 cold export 시간으로
해석하지 않습니다.

## 3. SM8850 offline context 구성

```bash
python scripts/turboquant_full_model.py context \
  --artifact-dir .phase2_full_model/qwen3-4b-all-fp16-v81
```

`qnn-context-binary-generator`가 `--htp_socs sm8850`과 raw client-buffer I/O로
4B는 9개 decoder shard와 1개 LM-head shard를 생성합니다(1.7B는 7+1개).
이후 context utility inventory가
각 shard의 정확한 graph 이름과 개수뿐 아니라 `socModel=87`, `dspArch=81`을
확인합니다. DLC, generator, backend 또는 옵션 hash, KV attention semantic ABI가
바뀌면 이전 context receipt를 재사용하지 않습니다.

## 4. 최소 Android stage 생성

Windows `adb.exe`가 읽을 수 있는 `/mnt/c` 아래에 stage를 만듭니다.

```bash
python scripts/turboquant_full_model.py stage \
  --artifact-dir .phase2_full_model/qwen3-4b-all-fp16-v81 \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/qwen3-4b-all-fp16-v81 \
  --remote-dir /data/local/tmp/turboquant-qwen3-4b-all-fp16-v81
```

stage 전에 평가 input ID SHA와 embedding/final norm 및 선택한 모델의 모든 CPU static
descriptor bytes/SHA를 원본과 다시 비교합니다. 선언된 static payload만 복사하며,
calibration, 평가 reference activation, raw linear weight, DLC, `qnn-net-run`,
`libQnnModelDlc.so`는 포함하지 않습니다. 포함되는 것은 다음뿐입니다.

- ARM64 native full-model runner와 실행 plan
- 입력 token ID 및 BF16 embedding/CPU static tensor
- 모델 크기에 맞는 offline context binary(4B 10개, 1.7B 8개)
- `libQnnHtp.so`, V81 Stub/Skel, HTP Prepare와 QNN System runtime

stage 전체 파일 hash, source manifest, C++ runner와 public custom-op header의 통합 source
identity 및 plan hash는
`stage_provenance.json`에 기록됩니다.
`full_model.plan`도 `kv_attention.abi=tq_custom_op_current_packed_v1`을 포함하며,
native runner가 이 값을 요구하므로 예전 plan을 새 binary와 수동 조합해 실행할 수 없습니다.

## 5. S26 배포·실행·pull 검증

```bash
/mnt/c/adb/adb.exe devices

python scripts/turboquant_full_model.py run \
  --artifact-dir .phase2_full_model/qwen3-4b-all-fp16-v81 \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/qwen3-4b-all-fp16-v81 \
  --adb /mnt/c/adb/adb.exe \
  --remote-dir /data/local/tmp/turboquant-qwen3-4b-all-fp16-v81
```

대용량 context/embedding push가 중단된 경우에는 다음처럼 재개합니다.

```bash
python scripts/turboquant_full_model.py run \
  --artifact-dir .phase2_full_model/qwen3-4b-all-fp16-v81 \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/qwen3-4b-all-fp16-v81 \
  --adb /mnt/c/adb/adb.exe \
  --remote-dir /data/local/tmp/turboquant-qwen3-4b-all-fp16-v81 \
  --resume-remote
```

재개 모드는 원격 파일을 무조건 신뢰하지 않습니다. 원격 inventory에서 예상 밖 파일을
제거하고, 현재 stage SHA-256과 일치하는 파일만 재사용하며, 누락·변경 파일을 부모
디렉터리별로 개별 push한 뒤 전체 원격 stage hash를 다시 검증합니다. 원격 stage root나
그 하위에 symlink·FIFO 같은 비정규 entry가 있으면 재개를 거부하고 clean run을 요구합니다.

`run`은 push 전에 stage provenance와 모든 staged byte를 다시 검사합니다. 이후 한 PID에서
모델별 context와 graph를 모두 준비한 다음 manifest에서 다시 계산한 HTP graph 및 layer KV
transition을 순서대로 실행해야 합니다. 4B 기본 프로필은 10개 context, 506개 graph,
759개 HTP 호출과 108개 KV transition입니다. `HOST_FALLBACK` marker, 다른 PID, 누락·중복 graph,
잘못된 layer/KV state, context 준비 전 실행은 실패입니다.

prefill 및 두 decode logits를 pull하여 각각 `[16,vocab]`, `[1,vocab]`, `[1,vocab]`
float32이고 모두 finite인지 검사합니다. 전체-layer KV cache도 pull해 모든 layer의 committed
length가 18인지 ABI 수준에서 다시 확인합니다. 성공 시 다음 파일이 남습니다.

- artifact의 `device_run.log`
- artifact의 `device_phase5_metrics.json`
- stage와 같은 상위 디렉터리의 `<stage 이름>-outputs/*_logits.f32`
- stage와 같은 상위 디렉터리의 `<stage 이름>-outputs/tq_cache.bin`

이 단계는 전체 모델의 실행 경계와 출력 유효성을 확인하는 smoke/correctness 기반입니다.
perplexity, 생성 품질, latency, token/s, peak memory와 CPU↔HTP 복사량의 최종 기준선은
다음 실기기 correctness·성능 측정 단계에서 별도로 산출해야 합니다.

## 현재 FP16 / all-W16A16 실기기 측정 상태

대표 Qwen3-4B artifact를 S26 Ultra(SM8850/V81)의 `chunk_ppl_128` 프로필로
실행한 결과는 다음과 같습니다.

| 항목 | 결과 |
| --- | ---: |
| resident graph / HTP 호출 | `253 / 2024` |
| layer KV transition | `288` |
| host fallback | `false` |
| FP16 transport / A16 saturation | direct IEEE FP16, calibration 없음 / A16 input·output `0` |
| file-backed context mmap | `10` |
| 기본 `all_fp16_v1`의 FP16 / TQ4 PPL | `9.9623108 / 10.9299883` |
| 비교 `all_w16a16_per_row_v1`의 FP16 / TQ4 PPL | `10.0002767 / 11.7211343` |

FP16 / W16A16 manifest file SHA-256은 각각
`b14ac0bbe9c9f24553d5e83f8b399f48374609ab0643a9d16987cbd567329284`와
`9cddf3edd5c31c4a78112d212a3ce241d9f25c3747ef298e9c046693d8e483ba`입니다.
이 표는 전체 graph의 실기기 배포와 실행이 측정됐다는 증거입니다. 출력 정확도가
원 BF16 모델과 bit-exact라는 뜻은 아닙니다. Phase 3 HTP append와의 전체-buffer
byte parity 및 PPL 보존은 별도 receipt
`benchmarks/qwen3-4b-s26-fp16-phase23-baseline.json`과
`benchmarks/qwen3-4b-phase3-kv-append-final.json`에 기록합니다. 이전 1.7B 기본
프로필의 394 graph/591 HTP 호출 결과는 M=16/M=1 shape regression으로 보존합니다.
