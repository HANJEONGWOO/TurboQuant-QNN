# Phase 5: Qwen3-1.7B 전체 모델 graph 변환 및 S26 배포

이 경로는 단일 decoder layer 하네스를 Qwen3-1.7B의 28개 layer와 LM head로
확장합니다. 실행 중 호스트는 모델 연산에 참여하지 않습니다. S26 CPU가 embedding,
RMSNorm, RoPE, TurboQuant attention/KV cache, residual과 elementwise MLP를 실행하고,
S26 HTP가 모든 projection/MLP와 LM head를 W8A16 graph로 실행합니다.

현재 코드는 배포 및 fail-closed 검증 경로를 구현한 것입니다. 실제 S26에서 끝까지
통과했다는 성능·정확도 결과는 `run` 성공 로그와 pull된 산출물로 별도 확인해야 합니다.

## 고정된 실행 계약

- 모델: `Qwen/Qwen3-1.7B`, pinned revision, decoder layer 28개
- calibration: pinned WikiText-2 `train`, 기본 4개 표본
- evaluation: 같은 pinned dataset의 `test`, calibration과 겹치면 즉시 실패
- shape: prefill `M=16`, decode `M=1` 두 step
- decoder graph: `28 layers × 7 linears × 2 shapes = 392`
- LM head graph: `2 shapes`
- 합계: 이름이 서로 다른 W8A16 graph 394개
- context: decoder layer 4개씩 7 shard(각 56 graph)와 LM-head shard 1개
- 기대 HTP 호출: `(28 × 7 + 1) × 3 steps = 591`
- KV commit: `28 layers × 3 steps = 84`, 최종 committed length 18
- Native KV API: `tq_custom_op_current_packed_v1`
- dispatch: `tq_kv_append_cpu` + `tq_decode_attention_cpu`

전체 순서는 다음과 같습니다.

```text
S26 CPU  token IDs → BF16 embedding
  ├─ layer 0..27
  │    CPU RMSNorm
  │    HTP q/k/v projection
  │    CPU q/k norm + RoPE
  │    CPU TQ_KV_APPEND → cache-only TQ_DECODE_ATTENTION
  │    application KV sequence commit
  │    HTP o projection
  │    CPU residual + RMSNorm
  │    HTP gate/up projection
  │    CPU SiLU(gate) * up
  │    HTP down projection
  │    CPU residual
  └─ CPU final RMSNorm → HTP LM head → logits
```

한 native 프로세스가 8개 SM8850 offline context를 먼저 모두 불러오고, static
CPU tensor와 28-layer mmap KV cache를 상주시킨 뒤 graph 실행을 시작합니다.
호스트 activation 파일이나 `qnn-net-run` subprocess를 사용하지 않습니다.
8개 context binary의 bytes는 실행이 끝날 때까지 S26 프로세스 메모리에 유지됩니다.
각 QNN context는 persistent-binary config와 512 MiB memory-limit hint로 생성하며,
HTP는 상주한 context에서 현재 필요한 graph로 lazy switching합니다.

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

## 1. 전체 모델 export와 held-out calibration 수집

```bash
python scripts/phase2_full_model.py export
```

export는 BF16 모델을 한 번만 적재하여 embedding, 28개 layer의 7개 linear weight,
norm/rotation/codebook 상수와 실제 full-forward activation을 기록합니다. 첫 평가 입력을
calibration으로 재사용하지 않습니다. dataset 이름/config/revision/split, Arrow 파일
SHA-256, 원문·token SHA-256과 source index가 manifest에 남고 calibration/evaluation
교집합은 fail-closed입니다.

calibration forward도 device runner와 같은 `CURRENT_PACKED` 순서를 사용합니다. 즉 각
layer에서 현재 K/V를 TurboQuant cache에 먼저 append한 뒤, attention이 별도의 exact-current
operand 없이 그 cache를 읽어 다음 linear의 activation을 만듭니다. 이 의미는 Phase 5
manifest schema 2의 최상위와 calibration provenance 양쪽에
`tq_custom_op_current_packed_v1`로 기록됩니다.

기본 artifact 위치는 `.phase2_full_model/qwen3-1.7b`입니다. 기존 artifact를 다시
만들 때만 `--force`를 사용합니다.

> schema 1 artifact는 exact-current calibration으로 생성되었으므로 호환되지 않습니다.
> 이번 계약 변경 뒤에는 `export --force`부터 다시 실행해야 합니다. DLC build receipt와
> context receipt도 schema 2 및 같은 semantic ABI를 포함하므로 기존 DLC/context를
> 재사용하지 않고 다시 생성합니다. 기존 stage 역시 새 manifest/plan hash 검증에 실패합니다.

## 2. W8A16 DLC 394개 빌드

```bash
python scripts/phase2_full_model.py build
```

각 graph는 static weight의 output-row axis 0별 signed symmetric int8(offset 0)과
native uFxp16 input/output을 가져야 합니다. DLC inspection이 dtype, shape, scale/offset,
W8 axis와 scale 수를 확인합니다. build receipt에는 raw weight, calibration, builder,
converter/quantizer SDK, 옵션 hash와 KV attention semantic ABI가 들어갑니다. raw weight나
calibration의 bytes/SHA가 export manifest와 다르면 새 receipt로 승인하지 않고 빌드 전에
실패합니다.

394개 graph 빌드는 시간과 저장 공간을 많이 사용합니다. 각 성공 graph 뒤 manifest와
receipt를 원자적으로 갱신하므로, 정상 receipt와 DLC hash가 남아 있으면 재실행 시
그 graph를 재사용합니다.

## 3. SM8850 offline context 8개 구성

```bash
python scripts/phase2_full_model.py context
```

`qnn-context-binary-generator`가 `--htp_socs sm8850`과 raw client-buffer I/O로
7개 decoder shard와 1개 LM-head shard를 생성합니다. 이후 context utility inventory가
각 shard의 정확한 graph 이름과 개수를 확인합니다. DLC, generator, backend 또는 옵션
hash, KV attention semantic ABI가 바뀌면 이전 context receipt를 재사용하지 않습니다.

## 4. 최소 Android stage 생성

Windows `adb.exe`가 읽을 수 있는 `/mnt/c` 아래에 stage를 만듭니다.

```bash
python scripts/phase2_full_model.py stage \
  --stage-dir /mnt/c/tq-full-model-stage
```

stage 전에 평가 input ID SHA와 embedding/final norm 및 28개 layer의 모든 CPU static
descriptor bytes/SHA를 원본과 다시 비교합니다. 선언된 static payload만 복사하며,
calibration, 평가 reference activation, raw linear weight, DLC, `qnn-net-run`,
`libQnnModelDlc.so`는 포함하지 않습니다. 포함되는 것은 다음뿐입니다.

- ARM64 native full-model runner와 실행 plan
- 입력 token ID 및 BF16 embedding/CPU static tensor
- 8개 offline context binary
- `libQnnHtp.so`, V81 Stub/Skel, HTP Prepare와 QNN System runtime

stage 전체 파일 hash, source manifest, C++ runner와 public custom-op header의 통합 source
identity 및 plan hash는
`stage_provenance.json`에 기록됩니다.
`full_model.plan`도 `kv_attention.abi=tq_custom_op_current_packed_v1`을 포함하며,
native runner가 이 값을 요구하므로 예전 plan을 새 binary와 수동 조합해 실행할 수 없습니다.

## 5. S26 배포·실행·pull 검증

```bash
/mnt/c/adb/adb.exe devices

python scripts/phase2_full_model.py run \
  --stage-dir /mnt/c/tq-full-model-stage \
  --adb /mnt/c/adb/adb.exe
```

대용량 context/embedding push가 중단된 경우에는 다음처럼 재개합니다.

```bash
python scripts/phase2_full_model.py run \
  --stage-dir /mnt/c/tq-full-model-stage \
  --adb /mnt/c/adb/adb.exe \
  --resume-remote
```

재개 모드는 원격 파일을 무조건 신뢰하지 않습니다. 원격 inventory에서 예상 밖 파일을
제거하고, 현재 stage SHA-256과 일치하는 파일만 재사용하며, 누락·변경 파일을 부모
디렉터리별로 개별 push한 뒤 전체 원격 stage hash를 다시 검증합니다. 원격 stage root나
그 하위에 symlink·FIFO 같은 비정규 entry가 있으면 재개를 거부하고 clean run을 요구합니다.

`run`은 push 전에 stage provenance와 모든 staged byte를 다시 검사합니다. 이후 한 PID에서
8개 context가 graph 394개를 모두 준비한 다음 정확히 591개 HTP graph와 84개 layer KV
transition을 순서대로 실행해야 합니다. `HOST_FALLBACK` marker, 다른 PID, 누락·중복 graph,
잘못된 layer/KV state, context 준비 전 실행은 실패입니다.

prefill 및 두 decode logits를 pull하여 각각 `[16,vocab]`, `[1,vocab]`, `[1,vocab]`
float32이고 모두 finite인지 검사합니다. 28-layer KV cache도 pull해 모든 layer의 committed
length가 18인지 ABI 수준에서 다시 확인합니다. 성공 시 다음 파일이 남습니다.

- artifact의 `device_run.log`
- artifact의 `device_phase5_metrics.json`
- stage와 같은 상위 디렉터리의 `<stage 이름>-outputs/*_logits.f32`
- stage와 같은 상위 디렉터리의 `<stage 이름>-outputs/tq_cache.bin`

이 단계는 전체 모델의 실행 경계와 출력 유효성을 확인하는 smoke/correctness 기반입니다.
perplexity, 생성 품질, latency, token/s, peak memory와 CPU↔HTP 복사량의 최종 기준선은
다음 실기기 correctness·성능 측정 단계에서 별도로 산출해야 합니다.
