# Phase 2B: S26 CPU + HTP 단일 decoder layer 검증

이 하네스는 Qwen3 decoder layer 하나의 모든 수치 연산을 Galaxy S26 Ultra 안에서
실행합니다. 호스트는 실제 layer 입력과 가중치를 export하고 DLC를 빌드하며 결과를
비교할 뿐, 디바이스 실행 중 attention이나 MLP 계산에 참여하지 않습니다.

기본 대상은 **Qwen3-1.7B layer 0**입니다. 동일 exporter는 이후 품질·규모 평가 대상인
Qwen3-4B와 Qwen3-8B도 선택할 수 있습니다. 0.6B는 공식 타깃에서 제외했습니다.

## 실행 경계

```text
S26 CPU  input RMSNorm
   ↓
S26 HTP  q_proj / k_proj / v_proj (W8A16)
   ↓
S26 CPU  q_norm / k_norm / RoPE
         tq4-lm-wht KV append
         causal GQA TurboQuant attention
   ↓
S26 HTP  o_proj (W8A16)
   ↓
S26 CPU  residual + post-attention RMSNorm
   ↓
S26 HTP  gate_proj / up_proj (W8A16)
   ↓
S26 CPU  SiLU(gate) * up
   ↓
S26 HTP  down_proj (W8A16)
   ↓
S26 CPU  residual add
```

prefill은 16 token, decode는 1 token씩 두 번 실행합니다. prefill attention은 현재
K/V를 exact하게 사용하면서 packed cache에 저장합니다. 첫 decode는 압축된 16개
과거 token을, 두 번째 decode는 압축된 17개 과거 token을 실제로 읽습니다.

이 파일의 단일-layer runner는 기존 exact-current 수치 비교를 보존하는 legacy
하네스입니다. 전체 28-layer persistent runtime은 최종 HTP signature에 맞춘
`TQ_KV_APPEND → cache-only TQ_DECODE_ATTENTION`의 `CURRENT_PACKED` 계약을 사용합니다.
두 경로의 차이와 Phase 3/4 교체 계약은
[Native custom-op 호환 API](phase2_custom_op_api.md)를 참고하세요.

## 정확히 무엇을 증명하는가

- 실제 Qwen3 layer 가중치의 7개 linear가 S26 HTP에서 실행됨
- S26 CPU가 HTP의 Q/K/V 출력을 받아 TurboQuant attention을 실행함
- 고정 mmap allocation의 packed 4-bit KV index와 FP16 norm이 decode 사이에 유지됨
- 동일 cache inode·크기·ABI id와 layer committed length가 prefill/decode에서 유지됨
- `[B,S,H,D]` projection을 transpose allocation 없이 `[B,H,S,D]` stride view로 소비함
- 파일 bridge 호출을 검증하고 논리적으로 제출된 CPU↔HTP payload byte를 산정함
- attention 결과가 HTP `o_proj`와 MLP로 다시 전달됨
- 완성된 한 layer 출력이 호스트 FP32/TurboQuant 기준과 수치적으로 비교됨

아직 증명하지 않는 항목도 명확합니다.

- 28개 layer 전체와 LM head를 포함한 완전한 모델 생성
- 상주형 QNN context 및 QNN에 등록된 rpcmem/DMA-BUF zero-copy buffer
- HTP KV append 또는 fused HTP attention
- 이 파일 기반 correctness 하네스의 성능 우위

현재 Android 경로는 `qnn-net-run` 프로세스를 각 linear에 사용합니다. 모든 계산은
S26에서 일어나지만, 최종 제품 런타임처럼 QNN context를 한 프로세스에 상주시킨
구조는 아닙니다. 단일 layer 정확성이 확인된 뒤 persistent QNN runner로 교체합니다.

## 실제 디바이스 KV 인터페이스: `tqkv-device-v2`

Phase 2의 packed cache는 **S26 기기 CPU가 소유하는 고정 용량 `MAP_SHARED` mmap**입니다.
기본 1.7B layer 0 하네스는 4,096 token 용량이며 4,325,696바이트를 실행 시작 시 한 번
할당합니다. prefill과 두 decode CPU 프로세스는 같은 inode와 고정 offset을 다시 mmap합니다.

QNN tensor와 프로세스 경계 파일은 서로 다른 dtype이므로 구분해야 합니다.

| 경계 | dtype | 비고 |
| --- | --- | --- |
| W8A16 DLC native input/output | `QNN_DATATYPE_UFIXED_POINT_16` | DLC별 scale/offset은 manifest에 기록 |
| `qnn-net-run` 기본 output file | little-endian float32 | native uFxp16을 runner가 dequantize |
| packed index | uint8 안의 4-bit 두 개 | 짝수 channel=low nibble, 홀수=high nibble |
| packed norm | little-endian IEEE FP16 | K/V vector마다 하나 |

`qnn-net-run` raw 파일에는 pointer alignment 계약이 없습니다. 64바이트 정렬은 우리가
소유하는 mmap header, layer state, K/V index·norm plane에 적용됩니다. QNN client buffer의
실제 alignment나 FastRPC 내부 memcpy는 이 다중 프로세스 파일 하네스에서 관측할 수 없습니다.

Q/K/V bridge의 물리 순서는 dense `[B,S,H,D]`이고 마지막 channel이 연속입니다. Qwen3의
`D=128`에서 float32 byte stride는 `D=4`, `H=512`, K/V `S=4096`입니다. CPU attention은
이를 다음 논리 view로 읽으므로 dense transpose를 만들지 않습니다.

```text
physical BSHD offset = b*B_stride + s*S_stride + h*H_stride + d*4
logical  BHSD view   = strides [B_stride, H_stride, S_stride, 4]
```

packed cache plane은 head별 token을 연속 접근할 수 있도록 다음 순서입니다.

```text
K indices [layer][kv_head][token][head_dim/2]  uint8
K norms   [layer][kv_head][token]              FP16
V indices [layer][kv_head][token][head_dim/2]  uint8
V norms   [layer][kv_head][token]              FP16

index = plane_offset
      + layer * index_layer_stride
      + head  * index_head_stride
      + token * packed_width
      + channel / 2
```

256바이트 header에는 ABI hash, dtype/layout id, layer/head/dimension/capacity, 모든 plane
offset과 stride, 전체 크기 및 generation을 저장합니다. layer별 64바이트 state에는
committed token 수를 저장합니다. 각 append는 다음 순서를 강제합니다.

1. `position_start == committed_tokens[layer]` 확인
2. capacity와 layer/head/dimension/ABI hash 확인
3. K/V payload 기록
4. payload를 `MS_SYNC`한 뒤 committed length와 generation 갱신 및 metadata 동기화

따라서 잘못된 position, capacity overflow, stale ABI 또는 잘못된 shape는 즉시 실패합니다.
각 CPU attention 프로세스는 cache를 사용하는 동안 `flock(LOCK_EX)`을 보유하므로 동시에
실행된 writer가 같은 position 또는 generation을 덮어쓰지 못합니다.
`--max-cache-tokens`로 새 export의 고정 용량을 바꿀 수 있습니다.

## 1. 실제 layer 및 held-out calibration export

프로젝트 venv에서 실행합니다. 평가 prompt와 별개의 calibration prompt 네 개를
사용합니다. 각 op의 실제 입력을 hook으로 수집하므로 `q/k/v/o/gate/up/down`의 서로
다른 activation range가 섞이지 않습니다.

```bash
source venv/bin/activate
export PYTHONPATH="$PWD/src"

python experiments/history/phase2/scripts/device_layer.py export --local-files-only
```

다른 공식 대상 모델은 다음처럼 선택합니다.

```bash
python experiments/history/phase2/scripts/device_layer.py export --model Qwen/Qwen3-4B \
  --artifact-dir .phase2_device_layer/qwen3-4b-layer0 --local-files-only

python experiments/history/phase2/scripts/device_layer.py export --model Qwen/Qwen3-8B \
  --artifact-dir .phase2_device_layer/qwen3-8b-layer0 --local-files-only
```

## 2. W8A16 DLC 14개 빌드

prefill `M=16`과 decode `M=1`은 shape가 다르므로, 현재 correctness 경로는 7개
linear에 대해 각각 하나씩 총 14개 DLC를 만듭니다.

```bash
python experiments/history/phase2/scripts/device_layer.py build
```

`_dlc_builder.py`는 calibration을 `[samples,M,K]`로 받아 input-list에 여러 개의
held-out 표본을 기록합니다. 평가 activation으로 self-calibration하지 않습니다.

## 3. 호스트에서 동일 ABI 사전 검증

이 단계는 실기기 증거가 아니라 배포 전 오류를 잡는 x86 HTP 검증입니다.

```bash
python experiments/history/phase2/scripts/device_layer.py run-host
```

Qwen3-1.7B layer 0의 현재 관측값은 다음과 같습니다.

| step | relative RMS | cosine |
| --- | ---: | ---: |
| prefill 16 | 1.68% | 0.999859 |
| decode 1 | 12.66% | 0.992670 |
| decode 2 | 13.36% | 0.991301 |

이 수치는 FP32 linear 기준과 W8A16 HTP linear의 누적 차이를 포함합니다. 실기기
결과는 x86 결과와 비트 단위로 같다고 가정하지 않습니다.

## 4. Android 스테이지 생성

Windows `adb.exe`가 접근할 수 있도록 `/mnt/c` 아래에 생성합니다.

```bash
python experiments/history/phase2/scripts/device_layer.py stage \
  --stage-dir /mnt/c/qnn-layer-stage
```

Android NDK는 `$ANDROID_NDK_ROOT` 또는 `--ndk-root`로 찾습니다. 이 단계에서
`experiments/history/phase2/device/cpu_layer.cpp`를 ARM64 Android 실행 파일로 빌드하고 QAIRT V81
runtime, DLC, 입력 및 static TurboQuant metadata를 모읍니다.

`build`는 14개 DLC의 input과 output 양쪽에 대해 실제 native/unquantized dtype,
dimension, quantization scale/offset을 검사하고 DLC SHA-256을 `manifest.json`에 기록합니다.
`stage`는 CPU runner와 그 C++ source, 생성된 `run_device.sh`, DLC, inputs/static 및 QAIRT
runtime 전체의 SHA-256을 `stage_provenance.json`에 묶습니다. `run`은 현재 source·artifact와
모든 stage payload를 다시 대조해 하나라도 다르면 기기에 push하기 전에 stale stage로
거부합니다. C++/ABI/실행 스크립트를 바꾼 뒤에는 반드시 `stage`를 다시 실행해야 합니다.

## 5. S26 실행 및 결과 비교

먼저 다음 명령이 S26 serial을 보여야 합니다.

```bash
/mnt/c/adb/adb.exe devices
```

그다음 배포·실행·pull·비교를 한 번에 수행합니다.

```bash
python experiments/history/phase2/scripts/device_layer.py run \
  --stage-dir /mnt/c/qnn-layer-stage \
  --adb /mnt/c/adb/adb.exe
```

성공 조건은 디바이스 로그의 다음 세 종류 marker입니다.

```text
HTP_LINEAR ...
DEVICE_KV_ABI ...
DEVICE_KV_ATTACH ...
DEVICE_KV_COMMIT ...
DEVICE_KV_IO ...
CPU_TQ_ATTENTION rows=... past=... cache=...
DEVICE_TRANSFER_SUMMARY ...
DEVICE_LAYER_OK
```

실행기는 3개 step의 HTP marker 21개가 정확한 순서로 모두 있는지, CPU cache가
`0→16→17→18`로 이어지는지, 세 attach가 동일 inode·크기·ABI를 사용하는지 자동 검사합니다.
완료 후 4.1 MiB cache 자체를 pull하여 header와 최종 committed length도 다시 검사합니다.
결과와 실행 증거는 artifact 디렉터리의
`device_metrics.json`, 전체 기기 로그는 `device_run.log`에 저장됩니다. 출력은 기본
smoke gate인 cosine 0.95 이상, relative RMS 30% 이하, 모든 값 finite를 통과해야 합니다.
이 기준은 연결 오류를 잡는 Phase 2B gate이지 최종 모델 품질 기준은 아닙니다.
`device_metrics.json`의 `smoke_gate.passed`와 `device_execution.completed`는 gate 결과를
명시하며, gate 실패 시 둘 다 성공으로 기록되지 않습니다.

2026-07-22에 S26 Ultra에서 Qwen3-1.7B layer 0을 실행한 관측값은 다음과 같습니다.

| step | relative RMS | cosine |
| --- | ---: | ---: |
| prefill 16 | 1.60% | 0.999872 |
| decode 1 | 12.25% | 0.993229 |
| decode 2 | 26.58% | 0.964625 |

세 step 모두 smoke gate를 통과했습니다. 두 번째 decode의 오차가 x86 HTP보다 큰 것은
실기기 HTP Q/K/V의 작은 수치 차이가 비연속적인 4-bit codebook index 선택을 바꾸고,
그 차이가 압축 cache attention에서 누적된 결과입니다. ARM64와 x86에서 동일한 실기기
Q/K/V 파일을 CPU attention에 넣었을 때 context의 relative RMS 차이는 0.00003% 미만으로,
CPU cache ABI나 ARM64 attention 구현 불일치는 관측되지 않았습니다.

이번 18-token 단일 layer 실행의 **논리적 제출 호출과 payload estimate**는 다음과 같습니다.

| 항목 | 호출 | byte |
| --- | ---: | ---: |
| S26 CPU → HTP graph input | 21 | 1,327,104 |
| HTP → S26 CPU float32 bridge | 21 | 1,474,560 |
| 위 output의 native uFxp16 크기 | 21 | 737,280 |
| q/k/v 및 gate/up 결합 시 제거 가능한 중복 input 제출 | 9 | 442,368 |
| HTP output 재배치용 명시적 파일 copy | 0 | 0 |

기존 output `cp`는 동일 filesystem의 `rename`으로 바꿔 1,474,560바이트의 명시적 추가
파일 복사를 제거했습니다. 위 수치는 실행된 graph와 검증된 tensor shape에서 계산한
논리적 boundary/file payload이지 하드웨어 bus traffic counter 측정값이 아닙니다.
`DEVICE_KV_IO.cache_read_bytes`도 과거 cache의 고유 packed payload 크기이며, GQA query
head가 같은 KV를 반복해서 읽는 실제 CPU memory traffic을 뜻하지 않습니다. FastRPC DMA,
QNN 내부 memcpy, 실제 cache/memory traffic은 단일 프로세스 persistent QNN runner에서
별도 계측해야 합니다.

## 네이티브 CPU 구현의 제한

초기 ABI는 다음 조건에서 fail-fast합니다.

- batch 1
- full causal attention, padding mask 없음
- symmetric `tq4-lm-wht`
- K/V 모두 4-bit Lloyd-Max + signed WHT
- QJL, sink token, recent exact token 없음
- native QNN I/O는 uFxp16, `qnn-net-run` 프로세스 bridge는 float32

CPU 소유 `tqkv-device-v2` mmap ABI와 offset/stride 계약은 이 단계에서 확정했습니다.
아직 이 mmap을 QNN memory handle로 등록하지 않으며 HTP가 packed cache를 직접 갱신하지도
않습니다. 그것은 Phase 3의 persistent QNN runner와 HTP KV append op 범위입니다.
