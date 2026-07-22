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

## 정확히 무엇을 증명하는가

- 실제 Qwen3 layer 가중치의 7개 linear가 S26 HTP에서 실행됨
- S26 CPU가 HTP의 Q/K/V 출력을 받아 TurboQuant attention을 실행함
- packed 4-bit KV index와 FP16 norm이 decode 사이에 유지됨
- attention 결과가 HTP `o_proj`와 MLP로 다시 전달됨
- 완성된 한 layer 출력이 호스트 FP32/TurboQuant 기준과 수치적으로 비교됨

아직 증명하지 않는 항목도 명확합니다.

- 28개 layer 전체와 LM head를 포함한 완전한 모델 생성
- 상주형 QNN context 및 zero-copy shared buffer
- HTP KV append 또는 fused HTP attention
- 이 파일 기반 correctness 하네스의 성능 우위

현재 Android 경로는 `qnn-net-run` 프로세스를 각 linear에 사용합니다. 모든 계산은
S26에서 일어나지만, 최종 제품 런타임처럼 QNN context를 한 프로세스에 상주시킨
구조는 아닙니다. 단일 layer 정확성이 확인된 뒤 persistent QNN runner로 교체합니다.

## 1. 실제 layer 및 held-out calibration export

프로젝트 venv에서 실행합니다. 평가 prompt와 별개의 calibration prompt 네 개를
사용합니다. 각 op의 실제 입력을 hook으로 수집하므로 `q/k/v/o/gate/up/down`의 서로
다른 activation range가 섞이지 않습니다.

```bash
source venv/bin/activate
export PYTHONPATH="$PWD/src"

python scripts/phase2_device_layer.py export --local-files-only
```

다른 공식 대상 모델은 다음처럼 선택합니다.

```bash
python scripts/phase2_device_layer.py export --model Qwen/Qwen3-4B \
  --artifact-dir .phase2_device_layer/qwen3-4b-layer0 --local-files-only

python scripts/phase2_device_layer.py export --model Qwen/Qwen3-8B \
  --artifact-dir .phase2_device_layer/qwen3-8b-layer0 --local-files-only
```

## 2. W8A16 DLC 14개 빌드

prefill `M=16`과 decode `M=1`은 shape가 다르므로, 현재 correctness 경로는 7개
linear에 대해 각각 하나씩 총 14개 DLC를 만듭니다.

```bash
python scripts/phase2_device_layer.py build
```

`_dlc_builder.py`는 calibration을 `[samples,M,K]`로 받아 input-list에 여러 개의
held-out 표본을 기록합니다. 평가 activation으로 self-calibration하지 않습니다.

## 3. 호스트에서 동일 ABI 사전 검증

이 단계는 실기기 증거가 아니라 배포 전 오류를 잡는 x86 HTP 검증입니다.

```bash
python scripts/phase2_device_layer.py run-host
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
python scripts/phase2_device_layer.py stage \
  --stage-dir /mnt/c/qnn-layer-stage
```

Android NDK는 `$ANDROID_NDK_ROOT` 또는 `--ndk-root`로 찾습니다. 이 단계에서
`device/phase2_cpu_layer.cpp`를 ARM64 Android 실행 파일로 빌드하고 QAIRT V81
runtime, DLC, 입력 및 static TurboQuant metadata를 모읍니다.

## 5. S26 실행 및 결과 비교

먼저 다음 명령이 S26 serial을 보여야 합니다.

```bash
/mnt/c/adb/adb.exe devices
```

그다음 배포·실행·pull·비교를 한 번에 수행합니다.

```bash
python scripts/phase2_device_layer.py run \
  --stage-dir /mnt/c/qnn-layer-stage \
  --adb /mnt/c/adb/adb.exe
```

성공 조건은 디바이스 로그의 다음 세 종류 marker입니다.

```text
HTP_LINEAR ...
CPU_TQ_ATTENTION rows=... past=... cache=...
DEVICE_LAYER_OK
```

실행기는 3개 step의 HTP marker 21개가 정확한 순서로 모두 있는지, CPU cache가
`0→16→17→18`로 이어지는지 자동 검사합니다. 결과와 실행 증거는 artifact 디렉터리의
`device_metrics.json`, 전체 기기 로그는 `device_run.log`에 저장됩니다. 출력은 기본
smoke gate인 cosine 0.95 이상, relative RMS 30% 이하, 모든 값 finite를 통과해야 합니다.
이 기준은 연결 오류를 잡는 Phase 2B gate이지 최종 모델 품질 기준은 아닙니다.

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

## 네이티브 CPU 구현의 제한

초기 ABI는 다음 조건에서 fail-fast합니다.

- batch 1
- full causal attention, padding mask 없음
- symmetric `tq4-lm-wht`
- K/V 모두 4-bit Lloyd-Max + signed WHT
- QJL, sink token, recent exact token 없음
- float32 파일 boundary

packed cache는 CPU 소유의 token-major
`[token][kv_head][packed_channel]` index와 `[token][kv_head]` FP16 norm으로 저장합니다.
이는 Phase 2 CPU cache의 내부 ABI입니다. Phase 3에서 HTP KV append를 구현하기 전에
application-managed shared buffer ABI를 별도로 확정해야 합니다.
