# TurboQuant QNN

## 현재 canonical runtime

최신 제품 경로는 **Qwen3-4B Phase-5 HTP-resident decoder**입니다. 새 실행과
도구 자동화에서는 Phase 번호가 붙은 과거 진입점 대신 다음 이름을 사용합니다.

| 역할 | canonical 진입점 |
| --- | --- |
| export/build/context/stage/run | `scripts/turboquant_full_model.py` |
| unified HTP adapter build/profile | `scripts/turboquant_adapter.py` |
| WikiText PPL scoring | `scripts/turboquant_ppl.py` |
| CPU decoder↔HTP resident 비교 | `scripts/turboquant_compare.py` |

`run`의 기본 profile은 `htp-resident`이며 HTP linear, HTP KV append, HTP packed
attention, HTP decoder glue, rpcmem/active cache를 한 번에 선택합니다. 비교 기준선은
`--runtime-profile cpu-decoder-reference`로 선택합니다. 이 기준선도 linear·append·
attention은 HTP이고 decoder glue/hidden recurrence만 CPU입니다.

```bash
python scripts/turboquant_full_model.py profiles

PYTHONPATH=.:src venv/bin/python scripts/turboquant_full_model.py run \
  --runtime-profile htp-resident \
  --artifact-dir .phase2_full_model/qwen3-4b-all-fp16-chunk128-v81 \
  --stage-dir /path/to/stage --remote-dir /data/local/tmp/turboquant \
  --kv-mode fp16 --resume-remote
```

통합 native 구현은
[`device/runtime/turboquant_full_model.cpp`](device/runtime/turboquant_full_model.cpp),
Python 구현은 `src/turboquant_qnn/runtime/`, 검증 도구는
`scripts/validation/`에 있습니다. 과거 milestone 전용 구현은
`experiments/history/`로 분리했습니다. 상세 소유권은
[Current runtime guide](docs/current_runtime.md)에 정리했습니다.

전체 decoder layer를 하나의 QNN graph로 실행하는 실험은
`--decoder-execution-plan decoder-layer-separate-encode-attention` 또는
`--decoder-execution-plan decoder-layer-fused-encode-attention`으로 선택합니다.
비교 순서는 `layer-layer` → `decoder-layer-separate-encode-attention` →
`decoder-layer-fused-encode-attention`입니다. `encode`는 TurboQuant KV
Encode-and-Append 전체를 뜻합니다. Separate는 동일 Graph 내부의
Encode-and-Append / Attention을 별도 Custom Op로, Fused는 통합 Custom Op로
실행합니다. 기존 `decoder-layer-split`은 Separate의 호환 alias이며,
`decoder-layer-fused`와 `decoder-layer`는 Fused의 호환 alias입니다.
새 실행 로그와 결과 디렉터리는 새 이름을 사용하고 과거 측정 기록은 보존합니다.
각 variant에는 해당 계획으로 빌드한 context가 필요합니다. 비교 설정인
`layer-layer`와 `encode-attention`도 유지하며 기본 실행 계획은 변경하지 않습니다.
지원 범위, DDR 배치 최적화, 정확성 검증 및 동일 범위 시간 측정 방법은
[Decoder-layer 실행과 최적화](docs/decoder-layer.md)에 정리했습니다.
이전 시간 전용 비교는
[9월 10일 동일 세션 재측정](docs/decoder-layer.md#september-10-same-session-remeasurement)에 보존했습니다.

실행 시간·프로세스 최대 메모리·지속 성능·PPL·Graph 호출·CPU 사용 시간·명시적
복사량의 측정 범위와 실행 명령은 [7개 지표 측정 가이드](docs/decoder-benchmark.md)에
정리했습니다. 지속 구간은 같은 프로세스/context에서 KV를 초기화한 뒤 동일한
1024토큰을 반복하며, 기존 PPL 결과 파일은 보존합니다.
완료된 실기기 결과는 [7개 지표 비교표](benchmarks/qwen3-4b-decoder-seven-metrics-20260910.md)와
[검증 receipt](benchmarks/qwen3-4b-decoder-seven-metrics-20260910.json)에 있습니다.
이번 단일 실측의 Decoder 시간은 Layer-Layer / Separate / Fused 순으로
1011.14 / 942.75 / 933.50초이며, 세 구성의 PPL·전체 logits·KV가 일치했습니다.

이 저장소는 정확성을 우선하는 CPU reference 구현부터 시작하여 TurboQuant를
Qualcomm NPU로 이식하기 위한 프로젝트입니다. HF evaluator는 CUDA 모델과 CPU
reference cache를 연결합니다. Phase 2에는 QNN graph/offline context와 S26 native
runtime도 포함되어 projection/MLP를 HTP에서 실행합니다. Phase 3에서는 KV
append/packing까지 HTP custom op로 옮겼습니다. Phase 4에서는 direct-packed fused
Attention도 HTP에 연결했습니다. Phase 5에서는 반복 decoder RMSNorm·RoPE·residual·
SiLU/multiply와 hidden recurrence까지 HTP-accessible rpcmem으로 옮겼습니다. 4B 최종 판정은 CPU recurrence와 backend 효과를
분리하는 A/B/C 통제 비교를 사용합니다.

> [!NOTE]
> 현재 primary quality result는 **Qwen3-8B BF16/CUDA + WikiText-2 1,024
> tokens**를 `chunk_size=128`, KV read contract `current_packed`로 측정한
> 값입니다. `current_packed`는 현재 128-token chunk까지 압축한 뒤 attention에
> 사용하는 Phase 1 공통 baseline입니다. 8B에서 `tq4-lm-wht`는 fp16 대비
> +3.04%, KV payload는 74.22–82.81% 감소했습니다. 수치와 provenance는
> [`benchmarks/qwen3-8b-wikitext2.json`](benchmarks/qwen3-8b-wikitext2.json)에
> 저장했습니다.
>
> 기존 10% perplexity 기준은 `exact_current` 계약에서 정의한 품질 기준입니다.
> `current_packed` 표에는 이 기준을 통과 여부로 다시 적용하지 않고 실측값만
> 기록합니다. 두 계약의 비교는
> [EXACT_CURRENT 참고 결과](#kv-read-contract-reference-exact_current)를 보세요.
>
> README의 실험·측정 소수는 소수점 셋째 자리에서 반올림하여 둘째 자리까지
> 표시합니다. 아주 작은 값은 같은 표시 정밀도의 과학적 표기법을 사용합니다.
> 모델명, 버전, bit-width, 명령 인자와 판정 기준값은 식별자·계약이므로 원문을
> 유지하며, 판정에는 반올림 전 artifact 값을 사용합니다.

> [!IMPORTANT]
> **Phase 2/3 대표 deployment quality baseline**은 Qwen3-4B입니다. HTP
> linear의 기본 수치 경로는 calibration이 필요 없는 `all_fp16_v1`이며,
> all-W16A16은 양자화 비교 profile로 그대로 보존합니다. Qwen3-1.7B 결과는 이전
> baseline으로 보존하며, 두 모델은 명령의 `--model`과 `--artifact-dir`만 바꿔
> 다시 측정할 수 있습니다. 4B 수치와 해석은
> [Phase 2 대표 PPL baseline](#phase-2-대표-ppl-baseline)에 정리했습니다.

M=1 런타임 최적화는 **1.7B를 개발·원인 분리용**, **4B를 최종 검증·대표 품질
baseline**으로 구분합니다. 1.7B의 메모리 여유를 이용해 graph 유지 정책을 먼저
검증하되, 그 속도나 TQ4 품질을 4B 결과로 대신하지 않습니다.
[M=1 실행 및 최적화 옵션](docs/decoder-benchmark.md#m1-decode-runtime-optimization)에
별도 FP16 companion 생성, TTFT/TPOT 측정과 기존 설정으로 돌아가는 방법을 정리했습니다.
현재 1.7B 성능 기준은 검증된 Fused 경로입니다. 새 1.7B Separate companion은
교차-plan KV/logit 검증 미통과로 진단 전용이며, 일반 시간 측정은 차단합니다.

[1.7B KV 복원·Prefill·핸들 최적화 실측](benchmarks/qwen3-1.7b-kernel-optimization-20260911.md)은
같은 Context 구성을 유지한 별도 실험입니다. 단일 관측에서 복원 벡터화의 TPOT는
1.14 → 0.74초/token이며, Prefill 최적화까지 적용한 eager 설정은 0.73초/token입니다.
같은 커널의 rolling 설정은 준비 시간을 67.46 → 4.41초로 줄이지만 TPOT는
0.82초/token으로 늘어납니다. 생성 속도와 초기 준비 시간용 설정을 구분하며,
기존 기본값·4B 대표 품질 baseline은 변경하지 않았습니다.

[Decoder 내부 병목 진단](docs/decoder-benchmark.md#decoder-bottleneck-diagnostics)은
비계측 TTFT/TPOT와 별도로 Projection·MLP·Encode/Attention의 QNN 노드 비용을
분류합니다. [실측 보고서](benchmarks/qwen3-1.7b-decoder-bottleneck-20260911.md)에
QNN 계측·비계측의 수치 일치와 미확인 비용을 구분해 기록했습니다.
선택적 내부 커널 계측은 기본 비활성인 실험 기능이며 실기기 검증은 아직
미완료입니다. 모든 계측 실행은 일반 성능 표에서 제외하고,
노드 cycle 비중은 TPOT 비중과 구분합니다.

CPU reference는 TurboQuant Algorithm 1을 따르며, Algorithm 2에서 제안한
QJL residual correction의 orthogonal 변형도 제공합니다. 또한 향후 HTP custom
operation으로 옮기기 쉬운 signed Walsh-Hadamard 변형을 포함합니다.

## TurboQuant Algorithm 1

TurboQuant Algorithm 1은 원본 vector의 reconstruction MSE를 줄이는 것이
목적입니다. 여기서 `R.R.`은 **Random Rotation**을 뜻하며, Algorithm 1은
`Random Rotation + coordinate별 MSE-optimal scalar quantization`으로
구성됩니다.

논문의 이론은 unit-norm vector를 기준으로 설명합니다. 실제 KV vector는 norm이
1이 아니므로 이 프로젝트는 먼저 `gamma = ||x||2`를 FP16으로 저장하고
`u = x/gamma`를 quantize합니다. 복원 마지막에 `gamma`를 다시 곱합니다.
입력의 모든 값은 finite여야 하며, FP16 범위를 넘는 finite norm은 65504로
포화시켜 `inf`가 dequantization과 softmax에 전파되지 않게 합니다. 이 방어 경로는
NaN을 피하기 위한 것이므로 포화가 발생한 vector에는 scale 오차가 생깁니다.

### Algorithm 1: MSE Optimal TurboQuant

Algorithm 1의 목표는 제한된 bit 수로 vector 자체를 최대한 가깝게 복원하는
것입니다. 전체 과정은 static setup과 token마다 실행되는 online quantization으로
나눌 수 있습니다.

**Static setup**

1. Gaussian random matrix를 QR decomposition하여 `d x d` orthogonal random
   rotation matrix `R`을 만듭니다.
2. 회전 후 coordinate가 따르는 hypersphere의 marginal distribution에 대해
   continuous 1-D k-means, 즉 Lloyd-Max 최적화를 수행합니다.
3. `b` bit라면 `2^b`개의 centroid로 구성된 codebook `C`와 centroid 사이의
   decision boundary를 저장합니다.

이 setup은 KV token마다 반복하지 않습니다. 동일한 dimension, bit-width 및
seed를 사용하는 quantizer가 rotation과 codebook을 재사용합니다.

**Online quantization**

원본 vector를 `x`, dimension을 `d`, bit-width를 `b`라고 하면 다음 순서입니다.

```text
gamma = ||x||2
u     = x / gamma
y     = R * u
i_j   = argmin_k |y_j - C_k|^2       # 각 coordinate를 독립적으로 quantize
payload = packed(i_1, ..., i_d) + FP16(gamma)
```

`R`은 orthogonal matrix이므로 rotation 전후의 L2 distance와 norm이 보존됩니다.
또한 고정된 최악의 입력 vector도 random rotation 후에는 unit hypersphere 위의
random point처럼 분산됩니다. 각 coordinate는 알려진 Beta marginal distribution을
따르고, dimension이 커지면 Gaussian에 가까워집니다. 이 때문에 고차원 vector
quantization 문제를 coordinate별 scalar quantization으로 단순화할 수 있습니다.

```mermaid
flowchart LR
    X["원본 vector x"] --> N["norm 분리<br/>gamma = ||x||2"]
    N --> U["정규화<br/>u = x / gamma"]
    U --> R["Random Rotation<br/>y = R * u"]
    R --> Q["coordinate별 nearest centroid<br/>Lloyd-Max scalar quantization"]
    Q --> P["b-bit index packing"]
    N --> G["FP16 gamma"]
    P --> OUT["Algorithm 1 payload"]
    G --> OUT
```

Dequantization은 반대 순서로 수행합니다.

```text
y_hat_j = C[i_j]
u_hat   = R^T * y_hat
x_hat   = gamma * u_hat
```

Lloyd-Max가 최소화하는 것은 회전된 coordinate marginal distribution에 대한
**scalar MSE**입니다. Random Rotation으로 coordinate 사이의 의존성이 작아지기
때문에 이 단순한 scalar quantizer도 전체 vector MSE에서 near-optimal distortion
rate를 얻는 것이 논문의 핵심입니다.

현재 `tq4-lm`은 Algorithm 1을 `b=4`로 구현합니다. 따라서 coordinate마다
16-level Lloyd-Max codebook의 4-bit index를 저장합니다.

자세한 이론과 pseudocode는 [TurboQuant 논문의 Section 3.1](https://arxiv.org/html/2504.19874#S3.SS1)을
참고합니다.

## TurboQuant Algorithm 2와 QJL

Algorithm 1이 원본 vector의 reconstruction MSE를 줄이는 데 초점을 맞춘다면,
Algorithm 2인 **Inner-product Optimal TurboQuant**는 query `q`와 원본 vector
`x` 사이의 inner product를 보존하는 것이 목적입니다. Algorithm 2 전체가
QJL인 것은 아니며, **Algorithm 1의 저비트 MSE quantization과 1-bit QJL
residual correction을 결합한 two-stage algorithm**입니다.

| 구분 | Algorithm 1 | Algorithm 2 |
| --- | --- | --- |
| 최적화 목표 | `x`와 `x_hat`의 reconstruction MSE | `dot(q, x)`의 낮은 bias와 IP error |
| 전체 bit 수 | coordinate당 `b` bit | MSE stage에 `b-1` bit, QJL residual에 1 bit |
| 주요 저장값 | `b`-bit centroid index | `(b-1)`-bit centroid index와 1-bit QJL sign |
| 추가 scalar | 원본 vector norm | 원본 vector norm과 residual norm |
| 현재 대표 mode | `tq4-lm` | `tq4-lm-qjl` |

### 논문의 Algorithm 2

목표 bit-width가 `b`이면 먼저 Algorithm 1을 `b-1` bit로 적용하고, 첫 번째
복원값 `u0`와 residual `r`을 구합니다.

```text
gamma = ||x||2
u     = x / gamma
u0    = DeQuant_MSE(Quant_MSE(u, bits=b-1))
r     = u - u0
rho   = ||r||2
```

이후 i.i.d. Gaussian random projection matrix `S`로 정규화한 residual을
투영하고 부호만 저장합니다. `m=d`이면 vector coordinate마다 QJL sign 1 bit가
추가됩니다.

```text
z       = sign((r / rho) @ S^T)
payload = MSE indices + packed(z) + FP16(gamma) + FP16(rho)
```

논문의 Gaussian QJL estimator를 row-vector 표기로 쓰면 residual 복원은 다음과
같습니다.

```text
r_hat = (sqrt(pi/2) / d) * rho * (z @ S)
u_hat = u0 + r_hat
x_hat = gamma * u_hat
```

```mermaid
flowchart LR
    U["단위 vector u"] --> A1["Algorithm 1<br/>(b-1)-bit MSE quantization"]
    A1 --> U0["1차 복원 u0"]
    U --> RES["residual<br/>r = u - u0"]
    U0 --> RES
    RES --> RN["residual norm<br/>rho = ||r||2"]
    RES --> QJL["Gaussian projection + sign<br/>1-bit QJL"]
    RN --> QJL
    U0 --> SUM["u_hat = u0 + r_hat"]
    QJL --> SUM
    SUM --> SCALE["x_hat = gamma * u_hat"]
```

QJL의 이론적 목적은 reconstruction MSE 자체를 최소화하는 것이 아닙니다.
Gaussian projection randomness에 대한 기댓값에서 inner product estimator가
unbiased하도록 만드는 것이 핵심입니다.

```text
E[dot(q, x_hat)] = dot(q, x)
```

따라서 Algorithm 2가 Algorithm 1보다 항상 reconstruction MSE나 cosine
similarity에서 좋아야 하는 것은 아닙니다. 실제 attention에서는 inner product
뒤에 scaling과 softmax가 이어지므로 IP bias, IP variance, perplexity 및 생성
품질을 함께 확인해야 합니다.

### 현재 `tq4-lm-qjl`: orthogonal QJL 변형

현재 구현은 Algorithm 2의 two-stage 구조와 3-bit MSE + 1-bit residual bit
budget을 유지하지만, 논문의 i.i.d. Gaussian estimator를 그대로 사용하지
않습니다. `turboquant_plus` 구현 방향에 맞춰 다음 세 가지를 적용합니다.

| 항목 | 논문의 Algorithm 2 | 현재 `tq4-lm-qjl` |
| --- | --- | --- |
| QJL projection | i.i.d. Gaussian matrix | Gaussian matrix를 QR 분해한 orthogonal matrix |
| residual 복원 계수 | `sqrt(pi/2) / d` | `sqrt(pi/2) / sqrt(d)` |
| KV 적용 정책 | quantize할 vector에 동일 알고리즘 적용 | K만 QJL, V는 4-bit Lloyd-Max MSE-only |

현재 K residual 복원식은 다음과 같습니다.

```text
r_hat = (sqrt(pi/2) / sqrt(d)) * rho * (z @ S_orthogonal)
u_hat = u0 + r_hat
```

`head_dim=128`에서 K vector는 3-bit index 48 B, QJL sign 16 B,
원본/residual FP16 norm 4 B로 총 68 B를 사용합니다. V vector는 QJL 없이
4-bit index 64 B와 FP16 norm 2 B로 총 66 B를 사용합니다. 따라서 K/V 한 쌍은
134 B입니다.

이 orthogonal QJL 경로는 Algorithm 2에서 파생된 저분산 변형이며, 논문의
i.i.d. Gaussian unbiased estimator와 수학적으로 완전히 동일한 구현이라고
간주하지 않습니다. 현재는 production 기본값이 아니라 QJL 비교 실험을 위한
mode이며, 실제 1.7B perplexity는 아래 결과표에 별도로 기록합니다.

자세한 원 논문 이론과 pseudocode는
[TurboQuant 논문의 Section 3.2](https://arxiv.org/html/2504.19874#S3.SS2)를
참고합니다.

## TurboQuant가 KV vector를 저장하는 방법

Transformer는 token마다 attention의 Key와 Value를 KV cache에 저장합니다.
이 프로젝트에서 하나의 **KV vector**는 특정 token, layer, KV head에 속한
`head_dim`개 값입니다. 예를 들어 `head_dim=128`이면 vector 하나는 128개의
실수로 구성됩니다.

TurboQuant 계열 preset은 원본 vector를 그대로 보관하는 대신 다음 흐름으로
압축합니다.

```mermaid
flowchart LR
    A["원본 KV vector x<br/>예: 128개 FP32/FP16 값"] --> B["norm 분리<br/>gamma = ||x||2"]
    B --> C["단위 vector<br/>u = x / gamma"]
    C --> D["rotation<br/>dense Haar 또는 signed WHT"]
    D --> E["scalar quantization<br/>Lloyd-Max 또는 uniform"]
    E --> F["index bit packing<br/>2/3/4-bit"]
    B --> G["FP16 norm 저장"]
    F --> H["compressed payload"]
    G --> H
    H --> I["unpack + inverse rotation<br/>x_hat 복원"]
```

Rotation은 vector의 일부 channel에 큰 값이 몰리는 현상을 완화하여 각
coordinate가 비슷한 분포를 갖게 합니다. Quantizer는 회전된 각 coordinate를
가장 가까운 codebook 값으로 바꾸고, 그 값 자체가 아니라 작은 정수 index만
저장합니다. 원래 크기는 별도의 FP16 norm으로 복원합니다.

`fp16` preset은 이 과정 없이 원본 값을 FP16으로 저장하는 baseline입니다.

## 평가 mode 한눈에 보기

아래 표는 `fp16` baseline과 현재 문서에서 비교하는 TurboQuant 계열 mode만
정리합니다. `R.R.`은 dense Haar random rotation, `WHT`는 signed
Walsh-Hadamard rotation입니다. `tq2-4`는 regular/outlier split마다 독립적인
R.R.을 사용합니다.

| Preset | Rotation | QJL | Index 구성 | vector별 부가 정보 | 주 용도 |
| --- | :---: | :---: | --- | --- | --- |
| `fp16` | — | X | 없음 | 없음 | 정확도 및 메모리 baseline |
| `tq4-lm` | R.R. | X | 4-bit Lloyd-Max | FP16 norm 1개 | 논문에 가까운 MSE reference |
| `tq4-lm-wht` | WHT | X | 4-bit Lloyd-Max | FP16 norm 1개 | WHT + Lloyd-Max Phase 2 후보 |
| `tq2-4` | R.R. | X | regular 2-bit, outlier channel 4-bit | FP16 norm 2개 | channel mixed-precision 실험 |
| `tq4-lm-qjl` | R.R. | O (K only) | K: 3-bit Lloyd-Max + 1-bit QJL, V: 4-bit Lloyd-Max | K: FP16 norm 2개, V: FP16 norm 1개 | orthogonal QJL 품질 검증 |

현재 `tq4-lm-qjl`은 K에만 별도의 orthogonal QJL projection과
`sqrt(pi/2) / sqrt(d)` 복원 계수를 적용합니다. V는 QJL을 사용하지 않고 전체
4 bit를 Lloyd-Max MSE quantization에 사용합니다.

`tq4-uniform`은 signed WHT, norm 분리, 4-bit uniform scalar quantization을
수행하지만 Lloyd-Max 기반 TurboQuant mode는 아닙니다. 따라서 아래
8B·4B·1.7B TurboQuant 주 결과표에서는 제외하고, codebook 효과를 분리하는
**non-TurboQuant ablation baseline**으로만 evaluator preset과 기존 benchmark
JSON에 보존합니다. 기존 Phase 1 artifact의 `phase1_reference_gate` 정의도
재현성을 위해 변경하지 않습니다.

위 quantizer preset을 HF cache에서 사용할 때는 현재 attention 호출의
K/V를 원본 그대로 반환하고, 저장된 current chunk를 다음 호출부터
compressed past cache로 사용합니다. `KVCachePolicy`는 실험에 필요한 K/V별
quantizer와 exact retention을 구성할 수 있지만, 공개 evaluator mode로
노출하지 않습니다.

아래 저장 구조는 `head_dim=128`인 vector 하나를 예로 듭니다. 괄호 안의
크기는 현재 CPU reference가 계산하는 순수 payload이며 padding, allocator 및
Python object overhead는 포함하지 않습니다.

```mermaid
flowchart TB
    ROOT["head_dim=128<br/>vector 하나의 payload"]
    FP16["fp16<br/>128 x FP16 values<br/>256 B"]
    LM["tq4-lm<br/>128 x 4-bit index + FP16 norm<br/>64 B + 2 B = 66 B"]
    LMWHT["tq4-lm-wht (Phase 2 후보)<br/>128 x 4-bit index + FP16 norm<br/>64 B + 2 B = 66 B"]
    UNI["tq4-uniform<br/>128 x 4-bit index + FP16 norm<br/>64 B + 2 B = 66 B"]
    MIX["tq2-4<br/>32 x 4-bit + 96 x 2-bit + FP16 norm 2개<br/>16 B + 24 B + 4 B = 44 B"]
    ROOT --> FP16
    ROOT --> LM
    ROOT --> LMWHT
    ROOT --> UNI
    ROOT --> MIX
```

### `fp16`: 압축하지 않는 기준점

`fp16`은 입력을 CPU의 FP16 tensor로 변환하여 그대로 저장합니다. Rotation,
codebook 및 bit packing을 사용하지 않습니다.

- **목적:** 다른 preset의 품질 저하와 메모리 절감량을 비교하는 baseline
- **품질:** FP32 입력을 평가할 때 FP16 rounding error만 발생
- **payload:** `2 x head_dim` bytes, `head_dim=128`이면 256 B/vector
- **static data:** 없음

모델 자체가 FP16 KV cache를 사용한다면 실제 서비스의 일반적인 기준과 가장
가깝습니다.

### `tq4-lm`: 4-bit Lloyd-Max reference

`tq4-lm`은 각 vector의 L2 norm을 분리한 뒤, 단위 vector에 QR decomposition으로
만든 dense Haar random orthogonal rotation을 적용합니다. 회전된 coordinate를
16개의 Lloyd-Max centroid 중 가장 가까운 값으로 치환하고 4-bit index로
packing합니다.

```text
x -> gamma=||x||2 -> x/gamma -> dense rotation
  -> 16-level Lloyd-Max -> 4-bit indices + FP16 gamma
```

- **장점:** hypersphere coordinate 분포에 맞춘 codebook으로 낮은 reconstruction
  error를 목표로 함
- **용도:** 수학적 정확성, distortion 및 다른 근사 구현을 비교하는 CPU reference
- **비용:** dense rotation은 적용할 때 `O(head_dim^2)` 연산이 필요하고
  `head_dim x head_dim` FP32 matrix를 저장함
- **주의:** 현재 production `llama-cpp-turboquant`의 signed WHT 및 packed ABI와
  byte 단위로 호환되는 format은 아님

`head_dim=128`에서는 64 B의 index와 2 B의 FP16 norm으로 총 66 B/vector입니다.

### `tq4-lm-wht`: WHT + Lloyd-Max Phase 2 후보

`tq4-lm-wht`는 `tq4-lm`의 dense Haar rotation만 signed WHT `D2 * H * D1`으로
바꾸고, 동일한 4-bit Lloyd-Max scalar quantization과 bit packing을 사용합니다.
문서의 `RoPE K -> WHT -> quantize -> pack` 경로를 CPU reference에서 직접
검증하기 위한 조합입니다.

```text
x -> gamma=||x||2 -> x/gamma -> D1 -> WHT -> D2
  -> 16-level Lloyd-Max -> 4-bit indices + FP16 gamma
```

- **복잡도:** dense `O(head_dim^2)` rotation 대신
  `O(head_dim log head_dim)` WHT를 사용하고 dense matrix를 저장하지 않음
- **rotation-only 비교:** `tq4-lm`과 codebook, bit 수 및 payload가 같아
  dense Haar와 WHT의 영향만 비교할 수 있음
- **codebook-only 비교:** `tq4-uniform`과 rotation, bit 수 및 payload가 같아
  Lloyd-Max와 uniform codebook의 영향만 비교할 수 있음
- **제약:** WHT를 사용하므로 현재 `head_dim`은 2의 거듭제곱이어야 함
- **범위:** Phase 2 custom attention을 설계하기 위한 후보이며, 현재 결과가
  HTP custom op 또는 production packed ABI 구현 완료를 의미하지는 않음

`head_dim=128`에서는 payload가 66 B/vector이고, 아래 synthetic 측정의 static
data는 1.12 KiB입니다.

### `tq4-uniform`: NPU 친화적인 4-bit 비교 대상

`tq4-uniform`은 dense matrix 대신 두 개의 random sign vector와 normalized
Walsh-Hadamard Transform을 결합한 `D2 * H * D1` rotation을 사용합니다.
회전된 값은 `[-3/sqrt(head_dim), 3/sqrt(head_dim)]` 구간의 16개 균일한
level로 quantize됩니다.

```text
x -> gamma=||x||2 -> x/gamma -> D1 -> WHT -> D2
  -> 16-level uniform quantization -> 4-bit indices + FP16 gamma
```

- **장점:** WHT는 `O(head_dim log head_dim)` 덧셈/뺄셈으로 계산할 수 있으며
  dense matrix가 필요 없음
- **용도:** HTP custom operation에서 구현하기 쉬운 rotation/quantization 조합의
  초기 비교 대상
- **비용:** uniform codebook은 Lloyd-Max보다 분포에 덜 최적화되어 있고 clip
  범위를 벗어난 값은 가장 바깥 level로 포화됨
- **제약:** 현재 구현은 `head_dim`이 2의 거듭제곱이어야 함

Payload는 `tq4-lm`과 동일하게 `head_dim=128`에서 66 B/vector이지만 static
data는 dense rotation보다 훨씬 작습니다.

### `tq2-4`: channel별 2/4-bit mixed precision

`tq2-4`는 모든 coordinate에 같은 bit 수를 쓰지 않습니다. 첫 번째 KV chunk에서
channel별 평균 절댓값을 계산하고, 크기가 가장 큰 `high_channels`개 channel을
outlier channel로 선택합니다. 기본 정책은 `high_channels=head_dim//4`입니다.
따라서 `head_dim=128`이면 32/96개, `head_dim=64`이면 16/48개 channel로 나누어
각각 high group에 4-bit, low group에 2-bit를 사용합니다.

```mermaid
flowchart LR
    A["첫 KV chunk"] --> B["channel별 mean(abs(x))"]
    B --> C["상위 32개 channel 선택"]
    C --> D["high group<br/>32 channels, 4-bit"]
    C --> E["low group<br/>96 channels, 2-bit"]
    D --> F["고정된 channel layout으로 이후 token 압축"]
    E --> F
```

High/low group은 서로 독립적으로 norm을 분리하고 dense rotation과 Lloyd-Max
quantization을 수행합니다. 선택된 channel index는 cache layer가 유지되는 동안
고정되므로 token마다 selection mask를 저장하지 않습니다.

- **장점:** 4로 나누어지는 `head_dim`에서 평균 index bit 수는 2.5 bits/value.
  예를 들어 128차원에서는 `(32*4 + 96*2) / 128 = 2.5`
- **용도:** 중요한 channel에 더 많은 bit를 배정하는 mixed-precision 연구
- **payload:** 두 group의 packed index와 FP16 norm 2개, 총 44 B/vector
- **주의:** 여기서 outlier는 개별 token의 큰 값이 아니라 calibration chunk에서
  지속적으로 크다고 판단된 **channel**을 의미함
- **주의:** 첫 chunk가 이후 token의 channel 중요도를 대표한다는 가정이 있으며,
  offline calibration 결과는 `set_outlier_indices()`로 명시적으로 주입할 수 있음
- **주의:** calibration data에 따라 선택이 달라지며 production의
  `turbo2/3/4`와 동일한 format이 아님

## Payload와 static data의 차이

Index는 실제 `uint8` bitstream으로 packing됩니다. 메모리는 두 종류로 나누어
보고합니다.

- **Payload:** token이 추가될 때마다 증가하는 KV cache 데이터. Packed index,
  FP16 norm 및 policy의 exact sink/recent tensor를 포함합니다.
- **Static data:** sequence length와 관계없이 quantizer가 보유하는 rotation matrix,
  sign vector, codebook, decision boundary 및 mixed-precision channel index입니다.

현재 `TurboQuantCache`는 layer마다 K quantizer와 V quantizer를 별도로 만들며,
`KVCachePolicy`로 서로 다른 config와 exact retention 길이를 줄 수 있습니다.
따라서 standalone validation의 `static KiB`는 quantizer 하나의 값이고, 실제 HF
cache의 static data는 layer 수와 K/V quantizer 수에 따라 더 커집니다. 향후 HTP
구현에서는 동일한 WHT sign과 codebook을 graph 또는 op package 상수로 공유할 수
있습니다.

## CPU reference 평가지표

`scripts/validate_reference.py`는 unit-norm random vector `N`개와 unit-norm query
`M`개를 만들고, 각 preset의 reconstruction 품질과 저장 비용을 출력합니다.

```text
preset                  MSE     cosine     IP MSE     IP bias   payload/vector   static KiB
```

기본 인자 `dimension=128`, `vectors=256`, `queries=64`, `seed=7`로 실행한
출력 중 위에서 설명한 mode를 발췌한 예시는 다음과 같습니다.

```text
preset                 MSE   cosine (%)     IP MSE     IP bias   payload/vector   static KiB
--------------------------------------------------------------------------------------------
fp16                   0.00        100.00       0.00  -7.16e-09        256.00 B        0.00
tq4-lm             9.66e-03         99.53   7.70e-05   3.71e-05         66.00 B       64.12
tq4-lm-wht         9.34e-03         99.54   7.30e-05  -6.73e-05         66.00 B        1.12
tq4-uniform        1.36e-02         99.33   1.06e-04   1.07e-05         66.00 B        1.12
tq2-4              8.56e-02         95.65   6.74e-04   2.43e-04         44.00 B       41.15
```

이 고정 seed 예시에서는 `tq4-lm-wht`가 compressed preset 중 reconstruction
MSE와 IP MSE가 가장 작고, `tq2-4`가 가장 작은 payload를 제공하는 대신 오차가
커집니다. `tq4-lm-wht`와 `tq4-lm`의 차이는 rotation뿐이므로 WHT와 dense Haar를
통제 비교할 수 있고, `tq4-lm-wht`와 `tq4-uniform`의 차이는 codebook뿐이므로
Lloyd-Max와 uniform quantization을 통제 비교할 수 있습니다.
이 숫자는 synthetic random vector에 대한 결과이며 실제 모델의 우열을 확정하지
않습니다. `fp16` error도 정확히 0이라기보다 위 표시 정밀도에서 0으로 반올림되어
보일 수 있습니다.

### `MSE`: vector reconstruction error

현재 코드에서 `MSE`는 coordinate 전체의 일반적인 element-wise mean이 아니라,
각 vector의 squared L2 error를 구한 뒤 vector들에 대해 평균한 값입니다.

```text
MSE = (1/N) * sum_i ||x_i - x_hat_i||_2^2
```

- **낮을수록 좋음**, 완전히 같으면 0
- 같은 `head_dim`과 입력 정규화 조건에서 preset 사이 reconstruction 정확도를 비교
- 현재 validation 입력은 unit norm이므로 squared L2 distortion으로 해석 가능
- 다른 `head_dim` 또는 norm 분포에서 얻은 숫자를 그대로 비교하면 안 됨

### `cosine`: 방향 보존 정도

원본과 복원 vector가 같은 방향을 가리키는지 측정합니다.

```text
cosine = (1/N) * sum_i
         dot(x_i, x_hat_i) / (||x_i||_2 * ||x_hat_i||_2)
```

- **높을수록 좋음**, 이상적인 값은 1
- 크기보다 방향에 민감하므로 norm error와 coordinate error를 모두 보여주는 MSE와
  함께 확인해야 함
- cosine이 높아도 attention의 중요한 query 방향에서 error가 크면 실제 모델
  품질이 나쁠 수 있음

### `IP MSE`: query-key inner-product error

모든 query와 모든 원본/reconstruction vector 쌍의 inner product 차이를
측정합니다.

```text
IP MSE = (1/(M*N)) * sum_j sum_i
         (dot(q_j, x_hat_i) - dot(q_j, x_i))^2
```

- **낮을수록 좋음**, 이상적인 값은 0
- `Q * K^T` attention score를 얼마나 보존하는지 보는 synthetic 지표
- mode별 inner-product preservation을 비교할 때 유용
- softmax, attention scaling, mask, V accumulation 및 model layer propagation은
  포함하지 않으므로 낮은 IP MSE가 실제 perplexity나 generation 품질을 보장하지 않음

### `IP bias`: inner-product error의 평균 방향성

```text
IP bias = (1/(M*N)) * sum_j sum_i
          (dot(q_j, x_hat_i) - dot(q_j, x_i))
```

- **절댓값이 낮을수록 좋음**, 이상적인 값은 0
- 양수/음수 부호는 각각 평균적인 과대/과소 추정을 뜻함
- 유한한 query/vector 표본에서는 정확히 0일 필요가 없음
- 작은 bias가 작은 variance 또는 작은 IP MSE를 보장하지 않으므로 두 열을 함께 비교

### `payload/vector`: KV vector 하나의 실제 payload bytes

```text
payload/vector = compressed.payload_nbytes / number_of_vectors
```

- **낮을수록 cache가 작음**
- Packed index와 저장된 FP16 norm을 포함
- Rotation matrix, codebook 등 static data는 제외
- Python object, list, tensor allocator, alignment 및 chunk metadata overhead는 제외

동일한 preset을 K와 V에 사용하는 full-attention cache의 순수 payload는 다음처럼
대략 환산할 수 있습니다.

```text
KV payload ~= payload/vector
              * 2                 # K와 V
              * num_layers
              * num_kv_heads
              * sequence_length
              * batch_size
```

실제 값은 padding, layer별 policy 및 K/V에 서로 다른 preset을 사용하는 경우에
달라집니다.

### `static KiB`: quantizer 고정 데이터 크기

```text
static KiB = quantizer.static_nbytes / 1024
```

- Sequence length와 무관하며 token이 늘어도 증가하지 않음
- Dense rotation matrix, WHT sign vector, codebook, decision boundary,
  calibrated channel index를 포함
- 작은 값이 항상 좋은 품질을 의미하지는 않지만 배포 시 binary 크기와 상수
  memory 비용을 판단하는 데 유용
- 특히 dense rotation은 `O(head_dim^2)`, signed WHT는 `O(head_dim)` static data를
  사용하므로 두 rotation 방식의 구현 비용 차이를 잘 보여줌

`metrics.py`는 표에 표시되지 않는 `relative_l2`, `ip_max_abs`도 계산할 수
있습니다. 이는 평균 상대 error와 가장 큰 단일 inner-product error를 진단할 때
사용합니다.

## 기존 개발 환경 사용

```bash
cd ~/git/TurboQuant-QNN
source ~/turboquant-dev-venv/bin/activate
```

Local development에는 별도의 설치가 필요하지 않습니다.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python scripts/validate_reference.py
```

필요한 경우 editable install을 사용할 수 있습니다.

```bash
python -m pip install -e .
```

실제 dataset 기반 평가에는 별도 optional dependency를 설치합니다.

```bash
python -m pip install -e '.[eval]'
```

## Hugging Face 평가

`TurboQuantCache`는 `past_key_values`로 전달되며 Transformers를 전역적으로
patch하지 않습니다. 따라서 Llama 및 Qwen 계열 attention은 기존 cache
interface를 통해 packed cache를 사용합니다.

기본 정확도 평가 모델은 **[`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B)를
BF16으로 단일 CUDA GPU에서 실행**하는 구성입니다. Qwen3-8B는 약 8.20B parameter이고
BF16 checkpoint가 약 16.40 GB여서
24 GB VRAM에 KV와 실행 여유를 남깁니다. 반면
[`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B)는 약 14.80B parameter이고
BF16 checkpoint만 약 29.60 GB이므로 24 GB VRAM 단일 GPU 기본값으로는 부적합합니다.
14B를 4/8-bit weight quantization이나 CPU offload로 실행하면 KV-cache 양자화만의
정확도 영향을 분리하기 어려워 기본 quality gate에서는 사용하지 않습니다.

모델 forward와 attention은 CUDA에서 실행하지만 compressed payload, rotation 및
dequantization은 CPU reference에 남아 있습니다. 복원한 past K/V를 attention 직전에
GPU로 옮기는 bridge이므로 이 evaluator는 **정확도 reference이며 throughput
benchmark가 아닙니다**.

`--device`와 `--dtype`의 기본값 `auto`는 CUDA가 있으면 이를 선택하고 checkpoint의
dtype을 유지합니다. 아래처럼 명시하면 24 GB 환경의 의도를 재현할 수 있으며,
`eval` extra의 `accelerate`가 model을 선택한 GPU에 직접 적재하는 경로를 지원합니다.
`torch.cuda.is_available()`이 false이면서 CUDA driver mismatch 경고가 나오면 설치된
driver와 맞는 [공식 PyTorch CUDA wheel](https://pytorch.org/get-started/locally/)을
사용해야 합니다. RTX 3090/driver 560.94 검증 환경은 PyTorch 2.13.0의 CUDA 12.6
wheel을 사용했습니다.

다음 명령은 기본 8B 모델을 내려받고 위 표의 mode와 별도
`tq4-uniform` ablation을 BF16/CUDA에서 평가합니다.

```bash
PYTHONPATH=src python scripts/evaluate_hf.py \
  --model Qwen/Qwen3-8B \
  --device cuda \
  --dtype bfloat16 \
  --text-file /path/to/evaluation.txt \
  --max-tokens 2048 \
  --chunk-size 128 \
  --modes fp16,tq4-lm,tq4-lm-wht,tq4-uniform,tq2-4
```

이미 cache된 모델/tokenizer만 사용하고 그 다운로드에 network로 접근하지 않으려면
`--local-files-only`를 추가합니다.

의미 있는 perplexity 결과를 얻으려면 실제 사용 환경을 대표하는 local corpus를
사용해야 합니다. 내장 text는 smoke test 용도입니다.

WikiText-2 test split을 직접 불러와 fp16 대비 상대 perplexity delta까지 기록하려면
다음처럼 실행합니다. `--max-relative-perplexity-delta`를 지정하면 어느 compressed
preset이든 허용치를 넘을 때 non-zero로 종료합니다. 아래 명령은 현재 문서의
주요 mode와 별도 uniform ablation을 명시하므로 정기 benchmark/CI에 사용할 수
있습니다.

```bash
PYTHONPATH=src python scripts/evaluate_hf.py \
  --model Qwen/Qwen3-8B \
  --device cuda \
  --dtype bfloat16 \
  --dataset Salesforce/wikitext \
  --dataset-config wikitext-2-raw-v1 \
  --dataset-split test \
  --max-tokens 1024 \
  --chunk-size 128 \
  --kv-read-contract exact_current \
  --modes fp16,tq4-lm,tq4-lm-wht,tq4-uniform,tq2-4 \
  --max-relative-perplexity-delta 0.10
```

이 10% 기준은 `exact_current` KV read contract에서 정의한 품질 기준이므로
명령에도 그 계약을 명시합니다. 저장된 Qwen3-8B 1,024-token `exact_current`
측정의 Phase 1 reference preset이 이 gate를 통과했습니다. 공개 evaluator의
기본값인 `current_packed`는 현재 chunk까지 압축하는 더 엄격한 조건이므로 이
gate를 그대로 적용하지 않으며, 해당 실측값은
[Phase 1 대표 표](#qwen3-8b--wikitext-2-primary-quality-result)와
[EXACT_CURRENT 참고 결과](#kv-read-contract-reference-exact_current)에
기록했습니다. 더 긴 context나 다른 corpus/model에 대한 승인은 해당 조건으로
다시 측정해야 합니다.

출력 JSON에는 preset별 `perplexity_delta_vs_fp16`과
`relative_perplexity_delta_vs_fp16`이 포함됩니다. `fp16`을 `--modes`에서 빼도
delta 계산을 위한 baseline pass는 자동으로 별도 실행합니다. Qwen checkpoint가
BF16 logits를 출력하더라도 NLL은 항상 FP32로 계산합니다. BF16에서
cross-entropy를 누적하면 이 짧은 평가에서도 baseline PPL이 수% 움직이기 때문에
quality gate용 수치로 사용할 수 없습니다.

자동 테스트는 외부 checkpoint 다운로드 없이 deterministic tiny Qwen3의 실제
eager attention을 `head_dim=128`로 실행합니다. 모든 compressed preset에 대해
fp16 대비 logit RMSE와 relative perplexity delta를 assert하므로 cache/attention
연동 회귀를 잡지만, random weight 모델의 수치가 pretrained 모델 품질을 대신하지는
않습니다. 최종 품질 판단에는 위 dataset 평가를 사용해야 합니다.

### Qwen3-8B / WikiText-2 primary quality result

실제 `Qwen/Qwen3-8B` revision
`b968826d9c46dd6066d109eabc6255188de91218`을 BF16/CUDA SDPA로 적재하고,
WikiText-2 raw test split revision
`b08601e04326c79dfdd32d625aee71d232d685c3`의 처음 1,024 token을
128-token chunk로 측정했습니다. 전체 report와 model/dataset/token hash,
library version, source fingerprint는
[`benchmarks/qwen3-8b-wikitext2.json`](benchmarks/qwen3-8b-wikitext2.json)에
보존했습니다. RTX 3090에서 peak CUDA reservation은 15.55 GiB였습니다.

이 절의 8B·4B·1.7B 세 표는 모두 **BF16/CUDA, `chunk_size=128`,
KV read contract `current_packed`** 조건입니다. 평가는 128-token causal chunk
7개와 마지막 127-token chunk를 처리하는 **blockwise perplexity** 측정이며, 일반적인
`prefill + M=1 decode` 측정이 아닙니다. `current_packed`에서는 현재 128-token
chunk도 cache에 압축 저장한 뒤 그 packed 표현을 복원해 attention에 사용하므로,
모델이 "지금 처리 중인 블록"의 K/V 양자화에 얼마나 민감한지를 모델 크기별로
같은 조건에서 비교할 수 있는 엄격한 공통 baseline입니다. 현재 chunk를 원본
정밀도로 넘기는 `exact_current` 결과는 아래
[EXACT_CURRENT 참고 결과](#kv-read-contract-reference-exact_current)에 별도로
정리했습니다.

**Qwen3-8B** (revision `b968826d9c46dd6066d109eabc6255188de91218`, fp16 PPL 7.13)

| Mode | Rotation | QJL | Perplexity | fp16 대비 상대 delta | KV payload (MiB) | Payload 감소 |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| `fp16` | — | X | 7.13 | 0.00% | 143.86 | 0.00% |
| `tq4-lm` | R.R. | X | 7.64 | +7.15% | 37.09 | 74.22% |
| `tq4-lm-wht` (Phase 2 후보) | WHT | X | 7.35 | +3.04% | 37.09 | 74.22% |
| `tq2-4` | R.R. | X | 7.76 | +8.84% | 24.73 | **82.81%** |
| `tq4-lm-qjl` | R.R. | O (K only) | 8.55 | +19.85% | 37.65 | 73.83% |

`current_packed` 조건에서 `tq4-lm-wht`의 관측값은 PPL 7.35, fp16 대비
+3.04%로 이 표의 압축 mode 중 가장 낮습니다. 후보의 payload는 37.09 MiB로
fp16보다 74.22% 작았고 static data는 0.08 MiB입니다. 이는 dense `tq4-lm`의
static data 4.51 MiB보다 98.25% 작은 값입니다. `tq2-4`는 +8.84%로 payload를
82.81% 줄인 가장 공격적인 mode입니다.

동일한 Lloyd-Max codebook을 쓰는 `tq4-lm`(+7.15%)과 비교하면 이 8B 표본에서
WHT 후보의 상대 PPL delta가 4.11%p 낮아, 현재 chunk까지 압축하는 조건에서
rotation의 영향이 뚜렷해집니다. 주 결과표에서 제외한 non-TurboQuant
`tq4-uniform` ablation(+5.23%)과 비교하면 동일한 WHT 위의 Lloyd-Max 후보가
2.18%p 낮아 codebook의 영향을 분리해 볼 수 있습니다. 진단용 `tq3-lm`은
+21.71%입니다. 이 차이는 한 모델과 1,024-token 표본의 관측이며 장문 context나
HTP 실행 성능을 대신하지 않습니다.

10% 상대 delta 기준은 `exact_current` 계약에서 정의한 품질 기준이므로, 이 표에는
통과/실패 판정으로 다시 적용하지 않았습니다.

동일 입력의 TurboQuant mode와 별도 `tq4-uniform` ablation을 함께 재현하는
pinned 명령은 다음과 같습니다.

```bash
PYTHONPATH=src python scripts/evaluate_hf.py \
  --model Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --device cuda \
  --dtype bfloat16 \
  --dataset Salesforce/wikitext \
  --dataset-config wikitext-2-raw-v1 \
  --dataset-revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --dataset-split test \
  --max-tokens 1024 \
  --chunk-size 128 \
  --threads 8 \
  --kv-read-contract current_packed \
  --modes fp16,tq4-lm,tq4-lm-wht,tq4-uniform,tq2-4,tq3-lm,tq4-lm-qjl
```

이 전체 측정 명령에는 main table 밖의 `tq4-uniform` ablation도 포함되므로
global threshold를 넣지 않습니다.

### Qwen3-4B / Qwen3-1.7B / WikiText-2 배포 타깃 크기 측정

8B는 실제 Qualcomm 모바일 배포 예산을 넘어서므로, 문서 §11이 권장하는 배포
타깃 크기인 `Qwen/Qwen3-4B`(약 4.02B)와 `Qwen/Qwen3-1.7B`(약 1.72B)를 8B와
**동일한 조건**(BF16/CUDA SDPA, WikiText-2 raw test split revision
`b08601e04326c79dfdd32d625aee71d232d685c3`의 처음 1,024 token, 128-token chunk,
KV read contract `current_packed`, FP32 loss)으로 측정했습니다. 전체 report와
model/dataset/token hash는
[`benchmarks/qwen3-4b-wikitext2.json`](benchmarks/qwen3-4b-wikitext2.json)와
[`benchmarks/qwen3-1.7b-wikitext2.json`](benchmarks/qwen3-1.7b-wikitext2.json)에
보존했습니다. RTX 3090 peak CUDA reservation은 4B 7.78 GiB,
1.7B 4.10 GiB였습니다.

세 표의 `Rotation` 표기는 위 mode 표와 같습니다. `tq4-uniform`은
non-TurboQuant ablation이므로 이 주 결과표들에는 포함하지 않습니다.

**Qwen3-4B** (revision `1cfa9a7208912126459214e8b04321603b3df60c`, fp16 PPL 9.99)

| Mode | Rotation | QJL | Perplexity | fp16 대비 상대 delta | KV payload (MiB) | Payload 감소 |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| `fp16` | — | X | 9.99 | 0.00% | 143.86 | 0.00% |
| `tq4-lm` | R.R. | X | 11.36 | +13.72% | 37.09 | 74.22% |
| `tq4-lm-wht` (Phase 2 후보) | WHT | X | 11.57 | +15.84% | 37.09 | 74.22% |
| `tq2-4` | R.R. | X | 10.46 | +4.71% | 24.73 | **82.81%** |
| `tq4-lm-qjl` | R.R. | O (K only) | 13.00 | +30.10% | 37.65 | 73.83% |

**Qwen3-1.7B** (revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, fp16 PPL 10.74)

| Mode | Rotation | QJL | Perplexity | fp16 대비 상대 delta | KV payload (MiB) | Payload 감소 |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| `fp16` | — | X | 10.74 | 0.00% | 111.89 | 0.00% |
| `tq4-lm` | R.R. | X | 19.04 | +77.29% | 28.85 | 74.22% |
| `tq4-lm-wht` (Phase 2 후보) | WHT | X | 18.94 | +76.40% | 28.85 | 74.22% |
| `tq2-4` | R.R. | X | 18.00 | +67.57% | 19.23 | **82.81%** |
| `tq4-lm-qjl` | R.R. | O (K only) | 184.78 | +1620.62% | 29.28 | 73.83% |

8B·4B·1.7B 세 표는 각 모델당 한 번의 `current_packed` 실행에서 나온 값이며, 세
benchmark JSON과 동일합니다. 모든 행이 token SHA-256
`ae46131c472fb934ac92ae915653e701d96b69bdae8d6ac298a012dbb292b00f`와 하나의 평가
source fingerprint를 공유하므로 한 파일 안에 서로 다른 구현이나 서로 다른 KV read
contract의 수치가 섞여 있지 않습니다. 각 JSON은 `evaluation.kv_read_contract`에
계약명을 기록합니다.

위 `tq4-lm-wht` PPL 18.94는 **BF16/CUDA, `chunk_size=128`, `current_packed`**
결과입니다. Phase 2 deployment baseline도 동일한 `chunk_size=128` scoring
protocol로 측정하며, BF16/CUDA와 W16A16 Host/S26 수치 경로의 차이는
[별도의 deployment baseline](#phase-2-대표-ppl-baseline)으로 구분합니다.

이 배포 타깃 측정에서 관찰되는 핵심은 다음과 같습니다.

- **이 표본에서는 작은 모델일수록 더 민감합니다.** `tq4-lm-wht` 기준
  8B +3.04% → 4B +15.84% → 1.7B +76.40%입니다. 세 Qwen3 checkpoint와
  1,024-token 표본에서 관찰한 경향이며, 모델 크기만의 인과관계를 뜻하지 않습니다.
- **1.7B에서는 표시된 compressed preset 모두 열화가 큽니다.** 가장 좋은
  `tq2-4`가 +67.57%, `tq4-lm-wht`가 +76.40%, `tq4-lm`이 +77.29%입니다.
  `tq4-lm-qjl`(+1620.62%)과 진단용 `tq3-lm`(+3185.82%)은 붕괴합니다.
- **rotation의 이득은 큰 모델에서 뚜렷합니다.** 8B에서 `tq4-lm-wht`(+3.04%)가
  dense `tq4-lm`(+7.15%)보다 4.11%p 낮습니다. 4B에서는 순서가 뒤집혀
  `tq4-lm`(+13.72%)이 `tq4-lm-wht`(+15.84%)보다 낮고, 1.7B에서는 두 mode가
  0.89%p 차이로 사실상 같습니다.
- **outlier 채널 보호(mixed)는 작은 모델일수록 상대적으로 유리합니다.**
  `tq2-4`(2.5-bit)가 4B +4.71%, 1.7B +67.57%로 두 크기 모두 4-bit 대칭
  preset보다 낫습니다. 8B에서는 +8.84%로 오히려 4-bit보다 높습니다.
- **QJL residual 자체는 효과가 있지만 4-bit 예산 배분은 불리합니다.** matched
  3-bit control인 `tq3-lm`보다 PPL이 8B 8.68→8.55, 4B 14.96→13.00,
  1.7B 352.88→184.78로 낮아집니다. 그러나 같은 총 4-bit 예산을 Lloyd-Max에
  모두 사용한 `tq4-lm`보다는 세 모델 모두 나쁩니다.
- **non-TurboQuant `tq4-uniform` ablation**은 8B +5.23%, 4B +11.75%,
  1.7B +254.76%입니다. 1.7B에서 Lloyd-Max 대비 격차가 크게 벌어지므로 배포
  타깃에서 codebook 선택이 중요하다는 점은 이 조건에서도 유지됩니다.

정리하면 이 `current_packed` baseline은 "지금 처리 중인 128-token 블록의 K/V까지
4-bit로 압축했을 때" 모델 크기별 민감도를 같은 조건에서 비교한 것입니다. 8B는
한 자릿수 퍼센트로 견디지만 배포 타깃(1.7B/3–4B)에서는 대칭 preset만으로는
부족하며, 비대칭 K/V 정책(K bit 상향 + token-0 sink + outlier 채널 보호)이
필요하다는 방향은 유지됩니다. 위 표의 대칭 preset run은 그 조합을 포함하지
않습니다. 현재 chunk를 원본 정밀도로 넘기면 같은 preset의 수치가 크게 달라지므로,
두 계약의 값을 조건 표시 없이 같은 표에서 비교하면 안 됩니다.

### KV read-contract reference (`exact_current`)

`exact_current`는 과거 chunk만 packed cache에서 복원하고 **현재 chunk는 원본
K/V를 attention에 전달**합니다. 아래 값은 같은 model revision, 입력과
`chunk_size=128`을 사용한 기존 Phase 1 결과입니다.

| Model | Mode | `exact_current` | `current_packed` | 차이 |
| --- | --- | ---: | ---: | ---: |
| 8B | `tq4-lm-wht` | 7.16 | 7.35 | +2.66% |
| 8B | `tq4-lm` | 7.11 | 7.64 | +7.39% |
| 4B | `tq4-lm-wht` | 10.43 | 11.57 | +10.95% |
| 4B | `tq4-lm` | 10.64 | 11.36 | +6.78% |
| 1.7B | `tq4-lm-wht` | 11.78 | 18.94 | +60.88% |
| 1.7B | `tq4-lm` | 12.71 | 19.04 | +49.75% |

`fp16` mode는 이 세 측정에서 두 계약이 동일한 값을 냅니다(8B 7.13, 4B 9.99,
1.7B 10.74). FP16은 BF16보다 가수 비트가 많으므로 FP16 표현 범위 안의 값은
왕복해도 손실이 없고, 이 표본의 K/V가 모두 그 범위에 있었기 때문입니다(범위를
넘으면 clamp되어 값이 달라집니다). 나머지 mode의 차이가 materialize 경로의
부작용이 아니라 4-bit 양자화 자체의 효과임을 보여 주는 null control입니다.

기존 fp16 대비 10% 상대 delta 기준은 이 `exact_current` 조건에서 정의한 품질
기준입니다. `current_packed` 주 결과표에는 통과/실패로 다시 적용하지 않았습니다.

1.7B의 fp16과 `tq4-lm-wht`는 현재 evaluator에서도 동일하게 재현했습니다.
4B·8B 값은 이전 source fingerprint의 보존 결과이므로 엄밀한 동일-source
ablation이 아니라 참고 비교입니다.

`exact_current` 전체 결과는
[`benchmarks/qwen3-8b-wikitext2-exact-current.json`](benchmarks/qwen3-8b-wikitext2-exact-current.json),
[`benchmarks/qwen3-4b-wikitext2-exact-current.json`](benchmarks/qwen3-4b-wikitext2-exact-current.json),
[`benchmarks/qwen3-1.7b-wikitext2-exact-current.json`](benchmarks/qwen3-1.7b-wikitext2-exact-current.json)에
원본 그대로 보존했습니다. 재현하려면 위 명령에서
`--kv-read-contract exact_current`를 사용하세요.

### Qwen3-8B CUDA smoke

실제 `Qwen/Qwen3-8B` revision
`b968826d9c46dd6066d109eabc6255188de91218`(8,190,735,360 parameters)을 RTX
3090에서 BF16으로 직접 적재해 8-token chunk 여러 개와 `tq4-lm` compressed past
cache를 실행했습니다. Peak CUDA allocation은 15.28 GiB, reservation은 15.30
GiB로 24 GB VRAM 안에 들어왔습니다. 재현 정보와 수치는
[`benchmarks/qwen3-8b-cuda-smoke.json`](benchmarks/qwen3-8b-cuda-smoke.json)에
보존했습니다. 내장 57-token text에서 관측한 PPL delta는 +3.46%, payload 감소는
74.22%였지만 이 artifact는 loader/cache 경로만 확인하는 **smoke-only**입니다.
품질 판정에는 위 WikiText-2 primary report를 사용합니다.

### Historical Phase 1 Qwen3 / WikiText-2 정확도 측정

실제 `Qwen/Qwen3-0.6B` checkpoint와 WikiText-2 raw test split의 처음 1,024
token으로 측정한 historical Phase 1 결과를
[`benchmarks/qwen3-0.6b-wikitext2.json`](benchmarks/qwen3-0.6b-wikitext2.json)에
저장했습니다. 이 artifact는 진단 재현과 regression 비교를 위해 그대로 보존하며
Qwen3-8B의 품질 또는 gate 통과를 의미하지 않습니다. Model revision, dataset/token
hash, library version 및 당시 평가 코드 fingerprint가 함께 저장되어 있고, 기본
테스트는 report의 유한성·delta 계산과 historical fingerprint가 바뀌지 않았는지
검증합니다.

| Mode | Perplexity | fp16 대비 상대 delta | KV payload (MiB) |
| --- | ---: | ---: | ---: |
| `fp16` | 12.86 | 0.00% | 111.89 |
| `tq4-lm` | 27.40 | +113.02% | 28.85 |
| `tq4-uniform` | 52.22 | +306.01% | 28.85 |
| `tq2-4` | 32.78 | +154.89% | 19.23 |

이 historical 0.6B run에서는 표에 표시한 세 compressed mode가 모두 fp16 대비
상대 PPL delta 10% 기준을 통과하지 못했습니다. 현재 quality 판정은 위 8B
primary report로 대체되었습니다.

당시 0.6B/Qwen2.5 비교 범위에서 수행한 원인 진단의 수치와 반증된 가설은
[`benchmarks/qwen3-0.6b-kv-diagnostics.json`](benchmarks/qwen3-0.6b-kv-diagnostics.json)에
별도로 기록했습니다. 핵심은 다음과 같습니다.

- real K/V의 회전 후 분포와 reconstruction error는 sphere-marginal 이론과 일치해
  코드북/분포 불일치는 원인이 아니었음
- K top-32 채널은 energy의 평균 87.00%를 차지하지만 V top-32는 34.50%뿐이어서
  동일한 mixed policy를 K/V에 쓰면 V만 불필요하게 손상됨
- 후반 query의 token-0 attention mass는 layer 평균 51.00%지만 token-0 norm은
  오히려 작아, sink는 large-norm이 아니라 Q/K 방향 정렬 현상이었음
- 현재 chunk까지 즉시 양자화하는 KV read 계약과 BF16 loss 누적이 이 표본의
  PPL을 크게 키웠음. 위 표는 그 진단 이후 `exact_current`와 FP32 loss로 다시
  측정한 값임. 두 계약은 이후 평가 시 명시적으로 선택하는 조건이 되었고,
  Phase 1 공통 baseline은 `current_packed`로 옮겨졌음
- Qwen2.5-1.5B/512-token 대조에서 global `tq4-lm`은 +544.60%였음.
  당시 0.6B/1.5B 범위에서는 모델 크기 하나만으로 원인을 설명할 수 없었지만,
  현재 `current_packed` baseline의 8B(`tq4-lm-wht` +3.04%) → 4B(+15.84%) →
  1.7B(+76.40%) 추세는 scale에 따라 robustness가 크게 달라짐을 보여 주므로 그
  결론을 다른 크기로 일반화할 수 없음

동일 입력을 재현하는 명령은 다음과 같습니다.

```bash
PYTHONPATH=src python scripts/evaluate_hf.py \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --dataset Salesforce/wikitext \
  --dataset-config wikitext-2-raw-v1 \
  --dataset-revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --dataset-split test \
  --max-tokens 1024 \
  --chunk-size 128 \
  --threads 8 \
  --modes fp16,tq4-lm,tq4-uniform,tq2-4
```

## Reference data flow

```text
K/V head vector
  -> 현재 attention에는 원본 K/V 전달
  -> 저장 policy에서 exact sink/recent와 compressed middle 분리
  -> middle: FP32 normalization + rotation + scalar quantization
  -> packed indices + FP16 norm
  -> 다음 attention부터 past middle cache를 CPU dequantization
```

`update()`는 저장된 past를 복원한 뒤 현재 원본 K/V를 이어 붙여 attention에
반환하고, 현재 K/V 자체는 policy에 따라 저장합니다. attention을 호출할 때마다
`materialize()`가 저장된 past chunk를 복원하므로 호출 한 번의 dequantization 양은
현재 sequence length에 선형이고, 한 token씩 길이 `L`까지 decode하면 누적 복원량은
`O(L^2)`입니다.
Dense rotation preset은 vector당 `O(head_dim^2)` inverse도 수행하므로 이 경로는
메모리 layout과 정확도 검증용이지 long-context 처리량 reference가 아닙니다.
이는 1단계에서 수치적 동작과 안정적인 packed layout을 확립하기 위한 의도적인
구현입니다. 이후 HTP fused attention operation은 전체 dequantized cache를
materialize하지 않고 packed cache를 직접 사용해야 합니다.

## 현재 범위

- Quantizer와 compressed payload는 CPU tensor만 지원. HF model은 CUDA에서 실행할
  수 있고 CPU reference cache가 복원한 past K/V를 model device로 다시 전달
- Llama/Qwen 계열 모델을 위한 dynamic full-attention cache. `layer_types`에
  sliding/chunked/기타 attention이 있거나, layer type 정보 없이
  `sliding_window`/`attention_chunk_size`가 설정된 모델은 생성 시 `ValueError`로
  거부하여 full-attention mask로 조용히 실행되지 않음
- 이 목록은 Phase 1 CPU reference library의 범위입니다. Phase 2의 QNN graph,
  Android runtime 및 application-managed device KV buffer와 Phase 3의 HTP KV
  append custom-op package는 아래 배포 런북에 별도로 구현되어 있습니다.
  Attention custom op는 Phase 4 범위입니다.
- Dense QR rotation은 논문 reference이며 signed WHT는 구현 변형
- `crop()`으로 recent window보다 깊게 speculative rollback하면 이미 middle에서
  양자화된 token의 원본 FP16 값을 복구할 수 없습니다. 순서와 cache 길이는
  정확하지만, rollback 뒤 recent exact 구간은 다시 채워질 때까지 설정값보다 짧을
  수 있으므로 speculative decoding 품질은 별도 검증 대상입니다.

## QNN 빌드 · 디바이스 배포 런북 (Phase 2)

### Phase 2B — S26 CPU + HTP 단일 decoder layer

공식 대상 모델은 **Qwen3-1.7B, 4B, 8B**이며 첫 온디바이스 vertical slice는
Qwen3-1.7B layer 0입니다. 0.6B는 공식 타깃에서 제외합니다.

새 하네스는 한 decoder layer 안에서 다음 경로를 실제 S26에서 연결합니다.

- Q/K/V/O 및 gate/up/down linear: **S26 HTP**, W8A16
- RMSNorm, RoPE, `tq4-lm-wht` KV cache/attention, residual, SiLU/multiply: **S26 CPU**
- 연속 실행에서 압축된 과거 cache를 실제로 읽음
- packed KV: **S26 CPU 소유 `tqkv-device-v2` 고정 mmap**, 64-byte aligned LHTC planes
- QNN native uFxp16과 float32 file bridge를 구분하고 논리적 boundary 제출 호출/byte를 산정

export → 14개 DLC 빌드 → x86 ABI 사전검증 → Android stage → S26 실행 절차는
[Phase 2B 단일 layer 런북](docs/phase2_device_layer.md)을 따릅니다.

이 경로는 모든 수치 계산이 S26에서 일어나는 correctness harness입니다. CPU-owned
device KV ABI는 구현됐지만, 아직 전체 28개 layer/LM head 생성이나 QNN에 등록된
상주형 rpcmem/DMA-BUF zero-copy runtime 완료를 의미하지 않습니다.
또한 이 단일-layer runner는 `packed past + exact current` 비교를 보존하는 legacy
경로입니다. 최종 HTP interface를 흉내 낸 교체 가능한 Native API는 아래 Phase 5
persistent runtime에 적용됩니다.

### Phase 5 — 선택 가능한 Qwen3 전체 모델 persistent runtime

전체 모델 경로는 Qwen3-4B를 대표 baseline으로 사용하고 Qwen3-1.7B도 같은
코드에서 선택할 수 있습니다. 4B는 36개 decoder layer의
`q/k/v/o/gate/up/down`과 LM head를 prefill/decode shape별 QNN graph로
변환하여 총 506개 graph를 만들고, decoder 4개 layer씩 9개 context와 LM-head
context 하나로 구성합니다. `chunk_ppl_128` profile은 prefill shape만 사용하므로
253개 graph입니다. 1.7B는 기존 28-layer, 394-graph(해당 profile에서는 197개)
구성을 유지합니다. embedding, norm, RoPE, TurboQuant attention/KV와 elementwise
연산은 S26 CPU, linear graph는 S26 HTP에서 실행됩니다.

HTP linear 수치 profile과 KV-cache 정책은 서로 독립적인 축입니다.

| HTP linear profile | Q/K/V | O projection · MLP · LM head | activation calibration | 용도 |
| --- | --- | --- | --- | --- |
| `all_fp16_v1` | FP16 | FP16 | 불필요 | **기본값**, 빠른 정확도·기능 실험 |
| `all_w8a16_per_row_v1` | W8A16 | W8A16 | 필요 | 기존 대조군 |
| `qkv_w16a16_rest_w8a16_per_row_v1` | W16A16 | W8A16 | 필요 | mixed-precision 원인 분리 |
| `all_w16a16_per_row_v1` | W16A16 | W16A16 | 필요 | 양자화 비교 baseline |

위 표의 A16 세 행에는 activation calibration이 `필요`합니다. 네 profile 모두
FP16 KV와 `tq4-lm-wht` KV 양쪽으로 실행할 수 있습니다. FP16 graph는 IEEE FP16
값을 직접 전달하므로 activation scale·offset을 정하지 않습니다. 반면 A16
고정소수점 graph는 held-out WikiText `train` activation으로 QNN input/output
scale·offset을 정합니다. 어느 경우도 TurboQuant KV quantizer 자체의 calibration을
뜻하지 않습니다.

향후 linear datatype 실험은 다음 TODO로 분리합니다. QAIRT 2.48 HTP의
FullyConnected/MatMul 지원 범위와 실제 SM8850 graph validation을 함께 확인하며,
Projection graph가 지원된다는 사실을 SiLU·multiply까지 포함한 MLP 전체 fusion
지원으로 확대 해석하지 않습니다.

- [ ] FP16 activation + block-quantized W8/W4/W2 weight profile
- [ ] quantized INT16 activation(A16) + W4/W2 weight full-model profile
- [ ] quantized INT8 activation(A8) + W8/W4 weight full-model profile
- [ ] profile별 PPL, graph build/context 시간, TTFT·TPOT, 메모리 비교

BF16은 이 Android SM8850 경로의 기본 후보로 두지 않습니다. 현재 SDK 문서의 HTP
BF16 network 지원 범위는 Windows V81 이상 플랫폼으로 한정되기 때문입니다.

4B `chunk_ppl_128` FP16 artifact를 기존 검증된 BF16 weight/static에서 파생해 실제
측정한 시간은 DLC 253개 **25분 43초**, context 10개 **55초**, Android stage 구성
약 **2분**입니다. 기존 A16에서 모델 적재·static export·32-sequence activation
capture를 합친 export 구간은 약 1시간 54분이었지만, FP16은 그중 activation
capture를 실행하지 않습니다. 위 FP16 수치는 static 재사용 빌드의 실측값이며,
모델 checkpoint를 처음부터 내려받고 weight/static까지 새로 export하는 완전한
cold build 시간으로 바꾸어 적지 않습니다.

KV 경로는 공개 C-compatible API로 분리되어 현재
`tq_kv_append_cpu → tq_decode_attention_cpu`를 호출합니다. `packed_K`, `packed_V`,
K/V metadata와 sequence metadata는 하나의 application-owned allocation을 공유하며,
두 kernel 성공 뒤 application이 commit합니다. 현재 K/V도 먼저 pack한 뒤 attention이
같은 cache만 읽는 `CURRENT_PACKED` 계약입니다. Phase 2의 CPU/CPU dispatch를 기준으로
Phase 3에서 append를 HTP로 교체했고, Phase 4에서 attention도 HTP로 연결했습니다.
상세 계약은
[Phase 2 Native custom-op 호환 API](docs/phase2_custom_op_api.md)에 있습니다.

```bash
source venv/bin/activate
export PYTHONPATH="$PWD/src"

python scripts/turboquant_full_model.py export  # 기본: all_fp16_v1, calibration 없음
python scripts/turboquant_full_model.py build
python scripts/turboquant_full_model.py context
python scripts/turboquant_full_model.py stage \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/qwen3-4b-all-fp16-v81 \
  --remote-dir /data/local/tmp/turboquant-qwen3-4b-all-fp16-v81
python scripts/turboquant_full_model.py run \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/qwen3-4b-all-fp16-v81 \
  --adb /mnt/c/adb/adb.exe \
  --remote-dir /data/local/tmp/turboquant-qwen3-4b-all-fp16-v81 \
  --resume-remote

# A16 양자화 비교가 필요할 때만 calibration profile을 명시합니다.
python scripts/turboquant_full_model.py export \
  --artifact-dir .phase2_full_model/qwen3-4b-all-w16a16-v81 \
  --linear-profile all_w16a16_per_row_v1
python scripts/turboquant_full_model.py build \
  --artifact-dir .phase2_full_model/qwen3-4b-all-w16a16-v81
python scripts/turboquant_full_model.py context \
  --artifact-dir .phase2_full_model/qwen3-4b-all-w16a16-v81
python scripts/turboquant_full_model.py stage \
  --artifact-dir .phase2_full_model/qwen3-4b-all-w16a16-v81 \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/qwen3-4b-all-w16a16-v81 \
  --remote-dir /data/local/tmp/turboquant-qwen3-4b-all-w16a16-v81
python scripts/turboquant_full_model.py run \
  --artifact-dir .phase2_full_model/qwen3-4b-all-w16a16-v81 \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/qwen3-4b-all-w16a16-v81 \
  --adb /mnt/c/adb/adb.exe \
  --remote-dir /data/local/tmp/turboquant-qwen3-4b-all-w16a16-v81 \
  --resume-remote
```

위 `--resume-remote`는 첫 실행과 중단 뒤 재개에 모두 사용할 수 있습니다. 기기에
남은 파일 중 stage SHA-256과 일치하는 것만 재사용하고, 누락되거나 달라진 부모
디렉터리 그룹만 다시 전송한 뒤 전체 원격 hash를 검증합니다.

native runner 한 PID가 모델별 persistent context binary를 read-only file-backed
`mmap`으로 열고 QNN handle과 함께 유지하되, 역직렬화된 clean page에는
`MADV_DONTNEED`를 적용합니다. CPU static tensor와 선택된 모델의 전체 KV cache도 graph 실행 전에
준비합니다. HTP는 512 MiB memory-limit hint를 사용해 필요한 graph로 lazy
switching하며, 실행 검증기는 선택된 모델·schedule로부터 context, HTP 호출 및 KV
commit 수를 다시 계산해 CPU/HTP event interleaving을 확인합니다. A16 profile의
QNN calibration은 pinned WikiText `train` 표본(4B 32개, 1.7B 16개), 평가는
`test`로 분리합니다. FP16 profile은 calibration source/payload를 만들지 않습니다.
두 경로 모두 raw weight, context, stage와 push된 기기 파일까지 SHA-256으로
fail-closed 검증합니다.
Quantized A16 profile의 Phase 5 calibration forward도 native runner와 같은 `CURRENT_PACKED`
(`tq_custom_op_current_packed_v1`) 계약을 사용합니다. 현재 legacy W8 manifest는
schema 3, structured A16 precision-profile manifest는 schema 4, calibration-free
FP16 manifest는 schema 5이고 build/context
receipt는 schema 3입니다. 이 계약보다 오래된 artifact/stage는 재사용하지 않습니다.

현재 4B `chunk_ppl_128` 실기기 baseline은 graph 253개, HTP linear 호출
2,024회, context binary mmap 10개와 `host_fallback=false`를 확인했습니다. 기본
FP16은 direct IEEE FP16 transport를, 비교 A16 profile은 input/output saturation
counter 0을 확인했습니다. 이전 1.7B 기본 프로필의 394 graph/591 HTP 호출/8
context 결과는 shape regression으로 보존합니다. 이는 배포·실행과 PPL 측정 완료를
뜻하지만, 아래 Phase 6 tensor-level correctness gate를 완화한다는 뜻은 아닙니다.

자세한 준비 조건, artifact 구성과 성공 조건은
[Phase 5 전체 모델 배포 런북](docs/phase2_full_model.md)을 참고하세요. Phase 5 smoke
통과와 Phase 6 strict correctness 및 Phase 7 성능 자격 판정은 각각 별도입니다.

### Phase 6 — S26 end-to-end correctness

Phase 5의 finite/shape smoke를 통과한 전체 모델은 **동일 수치 조건의 Host
W16A16 graph-boundary oracle**과 비교합니다. FP16 KV와 `tq4-lm-wht` KV 각각에
대해 teacher-forced layer/logits 비교와 greedy token feedback을 별도
검증합니다.

공식 deployment compatibility gate는 다음처럼 동일 KV policy끼리 비교합니다.

- FP16 case: S26 `all_w16a16_per_row_v1` + FP16 KV ↔ Host W16A16 + FP16 KV
- TurboQuant case: S26 `all_w16a16_per_row_v1` + S26 CPU `tq4-lm-wht` KV ↔
  Host W16A16 + CPU-reference `tq4-lm-wht` KV

Pinned Host BF16 결과는 원 모델 대비 quality 변화와 평가 입력을 확인하는
**비판정 진단값**으로 남깁니다. BF16 case의 `passed` 값은 공식 deployment
`passed` 계산에 들어가지 않습니다. Host emulator는 공개되지 않은 HTP 내부 연산의
bit-exact simulator가 아니므로 이 gate가 뜻하는 범위도 “원 BF16 모델과 동일”이
아니라 “고정된 QNN W16A16 graph-boundary 계약과 호환”입니다.

#### Phase 2 대표 PPL baseline

Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`와
WikiText-2 raw test revision `b08601e04326c79dfdd32d625aee71d232d685c3`의
동일한 1,024 token을 사용했습니다. Token SHA-256은 `ae46131c…`이며,
`CURRENT_PACKED` 계약과 `chunk_size=128`로 8개 causal chunk를 처리했습니다.
각 chunk의 scored row는 `[128, 128, 128, 128, 128, 128, 128, 127]`이며,
총 1,023개 target의 FP32 cross-entropy를 누적했습니다. S26의 마지막 fixed-M128
graph가 만든 마지막 미사용 row는 점수에서 제외했습니다. PPL은 낮을수록 좋고,
KV-cache·Attention 열의 `fp16`과 `tq4-lm-wht`는 **KV-cache policy**입니다.

| 실행 환경 | Projection·MLP | KV-cache·Attention | PPL | 같은 환경의 FP16 KV 대비 |
| --- | --- | --- | ---: | ---: |
| Host | Host W16A16 graph-boundary emulator | Host CPU (`fp16`) | 10.00 | 0.00% |
| Host | Host W16A16 graph-boundary emulator | Host CPU (`tq4-lm-wht`) | 10.60 | +6.06% |
| S26 | S26 HTP (`all_fp16_v1`, **기본값**) | S26 CPU (`fp16`) | **9.96** | 0.00% |
| S26 | S26 HTP (`all_fp16_v1`, **기본값**) | S26 CPU (`tq4-lm-wht`) | **10.93** | **+9.71%** |
| S26 | S26 HTP (`all_w16a16_per_row_v1`) | S26 CPU (`fp16`) | 10.00 | 0.00% |
| S26 | S26 HTP (`all_w16a16_per_row_v1`) | S26 CPU (`tq4-lm-wht`) | 11.72 | +17.21% |

4B는 36개 layer, 253개 fixed-M128 graph와 10개 offline context를 사용합니다.
기본 FP16 graph는 activation encoding/calibration이 없습니다. 비교용 QNN A16
encoding은 평가 test와 분리한 WikiText-2 train sequence 32개로 정했고, 각
sequence를 8개 chunk 위치에 균등 배정했습니다. 그 결과 Host와 S26의 2,024개
W16A16 linear 호출 모두 input/output A16 saturation이 0입니다. Host 두 policy
실행은 W16 복원 weight 약 14.6GB를 유지하며 총 약 31분이 걸렸습니다.

이 표가 보여 주는 **Phase 2 대표 결론**은 다음과 같습니다.

- Qwen3-4B 전체 모델이 host fallback 없이 S26에서 실행됩니다. Projection·MLP와
  LM head는 기본 HTP FP16(또는 명시적으로 선택한 W16A16), TurboQuant
  KV/attention과 나머지 연산은 S26 CPU가 담당합니다.
- Calibration-free HTP FP16의 FP16-KV PPL은 9.96이고, `tq4-lm-wht`는 10.93
  (+9.71%)입니다. 같은 실기기 W16A16의 10.00 / 11.72보다 각각 0.38% / 6.75%
  낮으므로 FP16을 빠른 기본 baseline으로 사용하고 A16 profile을 후속 양자화
  비교로 적용합니다.
- 동일한 chunk scoring protocol의 FP16 KV 품질 기준선은 Host BF16 9.99,
  Host W16A16 10.00, S26 FP16 9.96과 S26 W16A16 10.00으로 모두 약 10.0입니다.
  이 표본에서는 linear 수치 경로의 추가적인 FP16-KV PPL collapse가 관찰되지
  않았습니다.
- `tq4-lm-wht` 열화는 Host W16A16 +6.06%, S26 +17.21%입니다. 이전 1.7B S26
  baseline의 +114.35%보다 작아 4B가 대표 모델로 더 적합합니다. 다만 S26 TQ4
  PPL은 Host emulator보다 10.55% 높으므로 이 차이를 HTP 내부 수치와 완전히
  분리했다고 해석하지는 않습니다.
- Phase 3의 새 기본 CPU-append 기준선은 FP16 KV 9.96과 `tq4-lm-wht` KV
  10.93입니다. 기존 W16A16의 10.00 / 11.72도 비교 결과로 보존합니다.

Matching Host emulator도 `tq4-lm-wht` 열화를 재현하므로 W16A16 수치 변화와
이산 4-bit KV/attention 민감도의 결합이 공통 원인이라는 설명은 지지됩니다.
다만 FP16은 Host/S26가 0.04% 이내로 일치하는 반면 TQ4는 S26가 10.55% 높습니다.
Host emulator는 HTP bit-exact simulator가 아니며, 이 aggregate PPL만으로는
HTP의 작은 수치 차이가 4-bit KV에서 증폭된 것인지, 다른 device-path 차이인지,
여러 효과가 함께 작용한 것인지 분리할 수 없습니다.

이 표는 Phase 3에서 CPU append를 HTP append로 교체할 때 사용할 Phase 2
deployment PPL 기준선입니다. tensor/token 임계값을 대체하거나 완화하지 않으며,
동일 W16A16 조건의 tensor-level Phase 6 gate를 완화하거나 대체하지 않습니다.
표보다 정밀한 Host 수치와 S26/Phase 3 append별 수치·증거는
[`benchmarks/qwen3-4b-phase2-baseline.json`](benchmarks/qwen3-4b-phase2-baseline.json),
[`benchmarks/qwen3-4b-host-w16a16-chunk128.json`](benchmarks/qwen3-4b-host-w16a16-chunk128.json)과
[`benchmarks/qwen3-4b-phase3-kv-append-final.json`](benchmarks/qwen3-4b-phase3-kv-append-final.json)에
보존합니다. 이전 1.7B baseline은
[`benchmarks/qwen3-1.7b-s26-w16a16-ppl.json`](benchmarks/qwen3-1.7b-s26-w16a16-ppl.json)에
그대로 남깁니다.

새 FP16 기본 profile의 Phase 2/3 수치, 빌드 시간과 CPU/HTP append 증거 해시는
[`benchmarks/qwen3-4b-s26-fp16-phase23-baseline.json`](benchmarks/qwen3-4b-s26-fp16-phase23-baseline.json)에
별도로 고정했습니다.

#### Phase 3 대표 KV append 결과

각 4B precision artifact에서 Phase 2의 S26 CPU append만 Phase 3 HTP custom op
append로 교체했습니다. Attention은 모든 경우 S26 CPU에서 실행합니다.

| HTP linear profile | KV policy | Phase 2 CPU append PPL | Phase 3 HTP append PPL | 전체 KV·logits parity |
| --- | --- | ---: | ---: | :---: |
| `all_fp16_v1` (**기본값**) | `fp16` | **9.96** | **9.96** | `BYTE_EXACT` |
| `all_fp16_v1` (**기본값**) | `tq4-lm-wht` | **10.93** | **10.93** | `BYTE_EXACT` |
| `all_w16a16_per_row_v1` | `fp16` | 10.00 | 10.00 | `BYTE_EXACT` |
| `all_w16a16_per_row_v1` | `tq4-lm-wht` | 11.72 | 11.72 | `BYTE_EXACT` |

36 layer 전체에서 HTP append 288회와 custom graph execute 4,608회를 확인했고,
CPU append, host fallback, KV-output staging copy는 모두 0회입니다. 전체 KV
allocation과 sequence metadata, 8개 logits 및 argmax가 byte 단위로 같으며,
TQ4는 FP16 norm metadata plane도 포함합니다. 기본 FP16 linear profile에서도
HTP append 288회, custom graph execute 4,608회, CPU append·host fallback·KV-output
staging copy 0회를 확인했습니다. 따라서 두 linear profile 모두에서 Phase 3의
append backend 교체는 Phase 2 품질을 정확히 보존합니다.

#### Phase 4 HTP Attention foundation

Phase 4 전체 모델 통합 전에 새 Attention 경로의 구조를 S26에서 먼저
고정했습니다. 한 layer의 모든 Query/KV head를 custom graph 1회로 처리하고,
full-model runner와 동일한 production cache factory가 만든 rpcmem
`CURRENT_PACKED` descriptor의 실제 offset으로 K/V 전체 plane을 최초 한 번만
등록합니다.
`layer`, `query_position`, `sequence_length`만 scalar input으로 바꾸며, packed KV를
16-token tile로 직접 decode해 QK → online softmax → PV를 수행합니다. 전체 FP16
K/V cache를 별도로 복원하지 않습니다.

| foundation case | layer invocation | graph execute | persistent plane 등록 | 재등록 | dense KV 복원 | CPU oracle relative RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 KV | 2 | 2 | 2 | 0 | 0 B | `5.35e-7` |
| TQ4-LM-WHT KV | 2 | 2 | 4 | 0 | 0 B | `3.28e-7` |

기존 `TQ_CUSTOM_OP_API_VERSION=1`, `CURRENT_PACKED`와 cache byte layout은
유지했습니다. 별도의 size-versioned layout/execution descriptor에 Hot/Cold,
Uniform/Lloyd-Max, 2/4-bit mixed precision, token block과 cache-layout version
필드를 예약했습니다. 현재 값은 비활성이며 향후 descriptor version으로
확장합니다. descriptor는 caller가 `struct_version`과 `struct_bytes`를 먼저
제공하는 크기 협상을 사용하며, 작은 버퍼나 지원하지 않는 version은 출력 변경 없이
거부하고 caller capacity를 넘겨 쓰지 않습니다. TQ4 probe는 layer마다 서로 다른
signs/codebook을 동일 transform memhandle에 갱신하여 transform 재등록 0회로
검증했습니다.

이 결과는 **Phase 4 foundation hardware PASS**이고 그 자체가 Phase 4 full-model
완료나 성능 향상을 뜻하지 않습니다. 이후 production
`tq_decode_attention_htp` adapter와 full-model dispatch까지 연결했으며, 현재 통합
상태는 바로 아래에 별도로 기록합니다. 이후 HVX 최적화와 Qwen3-4B 전체 실행까지
완료했습니다. 최종 판정은 아래 A/B/C 통제 비교에서 별도로 기록합니다.
자세한 계약·재현 명령과 증거는
[Phase 4 HTP Attention foundation](docs/phase4_htp_attention_foundation.md) 및
[`benchmarks/phase4_attention_foundation_receipt.json`](benchmarks/phase4_attention_foundation_receipt.json)에
있습니다.

#### Phase 4 HTP Attention 통합 현황

Phase 4A FP16과 Phase 4B TQ4-LM-WHT fused Attention을 production decoder loop에
연결했습니다. 한 layer의 모든 head를 HTP graph 1회로 처리하고,
`CURRENT_PACKED` K/V 전체 logical cache를 layer-plane slice handle 집합으로 prepare
시 persistent 등록합니다. invocation 중 재등록은 없으며, packed K/V를 tile 단위로
직접 읽어 QK → online softmax → PV를 수행하므로 dense FP16 K/V cache를 만들지
않습니다. Phase 3 HTP append와 Phase 4 HTP Attention은 같은 custom-op runtime을
공유하며 CPU fallback은 허용하지 않습니다.

구현 정확성과 압축 품질은 서로 다른 비교입니다. 또한 CPU의 기존 two-pass와 HTP의
online-softmax를 바로 비교하면 recurrence 변경과 backend 변경이 섞이므로 다음 세
arm을 같은 S26·artifact·rpcmem·HTP append 조건에서 실행합니다.

| arm | Attention backend | recurrence | 역할 |
| --- | --- | --- | --- |
| A | CPU | two-pass | 기존 Phase 2/3 수치 기준선 |
| B | CPU | packed-online | recurrence만 바꾼 통제군 |
| C | HTP | packed-online | production 후보 |

- 같은 KV policy의 **B ↔ C**: recurrence를 통제한 backend 교체 정확성
- 같은 KV policy의 **A ↔ B**: two-pass→packed-online recurrence 영향
- 같은 KV policy의 **A ↔ C**: recurrence+backend 복합 진단이며 구현 판정 아님
- HTP의 **FP16 KV ↔ TQ4-LM-WHT KV**: 4-bit 압축 품질(PPL 등)

Qwen3-1.7B M=16 prefill + M=1 decode 2회의 최신 소스 실기기 smoke에서 FP16
same-policy 비교는 통과했습니다. 표의 FP16/TQ4는 KV policy이고,
projection·MLP·LM head는 기존 1.7B `all_w16a16_per_row_v1` HTP artifact입니다.

| KV policy | same-invocation 최악 relative RMS / 최소 cosine | end-to-end 최악 relative RMS / 최소 cosine | argmax | 판정 |
| --- | ---: | ---: | ---: | --- |
| FP16 | `1.49e-6 / 1.000000` | `0.0209 / 0.99987` | `100.00%` | smoke PASS |
| TQ4-LM-WHT | `1.61e-6 / 1.000000` | `7.359 / -0.0558` | `77.78%` | end-to-end FAIL |

TQ4 custom op 자체는 동일 invocation의 CPU oracle과 가깝지만, 독립 실행의 짧은
end-to-end 비교는 누적 전파 gate를 통과하지 못했습니다. first-divergence
진단에서 layer-0 `CURRENT_PACKED` cache는 byte-exact였고, 최초 float-bit 차이는
prefill layer 0 row 1, 최초 packed-index 변화는 layer 1의 인접 code 선택이었습니다.
이는 codebook-boundary amplification과 일치하지만, quantization 직전
rotated scalar를 저장하지 않았으므로 실제 boundary crossing은 직접 증명되지
않았습니다. 1.7B smoke는 결함 검출용이며 Phase 2/3의 4B 대표 baseline을 대체하지
않습니다.

아래 Phase 4C 표는 현재 HVX/per-layer-slice 소스로 다시 실행한 instrumented 1.7B
short run입니다. DSP timer를 넣은 단일-slice 진단이므로 canonical 4B 성능이나
비계측 production TPOT가 아닙니다.

| KV policy | TTFT | TPOT | token/s | Attention 호출 / graph execute | K / V load·decode 비중 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 7.264 s | 7.393 s | 0.135 | 84 / 84 | 22.64% / 22.81% |
| TQ4-LM-WHT | 9.324 s | 8.124 s | 0.123 | 84 / 84 | 42.17% / 42.20% |

FP16/TQ4 persistent registration은 각각 124/248, invocation 중 plane 재등록은 모두
0입니다. 이 수치는 production 성능이나 4B acceptance baseline이 아니지만, 현재
TQ4 커널에서는 K/V load·decode가 DSP 계측 시간의 약 84.37%를 차지한다는 다음
최적화 지점을 보여 줍니다.

Qwen3-4B 최종 실행은 36 layer, 32/8 Query/KV head, `M=128 × 8`, 1,024 tokens의
동일 조건에서 A/B/C를 비교합니다. Linear와 KV append는 세 arm 모두 HTP, KV
backing은 rpcmem으로 고정합니다.

current-source A/B/C 결과는 다음과 같습니다. 구현 판정은 recurrence가 같은 B↔C만
사용합니다.

| KV policy | A CPU two-pass PPL | B CPU packed-online PPL | C HTP packed-online PPL | A→B | B→C | B↔C rel-RMS / cosine / normalized max-abs / argmax | 판정 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FP16 | 9.9623108 | 9.9620323 | 9.9634090 | -0.00280% | +0.01382% | `0.01091 / 0.99995 / 0.00400 / 100.00%` | **PASS** |
| TQ4-LM-WHT | 10.9299883 | 11.0363961 | 11.9063688 | +0.97354% | +7.88276% | `1.07729 / 0.69225 / 0.39723 / 95.21%` | **FAIL** |

기존 A↔C 비교는 다음과 같으며, 이제 recurrence+backend 복합 진단으로만 보존합니다.

| KV policy | A CPU two-pass PPL | C HTP packed-online PPL | A→C 복합 PPL 차이 | rel-RMS / cosine / normalized max-abs | argmax |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 9.96 | 9.96 | +0.01% | `0.0204 / 0.99980 / 0.0081` | 99.90% |
| TQ4-LM-WHT | 10.93 | 11.91 | +8.93% | `1.613 / 0.33458 / 0.4362` | 95.21% |

두 policy의 세 arm은 모두 HTP linear 2,024회, HTP append 288회(그래프 4,608회)로
실행됐고 C의 HTP Attention은 288회(한 layer/all-head graph 288회)입니다. CPU
fallback·dense KV 복원·KV staging·plane 재등록은 0회이며 persistent Attention
registration은 FP16 77, TQ4 155입니다. C는 8개 sequence boundary×36 layer, 총
288회 packed-online CPU shadow를 수행했습니다. FP16/TQ4의 최악 rel-RMS는 각각
`1.54e-6`/`1.35e-6`, 최소 cosine은 모두 `1.0`으로 op-local gate를 통과했습니다.

따라서 Phase 4A FP16은 PASS입니다. Phase 4B TQ4는 HTP kernel의 동일-invocation
정확성은 PASS지만, 독립 B↔C 전파 gate가 FAIL이므로 Phase 4 전체는
**SUBSTANTIALLY_DONE**입니다. 작은 local 오차가 이후 TQ4 재양자화를 거치며 증폭되는
것과 일치하지만, 정확한 증폭 원인을 하나로 확정하지는 않습니다. 임계값은 완화하지
않았습니다. file-backed KV 대조군은 현재 A/B/C stage에서 rpcmem 준비 단계에
commit·attention·logits 없이 fail-closed로 종료했고, 별도 post-execute fault/retry도
같은 prepared graph 재사용까지 실기기로 통과했습니다.

상세한 상태·판정 기준은 [Phase 4 HTP fused Attention](docs/phase4_htp_attention.md),
수치와 provenance는 다음 JSON에 있습니다.

- [`qwen3-1.7b-phase4-fp16-smoke-comparison.json`](benchmarks/qwen3-1.7b-phase4-fp16-smoke-comparison.json)
- [`qwen3-1.7b-phase4-tq4-smoke-comparison.json`](benchmarks/qwen3-1.7b-phase4-tq4-smoke-comparison.json)
- [`qwen3-1.7b-phase4-tq4-first-divergence.json`](benchmarks/qwen3-1.7b-phase4-tq4-first-divergence.json)
- [`qwen3-1.7b-phase4-fp16-profile.json`](benchmarks/qwen3-1.7b-phase4-fp16-profile.json)
- [`qwen3-1.7b-phase4-tq4-profile.json`](benchmarks/qwen3-1.7b-phase4-tq4-profile.json)
- [`qwen3-4b-phase4-htp-attention.json`](benchmarks/qwen3-4b-phase4-htp-attention.json) — 대표 판정과 하위 evidence SHA
- [`qwen3-4b-phase4-fp16-full-comparison.json`](benchmarks/qwen3-4b-phase4-fp16-full-comparison.json)
- [`qwen3-4b-phase4-fp16-packed-online-comparison.json`](benchmarks/qwen3-4b-phase4-fp16-packed-online-comparison.json)
- [`qwen3-4b-phase4-tq4-full-comparison.json`](benchmarks/qwen3-4b-phase4-tq4-full-comparison.json)
- [`qwen3-4b-phase4-tq4-packed-online-comparison.json`](benchmarks/qwen3-4b-phase4-tq4-packed-online-comparison.json)
- [`qwen3-4b-phase4-positive-evidence.json`](benchmarks/qwen3-4b-phase4-positive-evidence.json) — A/B/C raw log·metrics·NLL trace durable bundle
- [`qwen3-4b-phase4-negative-control.json`](benchmarks/qwen3-4b-phase4-negative-control.json)
- [`phase4_attention_fault_retry_receipt.json`](benchmarks/phase4_attention_fault_retry_receipt.json)

#### Phase 5 — NPU-resident Decoder Block

Phase 5는 tokenizer/decode-loop/최종 token 선택은 CPU에 남기고, layer마다 반복되는
다음 경로를 HTP에서 실행합니다.

`RMSNorm → Q/K/V projection → RoPE → KV append → packed-KV attention → O projection → residual`

`RMSNorm → gate/up projection → SiLU×up → down projection → residual`

각 row shape은 하나의 application-owned rpcmem workspace를 사용합니다. hidden A/B,
norm/projection/attention/MLP intermediate와 logits가 그 allocation 안에 있으며, linear
context와 custom-op context가 prepare 단계에서 persistent memhandle을 등록합니다.
실행 중 mem registration, CPU elementwise fallback, layer 사이 hidden host round-trip은
금지됩니다. Host가 정상 경로에서 쓰는 것은 step 시작의 embedding hidden seed 한 번,
읽는 것은 마지막 logits뿐입니다.

Qwen3-4B, S26, M=128 한 chunk(36 layers)의 bounded canary 결과입니다. 두 arm은
HTP append·HTP attention·rpcmem·FP16 linear를 동일하게 고정하고 decoder backend만
CPU→HTP로 바꿨습니다. 이 canary는 127-target 진단이며 PPL 결과가 아닙니다.

| KV policy | resident 실행 | linear / decoder glue | host intermediate / CPU fallback / invocation registration | worst-row rel-RMS | min cosine | normalized max-abs | argmax | 판정 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FP16 | PASS | 253 / 289 | 0 / 0 / 0 | 0.00743 | 0.999979 | 0.00262 | 128/128 | **PASS** |
| TQ4-LM-WHT | PASS | 253 / 289 | 0 / 0 / 0 | 0.92491 | 0.785464 | 0.21424 | 119/128 | **FAIL (numerical)** |

FP16은 decoder-backend 격리 gate를 통과했습니다. TQ4는 모든 HTP 실행·카운터와
각 attention 호출의 CPU shadow를 통과했지만, 작은 decoder 수치 차이가 다음 layer의
4-bit 재양자화 경계를 바꾸며 증폭되는 것과 일치하는 end-to-end 실패를 보였습니다.
원인을 하나로 확정하거나 임계값을 완화하지 않았습니다. 따라서 현재 판정은
**Phase 5 FP16 bounded hardware PASS / TQ4 numerical FAIL / 전체 SUBSTANTIALLY_DONE**입니다.

동일 4B artifact와 1,024-token/1,023-target WikiText-2 protocol로 8×M128 PPL도
측정했습니다. append·attention·rpcmem은 고정하고 decoder backend만 바꿨습니다.

| KV policy | CPU decoder PPL | HTP resident decoder PPL | HTP 변화 | 판정 |
| --- | ---: | ---: | ---: | --- |
| FP16 | 9.963409 | 9.959820 | -0.0360% | **PASS** |
| TQ4-LM-WHT | 11.906369 | 11.001205 | -7.6023% | quality 개선, tensor parity는 미해결 |

HTP resident 기준 TQ4는 FP16보다 PPL이 `+10.4559%`입니다. 낮아진 TQ4 PPL은 실제
end-to-end 품질 결과지만, bounded canary의 같은-policy tensor 차이를 없애거나 그
수치 drift가 일반적으로 유익함을 증명하지는 않습니다. 따라서 전체 판정은 계속
**SUBSTANTIALLY_DONE**이며, M16→M1 shape switching, TQ4 divergence 진단과 성능
최적화가 후속 gate입니다.

상세 계약과 재현 명령은 [Phase 5 NPU-resident Decoder Block](docs/phase5_npu_resident_decoder.md),
수치는 다음 receipt에 있습니다.

- [`qwen3-4b-phase5-resident-decoder.json`](benchmarks/qwen3-4b-phase5-resident-decoder.json) — 대표 판정과 하위 evidence SHA
- [`qwen3-4b-phase5-fp16-resident-decoder-canary.json`](benchmarks/qwen3-4b-phase5-fp16-resident-decoder-canary.json)
- [`qwen3-4b-phase5-tq4-resident-decoder-canary.json`](benchmarks/qwen3-4b-phase5-tq4-resident-decoder-canary.json)
- [`qwen3-4b-phase5-fp16-cpu-decoder-ppl.json`](benchmarks/qwen3-4b-phase5-fp16-cpu-decoder-ppl.json)
- [`qwen3-4b-phase5-fp16-htp-decoder-ppl.json`](benchmarks/qwen3-4b-phase5-fp16-htp-decoder-ppl.json)
- [`qwen3-4b-phase5-tq4-cpu-decoder-ppl.json`](benchmarks/qwen3-4b-phase5-tq4-cpu-decoder-ppl.json)
- [`qwen3-4b-phase5-tq4-htp-decoder-ppl.json`](benchmarks/qwen3-4b-phase5-tq4-htp-decoder-ppl.json)

판정과 품질 해석은 다음 두 축으로 분리합니다.

- Model-quality diagnostic: Host BF16 ↔ Host W16A16, 동일 KV policy
- Deployment compatibility gate: Host W16A16 ↔ S26 all-W16A16, 동일 KV policy

그 뒤 `qkv-W16/rest-W8 → all-W8A16`로 weight quantization을 단계적으로
적용합니다. 저장 공간을 아끼는 artifact 생성 순서는 hardlink 재사용 때문에
W8→mixed→all-W16일 수 있지만, 결과 해석 순서와는 반대일 수 있습니다.

```bash
source venv/bin/activate
export PYTHONPATH="$PWD/src"

python experiments/history/phase2/scripts/correctness.py reference \
  --phase5-artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81 \
  --artifact-dir .phase2_correctness/qwen3-1.7b-all-w16a16-v81 \
  --threads 8 --force
python experiments/history/phase2/scripts/correctness.py run \
  --phase5-artifact-dir .phase2_full_model/qwen3-1.7b-all-w16a16-v81 \
  --artifact-dir .phase2_correctness/qwen3-1.7b-all-w16a16-v81 \
  --stage-dir /mnt/d/TurboQuant-QNN/stages/tq-full-model-stage-all-w16a16-v81 \
  --adb /mnt/c/adb/adb.exe \
  --remote-dir /data/local/tmp/turboquant-phase2-all-w16a16-v81 \
  --resume-remote
```

기존 `phase2_correctness.py run/verify`가 쓰는 `phase6_metrics.json`은 BF16
model-quality 진단 artifact입니다. 기존 provenance를 바꾸지 않기 위해 보존하며,
그 명령의 BF16 기준 실패 종료를 deployment 판정으로 사용하지 않습니다.
현재 `device_index.json`과 Host W16A16 manifest가 동일 evaluation token과 run
identity를 BF16 manifest SHA-256에 결합하므로, 그 BF16 artifact는 provenance
입력으로는 계속 필요합니다. 다만 BF16 tensor/token pass/fail은 공식 deployment
boolean에 들어가지 않습니다.

#### Host W16A16 graph-boundary deployment oracle

다음 독립 실험은 Phase 5 artifact에 고정된 BF16 source weight, QAIRT per-row
W16 scale/hash, prefill/decode별 A16 scale·offset과 per-row absmax transport를
호스트에서 재현합니다. Host W16A16 payload는 공식 deployment 수치 oracle이고,
같은 artifact에 저장되는 BF16↔W16A16 비교는 model-quality 진단입니다.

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

Linear 누산은 dequantized FP32 matmul로 계산합니다. 공개되지 않은 HTP
accumulator 분할, fixed-point requantization, 내부 rounding/scheduling은
재현하지 않으므로 **HTP bit-exact simulator가 아닙니다**. 따라서 원 모델
fidelity gate에는 사용할 수 없지만, retained QNN encoding에 맞춘 deployment
compatibility oracle로 사용합니다. `--include-device`는 기본값이며 matching
device index가 없으면 host-only 결과를 만듭니다.

각 decoder layer와 logits의 row별 cosine 0.99 이상, relative RMS 0.15 이하,
teacher argmax 95% 이상, greedy token 90% 이상이 고정 gate입니다. 모든 decode/layer의
실제 prior-KV read, greedy prediction→feedback recurrence, 서로 다른 FP16/TurboQuant cache와
decode policy 효과, 네 policy/mode case가 모두 확인되어야 최종
`phase6_deployment_metrics.json.passed=true`가 됩니다. 어느 하나라도 실패하면
실행 자체가 완료됐더라도 Phase 6는 미완료입니다.
고정 수치 gate는 각 device case를 동일 KV policy의 Host W16A16 oracle과 비교하며,
FP16↔TurboQuant 상호 수치는 압축 영향 진단으로 별도 기록합니다.
`CURRENT_PACKED`에서는 prefill의 현재 K/V도 policy별 cache encoding을 거치므로
FP16/TurboQuant prefill의 byte-identical 결과를 요구하지 않습니다.

기존 BF16 비교 결과는 다음과 같습니다. 이 표는 원 모델 대비 quality 변화
진단이며 공식 deployment pass/fail에는 반영하지 않습니다.

| case | 핵심 결과 | BF16 quality 진단 |
| --- | --- | --- |
| FP16 teacher hidden | cosine 평균/최소 `99.99% / 98.69%`, relative RMS 평균/최대 `1.31% / 21.68%` | 실패 |
| FP16 teacher logits | cosine 평균/최소 `99.99% / 99.73%`, relative RMS 평균/최대 `1.63% / 19.13%` | 실패 |
| FP16 teacher / greedy token | argmax `23/24` (`95.83%`), greedy `9/9` (`100.00%`) | 각각 통과 |
| TurboQuant teacher | hidden cosine 평균/최소 `94.71% / 22.94%`<br>hidden relative RMS 평균/최대 `30.74% / 182.43%`<br>logits cosine 평균/최소 `95.27% / 86.89%`<br>logits relative RMS 평균/최대 `35.10% / 80.54%`<br>argmax `15/24` (`62.50%`) | 실패 |
| TurboQuant greedy | `1/9` (`11.11%`) | 실패 |

동일 입력의 W16A16 비교 결과는 다음과 같습니다. BF16↔W16A16 두 행은 비판정
model-quality 진단이고, W16A16↔S26 두 행이 공식 deployment gate입니다.

| 비교 | KV | hidden 최소 cosine / 최대 relative RMS | logits 최소 cosine / 최대 relative RMS | teacher argmax | greedy | 역할/판정 |
| --- | --- | --- | --- | ---: | ---: | --- |
| Host BF16 ↔ Host W16A16 emulator | FP16 | `99.12% / 17.49%` | `99.85% / 14.99%` | `23/24` (`95.83%`) | `9/9` (`100.00%`) | quality 진단 |
| Host BF16 ↔ Host W16A16 emulator | TurboQuant | `23.71% / 191.91%` | `89.58% / 50.65%` | `19/24` (`79.17%`) | `4/9` (`44.44%`) | quality 진단 |
| Host W16A16 emulator ↔ S26 | FP16 | `99.93% / 4.41%` | `99.94% / 5.69%` | `24/24` (`100.00%`) | `9/9` (`100.00%`) | deployment 통과 |
| Host W16A16 emulator ↔ S26 | TurboQuant | `66.58% / 79.99%` | `90.37% / 61.41%` | `19/24` (`79.17%`) | `1/9` (`11.11%`) | deployment 실패 |

네 host W16A16 case 모두 A16 input/output saturation은 0입니다. FP16 KV에서
host W16A16↔S26가 매우 가까워진 것은 emulator가 현재 graph-boundary W16A16
수치 조건의 지배적인 부분을 재현한다는 근거입니다. 반면 같은 BF16→W16A16
변화가 FP16 KV보다 TurboQuant KV에서 훨씬 크게 증폭되므로, **작은 linear 수치
차이를 4-bit KV와 attention이 증폭한다는 가설은 실험적으로 지지됩니다.**

다만 host W16A16↔S26 TurboQuant에도 큰 잔차가 남으므로 W16A16 차이 하나만으로
현재 device 결과 전체를 설명할 수는 없습니다. 이 잔차에는 bit-exact가 아닌 host
emulator와 HTP 내부 requantization의 차이, 그리고 lossy KV/softmax가 그 작은
차이를 다시 증폭하는 효과가 함께 포함될 수 있습니다. 이번 단계에서는 요청대로
Native C++ 추가 검증을 진행하지 않았으며, 필요 시 동일 Q/K/V에서 packed bytes,
norm, 복원 K/V와 QK logits를 비교하는 별도 후속 진단으로 남깁니다.

TurboQuant 수치가 나쁜 데에는 두 효과가 함께 포함되어 있습니다. 먼저 host
reference끼리 비교해도 이 짧은 `CURRENT_PACKED` 표본에서 TurboQuant KV는 FP16
KV보다 logits cosine 평균/최소가 `94.69% / 85.49%`, relative RMS 평균/최대가
`32.73% / 81.62%`, argmax 일치가 `16/24` (`66.67%`)입니다. 즉 현재 K/V까지 즉시
4-bit로 압축하는 policy 자체가 이 표본의 출력을 크게 바꿉니다. 그와 별개로 위
표의 S26 TurboQuant는 **동일한 TurboQuant policy의 Host W16A16 oracle과
비교해도** deployment gate를 통과하지 못했습니다.

따라서 현 결과만으로 “정상적인 손실 압축 결과” 또는 “native 구현 버그” 중 하나로
단정할 수 없습니다. BF16 host와 W16A16 device의 작은 Q/K/V 차이가 불연속적인
4-bit code 선택과 softmax에서 증폭됐거나, 실모델 크기의 native C++와 Python
pack/dequant/attention 사이에 미세한 불일치가 남았을 수 있습니다. 또한 greedy
`1/9`은 첫 분기 뒤 서로 다른 token history가 이어지는 연쇄 결과이지 독립적인
아홉 번의 오류율이 아닙니다. 이 correctness 표본 하나를 PPL 또는 일반 생성 품질
판정으로 해석해서도 안 됩니다. 다음 원인 분리는 동일한 Q/K/V 입력으로 packed
bytes, norm, 복원 K/V, QK logits를 단계별 비교해야 합니다.

FP16 hidden의 두 극값은 prefill row 0의 layer 27에 집중됩니다. 별도 scratch
분해에서는 reference의 한 채널에서 down-projection `-8640`과 residual `+10176`이
상쇄되어 최종 `1536`이 되는 outlier 경로가 확인됐습니다. 큰 두 항의 상쇄가 작은
경로 오차를 최종 상대 지표에서 확대할 수 있다는 진단 근거이지만, 아직 특정
구현 버그나 정확한 원인으로 확정한 것은 아닙니다. 따라서 token 결과가 좋아도
BF16 row 진단 자체는 deployment pass에 반영하지 않습니다. 현재 Phase 6가
미통과인 이유는 동일 W16A16 조건의 TurboQuant teacher/greedy case가 고정 gate를
통과하지 못했기 때문입니다.

자세한 명령, artifact 계약과 실패 해석은
[Phase 6 S26 end-to-end correctness 런북](docs/phase2_correctness.md)을 참고하세요.

### Phase 7 — S26 실기기 성능 기준선

Phase 5의 동일한 전체 모델 runtime을 S26에서 직접 반복 실행하여 model loading, TTFT,
decode TPOT/token/s, CPU TurboQuant cache-only attention, HTP projection/MLP, 명시적인 QNN client-buffer
준비·복원, KV reserved/active byte와 process peak RAM을 측정합니다. thermal telemetry도
수집하지만 USB adb 연결 중 battery current는 전체 기기 전력이 아니므로 전력 수치로
승인하지 않습니다.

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

QNN `graphExecute()` 내부의 DMA/FastRPC와 실제 bus traffic은 현재 API로 분리할 수 없으므로
`unobserved`로 남기고, CPU 측 float32↔uFxp16 경계 시간과 논리 RAW payload만 별도
보고합니다. Phase 7은 BF16 diagnostic `phase6_metrics.json`이 아니라 공식
`phase6_deployment_metrics.json`만 accuracy qualification으로 읽습니다. 현재 동일
W16A16 deployment gate가 실패한 상태이므로 결과는 `accuracy_qualified=false`인
잠정 baseline이며, 성능 artifact의 `complete=true`를 정확도 통과로 해석하면 안 됩니다.

자세한 프로토콜과 지표 정의는
[Phase 7 S26 실기기 성능 런북](docs/phase2_performance.md)을 참고하세요.

아래 블록을 **위에서 아래로 복사·실행**하면 예제 생성 → ONNX → QNN DLC 빌드 →
양자화 → x86 검증 → 실기기(HTP) 실행까지 됩니다. 배경은
[docs/phase2_device_bridge.md](docs/phase2_device_bridge.md).
검증 환경: QAIRT `2.48.0.260626`, 디바이스 S26 Ultra(SM8850 = Hexagon **V81**).

> **실행 위치 규칙 (중요)**
> - **단계 1~5의 수동 명령은 전용 작업 폴더(`~/qnn-work`) 안에서** 실행합니다.
>   `model.onnx`/`*.dlc`/`*.raw`/`out/`을 그 폴더에 읽고 씁니다. **repo 루트
>   (`~/git/TurboQuant-QNN`)에서 하면 `model.onnx`가 없어 실패합니다.**
> - **호스트에서 전체 모델의 routing 정확도를** 한 번에 확인하려면 수동 빌드 대신
>   repo 루트에서 아래 자동 스크립트를 쓰세요. PyTorch 부분은 **호스트 CPU**,
>   W8A16 linear는 **x86 HTP 에뮬레이션**에서 실행되며 S26 전체 모델 실행이
>   아닙니다(모든 DLC를 내부 생성·캐시하므로 `model.onnx` 불필요):
>   ```bash
>   source ~/git/TurboQuant-QNN/scripts/qnn_env.sh project
>   cd ~/git/TurboQuant-QNN
>   python experiments/history/phase2/scripts/qnn_check.py --model Qwen/Qwen3-1.7B --local-files-only \
>     --weight-bits 8 --max-tokens 16 --decode-steps 2 --custom-attention
>   ```
>   `qnn_env.sh project`가 필요한 이유: 모델 스크립트는 transformers가 있는
>   프로젝트 venv에서 돌아야 합니다(수동 런북은 `qnn_env.sh qnn`). `--decode-steps`는
>   압축 KV를 실제로 읽는 decode 경로를, `--custom-attention`은 packed cache를
>   materialize 없이 소비하는 CPU TurboQuant attention을 켭니다.

### 0. 환경 준비 — **새 터미널마다 실행** (export는 셸 세션에서만 유효)

한 줄로 (권장):

```bash
source ~/git/TurboQuant-QNN/scripts/qnn_env.sh
```

또는 수동으로:

```bash
source ~/qnn-venv/bin/activate
export QNN_SDK_ROOT=~/qairt/2.48.0.260626
export PATH="$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH"
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:$LD_LIBRARY_PATH"
export PYTHONPATH="$QNN_SDK_ROOT/lib/python:$PYTHONPATH"
chmod -R u+x "$QNN_SDK_ROOT/bin/x86_64-linux-clang"
```

> `qairt-converter: command not found`가 나오면 이 단계를 **이 터미널에서** 안
> 한 것입니다. 새 창을 열 때마다 위 한 줄을 다시 실행하세요.

### 0b. 한 번만: 실기기용 WSL↔Windows adb 브릿지 (실기기 배포 시에만)

systemd가 지운 WSLInterop 핸들러를 복구합니다(지금 적용 + 재부팅 지속). 마지막
줄에서 S26 시리얼이 보이면 성공입니다.

```bash
sudo sh -c 'echo ":WSLInterop:M::MZ::/init:PF" > /etc/binfmt.d/WSLInterop.conf'
sudo sh -c 'echo ":WSLInterop:M::MZ::/init:PF" > /proc/sys/fs/binfmt_misc/register'
adb.exe devices
```

### 1. 작업 폴더 만들기 + 예제 입력 생성 ← **여기서부터 이 폴더 안에서 실행**

```bash
mkdir -p ~/qnn-work && cd ~/qnn-work
python ~/git/TurboQuant-QNN/experiments/history/phase2/scripts/export_demo_linear.py --out-dir .
```

생성물: `model.onnx`, `x.raw`(테스트 입력), `calib.raw`(보정 입력),
`y_ref.raw`(FP32 정답). 단계 1~5는 모두 이 작업 폴더에서 실행합니다.

> 기본값은 **랜덤 가우시안 weight**라 파이프라인 점검용입니다. 랜덤 weight에는
> outlier 채널이 없어 저비트 양자화가 실제보다 쉬워 보이므로, **양자화 정확도를
> 측정할 때는 실제 모델**을 쓰세요(평가 입력과 다른 프롬프트로 calibration을
> 분리합니다):
>
> ```bash
> python ~/git/TurboQuant-QNN/experiments/history/phase2/scripts/export_demo_linear.py --out-dir . \
>   --from-model Qwen/Qwen3-1.7B --local-files-only --layer 0 --proj q_proj
> ```

### 2. 빌드: ONNX → float DLC

```bash
qairt-converter -i model.onnx -o model.dlc
```

### 3. 양자화: W8A16 per-row (배포용 weight 포맷, 무손실 수준)

```bash
printf 'x:=%s\n' "$PWD/calib.raw" > calib_list.txt
qairt-quantizer -i model.dlc -l calib_list.txt \
  --weights_bitwidth 8 --act_bitwidth 16 \
  --use_per_row_quantization \
  --param_quantizer_calibration min-max --param_quantizer_schema symmetric \
  -o model_w8a16.dlc
```

> 주의: Linear/MatMul은 `--use_per_row_quantization`이 맞습니다
> (`--use_per_channel_quantization`은 conv 전용). 4-bit RTN은 full-model에서
> 손실이 크므로 W4는 blockwise/GPTQ가 필요합니다(별도 워크스트림).

### 4. x86에서 정확도 확인 (디바이스 불필요)

float DLC는 CPU backend, 양자화 DLC는 HTP backend에서 실행합니다(CPU backend는
INT op을 거부). 마지막 파이썬 블록은 정답(`y_ref.raw`) 대비 relative RMS를
출력합니다.

실측(실제 Qwen3-1.7B layer 0 `q_proj`, held-out calibration): **W8A16 0.66%**
(실기기에서는 0.55%), **W4A16 9.83%**. W8은 사실상 무손실이고, naive W4는
op 단위에서 이미 손실이 크며 full-model에서는 붕괴합니다.

```bash
printf 'x:=%s\n' "$PWD/x.raw" > input_list.txt
LIB="$QNN_SDK_ROOT/lib/x86_64-linux-clang"
qnn-net-run --dlc_path model.dlc        --backend "$LIB/libQnnCpu.so" --input_list input_list.txt --output_dir out_cpu
qnn-net-run --dlc_path model_w8a16.dlc  --backend "$LIB/libQnnHtp.so" --input_list input_list.txt --output_dir out_htp
python - <<'PY'
import numpy as np, glob
ref = np.fromfile("y_ref.raw", np.float32)
got = np.fromfile(glob.glob("out_htp/Result_0/*.raw")[0], np.float32)
print(f"relative RMS = {np.linalg.norm(ref-got)/np.linalg.norm(ref):.2%}")
PY
```

### 5. 다운로드(실기기 배포) → HTP 실행 (작업 폴더에서)

`adb.exe`는 Windows 경로가 필요하므로 `/mnt/c/qnn-stage`(=`C:\qnn-stage`)에
스테이징합니다. DSP 스켈은 SoC별로 다릅니다(S26 = V81). 결과는
`C:\qnn-stage\out\Result_0\*.raw`에 나옵니다.

```bash
SDK=$QNN_SDK_ROOT
STAGE=/mnt/c/qnn-stage
mkdir -p "$STAGE"
cp "$SDK/bin/aarch64-android/qnn-net-run" "$STAGE/"
cp "$SDK/lib/aarch64-android/"{libQnnHtp.so,libQnnHtpPrepare.so,libQnnHtpV81Stub.so,libQnnSystem.so,libQnnModelDlc.so} "$STAGE/"
cp "$SDK/lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so" "$STAGE/"
cp model_w8a16.dlc x.raw "$STAGE/"
printf 'x:=/data/local/tmp/qnn-stage/x.raw\n' > "$STAGE/input_list.txt"

adb.exe push C:/qnn-stage /data/local/tmp/
adb.exe shell "chmod +x /data/local/tmp/qnn-stage/qnn-net-run"
adb.exe shell "cd /data/local/tmp/qnn-stage && LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=. \
  ./qnn-net-run --backend libQnnHtp.so --dlc_path model_w8a16.dlc \
  --input_list input_list.txt --output_dir out"
adb.exe pull /data/local/tmp/qnn-stage/out C:/qnn-stage/out
```

> `Failed in cacheSelection` / `LIBNATIVE` 로그는 정상입니다. 다른 SoC는
> `hexagon-v<NN>` 스켈과 `libQnnHtpV<NN>Stub.so`를 맞춰 교체하세요.

## 참고 자료

- [TurboQuant paper](https://arxiv.org/abs/2504.19874)
- [llama.cpp TurboQuant discussion](https://github.com/ggml-org/llama.cpp/discussions/20969)
