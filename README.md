# TurboQuant QNN

이 저장소는 정확성을 우선하는 CPU reference 구현부터 시작하여 TurboQuant를
Qualcomm NPU로 이식하기 위한 프로젝트입니다. HF evaluator는 CUDA 모델과 CPU
reference cache를 연결할 수 있지만, 현재 프로젝트 로드맵의 1단계 구현이며 QNN
또는 HTP kernel은 아직 포함하지 않습니다.

> [!NOTE]
> 현재 primary quality result는 **Qwen3-8B BF16/CUDA + WikiText-2 1,024
> tokens** 측정입니다. Phase 1 필수 preset이 fp16 대비 10% perplexity
> gate를 통과했고, 압축 preset의 KV payload는 73.44–82.81% 감소했습니다. 수치와 provenance는
> [`benchmarks/qwen3-8b-wikitext2.json`](benchmarks/qwen3-8b-wikitext2.json)에
> 저장했습니다.

CPU reference는 TurboQuant Algorithm 1을 따르며, 선택적으로 Algorithm 2의
QJL residual 경로를 제공합니다. 또한 향후 HTP custom operation으로 옮기기
쉬운 signed Walsh-Hadamard 변형도 포함합니다.

## TurboQuant Algorithm 1과 Algorithm 2

TurboQuant 논문은 목적이 다른 두 quantization algorithm을 제안합니다.

- **Algorithm 1:** 원본 vector의 reconstruction MSE를 줄이는 것이 목적
- **Algorithm 2:** query와 원본 vector 사이의 inner product를 unbiased하게
  추정하는 것이 목적

여기서 `R.R.`은 **Random Rotation**을 뜻합니다. 질문의 표현대로 Algorithm 1은
`Random Rotation + coordinate별 MSE-optimal scalar quantization`이고,
Algorithm 2는 Algorithm 1의 residual에 1-bit QJL correction을 추가합니다.
다만 정확히는 **Algorithm 2 전체가 QJL인 것이 아니라 Algorithm 1과 QJL을
결합한 two-stage algorithm**입니다.

| 구분 | Algorithm 1 | Algorithm 2 |
| --- | --- | --- |
| 논문 명칭 | MSE Optimal TurboQuant | Inner-product Optimal TurboQuant |
| 최적화 목표 | `x`와 `x_hat`의 reconstruction MSE | `dot(q, x)`의 unbiased estimation과 낮은 IP error |
| 목표 bit 수 | coordinate당 `b` bit | Algorithm 1에 `b-1` bit, QJL에 1 bit |
| 주요 저장값 | `b`-bit centroid index | `(b-1)`-bit centroid index와 1-bit QJL sign |
| 추가 scalar | 비단위 vector에서는 원본 norm | 원본 norm과 residual norm |
| 현재 대표 preset | `tq4-lm` | `tq4-lm-qjl` |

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

### Algorithm 2: Inner-product Optimal TurboQuant

Algorithm 1은 reconstruction MSE가 작더라도 inner product estimator에 bias가
생길 수 있습니다. Attention의 Key cache나 vector search에서는 원본 vector
자체뿐 아니라 query `q`와의 `dot(q, x)` 보존도 중요합니다.

Algorithm 2는 목표 bit-width가 `b`일 때 다음처럼 bit budget을 나눕니다.

```text
(b - 1) bit: Algorithm 1의 MSE quantization
      1 bit: Algorithm 1이 남긴 residual의 QJL sign
--------------------------------------------------
      b bit: coordinate당 전체 bit budget
```

먼저 Algorithm 1을 `b-1` bit로 적용합니다.

```text
u0 = DeQuant_MSE(Quant_MSE(u, bits=b-1))
r  = u - u0
rho = ||r||2
```

Algorithm 1이 residual `r`의 L2 norm을 먼저 작게 만들어 놓기 때문에, 원본
`u` 전체에 1-bit QJL을 직접 적용하는 것보다 작은 error에 correction bit를
집중할 수 있습니다.

그다음 Gaussian random projection matrix `S`로 residual을 투영하고 부호만
저장합니다. Positive는 1, negative는 0처럼 coordinate당 1 bit로 packing됩니다.

```text
z = sign(S * (r / rho))
payload = MSE indices + packed(z) + FP16(gamma) + FP16(rho)
```

현재 구현에서 QJL residual reconstruction은 row-vector 표기로 다음과 같습니다.

```text
r_hat = (sqrt(pi/2) / d) * rho * z * S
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
    RES --> QJL
    RN --> QJL["Gaussian projection + sign<br/>1-bit QJL"]
    U0 --> SUM["u_hat = u0 + r_hat"]
    QJL --> SUM
    SUM --> SCALE["x_hat = gamma * u_hat"]
```

QJL의 이론적 목적은 reconstruction MSE를 직접 최소화하는 것이 아닙니다.
Random projection에 대한 기댓값에서 다음 inner product가 unbiased하도록 만드는
것이 목적입니다.

```text
E[dot(q, x_hat)] = dot(q, x)
```

따라서 Algorithm 2가 Algorithm 1보다 항상 낮은 reconstruction `MSE`나 높은
`cosine`을 보여야 하는 것은 아닙니다. 비교할 때는 `IP bias`, `IP MSE`와 실제
attention/model 품질을 함께 봐야 합니다.

현재 `tq4-lm-qjl`은 전체 `b=4`인 Algorithm 2입니다. 즉 3-bit Lloyd-Max index와
1-bit QJL sign을 저장합니다. 이 프로젝트의 QJL matrix는 원 논문 정의와 같은
i.i.d. Gaussian projection입니다. `TheTom/turboquant_plus`의 QR-orthogonal QJL
variant 및 `llama.cpp` legacy layout과는 byte 단위로 호환되지 않습니다.

### Algorithm 2를 production 기본값으로 사용하지 않는 이유

논문에서 Algorithm 2는 random projection에 대한 expected inner product의 bias를
제거합니다. 하지만 transformer attention은 inner product를 그대로 출력하지 않고
scaling과 softmax를 적용합니다. QJL correction의 평균 bias가 작더라도 추가된
variance가 softmax에서 attention noise로 확대될 수 있습니다.

따라서 이 프로젝트에서는 다음 원칙을 사용합니다.

- Algorithm 1 계열을 주요 reconstruction 및 HTP 이식 대상으로 사용
- Algorithm 2/QJL은 논문 재현과 비교 실험을 위한 optional preset으로 유지
- QJL의 효과는 같은 3-bit MSE stage만 사용하는 `tq3-lm` 통제군과 비교
- 최종 채택 여부는 synthetic IP metric만으로 정하지 않고 perplexity, generation,
  long-context retrieval까지 검증

자세한 이론과 pseudocode는 [TurboQuant 논문의 Section 3.1 및 3.2](https://arxiv.org/html/2504.19874#S3)를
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

## 구현된 preset 한눈에 보기

Phase 1 체크리스트의 필수 preset은 기존 다섯 개(`fp16`, `tq4-lm`,
`tq4-uniform`, `tq2-4`, `tq4-lm-qjl`) 그대로입니다. 여기에 Algorithm 2의
QJL correction만 분리해 측정할 수 있도록 진단용 `tq3-lm`을 추가했고,
WHT와 Lloyd-Max의 조합을 검증하기 위한 Phase 2 후보 `tq4-lm-wht`도
제공합니다. 두 mode 모두 Phase 1 필수 항목이나 `phase1_reference_gate`에는
포함되지 않으므로 필수 항목의 1:1 대응은 바뀌지 않습니다.

| Preset | Rotation | Index 구성 | vector별 부가 정보 | 주 용도 |
| --- | --- | --- | --- | --- |
| `fp16` | 없음 | 없음 | 없음 | 정확도 및 메모리 baseline |
| `tq4-lm` | dense Haar | 4-bit Lloyd-Max | FP16 norm 1개 | 논문에 가까운 MSE reference |
| `tq4-lm-wht` | signed WHT | 4-bit Lloyd-Max | FP16 norm 1개 | WHT + Lloyd-Max Phase 2 후보 |
| `tq4-uniform` | signed WHT | 4-bit uniform | FP16 norm 1개 | 단순하고 NPU 친화적인 비교 대상 |
| `tq2-4` | split별 dense Haar | regular 2-bit, outlier channel 4-bit | FP16 norm 2개 | channel mixed-precision 실험 |
| `tq3-lm` | dense Haar | 3-bit Lloyd-Max | FP16 norm 1개 | QJL 없는 matched control (진단용) |
| `tq4-lm-qjl` | dense Haar + QJL projection | 3-bit Lloyd-Max, 1-bit QJL sign | FP16 norm 2개 | Algorithm 2/QJL 비교 실험 |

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
    LM3["tq3-lm (진단용)<br/>128 x 3-bit index + FP16 norm<br/>48 B + 2 B = 50 B"]
    QJL["tq4-lm-qjl<br/>128 x 3-bit index + 128 x 1-bit sign + FP16 norm 2개<br/>48 B + 16 B + 4 B = 68 B"]
    ROOT --> FP16
    ROOT --> LM
    ROOT --> LMWHT
    ROOT --> UNI
    ROOT --> MIX
    ROOT --> LM3
    ROOT --> QJL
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

### `tq3-lm`: QJL 비교를 위한 3-bit matched control

`tq3-lm`은 `tq4-lm-qjl`의 첫 단계와 같은 dense rotation, 3-bit Lloyd-Max
codebook 및 seed를 사용하지만 QJL residual correction은 저장하거나 더하지
않습니다. Phase 1 체크리스트를 확장하는 production 후보가 아니라 QJL의 비용과
효과를 분리하는 통제군입니다. `head_dim=128`에서는 48 B index와 FP16 norm 2 B,
총 50 B/vector를 사용합니다.

### `tq4-lm-qjl`: 3-bit Lloyd-Max + 1-bit residual

이 preset은 TurboQuant Algorithm 2의 아이디어를 비교하기 위한 경로입니다.
먼저 3-bit Lloyd-Max로 단위 vector를 복원한 뒤 남은 residual을 별도로
계산합니다. Residual의 norm을 저장하고 fixed Gaussian projection 결과의 부호를
coordinate마다 1 bit로 packing합니다.

```mermaid
flowchart LR
    A["단위 vector u"] --> B["3-bit Lloyd-Max 복원 u0"]
    A --> C["residual r = u - u0"]
    B --> C
    C --> D["rho = ||r||2"]
    D --> E["QJL projection"]
    E --> F["sign만 1-bit로 저장"]
    B --> G["복원 시 u0 + QJL residual"]
    F --> G
```

- **목적:** QJL residual이 inner-product bias/error에 주는 영향을 재현하고 비교
- **payload:** 3-bit index 48 B, QJL sign 16 B, 원본/residual FP16 norm 4 B로
  총 68 B/vector
- **주의:** QJL은 raw inner product의 bias를 줄이는 것이 목표지만 variance가
  softmax를 거치며 attention noise로 확대될 수 있어 production preset에서는
  기본적으로 사용하지 않음
- **주의:** 현재 projection은 원 논문 형태의 deterministic Gaussian matrix이며
  `TheTom/turboquant_plus`의 QR-orthogonal QJL variant 및 llama.cpp legacy
  layout과 byte 호환되지 않음

기본 validation의 `m=d=128` 설정에서는 QJL correction의 분산 때문에
`tq4-lm-qjl`이 matched control인 `tq3-lm`보다 reconstruction MSE와 IP MSE가
커질 수 있습니다. 반면 아래 고정 seed 예시의 IP bias 절댓값은 작아집니다.
Unbiased 성질은 projection randomness에 대한 기댓값이므로 한 projection에서의
MSE 우위를 뜻하지 않습니다. 두 행을 함께 출력하는 이유가 바로 이 차이를
분리하기 위해서입니다.

## Payload와 static data의 차이

Index와 QJL sign은 실제 `uint8` bitstream으로 packing됩니다. 메모리는 두 종류로
나누어 보고합니다.

- **Payload:** token이 추가될 때마다 증가하는 KV cache 데이터. Packed index,
  FP16 norm, QJL sign/residual norm 및 policy의 exact sink/recent tensor를 포함합니다.
- **Static data:** sequence length와 관계없이 quantizer가 보유하는 rotation matrix,
  sign vector, codebook, decision boundary, QJL projection 및 mixed-precision channel
  index입니다.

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
예시는 다음과 같습니다.

```text
preset                  MSE     cosine     IP MSE     IP bias   payload/vector   static KiB
-------------------------------------------------------------------------------------------
fp16               0.000000   1.000000   0.000000  -7.162e-09        256.00 B        0.00
tq4-lm             0.009661   0.995252   0.000077   3.706e-05         66.00 B       64.12
tq4-lm-wht         0.009343   0.995402   0.000073  -6.725e-05         66.00 B        1.12
tq4-uniform        0.013614   0.993292   0.000106   1.065e-05         66.00 B        1.12
tq2-4              0.085609   0.956543   0.000674   2.433e-04         44.00 B       41.15
tq3-lm             0.034407   0.982888   0.000271   2.572e-04         50.00 B       64.06
tq4-lm-qjl         0.053336   0.974500   0.000411   2.222e-05         68.00 B      128.06
```

이 고정 seed 예시에서는 `tq4-lm-wht`가 compressed preset 중 reconstruction
MSE와 IP MSE가 가장 작고, `tq2-4`가 가장 작은 payload를 제공하는 대신 오차가
커집니다. `tq4-lm-wht`와 `tq4-lm`의 차이는 rotation뿐이므로 WHT와 dense Haar를
통제 비교할 수 있고, `tq4-lm-wht`와 `tq4-uniform`의 차이는 codebook뿐이므로
Lloyd-Max와 uniform quantization을 통제 비교할 수 있습니다.
`tq3-lm`과 `tq4-lm-qjl`을 비교하면 QJL이 추가하는 18 B/vector와 IP bias/MSE
변화를 같은 3-bit MSE stage 위에서 분리할 수 있습니다.
이 숫자는 synthetic random vector에 대한 결과이며 실제 모델의 우열을 확정하지
않습니다. `fp16` error도 정확히 0이라기보다 출력 정밀도인 소수점 6자리에서
0으로 반올림되어 보일 수 있습니다.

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
- QJL의 목적처럼 inner-product preservation을 비교할 때 유용
- softmax, attention scaling, mask, V accumulation 및 model layer propagation은
  포함하지 않으므로 낮은 IP MSE가 실제 perplexity나 generation 품질을 보장하지 않음

### `IP bias`: inner-product error의 평균 방향성

```text
IP bias = (1/(M*N)) * sum_j sum_i
          (dot(q_j, x_hat_i) - dot(q_j, x_i))
```

- **절댓값이 낮을수록 좋음**, 이상적인 값은 0
- 양수/음수 부호는 각각 평균적인 과대/과소 추정을 뜻함
- QJL의 unbiased 목표를 관찰하는 지표지만, 유한한 query/vector 표본과 하나의
  고정 projection에서는 정확히 0일 필요가 없음
- 작은 bias가 작은 variance 또는 작은 IP MSE를 보장하지 않으므로 두 열을 함께 비교

### `payload/vector`: KV vector 하나의 실제 payload bytes

```text
payload/vector = compressed.payload_nbytes / number_of_vectors
```

- **낮을수록 cache가 작음**
- Packed index와 저장된 FP16 norm/QJL 정보를 포함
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
- Dense rotation matrix, WHT sign vector, codebook, decision boundary, QJL projection,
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
BF16으로 단일 CUDA GPU에서 실행**하는 구성입니다. Qwen3-8B는 약 8.2B parameter이고
BF16 checkpoint가 약 16.4 GB여서
24 GB VRAM에 KV와 실행 여유를 남깁니다. 반면
[`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B)는 약 14.8B parameter이고
BF16 checkpoint만 약 29.6 GB이므로 24 GB VRAM 단일 GPU 기본값으로는 부적합합니다.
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

다음 명령은 기본 8B 모델을 내려받고 Phase 1 필수 preset 다섯 개, 진단용
`tq3-lm`, Phase 2 후보 `tq4-lm-wht`를 BF16/CUDA에서 평가합니다.

```bash
PYTHONPATH=src python scripts/evaluate_hf.py \
  --model Qwen/Qwen3-8B \
  --device cuda \
  --dtype bfloat16 \
  --text-file /path/to/evaluation.txt \
  --max-tokens 2048 \
  --chunk-size 128
```

이미 cache된 모델/tokenizer만 사용하고 그 다운로드에 network로 접근하지 않으려면
`--local-files-only`를 추가합니다.

의미 있는 perplexity 결과를 얻으려면 실제 사용 환경을 대표하는 local corpus를
사용해야 합니다. 내장 text는 smoke test 용도입니다.

WikiText-2 test split을 직접 불러와 fp16 대비 상대 perplexity delta까지 기록하려면
다음처럼 실행합니다. `--max-relative-perplexity-delta`를 지정하면 어느 compressed
preset이든 허용치를 넘을 때 non-zero로 종료합니다. 아래 명령은 Phase 1 필수
mode만 명시하므로 후보나 진단 mode를 gate에 섞지 않고 정기 benchmark/CI에
사용할 수 있습니다.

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
  --modes fp16,tq4-lm,tq4-uniform,tq2-4,tq4-lm-qjl \
  --max-relative-perplexity-delta 0.10
```

위 10% 기준은 저장된 Qwen3-8B 1,024-token primary 측정의 Phase 1
reference preset에 적용했으며 gate를 통과했습니다. 더 긴 context나 다른
corpus/model에 대한 승인은 해당 조건으로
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

| Mode | Perplexity | fp16 대비 상대 delta | KV payload (MiB) | Payload 감소 |
| --- | ---: | ---: | ---: | ---: |
| `fp16` | 7.13 | 0.00% | 143.86 | 0.00% |
| `tq4-lm` | 7.11 | -0.22% | 37.09 | 74.22% |
| `tq4-lm-wht` (Phase 2 후보) | 7.16 | +0.37% | 37.09 | 74.22% |
| `tq4-uniform` | 7.21 | +1.13% | 37.09 | 74.22% |
| `tq2-4` | 7.13 | -0.02% | 24.73 | **82.81%** |
| `tq3-lm` (진단용) | 7.54 | +5.74% | 28.10 | 80.47% |
| `tq4-lm-qjl` | 7.66 | +7.45% | 38.21 | 73.44% |

`phase1_reference_gate`는 fp16 대비 상대 PPL delta 10%를 기준으로
기존 Phase 1 압축 preset 네 개만 판정해 통과했습니다. `tq4-lm-wht`는 이
gate에 포함되지 않은 Phase 2 후보이며, 관측값은 PPL 7.16, fp16 대비
+0.37%였습니다. 후보의 payload는 37.09 MiB로 fp16보다 74.22%
작았고 static data는 0.08 MiB였습니다. 이는 dense `tq4-lm`의 static data
4.51 MiB보다 98.25% 작은 값입니다. 이 수치와 표의 음수 delta는 모두
1,024-token 표본의 관측값이며, 양자화가 일반적으로 fp16보다 더 높은 품질을
보장한다는 뜻은 아닙니다.
`tq2-4`는 PPL을 거의 유지하면서 payload를 82.81% 줄인 가장 공격적인
Phase 1 preset입니다. 반면 `tq4-lm-qjl`은 matched 3-bit control인 `tq3-lm`보다
PPL과 payload가 모두 불리해 현재는 알고리즘 재현용 optional preset으로 유지합니다.

동일한 Lloyd-Max codebook을 쓰는 `tq4-lm`과 비교하면 이 8B 표본에서 WHT
후보의 상대 PPL delta가 0.59%p 높아 rotation의 영향을 볼 수 있습니다.
동일한 WHT를 쓰는 `tq4-uniform`과 비교하면 Lloyd-Max 후보의 상대 delta가
0.76%p 낮아 codebook의 영향을 분리해 볼 수 있습니다. 이 차이는 한 모델과
1,024-token 표본의 관측이며 장문 context나 HTP 실행 성능을 대신하지 않습니다.

동일 입력과 전체 mode를 재현하는 pinned 명령은 다음과 같습니다.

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
  --modes fp16,tq4-lm,tq4-lm-wht,tq4-uniform,tq2-4,tq3-lm,tq4-lm-qjl
```

이 전체 측정 명령에는 global threshold를 넣지 않습니다. 저장된 report의
`phase1_reference_gate`가 기존 Phase 1 압축 preset 네 개만 10% 기준으로
판정하고, `tq3-lm`과 `tq4-lm-wht`는 각각 진단 및 후보 관측값으로 분리합니다.

### Qwen3-4B / Qwen3-1.7B / WikiText-2 배포 타깃 크기 측정

8B는 실제 Qualcomm 모바일 배포 예산을 넘어서므로, 문서 §11이 권장하는 배포
타깃 크기인 `Qwen/Qwen3-4B`(약 4.02B)와 `Qwen/Qwen3-1.7B`(약 1.72B)를 8B와
**동일한 조건**(BF16/CUDA SDPA, WikiText-2 raw test split revision
`b08601e04326c79dfdd32d625aee71d232d685c3`의 처음 1,024 token, 128-token chunk,
FP32 loss)으로 측정했습니다. 전체 report와 model/dataset/token hash는
[`benchmarks/qwen3-4b-wikitext2.json`](benchmarks/qwen3-4b-wikitext2.json)와
[`benchmarks/qwen3-1.7b-wikitext2.json`](benchmarks/qwen3-1.7b-wikitext2.json)에
보존했습니다. RTX 3090 peak CUDA reservation은 4B 7.78 GiB, 1.7B 4.10 GiB였습니다.

**Qwen3-4B** (revision `1cfa9a7208912126459214e8b04321603b3df60c`, fp16 PPL 9.99)

| Mode | Perplexity | fp16 대비 상대 delta | KV payload (MiB) | Payload 감소 |
| --- | ---: | ---: | ---: | ---: |
| `fp16` | 9.99 | 0.00% | 143.86 | 0.00% |
| `tq4-lm` | 10.64 | +6.50% | 37.09 | 74.22% |
| `tq4-lm-wht` (Phase 2 후보) | 10.43 | +4.41% | 37.09 | 74.22% |
| `tq4-uniform` | 10.33 | +3.38% | 37.09 | 74.22% |
| `tq2-4` | 11.28 | +12.92% | 24.73 | **82.81%** |
| `tq3-lm` (진단용) | 12.24 | +22.58% | 28.10 | 80.47% |
| `tq4-lm-qjl` | 16.92 | +69.35% | 38.21 | 73.44% |

**Qwen3-1.7B** (revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, fp16 PPL 10.74)

| Mode | Perplexity | fp16 대비 상대 delta | KV payload (MiB) | Payload 감소 |
| --- | ---: | ---: | ---: | ---: |
| `fp16` | 10.74 | 0.00% | 111.89 | 0.00% |
| `tq4-lm` | 12.71 | +18.39% | 28.85 | 74.22% |
| `tq4-lm-wht` (Phase 2 후보) | 11.78 | +9.65% | 28.85 | 74.22% |
| `tq4-uniform` | 18.65 | +73.68% | 28.85 | 74.22% |
| `tq2-4` | 11.96 | +11.35% | 19.23 | **82.81%** |
| `tq3-lm` (진단용) | 62.37 | +480.74% | 21.85 | 80.47% |
| `tq4-lm-qjl` | 350.05 | +3159.48% | 29.72 | 73.44% |

이 배포 타깃 측정에서 관찰되는 핵심은 다음과 같습니다.

- **8B의 near-lossless는 배포 크기로 내려오지 않습니다.** 동일 대칭 preset이
  모델이 작아질수록 단조 악화합니다(`tq4-lm`: 8B −0.22% → 4B +6.50% →
  1.7B +18.39% → historical 0.6B +113.02%).
- **`phase1_reference_gate`(gate preset 네 개, 10% 기준)를 4B·1.7B 모두 통과하지
  못합니다.** 4B는 `tq2-4`(+12.92%)와 `tq4-lm-qjl`(+69.35%)이, 1.7B는 gate 네 개가
  전부(`tq4-lm` +18.39% 포함) 실패합니다. 현재 gate를 통과한 크기는 8B뿐입니다.
- **codebook 효과가 배포 크기에서 극적입니다.** 1.7B에서 동일 WHT rotation 위의
  `tq4-lm-wht`(Lloyd-Max, +9.65%)와 `tq4-uniform`(uniform, +73.68%) 차이가 큽니다.
  8B에서 근접했던 uniform이 작은 모델에서는 붕괴하므로, 배포 타깃에서는
  uniform이 아니라 **WHT + Lloyd-Max**가 필요함을 시사합니다.
- **WHT + Lloyd-Max(`tq4-lm-wht`)가 dense `tq4-lm`보다 오히려 유리합니다.** 4B에서
  +4.41% vs +6.50%, 1.7B에서 +9.65% vs +18.39%로 delta가 낮으면서 static data도
  훨씬 작습니다(1.7B 64,288 B vs 3,676,960 B). 1.7B에서 10% 미만인 유일한 preset이
  바로 이 gate 밖 후보입니다.
- **outlier 채널 보호(mixed)는 여전히 유효합니다.** 1.7B에서 `tq2-4`(2.5-bit,
  +11.35%)가 `tq4-lm`(4-bit, +18.39%)보다 낫습니다.
- 이 수치는 `chunk_size=128`의 prefill 위주 측정이므로 token-by-token
  decode(`chunk_size=1`)나 장문 context 품질은 별도로 측정해야 합니다.

정리하면 8B 결과는 알고리즘 정확성의 상한 검증이고, 실제 배포 타깃(1.7B/3–4B)에서
near-lossless를 얻으려면 비대칭 K/V 정책(K bit 상향 + token-0 sink + outlier 채널
보호)과 WHT + Lloyd-Max codebook 조합이 필요합니다. 위 표의 대칭 preset run은 그
조합을 포함하지 않습니다.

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
| `tq3-lm` (진단용) | 618.79 | +4711.47% | 21.85 |
| `tq4-lm-qjl` | 1546.45 | +11924.64% | 29.72 |

이 historical 0.6B run에서는 Phase 1 quantizer preset 네 개가 10%
`phase1_reference_gate`를 통과하지 못했습니다. 현재 quality 판정은 위 8B
primary report로 대체되었으며, 8B에서는 해당 gate를 통과했습니다.

당시 0.6B/Qwen2.5 비교 범위에서 수행한 원인 진단의 수치와 반증된 가설은
[`benchmarks/qwen3-0.6b-kv-diagnostics.json`](benchmarks/qwen3-0.6b-kv-diagnostics.json)에
별도로 기록했습니다. 핵심은 다음과 같습니다.

- real K/V의 회전 후 분포와 reconstruction error는 sphere-marginal 이론과 일치해
  코드북/분포 불일치는 원인이 아니었음
- K top-32 채널은 energy의 평균 87.0%를 차지하지만 V top-32는 34.5%뿐이어서
  동일한 mixed policy를 K/V에 쓰면 V만 불필요하게 손상됨
- 후반 query의 token-0 attention mass는 layer 평균 51.0%지만 token-0 norm은
  오히려 작아, sink는 large-norm이 아니라 Q/K 방향 정렬 현상이었음
- 현재 chunk까지 즉시 양자화하는 기존 계약과 BF16 loss 누적이 측정을 크게
  악화시켰으며, exact-current 계약과 FP32 loss로 각각 수정함
- Qwen2.5-1.5B/512-token 대조에서 global `tq4-lm`은 +544.6%였음.
  당시 0.6B/1.5B 범위에서는 모델 크기 하나만으로 원인을 설명할 수 없었지만,
  현재 8B에서 Phase 1 preset이 gate를 통과한 결과는 scale에 따라 robustness가
  달라질 수 있음을 보여 그 결론을 다른 크기로 일반화할 수 없음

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
  --modes fp16,tq4-lm,tq4-uniform,tq2-4,tq3-lm,tq4-lm-qjl
```

## Reference data flow

```text
K/V head vector
  -> 현재 attention에는 원본 K/V 전달
  -> 저장 policy에서 exact sink/recent와 compressed middle 분리
  -> middle: FP32 normalization + rotation + scalar quantization
  -> packed indices + FP16 norm (+ optional packed QJL residual)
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
- QNN graph, HTP op package, Android runtime 및 shared buffer는 아직 미포함
- Dense QR rotation은 논문 reference이며 signed WHT는 구현 변형
- QJL은 비교 용도로 제공하지만 주요 4-bit preset에서는 비활성화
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
- prefill 16 token + decode 2 step: 압축된 과거 cache를 실제로 읽음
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

### Phase 5 — Qwen3-1.7B 전체 28-layer persistent runtime

단일 layer가 통과한 다음 경로는 Qwen3-1.7B 전체 모델을 대상으로 합니다. 28개
decoder layer의 `q/k/v/o/gate/up/down`과 LM head를 prefill/decode shape별 W8A16으로
변환하여 총 394개 graph를 만들고, decoder 4개 layer씩 7개 context와 LM-head context
하나로 구성합니다. embedding, norm, RoPE, TurboQuant attention/KV와 elementwise 연산은
S26 CPU, linear graph는 S26 HTP에서 실행됩니다.

KV 경로는 공개 C-compatible API로 분리되어 현재
`tq_kv_append_cpu → tq_decode_attention_cpu`를 호출합니다. `packed_K`, `packed_V`,
K/V metadata와 sequence metadata는 하나의 application-owned allocation을 공유하며,
두 kernel 성공 뒤 application이 commit합니다. 현재 K/V도 먼저 pack한 뒤 attention이
같은 cache만 읽는 `CURRENT_PACKED` 계약입니다. Phase 3에서는 append dispatch만 HTP로,
Phase 4에서는 attention dispatch까지 HTP로 교체할 수 있습니다. 상세 계약은
[Phase 2 Native custom-op 호환 API](docs/phase2_custom_op_api.md)에 있습니다.

```bash
source venv/bin/activate
export PYTHONPATH="$PWD/src"

python scripts/phase2_full_model.py export
python scripts/phase2_full_model.py build
python scripts/phase2_full_model.py context
python scripts/phase2_full_model.py stage --stage-dir /mnt/c/tq-full-model-stage
python scripts/phase2_full_model.py run \
  --stage-dir /mnt/c/tq-full-model-stage \
  --adb /mnt/c/adb/adb.exe
```

대용량 push가 중간에 끊겼다면 같은 `run` 명령에 `--resume-remote`를 추가합니다.
기기에 남은 파일 중 stage SHA-256과 일치하는 것만 재사용하고, 누락되거나 달라진
부모 디렉터리 그룹만 다시 전송한 뒤 전체 원격 hash를 검증합니다.

native runner 한 PID가 8개 persistent context binary의 모든 bytes와 CPU static tensor,
28-layer KV cache를 S26 프로세스에 먼저 상주시킵니다. HTP는 512 MiB memory-limit hint를
사용해 필요한 graph로 lazy switching하며, 실행 검증기는 context config marker 8개,
정확히 591개 HTP 호출, 84개 KV commit과 CPU/HTP event interleaving을 확인합니다.
calibration은 pinned WikiText `train`, 평가는 `test`로 분리되고 raw weight/calibration,
context, stage와 push된 기기 파일까지 SHA-256으로 fail-closed 검증합니다.
Phase 5 calibration forward 자체도 native runner와 같은 `CURRENT_PACKED`
(`tq_custom_op_current_packed_v1`) 계약을 사용합니다. 이 계약을 포함하지 않는 기존
schema 1 export/DLC/context/stage는 재사용할 수 없으므로 `export --force`부터 다시
생성해야 합니다.

자세한 준비 조건, artifact 구성과 성공 조건은
[Phase 5 전체 모델 배포 런북](docs/phase2_full_model.md)을 참고하세요. 이 구현의 존재는
실기기 end-to-end 정확도나 성능 수치가 이미 측정되었다는 뜻은 아닙니다.

### Phase 6 — S26 end-to-end correctness

Phase 5의 finite/shape smoke를 통과한 전체 모델을 pinned BF16 reference와 비교합니다.
FP16 KV와 `tq4-lm-wht` KV 각각에 대해 prefill 16 token과 M=1 decode 8회를 실행하며,
teacher-forced layer/logits 비교와 greedy token feedback을 별도 검증합니다.

```bash
source venv/bin/activate
export PYTHONPATH="$PWD/src"

python scripts/phase2_correctness.py reference --force
python scripts/phase2_correctness.py run \
  --stage-dir /mnt/c/tq-full-model-stage \
  --adb /mnt/c/adb/adb.exe
python scripts/phase2_correctness.py verify
```

각 decoder layer와 logits의 row별 cosine 0.99 이상, relative RMS 0.15 이하,
teacher argmax 95% 이상, greedy token 90% 이상이 고정 gate입니다. 모든 decode/layer의
실제 prior-KV read, greedy prediction→feedback recurrence, 서로 다른 FP16/TurboQuant cache와
decode policy 효과, 네 policy/mode case가 모두 확인되어야 최종
`passed=true`가 됩니다. 어느 하나라도 실패하면
실행 자체가 완료됐더라도 Phase 6는 미완료입니다.
고정 수치 gate는 각 device case를 동일 KV policy의 host reference와 비교하며,
FP16↔TurboQuant 상호 수치는 압축 영향 진단으로 별도 기록합니다.
`CURRENT_PACKED`에서는 prefill의 현재 K/V도 policy별 cache encoding을 거치므로
FP16/TurboQuant prefill의 byte-identical 결과를 요구하지 않습니다.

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

python scripts/phase2_full_model.py stage \
  --stage-dir /mnt/c/tq-full-model-stage --force
python scripts/phase2_performance.py run \
  --stage-dir /mnt/c/tq-full-model-stage \
  --adb /mnt/c/adb/adb.exe \
  --measured-runs 3 --decode-steps 8 --force
python scripts/phase2_performance.py verify \
  --stage-dir /mnt/c/tq-full-model-stage
```

QNN `graphExecute()` 내부의 DMA/FastRPC와 실제 bus traffic은 현재 API로 분리할 수 없으므로
`unobserved`로 남기고, CPU 측 float32↔uFxp16 경계 시간과 논리 RAW payload만 별도
보고합니다. Phase 6 gate가 실패한 상태에서 얻은 값은 `accuracy_qualified=false`인 잠정
baseline이며, 성능 artifact의 `complete=true`를 정확도 통과로 해석하면 안 됩니다.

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
>   python scripts/phase2_qnn_check.py --model Qwen/Qwen3-1.7B --local-files-only \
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
python ~/git/TurboQuant-QNN/scripts/phase2_export_demo_linear.py --out-dir .
```

생성물: `model.onnx`, `x.raw`(테스트 입력), `calib.raw`(보정 입력),
`y_ref.raw`(FP32 정답). 단계 1~5는 모두 이 작업 폴더에서 실행합니다.

> 기본값은 **랜덤 가우시안 weight**라 파이프라인 점검용입니다. 랜덤 weight에는
> outlier 채널이 없어 저비트 양자화가 실제보다 쉬워 보이므로, **양자화 정확도를
> 측정할 때는 실제 모델**을 쓰세요(평가 입력과 다른 프롬프트로 calibration을
> 분리합니다):
>
> ```bash
> python ~/git/TurboQuant-QNN/scripts/phase2_export_demo_linear.py --out-dir . \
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
