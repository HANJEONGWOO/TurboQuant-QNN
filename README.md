# TurboQuant QNN

이 저장소는 정확성을 우선하는 CPU reference 구현부터 시작하여 TurboQuant를
Qualcomm NPU로 이식하기 위한 프로젝트입니다. 현재 프로젝트 로드맵의 1단계를
구현했으며, QNN 또는 HTP kernel은 아직 포함하지 않습니다.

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

| Preset | Rotation | Index 구성 | vector별 부가 정보 | 주 용도 |
| --- | --- | --- | --- | --- |
| `fp16` | 없음 | 없음 | 없음 | 정확도 및 메모리 baseline |
| `tq4-lm` | dense Haar | 4-bit Lloyd-Max | FP16 norm 1개 | 논문에 가까운 MSE reference |
| `tq4-uniform` | signed WHT | 4-bit uniform | FP16 norm 1개 | 단순하고 NPU 친화적인 비교 대상 |
| `tq2-4` | split별 dense Haar | regular 2-bit, outlier channel 4-bit | FP16 norm 2개 | channel mixed-precision 실험 |
| `tq4-lm-qjl` | dense Haar + QJL projection | 3-bit Lloyd-Max, 1-bit QJL sign | FP16 norm 2개 | Algorithm 2/QJL 비교 실험 |

아래 저장 구조는 `head_dim=128`인 vector 하나를 예로 듭니다. 괄호 안의
크기는 현재 CPU reference가 계산하는 순수 payload이며 padding, allocator 및
Python object overhead는 포함하지 않습니다.

```mermaid
flowchart TB
    ROOT["head_dim=128<br/>vector 하나의 payload"]
    FP16["fp16<br/>128 x FP16 values<br/>256 B"]
    LM["tq4-lm<br/>128 x 4-bit index + FP16 norm<br/>64 B + 2 B = 66 B"]
    UNI["tq4-uniform<br/>128 x 4-bit index + FP16 norm<br/>64 B + 2 B = 66 B"]
    MIX["tq2-4<br/>32 x 4-bit + 96 x 2-bit + FP16 norm 2개<br/>16 B + 24 B + 4 B = 44 B"]
    QJL["tq4-lm-qjl<br/>128 x 3-bit index + 128 x 1-bit sign + FP16 norm 2개<br/>48 B + 16 B + 4 B = 68 B"]
    ROOT --> FP16
    ROOT --> LM
    ROOT --> UNI
    ROOT --> MIX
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
outlier channel로 선택합니다. 기본 `head_dim=128` 설정은 32개 channel에 4-bit,
나머지 96개 channel에 2-bit를 사용합니다.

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

- **장점:** 기본 128차원 설정의 평균 index bit 수는
  `(32*4 + 96*2) / 128 = 2.5 bits/value`
- **용도:** 중요한 channel에 더 많은 bit를 배정하는 mixed-precision 연구
- **payload:** 두 group의 packed index와 FP16 norm 2개, 총 44 B/vector
- **주의:** 여기서 outlier는 개별 token의 큰 값이 아니라 calibration chunk에서
  지속적으로 크다고 판단된 **channel**을 의미함
- **주의:** calibration data에 따라 선택이 달라지며 production의
  `turbo2/3/4` 또는 K/V asymmetric policy와 동일한 format이 아님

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

## Payload와 static data의 차이

Index와 QJL sign은 실제 `uint8` bitstream으로 packing됩니다. 메모리는 두 종류로
나누어 보고합니다.

- **Payload:** token이 추가될 때마다 증가하는 KV cache 데이터. Packed index,
  FP16 norm, QJL sign 및 residual norm을 포함합니다.
- **Static data:** sequence length와 관계없이 quantizer가 보유하는 rotation matrix,
  sign vector, codebook, decision boundary, QJL projection 및 mixed-precision channel
  index입니다.

현재 `TurboQuantCache`는 layer마다 K quantizer와 V quantizer를 별도로 만듭니다.
따라서 standalone validation의 `static KiB`는 quantizer 하나의 값이고, 실제 HF
cache의 static data는 layer 수와 K/V quantizer 수에 따라 더 커집니다. 향후 HTP
구현에서는 동일한 WHT sign과 codebook을 graph 또는 op package 상수로 공유할 수
있습니다.

## CPU reference 평가지표

`scripts/validate_reference.py`는 unit-norm random vector `N`개와 unit-norm query
`M`개를 만들고, 각 preset의 reconstruction 품질과 저장 비용을 출력합니다.

```text
preset                  MSE     cosine     IP MSE   payload/vector   static KiB
```

기본 인자 `dimension=128`, `vectors=256`, `queries=64`, `seed=7`로 실행한
예시는 다음과 같습니다.

```text
preset                  MSE     cosine     IP MSE   payload/vector   static KiB
-------------------------------------------------------------------------------
fp16               0.000000   1.000000   0.000000        256.00 B        0.00
tq4-lm             0.009661   0.995252   0.000077         66.00 B       64.12
tq4-uniform        0.013614   0.993292   0.000106         66.00 B        1.12
tq2-4              0.085609   0.956543   0.000674         44.00 B       41.15
tq4-lm-qjl         0.053336   0.974500   0.000411         68.00 B      128.06
```

이 예시에서는 `tq4-lm`이 compressed preset 중 reconstruction 품질이 가장
높고, `tq2-4`가 가장 작은 payload를 제공하는 대신 오차가 커집니다.
`tq4-uniform`은 `tq4-lm`과 payload가 같지만 static data가 훨씬 작습니다.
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

`metrics.py`는 표에 표시되지 않는 `relative_l2`, `ip_bias`, `ip_max_abs`도
계산할 수 있습니다. 이는 평균 상대 error, inner-product error의 평균 방향성,
가장 큰 단일 inner-product error를 진단할 때 사용합니다.

## 기존 개발 환경 사용

```bash
cd ~/git/turboquant-qnn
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

## Hugging Face 평가

`TurboQuantCache`는 `past_key_values`로 전달되며 Transformers를 전역적으로
patch하지 않습니다. 따라서 Llama 및 Qwen 계열 attention은 기존 cache
interface를 통해 packed cache를 사용합니다.

다음 명령은 선택한 모델을 내려받고 모든 1단계 preset을 CPU에서 평가합니다.

```bash
PYTHONPATH=src python scripts/evaluate_hf.py \
  --model Qwen/Qwen3-0.6B \
  --text-file /path/to/evaluation.txt \
  --max-tokens 2048 \
  --chunk-size 128
```

이미 cache된 모델만 사용하고 network에 접근하지 않으려면
`--local-files-only`를 추가합니다.

의미 있는 perplexity 결과를 얻으려면 실제 사용 환경을 대표하는 local corpus를
사용해야 합니다. 내장 text는 smoke test 용도입니다.

## Reference data flow

```text
K/V head vector
  -> FP32 CPU normalization
  -> dense orthogonal rotation 또는 signed WHT
  -> Lloyd-Max 또는 uniform scalar quantization
  -> packed indices + FP16 norm (+ optional packed QJL residual)
  -> Hugging Face attention의 cache 요청 시 CPU dequantization
```

CPU attention을 호출할 때마다 전체 cache를 복원합니다. 이는 1단계에서 수치적
동작과 안정적인 packed layout을 확립하기 위한 의도적인 구현입니다. 이후
HTP fused attention operation은 전체 dequantized cache를 materialize하지 않고
packed cache를 직접 사용해야 합니다.

## 현재 범위

- CPU tensor만 지원
- Llama/Qwen 계열 모델을 위한 dynamic full-attention cache
- QNN graph, HTP op package, Android runtime 및 shared buffer는 아직 미포함
- Dense QR rotation은 논문 reference이며 signed WHT는 구현 변형
- QJL은 비교 용도로 제공하지만 주요 4-bit preset에서는 비활성화

## 참고 자료

- [TurboQuant paper](https://arxiv.org/abs/2504.19874)
- [llama.cpp TurboQuant discussion](https://github.com/ggml-org/llama.cpp/discussions/20969)
