# Phase 2 Native C++ custom-op 호환 API

Phase 2의 전체 모델 runtime은 이후 HTP custom op가 사용할 실행 경계를 먼저
Native C++ CPU kernel로 고정합니다. 공개 계약은
`device/turboquant_custom_op_api.h`에 있으며 C와 C++ 양쪽에서 include할 수 있는
fixed-width POD descriptor와 함수 포인터로만 구성됩니다.

현재 dispatch는 다음과 같습니다.

| 단계 | KV append | attention |
| --- | --- | --- |
| Phase 2 | `tq_kv_append_cpu` | `tq_decode_attention_cpu` |
| Phase 3 | `tq_kv_append_htp` | `tq_decode_attention_cpu` |
| Phase 4 | `tq_kv_append_htp` | `tq_decode_attention_htp` |

Phase 3의 `tq_kv_append_htp`는 구현과 S26 검증이 완료됐습니다. Phase 4의
all-head/direct-packed HTP kernel, persistent-plane registration, production
`tq_decode_attention_htp` adapter와 full-model dispatch도 구현해 Qwen3-1.7B
실기기 smoke와 Qwen3-4B 1,024-token 전체 실행에서 검증했습니다. FP16 same-policy
gate는 통과했습니다. TQ4는 8개 sequence boundary×36 layer의 same-invocation
shadow를 모두 통과했지만 독립 end-to-end gate는 실패해 Phase 4 전체 상태를
`SUBSTANTIALLY_DONE`으로 유지합니다.
중요한 점은 이 함수들이
`TqKvAppendKernel`과 `TqDecodeAttentionKernel` 계약을 그대로 구현한다는 것입니다.
따라서 상위 decoder loop, position 관리와 KV byte layout을 다시 설계하지 않고
dispatch 함수만 단계별로 바꿀 수 있습니다.

plan과 runtime이 공유하는 canonical ABI identity는
`tq_custom_op_current_packed_v1`입니다. Native runner는
`kv_attention.abi`가 이 값과 정확히 일치하지 않으면 graph 실행 전에 실패합니다.
이는 attention의 append/read 의미를 고정하며, 물리 cache layout을 식별하는 기존
`cache.abi_id`와는 별도입니다.

## 한 allocation만 소유하는 KV descriptor

`TqKvBufferDescriptor`는 다음 항목을 모두 한 `allocation_base`와
`allocation_identity`에 연결합니다.

- `packed_k_buffer`
- `packed_v_buffer`
- `k_metadata`
- `v_metadata`
- header 및 layer별 sequence metadata
- 각 plane의 offset, head/layer stride, token byte 수
- layer/head/head-dim/capacity와 encoding

각 pointer는 별도 allocation이 아니라 같은 base에 대한 view입니다. CPU용 KV와
HTP용 KV를 따로 만들지 않습니다. 현재 `tqkv-device-v2`는 K/V 4-bit index와
FP16 norm plane을 이 descriptor로 노출하고, FP16 검증 policy도 한 실행 안에서는
동일한 single-allocation 원칙을 사용합니다. FP16과 TurboQuant 정확도 case가 서로
다른 cache 파일을 쓰는 것은 policy별 독립 실험이며 CPU/NPU 복제본을 뜻하지 않습니다.

CPU kernel은 descriptor의 모든 pointer/offset/stride가 선언된 allocation 안에 있고,
64-byte alignment와 실제 cache header geometry가 일치하는지 먼저 검사합니다.
잘못된 position, sequence length, capacity, layer/head shape 또는 서로 다른 allocation
view는 계산 전에 실패합니다.

Phase 4 foundation은 기존 descriptor를 바꾸지 않고 size-versioned
`TqKvLayoutDescriptor`와 `TqAttentionExecutionDescriptor`를 추가합니다. 전자는
whole-plane persistent registration span과 향후 hot/cold·mixed-bit 필드를, 후자는
one-layer/all-head 1회 dispatch, direct-packed tile access와 online softmax 계약을
명시합니다. 두 descriptor는 caller가 `struct_version`과 자신이 할당한
`struct_bytes`를 먼저 제공하는 in/out 크기 협상을 사용합니다. 지원하지 않는
version이나 작은 버퍼는 출력 변경 없이 거부하고, 구현은 caller capacity를 넘겨
쓰지 않습니다. 자세한 내용과 실기기 결과는
[Phase 4 HTP Attention foundation](phase4_htp_attention_foundation.md)에 있습니다.

## 실제 호출 순서

한 decoder layer에서 호출 순서는 다음과 같습니다.

```text
HTP q/k/v projection
  ↓
S26 CPU q/k head norm + RoPE
  ↓
TQ_KV_APPEND dispatch
  K_new(after norm/RoPE), V_new, position
  packed_K, packed_V, K_meta, V_meta에 payload 기록
  ↓
TQ_DECODE_ATTENTION dispatch
  Q(after norm/RoPE), 같은 packed/meta view
  sequence_length, causal mask → context
  ↓
application sequence commit
  ↓
HTP o projection
```

append kernel은 packed payload만 기록하고 sequence metadata를 commit하지 않습니다.
attention kernel도 cache를 읽기만 합니다. 두 kernel이 모두 성공한 다음 application이
committed length와 generation을 갱신합니다. 따라서 Phase 3에서는 HTP append completion
fence 뒤에 기존 CPU attention을 호출하고, 두 연산이 성공한 경우에만 같은 commit
경로를 사용할 수 있습니다.

현재 file-backed cache의 `MS_SYNC`는 application commit의 durability 비용입니다.
HTP kernel의 기능이나 향후 CPU↔HTP 동기화 fence를 뜻하지 않습니다.

## `CURRENT_PACKED` 수치 계약

공개 API version 1은 `CURRENT_PACKED` 의미를 사용합니다.

1. 현재 step의 K/V를 먼저 packed cache에 append합니다.
2. attention에는 현재 K/V dense tensor를 별도로 전달하지 않습니다.
3. attention은 과거와 현재 위치를 모두 같은 cache layout에서 읽습니다.
4. prefill은 row `r`마다 `position .. position+r`까지만 허용하는 causal mask를
   적용하므로 먼저 append된 미래 row를 읽지 않습니다.

이는 이전 Phase 2B 단일-layer 하네스의 `packed past + exact current` 의미와 의도적으로
다릅니다. 최종 HTP 예시 signature에는 `K_current`, `V_current` attention operand가 없기
때문에, 상위 구조를 그대로 유지하려면 현재 token도 cache encoding을 거쳐야 합니다.
Phase 6 host reference와 Phase 7 KV read 계수도 이 계약에 맞춰 갱신됩니다.

## Phase 2와 이후 단계의 경계

Phase 2에서 완료된 것은 API 모양, 단일 logical allocation, CPU kernel과
application dispatch입니다. 당시 allocation은 S26 CPU의 file-backed `MAP_SHARED`
mmap이었으며 아직 QNN memory handle로 등록되지 않았습니다.

Phase 3에서는 logical layout을 바꾸지 않고 다음 작업을 완료했습니다.

- HTP에서 접근할 수 있는 shared allocation으로 transport 교체
- QNN context별 K/V 및 metadata plane memory 등록
- `tq_kv_append_htp` adapter와 completion fence 구현
- CPU append와 HTP append의 packed byte 및 metadata byte-exact 검증

Phase 4에서는 같은 descriptor와 sequence contract를 유지한 채 foundation에서
검증한 custom op를 production `tq_decode_attention_htp` adapter에 연결했습니다. HTP
handle이나 process-local pointer는 persistent cache header에 저장하지 않고
context별 registration table에서 관리합니다. production graph의 메모리 한계를
피하기 위해 모든 K/V layer-plane slice handle을 prepare 시 등록해 전체 logical
cache를 덮고, invocation 중에는 실제 layer handle을 선택하며 position/sequence
length만 scalar input으로 바꿉니다. decode 경로의 plane 재등록은 없습니다.

Phase 4의 현재 구현·검증 범위와 같은-policy correctness/압축-quality 판정 분리는
[Phase 4 HTP fused Attention](phase4_htp_attention.md)에 기록합니다.

`experiments/history/phase2/device/cpu_layer.cpp`는 기존 exact-current 수치 비교를 보존하는 legacy
단일-layer 하네스입니다. 최종 교체 가능한 API의 기준 구현은 model geometry에 따라
28/36 layer를 구성하는 `device/runtime/turboquant_full_model.cpp`입니다.
