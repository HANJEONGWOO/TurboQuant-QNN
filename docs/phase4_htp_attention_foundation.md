# Phase 4 HTP Attention foundation

이 문서는 Phase 4 전체 모델 통합 전에 고정하고 S26에서 통과시킨 HTP Attention의
실행·메모리 계약을 보존하는 **historical foundation checkpoint**입니다. foundation
hardware PASS 자체는 Phase 4 전체 완료를 뜻하지 않습니다. 이후 production adapter와
full-model dispatch가 연결됐으며, 현재 Qwen3-4B 검증 상태는
[Phase 4 HTP fused Attention](phase4_htp_attention.md)에 기록합니다.

## 고정한 네 가지 조건

### 1. 한 layer의 모든 head를 graph 1회로 처리

`TqDecodeAttentionFp16`과 `TqDecodeAttentionTq4`는 query를
`[1, rows, query_heads, head_dim]`으로 받습니다. 하나의 custom-op invocation이
GQA mapping을 포함한 모든 Query/KV head를 처리하므로 head별 graph dispatch를
허용하지 않습니다.

공개 `TqAttentionExecutionDescriptor`도 다음 값을 고정합니다.

- `dispatch_granularity = TQ_ATTENTION_DISPATCH_ONE_LAYER_ALL_HEADS`
- `graph_executes_per_layer = 1`
- `dense_kv_materialization_bytes = 0`

### 2. KV 전체 plane을 persistent하게 등록

`TqKvLayoutDescriptor`는 application-owned single allocation 안의 다음 plane을
offset과 전체 byte span으로 표현합니다.

- FP16: packed K, packed V — 2개 persistent registration
- TQ4: packed K, packed V, K norm, V norm — 4개 persistent registration

하드웨어 probe는 별도 flat buffer를 만들지 않습니다. full-model runner와 동일한
production cache factory로 `CacheHeader`, sequence metadata, plane 순서, alignment와
stride가 들어간 rpcmem `CURRENT_PACKED` allocation을 만들고,
`tq_kv_layout_describe()`가 반환한 실제 offset으로 plane handle을 등록합니다. 이
handle을 graph 실행 전에 한 번 등록하고 서로 다른 layer와 sequence length로 두 번
실행하면서 재등록하지 않습니다. `layer`, `query_position`, `sequence_length`만
scalar input으로 바뀝니다. QNN handle, fd와 process pointer는 KV header에 저장하지
않습니다.

TQ4 transform은 layer마다 다른 signs/codebook을 사용합니다. 동일하게 등록된 작은
transform input buffer의 내용만 layer invocation 전에 갱신하며 QNN memhandle은
재등록하지 않습니다. 따라서 production adapter도 per-layer manifest 값을 같은
방식으로 전달할 수 있고, 전체 transform을 KV allocation에 복제할 필요가 없습니다.

### 3. 전체 KV 복원 없이 direct-packed tile 처리

초기 커널은 16-token tile을 다음 순서로 처리합니다.

```text
packed K/V tile load
  -> FP16 direct load 또는 TQ4 nibble/LUT + inverse WHT
  -> QK score
  -> online softmax state(max, denominator, accumulator) 갱신
  -> PV context
```

한 시점에 유지하는 것은 한 K vector, 한 V vector와 head별 accumulator뿐입니다.
`[sequence_length, heads, head_dim]` 크기의 dense FP16 K/V 또는 sequence 길이의
score 배열은 만들지 않습니다. 현재 코드는 수치 정확성 기준선이며 HVX
vectorization은 후속 성능 작업입니다.

### 4. 기존 ABI를 깨지 않는 versioned extension

기존 `TQ_CUSTOM_OP_API_VERSION=1`, `CURRENT_PACKED`,
`tq_custom_op_current_packed_v1`과 실제 cache byte layout은 유지합니다. 다음
size-versioned descriptor를 additive하게 추가했습니다.

- `TqKvLayoutDescriptor`
- `TqAttentionExecutionDescriptor`

layout descriptor에는 현재 비활성인 `hot_window_tokens`, hot/cold encoding과
bit-width, `token_block_size`, `cache_layout_version` 필드가 있습니다. Hot/Cold,
Uniform/Lloyd-Max, 2/4-bit mixed precision을 실제로 도입할 때 descriptor version을
올릴 수 있으며, 상위 decoder-loop invocation과 application commit 순서는 그대로
유지합니다.

descriptor 호출은 명시적인 in/out 크기 협상을 사용합니다. 호출자는 구조체를 0으로
초기화한 뒤 지원받으려는 `struct_version`과 자신이 할당한 용량인 `struct_bytes`를
설정합니다. 구현은 지원하지 않는 version과 v1보다 작은 용량을 fail-closed로
거부하며, 호출자 용량을 넘겨 쓰지 않습니다. v1의 크기와 주요 `offsetof`는 C/C++
회귀 테스트로 고정했습니다. 더 큰 미래 호출자 버퍼의 알 수 없는 tail이 보존되는지,
잘못된 version/size 실패 시 출력 버퍼가 byte-identical인지도 검사합니다.

## S26 foundation 검증 결과

검증 기기는 SM-S948N / SM8850 / V81이며 QAIRT 2.48.0.260626을 사용했습니다.
probe geometry는 2 layer, Query/KV head 4/2, head dimension 128, capacity 64입니다.
서로 다른 layer와 query position 7/31을 연속 실행했습니다.

| KV encoding | layer invocation | graph execute | persistent plane 등록 | 재등록 | 최대 relative RMS | 최소 cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 2 | 2 | 2 | 0 | `5.35e-7` | `1.0` |
| TQ4-LM-WHT | 2 | 2 | 4 | 0 | `3.28e-7` | `1.0` |

두 경우 모두 `dense_kv_materialization_bytes=0`이고, 각 layer invocation에서
전체 head가 정확히 한 번의 graph execute로 처리됐습니다. HTP 결과는 probe 안에
복제한 oracle이 아니라 실제 `tq_decode_attention_cpu()`가 같은 production cache를
읽은 결과와 비교했습니다. TQ4 두 layer는 서로 다른 transform을 사용했고 transform
재등록은 0회였습니다. V81 package 제거 대조군은 context 생성 전에 실패하며 출력이
만들어지지 않았습니다.

재현 명령:

```bash
bash scripts/validation/attention_foundation.sh all
```

정밀한 source/artifact/evidence SHA와 수치는
[`benchmarks/phase4_attention_foundation_receipt.json`](../benchmarks/phase4_attention_foundation_receipt.json)에
보존합니다.

## 코드 위치

- 공개 ABI와 versioned descriptor:
  `device/turboquant_custom_op_api.h`
- direct-packed online CPU oracle와 descriptor validator:
  `device/runtime/turboquant_full_model.cpp`
- V81 FP16/TQ4 fused attention op:
  `device/tq_decode_attention_fused_op.cpp`
- one-node/all-head QNN graph:
  `device/tq_htp_decode_attention_model.cpp`
- persistent-plane hardware probe:
  `device/tq_htp_decode_attention_probe.cpp`
- build/deploy/fail-closed 검증:
  `scripts/validation/attention_foundation.sh`

## foundation 이후 상태

foundation 이후 다음 항목은 구현됐습니다.

1. `tq_decode_attention_htp` production adapter와 full-model runner dispatch
2. Phase 3 HTP append와 Phase 4 HTP Attention의 process-local runtime 공유
3. Qwen3-1.7B M=16/M=1 FP16 same-policy smoke gate와 current-source 계측
4. strict-IEEE HVX/blocked kernel과 Qwen3-4B 1,024-token 전체 실행

production 최종 판정과 남은 최적화는 다음과 같습니다.

1. Qwen3-4B FP16은 같은 packed-online recurrence의 CPU(B)↔HTP(C) gate PASS
2. 기존 CPU two-pass(A)↔HTP packed-online(C)는 recurrence+backend 복합 진단으로
   재분류했으며, TQ4 B↔C는 all-boundary op-local shadow PASS에도 독립 end-to-end
   gate FAIL
3. 따라서 Phase 4A는 PASS, Phase 4B와 전체는 `SUBSTANTIALLY_DONE`
4. 추가 tile tuning과 비계측 production TTFT/TPOT·전력·메모리 측정은 후속 작업

Phase 3 append의 head별 execute와 transient slot registration은 이번 변경 범위에
포함하지 않았습니다. 새 Attention 구조를 그 방식으로 확장하지 않았다는 것이 이번
foundation의 핵심이며, append 자체의 batching은 별도 최적화입니다.
