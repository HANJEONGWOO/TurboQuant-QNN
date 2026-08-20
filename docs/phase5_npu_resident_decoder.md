# Phase 5: NPU-resident Decoder Block

## 상태

현재 구현은 Qwen3-4B의 FP16 linear transport에서 반복 decoder block을 HTP로
연결했으며, S26 bounded M=128 canary를 통과했습니다. TQ4-LM-WHT도 동일 경로에서
실행은 성공하지만 CPU-decoder 대조군 대비 수치 gate를 통과하지 못했습니다.

- FP16: bounded hardware/correctness **PASS**
- TQ4-LM-WHT: execution contract PASS, end-to-end numerical **FAIL**
- 전체 Phase 5: **SUBSTANTIALLY_DONE**

한 chunk 결과는 127-target diagnostic이며 WikiText PPL이나 1,024-token 최종
acceptance가 아닙니다. 별도의 8×M128 실행으로 1,023-target PPL도 측정했습니다.

## 실행 경계

HTP resident 경로는 layer마다 다음 순서를 유지합니다.

1. hidden FP32 RMSNorm → FP16 linear input
2. Q/K/V FullyConnected
3. Q/K head RMSNorm + RoPE, V FP16→FP32
4. CURRENT_PACKED KV append
5. direct-packed online-softmax attention
6. context FP32→FP16, O projection
7. attention residual + post-attention RMSNorm
8. gate/up projection, SiLU(gate)×up
9. down projection + residual
10. 마지막 layer 뒤 final RMSNorm + LM head

Tokenizer, prompt/position metadata, decode-loop 제어와 argmax/token 선택은 CPU에
남습니다. Embedding lookup도 현재 CPU이며 step마다 hidden seed를 rpcmem에 한 번
씁니다. 최종 logits는 token 선택과 evidence 저장을 위해 host에서 읽습니다. 따라서
“전체 모델이 NPU-only” 또는 “CPU traffic 0”이라고 표현하지 않습니다.
Bounded canary는 correctness 검증을 위해 HTP attention context를 CPU shadow와
비교합니다. 이 validation-only read는 main hidden recurrence에 다시 입력되지 않으며,
일반 full run에서는 명시적 shadow sequence를 요청하지 않는 한 수행되지 않습니다.

## 메모리·runtime 계약

`TqDecoderWorkspaceDescriptor`는 process-local, size-versioned ABI입니다. row shape별
단일 rpcmem allocation 안에 다음 영역이 있습니다.

- hidden A/B
- attention/MLP/final norm
- Q/K/V projection 및 postprocess
- attention context와 O branch
- gate/up/gated/down
- logits

Append adapter가 unified custom-op backend/package를 한 번 등록하고, attention과
decoder adapter가 lease를 빌립니다. 별도의 세 번째 backend에서 같은 package를 다시
등록하지 않습니다. Main linear context는 workspace region을 context별 `(fd, offset)`
handle로 한 번 등록하고, 같은 RMSNorm 입력을 쓰는 Q/K/V 및 같은 MLPNorm 입력을
쓰는 gate/up graph는 handle을 공유합니다.

정상 invocation에는 다음이 모두 0이어야 합니다.

- decoder invocation mem registration
- host intermediate copies
- hidden layer round-trip
- CPU elementwise fallback
- host fallback
- rejected calls

소멸 순서는 main-linear resident memhandle → decoder workspace/context → attention →
append runtime → KV cache입니다. 따라서 rpcmem을 가리키는 handle보다 allocation이
먼저 해제되지 않습니다.

## S26 bounded 결과

환경: SM-S948N / SM8850 / QAIRT 2.48.0.260626, Qwen3-4B, M=128,
36 layers, HTP append + HTP attention + rpcmem, `chunk_limit=1`.

공통 resident 카운터:

- linear graph executes: 253 (`36×7 + LM head`)
- decoder glue graph executes: 289 (`36×8 + final RMSNorm`)
- append calls/executes: 36 / 576
- attention calls/executes: 36 / 36
- workspaces/sessions: 1 / 1
- hidden seed loads: 1
- invocation registrations/intermediate copies/CPU fallback: 0 / 0 / 0

| KV | worst-row rel-RMS | minimum row cosine | worst normalized max-abs | row argmax | 결과 |
| --- | ---: | ---: | ---: | ---: | --- |
| FP16 | 0.00742584 | 0.99997903 | 0.00261506 | 128/128 | PASS |
| TQ4-LM-WHT | 0.92490589 | 0.78546350 | 0.21424332 | 119/128 | FAIL |

FP16 gate는 rel-RMS≤0.03, cosine≥0.9995, normalized max-abs≤0.04,
argmax=100%입니다. TQ4에도 같은 임계값을 적용했습니다. TQ4 HTP attention의 각
same-invocation CPU shadow는 통과했으므로 custom attention 한 호출의 큰 산술 오류로
설명되지는 않습니다. 그러나 현재 결과만으로 재양자화 boundary amplification을
유일한 원인으로 확정하지 않습니다.

대표 판정과 하위 결과 SHA는
[`qwen3-4b-phase5-resident-decoder.json`](../benchmarks/qwen3-4b-phase5-resident-decoder.json)에,
policy별 row-level 수치는 같은 디렉터리의 FP16/TQ4 canary receipt에 보존합니다.

## WikiText-2 PPL

고정된 1,024-token 입력에서 8개 M=128 logits를 생성하고 마지막 chunk의 127개
row만 채점해 총 1,023 targets를 사용했습니다. 두 decoder arm 모두 HTP append,
HTP packed-online attention, rpcmem backing을 사용합니다. Full PPL run의
validation-only CPU attention shadow는 비활성화했으며, 기존 8-boundary shadow는
recurrence에 값을 돌려주지 않는 별도 검증입니다.

| KV | CPU decoder PPL | HTP resident decoder PPL | HTP vs CPU | HTP TQ4 vs FP16 |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 9.9634090035 | 9.9598195681 | -0.036026% | — |
| TQ4-LM-WHT | 11.9063688348 | 11.0012050536 | -7.602350% | +10.455867% |

FP16은 same-policy PPL을 사실상 유지했습니다. TQ4 HTP resident 결과는 CPU decoder
대조군보다 낮은 PPL을 보였지만, 이를 tensor parity PASS로 재해석하지 않습니다.
Bounded canary의 row-level 차이와 argmax 불일치는 그대로 남아 있으며, 한 평가
stream에서 낮아진 PPL이 수치 drift의 일반적인 유익성을 보장하지 않기 때문입니다.

## 재현

Adapter/package를 current stage plan에 맞춰 빌드합니다.

```bash
PYTHONPATH=.:src venv/bin/python scripts/turboquant_adapter.py build-adapter \
  --plan /mnt/d/TurboQuant-QNN/stages/qwen3-4b-phase5-decoder-chunk128/full_model.plan \
  --output-dir /mnt/d/TurboQuant-QNN/stages/phase5-decoder-4b-current \
  --kv-capacity active --force
```

Stage 후 reference/candidate를 실행합니다. 나머지 backend와 backing은 같아야 합니다.

```bash
COMMON="--artifact-dir .phase2_full_model/qwen3-4b-all-fp16-chunk128-v81 \
--stage-dir /mnt/d/TurboQuant-QNN/stages/qwen3-4b-phase5-decoder-chunk128 \
--remote-dir /data/local/tmp/turboquant-qwen3-4b-phase5-decoder \
--adb /mnt/c/adb/adb.exe --kv-append-backend htp --attention-backend htp \
--kv-store rpcmem --kv-capacity active --chunk-limit 1 --resume-remote"

PYTHONPATH=.:src venv/bin/python scripts/turboquant_full_model.py run \
  --runtime-profile cpu-decoder-reference $COMMON --kv-mode fp16
PYTHONPATH=.:src venv/bin/python scripts/turboquant_full_model.py run \
  --runtime-profile htp-resident $COMMON --kv-mode fp16
```

`scripts/turboquant_compare.py`가 metrics, manifest/stage/build receipt, logits SHA와
decoder/append/attention counter를 교차검증한 뒤 row-level 수치 gate를 계산합니다.

## 남은 acceptance

1. M16 prefill→M1 decode shape switching을 4B artifact로 검증
2. TQ4 amplification의 최초 decoder-boundary 진단과 개선
3. decoder glue scalar kernels의 HVX/graph fusion 성능 최적화
4. production execute-failure/retry negative control

현재 adapter는 single-session/single-thread runner 범위입니다. Multi-allocation,
concurrent serving과 production performance completion을 주장하지 않습니다.
