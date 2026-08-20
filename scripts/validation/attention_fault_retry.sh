#!/usr/bin/env bash
# Build and (when explicitly requested) run the Phase-4 attention
# post-graphExecute fail-closed/retry probe on S26 hardware.
set -euo pipefail

QNN_ROOT="${QNN_SDK_ROOT:-/home/hjw/qairt/2.48.0.260626}"
NDK_ROOT="${ANDROID_NDK_ROOT:-/home/hjw/android-ndk-r26c}"
ADB="${ADB:-/mnt/c/adb/adb.exe}"
ANDROID_SERIAL="${ANDROID_SERIAL:-R5KYB0654BW}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE="${STAGE:-/mnt/d/TurboQuant-QNN/stages/phase4-attention-fault-retry}"
WINDOWS_STAGE="${WINDOWS_STAGE:-D:/TurboQuant-QNN/stages/phase4-attention-fault-retry}"
FOUNDATION_STAGE="$STAGE/foundation"
FOUNDATION_WINDOWS_STAGE="$WINDOWS_STAGE/foundation"
PUSH="$STAGE/push"
EVIDENCE="$STAGE/evidence"
REMOTE="${REMOTE_DIR:-/data/local/tmp/turboquant-phase4-attention-fault-retry}"
NDK_CXX="$NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++"
STRICT=(-std=c++17 -O2 -Wall -Wextra -Werror -Wconversion)
mkdir -p "$PUSH" "$EVIDENCE"

message() { printf '\n=== %s ===\n' "$*"; }

build_runtime() {
  message "build current fused-attention op-package and M=1 models"
  STAGE="$FOUNDATION_STAGE" WINDOWS_STAGE="$FOUNDATION_WINDOWS_STAGE" \
    bash "$REPO/scripts/validation/attention_foundation.sh" oppkg
  STAGE="$FOUNDATION_STAGE" WINDOWS_STAGE="$FOUNDATION_WINDOWS_STAGE" \
    bash "$REPO/scripts/validation/attention_foundation.sh" models
  cp "$FOUNDATION_STAGE/push/libOpPkgExample_v81skel.so" "$PUSH/"
  cp "$FOUNDATION_STAGE/push/libOpPkgExample_arm.so" "$PUSH/"
  cp "$FOUNDATION_STAGE/push/libqnn_attention_fp16.so" "$PUSH/"
  cp "$FOUNDATION_STAGE/push/libqnn_attention_tq4.so" "$PUSH/"
}

build_native() {
  message "build production/fault adapters and fail-closed retry probe"
  # Test factories and the real CPU attention reference live in the canonical
  # runtime translation unit. Main is excluded; no reference is copied.
  "$NDK_CXX" "${STRICT[@]}" -Wno-unused-function \
    -DTQ_KV_APPEND_NO_MAIN -DTQ_KV_APPEND_TEST_SUPPORT \
    -I "$QNN_ROOT/include/QNN" -I "$REPO/device" \
    -c "$REPO/device/runtime/turboquant_full_model.cpp" \
    -o "$STAGE/runtime_attention_reference.o"

  "$NDK_CXX" "${STRICT[@]}" \
    -I "$QNN_ROOT/include/QNN" -I "$REPO/device" \
    -c "$REPO/device/tq_decode_attention_htp.cpp" \
    -o "$STAGE/tq_decode_attention_htp_prod.o"
  "$NDK_CXX" "${STRICT[@]}" \
    -DTQ_DECODE_ATTENTION_FAULT_INJECTION \
    -I "$QNN_ROOT/include/QNN" -I "$REPO/device" \
    -c "$REPO/device/tq_decode_attention_htp.cpp" \
    -o "$STAGE/tq_decode_attention_htp_fault.o"
  "$NDK_CXX" "${STRICT[@]}" -static-libstdc++ \
    -I "$QNN_ROOT/include/QNN" -I "$REPO/device" \
    "$REPO/device/tq_decode_attention_htp_fault_probe.cpp" \
    "$STAGE/tq_decode_attention_htp_fault.o" \
    "$STAGE/runtime_attention_reference.o" -ldl \
    -o "$PUSH/tq_decode_attention_htp_fault_probe"

  if grep -a -q "TQ_DECODE_ATTENTION_FAULT_HOOK_ACTIVE" \
      "$STAGE/tq_decode_attention_htp_prod.o"; then
    echo "FAIL: production adapter contains the verification-only hook" >&2
    return 1
  fi
  if ! grep -a -q "TQ_DECODE_ATTENTION_FAULT_HOOK_ACTIVE" \
      "$PUSH/tq_decode_attention_htp_fault_probe"; then
    echo "FAIL: fault probe was built without the injection hook" >&2
    return 1
  fi
  sha256sum \
    "$REPO/device/tq_decode_attention_htp.cpp" \
    "$REPO/device/tq_decode_attention_htp_fault_probe.cpp" \
    "$PUSH/tq_decode_attention_htp_fault_probe" \
    > "$EVIDENCE/local-build.sha256"
  echo "LOCAL BUILD PASS: production hook absent; fault hook present"
}

deploy() {
  message "deploy fault-retry probe to $REMOTE"
  for file in \
    lib/aarch64-android/libQnnHtp.so \
    lib/aarch64-android/libQnnHtpV81Stub.so \
    lib/aarch64-android/libQnnHtpPrepare.so \
    lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so; do
    cp "$QNN_ROOT/$file" "$PUSH/"
  done
  local required=(
    libOpPkgExample_v81skel.so libOpPkgExample_arm.so
    libqnn_attention_fp16.so libqnn_attention_tq4.so
    tq_decode_attention_htp_fault_probe
  )
  local artifact
  for artifact in "${required[@]}"; do
    if [[ ! -f "$PUSH/$artifact" ]]; then
      echo "FAIL: missing local artifact $PUSH/$artifact" >&2
      return 1
    fi
  done
  "$ADB" -s "$ANDROID_SERIAL" shell "mkdir -p '$REMOTE'" >/dev/null
  "$ADB" -s "$ANDROID_SERIAL" push "$WINDOWS_STAGE/push/." "$REMOTE/" \
    >/dev/null
  "$ADB" -s "$ANDROID_SERIAL" shell \
    "chmod 755 '$REMOTE/tq_decode_attention_htp_fault_probe'" >/dev/null
}

verify() {
  message "run FP16/TQ4 post-execute failure and same-session retry"
  local environment="export LD_LIBRARY_PATH=$REMOTE:/vendor/lib64:/vendor/dsp/cdsp; \
export ADSP_LIBRARY_PATH=$REMOTE:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"
  local failures=0
  local encoding
  for encoding in fp16 tq4; do
    local log="$EVIDENCE/${encoding}-fault-retry.log"
    "$ADB" -s "$ANDROID_SERIAL" shell \
      "cd '$REMOTE' && $environment && timeout 180 \
       ./tq_decode_attention_htp_fault_probe \
       --encoding '$encoding' \
       --model '$REMOTE/libqnn_attention_${encoding}.so' \
       --arm-package '$REMOTE/libOpPkgExample_arm.so' \
       --v81-package libOpPkgExample_v81skel.so; echo EXIT=\$?" \
      > "$log" 2>&1
    if grep -q "EXIT=0" "$log" && \
       grep -q "ATTENTION_MID_EXECUTE encoding=$encoding fail_after=2 warm_rc=0 .*app_context_unchanged=1 metrics_unchanged=1 kv_allocation_unchanged=1 downstream_delta=0 commit_delta=0 cpu_fallback_delta=0 warm_session_delta=0 failure_session_delta=0 warm_persistent_registration_delta=0 failure_persistent_registration_delta=0" "$log" && \
       grep -q "ATTENTION_RETRY encoding=$encoding retry_rc=0 .*kv_allocation_unchanged=1 calls=2 executes=3 output_copies=2 rejected=1 retry_session_delta=0 retry_persistent_registration_delta=0" "$log" && \
       grep -q "ATTENTION_FAULT_RETRY_SUMMARY encoding=$encoding hook_active=1 error_marker=1 post_execute_fail_closed=1 same_session_retry=1 cpu_reference_match=1 cpu_fallback_calls=0 kv_output_staging=0 plane_reregistrations=0 session_recreations=0 persistent_registration_delta=0 same_prepared_graph_reused=1 pass=1" "$log"; then
      echo "PASS $encoding: post-execute fail-closed and same-session retry"
    else
      echo "FAIL $encoding: see $log"
      tail -n 20 "$log"
      failures=$((failures + 1))
    fi
  done
  if [[ "$failures" != 0 ]]; then
    return 1
  fi
  sha256sum "$PUSH"/*.so "$PUSH/tq_decode_attention_htp_fault_probe" \
    > "$EVIDENCE/device-artifacts.sha256"
  echo "PHASE4 ATTENTION FAULT RETRY: ALL CHECKS PASSED"
}

case "${1:-all}" in
  runtime) build_runtime ;;
  native) build_native ;;
  deploy) deploy ;;
  verify) verify ;;
  all)
    build_runtime
    build_native
    deploy
    verify
    ;;
  *)
    echo "usage: $0 {runtime|native|deploy|verify|all}" >&2
    exit 2
    ;;
esac
