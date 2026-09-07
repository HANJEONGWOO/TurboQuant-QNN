#!/usr/bin/env bash
# Build and verify the Phase-4 attention foundation on a real S26:
#   one layer/all heads -> one HTP graphExecute
#   every KV layer slice registered once and selected/reused
#   direct packed tiles -> online softmax -> context (no dense full-cache copy)
set -euo pipefail

QNN_ROOT="${QNN_SDK_ROOT:-/home/hjw/qairt/2.48.0.260626}"
HEXAGON_ROOT="${HEXAGON_SDK_ROOT:-/home/hjw/Hexagon_SDK/6.6.0.0}"
NDK_ROOT="${ANDROID_NDK_ROOT:-/home/hjw/android-ndk-r26c}"
HEXAGON_TOOLS_VERSION="${HEXAGON_TOOLS_VERSION:-19.0.07}"
ADB="${ADB:-/mnt/c/adb/adb.exe}"
ANDROID_SERIAL="${ANDROID_SERIAL:-R5KYB0654BW}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE="${STAGE:-/mnt/d/TurboQuant-QNN/stages/phase4-attention-foundation}"
WINDOWS_STAGE="${WINDOWS_STAGE:-D:/TurboQuant-QNN/stages/phase4-attention-foundation}"
REMOTE="${REMOTE_DIR:-/data/local/tmp/turboquant-phase4-attention-foundation}"
NDK_CXX="$NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++"
PUSH="$STAGE/push"
EVIDENCE="$STAGE/evidence"
mkdir -p "$PUSH" "$EVIDENCE"

message() { printf '\n=== %s ===\n' "$*"; }

build_op_package() {
  message "build V81/ARM op-package with fused attention ops"
  local build="$STAGE/oppkg_build"
  rm -rf "$build"
  mkdir -p "$build"
  cp "$QNN_ROOT/examples/QNN/OpPackage/HTP/QHPI"/*.cpp "$build/"
  cp "$QNN_ROOT/examples/QNN/OpPackage/HTP/QHPI"/*.h "$build/"
  cp "$QNN_ROOT/examples/QNN/OpPackage/HTP/Makefile" "$build/"
  cp "$REPO/device/tq_decode_attention_fused_op.cpp" "$build/"
  cp "$REPO/device/tq_tq4_raw_kernels.h" "$build/"

  python3 - "$build/Makefile" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text()
needle = "$(WORK)/hexagon-v81/%.o: %.cpp | $(WORK)/hexagon-v81"
flags = (
    "-mhvx-qfloat -mhvx-ieee-fp -mllvm -enable-xqf-gen=true "
    "-mllvm -hexagon-qfloat-mode=strict-ieee"
)
if text.count(needle) != 1:
    raise SystemExit("QAIRT V81 qfloat build-flags anchor changed")
path.write_text(
    text
    + "\n# TurboQuant fused attention only: preserve stock-op numerical flags.\n"
    + "$(WORK)/hexagon-v81/tq_decode_attention_fused_op.o: "
    + f"HEXAGON_CXX_FLAGS_V81 += {flags}\n"
)
PY

  python3 - "$build/ExampleOpPackageInterface.cpp" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text()
text = text.replace(
    'static constexpr auto sg_opNameSoftmaxCrouton = "Softmax_Crouton";',
    'static constexpr auto sg_opNameSoftmaxCrouton = "Softmax_Crouton";\n'
    'static constexpr auto sg_opNameTqAttentionFp16 = "TqDecodeAttentionFp16";\n'
    'static constexpr auto sg_opNameTqAttentionTq4 = "TqDecodeAttentionTq4";',
)
text = text.replace(
    'static std::array<const char *, 4> sg_opNames{\n'
    '    {sg_opNameRelu, sg_opNameMaxPool2d, sg_opNameSoftmax,\n'
    '     sg_opNameSoftmaxCrouton}};',
    'static std::array<const char *, 6> sg_opNames{\n'
    '    {sg_opNameRelu, sg_opNameMaxPool2d, sg_opNameSoftmax,\n'
    '     sg_opNameSoftmaxCrouton, sg_opNameTqAttentionFp16,\n'
    '     sg_opNameTqAttentionTq4}};',
)
needle = '''  } else if (std::string(opConfig.v1.typeName) == sg_opNameMaxPool2d) {
    if (opConfig.v1.numOfParams != 3 || opConfig.v1.numOfInputs != 1 ||
        opConfig.v1.numOfOutputs != 1)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  } else {
'''
replacement = '''  } else if (std::string(opConfig.v1.typeName) == sg_opNameMaxPool2d) {
    if (opConfig.v1.numOfParams != 3 || opConfig.v1.numOfInputs != 1 ||
        opConfig.v1.numOfOutputs != 1)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  } else if (std::string(opConfig.v1.typeName) == sg_opNameTqAttentionFp16) {
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 7 ||
        opConfig.v1.numOfOutputs != 1)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  } else if (std::string(opConfig.v1.typeName) == sg_opNameTqAttentionTq4) {
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 15 ||
        opConfig.v1.numOfOutputs != 1)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  } else {
'''
if needle not in text:
    raise SystemExit("validation patch anchor was not found")
text = text.replace(needle, replacement)
text = text.replace(
    'extern void register_softmax_ops();',
    'extern void register_softmax_ops();\n'
    'extern void register_tq_decode_attention_ops();',
)
text = text.replace(
    '  register_softmax_ops();\n  return THIS_PKG_NAME_STR;',
    '  register_softmax_ops();\n'
    '  register_tq_decode_attention_ops();\n'
    '  return THIS_PKG_NAME_STR;',
)
if text.count('register_tq_decode_attention_ops') != 2:
    raise SystemExit("QHPI registration patch failed")
path.write_text(text)
PY

  # The stock Makefile hard-codes older sibling SDK/tool versions.  Bind every
  # target variable to the installed V81-capable SDK instead.
  # shellcheck disable=SC1090
  source "$HEXAGON_ROOT/setup_sdk_env.source" >/dev/null 2>&1 || true
  local overrides="QNN_INCLUDE=$QNN_ROOT/include/QNN HEXAGON_SDK_ROOT=$HEXAGON_ROOT \
HEXAGON_SDK_ROOT_V81=$HEXAGON_ROOT HEXAGON_SDK_ROOT_V79=$HEXAGON_ROOT \
HEXAGON_SDK_ROOT_V75=$HEXAGON_ROOT HEXAGON_SDK_ROOT_V73=$HEXAGON_ROOT \
HEXAGON_SDK_ROOT_V69=$HEXAGON_ROOT HEXAGON_SDK_ROOT_V68=$HEXAGON_ROOT \
HEXAGON_SDK_ROOT_V85=$HEXAGON_ROOT HEXAGON_SDK_ROOT_X86=$HEXAGON_ROOT \
HEXAGON_TOOLS_VERSION_V81=$HEXAGON_TOOLS_VERSION \
HEXAGON_TOOLS_VERSION_X86=$HEXAGON_TOOLS_VERSION"
  (cd "$build" && QNN_SDK_ROOT="$QNN_ROOT" make htp_v81 $overrides)
  (cd "$build" && QNN_SDK_ROOT="$QNN_ROOT" ANDROID_NDK_ROOT="$NDK_ROOT" \
    make htp_aarch64 $overrides)
  cp "$build/build/hexagon-v81/libQnnHtpOpPackageExample.so" \
    "$PUSH/libOpPkgExample_v81skel.so"
  cp "$build/build/aarch64-android/libQnnHtpOpPackageExample.so" \
    "$PUSH/libOpPkgExample_arm.so"
}

build_models() {
  message "build FP16 and TQ4 all-head attention models"
  for encoding in fp16 tq4; do
    local tq4=0
    [[ "$encoding" == tq4 ]] && tq4=1
    sed "s/#define TQ_ATTN_TQ4 0/#define TQ_ATTN_TQ4 $tq4/" \
      "$REPO/device/tq_htp_decode_attention_model.cpp" \
      > "$STAGE/attention_${encoding}.cpp"
    (cd "$STAGE" && \
      QNN_SDK_ROOT="$QNN_ROOT" \
      PATH="$QNN_ROOT/bin/x86_64-linux-clang:$PATH" \
      LD_LIBRARY_PATH="$QNN_ROOT/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}" \
      PYTHONPATH="$QNN_ROOT/lib/python:${PYTHONPATH:-}" \
      "$QNN_ROOT/bin/x86_64-linux-clang/qnn-model-lib-generator" \
        -c "attention_${encoding}.cpp" -t aarch64-android \
        -l "qnn_attention_${encoding}" -o "model_${encoding}")
    cp "$STAGE/model_${encoding}/aarch64-android/libqnn_attention_${encoding}.so" \
      "$PUSH/"
  done
}

build_probe() {
  message "build production CURRENT_PACKED persistent-plane/all-head probe"
  "$NDK_CXX" -std=c++17 -O2 -Wall -Wextra -Wconversion \
    -DTQ_KV_APPEND_NO_MAIN -DTQ_KV_APPEND_TEST_SUPPORT \
    -I "$QNN_ROOT/include/QNN" -I "$REPO/device" \
    -c "$REPO/device/runtime/turboquant_full_model.cpp" \
    -o "$STAGE/runtime_attention_reference.o"
  "$NDK_CXX" -std=c++17 -O2 -Wall -Wextra -Werror -Wconversion \
    -static-libstdc++ -I "$QNN_ROOT/include/QNN" -I "$REPO/device" \
    -I "$QNN_ROOT/share/QNN/converter/jni" \
    "$REPO/device/tq_htp_decode_attention_probe.cpp" \
    "$STAGE/runtime_attention_reference.o" -ldl \
    -o "$PUSH/tq_htp_decode_attention_probe"
}

deploy() {
  message "deploy Phase-4 foundation to $REMOTE"
  for file in \
    lib/aarch64-android/libQnnHtp.so \
    lib/aarch64-android/libQnnHtpV81Stub.so \
    lib/aarch64-android/libQnnHtpPrepare.so \
    lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so; do
    cp "$QNN_ROOT/$file" "$PUSH/"
  done
  "$ADB" -s "$ANDROID_SERIAL" shell "mkdir -p '$REMOTE'" >/dev/null
  "$ADB" -s "$ANDROID_SERIAL" push "$WINDOWS_STAGE/push/." "$REMOTE/" >/dev/null
  "$ADB" -s "$ANDROID_SERIAL" shell \
    "chmod 755 '$REMOTE/tq_htp_decode_attention_probe'" >/dev/null
}

verify() {
  message "run FP16/TQ4 foundation checks on S26"
  local environment="export LD_LIBRARY_PATH=$REMOTE:/vendor/lib64:/vendor/dsp/cdsp; \
export ADSP_LIBRARY_PATH=$REMOTE:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"
  local failures=0
  for encoding in fp16 tq4; do
    local log="$EVIDENCE/${encoding}.log"
    "$ADB" -s "$ANDROID_SERIAL" logcat -c 2>/dev/null || true
    "$ADB" -s "$ANDROID_SERIAL" shell \
      "cd '$REMOTE' && $environment && ./tq_htp_decode_attention_probe \
       --encoding '$encoding' --model '$REMOTE/libqnn_attention_${encoding}.so' \
       --arm-pkg '$REMOTE/libOpPkgExample_arm.so' \
       --htp-pkg libOpPkgExample_v81skel.so; echo EXIT=\$?" \
      > "$log" 2>&1
    "$ADB" -s "$ANDROID_SERIAL" logcat -d 2>/dev/null \
      | grep -iE "Matched kernel.*tqDecodeAttention${encoding^}Impl" \
      > "$EVIDENCE/${encoding}_kernel.logcat.txt" || true
    local expected_planes=4  # 2 planes * 2 layers
    local expected_transform_updates=0
    [[ "$encoding" == tq4 ]] && expected_planes=8  # 4 planes * 2 layers
    [[ "$encoding" == tq4 ]] && expected_transform_updates=2
    if grep -q "EXIT=0" "$log" && \
       grep -q "ATTENTION_FOUNDATION_SUMMARY encoding=$encoding all_heads_one_execute=1 graph_executes=2 persistent_plane_registrations=$expected_planes plane_reregistrations=0 current_packed_descriptor=1 production_cache_factory=1 layer_transform_updates=$expected_transform_updates transform_reregistrations=0 dense_kv_materialization_bytes=0 token_tile=16 scalar_position_inputs=1 pass=1" "$log"; then
      printf 'PASS %s: all heads/one execute, persistent planes, direct packed online softmax\n' "$encoding"
    else
      printf 'FAIL %s: see %s\n' "$encoding" "$log"
      tail -n 20 "$log"
      failures=$((failures + 1))
    fi
  done
  local negative_log="$EVIDENCE/missing_v81_package.log"
  "$ADB" -s "$ANDROID_SERIAL" shell \
    "cd '$REMOTE' && $environment && ./tq_htp_decode_attention_probe \
     --encoding fp16 --model '$REMOTE/libqnn_attention_fp16.so' \
     --arm-pkg '$REMOTE/libOpPkgExample_arm.so' \
     --htp-pkg missing_attention_v81_skel.so; echo EXIT=\$?" \
    > "$negative_log" 2>&1
  if grep -q "ARM op-package registration failed" "$negative_log" || \
     grep -q "V81 op-package registration failed" "$negative_log" || \
     grep -q "contextCreate failed" "$negative_log"; then
    if ! grep -q "ATTENTION_FOUNDATION_SUMMARY" "$negative_log" && \
       ! grep -q "EXIT=0" "$negative_log"; then
      echo "PASS negative: missing V81 package -> no graph output"
    else
      echo "FAIL negative: missing V81 package unexpectedly produced output"
      failures=$((failures + 1))
    fi
  else
    echo "FAIL negative: missing V81 package was not rejected"
    failures=$((failures + 1))
  fi
  if [[ "$failures" != 0 ]]; then
    return 1
  fi
  sha256sum "$PUSH/libOpPkgExample_v81skel.so" \
    "$PUSH/libOpPkgExample_arm.so" \
    "$PUSH/libqnn_attention_fp16.so" \
    "$PUSH/libqnn_attention_tq4.so" \
    "$PUSH/tq_htp_decode_attention_probe" \
    > "$EVIDENCE/artifacts.sha256"
  echo "PHASE4 ATTENTION FOUNDATION: ALL CHECKS PASSED"
}

case "${1:-all}" in
  oppkg) build_op_package ;;
  models) build_models ;;
  probe) build_probe ;;
  deploy) deploy ;;
  verify) verify ;;
  all)
    build_op_package
    build_models
    build_probe
    deploy
    verify
    ;;
  *)
    echo "usage: $0 {all|oppkg|models|probe|deploy|verify}" >&2
    exit 2
    ;;
esac
