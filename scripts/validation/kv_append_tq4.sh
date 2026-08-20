#!/usr/bin/env bash
# =============================================================================
# Phase-3C: build the TqKvAppendTq4 HTP custom op + prove full-buffer byte parity
# (packed 4-bit indices AND FP16 norm metadata) vs the REAL tq_kv_append_cpu
# (TQ_KV_ENCODING_TURBOQUANT4) on a real S26.
#
# The op-package here registers BOTH ops (examples.OpPackage::TqKvAppendFp16 from
# 3B and ::TqKvAppendTq4) so one package serves both. The reference kernel +
# MappedKvCache factory are linked from device/runtime/turboquant_full_model.cpp
# (-DTQ_KV_APPEND_NO_MAIN -DTQ_KV_APPEND_TEST_SUPPORT).
#
# Fail-closed: every device run's exit code is checked and PASS strings
# (mismatches=0, memcmp=0, guard corrupted=0, execute count) asserted; logs under
# $STAGE/evidence. Categories: random, zero, impulse, outlier, boundary.
# Staging: no KV-output/full-cache/HTP->CPU copy; FP32 input copies (values +
# one-time transform) are printed by the harness (input_copies/input_copy_bytes).
# =============================================================================
set -euo pipefail
Q="${QNN_SDK_ROOT:-/home/hjw/qairt/2.48.0.260626}"
SDK="${HEXAGON_SDK_ROOT:-/home/hjw/Hexagon_SDK/6.6.0.0}"
NDK="${ANDROID_NDK_ROOT:-/home/hjw/android-ndk-r26c}"
ADB="${ADB:-/mnt/c/adb/adb.exe}"; SER="${ANDROID_SERIAL:-R5KYB0654BW}"
TOOLS_VER="${HEXAGON_TOOLS_VERSION:-19.0.07}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STG="${STAGE:-/mnt/d/TurboQuant-QNN/stages/phase3-htp-kv-append/tq4}"
WSTG="${WSTAGE:-D:/TurboQuant-QNN/stages/phase3-htp-kv-append/tq4}"
RD="${REMOTE_DIR:-/data/local/tmp/turboquant-phase3-htp-kv-append/tq4}"
NDK_CXX="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++"
EV="$STG/evidence"; mkdir -p "$STG/push" "$EV"
msg(){ printf '\n=== %s ===\n' "$*"; }
ENVSTR="export LD_LIBRARY_PATH=$RD:/vendor/dsp/cdsp:/vendor/lib64; \
export ADSP_LIBRARY_PATH=$RD:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"

build_oppkg() {
  msg "build op-package with TqKvAppendFp16 + TqKvAppendTq4"
  local BD="$STG/oppkg_build"; rm -rf "$BD"; mkdir -p "$BD"
  cp "$Q/examples/QNN/OpPackage/HTP/QHPI"/*.cpp "$Q/examples/QNN/OpPackage/HTP/QHPI"/*.h "$BD/"
  cp "$Q/examples/QNN/OpPackage/HTP/Makefile" "$BD/"
  cp "$REPO/device/tq_kv_append_fp16_op.cpp" "$REPO/device/tq_kv_append_tq4_op.cpp" "$BD/"
  python3 - "$BD/ExampleOpPackageInterface.cpp" <<'PY'
import sys
p=sys.argv[1]; s=open(p).read()
s=s.replace('static constexpr auto sg_opNameSoftmaxCrouton = "Softmax_Crouton";',
  'static constexpr auto sg_opNameSoftmaxCrouton = "Softmax_Crouton";\n'
  'static constexpr auto sg_opNameTqKvAppendFp16 = "TqKvAppendFp16";\n'
  'static constexpr auto sg_opNameTqKvAppendTq4 = "TqKvAppendTq4";')
s=s.replace('static std::array<const char *, 4> sg_opNames{\n    {sg_opNameRelu, sg_opNameMaxPool2d, sg_opNameSoftmax,\n     sg_opNameSoftmaxCrouton}};',
  'static std::array<const char *, 6> sg_opNames{\n    {sg_opNameRelu, sg_opNameMaxPool2d, sg_opNameSoftmax,\n     sg_opNameSoftmaxCrouton, sg_opNameTqKvAppendFp16, sg_opNameTqKvAppendTq4}};')
s=s.replace('  } else {\n    return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;\n  }\n\n  return QNN_SUCCESS;\n}',
  '  } else if (std::string(opConfig.v1.typeName) == sg_opNameTqKvAppendFp16) {\n'
  '    if (opConfig.v1.numOfParams > 0 || opConfig.v1.numOfInputs != 1 ||\n        opConfig.v1.numOfOutputs != 1)\n      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;\n'
  '  } else if (std::string(opConfig.v1.typeName) == sg_opNameTqKvAppendTq4) {\n'
  '    if (opConfig.v1.numOfParams > 0 || opConfig.v1.numOfInputs != 4 ||\n        opConfig.v1.numOfOutputs != 2)\n      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;\n'
  '  } else {\n    return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;\n  }\n\n  return QNN_SUCCESS;\n}')
s=s.replace('extern void register_softmax_ops();',
  'extern void register_softmax_ops();\nextern void register_tq_kv_append_fp16_ops();\nextern void register_tq_kv_append_tq4_ops();')
s=s.replace('  register_softmax_ops();\n  return THIS_PKG_NAME_STR;',
  '  register_softmax_ops();\n  register_tq_kv_append_fp16_ops();\n  register_tq_kv_append_tq4_ops();\n  return THIS_PKG_NAME_STR;')
assert s.count('TqKvAppendTq4')==4 and s.count('register_tq_kv_append_tq4_ops')==2, "patch failed"
open(p,'w').write(s); print("Interface.cpp patched (fp16 + tq4)")
PY
  source "$SDK/setup_sdk_env.source" >/dev/null 2>&1 || true
  local OV="QNN_INCLUDE=$Q/include/QNN HEXAGON_SDK_ROOT=$SDK HEXAGON_SDK_ROOT_V81=$SDK \
HEXAGON_SDK_ROOT_V79=$SDK HEXAGON_SDK_ROOT_V75=$SDK HEXAGON_SDK_ROOT_V68=$SDK HEXAGON_SDK_ROOT_V69=$SDK \
HEXAGON_SDK_ROOT_V73=$SDK HEXAGON_SDK_ROOT_V85=$SDK HEXAGON_SDK_ROOT_X86=$SDK \
HEXAGON_TOOLS_VERSION_V81=$TOOLS_VER HEXAGON_TOOLS_VERSION_X86=$TOOLS_VER"
  ( cd "$BD" && QNN_SDK_ROOT="$Q" make htp_v81 $OV >/dev/null )
  ( cd "$BD" && QNN_SDK_ROOT="$Q" make htp_aarch64 $OV ANDROID_NDK_ROOT="$NDK" >/dev/null )
  cp "$BD/build/hexagon-v81/libQnnHtpOpPackageExample.so"    "$STG/push/libOpPkgExample_v81skel.so"
  cp "$BD/build/aarch64-android/libQnnHtpOpPackageExample.so" "$STG/push/libOpPkgExample_arm.so"
}

build_lib() {
  msg "build runtime test-support object"
  "$NDK_CXX" -std=c++17 -O2 -static-libstdc++ -DTQ_KV_APPEND_NO_MAIN -DTQ_KV_APPEND_TEST_SUPPORT \
    -I "$Q/include/QNN" -c "$REPO/device/runtime/turboquant_full_model.cpp" \
    -o "$STG/runtime_reference.o"
}

build_models() {
  msg "build tq4 decode (ROWS=1) + prefill (ROWS=16) models"
  sed 's/#define TQ_MODEL_ROWS 1/#define TQ_MODEL_ROWS 1/'  "$REPO/device/tq_htp_kv_append_tq4_model.cpp" > "$STG/tq4_decode.cpp"
  sed 's/#define TQ_MODEL_ROWS 1/#define TQ_MODEL_ROWS 16/' "$REPO/device/tq_htp_kv_append_tq4_model.cpp" > "$STG/tq4_prefill.cpp"
  for m in decode prefill; do
    ( cd "$STG" && QNN_SDK_ROOT="$Q" PATH="$Q/bin/x86_64-linux-clang:$PATH" \
      LD_LIBRARY_PATH="$Q/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}" PYTHONPATH="$Q/lib/python:${PYTHONPATH:-}" \
      "$Q/bin/x86_64-linux-clang/qnn-model-lib-generator" -c "tq4_$m.cpp" -t aarch64-android -l "qnn_tq4_$m" -o "libs_$m" >/dev/null )
    cp "$STG/libs_$m/aarch64-android/libqnn_tq4_$m.so" "$STG/push/"
  done
}

build_harness() {
  msg "build tq4 parity harness (links runtime_reference.o)"
  [ -f "$STG/runtime_reference.o" ] || build_lib
  "$NDK_CXX" -std=c++17 -O2 -Wall -Wextra -static-libstdc++ \
    -I "$Q/include/QNN" -I "$Q/share/QNN/converter/jni" -I "$REPO/device" \
    "$REPO/device/tq_htp_kv_append_tq4_probe.cpp" "$STG/runtime_reference.o" -ldl \
    -o "$STG/push/tq_htp_kv_append_tq4_probe"
}

deploy() {
  msg "deploy to $RD"
  for f in lib/aarch64-android/libQnnHtp.so lib/aarch64-android/libQnnHtpV81Stub.so \
           lib/aarch64-android/libQnnHtpPrepare.so lib/aarch64-android/libQnnSystem.so \
           lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so bin/aarch64-android/qnn-net-run; do cp "$Q/$f" "$STG/push/"; done
  # all FOUR op inputs, so qnn-net-run can actually execute the tq4 graph
  python3 - "$STG/push" <<'PY'
import sys, numpy as np
d = sys.argv[1]
np.linspace(-2, 2, 128, dtype='<f4').tofile(f"{d}/values.raw")
(np.where(np.arange(128) % 2 == 0, 1.0, -1.0).astype('<f4')).tofile(f"{d}/signs_in.raw")
(np.where(np.arange(128) % 3 == 0, 1.0, -1.0).astype('<f4')).tofile(f"{d}/signs_out.raw")
np.linspace(-1, 1, 16, dtype='<f4').tofile(f"{d}/codebook.raw")
PY
  printf 'values:=%s/values.raw signs_in:=%s/signs_in.raw signs_out:=%s/signs_out.raw codebook:=%s/codebook.raw\n' \
    "$RD" "$RD" "$RD" "$RD" > "$STG/push/tq4_input_list.txt"
  "$ADB" -s "$SER" shell "mkdir -p $RD" >/dev/null
  "$ADB" -s "$SER" push "$WSTG/push/." "$RD/" >/dev/null
  "$ADB" -s "$SER" shell "chmod 755 $RD/tq_htp_kv_append_tq4_probe $RD/qnn-net-run" >/dev/null
}

FAILS=0
check_run() {   # $1=label  $2=probe args
  local label="$1"; local args="$2"; local log="$EV/${label// /_}.log"
  "$ADB" -s "$SER" shell "cd $RD && $ENVSTR && ./tq_htp_kv_append_tq4_probe \
    --arm-pkg $RD/libOpPkgExample_arm.so --htp-pkg libOpPkgExample_v81skel.so $args; echo EXIT=\$?" > "$log" 2>&1
  local rc; rc=$(grep -oE 'EXIT=[0-9]+' "$log" | tail -1 | cut -d= -f2)
  if [ "$rc" = 0 ] && grep -q "mismatches=0, memcmp=0" "$log" && grep -q "corrupted=0" "$log" \
       && grep -q "executes=16 (expected 16)" "$log" && grep -q "^PASS:" "$log"; then
    echo "  PASS  $label"
  else echo "  FAIL  $label (rc=$rc) -- see $log"; FAILS=$((FAILS+1)); tail -6 "$log" | sed 's/^/     /'; fi
}

parity() {
  msg "fail-closed tq4 parity matrix (evidence -> $EV)"
  echo "DECODE M=1 (layer1/pos5), all categories:"
  for c in random zero impulse outlier boundary; do
    check_run "decode $c" "--model libqnn_tq4_decode.so --rows 1 --layer 1 --position 5 --category $c"; done
  echo "DECODE M=1 edges:"
  check_run "decode random L0P0"  "--model libqnn_tq4_decode.so --rows 1 --layer 0 --position 0 --category random"
  check_run "decode random L1P63" "--model libqnn_tq4_decode.so --rows 1 --layer 1 --position 63 --category random"
  echo "PREFILL M=16:"
  for c in random boundary outlier; do
    check_run "prefill $c P0" "--model libqnn_tq4_prefill.so --rows 16 --layer 1 --position 0 --category $c"; done
  check_run "prefill random P48" "--model libqnn_tq4_prefill.so --rows 16 --layer 0 --position 48 --category random"

  echo "NaN/Inf fail-closed:"
  local nlog="$EV/nan_test.log"
  "$ADB" -s "$SER" shell "cd $RD && $ENVSTR && ./tq_htp_kv_append_tq4_probe \
    --arm-pkg $RD/libOpPkgExample_arm.so --htp-pkg libOpPkgExample_v81skel.so \
    --model libqnn_tq4_decode.so --rows 1 --layer 1 --position 5 --category random --nan-test; echo EXIT=\$?" > "$nlog" 2>&1
  if grep -q "EXIT=0" "$nlog" && grep -q "PASS: non-finite rejected by BOTH" "$nlog"; then
    echo "  PASS  NaN/Inf rejected by CPU+HTP, commit not reached"
  else echo "  FAIL  NaN/Inf -- see $nlog"; FAILS=$((FAILS+1)); fi

  echo "Positive/negative control + kernel match (qnn-net-run, all 4 inputs):"
  "$ADB" -s "$SER" logcat -c 2>/dev/null || true
  "$ADB" -s "$SER" shell "cd $RD && $ENVSTR && rm -rf o1 && ./qnn-net-run --backend libQnnHtp.so \
    --model libqnn_tq4_decode.so --input_list tq4_input_list.txt \
    --op_packages $RD/libOpPkgExample_arm.so:exampleInterfaceProvider:CPU,libOpPkgExample_v81skel.so:exampleInterfaceProvider:HTP \
    --output_dir o1 --log_level info >r1.log 2>&1; echo EXIT=\$?; \
    (ls o1/Result_0 >/dev/null 2>&1 && echo HAS_OUTPUT || echo NO_OUTPUT)" > "$EV/netrun_positive.log" 2>&1
  "$ADB" -s "$SER" logcat -d 2>/dev/null | grep -iE "Matched kernel.*tqKvAppendTq4|tq4_graph execution finished with result 0" > "$EV/kernel_match.logcat.txt" || true
  if grep -q "EXIT=0" "$EV/netrun_positive.log" && grep -q "HAS_OUTPUT" "$EV/netrun_positive.log" \
       && grep -q "Matched kernel.*tqKvAppendTq4" "$EV/kernel_match.logcat.txt"; then
    echo "  PASS  positive: EXIT=0 + output + TqKvAppendTq4 kernel matched on V81 HTP"
  else echo "  FAIL  positive (need EXIT=0 + output + kernel-match; see $EV/netrun_positive.log)"; FAILS=$((FAILS+1)); tail -3 "$EV/netrun_positive.log" | sed 's/^/     /'; fi
  "$ADB" -s "$SER" shell "cd $RD && $ENVSTR && rm -rf o2 && ./qnn-net-run --backend libQnnHtp.so \
    --model libqnn_tq4_decode.so --input_list tq4_input_list.txt \
    --op_packages $RD/libOpPkgExample_arm.so:exampleInterfaceProvider:CPU \
    --output_dir o2 --log_level info >r2.log 2>&1; echo EXIT=\$?; \
    (ls o2/Result_0 >/dev/null 2>&1 && echo HAS_OUTPUT || echo NO_OUTPUT)" > "$EV/netrun_negative.log" 2>&1
  if grep -q "EXIT=17" "$EV/netrun_negative.log" && grep -q "NO_OUTPUT" "$EV/netrun_negative.log"; then
    echo "  PASS  negative: no V81 HTP package -> Graph Execution failure, no output"
  else echo "  FAIL  negative control"; FAILS=$((FAILS+1)); fi

  echo ""
  if [ "$FAILS" = 0 ]; then echo "3C PARITY: ALL CHECKS PASSED"; else echo "3C PARITY: $FAILS CHECK(S) FAILED"; return 1; fi
}

case "${1:-all}" in
  oppkg) build_oppkg ;; lib) build_lib ;; models) build_models ;; harness) build_harness ;;
  deploy) deploy ;; parity) parity ;;
  all) build_oppkg; build_lib; build_models; build_harness; deploy; parity ;;
  *) echo "usage: $0 {all|oppkg|lib|models|harness|deploy|parity}"; exit 2 ;;
esac
