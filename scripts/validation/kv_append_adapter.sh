#!/usr/bin/env bash
# =============================================================================
# Phase-3D-A: build, deploy and verify the PRODUCTION HTP KV-append adapter
#   device/tq_kv_append_htp.cpp  ->  extern "C" tq_kv_append_htp(...)
# on a real S26 (SM8850 / Hexagon V81), from a clean clone.
#
# What it builds (nothing is taken from another stage):
#   1. op-package   : QAIRT QHPI example package + device/tq_kv_append_fp16_op.cpp
#                     + device/tq_kv_append_tq4_op.cpp, Interface.cpp patched to
#                     register examples.OpPackage::TqKvAppendFp16 and ::TqKvAppendTq4.
#   2. models       : fp16 decode/prefill (device/tq_htp_kv_append_model.cpp) and
#                     tq4 decode/prefill (device/tq_htp_kv_append_tq4_model.cpp).
#   3. reference lib: device/runtime/turboquant_full_model.cpp with
#      -DTQ_KV_APPEND_NO_MAIN
#                     -DTQ_KV_APPEND_TEST_SUPPORT -> the REAL tq_kv_append_cpu,
#                     the shared validator tq_kv_append_validate, and the
#                     production MappedKvCache/MappedFp16KvCache factories.
#   4. adapter+probes: one production adapter/probe with no fault hook and one
#                      verification-only adapter/probe with the guarded hook
#                      (all compiled -Wall -Wextra -Wconversion -Werror).
#
# Verification is fail-closed: every device run's exit code is checked AND the
# required evidence strings are asserted. A kernel match alone never passes.
#   positive : rc=0, whole-allocation parity mismatches=0, counters
#              (calls=1, executes=kv_heads*2, kv_output_staging=0)
#   negative : rc!=0, KV allocation byte-identical to the pre-call snapshot
#              (payload + TQ4 norm metadata + header + sequence metadata),
#              delta_calls=0, delta_execs=0  -- i.e. no partial write, no
#              metadata commit, no execute, no CPU fallback.
#   mid-fault: after exactly 8 real HTP executes, only target uncommitted slots
#              changed; sequence metadata and all other bytes stayed intact;
#              retry on the same session is byte-identical to the CPU result.
# All logs are preserved under $STAGE/evidence.
# =============================================================================
set -euo pipefail
Q="${QNN_SDK_ROOT:-/home/hjw/qairt/2.48.0.260626}"
SDK="${HEXAGON_SDK_ROOT:-/home/hjw/Hexagon_SDK/6.6.0.0}"
NDK="${ANDROID_NDK_ROOT:-/home/hjw/android-ndk-r26c}"
ADB="${ADB:-/mnt/c/adb/adb.exe}"; SER="${ANDROID_SERIAL:-R5KYB0654BW}"
TOOLS_VER="${HEXAGON_TOOLS_VERSION:-19.0.07}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STG="${STAGE:-/mnt/d/TurboQuant-QNN/stages/phase3-htp-kv-append/full-model}"
WSTG="${WSTAGE:-D:/TurboQuant-QNN/stages/phase3-htp-kv-append/full-model}"
RD="${REMOTE_DIR:-/data/local/tmp/turboquant-phase3-htp-kv-append/full-model}"
NDK_CXX="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++"
EV="$STG/evidence"; mkdir -p "$STG/push" "$EV"
STRICT=(-std=c++17 -O2 -Wall -Wextra -Wconversion -Werror)
msg() { printf '\n=== %s ===\n' "$*"; }
ENVSTR="export LD_LIBRARY_PATH=$RD:/vendor/dsp/cdsp:/vendor/lib64; \
export ADSP_LIBRARY_PATH=$RD:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"

build_oppkg() {
  msg "build op-package (TqKvAppendFp16 + TqKvAppendTq4)"
  local BD="$STG/oppkg_build"; rm -rf "$BD"; mkdir -p "$BD"
  cp "$Q/examples/QNN/OpPackage/HTP/QHPI"/*.cpp "$Q/examples/QNN/OpPackage/HTP/QHPI"/*.h "$BD/"
  cp "$Q/examples/QNN/OpPackage/HTP/Makefile" "$BD/"
  cp "$REPO/device/tq_kv_append_fp16_op.cpp" "$REPO/device/tq_kv_append_tq4_op.cpp" "$BD/"
  python3 - "$BD/ExampleOpPackageInterface.cpp" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace('static constexpr auto sg_opNameSoftmaxCrouton = "Softmax_Crouton";',
  'static constexpr auto sg_opNameSoftmaxCrouton = "Softmax_Crouton";\n'
  'static constexpr auto sg_opNameTqKvAppendFp16 = "TqKvAppendFp16";\n'
  'static constexpr auto sg_opNameTqKvAppendTq4 = "TqKvAppendTq4";')
s = s.replace('static std::array<const char *, 4> sg_opNames{\n    {sg_opNameRelu, sg_opNameMaxPool2d, sg_opNameSoftmax,\n     sg_opNameSoftmaxCrouton}};',
  'static std::array<const char *, 6> sg_opNames{\n    {sg_opNameRelu, sg_opNameMaxPool2d, sg_opNameSoftmax,\n     sg_opNameSoftmaxCrouton, sg_opNameTqKvAppendFp16, sg_opNameTqKvAppendTq4}};')
s = s.replace('  } else {\n    return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;\n  }\n\n  return QNN_SUCCESS;\n}',
  '  } else if (std::string(opConfig.v1.typeName) == sg_opNameTqKvAppendFp16) {\n'
  '    if (opConfig.v1.numOfParams > 0 || opConfig.v1.numOfInputs != 1 ||\n        opConfig.v1.numOfOutputs != 1)\n      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;\n'
  '  } else if (std::string(opConfig.v1.typeName) == sg_opNameTqKvAppendTq4) {\n'
  '    if (opConfig.v1.numOfParams > 0 || opConfig.v1.numOfInputs != 4 ||\n        opConfig.v1.numOfOutputs != 2)\n      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;\n'
  '  } else {\n    return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;\n  }\n\n  return QNN_SUCCESS;\n}')
s = s.replace('extern void register_softmax_ops();',
  'extern void register_softmax_ops();\nextern void register_tq_kv_append_fp16_ops();\nextern void register_tq_kv_append_tq4_ops();')
s = s.replace('  register_softmax_ops();\n  return THIS_PKG_NAME_STR;',
  '  register_softmax_ops();\n  register_tq_kv_append_fp16_ops();\n  register_tq_kv_append_tq4_ops();\n  return THIS_PKG_NAME_STR;')
assert s.count('TqKvAppendFp16') == 4 and s.count('TqKvAppendTq4') == 4, "interface patch failed"
open(p, 'w').write(s); print("Interface.cpp patched (fp16 + tq4)")
PY
  # shellcheck disable=SC1091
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

build_models() {
  msg "build fp16 + tq4 decode/prefill append models"
  sed 's/#define TQ_MODEL_ROWS 1/#define TQ_MODEL_ROWS 1/'  "$REPO/device/tq_htp_kv_append_model.cpp"     > "$STG/m_fp16_decode.cpp"
  sed 's/#define TQ_MODEL_ROWS 1/#define TQ_MODEL_ROWS 16/' "$REPO/device/tq_htp_kv_append_model.cpp"     > "$STG/m_fp16_prefill.cpp"
  sed 's/#define TQ_MODEL_ROWS 1/#define TQ_MODEL_ROWS 1/'  "$REPO/device/tq_htp_kv_append_tq4_model.cpp" > "$STG/m_tq4_decode.cpp"
  sed 's/#define TQ_MODEL_ROWS 1/#define TQ_MODEL_ROWS 16/' "$REPO/device/tq_htp_kv_append_tq4_model.cpp" > "$STG/m_tq4_prefill.cpp"
  local names=(tqkv_decode tqkv_prefill tq4_decode tq4_prefill)
  local srcs=(m_fp16_decode m_fp16_prefill m_tq4_decode m_tq4_prefill)
  for i in 0 1 2 3; do
    ( cd "$STG" && QNN_SDK_ROOT="$Q" PATH="$Q/bin/x86_64-linux-clang:$PATH" \
      LD_LIBRARY_PATH="$Q/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}" \
      PYTHONPATH="$Q/lib/python:${PYTHONPATH:-}" \
      "$Q/bin/x86_64-linux-clang/qnn-model-lib-generator" -c "${srcs[$i]}.cpp" \
        -t aarch64-android -l "qnn_${names[$i]}" -o "libs_${names[$i]}" >/dev/null )
    cp "$STG/libs_${names[$i]}/aarch64-android/libqnn_${names[$i]}.so" "$STG/push/"
  done
}

build_native() {
  msg "build reference lib + production/fault adapters and probes (strict warnings)"
  # reference lib: -Werror is not used here only because compiling out main()
  # leaves the CLI helpers unused; the deployed build is checked separately.
  "$NDK_CXX" -std=c++17 -O2 -Wall -Wextra -Wconversion \
    -DTQ_KV_APPEND_NO_MAIN -DTQ_KV_APPEND_TEST_SUPPORT \
    -I "$Q/include/QNN" -c "$REPO/device/runtime/turboquant_full_model.cpp" \
    -o "$STG/runtime_reference.o"
  "$NDK_CXX" "${STRICT[@]}" -I "$Q/include/QNN" -I "$REPO/device" \
    -c "$REPO/device/tq_kv_append_htp.cpp" -o "$STG/tq_kv_append_htp_prod.o"
  "$NDK_CXX" "${STRICT[@]}" -DTQ_KV_APPEND_FAULT_INJECTION \
    -I "$Q/include/QNN" -I "$REPO/device" \
    -c "$REPO/device/tq_kv_append_htp.cpp" -o "$STG/tq_kv_append_htp_fault.o"
  "$NDK_CXX" "${STRICT[@]}" -static-libstdc++ -I "$Q/include/QNN" -I "$REPO/device" \
    "$REPO/device/tq_kv_append_htp_probe.cpp" "$STG/tq_kv_append_htp_prod.o" "$STG/runtime_reference.o" \
    -ldl -o "$STG/push/tq_kv_append_htp_probe"
  "$NDK_CXX" "${STRICT[@]}" -static-libstdc++ -I "$Q/include/QNN" -I "$REPO/device" \
    "$REPO/device/tq_kv_append_htp_probe.cpp" "$STG/tq_kv_append_htp_fault.o" "$STG/runtime_reference.o" \
    -ldl -o "$STG/push/tq_kv_append_htp_fault_probe"
  if strings "$STG/push/tq_kv_append_htp_probe" \
      | grep "TQ_KV_APPEND_FAULT_HOOK_ACTIVE" >/dev/null; then
    echo "FAIL: production adapter probe contains the verification-only hook"
    return 1
  fi
  if ! strings "$STG/push/tq_kv_append_htp_fault_probe" \
      | grep "TQ_KV_APPEND_FAULT_HOOK_ACTIVE" >/dev/null; then
    echo "FAIL: fault probe was built without the fault-injection hook"
    return 1
  fi
}

build_production_check() {
  msg "production runner build must stay -Werror -Wconversion clean"
  "$NDK_CXX" -std=c++17 -O3 -Wall -Wextra -Werror -Wconversion -static-libstdc++ \
    -DTQ_WITH_HTP_APPEND -I "$Q/include/QNN" \
    "$REPO/device/runtime/turboquant_full_model.cpp" "$REPO/device/tq_kv_append_htp.cpp" \
    -ldl -o "$STG/turboquant_full_model"
  if strings "$STG/turboquant_full_model" \
      | grep "TQ_KV_APPEND_FAULT_HOOK_ACTIVE" >/dev/null; then
    echo "FAIL: production runner contains the verification-only fault hook"
    return 1
  fi
  echo "production runner built: $(stat -c%s "$STG/turboquant_full_model") bytes"
}

deploy() {
  msg "deploy to $RD"
  for f in lib/aarch64-android/libQnnHtp.so lib/aarch64-android/libQnnHtpV81Stub.so \
           lib/aarch64-android/libQnnHtpPrepare.so lib/aarch64-android/libQnnSystem.so \
           lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so; do cp "$Q/$f" "$STG/push/"; done
  "$ADB" -s "$SER" shell "mkdir -p $RD" >/dev/null
  "$ADB" -s "$SER" push "$WSTG/push/." "$RD/" >/dev/null
  "$ADB" -s "$SER" shell "chmod 755 $RD/tq_kv_append_htp_probe $RD/tq_kv_append_htp_fault_probe" >/dev/null
  # every runtime dependency must be present: a truncated push is a silent killer
  local missing
  missing=$("$ADB" -s "$SER" shell "cd $RD && for f in libQnnHtp.so libQnnHtpV81Stub.so \
    libQnnHtpPrepare.so libQnnSystem.so libQnnHtpV81Skel.so libOpPkgExample_arm.so \
    libOpPkgExample_v81skel.so libqnn_tqkv_decode.so libqnn_tqkv_prefill.so \
    libqnn_tq4_decode.so libqnn_tq4_prefill.so tq_kv_append_htp_probe \
    tq_kv_append_htp_fault_probe; do \
    [ -f \$f ] || echo \$f; done" | tr -d '\r')
  if [ -n "$missing" ]; then echo "FAIL deploy: missing on device: $missing"; return 1; fi
  echo "all runtime artifacts present on device"
}

FAILS=0
probe_args() {   # common probe args
  echo "--arm $RD/libOpPkgExample_arm.so --v81 libOpPkgExample_v81skel.so \
--f16d libqnn_tqkv_decode.so --f16p libqnn_tqkv_prefill.so \
--t4d libqnn_tq4_decode.so --t4p libqnn_tq4_prefill.so"
}

check_positive() {   # $1=label $2=extra args
  local label="$1"; local extra="$2"; local log="$EV/pos_${label// /_}.log"
  "$ADB" -s "$SER" shell "cd $RD && $ENVSTR && timeout 120 ./tq_kv_append_htp_probe \
    $(probe_args) --case parity $extra; echo EXIT=\$?" > "$log" 2>&1
  local rc; rc=$(grep -oE 'EXIT=[0-9]+' "$log" | tail -1 | cut -d= -f2)
  if [ "${rc:-1}" = 0 ] && grep -q "PARITY mismatches=0" "$log" \
       && grep -q "kv_output_staging=0" "$log" && grep -q "^PASS:" "$log"; then
    echo "  PASS  $label"
  else
    echo "  FAIL  $label (rc=${rc:-?}) -- $log"; FAILS=$((FAILS+1)); tail -4 "$log" | sed 's/^/     /'
  fi
}

check_negative() {   # $1=case $2=kv-mode [$3=extra args]
  local case_name="$1"; local mode="$2"; local extra="${3:-}"
  local log="$EV/neg_${case_name}_${mode}.log"
  "$ADB" -s "$SER" shell "cd $RD && $ENVSTR && timeout 120 ./tq_kv_append_htp_probe \
    $(probe_args) --kv-mode $mode --case $case_name $extra; echo EXIT=\$?" > "$log" 2>&1
  local rc; rc=$(grep -oE 'EXIT=[0-9]+' "$log" | tail -1 | cut -d= -f2)
  if [ "${rc:-1}" = 0 ] && grep -q "buffer_changed=0" "$log" \
       && grep -q "delta_calls=0 delta_execs=0" "$log" && grep -q "^PASS:" "$log"; then
    echo "  PASS  $case_name ($mode)"
  else
    echo "  FAIL  $case_name ($mode) (rc=${rc:-?}) -- $log"; FAILS=$((FAILS+1)); tail -4 "$log" | sed 's/^/     /'
  fi
}

check_mid_execute_retry() {   # $1=kv-mode
  local mode="$1"; local log="$EV/fault_mid-execute-retry_${mode}.log"
  "$ADB" -s "$SER" shell "cd $RD && $ENVSTR && timeout 120 ./tq_kv_append_htp_fault_probe \
    $(probe_args) --kv-mode $mode --case mid-execute-retry \
    --rows 1 --layer 1 --position 5 --category random; echo EXIT=\$?" > "$log" 2>&1
  local rc; rc=$(grep -oE 'EXIT=[0-9]+' "$log" | tail -1 | cut -d= -f2)
  if [ "${rc:-1}" = 0 ] \
       && grep -q "MID_EXECUTE mode=$mode fail_after=8 .*executes_before_failure=8 .*payload_touched=1 .*outside_target_touched=0 .*committed_metadata_touched=0" "$log" \
       && grep -q "RETRY rc=0 PARITY mismatches=0" "$log" \
       && grep -q "^PASS: failure changed only target uncommitted slots" "$log"; then
    echo "  PASS  mid-execute retry ($mode)"
  else
    echo "  FAIL  mid-execute retry ($mode) (rc=${rc:-?}) -- $log"
    FAILS=$((FAILS+1)); tail -6 "$log" | sed 's/^/     /'
  fi
}

verify() {
  msg "adapter verification (evidence -> $EV)"
  echo "POSITIVE (whole-allocation parity vs real tq_kv_append_cpu):"
  for mode in fp16 tq4; do
    for cat in random zero impulse; do
      check_positive "$mode decode $cat" "--kv-mode $mode --rows 1 --layer 1 --position 5 --category $cat"
    done
    check_positive "$mode decode L0P0"   "--kv-mode $mode --rows 1 --layer 0 --position 0 --category random"
    check_positive "$mode decode L1P63"  "--kv-mode $mode --rows 1 --layer 1 --position 63 --category random"
    check_positive "$mode prefill P0"    "--kv-mode $mode --rows 16 --layer 1 --position 0 --category random"
    check_positive "$mode prefill P48"   "--kv-mode $mode --rows 16 --layer 0 --position 48 --category random"
  done
  check_positive "tq4 repeat-config" "--kv-mode tq4 --rows 1 --layer 1 --position 5 --category random"

  echo "NEGATIVE (fail-closed: non-OK + untouched allocation + no execute):"
  for c in nan bad-descriptor bad-struct-version bad-element-count bad-collect-perf \
           bad-position null-metrics not-rpcmem missing-package missing-model; do
    check_negative "$c" fp16
  done
  # capacity overflow: committed=63, rows=16 -> 63+16 > max_tokens(64)
  check_negative "overflow-rows" fp16 "--rows 16 --position 63"
  check_negative "overflow-rows" tq4  "--rows 16 --position 63"
  for c in nan bad-transform-null bad-transform-count bad-codebook-unsorted \
           bad-codebook-nonfinite bad-descriptor bad-position not-rpcmem missing-model; do
    check_negative "$c" tq4
  done

  echo "MID-EXECUTE FAILURE + SAME-SESSION RETRY:"
  check_mid_execute_retry fp16
  check_mid_execute_retry tq4

  echo ""
  if [ "$FAILS" = 0 ]; then
    echo "3D-A ADAPTER: ALL CHECKS PASSED (15 positive + 21 pre-execute negative + 2 mid-execute retry)"
  else
    echo "3D-A ADAPTER: $FAILS CHECK(S) FAILED"; return 1; fi
}

# rows=128 append models for the chunk128 full-model integration: the same
# model sources with TQ_MODEL_ROWS 128, emitted under the CANONICAL prefill
# names the runner expects inside its kv_append stage directory.
build_models_r128() {
  msg "build fp16 + tq4 rows=128 append models (full-model chunk128)"
  local OUT="$STG/full_model_kv_append"; mkdir -p "$OUT"
  sed 's/#define TQ_MODEL_ROWS 1/#define TQ_MODEL_ROWS 128/' "$REPO/device/tq_htp_kv_append_model.cpp"     > "$STG/m_fp16_r128.cpp"
  sed 's/#define TQ_MODEL_ROWS 1/#define TQ_MODEL_ROWS 128/' "$REPO/device/tq_htp_kv_append_tq4_model.cpp" > "$STG/m_tq4_r128.cpp"
  local names=(tqkv_r128 tq4_r128)
  local srcs=(m_fp16_r128 m_tq4_r128)
  for i in 0 1; do
    ( cd "$STG" && QNN_SDK_ROOT="$Q" PATH="$Q/bin/x86_64-linux-clang:$PATH" \
      LD_LIBRARY_PATH="$Q/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}" \
      PYTHONPATH="$Q/lib/python:${PYTHONPATH:-}" \
      "$Q/bin/x86_64-linux-clang/qnn-model-lib-generator" -c "${srcs[$i]}.cpp" \
        -t aarch64-android -l "qnn_${names[$i]}" -o "libs_${names[$i]}" >/dev/null )
  done
  # canonical names for the runner's --kv-append-adapter-dir contract:
  # decode = rows 1 (reused from 3D-A), prefill = the deployment's chunk rows.
  cp "$STG/libs_tqkv_r128/aarch64-android/libqnn_tqkv_r128.so" "$OUT/libqnn_tqkv_prefill_r128.so"
  cp "$STG/libs_tq4_r128/aarch64-android/libqnn_tq4_r128.so"   "$OUT/libqnn_tq4_prefill_r128.so"
  # r16 prefill (default prefill+decode profile) comes from the 3D-A build
  cp "$STG/push/libqnn_tqkv_prefill.so" "$OUT/libqnn_tqkv_prefill_r16.so"
  cp "$STG/push/libqnn_tq4_prefill.so"  "$OUT/libqnn_tq4_prefill_r16.so"
  cp "$STG/push/libqnn_tqkv_decode.so" "$OUT/libqnn_tqkv_decode.so"
  cp "$STG/push/libqnn_tq4_decode.so"  "$OUT/libqnn_tq4_decode.so"
  cp "$STG/push/libOpPkgExample_arm.so"      "$OUT/libOpPkgExample_arm.so"
  cp "$STG/push/libOpPkgExample_v81skel.so"  "$OUT/libOpPkgExample_v81skel.so"
  echo "full-model adapter dir ready: $OUT"
  ls -la "$OUT"
}

case "${1:-all}" in
  oppkg) build_oppkg ;;
  models) build_models ;;
  models128) build_models_r128 ;;
  native) build_native ;;
  prodcheck) build_production_check ;;
  deploy) deploy ;;
  verify) verify ;;
  all) build_oppkg; build_models; build_models_r128; build_native; build_production_check; deploy; verify ;;
  *) echo "usage: $0 {all|oppkg|models|models128|native|prodcheck|deploy|verify}"; exit 2 ;;
esac
