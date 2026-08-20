#!/usr/bin/env bash
# =============================================================================
# Phase-3 3A reproduction: build + deploy + run the two HTP feasibility gates
# on a real S26 (SM8850 / Hexagon V81).
#
#   Gate 3A-execute : a custom QHPI op-package executes on the V81 HTP with
#                     byte-exact output; negative controls prove no non-HTP path.
#   Gate 3A-probe   : that HTP op writes into an app-owned rpcmem/ION allocation
#                     which the CPU reads back with zero staging copies.
#
# This script is deliberately explicit rather than clever: every device round
# trip and the exact op_packages/env are visible. Large .so artifacts stay under
# the D: stage; only sources + this script + the receipt live in git.
#
# Prereqs (override via env): QAIRT 2.48, Hexagon SDK 6.6.0.0 (tools 19.0.07),
# Android NDK r26c, an S26 over adb. See benchmarks/phase3_htp_feasibility_receipt.json.
# =============================================================================
set -euo pipefail

QNN="${QNN_SDK_ROOT:-/home/hjw/qairt/2.48.0.260626}"
SDK="${HEXAGON_SDK_ROOT:-/home/hjw/Hexagon_SDK/6.6.0.0}"
NDK="${ANDROID_NDK_ROOT:-/home/hjw/android-ndk-r26c}"
ADB="${ADB:-/mnt/c/adb/adb.exe}"
SER="${ANDROID_SERIAL:-R5KYB0654BW}"
TOOLS_VER="${HEXAGON_TOOLS_VERSION:-19.0.07}"

# Stage (host, WSL path) and its Windows twin for adb.exe push/pull.
STAGE="${STAGE:-/mnt/d/TurboQuant-QNN/stages/phase3-htp-kv-append}"
WSTAGE="${WSTAGE:-D:/TurboQuant-QNN/stages/phase3-htp-kv-append}"
RD="${REMOTE_DIR:-/data/local/tmp/turboquant-phase3-htp-kv-append/canary}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

NDK_CXX="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++"
HEX_NM="$SDK/tools/HEXAGON_Tools/$TOOLS_VER/Tools/bin/llvm-nm"

DEV_ENV="export LD_LIBRARY_PATH=$RD:/vendor/dsp/cdsp:/vendor/lib64; \
export ADSP_LIBRARY_PATH=$RD:/vendor/dsp/cdsp:/vendor/lib/rfsa/adsp:/system/lib/rfsa/adsp:/dsp"

msg() { printf '\n=== %s ===\n' "$*"; }

# ---------------------------------------------------------------------------
build_op_package() {
  msg "build QHPI op-package (V81 skel + ARM prepare)"
  local BD="$STAGE/canary/qhpi_build"
  rm -rf "$BD"; mkdir -p "$BD"
  cp "$QNN/examples/QNN/OpPackage/HTP/QHPI"/*.cpp "$QNN/examples/QNN/OpPackage/HTP/QHPI"/*.h "$BD/"
  cp "$QNN/examples/QNN/OpPackage/HTP/Makefile" "$BD/"
  # shellcheck disable=SC1090
  source "$SDK/setup_sdk_env.source" >/dev/null 2>&1 || true
  local OV="QNN_INCLUDE=$QNN/include/QNN \
HEXAGON_SDK_ROOT=$SDK HEXAGON_SDK_ROOT_V81=$SDK HEXAGON_SDK_ROOT_V79=$SDK \
HEXAGON_SDK_ROOT_V75=$SDK HEXAGON_SDK_ROOT_V68=$SDK HEXAGON_SDK_ROOT_V69=$SDK \
HEXAGON_SDK_ROOT_V73=$SDK HEXAGON_SDK_ROOT_V85=$SDK HEXAGON_SDK_ROOT_X86=$SDK \
HEXAGON_TOOLS_VERSION_V81=$TOOLS_VER HEXAGON_TOOLS_VERSION_X86=$TOOLS_VER"
  ( cd "$BD" && QNN_SDK_ROOT="$QNN" make htp_v81 $OV >/dev/null )
  ( cd "$BD" && QNN_SDK_ROOT="$QNN" make htp_aarch64 $OV ANDROID_NDK_ROOT="$NDK" >/dev/null )
  cp "$BD/build/hexagon-v81/libQnnHtpOpPackageExample.so"    "$STAGE/canary/run/push/libOpPkgExample_v81skel.so"
  cp "$BD/build/aarch64-android/libQnnHtpOpPackageExample.so" "$STAGE/canary/run/push/libOpPkgExample_arm.so"
  echo "V81 skel exports qhpi_init: $("$HEX_NM" "$BD/build/hexagon-v81/libQnnHtpOpPackageExample.so" | grep -c 'T qhpi_init')"
}

build_canary_model() {
  msg "build canary model.so (examples.OpPackage/Relu single node)"
  cp "$REPO/device/tq_htp_canary_model.cpp" "$STAGE/canary/model/canary_model.cpp"
  ( cd "$STAGE/canary/model" && \
    QNN_SDK_ROOT="$QNN" PATH="$QNN/bin/x86_64-linux-clang:$PATH" \
    LD_LIBRARY_PATH="$QNN/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}" \
    PYTHONPATH="$QNN/lib/python:${PYTHONPATH:-}" \
    "$QNN/bin/x86_64-linux-clang/qnn-model-lib-generator" \
      -c canary_model.cpp -t aarch64-android -l qnn_canary_model -o libs >/dev/null )
  cp "$STAGE/canary/model/libs/aarch64-android/libqnn_canary_model.so" "$STAGE/canary/run/push/"
}

build_probe() {
  msg "build tq_htp_shared_probe (aarch64-android)"
  "$NDK_CXX" -std=c++17 -O2 -Wall -Wextra -static-libstdc++ \
    -I "$QNN/include/QNN" -I "$QNN/share/QNN/converter/jni" \
    "$REPO/device/tq_htp_shared_probe.cpp" -ldl \
    -o "$STAGE/canary/run/push/tq_htp_shared_probe"
}

deploy() {
  msg "deploy runtime libs + artifacts to $RD"
  "$ADB" -s "$SER" shell "mkdir -p $RD" >/dev/null
  # QNN runtime (from QAIRT); the V81 skel comes from the unsigned/ dir.
  for f in lib/aarch64-android/libQnnHtp.so lib/aarch64-android/libQnnHtpV81Stub.so \
           lib/aarch64-android/libQnnHtpPrepare.so lib/aarch64-android/libQnnSystem.so \
           lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so bin/aarch64-android/qnn-net-run; do
    cp "$QNN/$f" "$STAGE/canary/run/push/"
  done
  # push everything staged (adb.exe needs the Windows path form)
  "$ADB" -s "$SER" push "$WSTAGE/canary/run/push/." "$RD/" >/dev/null
  "$ADB" -s "$SER" shell "chmod 755 $RD/qnn-net-run $RD/tq_htp_shared_probe" >/dev/null
}

gate_execute() {
  msg "GATE 3A-execute: custom op on V81 HTP (positive + 2 negative controls)"
  local OPKG="$RD/libOpPkgExample_arm.so:exampleInterfaceProvider:CPU,libOpPkgExample_v81skel.so:exampleInterfaceProvider:HTP"
  echo "[positive] expect EXIT=0 + output == relu(input):"
  "$ADB" -s "$SER" shell "cd $RD && $DEV_ENV && rm -rf out && \
    ./qnn-net-run --backend libQnnHtp.so --model libqnn_canary_model.so \
    --input_list input_list.txt --op_packages $OPKG --output_dir out --log_level info \
    >run_pos.log 2>&1; echo EXIT=\$?; tail -2 run_pos.log"
  echo "[negative-1] no op_packages -> expect compose validation failure (EXIT=14):"
  "$ADB" -s "$SER" shell "cd $RD && $DEV_ENV && rm -rf out_n1 && \
    ./qnn-net-run --backend libQnnHtp.so --model libqnn_canary_model.so \
    --input_list input_list.txt --output_dir out_n1 --log_level info \
    >run_n1.log 2>&1; echo EXIT=\$?; grep -m1 VALIDATION run_n1.log || true"
  echo "[negative-2] ARM :CPU only, no V81 :HTP -> expect Graph Execution failure (EXIT=17):"
  "$ADB" -s "$SER" shell "cd $RD && $DEV_ENV && rm -rf out_n2 && \
    ./qnn-net-run --backend libQnnHtp.so --model libqnn_canary_model.so \
    --input_list input_list.txt --op_packages $RD/libOpPkgExample_arm.so:exampleInterfaceProvider:CPU \
    --output_dir out_n2 --log_level info >run_n2.log 2>&1; echo EXIT=\$?"
}

gate_probe() {
  msg "GATE 3A-probe: shared-allocation HTP-write -> CPU-readback (expect passes=6/6, copies=0)"
  "$ADB" -s "$SER" shell "cd $RD && $DEV_ENV && \
    ./tq_htp_shared_probe --backend libQnnHtp.so --model libqnn_canary_model.so \
    --arm-pkg $RD/libOpPkgExample_arm.so --htp-pkg libOpPkgExample_v81skel.so; echo EXIT=\$?"
}

case "${1:-all}" in
  op)       build_op_package ;;
  model)    build_canary_model ;;
  probe)    build_probe ;;
  deploy)   deploy ;;
  execute)  gate_execute ;;
  gateprobe) gate_probe ;;
  all)
    build_op_package; build_canary_model; build_probe; deploy
    gate_execute; gate_probe ;;
  *) echo "usage: $0 {all|op|model|probe|deploy|execute|gateprobe}"; exit 2 ;;
esac
