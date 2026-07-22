# QAIRT (QNN) x86 toolchain environment.
#
# SOURCE this in every new shell (env changes do not persist across terminals):
#     source ~/git/TurboQuant-QNN/scripts/qnn_env.sh [qnn|project|none]
#
# Two workflows need two different virtualenvs, so pick one:
#
#   qnn      (default) activate ~/qnn-venv -- required for the manual runbook
#            (`qairt-converter`, `qairt-quantizer`). Its onnx 1.18 is what the
#            converter expects; newer onnx breaks it with
#            "module 'onnx' has no attribute 'version'".
#   project  activate the repository venv -- required for the model-level
#            scripts (phase2_qnn_check.py, phase2_benchmark.py, --from-model),
#            which need torch + transformers. DLC building still shells out to
#            ~/qnn-venv on its own, so this stays consistent.
#   none     only export the SDK variables, leave the current interpreter alone.
#
# Override the SDK by exporting QNN_SDK_ROOT before sourcing; otherwise the
# newest ~/qairt/<version> is used.

_qnn_mode="${1:-qnn}"

if [ -z "${QNN_SDK_ROOT:-}" ]; then
  # sort -V: plain sort would rank 2.9.x above 2.48.x and pick the older SDK.
  QNN_SDK_ROOT="$(ls -d "$HOME"/qairt/*/ 2>/dev/null | sort -V | tail -1)"
  QNN_SDK_ROOT="${QNN_SDK_ROOT%/}"
fi
export QNN_SDK_ROOT

if [ ! -d "$QNN_SDK_ROOT/bin/x86_64-linux-clang" ]; then
  echo "qnn_env: QAIRT not found at QNN_SDK_ROOT=$QNN_SDK_ROOT" >&2
  return 1 2>/dev/null || exit 1
fi

export PATH="$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH"
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}"
# SDK ships x86 binaries without the execute bit.
chmod -R u+x "$QNN_SDK_ROOT/bin/x86_64-linux-clang" 2>/dev/null

_qnn_repo="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." 2>/dev/null && pwd)"

# PYTHONPATH is set per mode rather than prepended to whatever was inherited:
# a leftover entry pointing at another virtualenv's site-packages can shadow
# qnn-venv's onnx 1.18 and break qairt-converter.
case "$_qnn_mode" in
  qnn)
    export PYTHONPATH="$QNN_SDK_ROOT/lib/python"
    [ -f "$HOME/qnn-venv/bin/activate" ] && . "$HOME/qnn-venv/bin/activate"
    ;;
  project)
    export PYTHONPATH="$_qnn_repo/src:$QNN_SDK_ROOT/lib/python"
    if [ -f "$_qnn_repo/venv/bin/activate" ]; then
      . "$_qnn_repo/venv/bin/activate"
    else
      echo "qnn_env: repository venv not found at $_qnn_repo/venv" >&2
    fi
    ;;
  none)
    export PYTHONPATH="$QNN_SDK_ROOT/lib/python:${PYTHONPATH:-}"
    ;;
  *)
    echo "qnn_env: unknown mode '$_qnn_mode' (use qnn|project|none)" >&2
    return 1 2>/dev/null || exit 1
    ;;
esac

echo "qnn_env ready: SDK=$QNN_SDK_ROOT  mode=$_qnn_mode  python=$(command -v python3)"
if [ "$_qnn_mode" = "qnn" ]; then
  python3 -c "import onnx" 2>/dev/null \
    || echo "qnn_env: warning - onnx missing; qairt-converter will fail" >&2
elif [ "$_qnn_mode" = "project" ]; then
  python3 -c "import transformers" 2>/dev/null \
    || echo "qnn_env: warning - transformers missing; model scripts will fail" >&2
fi
unset _qnn_mode _qnn_repo
