"""Native diagnostic logging is opt-in, complete, and exception-safe."""
from pathlib import Path
import os
import shutil
import subprocess

import pytest

from turboquant_qnn.runtime.qnn_env import QnnEnv

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "device/tq_kv_append_htp.cpp"

HARNESS = r'''
#include <dlfcn.h>
#include "QnnInterface.h"
void* logger_test_dlopen(const char*, int);
void* logger_test_dlsym(void*, const char*);
int logger_test_dlclose(void*);
#define dlopen logger_test_dlopen
#define dlsym logger_test_dlsym
#define dlclose logger_test_dlclose
#include "tq_kv_append_htp.cpp"
#undef dlopen
#undef dlsym
#undef dlclose
#include <iostream>
#include <thread>
#include <array>

std::string freed;
Qnn_ErrorHandle_t free_context(Qnn_ContextHandle_t, Qnn_ProfileHandle_t) {
  freed += "context "; return QNN_SUCCESS;
}
Qnn_ErrorHandle_t free_device(Qnn_DeviceHandle_t) {
  freed += "device "; return QNN_SUCCESS;
}
Qnn_ErrorHandle_t free_backend(Qnn_BackendHandle_t) {
  freed += "backend "; return QNN_SUCCESS;
}
Qnn_ErrorHandle_t free_logger(Qnn_LogHandle_t) {
  freed += "logger "; return QNN_SUCCESS;
}

std::string init_case;
int handle_storage = 0;
QnnInterface_t mock_provider{};
QnnLog_Callback_t selected_callback = nullptr;
unsigned int backend_calls = 0;

template <typename Function> struct Success;
template <typename... Args> struct Success<Qnn_ErrorHandle_t (*)(Args...)> {
  static Qnn_ErrorHandle_t call(Args...) { return QNN_SUCCESS; }
};
Qnn_ErrorHandle_t create_logger(QnnLog_Callback_t callback, QnnLog_Level_t level,
                               Qnn_LogHandle_t* logger) {
  if (level != QNN_LOG_LEVEL_ERROR) return QNN_COMMON_ERROR_GENERAL;
  selected_callback = callback;
  *logger = init_case == "init-null-log" ? nullptr : &handle_storage;
  return init_case == "init-failed-log" ? QNN_COMMON_ERROR_GENERAL : QNN_SUCCESS;
}
Qnn_ErrorHandle_t create_backend(Qnn_LogHandle_t logger, const QnnBackend_Config_t**,
                                Qnn_BackendHandle_t* backend) {
  ++backend_calls;
  if (logger != &handle_storage || init_case == "init-backend-fail")
    return QNN_COMMON_ERROR_GENERAL;
  *backend = &handle_storage;
  return QNN_SUCCESS;
}
Qnn_ErrorHandle_t create_device(Qnn_LogHandle_t, const QnnDevice_Config_t**,
                               Qnn_DeviceHandle_t* device) {
  *device = &handle_storage; return QNN_SUCCESS;
}
Qnn_ErrorHandle_t create_context(Qnn_BackendHandle_t, Qnn_DeviceHandle_t,
                                const QnnContext_Config_t**, Qnn_ContextHandle_t* context) {
  *context = &handle_storage; return QNN_SUCCESS;
}
Qnn_ErrorHandle_t get_providers(const QnnInterface_t*** providers, uint32_t* count) {
  static const QnnInterface_t* table[] = {&mock_provider};
  *providers = table; *count = 1; return QNN_SUCCESS;
}
void* logger_test_dlopen(const char*, int) { return &handle_storage; }
void* logger_test_dlsym(void*, const char* name) {
  return std::strcmp(name, "QnnInterface_getProviders") == 0
      ? reinterpret_cast<void*>(get_providers) : nullptr;
}
int logger_test_dlclose(void*) { freed += "dlclose "; return 0; }

void setup_provider() {
  auto& q = mock_provider.QNN_INTERFACE_VER_NAME;
  q.logCreate = init_case == "init-missing-create" ? nullptr : create_logger;
  q.logFree = init_case == "init-missing-free" ? nullptr : free_logger;
  q.backendCreate = create_backend;
  q.backendFree = free_backend;
  q.deviceCreate = create_device;
  q.deviceFree = free_device;
  q.contextCreate = create_context;
  q.contextFree = free_context;
  q.graphFinalize = Success<decltype(q.graphFinalize)>::call;
  q.graphExecute = Success<decltype(q.graphExecute)>::call;
  q.memRegister = Success<decltype(q.memRegister)>::call;
  q.memDeRegister = Success<decltype(q.memDeRegister)>::call;
  q.backendRegisterOpPackage = Success<decltype(q.backendRegisterOpPackage)>::call;
}

void emit(const char* format, ...) {
  va_list arguments;
  va_start(arguments, format);
  kernel_diagnostic_log_callback(format, QNN_LOG_LEVEL_ERROR, 42, arguments);
  va_end(arguments);
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string mode(argv[1]);
  if (mode == "environment") {
    bool requested = false;
    std::string why;
    if (!kernel_diagnostic_logging_requested(&requested, &why)) {
      std::cerr << why << '\n';
      return 1;
    }
    std::cout << (requested ? "enabled" : "disabled") << '\n';
    return 0;
  }
  if (mode == "callback") {
    const std::string payload(8192, 'x');
    std::array<std::thread, 8> workers;
    for (size_t thread = 0; thread < workers.size(); ++thread) {
      workers[thread] = std::thread([thread, &payload]() {
        for (unsigned int item = 0; item < 4; ++item) {
          emit("SDK_PREFIX TQ_KERNEL_DIAG_TEST thread=%zu item=%u value=%llu payload=%s END",
               thread, item, static_cast<unsigned long long>(UINT64_C(18446744073709551615)),
               payload.c_str());
        }
      });
    }
    for (auto& thread : workers) thread.join();
    emit(nullptr);
    return 0;
  }
  if (mode == "lifecycle" || mode == "borrowed-lifecycle" || mode == "partial-lifecycle") {
    int marker = 0;
    {
      Session session;
      session.q.contextFree = free_context;
      session.q.deviceFree = free_device;
      session.q.backendFree = free_backend;
      session.q.logFree = free_logger;
      session.log = &marker;
      if (mode != "partial-lifecycle") {
        session.ctx = &marker;
        session.device = &marker;
        session.backend = &marker;
      }
      if (mode == "borrowed-lifecycle") session.owns_backend = false;
    }
    std::cout << freed << '\n';
    return 0;
  }
  if (mode.rfind("init-", 0) == 0) {
    init_case = mode;
    setenv("TQ_KERNEL_DIAGNOSTIC_LOG", mode == "init-off" ? "0" : "1", 1);
    setenv("TQ_DECODER_LAYER_PROFILE", "detailed", 1);
    setup_provider();
    std::string why;
    bool result = false;
    {
      Session session;
      result = session.init(&why);
    }
    std::cout << "ok=" << result << " backend_calls=" << backend_calls
              << " callback=" << (selected_callback == kernel_diagnostic_log_callback ? "diagnostic"
                                  : selected_callback == qnnLogCb ? "noop" : "none")
              << " freed=" << freed << "why=" << why << '\n';
    return 0;
  }
  return 2;
}
'''


@pytest.fixture(scope="module")
def native_logger(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    try:
        include = QnnEnv.discover().sdk_root / "include/QNN"
    except FileNotFoundError as error:
        pytest.skip(str(error))
    directory = tmp_path_factory.mktemp("native-kernel-logger")
    harness = directory / "harness.cpp"
    harness.write_text(HARNESS)
    binary = directory / "probe"
    built = subprocess.run([
        compiler, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-Wconversion",
        "-ffunction-sections", "-fdata-sections", "-I", str(include),
        "-I", str(ROOT / "device"), str(harness), "-Wl,--gc-sections",
        "-ldl", "-pthread", "-o", str(binary),
    ], text=True, capture_output=True, timeout=120)
    assert built.returncode == 0, built.stdout + built.stderr
    return binary


@pytest.mark.parametrize("enabled,profile,expected", [
    (None, None, "disabled"), ("0", None, "disabled"),
    (None, "detailed", "disabled"), ("0", "detailed", "disabled"),
    ("1", "detailed", "enabled"),
    ("1", None, "requires"), ("1", "basic", "requires"),
    ("1", "DETAILED", "requires"), ("", "detailed", "must be"),
    ("true", "detailed", "must be"), ("2", "detailed", "must be"),
])
def test_native_logging_requires_explicit_detailed_diagnostic(native_logger, enabled, profile, expected):
    environment = os.environ.copy()
    for name, value in (("TQ_KERNEL_DIAGNOSTIC_LOG", enabled), ("TQ_DECODER_LAYER_PROFILE", profile)):
        environment.pop(name, None)
        if value is not None:
            environment[name] = value
    result = subprocess.run([str(native_logger), "environment"], env=environment,
                            capture_output=True, text=True, timeout=10)
    if expected in ("enabled", "disabled"):
        assert result.returncode == 0 and result.stdout == expected + "\n"
        assert result.stderr == ""
    else:
        assert result.returncode == 1 and expected in result.stderr
        assert result.stdout == ""


def test_callback_preserves_long_records_and_serializes_concurrent_calls(native_logger):
    result = subprocess.run([str(native_logger), "callback"], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0 and result.stdout == ""
    lines = result.stderr.splitlines()
    assert lines[-1] == "TQ_KERNEL_DIAG_CAPTURE_ERROR reason=null_format"
    expected = {
        f"SDK_PREFIX TQ_KERNEL_DIAG_TEST thread={thread} item={item} "
        f"value=18446744073709551615 payload={'x' * 8192} END"
        for thread in range(8) for item in range(4)
    }
    assert len(lines) == 33 and set(lines[:-1]) == expected


@pytest.mark.parametrize("case,expected", [
    ("lifecycle", "context device backend logger \n"),
    ("borrowed-lifecycle", "context \n"),
    ("partial-lifecycle", "logger \n"),
])
def test_real_append_session_frees_owned_logger_last(native_logger, case, expected):
    result = subprocess.run([str(native_logger), case], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0 and result.stdout == expected and result.stderr == ""


@pytest.mark.parametrize("case,expected", [
    ("init-on", "ok=1 backend_calls=1 callback=diagnostic freed=context device backend logger dlclose why=\n"),
    ("init-off", "ok=1 backend_calls=1 callback=noop freed=context device backend logger dlclose why=\n"),
    ("init-missing-create", "ok=0 backend_calls=0 callback=none freed=dlclose why=QNN kernel diagnostic logging APIs are unavailable\n"),
    ("init-missing-free", "ok=0 backend_calls=0 callback=none freed=dlclose why=QNN kernel diagnostic logging APIs are unavailable\n"),
])
def test_real_append_init_selects_only_requested_callback_and_checks_required_apis(native_logger, case, expected):
    result = subprocess.run([str(native_logger), case], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0 and result.stdout == expected and result.stderr == ""


@pytest.mark.parametrize("case,expected", [
    ("init-failed-log", "ok=0 backend_calls=0 callback=diagnostic freed=logger dlclose why=QNN kernel diagnostic logCreate failed rc="),
    ("init-null-log", "ok=0 backend_calls=0 callback=diagnostic freed=dlclose why=QNN kernel diagnostic logCreate failed rc=0"),
    ("init-backend-fail", "ok=0 backend_calls=1 callback=diagnostic freed=logger dlclose why=QnnBackend_create failed"),
])
def test_real_append_init_failure_stops_before_backend_or_cleans_partial_logger(native_logger, case, expected):
    result = subprocess.run([str(native_logger), case], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0 and result.stdout.startswith(expected) and result.stderr == ""


def test_logger_is_installed_on_append_backend_and_preserves_default_callback():
    source = SOURCE.read_text()
    constructor = source.split("  bool init(std::string* why) {", 1)[1].split("  bool reg(", 1)[0]
    assert constructor.index("kernel_diagnostic_logging_requested(") < constructor.index("dlopen(")
    assert "if (diagnostic_logging) {" in constructor
    assert "q.logCreate == nullptr || q.logFree == nullptr" in constructor
    assert "log_error != QNN_SUCCESS || log == nullptr" in constructor
    assert constructor.index("q.logCreate(") < constructor.index(".backendCreate(")
    assert "kernel_diagnostic_log_callback, QNN_LOG_LEVEL_ERROR, &log" in constructor
    assert "else if (q.logCreate != nullptr) {\n      q.logCreate(qnnLogCb, QNN_LOG_LEVEL_ERROR, &log);" in constructor
    assert "void qnnLogCb(const char*, QnnLog_Level_t, uint64_t, va_list) {}" in source
    assert ".backendCreate(log, nullptr, &backend)" in constructor
    assert "Qnn_LogHandle_t log = nullptr;" in source
    cleanup = source.split("  ~Session() {", 1)[1].split("  bool owns_backend", 1)[0]
    assert cleanup.index(".contextFree(") < cleanup.index(".deviceFree(")
    assert cleanup.index(".deviceFree(") < cleanup.index(".backendFree(") < cleanup.index(".logFree(")
    assert "if (log != nullptr && q.logFree != nullptr)" in cleanup
    assert "log = nullptr;" in cleanup
    # The unrelated projection runtime must not create an additional logger.
    full_model = (ROOT / "device/runtime/turboquant_full_model.cpp").read_text()
    assert "kernel_diagnostic_log" not in full_model
    assert ".backendCreate(nullptr, nullptr, &backend_)" in full_model
