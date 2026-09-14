"""Diagnostic-only slice counters preserve real math and QHPI registrations."""
from pathlib import Path
import os
import shutil
import subprocess

import pytest

from test_tq4_raw_state import QHPI_SHIM, HARNESS

ROOT = Path(__file__).resolve().parents[1]

HOOKS = r"""
#include "tq_tq4_raw_kernels.h"
#include <atomic>
#include <cstdio>
static std::atomic<uint64_t> test_clock{1000};
extern "C" uint64_t tq_kernel_diagnostic_test_ticks() {
  return test_clock.fetch_add(1, std::memory_order_relaxed);
}
void tq_test_register(uint32_t count, QHPI_OpInfo_v1* ops, const char* package) {
  for (uint32_t i = 0; i < count; ++i) {
    const auto& op = ops[i];
    for (uint32_t j = 0; j < op.num_kernels; ++j) {
      const auto& k = op.kernels[j];
      std::printf("META %s %s %s resources=%d destructive=%d multithreaded=%d"
                  " variable=%d,%d inputs=%u outputs=%u sync=%u precompute=%u",
                  package, op.name, k.function_name, k.resources,
                  k.source_destructive, k.multithreaded, k.variable_inputs,
                  k.variable_outputs, k.min_inputs, k.min_outputs,
                  k.sync_block_size, k.precomputed_data_size);
      for (uint32_t n = 0; n < k.min_inputs; ++n) {
        const auto& s = k.input_signature[n];
        std::printf(" I=%d,%d,%d,%d", s.dtype, s.layout, s.storage, s.memloc);
      }
      for (uint32_t n = 0; n < k.min_outputs; ++n) {
        const auto& s = k.output_signature[n];
        std::printf(" O=%d,%d,%d,%d", s.dtype, s.layout, s.storage, s.memloc);
      }
      std::puts("");
    }
  }
}
void register_tq_decode_attention_ops();
void register_tq_encode_append_attention_state_ops();
uint64_t byte_hash(const void* pointer, size_t size) {
  auto p = static_cast<const uint8_t*>(pointer);
  uint64_t hash = UINT64_C(14695981039346656037);
  for (size_t i = 0; i < size; ++i) hash = (hash ^ p[i]) * UINT64_C(1099511628211);
  return hash;
}
"""


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    directory = tmp_path_factory.mktemp("kernel-diagnostic")
    headers = directory / "HTP/core"
    headers.mkdir(parents=True)
    shim = QHPI_SHIM.replace(
        "inline void qhpi_register_ops_v1(uint32_t, QHPI_OpInfo_v1*, const char*) {}",
        "void tq_test_register(uint32_t, QHPI_OpInfo_v1*, const char*);\n"
        "inline void qhpi_register_ops_v1(uint32_t n, QHPI_OpInfo_v1* op, const char* p) "
        "{ tq_test_register(n, op, p); }")
    assert shim != QHPI_SHIM
    (headers / "qhpi.h").write_text(shim)
    (headers / "intrinsics.h").write_text("#pragma once\n")
    (directory / "qhpi_example_utils.h").write_text('#include "HTP/core/qhpi.h"\n')
    sources = ["tq_kv_encode_append_allhead_op.cpp", "tq_decode_attention_fused_op.cpp",
               "tq_encode_append_attention_fused_op.cpp", "tq_encode_append_attention_state_op.cpp"]
    command = [compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-fno-fast-math",
               "-DTQ_EA_DDR_ONLY=1", "-DTQ_KERNEL_DIAGNOSTIC_HOST_TEST=1", "-DPREPARE_DISABLED",
               '-DTHIS_PKG_NAME_STR="test"', "-I", str(directory), "-I", str(ROOT / "device"),
               *(str(ROOT / "device" / source) for source in sources)]
    return directory, command


@pytest.mark.parametrize("rows", [1, 2, 16])
def test_side_channel_keeps_metadata_math_and_slice_schedule(build, rows):
    directory, command = build
    harness = HOOKS + HARNESS.replace(
        "rows=2, qh=16, kh=8, dim=128, cap=8",
        f"rows={rows}, qh=16, kh=8, dim=128, cap={rows * 4}")
    harness = harness.replace("int main() {", "int main() {\n"
        "register_tq_decode_attention_ops(); register_tq_encode_append_attention_state_ops();")
    ending = r'  std::cout<<"CHUNK_STATE_SCALAR_PARITY_PASS chunks=2 slices=1,2 alias=direct,detached negatives=10\n";'
    assert ending in harness
    harness = harness.replace(ending, ending + r'''
    std::printf("FINAL_BITS state=%llu context=%llu\n",
        static_cast<unsigned long long>(byte_hash(state.data(), state.size())),
        static_cast<unsigned long long>(byte_hash(context.data(), context.size()*sizeof(float))));
    std::printf("CLOCK_READS %llu\n", static_cast<unsigned long long>(test_clock.load()-1000));
''')
    path = directory / f"harness-r{rows}.cpp"
    path.write_text(harness)
    logs = []
    for enabled in (0, 1):
        binary = directory / f"kernel-r{rows}-diag{enabled}"
        compiled = subprocess.run(command + [f"-DTQ_KERNEL_DIAGNOSTIC={enabled}", str(path), "-o", str(binary)],
                                  capture_output=True, text=True)
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        completed = subprocess.run([str(binary)], capture_output=True, text=True)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert "CHUNK_STATE_SCALAR_PARITY_PASS" in completed.stdout
        logs.append(completed.stdout.splitlines())
    select = lambda lines, prefix: [line for line in lines if line.startswith(prefix)]
    assert select(logs[0], "META ") == select(logs[1], "META ")
    assert len(select(logs[0], "META ")) == 4
    assert select(logs[0], "FINAL_BITS ") == select(logs[1], "FINAL_BITS ")
    assert select(logs[0], "CLOCK_READS ") == ["CLOCK_READS 0"]
    assert not select(logs[0], "TQ_KERNEL_DIAG ")
    records = select(logs[1], "TQ_KERNEL_DIAG ")
    assert len(records) == 68  # 2 chunks * 2 alias modes * (1+2+6+8 slices)
    for line in records:
        record = dict(item.split("=", 1) for item in line.split()[1:])
        assert record.pop("target") == "host_test"
        assert record.pop("kind") == "chunk"
        record = {key: int(value) for key, value in record.items()}
        assert record["schema"] == 1 and record["status"] == 0
        assert record["rows"] == rows and record["sequence"] == rows + record["position"]
        assert 0 <= record["slice"] < record["slices"]
        assert record["start"] < record["enc0"] < record["enc1"] < record["att0"] < record["end"]
        owned_heads = len(range(record["slice"], 8, record["slices"]))
        visits = owned_heads * sum(record["position"] + min(base + 4, rows)
                                   for base in range(0, rows, 4))
        normalizations = owned_heads * rows * 2
        assert record["token_visits"] == visits
        assert record["normalizations"] == normalizations
        assert record["timer_reads"] == 5 + 10 * visits + 2 * normalizations
        for key in ("k", "qk", "softmax", "v", "pv"):
            assert record[key] == visits
        assert record["normalize"] == normalizations
        assert sum(record[key] for key in ("k", "qk", "softmax", "v", "pv", "normalize")) <= record["end"] - record["att0"]
        assert record["calibration_pairs"] == record["calibration_sum"] == 16
        assert record["calibration_min"] == 1 and record["hz"] == 19200000


def test_legacy_profile_abi_cannot_be_combined(build):
    directory, command = build
    result = subprocess.run(command + ["-DTQ_KERNEL_DIAGNOSTIC=1", "-DTQ_ATTN_PROFILE=1",
                                       "-fsyntax-only"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "side-channel diagnostics cannot use the legacy profile-output ABI" in result.stderr


@pytest.mark.parametrize("legacy_transport", [False, True])
def test_hexagon_emitter_uses_real_sdk_static_farf_macro_without_qnn_logger(build, legacy_transport):
    directory, command = build
    sdk = Path(os.environ.get("HEXAGON_SDK_ROOT", "/home/hjw/Hexagon_SDK/6.6.0.0"))
    if not (sdk / "incs/HAP_farf.h").is_file():
        pytest.skip("Hexagon SDK FARF headers unavailable")
    # Real FARF header/macro, mocked DSP clock and transport endpoint. This
    # Both real SDK macro routes are tested, including its legacy 256-byte
    # formatting buffer. This still does not prove real device log delivery.
    (directory / "HAP_perf.h").write_text(
        "#pragma once\n#include <stdint.h>\n"
        "inline uint64_t HAP_perf_get_qtimer_count() { static uint64_t n=0; return ++n; }\n")
    harness = directory / "farf-emitter.cpp"
    harness.write_text(r'''
#define __hexagon__ 1
#define TQ_KERNEL_DIAGNOSTIC 1
#include "tq_kernel_diagnostic.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#ifndef TEST_LEGACY_TRANSPORT
extern "C" void HAP_debug_v2(int level, const char*, int, const char* format, ...) {
  assert(level == HAP_LEVEL_HIGH); // FARF(ALWAYS) uses static HIGH transport.
  va_list arguments;
  va_start(arguments, format);
  std::vprintf(format, arguments);
  va_end(arguments);
}
extern "C" void HAP_debug(const char*, int, const char*, int) { std::abort(); }
#else
extern "C" void HAP_debug(const char* message, int level, const char*, int) {
  assert(level == HAP_LEVEL_HIGH);
  std::printf("%s", message);
}
#endif
int main() {
  TqKernelDiagnostic record{};
  record.start = UINT64_MAX;
  record.encode_start = record.encode_end = record.attention_start = record.end = UINT64_MAX;
  record.token_visits = record.normalizations = record.timer_reads = UINT64_MAX;
  for (auto& stage : record.stage) stage = UINT64_MAX;
  TqTq4RawGeometry geometry{UINT32_MAX, 16, 8, 128, UINT32_MAX, 0, -1};
  tq_kernel_diagnostic_emit(record, geometry, reinterpret_cast<void*>(UINTPTR_MAX),
                            UINT32_MAX, UINT32_MAX, UINT32_MAX);
}
''')
    binary = directory / f"farf-emitter-{int(legacy_transport)}"
    compiled = subprocess.run([
        command[0], "-std=c++20", "-O2", "-UNDEBUG", "-Wall", "-Wextra", "-Werror",
        "-I", str(directory), "-I", str(sdk / "incs"), "-I", str(sdk / "incs/stddef"),
        "-I", str(ROOT / "device"),
        *(["-DTEST_LEGACY_TRANSPORT=1"] if legacy_transport else []),
        str(harness), "-o", str(binary),
    ], capture_output=True, text=True)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    result = subprocess.run([str(binary)], capture_output=True, text=True)
    assert result.returncode == 0 and result.stderr == ""
    lines = result.stdout.splitlines()
    assert len(lines) == 6
    payload_fields = [
        {"t", "r", "pos", "seq", "ns"}, {"kv", "st", "hz", "e0"},
        {"e1", "a0", "end"}, {"k", "qk", "sm"}, {"vv", "pv", "no", "tv"},
        {"nn", "tr", "cp", "cm", "cs"},
    ]
    for part, line in enumerate(lines):
        assert line.startswith("TQ_KERNEL_DIAG v=2 id=18446744073709551615 s=4294967295 ")
        entries = [item.split("=", 1) for item in line.split()[1:]]
        record = dict(entries)
        assert len(record) == len(entries)  # In particular, P4 vv does not collide with v=2.
        assert record["p"] == str(part) and record["n"] == "6"
        assert set(record) == {"v", "id", "s", "p", "n"} | payload_fields[part]
        assert len(line) + 1 <= 180
        # Calculate the absolute formatter upper bound independently of this
        # invocation (calibration counters and pos were small in the fixture).
        constants = {"v", "p", "n", "hz", "cp", "t"}
        u32 = {"s", "r", "pos", "seq", "ns", "st"}
        maximum = "TQ_KERNEL_DIAG " + " ".join(
            f"{key}={value if key in constants else (2**32-1 if key in u32 else 2**64-1)}"
            for key, value in entries)
        assert len(maximum) + 1 <= 180
    assert "cm=1 cs=16" in lines[-1]
