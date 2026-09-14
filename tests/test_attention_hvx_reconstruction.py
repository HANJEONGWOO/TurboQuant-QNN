"""Real V81 reconstruction vs scalar, bit-exact; not a performance measurement."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest
from test_tq4_raw_state import QHPI_SHIM

ROOT = Path(__file__).resolve().parents[1]

INTRINSICS = r"""
#pragma once
#include <hexagon_standalone.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <cstring>
inline HVX_Vector q6op_V_vldu_A(const void* address) {
  HVX_Vector value;
  std::memcpy(&value, address, sizeof(value));
  return value;
}
inline void q6op_vstu_AV(void* address, HVX_Vector value) {
  std::memcpy(address, &value, sizeof(value));
}
inline HVX_Vector q6op_V_vsplat_float32(float value) {
  int32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return Q6_V_vsplat_R(bits);
}
"""


def test_v81_reconstruction_matches_scalar_bit_exact(tmp_path):
    tools = Path("/home/hjw/Hexagon_SDK/6.6.0.0/tools/HEXAGON_Tools/19.0.07/Tools/bin")
    compiler, simulator = tools / "hexagon-clang++", tools / "hexagon-sim"
    if not compiler.exists() or not simulator.exists():
        pytest.skip("V81 toolchain/simulator unavailable; device gate still required")
    headers = tmp_path / "HTP/core"
    headers.mkdir(parents=True)
    (headers / "qhpi.h").write_text(QHPI_SHIM.replace("= _Float16;", "= __fp16;"))
    (headers / "intrinsics.h").write_text(INTRINSICS)
    (tmp_path / "qhpi_example_utils.h").write_text('#include "HTP/core/qhpi.h"\n')
    executable = tmp_path / "reconstruction.elf"
    compiled = subprocess.run([
        str(compiler), "-std=c++17", "-mv81", "-O2", "-G0", "-mhvx",
        "-mhvx-length=128B", "-mhvx-qfloat", "-mhvx-ieee-fp", "-ffp-contract=off",
        "-fno-fast-math", "-mllvm", "-enable-xqf-gen=true", "-mllvm",
        "-hexagon-qfloat-mode=strict-ieee", "-DTQ_ATTN_HVX_RECON=1",
        '-DTHIS_PKG_NAME_STR="test"', "-I", str(tmp_path), "-I", str(ROOT / "device"),
        str(ROOT / "tests/cpp/attention_hvx_reconstruction_probe.cpp"),
        "-o", str(executable),
    ], capture_output=True, text=True)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    libraries = tmp_path / "sim-libs"
    libraries.mkdir()
    for name in ("libncurses", "libtinfo"):
        library = Path(f"/lib/x86_64-linux-gnu/{name}.so.6")
        if not library.exists():
            pytest.skip("V81 simulator compatibility libraries unavailable")
        (libraries / f"{name}.so.5").symlink_to(library)
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = str(libraries)
    completed = subprocess.run([str(simulator), "-mv81", str(executable)],
                               capture_output=True, text=True, env=environment)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "mismatches=0" in completed.stdout + completed.stderr
    assert "compared=390660" in completed.stdout


@pytest.mark.parametrize("enabled", [0, 1])
def test_host_reconstruction_preserves_scalar_control(tmp_path, enabled):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    headers = tmp_path / "HTP/core"
    headers.mkdir(parents=True)
    (headers / "qhpi.h").write_text(QHPI_SHIM)
    (headers / "intrinsics.h").write_text("#pragma once\n")
    (tmp_path / "qhpi_example_utils.h").write_text('#include "HTP/core/qhpi.h"\n')
    executable = tmp_path / "reconstruction"
    compiled = subprocess.run([
        compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-fno-fast-math",
        f"-DTQ_ATTN_HVX_RECON={enabled}", '-DTHIS_PKG_NAME_STR="test"',
        "-I", str(tmp_path), "-I", str(ROOT / "device"),
        str(ROOT / "tests/cpp/attention_hvx_reconstruction_probe.cpp"),
        "-o", str(executable),
    ], capture_output=True, text=True)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    completed = subprocess.run([str(executable)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "compared=390660 mismatches=0" in completed.stdout
