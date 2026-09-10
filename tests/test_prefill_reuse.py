"""Real scalar op sources on a host shim; device parity is a separate gate."""
import ctypes as C
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from test_tq4_raw_state import QHPI_SHIM

ROOT = Path(__file__).resolve().parents[1]

class Shape(C.Structure):
    _fields_ = [("rank", C.c_uint32), ("dims", C.c_size_t * 4)]

class Tensor(C.Structure):
    _fields_ = [("data", C.c_void_p), ("shape", Shape)]

def tensor(a, shape=None):
    return Tensor(a.ctypes.data, Shape(4, (C.c_size_t * 4)(*(shape or (1, 1, 1, a.size)))))

@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("host C++ compiler unavailable")
    directory = tmp_path_factory.mktemp("prefill-reuse")
    headers = directory / "HTP/core"
    headers.mkdir(parents=True)
    shim = QHPI_SHIM.replace("void* build_tile; void* late_rewrite;",
        "uint32_t tile_output; void* build_tile; void* late_rewrite; "
        "void *Reserved_1, *Reserved_2, *Reserved_3, *Reserved_4;")
    (headers / "qhpi.h").write_text(shim)
    (headers / "intrinsics.h").write_text("#pragma once\n")
    (directory / "qhpi_example_utils.h").write_text('#include "HTP/core/qhpi.h"\n')
    libraries = []
    for reuse in (0, 1):
        target = directory / f"reuse{reuse}.so"
        built = subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-fno-fast-math",
                        "-shared", "-fPIC", f"-DTQ_PREFILL_REUSE={reuse}",
                        '-DTHIS_PKG_NAME_STR="test"', "-I", str(directory),
                        str(ROOT / "device/tq_decoder_resident_op.cpp"), "-o", str(target)],
                       capture_output=True, text=True)
        assert built.returncode == 0, built.stdout + built.stderr
        libraries.append(C.CDLL(str(target), mode=C.RTLD_LOCAL))
    return libraries

def execute(library, name, inputs, output):
    fn = getattr(library, name)
    fn.restype = C.c_uint32
    pointers = (C.POINTER(Tensor) * len(inputs))(*(C.pointer(t) for t in inputs))
    out = (C.POINTER(Tensor) * 1)(C.pointer(output))
    return fn(None, 1, out, len(inputs), pointers)

@pytest.mark.parametrize("count", [9728, 65536, 128 * 9728])
def test_silu_all_finite_fp16_patterns_byte_exact(kernels, count):
    bits = np.arange(65536, dtype=np.uint16)
    finite = bits[(bits & 0x7c00) != 0x7c00].view(np.float16)
    gate = np.resize(finite, count)
    up = np.resize(np.array([0., -0., 1., -.25, 1e-4], dtype=np.float16), count)
    outputs = [np.zeros(count, dtype=np.float16) for _ in kernels]
    for library, output in zip(kernels, outputs):
        assert execute(library, "tqDecoderSiluMultiplyImpl", [tensor(gate), tensor(up)], tensor(output)) == 0
    assert outputs[0].tobytes() == outputs[1].tobytes()

@pytest.mark.parametrize("rows,heads", [(1, 8), (16, 8), (128, 32)])
def test_rope_reuse_byte_exact(kernels, rows, heads):
    rng = np.random.default_rng(47)
    source = rng.normal(size=rows*heads*128).astype(np.float16)
    weight = rng.normal(size=128).astype(np.float32)
    freq = np.power(1e6, -np.arange(64, dtype=np.float32)/64).astype(np.float32)
    position = np.array([128], dtype=np.int32)
    epsilon = np.array([1e-6], dtype=np.float32)
    outputs = [np.zeros(source.size, dtype=np.float32) for _ in kernels]
    for library, output in zip(kernels, outputs):
        inputs = [tensor(source, (1, rows, heads, 128)), tensor(weight), tensor(freq), tensor(position), tensor(epsilon)]
        assert execute(library, "tqDecoderHeadNormRopeImpl", inputs, tensor(output)) == 0
    assert outputs[0].tobytes() == outputs[1].tobytes()

@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_gate_rejected(kernels, bad):
    gate = np.zeros(65536, dtype=np.float16); gate[300] = bad
    up = np.ones_like(gate)
    for library in kernels:
        output = np.zeros_like(gate)
        assert execute(library, "tqDecoderSiluMultiplyImpl", [tensor(gate), tensor(up)], tensor(output)) == 2
