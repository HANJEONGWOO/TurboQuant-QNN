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
    for reuse, fast in ((0, 0), (1, 0), (1, 1)):
        target = directory / f"reuse{reuse}-fast{fast}.so"
        built = subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-fno-fast-math",
                        "-shared", "-fPIC", f"-DTQ_PREFILL_REUSE={reuse}",
                        f"-DTQ_PREFILL_FAST={fast}",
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
    outputs = output if isinstance(output, list) else [output]
    out = (C.POINTER(Tensor) * len(outputs))(*(C.pointer(t) for t in outputs))
    return fn(None, len(outputs), out, len(inputs), pointers)

@pytest.mark.parametrize("count", [9728, 65536, 128 * 9728])
def test_silu_all_finite_fp16_patterns_byte_exact(kernels, count):
    bits = np.arange(65536, dtype=np.uint16)
    finite = bits[(bits & 0x7c00) != 0x7c00].view(np.float16)
    gate = np.resize(finite, count)
    up = np.resize(np.array([0., -0., 1., -.25, 1e-4], dtype=np.float16), count)
    outputs = [np.zeros(count, dtype=np.float16) for _ in kernels]
    for library, output in zip(kernels, outputs):
        assert execute(library, "tqDecoderSiluMultiplyImpl", [tensor(gate), tensor(up)], tensor(output)) == 0
    assert all(output.tobytes() == outputs[0].tobytes() for output in outputs[1:])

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
    assert all(output.tobytes() == outputs[0].tobytes() for output in outputs[1:])

@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_gate_rejected(kernels, bad):
    gate = np.zeros(65536, dtype=np.float16); gate[300] = bad
    up = np.ones_like(gate)
    for library in kernels:
        output = np.zeros_like(gate)
        assert execute(library, "tqDecoderSiluMultiplyImpl", [tensor(gate), tensor(up)], tensor(output)) == 2


@pytest.mark.parametrize("rows,dimension", [(1, 2048), (16, 7), (128, 2048), (128, 2560)])
@pytest.mark.parametrize("alias_residual", [False, True])
def test_residual_rms_prefill_byte_exact(kernels, rows, dimension, alias_residual):
    rng = np.random.default_rng(97)
    hidden = rng.normal(size=rows * dimension).astype(np.float32)
    branch = rng.normal(size=hidden.size).astype(np.float16)
    weight = rng.normal(size=dimension).astype(np.float32)
    epsilon = np.array([1e-6], dtype=np.float32)
    reference = None
    for library in kernels:
        source = hidden.copy()
        residual = source if alias_residual else np.zeros_like(source)
        normalized = np.zeros(hidden.size, dtype=np.float16)
        inputs = [tensor(source, (1, 1, rows, dimension)), tensor(branch), tensor(weight), tensor(epsilon)]
        assert execute(library, "tqDecoderResidualRmsNormImpl", inputs,
                       [tensor(residual), tensor(normalized)]) == 0
        actual = (residual.tobytes(), normalized.tobytes())
        if reference is None:
            reference = actual
        else:
            assert actual == reference


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("bad_input", ["hidden", "branch", "weight", "epsilon"])
def test_residual_rms_prefill_rejects_nonfinite(kernels, bad, bad_input):
    rows, dimension = 16, 128
    values = {
        "hidden": np.ones(rows * dimension, dtype=np.float32),
        "branch": np.ones(rows * dimension, dtype=np.float16),
        "weight": np.ones(dimension, dtype=np.float32),
        "epsilon": np.array([1e-6], dtype=np.float32),
    }
    values[bad_input][-1] = bad
    for library in kernels:
        residual = np.zeros(rows * dimension, dtype=np.float32)
        normalized = np.zeros(rows * dimension, dtype=np.float16)
        inputs = [tensor(values["hidden"], (1, 1, rows, dimension)),
                  tensor(values["branch"]), tensor(values["weight"]), tensor(values["epsilon"])]
        expected = 1 if bad_input == "epsilon" else 2
        assert execute(library, "tqDecoderResidualRmsNormImpl", inputs,
                       [tensor(residual), tensor(normalized)]) == expected


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_fast_silu_rejects_nonfinite_up_after_cache_hit(kernels, bad):
    gate = np.ones(65536, dtype=np.float16)
    up = np.ones_like(gate)
    up[-1] = bad
    for library in kernels:
        output = np.zeros_like(gate)
        assert execute(library, "tqDecoderSiluMultiplyImpl",
                       [tensor(gate), tensor(up)], tensor(output)) == 2


def test_fast_silu_memo_is_per_invocation(kernels):
    # A finite entry from a previous invocation must not hide a new invalid
    # value; neither table contents nor its validity is process-global.
    gate = np.ones(65536, dtype=np.float16)
    up = np.ones_like(gate)
    library = kernels[-1]
    output = np.zeros_like(gate)
    assert execute(library, "tqDecoderSiluMultiplyImpl",
                   [tensor(gate), tensor(up)], tensor(output)) == 0
    gate[400] = np.nan
    assert execute(library, "tqDecoderSiluMultiplyImpl",
                   [tensor(gate), tensor(up)], tensor(output)) == 2
