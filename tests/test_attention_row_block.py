"""Actual packed-attention source, bounded row-block variants vs block1 oracle.

These are host correctness checks, not HTP timing or stack-limit evidence.
"""
import ctypes as C
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from test_tq4_raw_state import QHPI_SHIM

ROOT = Path(__file__).resolve().parents[1]


class Geometry(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in (
        "rows", "query_heads", "kv_heads", "head_dim", "max_tokens", "position")]
    _fields_ += [("query_head_selector", C.c_int32)]


class Runtime(C.Structure):
    _fields_ = [("slices", C.c_uint32), ("slice", C.c_uint32)]


class Current(C.Structure):
    _fields_ = [(name, C.c_void_p * 8) for name in (
        "packed_key", "packed_value", "key_norm", "value_norm")]


@pytest.fixture(scope="module")
def kernel_build(tmp_path_factory):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    directory = tmp_path_factory.mktemp("attention-row-block")
    headers = directory / "HTP/core"
    headers.mkdir(parents=True)
    (headers / "qhpi.h").write_text(QHPI_SHIM)
    (headers / "intrinsics.h").write_text("#pragma once\n")
    (directory / "qhpi_example_utils.h").write_text('#include "HTP/core/qhpi.h"\n')
    command = [compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-fno-fast-math",
               "-shared", "-fPIC", '-DTHIS_PKG_NAME_STR="test"',
               "-I", str(directory), "-I", str(ROOT / "device"),
               str(ROOT / "device/tq_decode_attention_fused_op.cpp")]
    libraries = {}
    for block in (1, 4, 8, 16):
        target = directory / f"block{block}.so"
        compiled = subprocess.run(command + [f"-DTQ_ATTN_ROW_BLOCK={block}", "-o", str(target)],
                                  capture_output=True, text=True)
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        library = C.CDLL(str(target), mode=C.RTLD_LOCAL)
        function = library.tqDecodeAttentionTq4Raw
        function.restype = C.c_uint32
        function.argtypes = [C.POINTER(Runtime), C.POINTER(Geometry), C.POINTER(C.c_void_p),
                             *([C.c_void_p] * 6), C.c_void_p, C.c_uint64, C.POINTER(Current)]
        libraries[block] = function
    return libraries, command, directory


def execute(function, geometry, transforms, query, packed, norms, slices, current=None):
    # Guard words detect stores beyond the output and preserve unselected heads.
    guarded = np.full(query.size + 16, -123.5, dtype=np.float32)
    output = guarded[8:-8].reshape(query.shape)
    pointers = (C.c_void_p * 6)(*(array.ctypes.data for array in transforms))
    before = [array.tobytes() for array in (*packed, *norms, query)]
    for index in range(slices):
        runtime = Runtime(slices, index)
        status = function(C.byref(runtime), C.byref(geometry), pointers, query.ctypes.data,
                          *(array.ctypes.data for array in (*packed, *norms)), output.ctypes.data,
                          None, 0, C.byref(current) if current is not None else None)
        assert status == 0
    assert np.all(guarded[:8] == -123.5) and np.all(guarded[-8:] == -123.5)
    assert before == [array.tobytes() for array in (*packed, *norms, query)]
    if geometry.query_head_selector >= 0:
        others = np.delete(output, geometry.query_head_selector, axis=1)
        assert np.all(others == -123.5)
    else:
        assert np.isfinite(output).all()
    return output.tobytes()


@pytest.mark.parametrize("rows,position,groups,slices,selector", [
    (1, 0, 2, 1, -1), (1, 129, 2, 3, -1),
    (3, 5, 2, 8, -1), (4, 0, 2, 1, -1), (5, 7, 2, 3, -1),
    (7, 0, 2, 3, -1), (8, 11, 2, 8, -1), (9, 0, 2, 3, -1),
    (15, 5, 2, 3, -1), (16, 0, 2, 8, -1), (17, 11, 2, 3, -1),
    (128, 0, 2, 8, -1), (128, 128, 2, 3, -1),
    (9, 3, 64, 3, 127), (17, 5, 64, 8, -1),
])
@pytest.mark.parametrize("detached", [False, True])
def test_row_blocks_bit_exact_including_current_packed(
        kernel_build, rows, position, groups, slices, selector, detached):
    kernels, _, _ = kernel_build
    rng = np.random.default_rng(1147 + rows + position)
    heads, dimension, capacity = 8, 128, position + rows + 7
    geometry = Geometry(rows, heads * groups, heads, dimension, capacity, position, selector)
    query = rng.normal(size=(rows, heads * groups, dimension)).astype(np.float32)
    packed = [rng.integers(0, 256, size=(heads, capacity, dimension // 2), dtype=np.uint8)
              for _ in range(2)]
    norms = [rng.uniform(.1, 2., size=(heads, capacity)).astype(np.float16) for _ in range(2)]
    signs = [rng.choice([-1., 1.], size=dimension).astype(np.float32) for _ in range(4)]
    codebooks = [np.sort(rng.normal(size=16)).astype(np.float32) for _ in range(2)]
    transforms = [signs[0], signs[1], codebooks[0], signs[2], signs[3], codebooks[1]]
    expected = execute(kernels[1], geometry, transforms, query, packed, norms, slices)
    current = None
    if detached:
        chunks = [np.ascontiguousarray(array[:, position:position + rows]) for array in (*packed, *norms)]
        current = Current(*[(C.c_void_p * 8)(*(array[head].ctypes.data for head in range(heads)))
                            for array in chunks])
        for array in packed:
            array[:, position:position + rows] = 0xff
        for array in norms:
            array[:, position:position + rows] = np.nan
        current_before = [array.tobytes() for array in chunks]
    for block, function in kernels.items():
        actual = execute(function, geometry, transforms, query, packed, norms, slices, current)
        assert actual == expected, f"row block {block} changed per-output arithmetic"
    if detached:
        assert [array.tobytes() for array in chunks] == current_before


@pytest.mark.parametrize("block", [0, 2, 3, 5, 32, -1])
def test_invalid_row_blocks_fail_compile(kernel_build, block):
    _, command, directory = kernel_build
    result = subprocess.run(command + [f"-DTQ_ATTN_ROW_BLOCK={block}", "-o", str(directory / "invalid.so")],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "TQ_ATTN_ROW_BLOCK must be 1, 4, 8 or 16" in result.stderr


def test_row8_reconstruction_schedule_and_bounded_scratch():
    # Each block reconstructs K and V once per allowed token/KV head. This is
    # an analytic work count, explicitly not a measured latency prediction.
    reconstructions = lambda rows, position, block: 2 * 8 * sum(
        position + min(base + block, rows) for base in range(0, rows, block))
    assert reconstructions(128, 0, 4) == 33792
    assert reconstructions(128, 0, 8) == 17408
    assert reconstructions(1, 129, 4) == reconstructions(1, 129, 8)
    assert 5 * 8 * 64 * 4 + 2 * 256 * 4 == 12288
