from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _f32(value: float | np.floating) -> np.float32:
    return np.float32(value)


def _dot_scalar(left: np.ndarray, right: np.ndarray) -> np.float32:
    result = _f32(0.0)
    for index in range(left.size):
        result = _f32(result + _f32(left[index] * right[index]))
    return result


def _weights(
    score: np.float32, running_max: np.float32, running_sum: np.float32
) -> tuple[np.float32, np.float32, np.float32, np.float32]:
    next_max = score if score > running_max else running_max
    previous = (
        _f32(math.exp(float(_f32(running_max - next_max))))
        if np.isfinite(running_max)
        else _f32(0.0)
    )
    current = _f32(math.exp(float(_f32(score - next_max))))
    next_sum = _f32(_f32(running_sum * previous) + current)
    return next_max, next_sum, previous, current


def _pv_scalar(
    accumulator: np.ndarray,
    value: np.ndarray,
    previous: np.float32,
    current: np.float32,
) -> None:
    for channel in range(accumulator.size):
        accumulator[channel] = _f32(
            _f32(accumulator[channel] * previous)
            + _f32(value[channel] * current)
        )


def _fixtures(seed: int = 19) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows, query_heads, kv_heads, tokens, head_dim = 5, 8, 2, 7, 128
    query = rng.normal(0.0, 0.25, (rows, query_heads, head_dim)).astype(np.float32)
    # The packed planes are real IEEE binary16; both schedules expand the same
    # rounded payload before QK/PV.
    packed_k = rng.normal(0.0, 0.25, (kv_heads, tokens, head_dim)).astype(
        np.float16
    )
    packed_v = rng.normal(0.0, 0.25, (kv_heads, tokens, head_dim)).astype(
        np.float16
    )
    return query, packed_k, packed_v


def _legacy_scalar(
    data: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, int]:
    query, packed_k, packed_v = data
    rows, query_heads, head_dim = query.shape
    kv_heads = packed_k.shape[0]
    groups = query_heads // kv_heads
    query_position = 2
    scale = _f32(1.0 / math.sqrt(float(head_dim)))
    context = np.zeros_like(query)
    vector_loads = 0
    for row in range(rows):
        allowed = query_position + row + 1
        for query_head in range(query_heads):
            kv_head = query_head // groups
            running_max = _f32(-np.inf)
            running_sum = _f32(0.0)
            for token in range(allowed):
                key = packed_k[kv_head, token].astype(np.float32)
                value = packed_v[kv_head, token].astype(np.float32)
                vector_loads += 2
                score = _f32(
                    _dot_scalar(query[row, query_head], key) * scale
                )
                running_max, running_sum, previous, current = _weights(
                    score, running_max, running_sum
                )
                _pv_scalar(
                    context[row, query_head], value, previous, current
                )
            for channel in range(head_dim):
                context[row, query_head, channel] = _f32(
                    context[row, query_head, channel] / running_sum
                )
    return context, vector_loads


def _blocked(
    data: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    vector_math: bool,
    num_slices: int = 1,
    slice_number: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    query, packed_k, packed_v = data
    rows, query_heads, head_dim = query.shape
    kv_heads = packed_k.shape[0]
    groups = query_heads // kv_heads
    query_position = 2
    scale = _f32(1.0 / math.sqrt(float(head_dim)))
    context = np.zeros_like(query)
    written = np.zeros((rows, query_heads), dtype=bool)
    vector_loads = 0
    row_block = 4
    for kv_head in range(slice_number, kv_heads, num_slices):
        for row_base in range(0, rows, row_block):
            block_rows = min(row_block, rows - row_base)
            running_max = np.full((block_rows, groups), -np.inf, np.float32)
            running_sum = np.zeros((block_rows, groups), np.float32)
            block_allowed = query_position + row_base + block_rows
            for block_row in range(block_rows):
                row = row_base + block_row
                written[row, kv_head * groups : (kv_head + 1) * groups] = True
            for token in range(block_allowed):
                key = packed_k[kv_head, token].astype(np.float32)
                value = packed_v[kv_head, token].astype(np.float32)
                vector_loads += 2
                for block_row in range(block_rows):
                    row = row_base + block_row
                    if token >= query_position + row + 1:
                        continue
                    for group in range(groups):
                        query_head = kv_head * groups + group
                        dot = (
                            _f32(np.dot(query[row, query_head], key))
                            if vector_math
                            else _dot_scalar(query[row, query_head], key)
                        )
                        score = _f32(dot * scale)
                        next_max, next_sum, previous, current = _weights(
                            score,
                            running_max[block_row, group],
                            running_sum[block_row, group],
                        )
                        running_max[block_row, group] = next_max
                        running_sum[block_row, group] = next_sum
                        if vector_math:
                            context[row, query_head] = (
                                context[row, query_head] * previous
                                + value * current
                            ).astype(np.float32)
                        else:
                            _pv_scalar(
                                context[row, query_head],
                                value,
                                previous,
                                current,
                            )
            for block_row in range(block_rows):
                row = row_base + block_row
                for group in range(groups):
                    query_head = kv_head * groups + group
                    if vector_math:
                        reciprocal = _f32(1.0 / running_sum[block_row, group])
                        context[row, query_head] = (
                            context[row, query_head] * reciprocal
                        ).astype(np.float32)
                    else:
                        for channel in range(head_dim):
                            context[row, query_head, channel] = _f32(
                                context[row, query_head, channel]
                                / running_sum[block_row, group]
                            )
    return context, written, vector_loads


def _metrics(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float, float]:
    reference64 = reference.astype(np.float64).ravel()
    candidate64 = candidate.astype(np.float64).ravel()
    delta = candidate64 - reference64
    relative_rms = float(
        np.sqrt(np.mean(delta * delta))
        / max(np.sqrt(np.mean(reference64 * reference64)), 1.0e-30)
    )
    cosine = float(
        np.dot(reference64, candidate64)
        / max(np.linalg.norm(reference64) * np.linalg.norm(candidate64), 1.0e-30)
    )
    normalized_max = float(
        np.max(np.abs(delta)) / max(np.max(np.abs(reference64)), 1.0e-30)
    )
    return relative_rms, cosine, normalized_max


def test_fp16_blocked_scalar_oracle_is_bit_exact_and_reuses_kv() -> None:
    data = _fixtures()
    legacy, legacy_loads = _legacy_scalar(data)
    blocked, written, blocked_loads = _blocked(data, vector_math=False)
    assert written.all()
    assert np.array_equal(blocked.view(np.uint32), legacy.view(np.uint32))
    assert legacy_loads == 400
    assert blocked_loads == 52


def test_fp16_vector_math_proxy_meets_the_frozen_shadow_gate() -> None:
    for seed in (3, 11, 29):
        data = _fixtures(seed)
        reference, _ = _legacy_scalar(data)
        candidate, written, _ = _blocked(data, vector_math=True)
        assert written.all()
        relative_rms, cosine, normalized_max = _metrics(reference, candidate)
        assert relative_rms <= 2.0e-4
        assert cosine >= 0.999999
        assert normalized_max <= 5.0e-5


def test_kv_head_self_slices_cover_every_output_without_overlap() -> None:
    data = _fixtures()
    reference, _, _ = _blocked(data, vector_math=False)
    for num_slices in (1, 2, 3, 9):
        combined = np.zeros_like(reference)
        coverage = np.zeros(reference.shape[:2], dtype=np.uint8)
        for slice_number in range(num_slices):
            partial, written, _ = _blocked(
                data,
                vector_math=False,
                num_slices=num_slices,
                slice_number=slice_number,
            )
            combined[written] = partial[written]
            coverage += written.astype(np.uint8)
        assert np.all(coverage == 1)
        assert np.array_equal(combined.view(np.uint32), reference.view(np.uint32))


def test_kernel_and_build_keep_hvx_oracle_and_profile_race_fail_closed() -> None:
    kernel = (ROOT / "device/tq_decode_attention_fused_op.cpp").read_text()
    fp16 = kernel[
        kernel.index("tqDecodeAttentionFp16Impl(") : kernel.index(
            "tqDecodeAttentionTq4Impl("
        )
    ]
    tq4 = kernel[kernel.index("tqDecodeAttentionTq4Impl(") :]
    assert "#define TQ_ATTN_ROW_BLOCK 4" in kernel
    assert "#ifndef TQ_ATTN_HVX_MATH" in kernel
    assert "Q6_Wsf_vcvt_Vhf" in kernel
    assert "Q6_W_vshuff_VVR(" in kernel
    assert "Q6_Vqf32_vmpy_VsfVsf" in kernel
    assert "Q6_Vqf32_vadd_Vqf32Vqf32" in kernel
    assert "tq_dot(q, key, head_dim)" in fp16
    assert "tq_dot(q, key, head_dim)" in tq4
    assert "num_slices == 0 || slice >= num_slices" in fp16
    assert "num_slices == 0 || slice >= num_slices" in tq4
    assert kernel.count(".multithreaded = TQ_ATTN_PROFILE ? false : true") == 2

    builder = (ROOT / "scripts/runtime/htp_adapter.py").read_text()
    foundation = (ROOT / "scripts/validation/attention_foundation.sh").read_text()
    for source in (builder, foundation):
        assert "-mhvx-qfloat" in source
        assert "-mhvx-ieee-fp" in source
        assert "-enable-xqf-gen=true" in source
        assert "-hexagon-qfloat-mode=strict-ieee" in source
    assert "#define TQ_ATTN_HVX_MATH 0" in builder


def test_v81_simulator_confirms_fp16_lane_order_and_qfloat_math(
    tmp_path: Path,
) -> None:
    tools = Path(
        "/home/hjw/Hexagon_SDK/6.6.0.0/tools/HEXAGON_Tools/19.0.07/Tools/bin"
    )
    compiler = tools / "hexagon-clang++"
    simulator = tools / "hexagon-sim"
    ncurses = Path("/lib/x86_64-linux-gnu/libncurses.so.6")
    tinfo = Path("/lib/x86_64-linux-gnu/libtinfo.so.6")
    if not all(path.exists() for path in (compiler, simulator, ncurses, tinfo)):
        import pytest

        pytest.skip("V81 simulator or compatibility libraries are unavailable")
    executable = tmp_path / "phase4_hvx_math_probe.elf"
    subprocess.run(
        [
            str(compiler),
            "-mv81",
            "-O2",
            "-G0",
            "-mhvx",
            "-mhvx-length=128B",
            "-mhvx-qfloat",
            "-mhvx-ieee-fp",
            "-mllvm",
            "-enable-xqf-gen=true",
            "-mllvm",
            "-hexagon-qfloat-mode=strict-ieee",
            str(ROOT / "tests/cpp/phase4_hvx_math_probe.cpp"),
            "-o",
            str(executable),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    compatibility = tmp_path / "sim-libs"
    compatibility.mkdir()
    (compatibility / "libncurses.so.5").symlink_to(ncurses)
    (compatibility / "libtinfo.so.5").symlink_to(tinfo)
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = str(compatibility)
    completed = subprocess.run(
        [str(simulator), "-mv81", str(executable)],
        check=True,
        text=True,
        capture_output=True,
        env=environment,
    )
    output = completed.stdout + completed.stderr
    assert "conversion_mismatches=0" in output
    assert "dot_relative=" in output
    assert "pv_max_abs=" in output
