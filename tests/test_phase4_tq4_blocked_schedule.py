from __future__ import annotations

import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _f32(value: float | np.floating) -> np.float32:
    return np.float32(value)


def _fwht(values: np.ndarray) -> np.ndarray:
    result = values.astype(np.float32, copy=True)
    half = 1
    while half < result.size:
        for block in range(0, result.size, 2 * half):
            for offset in range(half):
                left = result[block + offset]
                right = result[block + half + offset]
                result[block + offset] = _f32(left + right)
                result[block + half + offset] = _f32(left - right)
        half *= 2
    scale = _f32(1.0 / math.sqrt(float(result.size)))
    for channel in range(result.size):
        result[channel] = _f32(result[channel] * scale)
    return result


def _decode(
    packed: np.ndarray,
    norm: np.ndarray,
    signs_in: np.ndarray,
    signs_out: np.ndarray,
    codebook: np.ndarray,
    kv_head: int,
    token: int,
    head_dim: int,
) -> np.ndarray:
    decoded = np.empty(head_dim, dtype=np.float32)
    for channel in range(head_dim):
        byte = int(packed[kv_head, token, channel // 2])
        index = (byte & 0x0F) if channel % 2 == 0 else (byte >> 4)
        decoded[channel] = _f32(codebook[index] * signs_out[channel])
    decoded = _fwht(decoded)
    vector_norm = norm[kv_head, token]
    for channel in range(head_dim):
        decoded[channel] = _f32(
            _f32(decoded[channel] * signs_in[channel]) * vector_norm
        )
    return decoded


def _dot(query: np.ndarray, key: np.ndarray, scale: np.float32) -> np.float32:
    value = _f32(0.0)
    for channel in range(query.size):
        value = _f32(value + _f32(query[channel] * key[channel]))
    return _f32(value * scale)


def _online_step(
    score: np.float32,
    value: np.ndarray,
    running_max: np.float32,
    running_sum: np.float32,
    accumulator: np.ndarray,
) -> tuple[np.float32, np.float32]:
    next_max = score if score > running_max else running_max
    previous = (
        _f32(math.exp(float(_f32(running_max - next_max))))
        if np.isfinite(running_max)
        else _f32(0.0)
    )
    current = _f32(math.exp(float(_f32(score - next_max))))
    for channel in range(accumulator.size):
        accumulator[channel] = _f32(
            _f32(accumulator[channel] * previous)
            + _f32(value[channel] * current)
        )
    running_sum = _f32(_f32(running_sum * previous) + current)
    return next_max, running_sum


def _fixtures() -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(7)
    rows, query_heads, kv_heads, tokens, head_dim = 5, 8, 2, 7, 8
    query = rng.normal(size=(rows, query_heads, head_dim)).astype(np.float32)
    packed_k = rng.integers(
        0, 256, size=(kv_heads, tokens, head_dim // 2), dtype=np.uint8
    )
    packed_v = rng.integers(
        0, 256, size=(kv_heads, tokens, head_dim // 2), dtype=np.uint8
    )
    k_norm = rng.uniform(0.2, 2.0, size=(kv_heads, tokens)).astype(np.float32)
    v_norm = rng.uniform(0.2, 2.0, size=(kv_heads, tokens)).astype(np.float32)
    k_signs_in = rng.choice([-1.0, 1.0], size=head_dim).astype(np.float32)
    k_signs_out = rng.choice([-1.0, 1.0], size=head_dim).astype(np.float32)
    v_signs_in = rng.choice([-1.0, 1.0], size=head_dim).astype(np.float32)
    v_signs_out = rng.choice([-1.0, 1.0], size=head_dim).astype(np.float32)
    codebook = np.linspace(-1.7, 1.7, 16, dtype=np.float32)
    return (
        query,
        packed_k,
        packed_v,
        k_norm,
        v_norm,
        k_signs_in,
        k_signs_out,
        v_signs_in,
        v_signs_out,
        codebook,
    )


def _legacy_schedule(data: tuple[np.ndarray, ...]) -> tuple[np.ndarray, int]:
    (
        query,
        packed_k,
        packed_v,
        k_norm,
        v_norm,
        k_signs_in,
        k_signs_out,
        v_signs_in,
        v_signs_out,
        codebook,
    ) = data
    rows, query_heads, head_dim = query.shape
    kv_heads = packed_k.shape[0]
    groups = query_heads // kv_heads
    query_position = 2
    scale = _f32(1.0 / math.sqrt(float(head_dim)))
    context = np.zeros_like(query)
    decodes = 0
    for row in range(rows):
        allowed = query_position + row + 1
        for query_head in range(query_heads):
            kv_head = query_head // groups
            running_max = _f32(-np.inf)
            running_sum = _f32(0.0)
            for token in range(allowed):
                key = _decode(
                    packed_k,
                    k_norm,
                    k_signs_in,
                    k_signs_out,
                    codebook,
                    kv_head,
                    token,
                    head_dim,
                )
                value = _decode(
                    packed_v,
                    v_norm,
                    v_signs_in,
                    v_signs_out,
                    codebook,
                    kv_head,
                    token,
                    head_dim,
                )
                decodes += 2
                score = _dot(query[row, query_head], key, scale)
                running_max, running_sum = _online_step(
                    score,
                    value,
                    running_max,
                    running_sum,
                    context[row, query_head],
                )
            for channel in range(head_dim):
                context[row, query_head, channel] = _f32(
                    context[row, query_head, channel] / running_sum
                )
    return context, decodes


def _blocked_schedule(data: tuple[np.ndarray, ...]) -> tuple[np.ndarray, int]:
    (
        query,
        packed_k,
        packed_v,
        k_norm,
        v_norm,
        k_signs_in,
        k_signs_out,
        v_signs_in,
        v_signs_out,
        codebook,
    ) = data
    rows, query_heads, head_dim = query.shape
    kv_heads = packed_k.shape[0]
    groups = query_heads // kv_heads
    query_position = 2
    scale = _f32(1.0 / math.sqrt(float(head_dim)))
    context = np.zeros_like(query)
    decodes = 0
    row_block = 4
    for kv_head in range(kv_heads):
        for row_base in range(0, rows, row_block):
            block_rows = min(row_block, rows - row_base)
            running_max = np.full((block_rows, groups), -np.inf, np.float32)
            running_sum = np.zeros((block_rows, groups), np.float32)
            block_allowed = query_position + row_base + block_rows
            for token in range(block_allowed):
                key = _decode(
                    packed_k,
                    k_norm,
                    k_signs_in,
                    k_signs_out,
                    codebook,
                    kv_head,
                    token,
                    head_dim,
                )
                value = _decode(
                    packed_v,
                    v_norm,
                    v_signs_in,
                    v_signs_out,
                    codebook,
                    kv_head,
                    token,
                    head_dim,
                )
                decodes += 2
                for block_row in range(block_rows):
                    row = row_base + block_row
                    if token >= query_position + row + 1:
                        continue
                    for group in range(groups):
                        query_head = kv_head * groups + group
                        score = _dot(query[row, query_head], key, scale)
                        new_max, new_sum = _online_step(
                            score,
                            value,
                            running_max[block_row, group],
                            running_sum[block_row, group],
                            context[row, query_head],
                        )
                        running_max[block_row, group] = new_max
                        running_sum[block_row, group] = new_sum
            for block_row in range(block_rows):
                row = row_base + block_row
                for group in range(groups):
                    query_head = kv_head * groups + group
                    for channel in range(head_dim):
                        context[row, query_head, channel] = _f32(
                            context[row, query_head, channel]
                            / running_sum[block_row, group]
                        )
    return context, decodes


def test_tq4_blocked_schedule_preserves_per_output_float32_operation_order() -> None:
    legacy, legacy_decodes = _legacy_schedule(_fixtures())
    blocked, blocked_decodes = _blocked_schedule(_fixtures())
    assert np.array_equal(blocked.view(np.uint32), legacy.view(np.uint32))
    assert blocked_decodes == 52
    assert legacy_decodes == 400


def test_tq4_kernel_uses_bounded_row_gqa_reuse_without_sequence_cache() -> None:
    source = (ROOT / "device/tq_decode_attention_fused_op.cpp").read_text()
    tq4 = source[source.index("tqDecodeAttentionTq4Impl(") :]
    assert "#define TQ_ATTN_ROW_BLOCK 4" in source
    assert "#define TQ_ATTN_MAX_GQA_GROUP 64" in source
    assert tq4.index("for (uint32_t kv_head = slice;") < tq4.index(
        "for (uint32_t row_base = 0;"
    )
    assert tq4.index("for (uint32_t row_base = 0;") < tq4.index(
        "for (uint32_t token = tile;"
    )
    assert "float key[TQ_ATTN_MAX_DIM];" in tq4
    assert "float value[TQ_ATTN_MAX_DIM];" in tq4
    assert "[TQ_ATTN_TOKEN_TILE][TQ_ATTN_MAX_DIM]" not in tq4
    assert "[max_tokens]" not in tq4
    assert "tq_dot(q, key, head_dim)" in tq4
    assert "tq_pv_update(weights[block_row][group], value, head_dim, out);" in tq4
