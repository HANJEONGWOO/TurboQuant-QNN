from __future__ import annotations

import torch


def packed_width(value_count: int, bits: int) -> int:
    if value_count < 0:
        raise ValueError("value_count cannot be negative")
    if not 1 <= bits <= 8:
        raise ValueError("bits must be in [1, 8]")
    return (value_count * bits + 7) // 8


def pack_bits(values: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned integer values along the last axis, least-significant bit first."""

    if not 1 <= bits <= 8:
        raise ValueError("bits must be in [1, 8]")
    if values.ndim == 0:
        raise ValueError("values must have at least one dimension")

    values_i64 = values.to(torch.int64)
    if values_i64.numel() and (values_i64.min().item() < 0 or values_i64.max().item() >= (1 << bits)):
        raise ValueError(f"values do not fit in {bits} bits")

    value_count = values.shape[-1]
    rows = values_i64.reshape(-1, value_count)
    packed = torch.zeros(
        rows.shape[0], packed_width(value_count, bits), dtype=torch.uint8, device=values.device
    )

    for index in range(value_count):
        bit_offset = index * bits
        byte_index = bit_offset // 8
        shift = bit_offset % 8
        value = rows[:, index]
        packed[:, byte_index] |= ((value << shift) & 0xFF).to(torch.uint8)
        spill = shift + bits - 8
        if spill > 0:
            packed[:, byte_index + 1] |= (value >> (bits - spill)).to(torch.uint8)

    return packed.reshape(*values.shape[:-1], packed.shape[-1]).contiguous()


def unpack_bits(packed: torch.Tensor, bits: int, value_count: int) -> torch.Tensor:
    """Inverse of :func:`pack_bits`, returning int64 indices."""

    expected_width = packed_width(value_count, bits)
    if packed.shape[-1] != expected_width:
        raise ValueError(f"packed width is {packed.shape[-1]}, expected {expected_width}")

    rows = packed.to(torch.int64).reshape(-1, expected_width)
    values = torch.empty(rows.shape[0], value_count, dtype=torch.int64, device=packed.device)
    mask = (1 << bits) - 1

    for index in range(value_count):
        bit_offset = index * bits
        byte_index = bit_offset // 8
        shift = bit_offset % 8
        value = rows[:, byte_index] >> shift
        if shift + bits > 8:
            value |= rows[:, byte_index + 1] << (8 - shift)
        values[:, index] = value & mask

    return values.reshape(*packed.shape[:-1], value_count)


def pack_signs(positive: torch.Tensor) -> torch.Tensor:
    return pack_bits(positive.to(torch.int64), 1)


def unpack_signs(packed: torch.Tensor, value_count: int) -> torch.Tensor:
    return unpack_bits(packed, 1, value_count).to(torch.bool)


def tensor_nbytes(tensor: torch.Tensor | None) -> int:
    if tensor is None:
        return 0
    return tensor.numel() * tensor.element_size()

