"""Device KV allocation layout and inspection helpers."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path


DEVICE_KV_MAGIC = b"TQKVDV2\0"
DEVICE_KV_VERSION = 2
DEVICE_KV_HEADER_BYTES = 256
DEVICE_KV_LAYER_STATE_BYTES = 64
DEVICE_KV_ALIGNMENT = 64
_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1

QNN_DATATYPE_FLOAT_16 = 0x0216
QNN_DATATYPE_FLOAT_32 = 0x0232
QNN_DATATYPE_UFIXED_POINT_16 = 0x0416

_HEADER_STRUCT = struct.Struct("<8s16I11Q32s64s")
_LAYER_STATE_STRUCT = struct.Struct("<IIQ48s")
assert _HEADER_STRUCT.size == DEVICE_KV_HEADER_BYTES
assert _LAYER_STATE_STRUCT.size == DEVICE_KV_LAYER_STATE_BYTES


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & -alignment


@dataclass(frozen=True)
class DeviceKVLayout:
    """Fixed Phase-2 ABI for the S26 CPU-owned TurboQuant KV allocation.

    The QNN projection boundary is physically dense ``[B,S,H,D]``.  The CPU
    reads it as a logical ``[B,H,S,D]`` strided view, so no transpose buffer is
    materialized.  Packed cache planes are fixed-capacity and head-major:
    ``[layer,kv_head,token,packed_channel]``.
    """

    num_layers: int
    num_kv_heads: int
    head_dim: int
    max_tokens: int
    batch_size: int = 1
    alignment: int = DEVICE_KV_ALIGNMENT

    def __post_init__(self) -> None:
        for name in ("num_layers", "num_kv_heads", "head_dim", "max_tokens"):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            if value > _UINT32_MAX:
                raise ValueError(f"{name} must fit in the uint32 device ABI")
        if self.batch_size != 1:
            raise ValueError("Phase-2 device KV ABI currently supports batch_size=1 only")
        if self.head_dim & (self.head_dim - 1):
            raise ValueError("tq4-lm-wht requires head_dim to be a power of two")
        if self.alignment != DEVICE_KV_ALIGNMENT:
            raise ValueError("tqkv-device-v2 alignment is fixed at 64 bytes")
        if self.total_bytes > _UINT64_MAX:
            raise ValueError("device KV allocation geometry exceeds the uint64 ABI")

    @property
    def packed_width(self) -> int:
        return self.head_dim // 2

    @property
    def layer_state_offset(self) -> int:
        return DEVICE_KV_HEADER_BYTES

    @property
    def index_head_stride(self) -> int:
        return _align_up(self.max_tokens * self.packed_width, self.alignment)

    @property
    def index_layer_stride(self) -> int:
        return self.num_kv_heads * self.index_head_stride

    @property
    def norm_head_stride(self) -> int:
        return _align_up(self.max_tokens * 2, self.alignment)

    @property
    def norm_layer_stride(self) -> int:
        return self.num_kv_heads * self.norm_head_stride

    @property
    def key_indices_offset(self) -> int:
        states_end = self.layer_state_offset + self.num_layers * DEVICE_KV_LAYER_STATE_BYTES
        return _align_up(states_end, self.alignment)

    @property
    def key_norms_offset(self) -> int:
        end = self.key_indices_offset + self.num_layers * self.index_layer_stride
        return _align_up(end, self.alignment)

    @property
    def value_indices_offset(self) -> int:
        end = self.key_norms_offset + self.num_layers * self.norm_layer_stride
        return _align_up(end, self.alignment)

    @property
    def value_norms_offset(self) -> int:
        end = self.value_indices_offset + self.num_layers * self.index_layer_stride
        return _align_up(end, self.alignment)

    @property
    def total_bytes(self) -> int:
        end = self.value_norms_offset + self.num_layers * self.norm_layer_stride
        return _align_up(end, self.alignment)

    def index_offset(
        self, *, key: bool, layer: int, head: int, token: int, channel: int = 0
    ) -> int:
        self._validate_coordinate(layer=layer, head=head, token=token, channel=channel)
        plane = self.key_indices_offset if key else self.value_indices_offset
        return (
            plane
            + layer * self.index_layer_stride
            + head * self.index_head_stride
            + token * self.packed_width
            + channel // 2
        )

    def norm_offset(self, *, key: bool, layer: int, head: int, token: int) -> int:
        self._validate_coordinate(layer=layer, head=head, token=token, channel=0)
        plane = self.key_norms_offset if key else self.value_norms_offset
        return (
            plane
            + layer * self.norm_layer_stride
            + head * self.norm_head_stride
            + token * 2
        )

    def _validate_coordinate(self, *, layer: int, head: int, token: int, channel: int) -> None:
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} is outside [0,{self.num_layers})")
        if not 0 <= head < self.num_kv_heads:
            raise IndexError(f"head {head} is outside [0,{self.num_kv_heads})")
        if not 0 <= token < self.max_tokens:
            raise IndexError(f"token {token} is outside [0,{self.max_tokens})")
        if not 0 <= channel < self.head_dim:
            raise IndexError(f"channel {channel} is outside [0,{self.head_dim})")

    def projection_strides_bytes(
        self, *, sequence: int, heads: int, element_bytes: int
    ) -> dict[str, list[int]]:
        if sequence <= 0 or heads <= 0 or element_bytes <= 0:
            raise ValueError("projection shape and element size must be positive")
        channel = element_bytes
        head = self.head_dim * channel
        token = heads * head
        batch = sequence * token
        return {
            "physical_bshd": [batch, token, head, channel],
            "logical_bhsd_view": [batch, head, token, channel],
        }

    def to_manifest(self, *, layer_index: int | None = None) -> dict[str, object]:
        """Describe the fixed allocation, optionally binding one invocation layer.

        ``layer_index`` is deliberately optional: it is an execution argument,
        not part of the multi-layer cache geometry.  The one-layer Phase-2B
        harness records it for convenience, while the full-model ABI omits it so
        every decoder layer shares one geometry hash.
        """

        if layer_index is not None and not 0 <= layer_index < self.num_layers:
            raise ValueError(f"layer_index {layer_index} is outside the allocation")
        manifest: dict[str, object] = {
            "name": "tqkv-device-v2",
            "version": DEVICE_KV_VERSION,
            "owner": "S26_CPU",
            "allocation": "MAP_SHARED fixed-capacity file",
            "batch_size": self.batch_size,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "max_tokens": self.max_tokens,
            "alignment_bytes": self.alignment,
            "header_bytes": DEVICE_KV_HEADER_BYTES,
            "layer_state_bytes": DEVICE_KV_LAYER_STATE_BYTES,
            "projection": {
                "qnn_native_dtype": "QNN_DATATYPE_UFIXED_POINT_16",
                "qnn_native_dtype_value": QNN_DATATYPE_UFIXED_POINT_16,
                "bridge_dtype": "QNN_DATATYPE_FLOAT_32",
                "bridge_dtype_value": QNN_DATATYPE_FLOAT_32,
                "bridge_element_bytes": 4,
                "physical_order": "BSHD",
                "logical_cache_view_order": "BHSD",
                "mapping": "zero-copy strided view",
                "transport": "qnn-net-run default dequantized output file",
                "transport_file_alignment_bytes": 1,
                "qnn_client_buffer_alignment": "opaque to the qnn-net-run file bridge",
            },
            "packed_cache": {
                "order": "LHTC",
                "index_dtype": "uint4 packed in uint8, even channel in low nibble",
                "norm_dtype": "IEEE_FP16_LE",
                "packed_width": self.packed_width,
                "layer_state_offset": self.layer_state_offset,
                "key_indices_offset": self.key_indices_offset,
                "key_norms_offset": self.key_norms_offset,
                "value_indices_offset": self.value_indices_offset,
                "value_norms_offset": self.value_norms_offset,
                "index_token_stride": self.packed_width,
                "index_head_stride": self.index_head_stride,
                "index_layer_stride": self.index_layer_stride,
                "norm_token_stride": 2,
                "norm_head_stride": self.norm_head_stride,
                "norm_layer_stride": self.norm_layer_stride,
                "total_bytes": self.total_bytes,
            },
        }
        if layer_index is not None:
            manifest["active_layer"] = layer_index
        return manifest


def inspect_device_kv_cache(
    path: str | Path, descriptor: dict[str, object]
) -> dict[str, object]:
    """Validate a device-produced mmap cache against its manifest descriptor."""

    path = Path(path)
    with path.open("rb") as stream:
        header_raw = stream.read(DEVICE_KV_HEADER_BYTES)
        if len(header_raw) != DEVICE_KV_HEADER_BYTES:
            raise ValueError("truncated device KV cache header")
        values = _HEADER_STRUCT.unpack(header_raw)
        layer_state_offset = values[17]
        stream.seek(layer_state_offset)
        states = []
        for layer in range(int(descriptor["num_layers"])):
            state_raw = stream.read(DEVICE_KV_LAYER_STATE_BYTES)
            if len(state_raw) != DEVICE_KV_LAYER_STATE_BYTES:
                raise ValueError(f"truncated device KV cache state for layer {layer}")
            states.append(_LAYER_STATE_STRUCT.unpack(state_raw))

    packed = descriptor["packed_cache"]
    expected = {
        "magic": DEVICE_KV_MAGIC,
        "version": int(descriptor["version"]),
        "header_bytes": int(descriptor["header_bytes"]),
        "alignment": int(descriptor["alignment_bytes"]),
        "flags": 0x3,
        "batch_size": int(descriptor["batch_size"]),
        "num_layers": int(descriptor["num_layers"]),
        "num_kv_heads": int(descriptor["num_kv_heads"]),
        "head_dim": int(descriptor["head_dim"]),
        "max_tokens": int(descriptor["max_tokens"]),
        "packed_width": int(packed["packed_width"]),
        "projection_dtype": QNN_DATATYPE_UFIXED_POINT_16,
        "norm_dtype": QNN_DATATYPE_FLOAT_16,
        "index_bits": 4,
        "projection_layout": 1,
        "cache_layout": 2,
        "layer_state_offset": int(packed["layer_state_offset"]),
        "key_indices_offset": int(packed["key_indices_offset"]),
        "key_norms_offset": int(packed["key_norms_offset"]),
        "value_indices_offset": int(packed["value_indices_offset"]),
        "value_norms_offset": int(packed["value_norms_offset"]),
        "index_head_stride": int(packed["index_head_stride"]),
        "index_layer_stride": int(packed["index_layer_stride"]),
        "norm_head_stride": int(packed["norm_head_stride"]),
        "norm_layer_stride": int(packed["norm_layer_stride"]),
        "total_bytes": int(packed["total_bytes"]),
        "abi_id": str(descriptor["abi_id"]),
    }
    actual = {
        "magic": values[0],
        "version": values[1],
        "header_bytes": values[2],
        "alignment": values[3],
        "flags": values[4],
        "batch_size": values[5],
        "num_layers": values[6],
        "num_kv_heads": values[7],
        "head_dim": values[8],
        "max_tokens": values[9],
        "packed_width": values[10],
        "projection_dtype": values[11],
        "norm_dtype": values[12],
        "index_bits": values[13],
        "projection_layout": values[14],
        "cache_layout": values[15],
        "layer_state_offset": values[17],
        "key_indices_offset": values[18],
        "key_norms_offset": values[19],
        "value_indices_offset": values[20],
        "value_norms_offset": values[21],
        "index_head_stride": values[22],
        "index_layer_stride": values[23],
        "norm_head_stride": values[24],
        "norm_layer_stride": values[25],
        "total_bytes": values[26],
        "abi_id": values[28].hex(),
    }
    if actual != expected:
        differences = {
            key: {"expected": expected[key], "actual": actual[key]}
            for key in expected
            if expected[key] != actual[key]
        }
        raise ValueError(f"device KV cache header mismatch: {differences}")
    if path.stat().st_size != expected["total_bytes"]:
        raise ValueError(
            f"device KV cache file is {path.stat().st_size} bytes, expected {expected['total_bytes']}"
        )
    alignment = expected["alignment"]
    for name in (
        "layer_state_offset",
        "key_indices_offset",
        "key_norms_offset",
        "value_indices_offset",
        "value_norms_offset",
        "total_bytes",
    ):
        if actual[name] % alignment:
            raise ValueError(f"{name}={actual[name]} is not {alignment}-byte aligned")
    header_generation = values[27]
    for layer, state in enumerate(states):
        committed_tokens, reserved, layer_generation, reserved_bytes = state
        if committed_tokens > expected["max_tokens"]:
            raise ValueError(
                f"layer {layer} committed_tokens={committed_tokens} exceeds "
                f"max_tokens={expected['max_tokens']}"
            )
        if layer_generation > header_generation:
            raise ValueError(
                f"layer {layer} generation={layer_generation} exceeds "
                f"header generation={header_generation}"
            )
        if reserved != 0 or any(reserved_bytes):
            raise ValueError(f"layer {layer} has non-zero reserved state bytes")
    if values[16] != 0 or any(values[29]):
        raise ValueError("device KV cache header has non-zero reserved fields")
    serialized = {**actual, "magic": actual["magic"].rstrip(b"\0").decode("ascii")}
    return {
        **serialized,
        "header_generation": header_generation,
        "sequence_lengths": [state[0] for state in states],
        "layer_generations": [state[2] for state in states],
        "file_bytes": path.stat().st_size,
    }
