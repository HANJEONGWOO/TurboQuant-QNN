from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Protocol, TypeAlias

import torch

from .codebooks import make_codebook
from .config import QuantizationConfig
from .packing import pack_bits, pack_signs, tensor_nbytes, unpack_bits, unpack_signs
from .rotations import make_rotation


_FP16_MAX = torch.finfo(torch.float16).max


class CompressedTensor(Protocol):
    shape: tuple[int, ...]

    @property
    def payload_nbytes(self) -> int: ...

    def index_select_batch(self, indices: torch.Tensor) -> CompressedTensor: ...

    def repeat_interleave_batch(self, repeats: int) -> CompressedTensor: ...

    def slice_sequence(self, start: int, stop: int) -> CompressedTensor: ...


@dataclass(frozen=True)
class Fp16Tensor:
    values: torch.Tensor
    shape: tuple[int, ...]

    @property
    def payload_nbytes(self) -> int:
        return tensor_nbytes(self.values)

    def index_select_batch(self, indices: torch.Tensor) -> Fp16Tensor:
        selected = self.values.index_select(0, indices.to(self.values.device))
        return Fp16Tensor(selected, tuple(selected.shape))

    def repeat_interleave_batch(self, repeats: int) -> Fp16Tensor:
        repeated = self.values.repeat_interleave(repeats, dim=0)
        return Fp16Tensor(repeated, tuple(repeated.shape))

    def slice_sequence(self, start: int, stop: int) -> Fp16Tensor:
        sliced = self.values[..., start:stop, :]
        return Fp16Tensor(sliced, tuple(sliced.shape))


@dataclass(frozen=True)
class PackedQuantizedTensor:
    packed_indices: torch.Tensor
    norms: torch.Tensor
    shape: tuple[int, ...]
    bits: int
    packed_qjl_signs: torch.Tensor | None = None
    residual_norms: torch.Tensor | None = None

    @property
    def payload_nbytes(self) -> int:
        return sum(
            tensor_nbytes(tensor)
            for tensor in (self.packed_indices, self.norms, self.packed_qjl_signs, self.residual_norms)
        )

    def index_select_batch(self, indices: torch.Tensor) -> PackedQuantizedTensor:
        index = indices.to(self.packed_indices.device)
        shape = (index.numel(), *self.shape[1:])
        return PackedQuantizedTensor(
            packed_indices=self.packed_indices.index_select(0, index),
            norms=self.norms.index_select(0, index),
            shape=shape,
            bits=self.bits,
            packed_qjl_signs=(
                None if self.packed_qjl_signs is None else self.packed_qjl_signs.index_select(0, index)
            ),
            residual_norms=(
                None if self.residual_norms is None else self.residual_norms.index_select(0, index)
            ),
        )

    def repeat_interleave_batch(self, repeats: int) -> PackedQuantizedTensor:
        shape = (self.shape[0] * repeats, *self.shape[1:])
        return PackedQuantizedTensor(
            packed_indices=self.packed_indices.repeat_interleave(repeats, dim=0),
            norms=self.norms.repeat_interleave(repeats, dim=0),
            shape=shape,
            bits=self.bits,
            packed_qjl_signs=(
                None
                if self.packed_qjl_signs is None
                else self.packed_qjl_signs.repeat_interleave(repeats, dim=0)
            ),
            residual_norms=(
                None if self.residual_norms is None else self.residual_norms.repeat_interleave(repeats, dim=0)
            ),
        )

    def slice_sequence(self, start: int, stop: int) -> PackedQuantizedTensor:
        shape = (*self.shape[:-2], stop - start, self.shape[-1])
        return PackedQuantizedTensor(
            packed_indices=self.packed_indices[..., start:stop, :],
            norms=self.norms[..., start:stop],
            shape=shape,
            bits=self.bits,
            packed_qjl_signs=(
                None if self.packed_qjl_signs is None else self.packed_qjl_signs[..., start:stop, :]
            ),
            residual_norms=(
                None if self.residual_norms is None else self.residual_norms[..., start:stop]
            ),
        )


@dataclass(frozen=True)
class MixedQuantizedTensor:
    high: PackedQuantizedTensor
    low: PackedQuantizedTensor
    shape: tuple[int, ...]

    @property
    def payload_nbytes(self) -> int:
        return self.high.payload_nbytes + self.low.payload_nbytes

    def index_select_batch(self, indices: torch.Tensor) -> MixedQuantizedTensor:
        shape = (indices.numel(), *self.shape[1:])
        return MixedQuantizedTensor(
            high=self.high.index_select_batch(indices),
            low=self.low.index_select_batch(indices),
            shape=shape,
        )

    def repeat_interleave_batch(self, repeats: int) -> MixedQuantizedTensor:
        shape = (self.shape[0] * repeats, *self.shape[1:])
        return MixedQuantizedTensor(
            high=self.high.repeat_interleave_batch(repeats),
            low=self.low.repeat_interleave_batch(repeats),
            shape=shape,
        )

    def slice_sequence(self, start: int, stop: int) -> MixedQuantizedTensor:
        shape = (*self.shape[:-2], stop - start, self.shape[-1])
        return MixedQuantizedTensor(
            high=self.high.slice_sequence(start, stop),
            low=self.low.slice_sequence(start, stop),
            shape=shape,
        )


CompressedValue: TypeAlias = Fp16Tensor | PackedQuantizedTensor | MixedQuantizedTensor


class Quantizer(Protocol):
    dimension: int

    def quantize(self, values: torch.Tensor) -> CompressedValue: ...

    def dequantize(self, compressed: CompressedValue) -> torch.Tensor: ...

    @property
    def static_nbytes(self) -> int: ...


class Fp16Quantizer:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension

    @torch.no_grad()
    def quantize(self, values: torch.Tensor) -> Fp16Tensor:
        _validate_values(values, self.dimension)
        stored = (
            values.detach()
            .to(device="cpu", dtype=torch.float32)
            .clamp(min=-_FP16_MAX, max=_FP16_MAX)
            .to(torch.float16)
            .contiguous()
        )
        return Fp16Tensor(values=stored, shape=tuple(values.shape))

    @torch.no_grad()
    def dequantize(self, compressed: CompressedValue) -> torch.Tensor:
        if not isinstance(compressed, Fp16Tensor):
            raise TypeError("Fp16Quantizer received a non-FP16 payload")
        return compressed.values.to(torch.float32)

    @property
    def static_nbytes(self) -> int:
        return 0


class QJL:
    """Low-variance one-bit residual transform with an orthogonal projection."""

    def __init__(self, dimension: int, seed: int) -> None:
        self.dimension = dimension
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        gaussian = torch.randn(
            dimension, dimension, generator=generator, dtype=torch.float64, device="cpu"
        )
        projection, upper = torch.linalg.qr(gaussian)
        diagonal_signs = torch.where(torch.diagonal(upper) < 0, -1.0, 1.0)
        self.projection = (
            (projection * diagonal_signs.unsqueeze(0)).to(torch.float32).contiguous()
        )

    def signs(self, unit_vectors: torch.Tensor) -> torch.Tensor:
        return unit_vectors @ self.projection.T >= 0

    def reconstruct(self, positive: torch.Tensor, residual_norms: torch.Tensor) -> torch.Tensor:
        signs = torch.where(positive, 1.0, -1.0)
        coefficient = math.sqrt(math.pi / 2.0) / math.sqrt(self.dimension)
        return coefficient * (signs @ self.projection) * residual_norms

    @property
    def static_nbytes(self) -> int:
        return tensor_nbytes(self.projection)


class TurboQuantizer:
    """Algorithm 1 with an optional low-variance orthogonal QJL residual."""

    def __init__(self, dimension: int, config: QuantizationConfig, seed: int | None = None) -> None:
        if config.scheme != "turbo":
            raise ValueError("TurboQuantizer requires scheme='turbo'")
        self.dimension = dimension
        self.config = config
        self.seed = config.seed if seed is None else seed
        self.mse_bits = config.bits - int(config.qjl)
        self.rotation = make_rotation(config.rotation, dimension, self.seed)
        self.codebook = make_codebook(
            config.codebook,
            dimension,
            self.mse_bits,
            uniform_clip_sigma=config.uniform_clip_sigma,
        )
        self.boundaries = ((self.codebook[:-1] + self.codebook[1:]) * 0.5).contiguous()
        self.qjl = QJL(dimension, self.seed + 10_000) if config.qjl else None

    @torch.no_grad()
    def quantize(self, values: torch.Tensor) -> PackedQuantizedTensor:
        _validate_values(values, self.dimension)
        _require_cpu(values)
        original_shape = tuple(values.shape)
        flat = values.detach().reshape(-1, self.dimension).to(torch.float32)
        norms = torch.linalg.vector_norm(flat, dim=-1, keepdim=True)
        unit = torch.where(norms > 1e-12, flat / norms.clamp_min(1e-12), torch.zeros_like(flat))

        rotated = self.rotation.forward(unit)
        indices = torch.bucketize(rotated, self.boundaries).to(torch.int64)
        packed_indices = pack_bits(indices, self.mse_bits).reshape(*original_shape[:-1], -1)

        packed_qjl_signs = None
        residual_norms = None
        if self.qjl is not None:
            reconstructed_unit = self.rotation.inverse(self.codebook[indices])
            residual = unit - reconstructed_unit
            gamma = torch.linalg.vector_norm(residual, dim=-1, keepdim=True)
            residual_unit = torch.where(
                gamma > 1e-12, residual / gamma.clamp_min(1e-12), torch.zeros_like(residual)
            )
            positive = self.qjl.signs(residual_unit)
            packed_qjl_signs = pack_signs(positive).reshape(*original_shape[:-1], -1)
            residual_norms = _store_fp16_norms(
                gamma.squeeze(-1).reshape(*original_shape[:-1])
            )

        return PackedQuantizedTensor(
            packed_indices=packed_indices,
            norms=_store_fp16_norms(norms.squeeze(-1).reshape(*original_shape[:-1])),
            shape=original_shape,
            bits=self.mse_bits,
            packed_qjl_signs=packed_qjl_signs,
            residual_norms=residual_norms,
        )

    @torch.no_grad()
    def dequantize(self, compressed: CompressedValue) -> torch.Tensor:
        if not isinstance(compressed, PackedQuantizedTensor):
            raise TypeError("TurboQuantizer received an incompatible payload")
        if compressed.shape[-1] != self.dimension or compressed.bits != self.mse_bits:
            raise ValueError("payload shape or bit width does not match this quantizer")

        indices = unpack_bits(compressed.packed_indices, self.mse_bits, self.dimension).reshape(
            -1, self.dimension
        )
        reconstructed_unit = self.rotation.inverse(self.codebook[indices])

        if self.qjl is not None:
            if compressed.packed_qjl_signs is None or compressed.residual_norms is None:
                raise ValueError("QJL payload is missing signs or residual norms")
            positive = unpack_signs(compressed.packed_qjl_signs, self.dimension).reshape(
                -1, self.dimension
            )
            gamma = compressed.residual_norms.reshape(-1, 1).to(torch.float32)
            reconstructed_unit = reconstructed_unit + self.qjl.reconstruct(positive, gamma)

        norms = compressed.norms.reshape(-1, 1).to(torch.float32)
        return (reconstructed_unit * norms).reshape(compressed.shape)

    @property
    def static_nbytes(self) -> int:
        return (
            self.rotation.static_nbytes
            + tensor_nbytes(self.codebook)
            + tensor_nbytes(self.boundaries)
            + (0 if self.qjl is None else self.qjl.static_nbytes)
        )


class MixedPrecisionQuantizer:
    """Two independent TurboQuant instances over fixed high/low-magnitude channels."""

    def __init__(self, dimension: int, config: QuantizationConfig, seed: int | None = None) -> None:
        if config.scheme != "mixed":
            raise ValueError("MixedPrecisionQuantizer requires scheme='mixed'")
        high_channels = config.resolve_high_channels(dimension)
        if not 3 <= high_channels <= dimension - 3:
            raise ValueError("mixed precision needs at least three high and three low channels")

        self.dimension = dimension
        # Store the resolved count because every compressed chunk in this
        # quantizer instance must use one stable high/low payload layout.
        self.config = replace(config, high_channels=high_channels)
        self.high_channels = high_channels
        self.seed = config.seed if seed is None else seed
        self.high_indices: torch.Tensor | None = None
        self.low_indices: torch.Tensor | None = None
        self._layout_frozen = False

        high_config = replace(self.config, scheme="turbo", bits=config.high_bits)
        low_config = replace(self.config, scheme="turbo", bits=config.low_bits)
        self.high_quantizer = TurboQuantizer(high_channels, high_config, self.seed)
        self.low_quantizer = TurboQuantizer(
            dimension - high_channels, low_config, self.seed + 1
        )

    def set_outlier_indices(self, indices: torch.Tensor) -> None:
        """Set an offline-calibrated layout before the first payload is encoded."""

        if self._layout_frozen:
            raise RuntimeError("outlier channel layout is frozen after the first quantize call")
        indices = indices.detach().to(device="cpu", dtype=torch.int64).flatten().sort().values
        if indices.numel() != self.high_channels:
            raise ValueError(f"expected {self.high_channels} outlier indices")
        if indices.numel() and (indices[0].item() < 0 or indices[-1].item() >= self.dimension):
            raise ValueError("outlier index is outside the vector dimension")
        if torch.unique(indices).numel() != indices.numel():
            raise ValueError("outlier indices must be unique")
        mask = torch.ones(self.dimension, dtype=torch.bool)
        mask[indices] = False
        self.high_indices = indices
        self.low_indices = torch.arange(self.dimension, dtype=torch.int64)[mask]

    def _calibrate_if_needed(self, values: torch.Tensor) -> None:
        if self.high_indices is not None:
            return
        # The first chunk is a one-shot calibration and is assumed to represent
        # later tokens. Freezing is required: already packed high/low payloads
        # can only be decoded with the exact channel layout used to encode them.
        # Call set_outlier_indices() first when offline calibration is available.
        flat = values.detach().reshape(-1, self.dimension).to(torch.float32)
        magnitude = flat.abs().mean(dim=0)
        indices = torch.topk(magnitude, self.high_channels).indices
        self.set_outlier_indices(indices)

    def calibrate(self, values: torch.Tensor) -> None:
        """Calibrate the channel layout without encoding a payload."""

        _validate_values(values, self.dimension)
        _require_cpu(values)
        self._calibrate_if_needed(values)

    @torch.no_grad()
    def quantize(self, values: torch.Tensor) -> MixedQuantizedTensor:
        _validate_values(values, self.dimension)
        _require_cpu(values)
        self._calibrate_if_needed(values)
        assert self.high_indices is not None and self.low_indices is not None
        high = self.high_quantizer.quantize(values.index_select(-1, self.high_indices))
        low = self.low_quantizer.quantize(values.index_select(-1, self.low_indices))
        self._layout_frozen = True
        return MixedQuantizedTensor(high=high, low=low, shape=tuple(values.shape))

    @torch.no_grad()
    def dequantize(self, compressed: CompressedValue) -> torch.Tensor:
        if not isinstance(compressed, MixedQuantizedTensor):
            raise TypeError("MixedPrecisionQuantizer received an incompatible payload")
        if self.high_indices is None or self.low_indices is None:
            raise RuntimeError("outlier channels have not been calibrated")
        result = torch.empty(compressed.shape, dtype=torch.float32, device="cpu")
        result[..., self.high_indices] = self.high_quantizer.dequantize(compressed.high)
        result[..., self.low_indices] = self.low_quantizer.dequantize(compressed.low)
        return result

    @property
    def static_nbytes(self) -> int:
        index_bytes = (
            0
            if self.high_indices is None
            else tensor_nbytes(self.high_indices) + tensor_nbytes(self.low_indices)
        )
        return self.high_quantizer.static_nbytes + self.low_quantizer.static_nbytes + index_bytes


def build_quantizer(
    dimension: int, config: QuantizationConfig, seed: int | None = None
) -> Fp16Quantizer | TurboQuantizer | MixedPrecisionQuantizer:
    if config.scheme == "fp16":
        return Fp16Quantizer(dimension)
    if config.scheme == "turbo":
        return TurboQuantizer(dimension, config, seed)
    if config.scheme == "mixed":
        return MixedPrecisionQuantizer(dimension, config, seed)
    raise ValueError(f"unsupported scheme: {config.scheme}")


def _validate_values(values: torch.Tensor, dimension: int) -> None:
    if values.ndim < 2:
        raise ValueError("expected vectors with at least one leading dimension")
    if values.shape[-1] != dimension:
        raise ValueError(f"last dimension is {values.shape[-1]}, expected {dimension}")
    if not values.is_floating_point():
        raise TypeError("TurboQuant input must be floating point")
    if not torch.isfinite(values).all():
        raise ValueError("TurboQuant input must contain only finite values")


def _require_cpu(values: torch.Tensor) -> None:
    if values.device.type != "cpu":
        raise ValueError("phase-1 reference quantizers intentionally support CPU tensors only")


def _store_fp16_norms(norms: torch.Tensor) -> torch.Tensor:
    """Store non-negative norms without allowing FP16 overflow to create infinities."""

    return torch.nan_to_num(norms, nan=0.0, posinf=_FP16_MAX, neginf=0.0).clamp(
        min=0.0, max=_FP16_MAX
    ).to(torch.float16)
