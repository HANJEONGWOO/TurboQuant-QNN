from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Scheme = Literal["fp16", "turbo", "mixed"]
CodebookKind = Literal["lloyd-max", "uniform"]
RotationKind = Literal["dense", "wht"]


@dataclass(frozen=True)
class QuantizationConfig:
    """Configuration shared by the standalone quantizer and the HF KV cache."""

    scheme: Scheme = "turbo"
    bits: int = 4
    codebook: CodebookKind = "lloyd-max"
    rotation: RotationKind = "dense"
    seed: int = 42
    qjl: bool = False
    uniform_clip_sigma: float = 3.0
    low_bits: int = 2
    high_bits: int = 4
    # None keeps the mixed-precision split dimension-relative. An explicit
    # integer remains available for controlled experiments and old callers.
    high_channels: int | None = None

    def __post_init__(self) -> None:
        if self.scheme not in {"fp16", "turbo", "mixed"}:
            raise ValueError(f"unsupported quantization scheme: {self.scheme}")
        if not 1 <= self.bits <= 8:
            raise ValueError("bits must be in [1, 8]")
        if self.codebook not in {"lloyd-max", "uniform"}:
            raise ValueError(f"unsupported codebook: {self.codebook}")
        if self.rotation not in {"dense", "wht"}:
            raise ValueError(f"unsupported rotation: {self.rotation}")
        if self.qjl and self.bits < 2:
            raise ValueError("QJL needs at least one MSE bit plus one residual bit")
        if not 1 <= self.low_bits <= 8 or not 1 <= self.high_bits <= 8:
            raise ValueError("mixed-precision bit widths must be in [1, 8]")
        if self.high_bits < self.low_bits:
            raise ValueError("high_bits must be greater than or equal to low_bits")
        if self.high_channels is not None and self.high_channels < 0:
            raise ValueError("high_channels cannot be negative")
        if self.uniform_clip_sigma <= 0:
            raise ValueError("uniform_clip_sigma must be positive")

    def effective_bits(self, dimension: int) -> float:
        if self.scheme == "fp16":
            return 16.0
        if self.scheme == "turbo":
            return float(self.bits)
        high_channels = self.resolve_high_channels(dimension)
        low_channels = dimension - high_channels
        return (high_channels * self.high_bits + low_channels * self.low_bits) / dimension

    def resolve_high_channels(self, dimension: int) -> int:
        """Resolve the mixed-precision high group for a concrete head dimension."""

        if dimension <= 0:
            raise ValueError("dimension must be positive")
        high_channels = dimension // 4 if self.high_channels is None else self.high_channels
        if not 0 <= high_channels <= dimension:
            raise ValueError("high_channels must fit inside the vector dimension")
        return high_channels


_PRESETS: dict[str, QuantizationConfig] = {
    "fp16": QuantizationConfig(scheme="fp16"),
    "tq4-lm": QuantizationConfig(
        scheme="turbo", bits=4, codebook="lloyd-max", rotation="dense"
    ),
    # PolarQuant candidate: keep the MSE-optimal scalar codebook while using
    # the signed Walsh-Hadamard rotation intended for the accelerator path.
    "tq4-lm-wht": QuantizationConfig(
        scheme="turbo", bits=4, codebook="lloyd-max", rotation="wht"
    ),
    "tq4-uniform": QuantizationConfig(
        scheme="turbo", bits=4, codebook="uniform", rotation="wht"
    ),
    "tq2-4": QuantizationConfig(
        scheme="mixed",
        codebook="lloyd-max",
        rotation="dense",
        low_bits=2,
        high_bits=4,
    ),
    # Matched Algorithm 1 control for tq4-lm-qjl: the same 3-bit MSE stage,
    # without the additional 1-bit QJL residual correction. In a named cache
    # policy, tq4-lm-qjl applies to K while V uses the full 4-bit MSE preset.
    "tq3-lm": QuantizationConfig(
        scheme="turbo", bits=3, codebook="lloyd-max", rotation="dense"
    ),
    "tq4-lm-qjl": QuantizationConfig(
        scheme="turbo", bits=4, codebook="lloyd-max", rotation="dense", qjl=True
    ),
}


def preset(name: str) -> QuantizationConfig:
    """Return a named reference, diagnostic, or accelerator-candidate config."""

    try:
        return _PRESETS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(_PRESETS))
        raise ValueError(f"unknown preset {name!r}; choose one of: {choices}") from exc


def preset_names() -> tuple[str, ...]:
    return tuple(_PRESETS)
