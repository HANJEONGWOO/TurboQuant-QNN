from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch


def is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


class Rotation(ABC):
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension

    @abstractmethod
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    @abstractmethod
    def static_nbytes(self) -> int:
        raise NotImplementedError


class DenseRandomRotation(Rotation):
    """Paper-faithful Haar random orthogonal transform generated with QR."""

    def __init__(self, dimension: int, seed: int) -> None:
        super().__init__(dimension)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        gaussian = torch.randn(dimension, dimension, generator=generator, dtype=torch.float64)
        q, r = torch.linalg.qr(gaussian)
        signs = torch.where(torch.diagonal(r) < 0, -1.0, 1.0)
        q = q * signs.unsqueeze(0)
        self.matrix = q.to(torch.float32).contiguous()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values @ self.matrix.T

    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        return values @ self.matrix

    @property
    def static_nbytes(self) -> int:
        return self.matrix.numel() * self.matrix.element_size()


def normalized_fwht(values: torch.Tensor) -> torch.Tensor:
    """Apply an orthonormal Walsh-Hadamard transform on the last axis."""

    dimension = values.shape[-1]
    if not is_power_of_two(dimension):
        raise ValueError(f"FWHT dimension must be a power of two, got {dimension}")

    result = values.clone()
    half = 1
    while half < dimension:
        blocks = result.reshape(*result.shape[:-1], -1, 2 * half)
        left = blocks[..., :half].clone()
        right = blocks[..., half:].clone()
        blocks[..., :half] = left + right
        blocks[..., half:] = left - right
        result = blocks.reshape_as(result)
        half *= 2
    return result * (1.0 / math.sqrt(dimension))


class SignedHadamardRotation(Rotation):
    """NPU-oriented D2 * H * D1 transform with a cheap exact inverse."""

    def __init__(self, dimension: int, seed: int) -> None:
        if not is_power_of_two(dimension):
            raise ValueError(f"signed WHT requires a power-of-two dimension, got {dimension}")
        super().__init__(dimension)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        self.signs_in = (
            torch.randint(0, 2, (dimension,), generator=generator, dtype=torch.int64).to(torch.float32) * 2 - 1
        )
        self.signs_out = (
            torch.randint(0, 2, (dimension,), generator=generator, dtype=torch.int64).to(torch.float32) * 2 - 1
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return normalized_fwht(values * self.signs_in) * self.signs_out

    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        return normalized_fwht(values * self.signs_out) * self.signs_in

    @property
    def static_nbytes(self) -> int:
        return (self.signs_in.numel() + self.signs_out.numel()) * self.signs_in.element_size()


def make_rotation(kind: str, dimension: int, seed: int) -> Rotation:
    if kind == "dense":
        return DenseRandomRotation(dimension, seed)
    if kind == "wht":
        return SignedHadamardRotation(dimension, seed)
    raise ValueError(f"unsupported rotation: {kind}")

