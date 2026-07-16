from __future__ import annotations

import math
from functools import lru_cache

import torch


def _validate(dimension: int, bits: int) -> None:
    if dimension < 3:
        raise ValueError("TurboQuant's hypersphere codebook requires dimension >= 3")
    if not 1 <= bits <= 8:
        raise ValueError("bits must be in [1, 8]")


@lru_cache(maxsize=64)
def _lloyd_max_values(dimension: int, bits: int) -> tuple[float, ...]:
    """Numerically solve the paper's one-dimensional continuous k-means problem."""

    _validate(dimension, bits)
    levels = 1 << bits
    grid_size = 32_769
    epsilon = 1e-7
    grid = torch.linspace(-1.0 + epsilon, 1.0 - epsilon, grid_size, dtype=torch.float64)

    log_coefficient = (
        torch.lgamma(torch.tensor(dimension / 2.0, dtype=torch.float64))
        - 0.5 * math.log(math.pi)
        - torch.lgamma(torch.tensor((dimension - 1) / 2.0, dtype=torch.float64))
    )
    log_density = log_coefficient + ((dimension - 3) / 2.0) * torch.log1p(-(grid * grid))
    weights = torch.exp(log_density - log_density.max())
    weights /= weights.sum()

    cumulative = torch.cumsum(weights, dim=0)
    targets = (torch.arange(levels, dtype=torch.float64) + 0.5) / levels
    initial_indices = torch.searchsorted(cumulative, targets).clamp(max=grid_size - 1)
    centroids = grid[initial_indices]

    for _ in range(256):
        boundaries = (centroids[:-1] + centroids[1:]) * 0.5
        assignments = torch.bucketize(grid, boundaries)
        masses = torch.zeros(levels, dtype=torch.float64)
        weighted_sums = torch.zeros(levels, dtype=torch.float64)
        masses.scatter_add_(0, assignments, weights)
        weighted_sums.scatter_add_(0, assignments, weights * grid)
        updated = torch.where(masses > 0, weighted_sums / masses, centroids)
        updated = 0.5 * (updated - updated.flip(0))
        if torch.max(torch.abs(updated - centroids)).item() < 1e-12:
            centroids = updated
            break
        centroids = updated

    return tuple(float(value) for value in centroids)


def lloyd_max_codebook(dimension: int, bits: int) -> torch.Tensor:
    return torch.tensor(_lloyd_max_values(dimension, bits), dtype=torch.float32)


def uniform_codebook(dimension: int, bits: int, clip_sigma: float = 3.0) -> torch.Tensor:
    _validate(dimension, bits)
    if clip_sigma <= 0:
        raise ValueError("clip_sigma must be positive")
    levels = 1 << bits
    clip = clip_sigma / math.sqrt(dimension)
    return torch.linspace(-clip, clip, levels, dtype=torch.float32)


def make_codebook(kind: str, dimension: int, bits: int, uniform_clip_sigma: float = 3.0) -> torch.Tensor:
    if kind == "lloyd-max":
        return lloyd_max_codebook(dimension, bits)
    if kind == "uniform":
        return uniform_codebook(dimension, bits, uniform_clip_sigma)
    raise ValueError(f"unsupported codebook: {kind}")
