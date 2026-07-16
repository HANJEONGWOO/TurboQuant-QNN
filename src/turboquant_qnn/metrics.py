from __future__ import annotations

import torch
import torch.nn.functional as functional


def reconstruction_metrics(original: torch.Tensor, reconstructed: torch.Tensor) -> dict[str, float]:
    original_f = original.to(torch.float32).reshape(-1, original.shape[-1])
    reconstructed_f = reconstructed.to(torch.float32).reshape(-1, reconstructed.shape[-1])
    errors = original_f - reconstructed_f
    mse_per_vector = errors.square().sum(dim=-1)
    cosine = functional.cosine_similarity(original_f, reconstructed_f, dim=-1)
    relative_l2 = torch.linalg.vector_norm(errors, dim=-1) / torch.linalg.vector_norm(
        original_f, dim=-1
    ).clamp_min(1e-12)
    return {
        "mse": mse_per_vector.mean().item(),
        "cosine": cosine.mean().item(),
        "relative_l2": relative_l2.mean().item(),
    }


def inner_product_metrics(
    queries: torch.Tensor, original: torch.Tensor, reconstructed: torch.Tensor
) -> dict[str, float]:
    queries_f = queries.to(torch.float32).reshape(-1, queries.shape[-1])
    original_f = original.to(torch.float32).reshape(-1, original.shape[-1])
    reconstructed_f = reconstructed.to(torch.float32).reshape(-1, reconstructed.shape[-1])
    expected = queries_f @ original_f.T
    actual = queries_f @ reconstructed_f.T
    error = actual - expected
    return {
        "ip_bias": error.mean().item(),
        "ip_mse": error.square().mean().item(),
        "ip_max_abs": error.abs().max().item(),
    }

