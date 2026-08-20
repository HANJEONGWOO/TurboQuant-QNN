"""Shared activation and KV layout contracts."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SharedKVLayout:
    """The K/V tensor-layout contract shared by the HTP projection graph and the
    CPU TurboQuant attention/cache.

    Two boundaries are defined so the accelerator output and the CPU cache input
    stay interchangeable:

    * **projection boundary** -- the raw ``k_proj``/``v_proj`` output, shaped
      ``[batch, seq, num_kv_heads * head_dim]``.  The feature axis is head-major:
      feature index ``h * head_dim + d`` holds head ``h`` channel ``d``.
    * **cache boundary** -- the tensor handed to ``TurboQuantCache`` after the
      standard reshape/transpose, shaped ``[batch, num_kv_heads, seq, head_dim]``.

    ``reshape_projection_to_cache`` is the single mapping between the two; both
    the HTP graph and the CPU path must agree on it for a shared KV buffer.  The
    cache boundary is a strided view of the projection allocation, not a dense
    transpose allocation.
    """

    num_kv_heads: int
    head_dim: int

    def __post_init__(self) -> None:
        if self.num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be positive")
        if self.head_dim <= 0:
            raise ValueError("head_dim must be positive")

    @property
    def projection_features(self) -> int:
        """Width of the ``k_proj``/``v_proj`` output feature axis."""

        return self.num_kv_heads * self.head_dim

    def validate_projection_output(
        self, tensor: torch.Tensor, *, name: str = "projection output"
    ) -> None:
        if tensor.ndim != 3:
            raise ValueError(
                f"{name} must be [batch, seq, num_kv_heads*head_dim]; got shape {tuple(tensor.shape)}"
            )
        if tensor.shape[-1] != self.projection_features:
            raise ValueError(
                f"{name} feature axis is {tensor.shape[-1]}, expected "
                f"{self.projection_features} (= {self.num_kv_heads} kv heads * {self.head_dim})"
            )

    def validate_cache_boundary(
        self, tensor: torch.Tensor, *, name: str = "cache boundary"
    ) -> None:
        if tensor.ndim != 4:
            raise ValueError(
                f"{name} must be [batch, num_kv_heads, seq, head_dim]; got shape {tuple(tensor.shape)}"
            )
        if tensor.shape[1] != self.num_kv_heads:
            raise ValueError(
                f"{name} head axis is {tensor.shape[1]}, expected {self.num_kv_heads}"
            )
        if tensor.shape[-1] != self.head_dim:
            raise ValueError(
                f"{name} head_dim axis is {tensor.shape[-1]}, expected {self.head_dim}"
            )

    def reshape_projection_to_cache(self, tensor: torch.Tensor) -> torch.Tensor:
        """Map a ``[batch, seq, num_kv_heads*head_dim]`` projection output to the
        ``[batch, num_kv_heads, seq, head_dim]`` cache-boundary layout."""

        self.validate_projection_output(tensor)
        batch, seq, _ = tensor.shape
        reshaped = tensor.view(batch, seq, self.num_kv_heads, self.head_dim)
        return reshaped.transpose(1, 2)

    def reshape_cache_to_projection(self, tensor: torch.Tensor) -> torch.Tensor:
        """Inverse of :meth:`reshape_projection_to_cache`."""

        self.validate_cache_boundary(tensor)
        batch, heads, seq, dim = tensor.shape
        restored = tensor.transpose(1, 2)
        return restored.reshape(batch, seq, heads * dim)

    @classmethod
    def from_text_config(cls, text_config) -> "SharedKVLayout":
        head_dim = getattr(text_config, "head_dim", None)
        if not head_dim:
            head_dim = text_config.hidden_size // text_config.num_attention_heads
        num_kv_heads = getattr(text_config, "num_key_value_heads", None)
        if not num_kv_heads:
            num_kv_heads = text_config.num_attention_heads
        return cls(num_kv_heads=int(num_kv_heads), head_dim=int(head_dim))
