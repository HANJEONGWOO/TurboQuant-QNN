from __future__ import annotations

from typing import Iterable

import torch

from .config import QuantizationConfig
from .quantizer import CompressedValue, Quantizer, build_quantizer

try:
    from transformers.cache_utils import Cache, CacheLayerMixin
except ImportError as exc:  # pragma: no cover - exercised only without the optional dependency
    raise ImportError(
        "Hugging Face integration requires transformers; install the project with the 'hf' extra"
    ) from exc


class TurboQuantCacheLayer(CacheLayerMixin):
    """A dynamic HF cache layer that stores packed CPU reference payloads."""

    is_compileable = False
    is_sliding = False
    supports_early_init = True

    def __init__(self, head_dim: int, config: QuantizationConfig, layer_idx: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.config = config
        self.layer_idx = layer_idx
        seed_base = config.seed + layer_idx * 101
        self.key_quantizer: Quantizer = build_quantizer(head_dim, config, seed_base)
        self.value_quantizer: Quantizer = build_quantizer(head_dim, config, seed_base + 50_000)
        self.key_chunks: list[CompressedValue] = []
        self.value_chunks: list[CompressedValue] = []
        self.batch_size = -1
        self.num_heads = -1
        self.dtype = torch.float32
        self.device = torch.device("cpu")

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self._validate_update(key_states, value_states)
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.batch_size = key_states.shape[0]
        self.num_heads = key_states.shape[1]
        self.is_initialized = True

    @torch.no_grad()
    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del args, kwargs
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        else:
            self._validate_update(key_states, value_states)
            if key_states.shape[0] != self.batch_size or key_states.shape[1] != self.num_heads:
                raise ValueError("batch size and KV head count must remain stable between cache updates")

        self.key_chunks.append(self.key_quantizer.quantize(key_states))
        self.value_chunks.append(self.value_quantizer.quantize(value_states))
        return self.materialize()

    @torch.no_grad()
    def materialize(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.key_chunks:
            empty = torch.empty(
                max(self.batch_size, 0), max(self.num_heads, 0), 0, self.head_dim, dtype=self.dtype
            )
            return empty, empty.clone()
        keys = torch.cat([self.key_quantizer.dequantize(chunk) for chunk in self.key_chunks], dim=-2)
        values = torch.cat([self.value_quantizer.dequantize(chunk) for chunk in self.value_chunks], dim=-2)
        return keys.to(self.dtype), values.to(self.dtype)

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    def get_seq_length(self) -> int:
        return sum(chunk.shape[-2] for chunk in self.key_chunks)

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self.key_chunks.clear()
        self.value_chunks.clear()

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if not self.key_chunks:
            return
        beam_idx = beam_idx.to(device="cpu", dtype=torch.int64)
        self.key_chunks = [chunk.index_select_batch(beam_idx) for chunk in self.key_chunks]
        self.value_chunks = [chunk.index_select_batch(beam_idx) for chunk in self.value_chunks]
        self.batch_size = beam_idx.numel()

    def crop(self, max_length: int) -> None:
        current = self.get_seq_length()
        target = current - abs(max_length) if max_length < 0 else max_length
        target = max(target, 0)
        if target >= current:
            return
        self.key_chunks = _crop_chunks(self.key_chunks, target)
        self.value_chunks = _crop_chunks(self.value_chunks, target)

    def batch_repeat_interleave(self, repeats: int) -> None:
        if repeats < 1:
            raise ValueError("repeats must be positive")
        self.key_chunks = [chunk.repeat_interleave_batch(repeats) for chunk in self.key_chunks]
        self.value_chunks = [chunk.repeat_interleave_batch(repeats) for chunk in self.value_chunks]
        if self.batch_size >= 0:
            self.batch_size *= repeats

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.reorder_cache(indices)

    def offload(self) -> None:
        return

    def prefetch(self) -> None:
        return

    @property
    def payload_nbytes(self) -> int:
        return sum(chunk.payload_nbytes for chunk in self.key_chunks + self.value_chunks)

    @property
    def static_nbytes(self) -> int:
        return self.key_quantizer.static_nbytes + self.value_quantizer.static_nbytes

    def _validate_update(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if key_states.device.type != "cpu" or value_states.device.type != "cpu":
            raise ValueError("phase-1 TurboQuantCache supports CPU models only")
        if key_states.shape != value_states.shape:
            raise ValueError("key and value states must have identical shapes")
        if key_states.ndim != 4:
            raise ValueError("expected KV tensors shaped [batch, heads, sequence, head_dim]")
        if key_states.shape[-1] != self.head_dim:
            raise ValueError(f"KV head dimension is {key_states.shape[-1]}, expected {self.head_dim}")


class TurboQuantCache(Cache):
    """Drop-in `past_key_values` object for Llama and Qwen-family HF models."""

    def __init__(self, model_config, quantization: QuantizationConfig) -> None:
        text_config = model_config.get_text_config(decoder=True)
        num_layers = text_config.num_hidden_layers
        head_dim = getattr(
            text_config, "head_dim", text_config.hidden_size // text_config.num_attention_heads
        )
        layers = [
            TurboQuantCacheLayer(head_dim=head_dim, config=quantization, layer_idx=layer_idx)
            for layer_idx in range(num_layers)
        ]
        super().__init__(layers=layers)
        self.quantization = quantization
        self.head_dim = head_dim

    @property
    def payload_nbytes(self) -> int:
        return sum(layer.payload_nbytes for layer in self.layers)

    @property
    def static_nbytes(self) -> int:
        return sum(layer.static_nbytes for layer in self.layers)

    def storage_summary(self) -> dict[str, int | float | str]:
        return {
            "scheme": self.quantization.scheme,
            "sequence_length": self.get_seq_length(),
            "payload_bytes": self.payload_nbytes,
            "static_bytes": self.static_nbytes,
            "effective_index_bits": self.quantization.effective_bits(self.head_dim),
        }


def _crop_chunks(chunks: Iterable[CompressedValue], target_length: int) -> list[CompressedValue]:
    cropped: list[CompressedValue] = []
    remaining = target_length
    for chunk in chunks:
        if remaining <= 0:
            break
        chunk_length = chunk.shape[-2]
        if chunk_length <= remaining:
            cropped.append(chunk)
            remaining -= chunk_length
        else:
            cropped.append(chunk.slice_sequence(0, remaining))
            remaining = 0
    return cropped

