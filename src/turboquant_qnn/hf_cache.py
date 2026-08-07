from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Iterator

import torch

from .config import QuantizationConfig, preset, preset_names
from .quantizer import (
    CompressedValue,
    Fp16Quantizer,
    Fp16Tensor,
    MixedPrecisionQuantizer,
    Quantizer,
    build_quantizer,
)

try:
    from transformers.cache_utils import Cache, CacheLayerMixin
except ImportError as exc:  # pragma: no cover - exercised only without the optional dependency
    raise ImportError(
        "Hugging Face integration requires transformers; install the project with the 'hf' extra"
    ) from exc


#: Phase-1's evaluation baseline: attention reads the current chunk back out of
#: the packed cache, so the block being attended over is itself compressed.
KV_READ_CURRENT_PACKED = "current_packed"
#: Reference ablation: only prior chunks are restored from the packed cache and
#: the current chunk keeps its original projection precision.
KV_READ_EXACT_CURRENT = "exact_current"
KV_READ_CONTRACTS = (KV_READ_CURRENT_PACKED, KV_READ_EXACT_CURRENT)


@dataclass(frozen=True)
class KVCachePolicy:
    """Independent K/V quantization and exact-token retention policy.

    Sink and recent-token counts are deliberately independent for keys and
    values.  Attention sinks are a property of Q/K alignment, so retaining an
    exact sink key does not require paying the same cost for its value.

    ``kv_read_contract`` selects which representation of the *current* chunk
    attention receives from :meth:`TurboQuantCacheLayer.update`.  Both contracts
    store the current chunk compressed; they differ only in what is read back.

    ``"current_packed"``
        Every position, including the chunk just appended, is restored from the
        packed cache.  This is the Phase-1 research baseline: it measures how
        sensitive a model is to quantizing the K/V it is currently attending
        over.

    ``"exact_current"``
        Only prior chunks are restored from the packed cache; the current chunk
        is passed through at its original projection precision.

    Neither contract is privileged here -- the choice is an explicit evaluation
    condition that callers must state, and it is recorded in
    :meth:`TurboQuantCache.storage_summary`.

    The dataclass default stays ``"exact_current"`` so that existing library
    callers (including the exact sink/recent retention policies, which are only
    meaningful under that contract) keep their behaviour.  Which contract an
    *evaluation* runs under is a decision of the evaluator, not of this default:
    ``scripts/evaluate_hf.py`` selects ``"current_packed"`` for the Phase-1
    baseline.
    """

    key_quantization: QuantizationConfig
    value_quantization: QuantizationConfig
    key_sink_tokens: int = 0
    value_sink_tokens: int = 0
    key_recent_tokens: int = 0
    value_recent_tokens: int = 0
    key_calibration_tokens: int = 0
    value_calibration_tokens: int = 0
    kv_read_contract: str = KV_READ_EXACT_CURRENT

    def __post_init__(self) -> None:
        counts = {
            "key_sink_tokens": self.key_sink_tokens,
            "value_sink_tokens": self.value_sink_tokens,
            "key_recent_tokens": self.key_recent_tokens,
            "value_recent_tokens": self.value_recent_tokens,
            "key_calibration_tokens": self.key_calibration_tokens,
            "value_calibration_tokens": self.value_calibration_tokens,
        }
        invalid = [name for name, value in counts.items() if value < 0]
        if invalid:
            raise ValueError(f"cache retention counts cannot be negative: {', '.join(invalid)}")
        if self.key_calibration_tokens and self.key_quantization.scheme != "mixed":
            raise ValueError("key calibration warmup requires mixed quantization")
        if self.value_calibration_tokens and self.value_quantization.scheme != "mixed":
            raise ValueError("value calibration warmup requires mixed quantization")
        if self.kv_read_contract not in KV_READ_CONTRACTS:
            raise ValueError(
                f"unsupported KV read contract: {self.kv_read_contract!r}; "
                f"expected one of {', '.join(KV_READ_CONTRACTS)}"
            )
        if self.kv_read_contract == KV_READ_CURRENT_PACKED:
            # Sink, calibration-warmup and recent-tail positions are stored
            # through the exact FP16 quantizer, so any of them that covers part
            # of the current chunk would hand attention exact K/V while the run
            # is still labelled current_packed. Fail instead of mislabelling.
            exact_retention = [name for name, value in counts.items() if value]
            if exact_retention:
                raise ValueError(
                    "the current_packed KV read contract cannot be combined with "
                    "exact token retention, which would return part or all of the "
                    f"current chunk unquantized: {', '.join(exact_retention)}"
                )

    @classmethod
    def symmetric(
        cls,
        quantization: QuantizationConfig,
        *,
        kv_read_contract: str = KV_READ_EXACT_CURRENT,
    ) -> KVCachePolicy:
        return cls(
            key_quantization=quantization,
            value_quantization=quantization,
            kv_read_contract=kv_read_contract,
        )

    @classmethod
    def for_quantization(
        cls,
        quantization: QuantizationConfig,
        *,
        kv_read_contract: str = KV_READ_EXACT_CURRENT,
    ) -> KVCachePolicy:
        """Build the default objective-aware cache policy for one quantizer config."""

        if not quantization.qjl:
            return cls.symmetric(quantization, kv_read_contract=kv_read_contract)
        return cls(
            key_quantization=quantization,
            value_quantization=replace(quantization, qjl=False),
            kv_read_contract=kv_read_contract,
        )


def cache_policy(
    name: str, *, kv_read_contract: str = KV_READ_EXACT_CURRENT
) -> KVCachePolicy:
    """Resolve a preset into the default objective-aware K/V cache policy.

    QJL targets the query/key inner product, so QJL presets reserve their
    residual sign bit for keys. Values retain the same total bit width but use
    every index bit for the MSE stage. Explicit ``KVCachePolicy`` instances can
    still request any K/V combination, including symmetric QJL experiments.
    """

    return KVCachePolicy.for_quantization(
        preset(name), kv_read_contract=kv_read_contract
    )


def cache_policy_names() -> tuple[str, ...]:
    return preset_names()


class _CacheStream:
    """One ordered K or V stream: exact sink, compressed middle, exact tail."""

    def __init__(
        self,
        dimension: int,
        quantizer: Quantizer,
        sink_tokens: int,
        recent_tokens: int,
        calibration_tokens: int,
    ) -> None:
        self.dimension = dimension
        self.quantizer = quantizer
        self.exact_quantizer = Fp16Quantizer(dimension)
        self.sink_tokens = sink_tokens
        self.recent_tokens = recent_tokens
        self.calibration_tokens = calibration_tokens
        if calibration_tokens and not isinstance(quantizer, MixedPrecisionQuantizer):
            raise ValueError("calibration warmup requires a mixed-precision quantizer")
        self.sink_chunks: list[Fp16Tensor] = []
        self.calibration_chunks: list[Fp16Tensor] = []
        self.compressed_chunks: list[CompressedValue] = []
        self.recent_chunks: list[Fp16Tensor] = []

    @torch.no_grad()
    def append(self, states: torch.Tensor) -> None:
        remaining = states
        sink_room = max(self.sink_tokens - _chunks_length(self.sink_chunks), 0)
        if sink_room:
            sink_count = min(sink_room, remaining.shape[-2])
            self.sink_chunks.append(self.exact_quantizer.quantize(remaining[..., :sink_count, :]))
            remaining = remaining[..., sink_count:, :]

        if remaining.shape[-2] == 0:
            return

        if self._needs_calibration():
            self.calibration_chunks.append(self.exact_quantizer.quantize(remaining))
            if _chunks_length(self.calibration_chunks) < self.calibration_tokens:
                return
            buffered = torch.cat([chunk.values for chunk in self.calibration_chunks], dim=-2)
            assert isinstance(self.quantizer, MixedPrecisionQuantizer)
            self.quantizer.calibrate(buffered[..., : self.calibration_tokens, :])
            self.calibration_chunks.clear()
            remaining = buffered

        self._append_calibrated(remaining)

    def _needs_calibration(self) -> bool:
        return (
            self.calibration_tokens > 0
            and isinstance(self.quantizer, MixedPrecisionQuantizer)
            and self.quantizer.high_indices is None
        )

    def _append_calibrated(self, remaining: torch.Tensor) -> None:
        # Preserve the original path byte-for-byte when no exact tail is
        # requested.  This also avoids an unnecessary FP16 round trip.
        if self.recent_tokens == 0:
            self.compressed_chunks.append(self.quantizer.quantize(remaining))
            return

        self.recent_chunks.append(self.exact_quantizer.quantize(remaining))
        overflow = _chunks_length(self.recent_chunks) - self.recent_tokens
        if overflow > 0:
            evicted, self.recent_chunks = _split_prefix(self.recent_chunks, overflow)
            evicted_values = torch.cat([chunk.values for chunk in evicted], dim=-2)
            self.compressed_chunks.append(self.quantizer.quantize(evicted_values))

    @torch.no_grad()
    def materialize(self) -> torch.Tensor:
        parts = [self.exact_quantizer.dequantize(chunk) for chunk in self.sink_chunks]
        parts.extend(self.exact_quantizer.dequantize(chunk) for chunk in self.calibration_chunks)
        parts.extend(self.quantizer.dequantize(chunk) for chunk in self.compressed_chunks)
        parts.extend(self.exact_quantizer.dequantize(chunk) for chunk in self.recent_chunks)
        if not parts:
            raise RuntimeError("cannot materialize an empty cache stream")
        return torch.cat(parts, dim=-2)

    @torch.no_grad()
    def iter_dequantized(self) -> Iterator[torch.Tensor]:
        """Yield each stored chunk dequantized, in sequence order.

        Same content as :meth:`materialize`, but one chunk at a time so a
        consumer (the CPU TurboQuant attention operator) can stream the cache
        without ever holding the fully reconstructed tensor.
        """

        for chunk in self.sink_chunks:
            yield self.exact_quantizer.dequantize(chunk)
        for chunk in self.calibration_chunks:
            yield self.exact_quantizer.dequantize(chunk)
        for chunk in self.compressed_chunks:
            yield self.quantizer.dequantize(chunk)
        for chunk in self.recent_chunks:
            yield self.exact_quantizer.dequantize(chunk)

    def get_seq_length(self) -> int:
        return sum(
            _chunks_length(chunks)
            for chunks in (
                self.sink_chunks,
                self.calibration_chunks,
                self.compressed_chunks,
                self.recent_chunks,
            )
        )

    def reset(self) -> None:
        self.sink_chunks.clear()
        self.calibration_chunks.clear()
        self.compressed_chunks.clear()
        self.recent_chunks.clear()

    def index_select_batch(self, indices: torch.Tensor) -> None:
        self.sink_chunks = [chunk.index_select_batch(indices) for chunk in self.sink_chunks]
        self.calibration_chunks = [
            chunk.index_select_batch(indices) for chunk in self.calibration_chunks
        ]
        self.compressed_chunks = [
            chunk.index_select_batch(indices) for chunk in self.compressed_chunks
        ]
        self.recent_chunks = [chunk.index_select_batch(indices) for chunk in self.recent_chunks]

    def repeat_interleave_batch(self, repeats: int) -> None:
        self.sink_chunks = [
            chunk.repeat_interleave_batch(repeats) for chunk in self.sink_chunks
        ]
        self.calibration_chunks = [
            chunk.repeat_interleave_batch(repeats) for chunk in self.calibration_chunks
        ]
        self.compressed_chunks = [
            chunk.repeat_interleave_batch(repeats) for chunk in self.compressed_chunks
        ]
        self.recent_chunks = [
            chunk.repeat_interleave_batch(repeats) for chunk in self.recent_chunks
        ]

    def crop(self, target_length: int) -> None:
        sink_length = _chunks_length(self.sink_chunks)
        calibration_length = _chunks_length(self.calibration_chunks)
        compressed_length = _chunks_length(self.compressed_chunks)
        sink_target = min(target_length, sink_length)
        calibration_target = min(
            max(target_length - sink_length, 0), calibration_length
        )
        compressed_target = min(
            max(target_length - sink_length - calibration_length, 0), compressed_length
        )
        recent_target = max(
            target_length - sink_length - calibration_length - compressed_length, 0
        )
        self.sink_chunks = _crop_chunks(self.sink_chunks, sink_target)
        self.calibration_chunks = _crop_chunks(
            self.calibration_chunks, calibration_target
        )
        self.compressed_chunks = _crop_chunks(self.compressed_chunks, compressed_target)
        self.recent_chunks = _crop_chunks(self.recent_chunks, recent_target)

    @property
    def payload_nbytes(self) -> int:
        return sum(
            chunk.payload_nbytes
            for chunks in (
                self.sink_chunks,
                self.calibration_chunks,
                self.compressed_chunks,
                self.recent_chunks,
            )
            for chunk in chunks
        )

    @property
    def exact_payload_nbytes(self) -> int:
        return sum(
            chunk.payload_nbytes
            for chunk in self.sink_chunks + self.calibration_chunks + self.recent_chunks
        )


class TurboQuantCacheLayer(CacheLayerMixin):
    """A dynamic full-attention HF cache layer storing packed CPU reference payloads.

    ``update`` materializes every stored chunk for correctness. Consequently, one
    materialization is linear in the current sequence length and token-by-token
    decoding performs quadratic cumulative dequantization work. Model attention may
    run on CUDA; storage quantization remains on CPU and reconstructed past K/V is
    copied back to the originating model device at the attention boundary.
    """

    is_compileable = False
    is_sliding = False
    supports_early_init = True

    def __init__(
        self,
        head_dim: int,
        config: QuantizationConfig | KVCachePolicy,
        layer_idx: int,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.policy = (
            KVCachePolicy.for_quantization(config)
            if isinstance(config, QuantizationConfig)
            else config
        )
        # Keep the legacy attribute for callers that inspect symmetric layers.
        self.config = self.policy.key_quantization
        self.layer_idx = layer_idx
        key_seed_base = self.policy.key_quantization.seed + layer_idx * 101
        value_seed_base = self.policy.value_quantization.seed + layer_idx * 101 + 50_000
        self.key_quantizer: Quantizer = build_quantizer(
            head_dim, self.policy.key_quantization, key_seed_base
        )
        self.value_quantizer: Quantizer = build_quantizer(
            head_dim, self.policy.value_quantization, value_seed_base
        )
        self._key_stream = _CacheStream(
            head_dim,
            self.key_quantizer,
            self.policy.key_sink_tokens,
            self.policy.key_recent_tokens,
            self.policy.key_calibration_tokens,
        )
        self._value_stream = _CacheStream(
            head_dim,
            self.value_quantizer,
            self.policy.value_sink_tokens,
            self.policy.value_recent_tokens,
            self.policy.value_calibration_tokens,
        )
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

        # Apply the storage policy first so the retained recent window is
        # defined relative to the newly extended sequence.  Both KV read
        # contracts store the current chunk compressed; they differ only in
        # which representation of it is handed back to attention.
        past_length = self.get_seq_length()
        storage_keys = key_states.detach().to(device="cpu")
        storage_values = value_states.detach().to(device="cpu")
        self._key_stream.append(storage_keys)
        self._value_stream.append(storage_values)
        if self.policy.kv_read_contract == KV_READ_CURRENT_PACKED:
            # Read every position back out of the packed cache, including the
            # chunk just appended. ``materialize`` returns exactly
            # ``past_length + query_length`` positions -- the length the causal
            # mask was already built for -- so nothing else in the forward pass
            # changes.
            return self.materialize()
        if past_length == 0:
            return key_states, value_states
        stored_keys, stored_values = self.materialize()
        return (
            torch.cat((stored_keys[..., :past_length, :], key_states), dim=-2),
            torch.cat((stored_values[..., :past_length, :], value_states), dim=-2),
        )

    @torch.no_grad()
    def append(self, key_states: torch.Tensor, value_states: torch.Tensor) -> int:
        """Store K/V without reconstructing anything; returns the pre-append length.

        ``update`` both stores and rebuilds the past, which forces a full
        materialization. A streaming attention operator only needs the storage
        half plus the chunk iterators, so this exposes it separately.
        """

        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        else:
            self._validate_update(key_states, value_states)
        past_length = self.get_seq_length()
        self._key_stream.append(key_states.detach().to(device="cpu"))
        self._value_stream.append(value_states.detach().to(device="cpu"))
        return past_length

    def iter_key_chunks(self) -> Iterator[torch.Tensor]:
        """Dequantized key chunks in sequence order, one chunk at a time."""

        return self._key_stream.iter_dequantized()

    def iter_value_chunks(self) -> Iterator[torch.Tensor]:
        """Dequantized value chunks in sequence order, one chunk at a time."""

        return self._value_stream.iter_dequantized()

    @torch.no_grad()
    def materialize(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize all cached chunks; this is O(current sequence length) per call."""

        if self.get_seq_length() == 0:
            empty = torch.empty(
                max(self.batch_size, 0),
                max(self.num_heads, 0),
                0,
                self.head_dim,
                dtype=self.dtype,
                device=self.device,
            )
            return empty, empty.clone()
        keys = self._key_stream.materialize()
        values = self._value_stream.materialize()
        return (
            _finite_cast(keys, self.dtype, self.device),
            _finite_cast(values, self.dtype, self.device),
        )

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    def get_seq_length(self) -> int:
        key_length = self._key_stream.get_seq_length()
        value_length = self._value_stream.get_seq_length()
        if key_length != value_length:
            raise RuntimeError(f"K/V cache lengths differ: {key_length} != {value_length}")
        return key_length

    def get_max_length(self) -> int:
        return -1

    def get_max_cache_shape(self) -> int:
        """Compatibility alias for Transformers releases that used the older abstract name."""

        return self.get_max_length()

    def reset(self) -> None:
        self._key_stream.reset()
        self._value_stream.reset()

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if self.get_seq_length() == 0:
            return
        beam_idx = beam_idx.to(device="cpu", dtype=torch.int64)
        self._key_stream.index_select_batch(beam_idx)
        self._value_stream.index_select_batch(beam_idx)
        self.batch_size = beam_idx.numel()

    def crop(self, max_length: int) -> None:
        current = self.get_seq_length()
        target = current - abs(max_length) if max_length < 0 else max_length
        target = max(target, 0)
        if target >= current:
            return
        self._key_stream.crop(target)
        self._value_stream.crop(target)

    def batch_repeat_interleave(self, repeats: int) -> None:
        if repeats < 1:
            raise ValueError("repeats must be positive")
        self._key_stream.repeat_interleave_batch(repeats)
        self._value_stream.repeat_interleave_batch(repeats)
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
        return self._key_stream.payload_nbytes + self._value_stream.payload_nbytes

    @property
    def exact_payload_nbytes(self) -> int:
        return (
            self._key_stream.exact_payload_nbytes + self._value_stream.exact_payload_nbytes
        )

    @property
    def static_nbytes(self) -> int:
        return self.key_quantizer.static_nbytes + self.value_quantizer.static_nbytes

    def _validate_update(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if key_states.shape != value_states.shape:
            raise ValueError("key and value states must have identical shapes")
        if key_states.ndim != 4:
            raise ValueError("expected KV tensors shaped [batch, heads, sequence, head_dim]")
        if key_states.shape[-1] != self.head_dim:
            raise ValueError(f"KV head dimension is {key_states.shape[-1]}, expected {self.head_dim}")
        if key_states.device != value_states.device:
            raise ValueError("key and value states must be on the same device")
        if key_states.dtype != value_states.dtype:
            raise ValueError("key and value states must have the same dtype")
        if not key_states.is_floating_point():
            raise TypeError("key and value states must be floating point")
        if self.is_initialized and key_states.device != self.device:
            raise ValueError(
                f"cache layer device changed from {self.device} to {key_states.device}"
            )
        if self.is_initialized and key_states.dtype != self.dtype:
            raise ValueError(f"cache layer dtype changed from {self.dtype} to {key_states.dtype}")


class TurboQuantCache(Cache):
    """Drop-in ``past_key_values`` object for full-attention Llama/Qwen models."""

    def __init__(
        self,
        model_config,
        quantization: QuantizationConfig | KVCachePolicy,
    ) -> None:
        text_config = model_config.get_text_config(decoder=True)
        _require_full_attention(text_config)
        policy = (
            KVCachePolicy.for_quantization(quantization)
            if isinstance(quantization, QuantizationConfig)
            else quantization
        )
        num_layers = text_config.num_hidden_layers
        head_dim = getattr(
            text_config, "head_dim", text_config.hidden_size // text_config.num_attention_heads
        )
        layers = [
            TurboQuantCacheLayer(head_dim=head_dim, config=policy, layer_idx=layer_idx)
            for layer_idx in range(num_layers)
        ]
        super().__init__(layers=layers)
        self.policy = policy
        # Backward-compatible name for the former symmetric-only API.
        self.quantization = policy.key_quantization
        self.head_dim = head_dim

    @property
    def payload_nbytes(self) -> int:
        return sum(layer.payload_nbytes for layer in self.layers)

    @property
    def batch_size(self) -> int:
        """Expose one stable name across the pre/post-5.13 Transformers cache APIs."""

        values = {layer.batch_size for layer in self.layers}
        if not values:
            return -1
        if len(values) != 1:
            raise ValueError(f"batch size is inconsistent across cache layers: {sorted(values)}")
        return values.pop()

    @property
    def max_batch_size(self) -> int:
        """Backward-compatible alias used by older Transformers releases."""

        return self.batch_size

    @property
    def static_nbytes(self) -> int:
        return sum(layer.static_nbytes for layer in self.layers)

    @property
    def exact_payload_nbytes(self) -> int:
        return sum(layer.exact_payload_nbytes for layer in self.layers)

    def storage_summary(self) -> dict[str, bool | int | float | str]:
        key_bits = self.policy.key_quantization.effective_bits(self.head_dim)
        value_bits = self.policy.value_quantization.effective_bits(self.head_dim)
        symmetric = self.policy.key_quantization == self.policy.value_quantization
        uses_qjl = self.policy.key_quantization.qjl or self.policy.value_quantization.qjl
        return {
            "scheme": self.quantization.scheme if symmetric else "asymmetric",
            "key_scheme": self.policy.key_quantization.scheme,
            "value_scheme": self.policy.value_quantization.scheme,
            "key_qjl": self.policy.key_quantization.qjl,
            "value_qjl": self.policy.value_quantization.qjl,
            "qjl_projection": "orthogonal" if uses_qjl else "none",
            "sequence_length": self.get_seq_length(),
            "payload_bytes": self.payload_nbytes,
            "exact_payload_bytes": self.exact_payload_nbytes,
            "static_bytes": self.static_nbytes,
            "effective_index_bits": (key_bits + value_bits) / 2.0,
            "key_effective_index_bits": key_bits,
            "value_effective_index_bits": value_bits,
            "key_sink_tokens": self.policy.key_sink_tokens,
            "value_sink_tokens": self.policy.value_sink_tokens,
            "key_recent_tokens": self.policy.key_recent_tokens,
            "value_recent_tokens": self.policy.value_recent_tokens,
            "key_calibration_tokens": self.policy.key_calibration_tokens,
            "value_calibration_tokens": self.policy.value_calibration_tokens,
            "kv_read_contract": self.policy.kv_read_contract,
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


def _chunks_length(chunks: Iterable[CompressedValue]) -> int:
    return sum(chunk.shape[-2] for chunk in chunks)


def _split_prefix(
    chunks: list[Fp16Tensor], prefix_length: int
) -> tuple[list[Fp16Tensor], list[Fp16Tensor]]:
    """Remove exactly ``prefix_length`` sequence positions from FP16 chunks."""

    if not 0 <= prefix_length <= _chunks_length(chunks):
        raise ValueError("prefix length must fit inside the chunk sequence")
    prefix: list[Fp16Tensor] = []
    suffix: list[Fp16Tensor] = []
    remaining = prefix_length
    for chunk in chunks:
        chunk_length = chunk.shape[-2]
        if remaining == 0:
            suffix.append(chunk)
        elif chunk_length <= remaining:
            prefix.append(chunk)
            remaining -= chunk_length
        else:
            prefix.append(chunk.slice_sequence(0, remaining))
            suffix.append(chunk.slice_sequence(remaining, chunk_length))
            remaining = 0
    return prefix, suffix


def _finite_cast(
    values: torch.Tensor, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Clamp once at the attention boundary so a finite payload stays finite after casting."""

    limit = min(torch.finfo(values.dtype).max, torch.finfo(dtype).max)
    values = torch.nan_to_num(values, nan=0.0, posinf=limit, neginf=-limit)
    return values.clamp(min=-limit, max=limit).to(device=device, dtype=dtype)


def _require_full_attention(text_config) -> None:
    """Reject layouts whose mask/cache semantics this phase-1 layer cannot preserve."""

    layer_types = getattr(text_config, "layer_types", None)
    if layer_types:
        unsupported = sorted(set(layer_types) - {"full_attention"})
        if unsupported:
            formatted = ", ".join(unsupported)
            raise ValueError(
                "TurboQuantCache supports full-attention layers only; "
                f"unsupported layer type(s): {formatted}"
            )

    sliding_window = getattr(text_config, "sliding_window", None)
    attention_chunk_size = getattr(text_config, "attention_chunk_size", None)
    sliding_enabled = (
        getattr(text_config, "use_sliding_window", None) is not False
        and sliding_window is not None
        and sliding_window > 0
    )
    chunked_enabled = attention_chunk_size is not None and attention_chunk_size > 0
    if sliding_enabled or chunked_enabled:
        raise ValueError(
            "TurboQuantCache supports full-attention layers only; the model config enables "
            "sliding-window or chunked attention"
        )
