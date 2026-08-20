"""TurboQuant attention implementations and cache-read contracts."""

from __future__ import annotations

import importlib
from typing import Callable, Iterable, Iterator, Literal

import torch
import torch.nn.functional as functional

ChunkSource = Callable[[], Iterable[torch.Tensor]]
KvReadContract = Literal["exact_current", "current_packed"]

EXACT_CURRENT = "exact_current"
CURRENT_PACKED = "current_packed"


def _repeat_kv(states: torch.Tensor, repeats: int) -> torch.Tensor:
    """Expand ``[B, H_kv, S, D]`` to ``[B, H_kv * repeats, S, D]`` for GQA."""

    if repeats == 1:
        return states
    batch, heads, seq, dim = states.shape
    expanded = states[:, :, None, :, :].expand(batch, heads, repeats, seq, dim)
    return expanded.reshape(batch, heads * repeats, seq, dim)


def _iter_limited(source: ChunkSource, limit: int) -> Iterator[torch.Tensor]:
    """Yield chunks until ``limit`` sequence positions have been produced."""

    remaining = limit
    if remaining <= 0:
        return
    for chunk in source():
        if remaining <= 0:
            return
        length = chunk.shape[-2]
        if length <= remaining:
            remaining -= length
            yield chunk
        else:
            yield chunk[..., :remaining, :]
            return


def _apply_attention_mask(
    scores: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    past_length: int,
    query_length: int,
) -> torch.Tensor:
    """Apply an HF boolean keep-mask or a floating additive mask."""

    key_length = scores.shape[-1]
    if attention_mask is None:
        causal = torch.ones(
            query_length, query_length, dtype=torch.bool, device=scores.device
        ).triu(1)
        scores[..., past_length:] = scores[..., past_length:].masked_fill(
            causal, torch.finfo(scores.dtype).min
        )
        return scores

    if attention_mask.ndim == 0 or attention_mask.ndim > scores.ndim:
        raise ValueError(
            "attention mask rank cannot broadcast to attention scores: "
            f"mask={tuple(attention_mask.shape)} scores={tuple(scores.shape)}"
        )
    if attention_mask.shape[-1] < key_length:
        raise ValueError(
            "attention mask key length is shorter than attention scores: "
            f"mask={attention_mask.shape[-1]} scores={key_length}"
        )
    mask = attention_mask[..., :key_length]
    try:
        broadcast = torch.broadcast_shapes(tuple(scores.shape), tuple(mask.shape))
    except RuntimeError as exc:
        raise ValueError(
            "attention mask cannot broadcast to attention scores: "
            f"mask={tuple(mask.shape)} scores={tuple(scores.shape)}"
        ) from exc
    if broadcast != tuple(scores.shape):
        raise ValueError(
            "attention mask would expand attention scores: "
            f"mask={tuple(mask.shape)} scores={tuple(scores.shape)}"
        )

    mask = mask.to(device=scores.device)
    if mask.dtype == torch.bool:
        # Transformers 5 uses True for a visible key and False for a masked
        # key. Treating this as additive 0/1 leaves future tokens visible.
        return scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    if not mask.dtype.is_floating_point:
        raise ValueError(
            "attention mask must be a boolean keep-mask or floating additive mask"
        )
    if not torch.isfinite(mask).all():
        raise ValueError("floating additive attention mask contains NaN or Inf")
    return scores + mask.to(dtype=scores.dtype)


def turboquant_attention(
    query: torch.Tensor,
    key_chunks: ChunkSource,
    value_chunks: ChunkSource,
    current_key: torch.Tensor,
    current_value: torch.Tensor,
    *,
    scaling: float,
    num_key_value_groups: int,
    past_length: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """CPU TurboQuant attention over the *compressed* cache.

    The stock path reconstructs the whole cache (``TurboQuantCache.materialize``)
    and hands a dense ``[B, H, S, D]`` tensor to the framework's attention. This
    operator instead streams the packed cache one chunk at a time: each chunk is
    dequantized, consumed, and dropped, so the full dequantized K/V never exists.
    That is the CPU counterpart of the fused HTP attention op a later phase needs.

    Arguments mirror the model's attention state: ``query`` is
    ``[B, H_q, S_q, D]``; ``current_key``/``current_value`` are the exact
    ``[B, H_kv, S_q, D]`` tensors for the tokens being processed now (the cache
    contract keeps the current step exact); ``past_length`` bounds how much of
    the cache counts as past.

    Two passes over the chunks are used -- scores, then the weighted value sum --
    which keeps a plain global softmax. Streaming/online softmax is deliberately
    left to a later phase.

    Returns ``[B, H_q, S_q, D]``.
    """

    if query.ndim != 4:
        raise ValueError(f"query must be [B, H_q, S_q, D]; got {tuple(query.shape)}")
    dtype, device = query.dtype, query.device
    query_length = query.shape[-2]

    def _aligned(chunk: torch.Tensor) -> torch.Tensor:
        return chunk.to(device=device, dtype=dtype)

    # -- pass 1: scores, streamed over the packed past then the exact current --
    score_blocks: list[torch.Tensor] = []
    past_seen = 0
    for chunk in _iter_limited(key_chunks, past_length):
        keys = _repeat_kv(_aligned(chunk), num_key_value_groups)
        score_blocks.append(torch.matmul(query, keys.transpose(-1, -2)) * scaling)
        past_seen += chunk.shape[-2]
    if past_seen != past_length:
        raise ValueError(
            f"cache yielded {past_seen} past positions, expected {past_length}"
        )

    current_keys = _repeat_kv(_aligned(current_key), num_key_value_groups)
    score_blocks.append(torch.matmul(query, current_keys.transpose(-1, -2)) * scaling)
    scores = torch.cat(score_blocks, dim=-1)

    scores = _apply_attention_mask(
        scores,
        attention_mask,
        past_length=past_length,
        query_length=query_length,
    )

    probabilities = functional.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)

    # -- pass 2: weighted values, streamed the same way --
    output = torch.zeros_like(query)
    offset = 0
    for chunk in _iter_limited(value_chunks, past_length):
        length = chunk.shape[-2]
        values = _repeat_kv(_aligned(chunk), num_key_value_groups)
        output = output + torch.matmul(probabilities[..., offset : offset + length], values)
        offset += length
    current_values = _repeat_kv(_aligned(current_value), num_key_value_groups)
    output = output + torch.matmul(probabilities[..., offset:], current_values)
    return output


def turboquant_cache_only_attention(
    query: torch.Tensor,
    key_chunks: ChunkSource,
    value_chunks: ChunkSource,
    *,
    scaling: float,
    num_key_value_groups: int,
    sequence_length: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """CPU attention that reads every K/V position from the stored cache.

    This is the host reference for the final custom-op dataflow:

    ``TQ_KV_APPEND(K_new, V_new)`` -> ``TQ_DECODE_ATTENTION(packed_K, packed_V)``.

    Unlike :func:`turboquant_attention`, the current K/V tensors are not passed
    separately.  ``sequence_length`` therefore includes the positions appended
    for this call, and both the past and current block are reconstructed from
    the selected cache policy.  This intentionally makes the current block
    FP16 or TurboQuant-packed before it participates in attention.

    Returns ``[B, H_q, S_q, D]``.
    """

    if query.ndim != 4:
        raise ValueError(f"query must be [B, H_q, S_q, D]; got {tuple(query.shape)}")
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    dtype, device = query.dtype, query.device
    query_length = query.shape[-2]
    if sequence_length < query_length:
        raise ValueError(
            f"sequence_length={sequence_length} is shorter than query_length={query_length}"
        )

    def _aligned(chunk: torch.Tensor) -> torch.Tensor:
        return chunk.to(device=device, dtype=dtype)

    score_blocks: list[torch.Tensor] = []
    key_positions = 0
    for chunk in _iter_limited(key_chunks, sequence_length):
        keys = _repeat_kv(_aligned(chunk), num_key_value_groups)
        score_blocks.append(torch.matmul(query, keys.transpose(-1, -2)) * scaling)
        key_positions += chunk.shape[-2]
    if key_positions != sequence_length:
        raise ValueError(
            f"cache yielded {key_positions} key positions, expected {sequence_length}"
        )
    scores = torch.cat(score_blocks, dim=-1)

    scores = _apply_attention_mask(
        scores,
        attention_mask,
        past_length=sequence_length - query_length,
        query_length=query_length,
    )

    probabilities = functional.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)

    output = torch.zeros_like(query)
    value_positions = 0
    for chunk in _iter_limited(value_chunks, sequence_length):
        length = chunk.shape[-2]
        values = _repeat_kv(_aligned(chunk), num_key_value_groups)
        output = output + torch.matmul(
            probabilities[..., value_positions : value_positions + length], values
        )
        value_positions += length
    if value_positions != sequence_length:
        raise ValueError(
            f"cache yielded {value_positions} value positions, expected {sequence_length}"
        )
    return output


class CustomAttentionRouter:
    """Swap each decoder layer's attention for :func:`turboquant_attention`.

    Only the attention body is replaced: the module's own projections, per-head
    norms and rotary embedding are reused, so routing projection/MLP through a
    QNN executor keeps working underneath.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        kv_read_contract: KvReadContract = EXACT_CURRENT,
    ) -> None:
        if kv_read_contract not in (EXACT_CURRENT, CURRENT_PACKED):
            raise ValueError(f"unsupported KV read contract: {kv_read_contract}")
        self.model = model
        self.kv_read_contract = kv_read_contract
        self._saved: dict[torch.nn.Module, object] = {}
        self._installed = False

    def _attentions(self):
        decoder = getattr(self.model, "model", self.model)
        layers = getattr(decoder, "layers", None)
        if layers is None:
            raise TypeError("could not locate decoder layers on the supplied model")
        return [layer.self_attn for layer in layers]

    def install(self) -> "CustomAttentionRouter":
        if self._installed:
            raise RuntimeError("custom attention router is already installed")
        for attention in self._attentions():
            module = importlib.import_module(type(attention).__module__)
            rotary = getattr(module, "apply_rotary_pos_emb", None)
            if rotary is None:
                raise TypeError(
                    f"{module.__name__} does not expose apply_rotary_pos_emb; "
                    "custom attention supports rotary decoder models"
                )
            self._saved[attention] = attention.__dict__.get("forward", _MISSING)
            attention.forward = _make_forward(
                attention, rotary, kv_read_contract=self.kv_read_contract
            )
        self._installed = True
        return self

    def remove(self) -> None:
        if not self._installed:
            return
        for attention, saved in self._saved.items():
            if saved is _MISSING:
                attention.__dict__.pop("forward", None)
            else:
                attention.forward = saved
        self._saved.clear()
        self._installed = False

    def __enter__(self) -> "CustomAttentionRouter":
        return self.install()

    def __exit__(self, *exc_info) -> bool:
        self.remove()
        return False


_MISSING = object()


def _make_forward(attention, rotary, *, kv_read_contract: KvReadContract):
    def forward(
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_values=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attention.head_dim)

        query = attention.q_norm(attention.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key = attention.k_norm(attention.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value = attention.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query, key = rotary(query, key, cos, sin)

        if past_key_values is None:
            raise ValueError("custom TurboQuant attention requires a TurboQuant cache")
        layer = past_key_values.layers[attention.layer_idx]
        past_length = layer.append(key, value)

        if kv_read_contract == CURRENT_PACKED:
            attn_output = turboquant_cache_only_attention(
                query,
                layer.iter_key_chunks,
                layer.iter_value_chunks,
                scaling=attention.scaling,
                num_key_value_groups=attention.num_key_value_groups,
                sequence_length=past_length + key.shape[-2],
                attention_mask=attention_mask,
            )
        else:
            attn_output = turboquant_attention(
                query,
                layer.iter_key_chunks,
                layer.iter_value_chunks,
                key,
                value,
                scaling=attention.scaling,
                num_key_value_groups=attention.num_key_value_groups,
                past_length=past_length,
                attention_mask=attention_mask,
            )
        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return attention.o_proj(attn_output), None

    return forward
