"""Hybrid reference runner used by runtime validation."""

from __future__ import annotations

import re
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

import torch

from ..config import QuantizationConfig
from ..hf_cache import KVCachePolicy, TurboQuantCache, cache_policy
from .attention import CustomAttentionRouter
from .executor import Executor
from .layout import SharedKVLayout
from .routing import HybridRouter

PolicyLike = str | QuantizationConfig | KVCachePolicy


def _resolve_policy(policy: PolicyLike) -> QuantizationConfig | KVCachePolicy:
    """Accept a preset name, a config, or a full K/V policy."""

    if isinstance(policy, str):
        return cache_policy(policy)
    return policy


def _text_config(model):
    return model.config.get_text_config(decoder=True)


_LAYER_RE = re.compile(r"\blayers\.(\d+)\.")


def layer_index(op_name: str) -> int | None:
    """Extract the decoder layer index from a routed op name, if present."""

    match = _LAYER_RE.search(op_name)
    return int(match.group(1)) if match else None


def first_n_layers(n: int) -> Callable[[str], bool]:
    """Predicate selecting ops in decoder layers ``0 .. n-1`` (for fast partial
    QNN runs); ops without a layer index are always selected."""

    def predicate(op_name: str) -> bool:
        index = layer_index(op_name)
        return index is None or index < n

    return predicate


@dataclass
class HybridResult:
    """Outcome of one hybrid forward pass."""

    logits: torch.Tensor
    layout: SharedKVLayout
    routed_ops: tuple[str, ...]
    cache_seq_length: int
    kv_payload_bytes: int = 0
    kv_static_bytes: int = 0


def _forward_steps(
    model, input_ids: torch.Tensor, cache: TurboQuantCache, decode_steps: int
) -> torch.Tensor:
    """Prefill, then feed the trailing ``decode_steps`` tokens one at a time.

    A single prefill leaves the compressed cache inert: ``TurboQuantCache.update``
    returns the exact current K/V while ``past_length == 0``, so nothing is ever
    read back through the quantizer.  Stepping past the prefill is what actually
    exercises ``materialize()``, the GQA repeat, the mask sizes -- and, for the
    QNN backend, the ``M = 1`` decode graphs.
    """

    total = input_ids.shape[1]
    if decode_steps < 0:
        raise ValueError("decode_steps cannot be negative")
    if decode_steps >= total:
        raise ValueError(
            f"decode_steps ({decode_steps}) must leave at least one prefill token "
            f"of the {total} supplied"
        )

    prefill_length = total - decode_steps
    logits = [model(
        input_ids=input_ids[:, :prefill_length], past_key_values=cache, use_cache=True
    ).logits]
    for position in range(prefill_length, total):
        step = model(
            input_ids=input_ids[:, position : position + 1],
            past_key_values=cache,
            use_cache=True,
        )
        logits.append(step.logits)
    return torch.cat(logits, dim=1)


def reference_logits(
    model,
    input_ids: torch.Tensor,
    *,
    policy: PolicyLike = "fp16",
    decode_steps: int = 0,
) -> torch.Tensor:
    """Unrouted golden-reference logits for the same cache policy.

    Everything runs on the CPU model; the projection/MLP ops are *not* routed.
    Using the same policy as the hybrid run isolates the executor as the only
    difference between the two.  ``decode_steps`` turns the trailing tokens into
    single-token steps so the compressed cache is actually read back.
    """

    cache = TurboQuantCache(model.config, _resolve_policy(policy))
    with torch.inference_mode():
        return _forward_steps(model, input_ids, cache, decode_steps)


def hybrid_forward(
    model,
    input_ids: torch.Tensor,
    executor: Executor,
    *,
    policy: PolicyLike = "fp16",
    verify_layout: bool = True,
    op_predicate: Callable[[str], bool] | None = None,
    decode_steps: int = 0,
    custom_attention: bool = False,
) -> HybridResult:
    """Run a decoder forward with projection/MLP routed through ``executor`` and
    attention (RoPE + SDPA + TurboQuant KV cache) on the CPU model.

    When ``verify_layout`` is set, ``k_proj``/``v_proj`` outputs are checked
    against the projection boundary on every call and the cache boundary is
    checked after the pass -- the shared KV layout verification.  ``op_predicate``
    restricts which ops are routed (for example :func:`first_n_layers`); the rest
    keep running natively on the CPU model.
    """

    layout = SharedKVLayout.from_text_config(_text_config(model))
    cache = TurboQuantCache(model.config, _resolve_policy(policy))
    router = HybridRouter(
        model,
        executor,
        layout=layout if verify_layout else None,
        predicate=op_predicate,
    )
    attention_router = CustomAttentionRouter(model) if custom_attention else nullcontext()
    with torch.inference_mode(), router, attention_router:
        logits = _forward_steps(model, input_ids, cache, decode_steps)
        routed_ops = tuple(router.ops)

    if verify_layout:
        _verify_cache_boundary(cache, layout)

    return HybridResult(
        logits=logits,
        layout=layout,
        routed_ops=routed_ops,
        cache_seq_length=cache.get_seq_length(),
        kv_payload_bytes=cache.payload_nbytes,
        kv_static_bytes=cache.static_nbytes,
    )


def _verify_cache_boundary(cache: TurboQuantCache, layout: SharedKVLayout) -> None:
    """Confirm the CPU cache received the agreed ``[B, num_kv_heads, S, D]`` layout.

    ``num_heads`` and ``head_dim`` are captured by the cache layer when it first
    sees a K/V update, so a mismatch means the projection output was reshaped
    into a layout the shared contract does not describe.
    """

    if cache.head_dim != layout.head_dim:
        raise ValueError(
            f"cache head_dim {cache.head_dim} != layout head_dim {layout.head_dim}"
        )
    for layer in cache.layers:
        if layer.num_heads < 0:
            continue  # layer never received an update
        if layer.num_heads != layout.num_kv_heads:
            raise ValueError(
                f"cache layer {layer.layer_idx} kv-head count {layer.num_heads} "
                f"!= layout num_kv_heads {layout.num_kv_heads}"
            )
