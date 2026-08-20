"""Runtime layout probe utilities."""

from __future__ import annotations

import torch

from ..hf_cache import TurboQuantCache, cache_policy
from .layout import SharedKVLayout


def _decoder_layers(model):
    decoder = getattr(model, "model", None) or model
    layers = getattr(decoder, "layers", None)
    if layers is None:
        raise TypeError("could not locate decoder layers on the supplied model")
    return layers


def verify_head_order(
    model,
    input_ids: torch.Tensor,
    *,
    layer_index: int = 0,
    layout: SharedKVLayout | None = None,
) -> SharedKVLayout:
    """Prove the head-major feature convention against the model's own reshape.

    :class:`SharedKVLayout` claims the ``k_proj``/``v_proj`` feature axis is
    head-major -- feature ``h * head_dim + d`` holds head ``h`` channel ``d``.
    Checking shapes alone cannot catch a permuted or reversed head axis, and
    comparing the layout helpers against themselves proves nothing.

    This probe instead drives the model: for each head it zeroes every *other*
    head at the ``k_proj`` output and then reads the tensor the cache actually
    receives.  ``k_norm`` and RoPE are head-local and map zeros to zeros, so the
    single surviving non-zero head index must equal the head that was kept.  A
    swapped or reversed head axis makes this fail.

    Raises ``ValueError`` on mismatch; returns the verified layout.
    """

    text_config = model.config.get_text_config(decoder=True)
    layout = layout or SharedKVLayout.from_text_config(text_config)
    attention = _decoder_layers(model)[layer_index].self_attn
    head_dim = layout.head_dim

    for head in range(layout.num_kv_heads):
        low, high = head * head_dim, (head + 1) * head_dim

        def keep_single_head(module, args, output, low=low, high=high):
            masked = torch.zeros_like(output)
            masked[..., low:high] = output[..., low:high]
            return masked

        handle = attention.k_proj.register_forward_hook(keep_single_head)
        cache = TurboQuantCache(model.config, cache_policy("fp16"))
        layer = cache.layers[layer_index]
        original_update = layer.update
        captured: dict[str, torch.Tensor] = {}

        def recording_update(key_states, value_states, *args, **kwargs):
            captured.setdefault("keys", key_states.detach().clone())
            return original_update(key_states, value_states, *args, **kwargs)

        layer.update = recording_update
        try:
            with torch.inference_mode():
                model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        finally:
            handle.remove()

        keys = captured.get("keys")
        if keys is None:
            raise RuntimeError(
                "cache layer never received a K/V update; cannot verify head order"
            )
        layout.validate_cache_boundary(keys, name=f"layer {layer_index} key states")

        energy = keys.abs().flatten(2).sum(-1)[0]
        active = [index for index, value in enumerate(energy.tolist()) if value > 0.0]
        if active != [head]:
            raise ValueError(
                "shared KV layout head order mismatch: keeping projection channels "
                f"[{low}, {high}) (head {head}) left head(s) {active} populated at the "
                "cache boundary; the feature axis is not head-major as documented"
            )

    return layout
