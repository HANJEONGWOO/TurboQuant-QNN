from __future__ import annotations

from contextlib import nullcontext

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import AutoModelForCausalLM, Qwen3Config

import turboquant_qnn.runtime.attention as attention_module
from turboquant_qnn.hf_cache import TurboQuantCache, TurboQuantCacheLayer, cache_policy
from turboquant_qnn.runtime import TorchExecutor, hybrid_forward, reference_logits
from turboquant_qnn.runtime.attention import (
    CURRENT_PACKED,
    CustomAttentionRouter,
    _repeat_kv,
    turboquant_attention,
    turboquant_cache_only_attention,
)


def _tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return AutoModelForCausalLM.from_config(config).eval().to(torch.float32)


def _tokens(seed: int = 1, length: int = 12):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 128, (1, length), generator=generator)


def _dense_reference(query, past_keys, past_values, current_key, current_value, *, scaling, groups):
    keys = _repeat_kv(torch.cat(past_keys + [current_key], dim=-2), groups)
    values = _repeat_kv(torch.cat(past_values + [current_value], dim=-2), groups)
    scores = torch.matmul(query, keys.transpose(-1, -2)) * scaling
    past_length = sum(chunk.shape[-2] for chunk in past_keys)
    query_length = query.shape[-2]
    causal = torch.ones(query_length, query_length, dtype=torch.bool).triu(1)
    scores[..., past_length:] = scores[..., past_length:].masked_fill(
        causal, torch.finfo(scores.dtype).min
    )
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(probabilities, values)


def _boolean_keep_mask(query_length: int, past_length: int) -> torch.Tensor:
    queries = torch.arange(query_length).unsqueeze(-1)
    keys = torch.arange(past_length + query_length).unsqueeze(0)
    return (keys <= past_length + queries).reshape(
        1, 1, query_length, past_length + query_length
    )


# --- operator ---------------------------------------------------------------


@pytest.mark.parametrize("groups", [1, 2])
def test_streamed_attention_matches_dense_attention(groups):
    torch.manual_seed(0)
    batch, kv_heads, dim, query_length = 1, 2, 8, 3
    query = torch.randn(batch, kv_heads * groups, query_length, dim)
    past = [torch.randn(batch, kv_heads, length, dim) for length in (4, 2, 5)]
    past_values = [torch.randn(batch, kv_heads, length, dim) for length in (4, 2, 5)]
    current_key = torch.randn(batch, kv_heads, query_length, dim)
    current_value = torch.randn(batch, kv_heads, query_length, dim)
    scaling = dim**-0.5

    got = turboquant_attention(
        query,
        lambda: iter(past),
        lambda: iter(past_values),
        current_key,
        current_value,
        scaling=scaling,
        num_key_value_groups=groups,
        past_length=sum(chunk.shape[-2] for chunk in past),
    )
    expected = _dense_reference(
        query, past, past_values, current_key, current_value, scaling=scaling, groups=groups
    )
    assert torch.allclose(got, expected, atol=1e-5)


def test_streamed_attention_rejects_short_cache():
    query = torch.randn(1, 2, 2, 4)
    current = torch.randn(1, 2, 2, 4)
    with pytest.raises(ValueError):
        turboquant_attention(
            query,
            lambda: iter([torch.randn(1, 2, 3, 4)]),
            lambda: iter([torch.randn(1, 2, 3, 4)]),
            current,
            current,
            scaling=0.5,
            num_key_value_groups=1,
            past_length=9,  # more than the cache can supply
        )


@pytest.mark.parametrize("groups", [1, 2])
def test_cache_only_attention_matches_dense_attention_with_current_in_cache(groups):
    torch.manual_seed(9)
    batch, kv_heads, dim, query_length = 1, 2, 8, 3
    query = torch.randn(batch, kv_heads * groups, query_length, dim)
    keys = [torch.randn(batch, kv_heads, length, dim) for length in (4, 3)]
    values = [torch.randn(batch, kv_heads, length, dim) for length in (4, 3)]
    scaling = dim**-0.5

    got = turboquant_cache_only_attention(
        query,
        lambda: iter(keys),
        lambda: iter(values),
        scaling=scaling,
        num_key_value_groups=groups,
        sequence_length=7,
    )
    expected = _dense_reference(
        query,
        keys[:1],
        values[:1],
        keys[1],
        values[1],
        scaling=scaling,
        groups=groups,
    )
    assert torch.allclose(got, expected, atol=1e-5)


def test_cache_only_attention_rejects_short_key_or_value_cache():
    query = torch.randn(1, 2, 1, 4)
    full = torch.randn(1, 2, 3, 4)
    short = torch.randn(1, 2, 2, 4)

    with pytest.raises(ValueError, match="key positions"):
        turboquant_cache_only_attention(
            query,
            lambda: iter([short]),
            lambda: iter([full]),
            scaling=0.5,
            num_key_value_groups=1,
            sequence_length=3,
        )
    with pytest.raises(ValueError, match="value positions"):
        turboquant_cache_only_attention(
            query,
            lambda: iter([full]),
            lambda: iter([short]),
            scaling=0.5,
            num_key_value_groups=1,
            sequence_length=3,
        )


def test_cache_only_attention_applies_hf_boolean_keep_mask_with_past() -> None:
    torch.manual_seed(13)
    query = torch.randn(1, 4, 3, 8)
    keys = [torch.randn(1, 2, 4, 8), torch.randn(1, 2, 3, 8)]
    values = [torch.randn(1, 2, 4, 8), torch.randn(1, 2, 3, 8)]
    arguments = {
        "scaling": 8**-0.5,
        "num_key_value_groups": 2,
        "sequence_length": 7,
    }
    expected = turboquant_cache_only_attention(
        query,
        lambda: iter(keys),
        lambda: iter(values),
        **arguments,
    )
    keep = _boolean_keep_mask(query_length=3, past_length=4)
    actual = turboquant_cache_only_attention(
        query,
        lambda: iter(keys),
        lambda: iter(values),
        attention_mask=keep,
        **arguments,
    )

    assert torch.allclose(actual, expected, atol=1e-6)


def test_cache_only_attention_keeps_floating_additive_mask_support() -> None:
    torch.manual_seed(14)
    query = torch.randn(1, 2, 3, 4)
    keys = [torch.randn(1, 2, 2, 4), torch.randn(1, 2, 3, 4)]
    values = [torch.randn(1, 2, 2, 4), torch.randn(1, 2, 3, 4)]
    keep = _boolean_keep_mask(query_length=3, past_length=2)
    additive = torch.zeros_like(keep, dtype=torch.float32).masked_fill(
        ~keep, torch.finfo(torch.float32).min
    )
    expected = turboquant_cache_only_attention(
        query,
        lambda: iter(keys),
        lambda: iter(values),
        scaling=0.5,
        num_key_value_groups=1,
        sequence_length=5,
    )
    actual = turboquant_cache_only_attention(
        query,
        lambda: iter(keys),
        lambda: iter(values),
        scaling=0.5,
        num_key_value_groups=1,
        sequence_length=5,
        attention_mask=additive,
    )

    assert torch.allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize(
    ("mask", "message"),
    (
        (torch.ones(1, 1, 3, 4, dtype=torch.bool), "key length"),
        (torch.ones(2, 3, 3, 5, dtype=torch.bool), "broadcast"),
        (torch.ones(1, 1, 3, 5, dtype=torch.int32), "boolean keep-mask"),
        (
            torch.full((1, 1, 3, 5), float("nan"), dtype=torch.float32),
            "NaN or Inf",
        ),
    ),
)
def test_cache_only_attention_rejects_invalid_masks(mask, message) -> None:
    query = torch.randn(1, 2, 3, 4)
    values = [torch.randn(1, 2, 5, 4)]
    with pytest.raises(ValueError, match=message):
        turboquant_cache_only_attention(
            query,
            lambda: iter(values),
            lambda: iter(values),
            scaling=0.5,
            num_key_value_groups=1,
            sequence_length=5,
            attention_mask=mask,
        )


# --- end to end -------------------------------------------------------------


def test_custom_attention_matches_stock_attention():
    model = _tiny_model()
    tokens = _tokens()
    reference = reference_logits(model, tokens, policy="tq4-lm", decode_steps=3)
    result = hybrid_forward(
        model,
        tokens,
        TorchExecutor(),
        policy="tq4-lm",
        decode_steps=3,
        custom_attention=True,
    )
    # Same compressed cache on both sides; only the attention implementation differs.
    assert torch.allclose(result.logits, reference, atol=1e-4)


def test_current_packed_router_matches_stock_across_two_prefill_chunks() -> None:
    model = _tiny_model()
    tokens = _tokens(length=12)

    def run(*, custom: bool, second_rows: int = 6) -> list[torch.Tensor]:
        cache = TurboQuantCache(model.config, cache_policy("fp16"))
        context = (
            CustomAttentionRouter(model, kv_read_contract=CURRENT_PACKED)
            if custom
            else nullcontext()
        )
        outputs = []
        with torch.inference_mode(), context:
            outputs.append(
                model(
                    input_ids=tokens[:, :6],
                    past_key_values=cache,
                    use_cache=True,
                ).logits
            )
            outputs.append(
                model(
                    input_ids=tokens[:, 6 : 6 + second_rows],
                    past_key_values=cache,
                    use_cache=True,
                ).logits
            )
        return outputs

    stock = run(custom=False)
    custom = run(custom=True)
    custom_prefix = run(custom=True, second_rows=5)

    assert torch.allclose(custom[0], stock[0], atol=5e-4)
    assert torch.allclose(custom[1], stock[1], atol=5e-4)
    assert torch.allclose(custom[1][:, :5], custom_prefix[1], atol=5e-4)


def test_custom_attention_never_materializes_the_cache(monkeypatch):
    """The point of the operator: consume packed chunks, never rebuild the cache."""

    model = _tiny_model()
    tokens = _tokens()
    calls: list[int] = []
    original = TurboQuantCacheLayer.materialize

    def counting(self):
        calls.append(1)
        return original(self)

    monkeypatch.setattr(TurboQuantCacheLayer, "materialize", counting)

    hybrid_forward(
        model, tokens, TorchExecutor(), policy="tq4-lm", decode_steps=3,
        custom_attention=True,
    )
    assert calls == [], f"custom attention materialized the cache {len(calls)} times"

    # Contrast: the stock path does rebuild it, which is what we are avoiding.
    calls.clear()
    hybrid_forward(
        model, tokens, TorchExecutor(), policy="tq4-lm", decode_steps=3,
        custom_attention=False,
    )
    assert calls, "stock path unexpectedly avoided materialize; contrast is meaningless"


def test_custom_attention_router_restores_forward():
    model = _tiny_model()
    attention = model.model.layers[0].self_attn
    router = CustomAttentionRouter(model).install()
    assert "forward" in attention.__dict__
    router.remove()
    assert "forward" not in attention.__dict__


def test_custom_attention_router_validates_current_packed_contract():
    model = _tiny_model()
    assert (
        CustomAttentionRouter(model, kv_read_contract=CURRENT_PACKED).kv_read_contract
        == CURRENT_PACKED
    )
    with pytest.raises(ValueError, match="unsupported KV read contract"):
        CustomAttentionRouter(model, kv_read_contract="unknown")  # type: ignore[arg-type]


def test_current_packed_router_never_calls_exact_current_operator(monkeypatch):
    model = _tiny_model()
    cache = TurboQuantCache(model.config, cache_policy("tq4-lm"))
    calls: list[int] = []
    cache_only = attention_module.turboquant_cache_only_attention

    def counting_cache_only(*args, **kwargs):
        calls.append(1)
        return cache_only(*args, **kwargs)

    def forbidden_exact_current(*_args, **_kwargs):
        raise AssertionError("CURRENT_PACKED routed through exact-current attention")

    monkeypatch.setattr(
        attention_module, "turboquant_cache_only_attention", counting_cache_only
    )
    monkeypatch.setattr(attention_module, "turboquant_attention", forbidden_exact_current)

    with torch.inference_mode(), CustomAttentionRouter(
        model, kv_read_contract=CURRENT_PACKED
    ):
        model(
            input_ids=_tokens(length=3),
            past_key_values=cache,
            use_cache=True,
        )
    assert calls == [1, 1]
