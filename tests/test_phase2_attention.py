from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import AutoModelForCausalLM, Qwen3Config

from turboquant_qnn.hf_cache import TurboQuantCacheLayer
from turboquant_qnn.phase2 import TorchExecutor, hybrid_forward, reference_logits
from turboquant_qnn.phase2.attention import _repeat_kv, turboquant_attention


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
    from turboquant_qnn.phase2.attention import CustomAttentionRouter

    model = _tiny_model()
    attention = model.model.layers[0].self_attn
    router = CustomAttentionRouter(model).install()
    assert "forward" in attention.__dict__
    router.remove()
    assert "forward" not in attention.__dict__
