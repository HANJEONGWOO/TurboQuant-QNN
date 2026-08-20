from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import AutoModelForCausalLM, Qwen3Config

from turboquant_qnn.runtime import (
    HybridRouter,
    SharedKVLayout,
    TorchExecutor,
    hybrid_forward,
    reference_logits,
)
from turboquant_qnn.runtime.layout_probe import verify_head_order
from turboquant_qnn.runtime.routing import DEFAULT_TARGETS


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


# --- SharedKVLayout contract -------------------------------------------------


def test_layout_roundtrip_projection_and_cache():
    layout = SharedKVLayout(num_kv_heads=2, head_dim=16)
    assert layout.projection_features == 32
    projection = torch.randn(1, 5, 32)
    cache = layout.reshape_projection_to_cache(projection)
    assert tuple(cache.shape) == (1, 2, 5, 16)
    layout.validate_cache_boundary(cache)
    restored = layout.reshape_cache_to_projection(cache)
    assert torch.equal(restored, projection)


def test_layout_rejects_wrong_feature_width():
    layout = SharedKVLayout(num_kv_heads=2, head_dim=16)
    with pytest.raises(ValueError):
        layout.validate_projection_output(torch.randn(1, 5, 30))
    with pytest.raises(ValueError):
        layout.validate_cache_boundary(torch.randn(1, 3, 5, 16))


def test_layout_from_text_config_matches_model():
    model = _tiny_model()
    layout = SharedKVLayout.from_text_config(model.config.get_text_config(decoder=True))
    assert layout == SharedKVLayout(num_kv_heads=2, head_dim=16)


# --- routing mechanics -------------------------------------------------------


def test_router_installs_and_restores_forward_exactly():
    model = _tiny_model()
    # 2 layers * (4 attn proj + 3 mlp proj) = 14 routed ops.
    executor = TorchExecutor()
    router = HybridRouter(model, executor)
    router.install()
    assert len(router.ops) == 14
    assert all(op.suffix in DEFAULT_TARGETS for op in router.ops.values())
    # No instance-level forward existed before, so removal must expose the class method.
    q_proj = model.model.layers[0].self_attn.q_proj
    assert "forward" in q_proj.__dict__
    router.remove()
    assert "forward" not in q_proj.__dict__


def test_router_records_expected_calls():
    model = _tiny_model()
    executor = TorchExecutor(record_calls=True)
    tokens = _tokens()
    with HybridRouter(model, executor):
        with torch.inference_mode():
            model(input_ids=tokens, use_cache=False)
    # Each of the 14 routed ops is invoked once per forward pass.
    assert len(executor.calls) == 14
    assert sum(name.endswith("k_proj") for name in executor.calls) == 2


# --- end-to-end correctness --------------------------------------------------


def test_torch_hybrid_matches_reference_bit_exact_fp16_policy():
    model = _tiny_model()
    tokens = _tokens()
    reference = reference_logits(model, tokens, policy="fp16")
    result = hybrid_forward(model, tokens, TorchExecutor(), policy="fp16")
    # TorchExecutor is F.linear, identical to nn.Linear -> bit-exact logits.
    assert torch.equal(result.logits, reference)
    assert result.routed_ops and len(result.routed_ops) == 14
    assert result.cache_seq_length == tokens.shape[1]


def test_kv_compression_is_inert_without_decode_steps():
    """A single prefill never reads the compressed cache back.

    ``TurboQuantCache.update`` returns the exact current K/V while
    ``past_length == 0``, so a prefill-only harness compares fp16 against a
    compressed policy and sees no difference at all.  Pinning that here keeps a
    prefill-only comparison from being mistaken for evidence about compression.
    """

    model = _tiny_model()
    tokens = _tokens()
    exact = reference_logits(model, tokens, policy="fp16", decode_steps=0)
    compressed = reference_logits(model, tokens, policy="tq4-lm", decode_steps=0)
    assert torch.equal(exact, compressed)


def test_kv_compression_actually_engages_during_decode():
    """With decode steps the compressed cache is read back and must change logits."""

    model = _tiny_model()
    tokens = _tokens()
    exact = reference_logits(model, tokens, policy="fp16", decode_steps=3)
    compressed = reference_logits(model, tokens, policy="tq4-lm", decode_steps=3)
    assert not torch.equal(exact, compressed), (
        "tq4-lm produced identical logits to fp16 during decode; the compressed "
        "path is not being exercised"
    )


def test_torch_hybrid_matches_reference_under_quantized_policy_with_decode():
    model = _tiny_model()
    tokens = _tokens()
    # decode_steps drives past_length > 0, so materialize()/GQA/mask paths run.
    reference = reference_logits(model, tokens, policy="tq4-lm", decode_steps=3)
    result = hybrid_forward(
        model, tokens, TorchExecutor(), policy="tq4-lm", decode_steps=3
    )
    # Same KV quantization on both sides; routing must not perturb the result.
    assert torch.equal(result.logits, reference)
    assert result.cache_seq_length == tokens.shape[1]


def test_decode_steps_are_validated():
    model = _tiny_model()
    tokens = _tokens(length=6)
    with pytest.raises(ValueError):
        reference_logits(model, tokens, decode_steps=6)
    with pytest.raises(ValueError):
        reference_logits(model, tokens, decode_steps=-1)


def test_head_order_is_head_major_end_to_end():
    """Shape checks cannot catch a permuted head axis; drive the model instead."""

    model = _tiny_model()
    tokens = _tokens(length=5)
    layout = verify_head_order(model, tokens)
    assert layout == SharedKVLayout(num_kv_heads=2, head_dim=16)


def test_hybrid_layout_verification_runs():
    model = _tiny_model()
    tokens = _tokens()
    result = hybrid_forward(model, tokens, TorchExecutor(), policy="fp16", verify_layout=True)
    assert result.layout == SharedKVLayout(num_kv_heads=2, head_dim=16)
