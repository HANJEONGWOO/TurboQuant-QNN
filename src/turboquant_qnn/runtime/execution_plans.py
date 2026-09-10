"""Public execution-plan names and aliases for immutable historical artifacts."""

DECODER_LAYER_ALIASES = {
    "decoder-layer-split": "decoder-layer-separate-encode-attention",
    "decoder-layer-fused": "decoder-layer-fused-encode-attention",
    "decoder-layer": "decoder-layer-fused-encode-attention",
}
DECODER_LAYER_PLANS = (
    "decoder-layer-separate-encode-attention",
    "decoder-layer-fused-encode-attention",
    *DECODER_LAYER_ALIASES,
)
EXECUTION_PLANS = (
    "auto", "head-head", "head-layer", "layer-head", "layer-layer",
    "decoder-layer-separate-encode-attention", "decoder-layer-fused-encode-attention", "layer-fused",
    "encode-attention", *DECODER_LAYER_ALIASES,
)


def canonical_execution_plan(plan: str) -> str:
    return {**DECODER_LAYER_ALIASES,
            "encode-attention": "layer-fused"}.get(plan, plan)


def decoder_layer_graph_name(layer: int, rows: int, plan: str) -> str:
    plan = canonical_execution_plan(plan)
    if plan not in DECODER_LAYER_PLANS:
        raise ValueError("not a decoder-layer execution plan")
    # QNN context binaries bind these names. A CLI rename must not change them.
    variant = "split_" if plan == "decoder-layer-separate-encode-attention" else ""
    return f"tq_decoder_layer_{variant}l{layer:03d}_r{rows}"
