#!/usr/bin/env python3
"""Phase 2 milestone B1 check: projection/MLP on the QAIRT x86 QNN backend.

Routes the decoder's linear/MLP ops through :class:`QnnLinearExecutor` (each op
compiled to a baked-weight FP32 DLC and executed with ``qnn-net-run``) while
attention + the TurboQuant KV cache stay on the CPU model, then diffs the logits
against the unrouted torch reference.

Examples::

    # fast, fully routed synthetic model
    python scripts/phase2_qnn_check.py --tiny

    # real model, first 2 decoder layers routed to QNN (rest native)
    python scripts/phase2_qnn_check.py --model Qwen/Qwen3-1.7B --max-layers 2
"""
from __future__ import annotations

import argparse
import time

import torch

from turboquant_qnn.phase2 import (
    QnnEnv,
    QnnLinearExecutor,
    TorchExecutor,
    hybrid_forward,
    reference_logits,
)
from turboquant_qnn.phase2.runner import first_n_layers

DEFAULT_TEXT = (
    "TurboQuant runs projection and MLP on the accelerator while attention keeps "
    "the compressed KV cache on the CPU."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision")
    parser.add_argument("--policy", default="fp16")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument(
        "--decode-steps",
        type=int,
        default=0,
        help=(
            "run the trailing N tokens as single-token steps so the compressed KV "
            "cache is actually read back (and the QNN M=1 graphs are exercised)"
        ),
    )
    parser.add_argument(
        "--max-layers",
        type=int,
        default=None,
        help="route only decoder layers [0, max-layers) through QNN (default: all)",
    )
    parser.add_argument("--cache-dir", default=".qnn_cache")
    parser.add_argument("--sdk-root", default=None)
    parser.add_argument(
        "--weight-bits",
        type=int,
        default=None,
        help="quantize linear weights to this bitwidth (W<bits>A16 on HTP); default: FP32 on CPU",
    )
    parser.add_argument("--act-bits", type=int, default=16)
    parser.add_argument(
        "--min-argmax-agree",
        type=float,
        default=None,
        help=(
            "minimum argmax agreement for quantized runs; default 0.95 for >=8-bit "
            "weights, 0.0 for 4-bit (naive RTN is known lossy end-to-end)"
        ),
    )
    parser.add_argument(
        "--min-logit-std",
        type=float,
        default=1e-3,
        help="fail if the produced logits are degenerate (std at or below this)",
    )
    parser.add_argument(
        "--min-cosine",
        type=float,
        default=0.99,
        help=(
            "minimum cosine similarity against the reference logits; applies to "
            "every configuration so a wrong-but-finite output cannot pass"
        ),
    )
    parser.add_argument(
        "--custom-attention",
        action="store_true",
        help=(
            "use the CPU TurboQuant attention operator, which streams the packed "
            "cache instead of materializing it"
        ),
    )
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="use a small random Qwen3 (all layers routed) for a fast end-to-end check",
    )
    parser.add_argument("--tolerance", type=float, default=2e-2)
    return parser.parse_args()


def resolve_min_argmax_agree(args) -> float:
    """Argmax-agreement floor for a quantized run.

    Naive 4-bit round-to-nearest is known to be lossy end to end, so it only has
    to clear the sanity gates; 8-bit and wider must still track the reference.
    """

    if args.min_argmax_agree is not None:
        return args.min_argmax_agree
    return 0.95 if (args.weight_bits or 0) >= 8 else 0.0


def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.tiny:
        from transformers import Qwen3Config

        torch.manual_seed(0)
        config = Qwen3Config(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=128,
            tie_word_embeddings=True,
        )
        model = AutoModelForCausalLM.from_config(config).eval().to(torch.float32)
        tokens = torch.randint(0, 256, (1, min(args.max_tokens, 16)))
        return model, tokens

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, local_files_only=args.local_files_only
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        local_files_only=args.local_files_only,
        dtype=torch.float32,
    ).eval()
    model.to("cpu")
    tokens = tokenizer(
        DEFAULT_TEXT,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=args.max_tokens,
    ).input_ids
    return model, tokens


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    env = QnnEnv.discover(sdk_root=args.sdk_root)
    executor = QnnLinearExecutor(
        env,
        cache_dir=args.cache_dir,
        weight_bits=args.weight_bits,
        act_bits=args.act_bits,
        verbose=True,
    )

    model, tokens = load_model(args)
    predicate = first_n_layers(args.max_layers) if args.max_layers is not None else None

    weights = "FP32/CPU" if not args.weight_bits else f"W{args.weight_bits}A{args.act_bits}/HTP"
    print(f"sdk_root   : {env.sdk_root}")
    print(f"model      : {'tiny-random' if args.tiny else args.model}")
    attention = "turboquant-cpu(streamed)" if args.custom_attention else "stock(materialized)"
    print(
        f"tokens     : {tokens.shape[1]}  policy: {args.policy}  weights: {weights}"
        f"  decode_steps: {args.decode_steps}"
    )
    print(f"attention  : {attention}")
    print(f"routed     : {'layers[0,%d)' % args.max_layers if predicate else 'all layers'}")

    reference = reference_logits(
        model, tokens, policy=args.policy, decode_steps=args.decode_steps
    )

    started = time.perf_counter()
    result = hybrid_forward(
        model,
        tokens,
        executor,
        policy=args.policy,
        op_predicate=predicate,
        decode_steps=args.decode_steps,
        custom_attention=args.custom_attention,
    )
    elapsed = time.perf_counter() - started

    logits = result.logits.float()
    reference = reference.float()
    diff = (logits - reference).abs()
    max_abs = diff.max().item()
    argmax_agree = (reference.argmax(-1) == logits.argmax(-1)).float().mean().item()
    finite = bool(torch.isfinite(logits).all())
    logit_std = logits.std().item()
    cosine = torch.nn.functional.cosine_similarity(
        logits.reshape(1, -1), reference.reshape(1, -1)
    ).item()
    relative_rms = (
        (logits - reference).norm() / reference.norm().clamp_min(1e-12)
    ).item()

    print(f"routed ops : {len(result.routed_ops)}")
    print(f"qnn builds : {executor.builds}   qnn runs: {executor.runs}")
    print(f"kv layout  : {result.layout}")
    print(f"elapsed    : {elapsed:.1f}s")
    print(f"logits finite    : {finite}")
    print(f"logits std       : {logit_std:.4f}")
    print(f"logits max|diff| : {max_abs:.3e}")
    print(f"relative RMS     : {relative_rms:.2%}")
    print(f"cosine           : {cosine:.5f}")
    print(f"argmax agree     : {argmax_agree:.1%}")

    # Sanity gates apply to EVERY configuration: a run returning NaN/Inf, a
    # degenerate constant tensor, or output that simply does not track the
    # reference is a failure no matter how lossy the weights are.
    failures: list[str] = []
    if not finite:
        failures.append("logits contain NaN/Inf")
    if logit_std <= args.min_logit_std:
        failures.append(f"logits degenerate (std={logit_std:.3e} <= {args.min_logit_std})")
    if cosine < args.min_cosine:
        failures.append(f"cosine {cosine:.5f} < required {args.min_cosine}")

    if args.weight_bits:
        floor = resolve_min_argmax_agree(args)
        print(f"argmax floor     : {floor:.1%}")
        if argmax_agree < floor:
            failures.append(f"argmax agreement {argmax_agree:.1%} < required {floor:.1%}")
    else:
        if max_abs > args.tolerance:
            failures.append(f"max|diff| {max_abs:.3e} > tolerance {args.tolerance}")
        if argmax_agree < 1.0:
            failures.append(f"argmax agreement {argmax_agree:.1%} < 100%")

    if failures:
        raise SystemExit("FAIL: " + "; ".join(failures))
    print(f"\nOK: {weights} hybrid passed all gates.")


if __name__ == "__main__":
    main()
