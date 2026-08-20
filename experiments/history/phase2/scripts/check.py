#!/usr/bin/env python3
"""Historical Phase 2 milestone A check on a real model.

Runs a hybrid forward -- projection/MLP routed through the reference
``TorchExecutor``, attention + TurboQuant KV cache on the CPU model -- and diffs
the logits against the unrouted reference for the same cache policy.  With the
Torch executor the two must match to floating-point round-off, which validates
the projection/MLP <-> attention decomposition and the shared KV layout before
any QNN backend is wired in.
"""
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from turboquant_qnn.runtime import TorchExecutor, hybrid_forward, reference_logits

DEFAULT_TEXT = (
    "TurboQuant partitions a decoder forward pass: linear projections and the "
    "MLP run on the accelerator while attention keeps the compressed KV cache "
    "on the CPU. This check confirms the split reproduces the reference logits."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision")
    parser.add_argument("--policy", default="fp16", help="cache preset, e.g. fp16, tq4-lm, tq4-lm-wht")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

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

    reference = reference_logits(model, tokens, policy=args.policy)
    result = hybrid_forward(model, tokens, TorchExecutor(), policy=args.policy)

    diff = (result.logits.float() - reference.float()).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()

    ref_argmax = reference.argmax(dim=-1)
    hyb_argmax = result.logits.argmax(dim=-1)
    argmax_match = torch.equal(ref_argmax, hyb_argmax)

    print(f"model              : {args.model}")
    print(f"policy             : {args.policy}")
    print(f"tokens             : {tokens.shape[1]}")
    print(f"routed linear ops  : {len(result.routed_ops)}")
    print(f"cache seq length   : {result.cache_seq_length}")
    print(f"kv layout          : {result.layout}")
    print(f"logits max |diff|  : {max_abs:.3e}")
    print(f"logits mean |diff| : {mean_abs:.3e}")
    print(f"argmax token match : {argmax_match}")

    tolerance = 1e-3
    if max_abs > tolerance or not argmax_match:
        raise SystemExit(
            f"hybrid logits diverged from reference (max |diff|={max_abs:.3e} > {tolerance})"
        )
    print("\nOK: hybrid decomposition reproduces the reference within tolerance.")


if __name__ == "__main__":
    main()
