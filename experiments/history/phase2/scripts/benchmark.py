#!/usr/bin/env python3
"""Historical benchmark: measure what the Phase 2 hybrid split costs.

Phase 2 had no latency or memory numbers at all, so there was no evidence about
whether routing projection/MLP away from torch is worth anything. This records
three configurations on the same input:

* ``reference``   -- unrouted CPU model (baseline)
* ``torch_routed``-- routed through :class:`TorchExecutor` (pure routing overhead)
* ``qnn_routed``  -- routed through the QAIRT backend (``--qnn``)

Read the QNN numbers as the cost of *this correctness harness*, not of an HTP
deployment: it spawns one ``qnn-net-run`` process per op and moves activations
through raw files on disk. Build time (one-off, cached) is reported separately
from execution time so the two are not conflated.
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import torch

from turboquant_qnn.runtime import (
    QnnEnv,
    QnnLinearExecutor,
    TorchExecutor,
    hybrid_forward,
    reference_logits,
)
from turboquant_qnn.runtime.runner import first_n_layers

TEXT = (
    "TurboQuant runs projection and MLP on the accelerator while attention keeps "
    "the compressed KV cache on the CPU."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--policy", default="tq4-lm-wht")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--decode-steps", type=int, default=2)
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--qnn", action="store_true", help="also time the QAIRT backend")
    parser.add_argument("--weight-bits", type=int, default=None)
    parser.add_argument("--cache-dir", default=".qnn_cache")
    parser.add_argument("--out", type=Path, help="write the report as JSON here")
    return parser.parse_args()


def peak_rss_bytes() -> int:
    # ru_maxrss is kilobytes on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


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
        return model, torch.randint(0, 256, (1, min(args.max_tokens, 16)))

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=args.local_files_only, dtype=torch.float32
    ).eval()
    tokens = tokenizer(
        TEXT, return_tensors="pt", add_special_tokens=True, truncation=True,
        max_length=args.max_tokens,
    ).input_ids
    return model, tokens


def timed(fn):
    started = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - started


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    model, tokens = load_model(args)
    predicate = first_n_layers(args.max_layers) if args.max_layers is not None else None
    common = dict(policy=args.policy, decode_steps=args.decode_steps)

    report: dict[str, object] = {
        "model": "tiny-random" if args.tiny else args.model,
        "tokens": int(tokens.shape[1]),
        "decode_steps": args.decode_steps,
        "policy": args.policy,
        "routed_layers": "all" if predicate is None else f"[0,{args.max_layers})",
        "torch_threads": torch.get_num_threads(),
        "configurations": {},
    }

    # Warm up first: the very first forward pays lazy init and would otherwise
    # make everything measured after it look artificially fast.
    reference_logits(model, tokens, **common)

    _, reference_seconds = timed(lambda: reference_logits(model, tokens, **common))
    report["configurations"]["reference"] = {"seconds": reference_seconds}

    torch_result, torch_seconds = timed(
        lambda: hybrid_forward(model, tokens, TorchExecutor(), op_predicate=predicate, **common)
    )
    report["configurations"]["torch_routed"] = {
        "seconds": torch_seconds,
        "routed_ops": len(torch_result.routed_ops),
        "overhead_vs_reference": torch_seconds / reference_seconds - 1.0,
    }
    report["kv_payload_bytes"] = torch_result.kv_payload_bytes
    report["kv_static_bytes"] = torch_result.kv_static_bytes

    if args.qnn:
        executor = QnnLinearExecutor(
            QnnEnv.discover(), cache_dir=args.cache_dir, weight_bits=args.weight_bits
        )
        _, qnn_seconds = timed(
            lambda: hybrid_forward(model, tokens, executor, op_predicate=predicate, **common)
        )
        cold_builds = executor.builds
        runs_before_warm = executor.runs
        # A second pass reuses every cached DLC, isolating execution from build.
        _, warm_seconds = timed(
            lambda: hybrid_forward(model, tokens, executor, op_predicate=predicate, **common)
        )
        warm_runs = executor.runs - runs_before_warm
        report["configurations"]["qnn_routed"] = {
            "seconds_cold": qnn_seconds,
            "seconds_warm": warm_seconds,
            "dlc_builds": cold_builds,
            "builds_during_warm": executor.builds - cold_builds,
            "qnn_runs_warm": warm_runs,
            "seconds_per_op_warm": warm_seconds / max(warm_runs, 1),
            "cache_nbytes": executor.cache_nbytes,
            "slowdown_vs_reference_warm": warm_seconds / reference_seconds,
            "weight_bits": args.weight_bits,
        }

    report["peak_rss_bytes"] = peak_rss_bytes()

    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
