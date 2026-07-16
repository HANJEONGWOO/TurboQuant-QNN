#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as functional
from transformers import AutoModelForCausalLM, AutoTokenizer

from turboquant_qnn import preset, preset_names
from turboquant_qnn.hf_cache import TurboQuantCache


DEFAULT_TEXT = """
TurboQuant compresses key and value vectors online. A CPU reference should favor
reproducibility and measurable correctness before introducing accelerator-specific
fusion. This short built-in sample is only a smoke test; use a representative local
corpus for a meaningful perplexity comparison.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare TurboQuant KV presets on a Hugging Face model")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--modes", default=",".join(preset_names()))
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def evaluate(model, token_ids: torch.Tensor, mode: str, chunk_size: int) -> dict[str, float | int | str]:
    cache = TurboQuantCache(model.config, preset(mode))
    negative_log_likelihood = 0.0
    target_count = 0
    started = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, token_ids.shape[1] - 1, chunk_size):
            stop = min(start + chunk_size, token_ids.shape[1] - 1)
            inputs = token_ids[:, start:stop]
            targets = token_ids[:, start + 1 : stop + 1]
            outputs = model(input_ids=inputs, past_key_values=cache, use_cache=True)
            loss = functional.cross_entropy(
                outputs.logits.reshape(-1, outputs.logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            )
            negative_log_likelihood += loss.item()
            target_count += targets.numel()

    elapsed = time.perf_counter() - started
    return {
        "mode": mode,
        "tokens": target_count,
        "perplexity": math.exp(negative_log_likelihood / target_count),
        "seconds": elapsed,
        "tokens_per_second": target_count / elapsed,
        "kv_payload_bytes": cache.payload_nbytes,
        "kv_static_bytes": cache.static_nbytes,
    }


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    unknown = sorted(set(modes) - set(preset_names()))
    if unknown:
        raise ValueError(f"unknown modes: {', '.join(unknown)}")

    text = args.text_file.read_text(encoding="utf-8") if args.text_file else DEFAULT_TEXT
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    ).to("cpu")
    model.eval()

    token_ids = tokenizer(text, return_tensors="pt", add_special_tokens=True).input_ids[:, : args.max_tokens]
    if token_ids.shape[1] < 2:
        raise ValueError("evaluation text must contain at least two tokens")

    results = [evaluate(model, token_ids, mode, args.chunk_size) for mode in modes]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
