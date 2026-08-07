#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as functional
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

from turboquant_qnn.hf_cache import (
    KV_READ_CONTRACTS,
    KV_READ_CURRENT_PACKED,
    TurboQuantCache,
    cache_policy,
    cache_policy_names,
)


DEFAULT_TEXT = """
TurboQuant compresses key and value vectors online. The reference cache should favor
reproducibility and measurable correctness before introducing accelerator-specific
fusion. This short built-in sample is only a smoke test; use a representative local
corpus for a meaningful perplexity comparison.
"""

DEFAULT_MODEL = "Qwen/Qwen3-8B"
ROOT = Path(__file__).resolve().parents[1]
FINGERPRINTED_SOURCES = (
    Path(__file__).resolve(),
    ROOT / "src" / "turboquant_qnn" / "codebooks.py",
    ROOT / "src" / "turboquant_qnn" / "config.py",
    ROOT / "src" / "turboquant_qnn" / "hf_cache.py",
    ROOT / "src" / "turboquant_qnn" / "metrics.py",
    ROOT / "src" / "turboquant_qnn" / "packing.py",
    ROOT / "src" / "turboquant_qnn" / "quantizer.py",
    ROOT / "src" / "turboquant_qnn" / "rotations.py",
)
DTYPES = {
    "auto": "auto",
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare TurboQuant KV presets on a Hugging Face model")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="pin a Hugging Face model/tokenizer revision")
    parser.add_argument(
        "--device",
        default="auto",
        help="model/attention device: auto, cpu, cuda, or an explicit device such as cuda:0",
    )
    parser.add_argument(
        "--dtype",
        choices=tuple(DTYPES),
        default="auto",
        help="model weight dtype; auto follows the checkpoint config (BF16 for Qwen3-8B)",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text-file", type=Path)
    source.add_argument(
        "--dataset",
        help="Hugging Face dataset name, for example 'wikitext'",
    )
    parser.add_argument("--dataset-config", help="dataset configuration, for example 'wikitext-2-raw-v1'")
    parser.add_argument("--dataset-revision", help="pin a Hugging Face dataset revision")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--dataset-text-column", default="text")
    parser.add_argument("--dataset-max-rows", type=int, default=10_000)
    parser.add_argument(
        "--modes",
        default=",".join(cache_policy_names()),
        help=(
            "comma-separated KV-cache policies; "
            f"available: {', '.join(cache_policy_names())}"
        ),
    )
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument(
        "--prefill-tokens",
        type=int,
        default=0,
        help="process this many initial input tokens in one prefill call before chunked evaluation",
    )
    parser.add_argument(
        "--score-decode-only",
        action="store_true",
        help="exclude prefill targets from perplexity; requires --prefill-tokens",
    )
    parser.add_argument(
        "--kv-read-contract",
        choices=KV_READ_CONTRACTS,
        default=KV_READ_CURRENT_PACKED,
        help=(
            "which representation of the current chunk attention reads. "
            "'current_packed' (default) stores the current chunk compressed and "
            "reads every position, including that chunk, back out of the packed "
            "cache; it is the Phase-1 research baseline. 'exact_current' "
            "restores only prior chunks from the packed cache and passes the "
            "current chunk through at its original projection precision. Both "
            "store identically; they differ only in what is read"
        ),
    )
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument(
        "--max-relative-perplexity-delta",
        type=float,
        help="exit non-zero if a compressed preset exceeds this fp16-relative delta",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def evaluation_segments(
    target_tokens: int,
    chunk_size: int,
    prefill_tokens: int = 0,
    score_decode_only: bool = False,
) -> tuple[tuple[int, int, bool], ...]:
    """Return ``(start, stop, score)`` segments for prefill + incremental scoring."""

    if target_tokens < 1:
        raise ValueError("target-tokens must be positive")
    if chunk_size < 1:
        raise ValueError("chunk-size must be positive")
    if prefill_tokens < 0:
        raise ValueError("prefill-tokens cannot be negative")
    if score_decode_only and prefill_tokens == 0:
        raise ValueError("score-decode-only requires prefill-tokens")

    segments: list[tuple[int, int, bool]] = []
    start = 0
    if prefill_tokens:
        stop = min(prefill_tokens, target_tokens)
        segments.append((0, stop, not score_decode_only))
        start = stop
    while start < target_tokens:
        stop = min(start + chunk_size, target_tokens)
        segments.append((start, stop, True))
        start = stop
    return tuple(segments)


def evaluate(
    model,
    token_ids: torch.Tensor,
    mode: str,
    chunk_size: int,
    prefill_tokens: int = 0,
    score_decode_only: bool = False,
    kv_read_contract: str = KV_READ_CURRENT_PACKED,
) -> dict[str, float | int | str | bool]:
    if kv_read_contract not in KV_READ_CONTRACTS:
        raise ValueError(
            f"unsupported KV read contract: {kv_read_contract!r}; "
            f"expected one of {', '.join(KV_READ_CONTRACTS)}"
        )
    cache = TurboQuantCache(
        model.config, cache_policy(mode, kv_read_contract=kv_read_contract)
    )
    negative_log_likelihood = 0.0
    target_count = 0
    processed_target_count = 0
    execution_device = token_ids.device
    segments = evaluation_segments(
        token_ids.shape[1] - 1,
        chunk_size,
        prefill_tokens,
        score_decode_only,
    )
    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
        torch.cuda.reset_peak_memory_stats(execution_device)
    started = time.perf_counter()

    with torch.inference_mode():
        for start, stop, score in segments:
            inputs = token_ids[:, start:stop]
            targets = token_ids[:, start + 1 : stop + 1]
            outputs = model(input_ids=inputs, past_key_values=cache, use_cache=True)
            processed_target_count += targets.numel()
            if score:
                loss = summed_cross_entropy(outputs.logits, targets)
                negative_log_likelihood += loss.item()
                target_count += targets.numel()

    if target_count == 0:
        raise ValueError("evaluation selection did not contain any scored decode tokens")

    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
    elapsed = time.perf_counter() - started
    key_config = cache.policy.key_quantization
    value_config = cache.policy.value_quantization
    uses_qjl = key_config.qjl or value_config.qjl
    result: dict[str, float | int | str | bool] = {
        "mode": mode,
        "tokens": target_count,
        "processed_tokens": processed_target_count,
        "evaluation_steps": len(segments),
        "prefill_tokens": min(prefill_tokens, token_ids.shape[1] - 1),
        "chunk_size": chunk_size,
        "score_decode_only": score_decode_only,
        "kv_read_contract": cache.policy.kv_read_contract,
        "perplexity": math.exp(negative_log_likelihood / target_count),
        "seconds": elapsed,
        "tokens_per_second": target_count / elapsed,
        "kv_payload_bytes": cache.payload_nbytes,
        "kv_exact_payload_bytes": cache.exact_payload_nbytes,
        "kv_static_bytes": cache.static_nbytes,
        "key_effective_index_bits": cache.policy.key_quantization.effective_bits(
            cache.head_dim
        ),
        "value_effective_index_bits": cache.policy.value_quantization.effective_bits(
            cache.head_dim
        ),
        "key_qjl": key_config.qjl,
        "value_qjl": value_config.qjl,
        "qjl_projection": "orthogonal" if uses_qjl else "none",
        "attention_device": str(execution_device),
        "cache_storage_device": "cpu",
    }
    if execution_device.type == "cuda":
        result["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(execution_device)
        result["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(execution_device)
    return result


def summed_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Accumulate language-model NLL in FP32 even when model logits are BF16."""

    return functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="sum",
    )


def load_evaluation_text(args: argparse.Namespace) -> str:
    if args.text_file is not None:
        return args.text_file.read_text(encoding="utf-8")
    if args.dataset is None:
        return DEFAULT_TEXT
    if args.dataset_max_rows < 1:
        raise ValueError("dataset-max-rows must be positive")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "dataset evaluation requires the 'datasets' package; install the project with the 'eval' extra"
        ) from exc

    dataset_id = "Salesforce/wikitext" if args.dataset == "wikitext" else args.dataset
    dataset_config = args.dataset_config
    if dataset_id == "Salesforce/wikitext" and dataset_config is None:
        dataset_config = "wikitext-2-raw-v1"
    dataset = load_dataset(
        dataset_id,
        dataset_config,
        split=args.dataset_split,
        revision=args.dataset_revision,
    )
    if args.dataset_text_column not in dataset.column_names:
        choices = ", ".join(dataset.column_names)
        raise ValueError(
            f"dataset has no {args.dataset_text_column!r} column; available columns: {choices}"
        )

    rows = dataset[: args.dataset_max_rows]
    parts: list[str] = []
    for value in rows[args.dataset_text_column]:
        if value is not None and str(value).strip():
            parts.append(str(value))
    if not parts:
        raise ValueError("dataset selection did not contain any non-empty evaluation text")
    return "\n\n".join(parts)


def add_fp16_deltas(
    results: list[dict[str, float | int | str | bool]], fp16_perplexity: float
) -> None:
    if not math.isfinite(fp16_perplexity) or fp16_perplexity <= 0:
        raise ValueError("fp16 perplexity must be finite and positive")
    for result in results:
        perplexity = float(result["perplexity"])
        if not math.isfinite(perplexity) or perplexity <= 0:
            raise ValueError(f"{result['mode']} perplexity must be finite and positive")
        result["perplexity_delta_vs_fp16"] = perplexity - fp16_perplexity
        result["relative_perplexity_delta_vs_fp16"] = perplexity / fp16_perplexity - 1.0


def resolve_device(requested: str) -> torch.device:
    """Resolve one execution device and fail before loading a multi-billion parameter model."""

    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(requested)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid device: {requested}") from exc
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
    elif device.type != "cpu":
        raise ValueError("evaluate_hf supports cpu or cuda model execution only")
    return device


def resolve_dtype(
    requested: str,
    device: torch.device,
    checkpoint_dtype: torch.dtype | None = None,
) -> str | torch.dtype:
    dtype = DTYPES[requested]
    effective_dtype = checkpoint_dtype if dtype == "auto" else dtype
    if (
        device.type == "cuda"
        and effective_dtype == torch.bfloat16
        and torch.cuda.get_device_capability(device)[0] < 8
    ):
        source = "checkpoint auto dtype" if dtype == "auto" else "bfloat16"
        raise RuntimeError(f"{source} requires BF16, but the selected CUDA device does not support it")
    return dtype


def model_load_kwargs(device: torch.device, dtype: str | torch.dtype) -> dict[str, object]:
    """Build loading kwargs without first materializing the 8B checkpoint in host RAM."""

    kwargs: dict[str, object] = {"dtype": dtype}
    if device.type == "cuda":
        if importlib.util.find_spec("accelerate") is None:
            raise ImportError(
                "CUDA direct loading requires accelerate; install the project with the 'eval' extra"
            )
        kwargs["device_map"] = {"": str(device)}
        kwargs["low_cpu_mem_usage"] = True
    return kwargs


def evaluation_source_sha256() -> str:
    digest = hashlib.sha256()
    for path in FINGERPRINTED_SOURCES:
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.max_relative_perplexity_delta is not None and args.max_relative_perplexity_delta < 0:
        raise ValueError("max-relative-perplexity-delta cannot be negative")
    if args.max_tokens < 2:
        raise ValueError("max-tokens must be at least two")
    if args.chunk_size < 1:
        raise ValueError("chunk-size must be positive")
    if args.prefill_tokens < 0:
        raise ValueError("prefill-tokens cannot be negative")
    if args.score_decode_only and args.prefill_tokens == 0:
        raise ValueError("score-decode-only requires prefill-tokens")
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    device = resolve_device(args.device)

    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    unknown = sorted(set(modes) - set(cache_policy_names()))
    if unknown:
        raise ValueError(f"unknown modes: {', '.join(unknown)}")

    text = load_evaluation_text(args)
    dataset_id = (
        "Salesforce/wikitext" if args.dataset == "wikitext" else args.dataset
    )
    dataset_config = args.dataset_config
    if dataset_id == "Salesforce/wikitext" and dataset_config is None:
        dataset_config = "wikitext-2-raw-v1"
    config = AutoConfig.from_pretrained(
        args.model,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    dtype = resolve_dtype(args.dtype, device, getattr(config, "dtype", None))
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        config=config,
        **model_load_kwargs(device, dtype),
    )
    if device.type == "cpu":
        model.to(device)
    model.eval()

    model_device = next(model.parameters()).device
    if model_device != device:
        raise RuntimeError(f"model loaded on {model_device}, expected {device}")
    model_dtype = next(model.parameters()).dtype
    resolve_dtype(
        "bfloat16" if model_dtype == torch.bfloat16 else "auto",
        device,
        model_dtype,
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    token_ids_cpu = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=args.max_tokens,
    ).input_ids
    token_ids_sha256 = hashlib.sha256(token_ids_cpu.numpy().tobytes()).hexdigest()
    source_sha256 = evaluation_source_sha256()
    token_ids = token_ids_cpu.to(device)
    if token_ids.shape[1] < 2:
        raise ValueError("evaluation text must contain at least two tokens")
    if args.score_decode_only and args.prefill_tokens >= token_ids.shape[1] - 1:
        raise ValueError("prefill-tokens must leave at least one decode target to score")

    results = [
        evaluate(
            model,
            token_ids,
            mode,
            args.chunk_size,
            args.prefill_tokens,
            args.score_decode_only,
            args.kv_read_contract,
        )
        for mode in modes
    ]
    fp16_result = next((result for result in results if result["mode"] == "fp16"), None)
    if fp16_result is None:
        # The fp16 delta baseline must run under the same KV read contract, or
        # every relative delta would compare across two different experiments.
        fp16_result = evaluate(
            model,
            token_ids,
            "fp16",
            args.chunk_size,
            args.prefill_tokens,
            args.score_decode_only,
            args.kv_read_contract,
        )
    add_fp16_deltas(results, float(fp16_result["perplexity"]))
    for result in results:
        result.update(
            {
                "model_id": args.model,
                "model_revision": getattr(config, "_commit_hash", None)
                or args.revision
                or "main",
                "model_parameter_count": parameter_count,
                "model_dtype": str(model_dtype).removeprefix("torch."),
                "requested_device": args.device,
                "requested_dtype": args.dtype,
                "evaluation_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "token_ids_sha256": token_ids_sha256,
                "source_sha256": source_sha256,
                "evaluation_source": (
                    dataset_id
                    if dataset_id is not None
                    else "text-file" if args.text_file is not None else "built-in-smoke"
                ),
                "torch_version": torch.__version__,
                "transformers_version": transformers_version,
            }
        )
        if dataset_id is not None:
            result.update(
                {
                    "dataset_config": dataset_config or "default",
                    "dataset_revision": args.dataset_revision or "main",
                    "dataset_split": args.dataset_split,
                    "dataset_max_rows": args.dataset_max_rows,
                }
            )
        if device.type == "cuda":
            result.update(
                {
                    "gpu_name": torch.cuda.get_device_name(device),
                    "cuda_version": torch.version.cuda or "unknown",
                }
            )
    print(json.dumps(results, indent=2, allow_nan=False))

    if args.max_relative_perplexity_delta is not None:
        regressions = [
            result
            for result in results
            if result["mode"] != "fp16"
            and float(result["relative_perplexity_delta_vs_fp16"])
            > args.max_relative_perplexity_delta
        ]
        if regressions:
            details = ", ".join(
                f"{result['mode']}={float(result['relative_perplexity_delta_vs_fp16']):.3%}"
                for result in regressions
            )
            raise SystemExit(
                f"perplexity regression exceeded {args.max_relative_perplexity_delta:.3%}: {details}"
            )


if __name__ == "__main__":
    main()
