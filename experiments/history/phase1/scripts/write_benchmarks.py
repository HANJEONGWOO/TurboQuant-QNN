#!/usr/bin/env python3
"""Assemble the Phase-1 WikiText-2 benchmark artifacts from measured runs.

Phase-1 evaluates two KV read contracts.  ``current_packed`` is the research
baseline: the current 128-token chunk is stored compressed and read back out of
the packed cache before attention uses it.  ``exact_current`` is the reference
ablation: only prior chunks come from the packed cache and the current chunk
keeps its original projection precision.  The two produce different numbers and
are never mixed in one file.

Layout:
  benchmarks/qwen3-{size}-wikitext2.json                -- current_packed
  benchmarks/qwen3-{size}-wikitext2-exact-current.json  -- exact_current

Every number is copied from a measured ``scripts/evaluate_hf.py`` run; nothing
is typed in by hand.  The preserved exact_current artifacts embed their original
per-mode entries unchanged, together with the source fingerprint they were
measured under, so switching the official contract cannot silently relabel or
lose the older provenance.

Usage:
  python scripts/write_phase1_benchmarks.py --raw-dir .phase1_current_packed [--apply]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BENCHMARKS = ROOT / "benchmarks"

SCHEMA_VERSION = 4

SIZES = {
    "1.7b": {"model": "Qwen/Qwen3-1.7B", "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"},
    "4b": {"model": "Qwen/Qwen3-4B", "revision": "1cfa9a7208912126459214e8b04321603b3df60c"},
    "8b": {"model": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"},
}

REQUIRED_PHASE1_MODES = ["fp16", "tq4-lm", "tq4-uniform", "tq2-4", "tq4-lm-qjl"]
DIAGNOSTIC_MODES = ["tq3-lm"]
CANDIDATE_MODES = ["tq4-lm-wht"]
ALL_MODES = ["fp16", "tq4-lm", "tq4-lm-wht", "tq4-uniform", "tq2-4", "tq3-lm", "tq4-lm-qjl"]

# The 10% relative-perplexity criterion was defined for exact_current. It is
# reported against current_packed as an observation, never restated as a pass.
REFERENCE_DELTA = 0.1

CONTRACT_RETURNS = {
    "current_packed": "dequantized_past_plus_dequantized_current",
    "exact_current": "dequantized_past_plus_exact_current",
}
CONTRACT_DESCRIPTION = {
    "current_packed": (
        "The current 128-token chunk is stored compressed and then read back "
        "out of the packed cache, so attention operates on quantized K/V for "
        "every position including the block it is currently processing."
    ),
    "exact_current": (
        "Only prior chunks are restored from the packed cache; the current "
        "128-token chunk is passed to attention at its original projection "
        "precision. The chunk is still stored compressed for later reads."
    ),
}


def _command(model: str, revision: str, contract: str) -> str:
    return (
        "PYTHONPATH=src python scripts/evaluate_hf.py \\\n"
        f"  --model {model} \\\n"
        f"  --revision {revision} \\\n"
        "  --device cuda \\\n"
        "  --dtype bfloat16 \\\n"
        "  --dataset Salesforce/wikitext \\\n"
        "  --dataset-config wikitext-2-raw-v1 \\\n"
        "  --dataset-revision b08601e04326c79dfdd32d625aee71d232d685c3 \\\n"
        "  --dataset-split test \\\n"
        "  --max-tokens 1024 \\\n"
        "  --chunk-size 128 \\\n"
        f"  --kv-read-contract {contract} \\\n"
        f"  --modes {','.join(ALL_MODES)}"
    )


def _provenance(entry: dict) -> dict:
    """Lift the per-entry provenance fields that are constant across modes."""

    keys = (
        "model_id",
        "model_revision",
        "model_parameter_count",
        "model_dtype",
        "requested_device",
        "requested_dtype",
        "attention_device",
        "cache_storage_device",
        "evaluation_source",
        "evaluation_text_sha256",
        "token_ids_sha256",
        "source_sha256",
        "dataset_config",
        "dataset_revision",
        "dataset_split",
        "dataset_max_rows",
        "gpu_name",
        "cuda_version",
        "torch_version",
        "transformers_version",
    )
    provenance = {key: entry[key] for key in keys if key in entry}
    provenance["loss_dtype"] = "float32"
    provenance["attention_implementation"] = "sdpa"
    return provenance


PER_MODE_KEYS = (
    "mode",
    "tokens",
    "perplexity",
    "perplexity_delta_vs_fp16",
    "relative_perplexity_delta_vs_fp16",
    "seconds",
    "tokens_per_second",
    "kv_payload_bytes",
    "kv_exact_payload_bytes",
    "kv_static_bytes",
    "key_effective_index_bits",
    "value_effective_index_bits",
    "key_qjl",
    "value_qjl",
    "qjl_projection",
    "cuda_peak_allocated_bytes",
    "cuda_peak_reserved_bytes",
)


def _results(entries: list[dict]) -> list[dict]:
    fp16_payload = next(e["kv_payload_bytes"] for e in entries if e["mode"] == "fp16")
    results = []
    for entry in entries:
        result = {key: entry[key] for key in PER_MODE_KEYS if key in entry}
        result["payload_reduction_vs_fp16"] = 1.0 - entry["kv_payload_bytes"] / fp16_payload
        results.append(result)
    return results


def _reference_observation(entries: list[dict], contract: str) -> dict:
    gated = [e for e in entries if e["mode"] in REQUIRED_PHASE1_MODES and e["mode"] != "fp16"]
    exceeding = [
        e["mode"] for e in gated if e["relative_perplexity_delta_vs_fp16"] > REFERENCE_DELTA
    ]
    observation = {
        "max_relative_perplexity_delta": REFERENCE_DELTA,
        "modes": [e["mode"] for e in gated],
        "modes_within_reference_delta": [m for m in (e["mode"] for e in gated) if m not in exceeding],
        "modes_exceeding_reference_delta": exceeding,
        "gate_defined_under_kv_read_contract": "exact_current",
    }
    if contract == "exact_current":
        observation["passed"] = not exceeding
        observation["failed_modes"] = exceeding
    else:
        # Do not restate an exact_current criterion as a pass/fail verdict for a
        # different evaluation condition.
        observation["applied_as_pass_fail"] = False
        observation["note"] = (
            "The 10% relative-perplexity criterion was defined as an "
            "exact_current quality gate. Under the current_packed research "
            "baseline it is recorded as an observation only; it is neither "
            "relaxed nor reported as passed."
        )
    return observation


def build(entries: list[dict], *, size: str, contract: str, measured_at: str) -> dict:
    modes = [entry["mode"] for entry in entries]
    if modes != ALL_MODES:
        raise SystemExit(f"{size}/{contract}: expected modes {ALL_MODES}, got {modes}")
    for entry in entries:
        recorded = entry.get("kv_read_contract")
        if recorded is not None and recorded != contract:
            raise SystemExit(f"{size}/{contract}: entry records contract {recorded!r}")
        if entry["chunk_size"] != 128 or entry["tokens"] != 1023:
            raise SystemExit(f"{size}/{contract}: unexpected chunk/target schedule")
    reference = SIZES[size]
    first = entries[0]
    if first["model_revision"] != reference["revision"]:
        raise SystemExit(
            f"{size}: model revision {first['model_revision']} != {reference['revision']}"
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "measured_at": measured_at,
        "kv_read_contract": {
            "name": contract,
            "description": CONTRACT_DESCRIPTION[contract],
            "cache_return": CONTRACT_RETURNS[contract],
            "counterpart_artifact": (
                f"benchmarks/qwen3-{size}-wikitext2-exact-current.json"
                if contract == "current_packed"
                else f"benchmarks/qwen3-{size}-wikitext2.json"
            ),
        },
        "reference_delta_observation": _reference_observation(entries, contract),
        "provenance": _provenance(first),
        "evaluation": {
            "input_tokens": 1024,
            "evaluated_tokens": entries[0]["tokens"],
            "max_tokens": 1024,
            "chunk_size": 128,
            "evaluation_steps": entries[0]["evaluation_steps"],
            "prefill_tokens": entries[0]["prefill_tokens"],
            "score_decode_only": entries[0]["score_decode_only"],
            "schedule": (
                "blockwise causal evaluation: seven 128-token chunks followed "
                "by one 127-token chunk. This is not a prefill + M=1 decode "
                "measurement."
            ),
            "loss": "FP32-accumulated summed cross-entropy; PPL = exp(NLL/1023)",
            "kv_read_contract": contract,
            "cache_return_contract": CONTRACT_RETURNS[contract],
            "required_phase1_modes": REQUIRED_PHASE1_MODES,
            "diagnostic_modes": DIAGNOSTIC_MODES,
            "candidate_modes": CANDIDATE_MODES,
            "non_turboquant_ablation_modes": ["tq4-uniform"],
            "reproduction_command": _command(
                reference["model"], reference["revision"], contract
            ),
        },
        "results": _results(entries),
    }


def _measured_at() -> str:
    return subprocess.run(
        ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    arguments = parser.parse_args()

    measured_at = _measured_at()
    written = []
    for size in SIZES:
        raw = arguments.raw_dir / f"qwen3-{size}-current_packed.json"
        entries = json.loads(raw.read_text(encoding="utf-8"))
        document = build(
            entries, size=size, contract="current_packed", measured_at=measured_at
        )
        target = BENCHMARKS / f"qwen3-{size}-wikitext2.json"
        payload = json.dumps(document, indent=2) + "\n"
        if arguments.apply:
            target.write_text(payload, encoding="utf-8")
        written.append((target, len(document["results"])))
    for target, count in written:
        print(f"{'wrote' if arguments.apply else 'would write'} {target} ({count} modes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
