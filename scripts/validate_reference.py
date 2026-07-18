#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as functional

from turboquant_qnn import (
    build_quantizer,
    inner_product_metrics,
    preset,
    preset_names,
    reconstruction_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the phase-1 TurboQuant CPU reference")
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--vectors", type=int, default=256)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    vectors = functional.normalize(
        torch.randn(args.vectors, args.dimension, generator=generator), dim=-1
    )
    queries = functional.normalize(
        torch.randn(args.queries, args.dimension, generator=generator), dim=-1
    )

    header = (
        f"{'preset':<16} {'MSE':>10} {'cosine':>10} {'IP MSE':>10} {'IP bias':>11} "
        f"{'payload/vector':>16} {'static KiB':>12}"
    )
    print(header)
    print("-" * len(header))

    for name in preset_names():
        config = preset(name)
        quantizer = build_quantizer(args.dimension, config)
        compressed = quantizer.quantize(vectors)
        reconstructed = quantizer.dequantize(compressed)
        reconstruction = reconstruction_metrics(vectors, reconstructed)
        inner_product = inner_product_metrics(queries, vectors, reconstructed)
        payload_per_vector = compressed.payload_nbytes / args.vectors
        print(
            f"{name:<16} {reconstruction['mse']:>10.6f} {reconstruction['cosine']:>10.6f} "
            f"{inner_product['ip_mse']:>10.6f} {inner_product['ip_bias']:>11.3e} "
            f"{payload_per_vector:>13.2f} B "
            f"{quantizer.static_nbytes / 1024:>11.2f}"
        )


if __name__ == "__main__":
    main()
