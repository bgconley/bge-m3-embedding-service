from __future__ import annotations

import argparse
import statistics
import time
from typing import Callable, List

from clients.embedding_client import EmbeddingClient


BATCH_SIZES = [1, 4, 8, 16, 32]
ROUNDS = 5


def run_benchmark(name: str, func: Callable[[List[str]], None], batch_size: int) -> float:
    sample_text = "Local BGE-M3 embedding benchmark text."
    payload = [sample_text] * batch_size

    start = time.perf_counter()
    for _ in range(ROUNDS):
        func(payload)
    elapsed = time.perf_counter() - start
    return (elapsed / ROUNDS) * 1000  # ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local embedding service.")
    parser.add_argument(
        "--mode",
        choices=["dense", "sparse", "colbert"],
        default="dense",
        help="Endpoint to benchmark.",
    )
    args = parser.parse_args()

    client = EmbeddingClient()

    mode_map = {
        "dense": client.embed_dense,
        "sparse": client.embed_sparse,
        "colbert": client.embed_colbert,
    }
    func = mode_map[args.mode]

    results = []
    for batch in BATCH_SIZES:
        latency_ms = run_benchmark(args.mode, func, batch)
        results.append(latency_ms)
        print(f"{args.mode} batch={batch}: {latency_ms:.2f} ms")

    print(f"Median latency: {statistics.median(results):.2f} ms")


if __name__ == "__main__":
    main()

