"""Run a short, validation-gated RAG demo on one accelerator platform."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


RAG_ROOT = Path(__file__).resolve().parents[1]


def command_text(command: list[str]) -> str:
    return " ".join(command)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=("nvidia", "tenstorrent"))
    parser.add_argument(
        "--rag-bench",
        type=Path,
        help="platform build of rag_bench (defaults to the documented build directory)",
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="fixture directory (defaults to bench_data/demo-<entries>)",
    )
    parser.add_argument("--entries", type=int)
    parser.add_argument("--query-count", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--iters", type=int)
    parser.add_argument(
        "--results",
        type=Path,
        help="output directory (defaults to results/demo-smoke-<platform>)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print commands without running them"
    )
    args = parser.parse_args()
    entries = args.entries if args.entries is not None else (
        100 if args.platform == "nvidia" else 8
    )
    query_count = args.query_count if args.query_count is not None else (
        32 if args.platform == "nvidia" else 8
    )
    warmup = args.warmup if args.warmup is not None else (
        2 if args.platform == "nvidia" else 1
    )
    iterations = args.iters if args.iters is not None else (
        3 if args.platform == "nvidia" else 1
    )
    if entries <= 0 or query_count <= 0:
        parser.error("--entries and --query-count must be positive")
    if warmup < 0 or iterations <= 0:
        parser.error("--warmup must be non-negative and --iters must be positive")

    environment_build = os.environ.get("RAG_BUILD")
    default_build = (
        Path(environment_build)
        if environment_build
        else RAG_ROOT
        / ("build-cuda" if args.platform == "nvidia" else "build-tt-metal")
    )
    executable = (args.rag_bench or default_build / "rag_bench").resolve()
    data = (args.data or RAG_ROOT / "bench_data" / f"demo-{entries}").resolve()
    results = (
        args.results or RAG_ROOT / "results" / f"demo-smoke-{args.platform}"
    ).resolve()
    backend = (
        "cuda-optimized:bf16"
        if args.platform == "nvidia"
        else "tt-metal-optimized:bf16"
    )
    benchmark_cwd = RAG_ROOT
    if args.platform == "tenstorrent" and os.environ.get("TT_METAL_HOME"):
        benchmark_cwd = Path(os.environ["TT_METAL_HOME"]).resolve()

    generate = [
        sys.executable,
        str(RAG_ROOT / "tools" / "generate_corpus.py"),
        "--output", str(data),
        "--entries", str(entries),
        "--query-count", str(query_count),
    ]
    benchmark = [
        sys.executable,
        str(RAG_ROOT / "tools" / "bench_harness.py"),
        "--rag-bench", str(executable),
        "--bank", str(data / "bank.bin"),
        "--queries", str(data / "queries.f32"),
        "--expected", str(data / "expected.json"),
        "--backends", backend,
        "--batches", "1",
        "--warmup", str(warmup),
        "--iters", str(iterations),
        "--trials", "1",
        "--telemetry-provider", "none",
        "--results", str(results),
    ]

    print(f"Demo platform: {args.platform}")
    print(f"Backend: {backend}")
    print(f"Fixture: {entries} entries, {query_count} queries")
    print(f"Timing: {warmup} warmups, {iterations} measured iterations")
    print(f"Results: {results}")
    print(f"Benchmark working directory: {benchmark_cwd}")
    print(f"\n$ {command_text(generate)}")
    print(f"$ {command_text(benchmark)}", flush=True)
    if args.dry_run:
        return 0

    if not executable.is_file():
        parser.error(
            f"rag_bench does not exist: {executable}; build it, export RAG_BUILD, "
            "or pass --rag-bench /path/to/rag_bench"
        )
    print("\n[Demo 1/2] Generating deterministic smoke fixture...", flush=True)
    generate_start = time.perf_counter()
    subprocess.run(generate, cwd=RAG_ROOT, check=True)
    print(
        f"[Demo 1/2] Fixture ready in {time.perf_counter() - generate_start:.1f}s",
        flush=True,
    )
    print(
        "[Demo 2/2] Starting validation-gated benchmark "
        "(the accelerator initializes first)...",
        flush=True,
    )
    benchmark_start = time.perf_counter()
    subprocess.run(benchmark, cwd=benchmark_cwd, check=True)
    print(
        f"[Demo 2/2] Benchmark complete in "
        f"{time.perf_counter() - benchmark_start:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
