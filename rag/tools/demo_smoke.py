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
        default=RAG_ROOT / "bench_data" / "smoke-8",
        help="directory for the disposable 8-entry/8-query fixture",
    )
    parser.add_argument(
        "--results",
        type=Path,
        help="output directory (defaults to results/demo-smoke-<platform>)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print commands without running them"
    )
    args = parser.parse_args()

    environment_build = os.environ.get("RAG_BUILD")
    default_build = (
        Path(environment_build)
        if environment_build
        else RAG_ROOT
        / ("build-cuda" if args.platform == "nvidia" else "build-tt-metal")
    )
    executable = (args.rag_bench or default_build / "rag_bench").resolve()
    data = args.data.resolve()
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
        "--entries", "8",
        "--query-count", "8",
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
        "--warmup", "1",
        "--iters", "1",
        "--trials", "1",
        "--telemetry-provider", "none",
        "--results", str(results),
    ]

    print(f"Demo platform: {args.platform}")
    print(f"Backend: {backend}")
    print(f"Fixture: 8 entries, 8 queries")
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
