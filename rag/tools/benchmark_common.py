"""Shared helpers for the RAG benchmark orchestration tools."""

from __future__ import annotations

import csv
import io
import subprocess
import sys
from pathlib import Path
from typing import Mapping


RAW_FIELDS = [
    "backend",
    "batch",
    "mode",
    "iteration",
    "query_index",
    "query_count",
    "end_to_end_us",
    "vector_retrieval_us",
    "payload_retrieval_us",
    "cpu_normalization_us",
    "buffer_preparation_us",
    "host_result_construction_us",
    "h2d_us",
    "conversion_us",
    "gemm_us",
    "reduction_us",
    "d2h_us",
    "device_total_us",
    "h2d_bytes",
    "d2h_bytes",
    "persistent_device_bytes",
    "peak_device_bytes",
    "workspace_bytes",
    "device_memory_available",
    "device_timing_available",
    "cuda_timing_enabled",
    "nvtx_enabled",
    "payload_bytes",
    "peak_host_rss_bytes",
    "accepted",
    "id",
    "score",
]


def parse_backend(spec: str) -> tuple[str, str]:
    """Return (backend, precision) from NAME or NAME:PRECISION."""
    name, separator, precision = spec.partition(":")
    if not name:
        raise ValueError("backend name cannot be empty")
    precision = precision if separator else "fp32"
    if precision not in {"fp32", "bf16"}:
        raise ValueError(f"unsupported precision in backend specification: {spec}")
    return name, precision


def extract_benchmark_csv(
    output: str, backend: str
) -> tuple[str, list[dict[str, str]], str]:
    """Separate the strict CSV stream from vendor logs written to stdout."""
    expected_header = ",".join(RAW_FIELDS)
    csv_lines = [expected_header]
    diagnostic_lines: list[str] = []
    header_seen = False
    for line in output.splitlines():
        if not header_seen:
            if line == expected_header:
                header_seen = True
            else:
                diagnostic_lines.append(line)
            continue
        parsed = next(csv.reader([line]))
        if len(parsed) == len(RAW_FIELDS) and parsed[0] == backend:
            csv_lines.append(line)
        else:
            diagnostic_lines.append(line)
    if not header_seen:
        return "", [], "\n".join(diagnostic_lines)
    csv_text = "\n".join(csv_lines) + "\n"
    records = list(csv.DictReader(io.StringIO(csv_text)))
    return csv_text, records, "\n".join(diagnostic_lines)


def run_benchmark(
    executable: Path,
    bank: Path,
    queries: Path,
    expected: Path,
    backend_spec: str,
    *,
    batch: int = 1,
    warmup: int = 0,
    iterations: int = 1,
    threshold: float | None = None,
    raw_output: Path | None = None,
    backend_executables: Mapping[str, Path] | None = None,
) -> list[dict[str, str]]:
    backend, precision = parse_backend(backend_spec)
    selected_executable = (
        backend_executables.get(backend, executable)
        if backend_executables else executable
    )
    command = []
    if selected_executable.suffix.lower() == ".py":
        command.append(sys.executable)
    command.extend([
        str(selected_executable),
        str(bank),
        str(queries),
        str(expected),
        "--backend",
        backend,
        "--precision",
        precision,
        "--batch",
        str(batch),
        "--warmup",
        str(warmup),
        "--iters",
        str(iterations),
    ])
    if threshold is not None:
        command.extend(["--threshold", str(threshold)])

    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    csv_text, records, stdout_diagnostics = extract_benchmark_csv(
        completed.stdout, backend
    )
    if raw_output is not None:
        raw_output.parent.mkdir(parents=True, exist_ok=True)
        raw_output.write_text(csv_text, encoding="utf-8", newline="\n")
        diagnostics = "\n".join(filter(None, [stdout_diagnostics, completed.stderr]))
        if diagnostics:
            raw_output.with_suffix(raw_output.suffix + ".log").write_text(
                diagnostics + "\n", encoding="utf-8", newline="\n"
            )
    if not records or list(records[0]) != RAW_FIELDS:
        diagnostics = "\n".join(
            part.strip()
            for part in (stdout_diagnostics, completed.stderr)
            if part.strip()
        )
        diagnostic_suffix = (
            f"\nrag_bench diagnostics:\n{diagnostics[-4000:]}"
            if diagnostics else
            "\nrag_bench produced no diagnostic output; rebuild it from the current source tree"
        )
        raise RuntimeError(
            f"{backend} produced an unexpected rag_bench schema: "
            f"{list(records[0]) if records else 'no records'}"
            f"{diagnostic_suffix}"
        )
    return records


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
