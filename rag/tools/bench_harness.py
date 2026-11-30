"""Run quality-gated RAG benchmarks and emit application/stage/memory results."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import struct
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from benchmark_common import parse_backend, run_benchmark, write_csv
from quality_gate import FIELDS as QUALITY_FIELDS
from quality_gate import evaluate_backend
from telemetry import (
    POWER_RAIL_FIELDS,
    SAMPLE_FIELDS as TELEMETRY_FIELDS,
    SUMMARY_FIELDS as THERMAL_FIELDS,
    TelemetrySampler,
    expand_power_rails,
    mark_measured_phase,
    summarize as summarize_telemetry,
)


APPLICATION_FIELDS = [
    "Test", "Platform", "Mode", "Batch", "Type", "Trials", "Requests",
    "P50 ms", "P95 ms", "P99 ms", "Queries/s", "Throughput CV %", "J/query", "Quality metric/value",
    "Top-1 agreement %", "Gate agreement %", "Cold-start ms",
    "Cold-start SD ms", "First-request ms", "First-request SD ms",
    "Bank-load ms", "Bank-load SD ms", "Backend-init ms", "Backend-init SD ms",
]

STAGE_FIELDS = [
    "Test", "Platform", "Batch", "Type", "Path", "Stage", "P50 ms",
    "P95 ms", "P99 ms", "Critical-path %",
]

MEMORY_FIELDS = [
    "Platform", "Batch", "Type", "Bank entries", "Bank-file bytes", "Raw-key bytes",
    "Offset-table bytes", "Mean returned payload bytes", "Peak host RSS",
    "Persistent device memory", "Peak device memory", "Workspace bytes",
]

HARDWARE_FIELDS = [
    "Test", "Platform", "Batch", "Type", "Trials", "Samples",
    "Device batch P50 us", "Device batch P95 us", "Device batch P99 us",
    "Device us/query", "H2D P50 us", "H2D P95 us", "H2D P99 us",
    "Conversion P50 us", "Conversion P95 us", "Conversion P99 us",
    "GEMM P50 us", "GEMM P95 us", "GEMM P99 us",
    "Reduction P50 us", "Reduction P95 us", "Reduction P99 us",
    "D2H P50 us", "D2H P95 us", "D2H P99 us",
    "Transfer us", "Transfer bytes/query",
    "Effective H2D GB/s", "Effective D2H GB/s", "Effective GOP/s",
    "Effective GB/s", "BW %", "Device/host %", "CPU normalization P50 us",
    "Buffer preparation P50 us", "Host result construction P50 us", "Peak host RSS",
    "Persistent/peak device memory", "Workspace", "Bytes/vector", "Max entries",
]

DEFAULT_BATCHES = "1,2,4,8,16,32,64,128"


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot calculate a percentile of an empty sample")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def is_accepted(record: dict[str, str]) -> bool:
    return record["accepted"] in {"1", "true", "True"}


def measured_queries(records: list[dict[str, str]]) -> list[dict[str, str]]:
    return [record for record in records if record["mode"] == "measured"]


def submission_rows(
    records: list[dict[str, str]], path: str = "all"
) -> list[dict[str, str]]:
    selected = measured_queries(records)
    if path == "accepted":
        selected = [record for record in selected if is_accepted(record)]
    elif path == "rejected":
        selected = [record for record in selected if not is_accepted(record)]

    by_submission: dict[tuple[str, int], dict[str, str]] = {}
    for record in selected:
        key = (record.get("_trial", "0"), int(record["iteration"]))
        by_submission.setdefault(key, record)
    return list(by_submission.values())


def phase_statistics(records: list[dict[str, str]], mode: str) -> tuple[float, float]:
    values = [
        float(row["end_to_end_us"]) / 1000.0
        for row in records if row["mode"] == mode
    ]
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def measured_throughputs(records: list[dict[str, str]]) -> list[float]:
    return [
        int(row["query_count"]) / (float(row["end_to_end_us"]) / 1_000_000.0)
        for row in records if row["mode"] == "measured_phase"
    ]


def latency_columns(rows: list[dict[str, str]], field: str) -> dict[str, str]:
    values = [float(row[field]) for row in rows]
    return {
        "P50 ms": f"{percentile(values, 0.50) / 1000.0:.6f}",
        "P95 ms": f"{percentile(values, 0.95) / 1000.0:.6f}",
        "P99 ms": f"{percentile(values, 0.99) / 1000.0:.6f}",
    }


def application_row(
    records: list[dict[str, str]],
    quality: dict,
    backend: str,
    precision: str,
    batch: int,
    path: str,
) -> dict[str, str | int]:
    rows = submission_rows(records, path)
    throughputs = measured_throughputs(records)
    mean_throughput = statistics.fmean(throughputs)
    throughput_cv = (
        100.0 * statistics.stdev(throughputs) / mean_throughput
        if len(throughputs) > 1 else 0.0
    )
    phases = {
        mode: phase_statistics(records, mode)
        for mode in ("cold_start", "first_request", "bank_load", "backend_init")
    }
    label = "Host-facing" if batch == 1 else "Batch request"
    row: dict[str, str | int] = {
        "Test": "Controlled" if precision == "bf16" else "Native",
        "Platform": backend,
        "Mode": f"{label}/{path}",
        "Batch": batch,
        "Type": precision.upper(),
        "Trials": len(throughputs),
        "Requests": len(rows),
        "Queries/s": f"{mean_throughput:.3f}" if path == "all" else "",
        "Throughput CV %": f"{throughput_cv:.3f}" if path == "all" else "",
        "J/query": "",
        "Quality metric/value": "FP32 conformance",
        "Top-1 agreement %": quality["top1_agreement_pct"],
        "Gate agreement %": quality["gate_agreement_pct"],
        "Cold-start ms": f"{phases['cold_start'][0]:.6f}",
        "Cold-start SD ms": f"{phases['cold_start'][1]:.6f}",
        "First-request ms": f"{phases['first_request'][0]:.6f}",
        "First-request SD ms": f"{phases['first_request'][1]:.6f}",
        "Bank-load ms": f"{phases['bank_load'][0]:.6f}",
        "Bank-load SD ms": f"{phases['bank_load'][1]:.6f}",
        "Backend-init ms": f"{phases['backend_init'][0]:.6f}",
        "Backend-init SD ms": f"{phases['backend_init'][1]:.6f}",
    }
    row.update(latency_columns(rows, "end_to_end_us"))
    return row


def stage_row(
    records: list[dict[str, str]],
    backend: str,
    precision: str,
    batch: int,
    path: str,
    stage: str,
    field: str,
) -> dict[str, str | int]:
    rows = submission_rows(records, path)
    stage_total = sum(float(row[field]) for row in rows)
    end_to_end_total = sum(float(row["end_to_end_us"]) for row in rows)
    row: dict[str, str | int] = {
        "Test": "Controlled" if precision == "bf16" else "Native",
        "Platform": backend,
        "Batch": batch,
        "Type": precision.upper(),
        "Path": path,
        "Stage": stage,
        "Critical-path %": f"{100.0 * stage_total / end_to_end_total:.3f}",
    }
    row.update(latency_columns(rows, field))
    return row


def bank_sizes(path: Path) -> dict[str, int]:
    with path.open("rb") as source:
        header = source.read(24)
    magic, count, text_dim, _, _ = struct.unpack("<8s4I", header)
    if magic != b"RAGBANK1":
        raise ValueError(f"invalid bank magic in {path}")
    return {
        "Bank entries": count,
        "Bank-file bytes": path.stat().st_size,
        "Raw-key bytes": count * text_dim * 4,
        "Offset-table bytes": count * 8,
    }


def print_validation_checks(
    *,
    input_valid: bool,
    input_detail: str,
    workload_valid: bool,
    workload_detail: str,
    quality_rows: list[dict],
    score_tolerance: float,
    output_valid: bool,
    output_detail: str,
) -> None:
    """Print the four post-run validation checks required by the benchmark contract."""

    separator = "-" * 78

    def emit(index: int, name: str, passed: bool, detail: str) -> None:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {index}/4 {name}:")
        print(f"             {detail}")

    correctness_valid = bool(quality_rows) and all(
        row["passed"] == "true" for row in quality_rows
    )
    correctness_detail = "; ".join(
        (
            f"{row['backend']}:{row['precision']} "
            f"top1={row['top1_agreement_pct']}% "
            f"gate={row['gate_agreement_pct']}% "
            f"max_abs_error={float(row['max_abs_score_error']):.9g} "
            f"<= threshold={score_tolerance:.9g}"
        )
        for row in quality_rows
    ) or "no backend quality results"

    checks = (
        (1, "Input validity", input_valid, input_detail),
        (2, "Workload size and parameters", workload_valid, workload_detail),
        (3, "Output correctness vs CPU", correctness_valid, correctness_detail),
        (4, "Output validity", output_valid, output_detail),
    )

    print(f"\n{separator}")
    print("BENCHMARK VALIDATION CHECKS")
    print(separator)
    for index, name, passed, detail in checks:
        emit(index, name, passed, detail)
    passed_count = sum(passed for _, _, passed, _ in checks)
    overall = "PASS" if passed_count == len(checks) else "FAIL"
    print(separator)
    print(f"OVERALL: {overall} ({passed_count}/{len(checks)} checks passed)")
    print(separator)


def hardware_row(
    records: list[dict[str, str]],
    backend: str,
    precision: str,
    batch: int,
    bank_entries: int,
) -> dict[str, str | int]:
    row: dict[str, str | int] = {field: "" for field in HARDWARE_FIELDS}
    row.update({
        "Test": "Controlled" if precision == "bf16" else "Native",
        "Platform": backend,
        "Batch": batch,
        "Type": precision.upper(),
    })
    samples = [
        sample for sample in submission_rows(records)
        if sample.get("device_timing_available") in {"1", "true", "True"}
    ]
    if not samples:
        return row

    def values(field: str) -> list[float]:
        return [float(sample[field]) for sample in samples]

    def p50(field: str) -> float:
        return percentile(values(field), 0.50)

    def stage_percentiles(field: str, label: str) -> dict[str, str]:
        stage_values = values(field)
        return {
            f"{label} P50 us": f"{percentile(stage_values, 0.50):.6f}",
            f"{label} P95 us": f"{percentile(stage_values, 0.95):.6f}",
            f"{label} P99 us": f"{percentile(stage_values, 0.99):.6f}",
        }

    device_values = values("device_total_us")
    trials = {sample.get("_trial", "0") for sample in samples}
    h2d = p50("h2d_us")
    d2h = p50("d2h_us")
    gemm = p50("gemm_us")
    transfer_bytes_per_query = statistics.fmean(
        (float(sample["h2d_bytes"]) + float(sample["d2h_bytes"])) / batch
        for sample in samples
    )
    similarity_operations = 2 * bank_entries * 2048 * batch
    key_bytes = bank_entries * 2048 * 4 * batch
    vector_p50 = p50("vector_retrieval_us")
    h2d_bytes = statistics.fmean(float(sample["h2d_bytes"]) for sample in samples)
    d2h_bytes = statistics.fmean(float(sample["d2h_bytes"]) for sample in samples)
    device_p50 = percentile(device_values, 0.50)
    row.update({
        "Trials": len(trials),
        "Samples": len(samples),
        "Device batch P50 us": f"{percentile(device_values, 0.50):.6f}",
        "Device batch P95 us": f"{percentile(device_values, 0.95):.6f}",
        "Device batch P99 us": f"{percentile(device_values, 0.99):.6f}",
        "Device us/query": f"{device_p50 / batch:.6f}",
        "Transfer us": f"{h2d + d2h:.6f}",
        "Transfer bytes/query": f"{transfer_bytes_per_query:.3f}",
        "Effective H2D GB/s": f"{h2d_bytes / (h2d * 1000.0):.6f}" if h2d else "",
        "Effective D2H GB/s": f"{d2h_bytes / (d2h * 1000.0):.6f}" if d2h else "",
        "Effective GOP/s": f"{similarity_operations / (gemm * 1000.0):.6f}" if gemm else "",
        "Effective GB/s": f"{key_bytes / (gemm * 1000.0):.6f}" if gemm else "",
        "Device/host %": f"{100.0 * device_p50 / vector_p50:.3f}" if vector_p50 else "",
        "CPU normalization P50 us": f"{p50('cpu_normalization_us'):.6f}",
        "Buffer preparation P50 us": f"{p50('buffer_preparation_us'):.6f}",
        "Host result construction P50 us": f"{p50('host_result_construction_us'):.6f}",
        "Persistent/peak device memory": (
            f"{max(int(sample['persistent_device_bytes']) for sample in samples)}/"
            f"{max(int(sample['peak_device_bytes']) for sample in samples)}"
            if all(sample.get("device_memory_available") in {"1", "true", "True"}
                   for sample in samples) else ""
        ),
        "Workspace": (
            str(max(int(sample["workspace_bytes"]) for sample in samples))
            if all(sample.get("device_memory_available") in {"1", "true", "True"}
                   for sample in samples) else ""
        ),
    })
    for field, label in (
        ("h2d_us", "H2D"), ("conversion_us", "Conversion"),
        ("gemm_us", "GEMM"), ("reduction_us", "Reduction"),
        ("d2h_us", "D2H"),
    ):
        row.update(stage_percentiles(field, label))
    return row


def command_output(command: list[str]) -> str:
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def first_line(value: str) -> str:
    return value.splitlines()[0] if value else ""


def version_manifest(rag_root: Path) -> dict:
    """Collect best-effort software and accelerator-stack version provenance."""

    tt_metal_home_text = os.environ.get("TT_METAL_HOME", "")
    tt_metal_home = Path(tt_metal_home_text) if tt_metal_home_text else None
    tt_metal_revision = (
        command_output(["git", "-C", str(tt_metal_home), "rev-parse", "HEAD"])
        if tt_metal_home else ""
    )
    tt_metal_description = (
        command_output([
            "git", "-C", str(tt_metal_home), "describe", "--tags", "--always",
            "--dirty",
        ])
        if tt_metal_home else ""
    )
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "rag_git_revision": command_output([
            "git", "-C", str(rag_root), "rev-parse", "HEAD",
        ]),
        "rag_git_dirty": bool(command_output([
            "git", "-C", str(rag_root), "status", "--porcelain",
        ])),
        "cmake": first_line(command_output(["cmake", "--version"])),
        "cxx_compiler": first_line(command_output(["c++", "--version"])),
        "cuda": first_line(command_output(["nvcc", "--version"])),
        "nvidia_driver": command_output([
            "nvidia-smi", "--query-gpu=driver_version,name,memory.total",
            "--format=csv,noheader",
        ]),
        "tt_metal_home": tt_metal_home_text,
        "tt_metal_git_revision": tt_metal_revision,
        "tt_metal_version": tt_metal_description,
        "tt_telemetry": first_line(command_output(["tt-telemetry", "--version"])),
        "tt_smi": first_line(command_output(["tt-smi", "--version"])),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rag-bench", type=Path, required=True)
    parser.add_argument(
        "--ttnn-bench",
        type=Path,
        help="rag_bench-compatible TT-NN Python adapter",
    )
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--backends", default="cpu")
    parser.add_argument("--batches", default=DEFAULT_BATCHES)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument(
        "--score-tolerance",
        type=float,
        default=5e-3,
        help=(
            "maximum absolute score error allowed by the FP32 quality gate "
            "(default: 0.005)"
        ),
    )
    parser.add_argument(
        "--results",
        type=Path,
        help=(
            "exact output directory; when omitted, writes to "
            "results/YYYY-MM-DD/<run-kind>"
        ),
    )
    parser.add_argument(
        "--run-kind",
        choices=("smoke", "release", "cuda-timing"),
        default="release",
        help="subdirectory used by the automatic dated result layout",
    )
    parser.add_argument(
        "--run-date",
        help="UTC run date as YYYY-MM-DD (defaults to the current UTC date)",
    )
    parser.add_argument(
        "--power-sampler",
        help="Deprecated; use --telemetry-provider",
    )
    parser.add_argument(
        "--telemetry-provider",
        choices=(
            "none", "nvidia", "jetson", "tenstorrent", "tenstorrent-smi"
        ),
        default="none",
        help="sample accelerator temperature, power, and clocks during each trial",
    )
    parser.add_argument("--telemetry-device", type=int, default=0)
    parser.add_argument("--telemetry-interval-ms", type=int, default=500)
    parser.add_argument(
        "--telemetry-power-rail", default="unspecified",
        help=(
            "comma-separated non-overlapping rails to sum; use exact provider "
            "names (for example VDD_GPU_SOC,VDD_CPU_CV on Jetson)"
        ),
    )
    parser.add_argument(
        "--telemetry-power-boundary",
        choices=("accelerator", "board", "system", "unspecified"),
        default="unspecified",
        help="physical boundary represented by the selected power rail or rail sum",
    )
    parser.add_argument("--power-mode", default="unspecified")
    parser.add_argument("--clock-policy", default="unspecified")
    parser.add_argument("--cpu-governor", default="unspecified")
    arguments = parser.parse_args()
    if arguments.results is None:
        run_date = arguments.run_date or datetime.now(timezone.utc).date().isoformat()
        try:
            datetime.strptime(run_date, "%Y-%m-%d")
        except ValueError as error:
            raise SystemExit("--run-date must use YYYY-MM-DD") from error
        arguments.results = (
            Path(__file__).resolve().parents[1]
            / "results" / run_date / arguments.run_kind
        )
    if arguments.power_sampler:
        raise SystemExit(
            "--power-sampler has been replaced by --telemetry-provider"
        )
    if arguments.telemetry_device < 0 or arguments.telemetry_interval_ms < 100:
        raise SystemExit(
            "telemetry device must be non-negative and interval at least 100 ms"
        )

    backend_specs = [item.strip() for item in arguments.backends.split(",") if item.strip()]
    if any(parse_backend(spec)[0] == "ttnn-reference" for spec in backend_specs):
        if arguments.ttnn_bench is None:
            raise SystemExit("--ttnn-bench is required for ttnn-reference")
        if not arguments.ttnn_bench.is_file():
            raise SystemExit(f"TT-NN adapter does not exist: {arguments.ttnn_bench}")
    backend_executables = (
        {"ttnn-reference": arguments.ttnn_bench}
        if arguments.ttnn_bench else None
    )
    batches = [int(item) for item in arguments.batches.split(",") if item.strip()]
    if not backend_specs or not batches or arguments.trials <= 0:
        raise SystemExit("at least one backend, batch size, and trial are required")
    if arguments.score_tolerance < 0:
        raise SystemExit("--score-tolerance must be non-negative")
    bytes_per_query = 2048 * 4
    query_bytes = arguments.queries.stat().st_size
    if query_bytes == 0 or query_bytes % bytes_per_query:
        raise SystemExit("query corpus must contain complete 2048-float queries")
    query_count = query_bytes // bytes_per_query
    invalid_batches = [batch for batch in batches if batch <= 0 or query_count % batch]
    if invalid_batches:
        raise SystemExit(
            "query count must be divisible by every positive batch size; invalid: "
            + ", ".join(map(str, invalid_batches))
        )

    expected_document = json.loads(arguments.expected.read_text(encoding="utf-8"))
    threshold = float(expected_document["threshold"])
    static_sizes = bank_sizes(arguments.bank)
    expected_results = expected_document.get("results", [])
    expected_query_count = expected_document.get("query_count")
    expected_text_dim = expected_document.get("text_dim", 2048)
    input_valid = (
        static_sizes["Bank entries"] > 0
        and query_count > 0
        and expected_query_count == query_count
        and expected_text_dim == 2048
        and isinstance(expected_results, list)
        and len(expected_results) == query_count
    )
    input_detail = (
        f"bank_entries={static_sizes['Bank entries']} "
        f"bank_bytes={static_sizes['Bank-file bytes']} "
        f"queries={query_count}x2048 expected_results={len(expected_results)}"
    )
    workload_valid = (
        bool(backend_specs)
        and all(batch > 0 and query_count % batch == 0 for batch in batches)
        and arguments.trials > 0
        and arguments.warmup >= 0
        and arguments.iters > 0
    )
    intended_measured_queries = (
        len(backend_specs) * len(batches) * arguments.trials
        * arguments.iters * query_count
    )
    workload_detail = (
        f"backends={','.join(backend_specs)} batches={','.join(map(str, batches))} "
        f"trials={arguments.trials} warmup={arguments.warmup} "
        f"iterations={arguments.iters} queries/run={query_count} "
        f"intended_measured_queries={intended_measured_queries}"
    )

    print("\n" + "=" * 78)
    print("RAG BENCHMARK RUN")
    print("=" * 78)
    print(f"Workload: {workload_detail}")
    print(f"Results:  {arguments.results}")
    print("[Phase 1/3] Correctness qualification", flush=True)

    quality_rows = []
    for index, spec in enumerate(backend_specs, start=1):
        print(
            f"  [{index}/{len(backend_specs)}] Running CPU-reference quality gate "
            f"for {spec} (backend initialization may take time)...",
            flush=True,
        )
        quality_start = time.perf_counter()
        quality = evaluate_backend(
            arguments.rag_bench, arguments.bank, arguments.queries,
            arguments.expected, spec,
            score_tolerance=arguments.score_tolerance,
            backend_executables=backend_executables,
        )
        quality_rows.append(quality)
        quality_status = "PASS" if quality["passed"] == "true" else "FAIL"
        print(
            f"      {quality_status} in {time.perf_counter() - quality_start:.1f}s: "
            f"top1={quality['top1_agreement_pct']}% "
            f"gate={quality['gate_agreement_pct']}% "
            f"max_abs_error={quality['max_abs_score_error']}",
            flush=True,
        )
    write_csv(arguments.results / "rag_quality_gate.csv", QUALITY_FIELDS, quality_rows)

    application_rows = []
    stage_rows = []
    memory_rows = []
    hardware_rows = []
    telemetry_samples = []
    cuda_timing_enabled = False
    nvtx_enabled = False
    completed_trials = 0
    print("[Phase 2/3] Warmup and measured benchmark trials", flush=True)
    for backend_spec, quality in zip(backend_specs, quality_rows):
        if quality["passed"] != "true":
            print(f"  SKIP {backend_spec}: quality gate failed", flush=True)
            continue
        backend, precision = parse_backend(backend_spec)
        for batch in batches:
            safe_backend = backend_spec.replace(":", "-")
            records = []
            for trial in range(1, arguments.trials + 1):
                print(
                    f"  START {backend_spec} batch={batch} "
                    f"trial={trial}/{arguments.trials} "
                    f"(initialize -> warmup x{arguments.warmup} -> "
                    f"measure x{arguments.iters})...",
                    flush=True,
                )
                trial_start = time.perf_counter()
                sampler = None
                if arguments.telemetry_provider != "none":
                    sampler = TelemetrySampler(
                        arguments.telemetry_provider,
                        arguments.telemetry_device,
                        arguments.telemetry_interval_ms,
                        arguments.telemetry_power_rail,
                    )
                    sampler.start()
                try:
                    trial_records = run_benchmark(
                        arguments.rag_bench, arguments.bank, arguments.queries,
                        arguments.expected, backend_spec,
                        batch=batch, warmup=arguments.warmup,
                        iterations=arguments.iters, threshold=threshold,
                        backend_executables=backend_executables,
                        raw_output=(arguments.results / "raw" /
                                    f"{safe_backend}-b{batch}-run{trial:02}.csv"),
                    )
                    completed_trials += 1
                finally:
                    if sampler is not None:
                        trial_samples = sampler.stop()
                        measured_phases = [
                            row for row in trial_records
                            if row["mode"] == "measured_phase"
                        ]
                        if measured_phases:
                            mark_measured_phase(
                                trial_samples,
                                float(measured_phases[0]["end_to_end_us"])
                                / 1_000_000.0,
                            )
                        for sample in trial_samples:
                            sample.update({
                                "backend": backend,
                                "precision": precision,
                                "batch": str(batch),
                                "trial": str(trial),
                            })
                            telemetry_samples.append(sample)
                for record in trial_records:
                    record["_trial"] = str(trial)
                records.extend(trial_records)
                print(
                    f"  DONE  {backend_spec} batch={batch} "
                    f"trial={trial}/{arguments.trials} in "
                    f"{time.perf_counter() - trial_start:.1f}s",
                    flush=True,
                )
            cuda_timing_enabled = cuda_timing_enabled or any(
                row.get("cuda_timing_enabled") in {"1", "true", "True"}
                for row in records
            )
            nvtx_enabled = nvtx_enabled or any(
                row.get("nvtx_enabled") in {"1", "true", "True"}
                for row in records
            )
            application_rows.append(
                application_row(records, quality, backend, precision, batch, "all")
            )
            if batch == 1:
                for path in ("accepted", "rejected"):
                    if submission_rows(records, path):
                        application_rows.append(
                            application_row(records, quality, backend, precision, batch, path)
                        )

            vector_paths = ["all"]
            if batch == 1:
                vector_paths.extend(
                    path for path in ("accepted", "rejected")
                    if submission_rows(records, path)
                )
            for path in vector_paths:
                stage_rows.append(stage_row(
                    records, backend, precision, batch, path,
                    "Vector retrieval", "vector_retrieval_us",
                ))
            if batch == 1 and submission_rows(records, "accepted"):
                stage_rows.append(stage_row(
                    records, backend, precision, batch, "accepted",
                    "Payload retrieval", "payload_retrieval_us",
                ))
            timed_rows = [
                row for row in submission_rows(records)
                if row.get("device_timing_available") in {"1", "true", "True"}
            ]
            if timed_rows:
                for label, field in (
                    ("CPU normalization", "cpu_normalization_us"),
                    ("Buffer preparation", "buffer_preparation_us"),
                    ("H2D", "h2d_us"),
                    ("Conversion", "conversion_us"),
                    ("GEMM", "gemm_us"),
                    ("Top-1 reduction", "reduction_us"),
                    ("D2H", "d2h_us"),
                    ("Result construction", "host_result_construction_us"),
                    ("Device total", "device_total_us"),
                ):
                    stage_rows.append(stage_row(
                        records, backend, precision, batch, "all", label, field,
                    ))

            payload_sizes = [
                int(row["payload_bytes"])
                for row in measured_queries(records) if is_accepted(row)
            ]
            measured_phases = [
                row for row in records if row["mode"] == "measured_phase"
            ]
            memory_samples = [
                row for row in measured_queries(records)
                if row.get("device_memory_available")
                in {"1", "true", "True"}
            ]
            memory_rows.append({
                "Platform": backend,
                "Batch": batch,
                "Type": precision.upper(),
                **static_sizes,
                "Mean returned payload bytes": (
                    f"{sum(payload_sizes) / len(payload_sizes):.3f}"
                    if payload_sizes else "0"
                ),
                "Peak host RSS": max(
                    int(row["peak_host_rss_bytes"]) for row in measured_phases
                ),
                "Persistent device memory": (
                    max(int(row["persistent_device_bytes"]) for row in memory_samples)
                    if memory_samples else ""
                ),
                "Peak device memory": (
                    max(int(row["peak_device_bytes"]) for row in memory_samples)
                    if memory_samples else ""
                ),
                "Workspace bytes": (
                    max(int(row["workspace_bytes"]) for row in memory_samples)
                    if memory_samples else ""
                ),
            })
            hardware_rows.append(hardware_row(
                records, backend, precision, batch, static_sizes["Bank entries"]
            ))

    print("[Phase 3/3] Aggregating metrics and writing artifacts...", flush=True)
    aggregate_start = time.perf_counter()
    thermal_rows = summarize_telemetry(telemetry_samples)
    energy_by_configuration = {
        (row["Platform"], row["Type"], str(row["Batch"])): row["Measured energy J"]
        for row in thermal_rows if row["Measured energy J"] != ""
    }
    measured_query_total = arguments.trials * arguments.iters * query_count
    for row in application_rows:
        if not str(row["Mode"]).endswith("/all"):
            continue
        energy = energy_by_configuration.get(
            (str(row["Platform"]), str(row["Type"]), str(row["Batch"]))
        )
        if energy is not None:
            row["J/query"] = f"{float(energy) / measured_query_total:.9f}"

    write_csv(arguments.results / "rag_application_layer.csv", APPLICATION_FIELDS,
              application_rows)
    write_csv(arguments.results / "rag_stage_layer.csv", STAGE_FIELDS, stage_rows)
    write_csv(arguments.results / "rag_memory_layer.csv", MEMORY_FIELDS, memory_rows)
    write_csv(arguments.results / "rag_hardware_layer.csv", HARDWARE_FIELDS,
              hardware_rows)
    write_csv(arguments.results / "rag_telemetry.csv", TELEMETRY_FIELDS,
              telemetry_samples)
    write_csv(arguments.results / "rag_power_rails.csv", POWER_RAIL_FIELDS,
              expand_power_rails(telemetry_samples))
    write_csv(arguments.results / "rag_thermal_layer.csv", THERMAL_FIELDS,
              thermal_rows)

    rag_root = Path(__file__).resolve().parents[1]
    telemetry_error_count = sum(bool(sample.get("error")) for sample in telemetry_samples)
    throttled_sample_count = sum(
        sample.get("throttled") in {"1", "true", "True"}
        for sample in telemetry_samples
    )
    manifest = {
        "schema": "rag-benchmark-manifest-v5",
        "raw_schema": "rag-benchmark-raw-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.platform(),
        "python": platform.python_version(),
        "backends": backend_specs,
        "batches": batches,
        "warmup_iterations": arguments.warmup,
        "measured_iterations": arguments.iters,
        "independent_trials": arguments.trials,
        "threshold": threshold,
        "quality_gate": {
            "required_top1_pct": 100.0,
            "required_gate_pct": 100.0,
            "max_abs_score_error": arguments.score_tolerance,
        },
        "versions": version_manifest(rag_root),
        "hardware_metrics": {
            "hardware_layer": hardware_rows,
            "memory_layer": memory_rows,
            "thermal_layer": thermal_rows,
            "telemetry_sample_count": len(telemetry_samples),
            "telemetry_error_count": telemetry_error_count,
            "throttled_sample_count": throttled_sample_count,
        },
        "instrumentation": {
            "cuda_event_timing": cuda_timing_enabled,
            "nvtx": nvtx_enabled,
            "telemetry": {
                "provider": arguments.telemetry_provider,
                "device": arguments.telemetry_device,
                "interval_ms": arguments.telemetry_interval_ms,
                "power_rail": arguments.telemetry_power_rail,
                "power_boundary": arguments.telemetry_power_boundary,
                "scope": "entire benchmark child process per trial",
                "energy_scope": "final measured phase; requires at least two samples",
            },
        },
        "provenance": {
            "git_revision": command_output([
                "git", "-C", str(rag_root),
                "rev-parse", "HEAD",
            ]),
            "git_dirty": bool(command_output([
                "git", "-C", str(rag_root),
                "status", "--porcelain",
            ])),
            "compiler": first_line(command_output(["c++", "--version"])),
            "cuda_version": command_output(["nvcc", "--version"]),
            "driver": command_output([
                "nvidia-smi", "--query-gpu=driver_version,name,memory.total",
                "--format=csv,noheader",
            ]),
            "nsight_systems_version": command_output(["nsys", "--version"]),
            "nsight_compute_version": command_output(["ncu", "--version"]),
            "power_mode": arguments.power_mode,
            "clock_policy": arguments.clock_policy,
            "cpu_governor": arguments.cpu_governor,
        },
        "files": {
            name: {"path": str(path.resolve()), "sha256": file_sha256(path)}
            for name, path in {
                "executable": arguments.rag_bench,
                "bank": arguments.bank,
                "queries": arguments.queries,
                "expected": arguments.expected,
            }.items()
        },
    }
    manifest_path = arguments.results / "rag_run_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(
        f"  DONE  Wrote benchmark artifacts to {arguments.results} in "
        f"{time.perf_counter() - aggregate_start:.1f}s",
        flush=True,
    )
    expected_configurations = len(backend_specs) * len(batches)
    expected_trials = expected_configurations * arguments.trials
    application_all_rows = sum(
        str(row["Mode"]).endswith("/all") for row in application_rows
    )
    telemetry_valid = (
        arguments.telemetry_provider == "none"
        or any(not sample.get("error") for sample in telemetry_samples)
    )
    output_valid = (
        completed_trials == expected_trials
        and application_all_rows == expected_configurations
        and len(memory_rows) == expected_configurations
        and len(hardware_rows) == expected_configurations
        and telemetry_valid
    )
    output_detail = (
        f"completed_trials={completed_trials}/{expected_trials} "
        f"application_rows={application_all_rows}/{expected_configurations} "
        f"memory_rows={len(memory_rows)}/{expected_configurations} "
        f"hardware_rows={len(hardware_rows)}/{expected_configurations} "
        f"telemetry_samples={len(telemetry_samples)}"
    )
    print_validation_checks(
        input_valid=input_valid,
        input_detail=input_detail,
        workload_valid=workload_valid,
        workload_detail=workload_detail,
        quality_rows=quality_rows,
        score_tolerance=arguments.score_tolerance,
        output_valid=output_valid,
        output_detail=output_detail,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
