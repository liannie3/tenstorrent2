"""Run deterministic correctness qualification for the TT-Metal backend."""

from __future__ import annotations

import argparse
import array
import csv
import json
import math
import os
import struct
from pathlib import Path

from generate_corpus import generate
from quality_gate import FIELDS, evaluate_backend


BACKEND = "tt-metal-optimized:bf16"
TEXT_DIMENSION = 2048
VISUAL_BYTES = 101 * 1024 * 4


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["case", "entries", *FIELDS])
        writer.writeheader()
        writer.writerows(rows)


def bank_entries(path: Path) -> int:
    with path.open("rb") as source:
        header = source.read(24)
    magic, entries, dimension, _, _ = struct.unpack("<8s4I", header)
    if magic != b"RAGBANK1" or dimension != TEXT_DIMENSION:
        raise ValueError(f"invalid RAG bank: {path}")
    return entries


def scale_queries(source: Path, destination: Path) -> None:
    values = array.array("f")
    values.frombytes(source.read_bytes())
    if len(values) == 0 or len(values) % TEXT_DIMENSION:
        raise ValueError("query file has an invalid shape")
    scales = (0.125, 0.5, 2.0, 8.0)
    for query in range(len(values) // TEXT_DIMENSION):
        scale = scales[query % len(scales)]
        begin = query * TEXT_DIMENSION
        for index in range(begin, begin + TEXT_DIMENSION):
            values[index] *= scale
    destination.write_bytes(values.tobytes())


def write_adversarial_fixture(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    keys = []
    for selected in (0, 1, 0):
        key = [0.0] * TEXT_DIMENSION
        key[selected] = 1.0
        keys.append(key)

    header_size = 24
    keys_size = len(keys) * TEXT_DIMENSION * 4
    offsets_size = len(keys) * 8
    payload_offset = header_size + keys_size + offsets_size
    payloads: list[bytes] = []
    offsets: list[int] = []
    for entry in range(len(keys)):
        description = f"adversarial-{entry}".encode("utf-8")
        payload = struct.pack("<I", len(description)) + description + bytes(VISUAL_BYTES)
        offsets.append(payload_offset)
        payloads.append(payload)
        payload_offset += len(payload)

    with (output / "bank.bin").open("wb") as bank:
        bank.write(struct.pack(
            "<8s4I", b"RAGBANK1", len(keys), TEXT_DIMENSION, 101, 1024
        ))
        for key in keys:
            bank.write(struct.pack(f"<{TEXT_DIMENSION}f", *key))
        bank.write(struct.pack(f"<{len(offsets)}Q", *offsets))
        for payload in payloads:
            bank.write(payload)

    queries = []
    for selected, scale in ((0, 2.0), (1, 0.125), (0, 8.0)):
        query = [0.0] * TEXT_DIMENSION
        query[selected] = scale
        queries.append(query)
    rejection = [1.0 if index % 2 else -1.0 for index in range(TEXT_DIMENSION)]
    queries.append(rejection)
    with (output / "queries.f32").open("wb") as query_file:
        for query in queries:
            query_file.write(struct.pack(f"<{TEXT_DIMENSION}f", *query))

    rejected_score = 1.0 / math.sqrt(TEXT_DIMENSION)
    expected = {
        "format": "RAG_EXPECTED1",
        "text_dim": TEXT_DIMENSION,
        "query_count": len(queries),
        "threshold": 1.0,
        "results": [
            {"query_index": 0, "top1_id": 0, "accepted": True, "score": 1.0},
            {"query_index": 1, "top1_id": 1, "accepted": True, "score": 1.0},
            {"query_index": 2, "top1_id": 0, "accepted": True, "score": 1.0},
            {
                "query_index": 3,
                "top1_id": 1,
                "accepted": False,
                "score": rejected_score,
            },
        ],
    }
    (output / "expected.json").write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def evaluate_case(
    executable: Path,
    directory: Path,
    case: str,
    score_tolerance: float,
) -> dict:
    row = evaluate_backend(
        executable,
        directory / "bank.bin",
        directory / "queries.f32",
        directory / "expected.json",
        BACKEND,
        score_tolerance=score_tolerance,
    )
    return {"case": case, "entries": bank_entries(directory / "bank.bin"), **row}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rag-bench", type=Path, required=True)
    parser.add_argument("--runtime-cwd", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "tt-metal-qualification",
    )
    parser.add_argument("--bank-sizes", default="1,31,32,33")
    parser.add_argument("--query-count", type=int, default=8)
    parser.add_argument("--score-tolerance", type=float, default=0.005)
    parser.add_argument(
        "--baseline-data", type=Path,
        default=Path(__file__).resolve().parents[1] / "bench_data",
    )
    args = parser.parse_args()

    executable = args.rag_bench.resolve()
    runtime_cwd = args.runtime_cwd.resolve()
    output = args.output.resolve()
    baseline = args.baseline_data.resolve()
    if not executable.is_file() or not runtime_cwd.is_dir():
        parser.error("rag_bench and runtime cwd must exist")
    sizes = [int(item) for item in args.bank_sizes.split(",") if item.strip()]
    if not sizes or any(size <= 0 for size in sizes):
        parser.error("bank sizes must be positive")

    output.mkdir(parents=True, exist_ok=True)
    cases: list[tuple[str, Path]] = []
    for size in sizes:
        directory = output / "fixtures" / f"entries-{size}"
        generate(directory, entries=size, query_count=args.query_count)
        cases.append((f"geometry-{size}", directory))

    adversarial = output / "fixtures" / "adversarial"
    write_adversarial_fixture(adversarial)
    cases.append(("tie-threshold-rejection", adversarial))

    scaled = output / "fixtures" / "scaled-baseline"
    scaled.mkdir(parents=True, exist_ok=True)
    for name in ("bank.bin", "expected.json"):
        target = scaled / name
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to((baseline / name).resolve())
    scale_queries(baseline / "queries.f32", scaled / "queries.f32")
    cases.append(("scaled-baseline", scaled))

    previous_cwd = Path.cwd()
    rows: list[dict] = []
    try:
        os.chdir(runtime_cwd)
        os.environ.pop("RAG_TT_METAL_HOST_NORMALIZATION", None)
        for case, directory in cases:
            print(f"running {case}", flush=True)
            rows.append(evaluate_case(
                executable, directory, case, args.score_tolerance
            ))
    finally:
        os.chdir(previous_cwd)

    summary = output / "qualification.csv"
    write_rows(summary, rows)
    failed = [row["case"] for row in rows if row["passed"] != "true"]
    print(f"wrote {summary}")
    if failed:
        print("qualification failed: " + ", ".join(failed))
        return 1
    print("qualification passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
