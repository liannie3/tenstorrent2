"""End-to-end smoke test for the stdlib-only benchmark harness."""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_benchmark_tools.py RAG_BENCH")
    rag_bench = Path(sys.argv[1]).resolve()
    rag_root = Path(__file__).resolve().parents[1]
    tools = rag_root / "tools"
    sys.path.insert(0, str(tools))
    from bench_harness import hardware_row
    from benchmark_common import RAW_FIELDS, extract_benchmark_csv
    from run_bank_sweep import DEFAULT_SIZES

    assert DEFAULT_SIZES == "10,100,3400,10000"

    header = ",".join(RAW_FIELDS)
    values = {field: "" for field in RAW_FIELDS}
    values.update({"backend": "ttnn-reference", "mode": "measured"})
    row_buffer = __import__("io").StringIO()
    writer = csv.DictWriter(row_buffer, fieldnames=RAW_FIELDS, lineterminator="\n")
    writer.writerow(values)
    clean, parsed, diagnostics = extract_benchmark_csv(
        "TT runtime startup log\n" + header + "\n" + row_buffer.getvalue()
        + "TT runtime shutdown log\n",
        "ttnn-reference",
    )
    assert clean.startswith(header + "\n")
    assert len(parsed) == 1 and parsed[0]["mode"] == "measured"
    assert diagnostics == "TT runtime startup log\nTT runtime shutdown log"

    synthetic = []
    for trial, device_us in (("1", "20"), ("2", "22")):
        for query_index in (0, 1):
            synthetic.append({
                "_trial": trial,
                "mode": "measured",
                "iteration": "0",
                "query_index": str(query_index),
                "device_timing_available": "1",
                "device_total_us": device_us,
                "h2d_us": "2",
                "conversion_us": "0",
                "gemm_us": "14",
                "reduction_us": "3",
                "d2h_us": "1",
                "h2d_bytes": str(2 * 2048 * 4),
                "d2h_bytes": "24",
                "cpu_normalization_us": "4",
                "buffer_preparation_us": "1",
                "host_result_construction_us": "1",
                "vector_retrieval_us": "30",
                "accepted": "1",
            })
    aggregated = hardware_row(synthetic, "cuda-optimized", "fp32", 2, 8)
    assert aggregated["Trials"] == 2
    assert aggregated["Samples"] == 2
    assert aggregated["Device us/query"] == "10.500000"
    assert aggregated["Transfer bytes/query"] == "8204.000"

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        data = root / "data"
        results = root / "results"
        subprocess.run(
            [
                sys.executable,
                str(tools / "generate_corpus.py"),
                "--output",
                str(data),
                "--entries",
                "8",
            ],
            check=True,
        )
        generated = [data / "bank.bin", data / "queries.f32", data / "expected.json"]
        first_hashes = [hashlib.sha256(path.read_bytes()).digest() for path in generated]
        subprocess.run(
            [
                sys.executable,
                str(tools / "generate_corpus.py"),
                "--output",
                str(data),
                "--entries",
                "8",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        assert first_hashes == [
            hashlib.sha256(path.read_bytes()).digest() for path in generated
        ]
        variable_data = root / "variable-data"
        subprocess.run(
            [
                sys.executable,
                str(tools / "generate_corpus.py"),
                "--output",
                str(variable_data),
                "--entries",
                "3",
                "--query-count",
                "4",
            ],
            check=True,
        )
        variable_manifest = json.loads(
            (variable_data / "bank.bin.json").read_text(encoding="utf-8")
        )
        assert variable_manifest["entries"] == 3
        assert variable_manifest["metadata"]["entries"] == 3
        variable_expected = json.loads(
            (variable_data / "expected.json").read_text(encoding="utf-8")
        )
        assert variable_expected["query_count"] == 4
        benchmark_run = subprocess.run(
            [
                sys.executable,
                str(tools / "bench_harness.py"),
                "--rag-bench",
                str(rag_bench),
                "--bank",
                str(data / "bank.bin"),
                "--queries",
                str(data / "queries.f32"),
                "--expected",
                str(data / "expected.json"),
                "--warmup",
                "1",
                "--iters",
                "2",
                "--trials",
                "2",
                "--score-tolerance",
                "0.032",
                "--batches",
                "1,128",
                "--results",
                str(results),
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        validation_lines = [
            line for line in benchmark_run.stdout.splitlines()
            if line.startswith("[PASS]") or line.startswith("[FAIL]")
        ]
        assert len(validation_lines) == 4
        assert validation_lines[0].startswith("[PASS] 1/4 Input validity:")
        assert validation_lines[1].startswith(
            "[PASS] 2/4 Workload size and parameters:"
        )
        assert validation_lines[2].startswith(
            "[PASS] 3/4 Output correctness vs CPU:"
        )
        assert "max_abs_error=" in benchmark_run.stdout
        assert "<= threshold=0.032" in benchmark_run.stdout
        assert validation_lines[3].startswith("[PASS] 4/4 Output validity:")
        with (results / "rag_quality_gate.csv").open(newline="", encoding="utf-8") as source:
            quality = list(csv.DictReader(source))
        assert quality[0]["passed"] == "true"
        with (results / "rag_application_layer.csv").open(newline="", encoding="utf-8") as source:
            application = list(csv.DictReader(source))
        assert {row["Mode"] for row in application} == {
            "Host-facing/all", "Host-facing/accepted", "Host-facing/rejected",
            "Batch request/all",
        }
        assert {int(row["Batch"]) for row in application} == {1, 128}
        assert {int(row["Trials"]) for row in application} == {2}
        assert float(application[0]["P95 ms"]) > 0.0
        assert float(application[0]["Queries/s"]) > 0.0

        with (results / "rag_stage_layer.csv").open(newline="", encoding="utf-8") as source:
            stages = list(csv.DictReader(source))
        assert {row["Stage"] for row in stages} == {
            "Vector retrieval", "Payload retrieval"
        }
        assert all(float(row["P95 ms"]) >= 0.0 for row in stages)
        assert (results / "rag_memory_layer.csv").is_file()
        manifest_path = results / "rag_run_manifest.json"
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["schema"] == "rag-benchmark-manifest-v5"
        assert manifest["raw_schema"] == "rag-benchmark-raw-v2"
        assert manifest["quality_gate"] == {
            "required_top1_pct": 100.0,
            "required_gate_pct": 100.0,
            "max_abs_score_error": 0.032,
        }
        assert manifest["versions"]["python"]
        assert manifest["versions"]["rag_git_revision"]
        hardware_metrics = manifest["hardware_metrics"]
        assert len(hardware_metrics["hardware_layer"]) == 2
        assert len(hardware_metrics["memory_layer"]) == 2
        assert hardware_metrics["thermal_layer"] == []
        assert hardware_metrics["telemetry_sample_count"] == 0
        assert hardware_metrics["telemetry_error_count"] == 0
        assert hardware_metrics["throttled_sample_count"] == 0
        instrumentation = manifest["instrumentation"]
        assert isinstance(instrumentation["cuda_event_timing"], bool)
        assert isinstance(instrumentation["nvtx"], bool)
        assert instrumentation["telemetry"] == {
            "provider": "none",
            "device": 0,
            "interval_ms": 500,
            "power_rail": "unspecified",
            "power_boundary": "unspecified",
            "scope": "entire benchmark child process per trial",
            "energy_scope": "final measured phase; requires at least two samples",
        }
        with (results / "rag_telemetry.csv").open(
            newline="", encoding="utf-8"
        ) as source:
            assert list(csv.DictReader(source)) == []
        with (results / "rag_thermal_layer.csv").open(
            newline="", encoding="utf-8"
        ) as source:
            assert list(csv.DictReader(source)) == []
        with (results / "rag_hardware_layer.csv").open(
            newline="", encoding="utf-8"
        ) as source:
            hardware = list(csv.DictReader(source))
        assert all(row["Device us/query"] == "" for row in hardware)
        raw_path = results / "raw" / "cpu-b1-run01.csv"
        assert raw_path.is_file()
        with raw_path.open(newline="", encoding="utf-8") as source:
            raw = list(csv.DictReader(source))
        measured = [row for row in raw if row["mode"] == "measured"]
        summary = next(row for row in raw if row["mode"] == "measured_phase")
        assert int(summary["peak_host_rss_bytes"]) > 0
        assert all(
            float(row["end_to_end_us"]) >= float(row["vector_retrieval_us"])
            for row in measured
        )
        assert all(
            float(row["payload_retrieval_us"]) == 0.0
            for row in measured if row["accepted"] == "0"
        )
        assert all(
            float(row["payload_retrieval_us"]) > 0.0
            for row in measured if row["accepted"] == "1"
        )
        assert all(row["device_timing_available"] == "0" for row in measured)
        assert all(row["device_total_us"] == "" for row in measured)

        report = root / "report.md"
        report.write_text(
            (rag_root / "docs" / "performance_evaluation.md").read_text(
                encoding="utf-8"
            ),
            encoding="utf-8",
        )
        subprocess.run(
            [
                sys.executable,
                str(tools / "render_report.py"),
                "--report",
                str(report),
                "--results",
                str(results),
            ],
            check=True,
        )
        rendered = report.read_text(encoding="utf-8")
        assert rendered.startswith("# RAG Subsystem Benchmark Report\n")
        assert "See the raw CSV files for full precision." in rendered
        assert "| CPU reference | FP32 | 1 | 2 | 512 | Single request · all |" in rendered
        assert "| CPU reference | FP32 | 1 | accepted | Payload retrieval |" in rendered
        assert "## Hardware efficiency and host overhead" in rendered
        assert "Batch P99 (µs)" in rendered
        assert "CPU normalization P50 (µs)" in rendered


if __name__ == "__main__":
    main()
