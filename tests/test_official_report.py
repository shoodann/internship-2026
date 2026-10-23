import csv
import json

from latentmas_official.report import BENCHMARKS, METHODS, build_report


def test_report_validates_and_aggregates_complete_suite(tmp_path):
    for benchmark in BENCHMARKS:
        for method in METHODS:
            output = tmp_path / benchmark / method
            output.mkdir(parents=True)
            records = [
                {
                    "item_id": f"{benchmark}-{index}",
                    "benchmark": benchmark,
                    "method": method,
                    "correct": index == 0,
                    "elapsed_sec": 2.0,
                    "output_tokens": 10,
                    "peak_gpu_mb": 100.0,
                }
                for index in range(2)
            ]
            (output / "results.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
            )

    build_report(tmp_path, expected_samples=2)

    completion = json.loads((tmp_path / "reports" / "completion.json").read_text(encoding="utf-8"))
    assert completion["status"] == "complete"
    assert completion["total_records"] == 24
    with (tmp_path / "reports" / "method_summary.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert all(float(row["accuracy"]) == 0.5 for row in rows)
