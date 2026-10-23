"""Validate completed official runs and create compact accuracy, cost, and coverage reports."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


BENCHMARKS = ("math500", "bbeh", "musr", "cruxeval_o")
METHODS = ("baseline", "text_mas", "latent_mas")


def _read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_report(root: Path, expected_samples: int) -> None:
    report_dir = root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    all_records = []
    incomplete = []

    for benchmark in BENCHMARKS:
        for method in METHODS:
            records = _read_records(root / benchmark / method / "results.jsonl")
            records = list({str(record["item_id"]): record for record in records}.values())
            errors = sum(record.get("correct") is None or bool(record.get("scoring_error")) for record in records)
            if errors:
                incomplete.append(f"{benchmark}/{method}: {errors} scoring errors; accuracy is provisional")
            all_records.extend(records)
            if len(records) != expected_samples:
                incomplete.append(f"{benchmark}/{method}: {len(records)}/{expected_samples}")
            correct = sum(bool(record.get("correct")) for record in records)
            elapsed = sum(float(record.get("elapsed_sec", 0)) for record in records)
            output_tokens = sum(int(record.get("output_tokens", 0)) for record in records)
            summary_rows.append({
                "benchmark": benchmark,
                "method": method,
                "completed": len(records),
                "expected": expected_samples,
                "scoring_errors": errors,
                "accuracy": round(correct / len(records), 4) if records else "",
                "correct": correct,
                "elapsed_sec": round(elapsed, 2),
                "mean_sec_per_item": round(elapsed / len(records), 2) if records else "",
                "output_tokens": output_tokens,
                "mean_output_tokens": round(output_tokens / len(records), 2) if records else "",
                "mean_peak_gpu_mb": round(sum(float(record.get("peak_gpu_mb", 0)) for record in records) / len(records), 2) if records else "",
            })

    fields = (
        "benchmark", "method", "completed", "expected", "scoring_errors", "accuracy", "correct",
        "elapsed_sec", "mean_sec_per_item", "output_tokens", "mean_output_tokens", "mean_peak_gpu_mb",
    )
    _write_csv(report_dir / "condition_summary.csv", summary_rows, fields)

    method_groups: dict[str, list[dict]] = defaultdict(list)
    for record in all_records:
        method_groups[str(record["method"])].append(record)
    method_rows = []
    for method in METHODS:
        records = method_groups[method]
        correct = sum(bool(record.get("correct")) for record in records)
        elapsed = sum(float(record.get("elapsed_sec", 0)) for record in records)
        tokens = sum(int(record.get("output_tokens", 0)) for record in records)
        method_rows.append({
            "method": method,
            "completed": len(records),
            "accuracy": round(correct / len(records), 4) if records else "",
            "correct": correct,
            "elapsed_sec": round(elapsed, 2),
            "mean_sec_per_item": round(elapsed / len(records), 2) if records else "",
            "output_tokens": tokens,
            "mean_output_tokens": round(tokens / len(records), 2) if records else "",
        })
    _write_csv(
        report_dir / "method_summary.csv",
        method_rows,
        ("method", "completed", "accuracy", "correct", "elapsed_sec", "mean_sec_per_item", "output_tokens", "mean_output_tokens"),
    )

    status = "complete" if not incomplete else "incomplete"
    manifest = {
        "status": status,
        "expected_samples_per_condition": expected_samples,
        "expected_conditions": len(BENCHMARKS) * len(METHODS),
        "total_records": len(all_records),
        "incomplete_conditions": incomplete,
    }
    (report_dir / "completion.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report status: {status}")
    print(f"Saved reports to: {report_dir.resolve()}")
    if incomplete:
        raise RuntimeError("Incomplete conditions: " + "; ".join(incomplete))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--expected-samples", type=int, default=100)
    args = parser.parse_args()
    build_report(args.input, args.expected_samples)


if __name__ == "__main__":
    main()
