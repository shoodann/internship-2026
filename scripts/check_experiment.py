"""Validate saved CRUXEval runs without loading a model or grading answers."""

import argparse
import csv
import json
import math
from pathlib import Path
import zipfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(root, methods, samples):
    shared = None
    questions = None
    warnings = []
    for condition in methods:
        folder = root / condition
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        ids = [row["item_id"] for row in rows]
        require(len(rows) == samples == len(set(ids)), f"{condition}: missing or duplicate results")
        require(manifest["samples"] == samples and set(ids) == set(manifest["item_ids"]), f"{condition}: manifest/result mismatch")
        expected_method = "latent_mas" if condition == "latent_mas_direct" else condition
        require(manifest["method"] == expected_method, f"{condition}: wrong method")
        require(manifest["direct_latent_final"] == (condition == "latent_mas_direct"), f"{condition}: wrong final-thinking setting")
        require(manifest["benchmark"] == "cruxeval_o" and manifest["manual_scoring"] and manifest["capture_diagnostics"], f"{condition}: wrong benchmark/diagnostics/scoring settings")
        require(bool(manifest.get("gpu")), f"{condition}: GPU not recorded")
        common = {key: manifest[key] for key in (
            "model", "seed", "selection_samples", "max_new_tokens", "temperature", "top_p",
            "upstream_commit", "dataset_revision", "item_ids", "prompt", "think",
        )}
        require(shared is None or shared == common, f"{condition}: conditions use different questions or settings")
        shared = common
        question_map = {r["item_id"]: (r["question"], r["gold"]) for r in rows}
        require(questions is None or questions == question_map, f"{condition}: questions/gold differ")
        questions = question_map
        with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
            summary_ids = [r["item_id"] for r in csv.DictReader(handle)]
        require(len(summary_ids) == samples and set(summary_ids) == set(ids), f"{condition}: incomplete summary")
        for row in rows:
            label = f"{condition}/{row['item_id']}"
            require(row["method"] == expected_method and row["model"] == manifest["model"], f"{label}: wrong result metadata")
            require(row.get("scoring_error") is None and row["evaluation_status"] == "pending_manual", f"{label}: unexpected scoring state")
            for key in ("elapsed_sec", "peak_gpu_mb"):
                require(isinstance(row[key], (int, float)) and math.isfinite(row[key]) and row[key] > 0, f"{label}: invalid {key}")
            require(bool(row.get("agents")) and bool(row.get("generation_calls")), f"{label}: missing agent/generation diagnostics")
            for call in row["generation_calls"]:
                require(call["generated_tokens"] > 0 and call["ttft_sec"] is not None and math.isfinite(call["ttft_sec"]) and call["ttft_sec"] >= 0, f"{label}: invalid token/TTFT diagnostics")
            if not row["raw_prediction"].strip() or row.get("open_think") or any(c.get("hit_token_limit") for c in row["generation_calls"]):
                warnings.append(f"{label}: empty/unclosed/token-limited output; review manually")
            if expected_method == "latent_mas":
                require(manifest["latent_space_realign"] and manifest["latent_steps"] > 0 and row["latent_steps"] == manifest["latent_steps"], f"{label}: invalid latent settings")
                filename = row.get("activation_file")
                require(bool(filename), f"{label}: missing activation file")
                with zipfile.ZipFile(folder / "activations" / filename) as archive:
                    require({"raw_hidden.npy", "matrix_output.npy", "aligned.npy"} <= set(archive.namelist()) and archive.testzip() is None, f"{label}: damaged activation archive")
        if expected_method == "latent_mas":
            for name in ("input_reference.npz", "alignment_distributions.png", "alignment_statistics.csv"):
                p = folder / "activations" / name
                require(p.is_file() and p.stat().st_size > 0, f"{condition}: missing {name}")
        print(f"PASS: {condition}: {samples} results, matching settings and diagnostics")
    latent_settings = []
    for name in ("latent_mas", "latent_mas_direct"):
        if name in methods:
            m = json.loads((root / name / "manifest.json").read_text(encoding="utf-8"))
            latent_settings.append((m["latent_steps"], m["latent_space_realign"]))
    require(len(set(latent_settings)) <= 1, "Latent conditions use different latent budgets")
    for warning in warnings[:5]:
        print(f"WARN: {warning}")
    if len(warnings) > 5:
        print(f"WARN: {len(warnings)} outputs need manual review in total.")
    print("PASS: saved experiment checks. Answer correctness still needs manual evaluation.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--methods", nargs="+", required=True, choices=("baseline", "text_mas", "latent_mas", "latent_mas_direct"))
    args = parser.parse_args()
    try:
        check(args.input, args.methods, args.samples)
    except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile) as error:
        parser.exit(1, f"FAIL: {error}\nDo not start the full run until this is resolved.\n")


if __name__ == "__main__":
    main()
