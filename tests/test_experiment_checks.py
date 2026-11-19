"""Exercise the saved-run safety checks without a GPU or model downloads."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.check_experiment import check


METHODS = ["baseline", "text_mas", "latent_mas", "latent_mas_direct"]


class SavedExperimentChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for condition in METHODS:
            folder = self.root / condition
            folder.mkdir()
            latent = condition.startswith("latent_mas")
            method = "latent_mas" if latent else condition
            manifest = dict(
                method=method, model="Qwen/Qwen3-8B", samples=1, seed=67,
                selection_samples=800, max_new_tokens=4096, temperature=0.6, top_p=0.95,
                upstream_commit="pinned", dataset_revision="pinned", item_ids=["sample_1"],
                prompt="sequential", think=False, benchmark="cruxeval_o",
                direct_latent_final=condition == "latent_mas_direct", manual_scoring=True,
                capture_diagnostics=True, gpu="RTX 5090", latent_steps=20 if latent else None,
                latent_space_realign=latent,
            )
            row = dict(
                item_id="sample_1", method=method, model=manifest["model"], question="q", gold="1",
                raw_prediction="1", evaluation_status="pending_manual", scoring_error=None,
                elapsed_sec=1.0, peak_gpu_mb=100.0, agents=[{"output": "1"}],
                generation_calls=[dict(generated_tokens=1, ttft_sec=0.1, hit_token_limit=False)],
                activation_file="item-0001.npz" if latent else None,
                latent_steps=manifest["latent_steps"],
            )
            self.write_json(folder / "manifest.json", manifest)
            self.write_rows(folder / "results.jsonl", [row])
            with (folder / "summary.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["item_id"])
                writer.writeheader()
                writer.writerow({"item_id": "sample_1"})
            if latent:
                activations = folder / "activations"
                activations.mkdir()
                with zipfile.ZipFile(activations / "item-0001.npz", "w") as archive:
                    for key in ("raw_hidden.npy", "matrix_output.npy", "aligned.npy"):
                        archive.writestr(key, b"fixture")
                for name in ("input_reference.npz", "alignment_distributions.png", "alignment_statistics.csv"):
                    (activations / name).write_bytes(b"fixture")

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    @staticmethod
    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def change_manifest(self, condition, **updates):
        path = self.root / condition / "manifest.json"
        value = json.loads(path.read_text())
        value.update(updates)
        self.write_json(path, value)

    def change_row(self, condition, **updates):
        path = self.root / condition / "results.jsonl"
        row = json.loads(path.read_text())
        row.update(updates)
        self.write_rows(path, [row])

    def test_complete_four_conditions_pass(self):
        check(self.root, METHODS, 1)

    def test_direct_final_flag_cannot_be_mislabeled(self):
        self.change_manifest("latent_mas_direct", direct_latent_final=False)
        with self.assertRaisesRegex(ValueError, "final-thinking"):
            check(self.root, METHODS, 1)

    def test_different_gold_is_rejected(self):
        self.change_row("text_mas", gold="2")
        with self.assertRaisesRegex(ValueError, "questions/gold"):
            check(self.root, METHODS, 1)

    def test_duplicate_results_are_rejected(self):
        path = self.root / "baseline" / "results.jsonl"
        row = json.loads(path.read_text())
        self.write_rows(path, [row, copy.deepcopy(row)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check(self.root, METHODS, 1)

    def test_missing_activation_blocks_success(self):
        (self.root / "latent_mas" / "activations" / "item-0001.npz").unlink()
        with self.assertRaises(OSError):
            check(self.root, METHODS, 1)

    def test_mismatched_latent_budgets_are_rejected(self):
        self.change_manifest("latent_mas_direct", latent_steps=10)
        self.change_row("latent_mas_direct", latent_steps=10)
        with self.assertRaisesRegex(ValueError, "latent budgets"):
            check(self.root, METHODS, 1)

    def test_invalid_gpu_measurement_is_rejected(self):
        self.change_row("baseline", peak_gpu_mb=0)
        with self.assertRaisesRegex(ValueError, "peak_gpu_mb"):
            check(self.root, METHODS, 1)

    def test_incomplete_summary_is_rejected(self):
        (self.root / "baseline" / "summary.csv").write_text("item_id\n")
        with self.assertRaisesRegex(ValueError, "incomplete summary"):
            check(self.root, METHODS, 1)

    def test_bad_answer_is_not_an_infrastructure_failure(self):
        self.change_row("baseline", raw_prediction="wrong answer", open_think=True)
        check(self.root, METHODS, 1)


if __name__ == "__main__":
    unittest.main()
