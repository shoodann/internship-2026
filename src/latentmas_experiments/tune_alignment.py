"""Tune the global scale of a saved alignment matrix on calibration prompts and select it on separate validation prompts."""

import argparse
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from latentmas_experiments.artifacts import write_csv
from latentmas_experiments.inspect_model import select_device


CALIBRATION_PROMPTS = [
    "Explain why multiplying two negative numbers gives a positive result.",
    "A train travels 180 kilometers in 2.5 hours. Compute its average speed and explain the units.",
    "If all roses are flowers and some flowers fade quickly, what can and cannot be concluded about roses?",
    "Describe how evaporation and condensation differ at the molecular level.",
]

VALIDATION_PROMPTS = [
    "Find the smallest positive integer n that is divisible by 9, leaves remainder 2 modulo 5, and remainder 3 modulo 7.",
    "A box contains red, blue, and green balls. Explain how to compute the probability of drawing two red balls without replacement.",
    "Why does adding a ridge term improve the numerical stability of an ill-conditioned matrix inverse?",
]


def representation_values(model, tokenizer, prompt: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        input_embeddings = model.get_input_embeddings()(inputs["input_ids"])
        outputs = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
    return input_embeddings.detach().float().cpu().flatten(), outputs.hidden_states[-1].detach().float().cpu().flatten()


def central_width(values: torch.Tensor) -> float:
    quantiles = torch.quantile(values, torch.tensor([0.01, 0.99]))
    return (quantiles[1] - quantiles[0]).item()


def scale_candidates(input_values: torch.Tensor, hidden_values: torch.Tensor, paper_scale: float) -> dict[str, float]:
    std_scale = input_values.std(unbiased=False).item() / hidden_values.std(unbiased=False).item()
    rms_scale = input_values.square().mean().sqrt().item() / hidden_values.square().mean().sqrt().item()
    width_scale = central_width(input_values) / central_width(hidden_values)
    candidates = {
        "paper": paper_scale,
        "calibration_std": std_scale,
        "calibration_rms": rms_scale,
        "calibration_width": width_scale,
    }
    for multiplier in (0.85, 0.925, 1.075, 1.15):
        candidates[f"std_x_{multiplier:g}"] = std_scale * multiplier
    return candidates


def candidate_metrics(name: str, scale: float, prompt_index: int, input_values: torch.Tensor, hidden_values: torch.Tensor) -> dict:
    aligned = hidden_values * scale
    input_std = input_values.std(unbiased=False).item()
    aligned_std = aligned.std(unbiased=False).item()
    input_width = central_width(input_values)
    aligned_width = central_width(aligned)
    input_rms = input_values.square().mean().sqrt().item()
    aligned_rms = aligned.square().mean().sqrt().item()
    sorted_distance = (aligned.sort().values - input_values.sort().values).abs().mean().item()
    score = (
        abs(math.log(aligned_std / input_std))
        + abs(math.log(aligned_width / input_width))
        + 0.5 * abs(math.log(aligned_rms / input_rms))
        + 0.25 * sorted_distance / input_std
    )
    return {
        "candidate": name,
        "prompt_index": prompt_index,
        "scale": scale,
        "effective_beta": 1.0 / scale,
        "input_std": input_std,
        "aligned_std": aligned_std,
        "std_ratio": aligned_std / input_std,
        "input_middle_98_width": input_width,
        "aligned_middle_98_width": aligned_width,
        "width_ratio": aligned_width / input_width,
        "rms_ratio": aligned_rms / input_rms,
        "sorted_distribution_distance": sorted_distance,
        "score": score,
    }


def tune_alignment(model_id: str, backend: str, alignment_path: Path, output_dir: Path) -> None:
    print(f"[1/7] Loading base alignment: {alignment_path.resolve()}")
    artifact = torch.load(alignment_path, map_location="cpu", weights_only=True)
    base_alignment = artifact["alignment_matrix"].float()
    paper_scale = 1.0 / float(artifact["beta"])

    print(f"[2/7] Loading local model: {model_id}")
    device = select_device(backend)
    dtype = torch.bfloat16 if backend == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()

    print(f"[3/7] Collecting calibration representations: {len(CALIBRATION_PROMPTS)} prompts")
    calibration_pairs = [representation_values(model, tokenizer, prompt, device) for prompt in CALIBRATION_PROMPTS]
    calibration_input = torch.cat([pair[0] for pair in calibration_pairs])
    calibration_hidden = torch.cat([pair[1] for pair in calibration_pairs])
    candidates = scale_candidates(calibration_input, calibration_hidden, paper_scale)
    for name, scale in candidates.items():
        print(f"    {name}: scale={scale:.8f}, effective_beta={1.0 / scale:.4f}")

    print(f"[4/7] Collecting validation representations: {len(VALIDATION_PROMPTS)} prompts")
    validation_pairs = [representation_values(model, tokenizer, prompt, device) for prompt in VALIDATION_PROMPTS]

    print("[5/7] Scoring scale candidates on held-out prompts")
    detail_rows = [
        candidate_metrics(name, scale, prompt_index, input_values, hidden_values)
        for name, scale in candidates.items()
        for prompt_index, (input_values, hidden_values) in enumerate(validation_pairs, start=1)
    ]
    summary_rows = []
    for name, scale in candidates.items():
        rows = [row for row in detail_rows if row["candidate"] == name]
        summary_rows.append({
            "candidate": name,
            "scale": scale,
            "effective_beta": 1.0 / scale,
            "mean_score": sum(row["score"] for row in rows) / len(rows),
            "mean_std_ratio": sum(row["std_ratio"] for row in rows) / len(rows),
            "mean_width_ratio": sum(row["width_ratio"] for row in rows) / len(rows),
            "mean_rms_ratio": sum(row["rms_ratio"] for row in rows) / len(rows),
            "mean_distribution_distance": sum(row["sorted_distribution_distance"] for row in rows) / len(rows),
        })
    summary_rows.sort(key=lambda row: row["mean_score"])
    best = summary_rows[0]

    print(f"[6/7] Selected candidate: {best['candidate']} (score={best['mean_score']:.6f})")
    tuned_alignment = base_alignment * (best["scale"] / paper_scale)
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = output_dir / "tuned_alignment_matrix.pt"
    torch.save({
        **artifact,
        "alignment_matrix": tuned_alignment,
        "base_beta": artifact["beta"],
        "effective_beta": best["effective_beta"],
        "scale": best["scale"],
        "selection_method": best["candidate"],
        "calibration_prompts": CALIBRATION_PROMPTS,
        "validation_prompts": VALIDATION_PROMPTS,
    }, matrix_path)
    write_csv(output_dir / "candidate_summary.csv", summary_rows)
    write_csv(output_dir / "validation_details.csv", detail_rows)
    notes = f"""# Alignment tuning notes

## Selected result

- Candidate: `{best['candidate']}`
- Scale: `{best['scale']:.10f}`
- Effective beta: `{best['effective_beta']:.6f}`
- Validation score: `{best['mean_score']:.8f}`

## Explanation

Model: `{model_id}`. Tied input/output embeddings: `{bool(model.config.tie_word_embeddings)}`. When these weights are tied, the paper alignment can be approximately a scalar identity matrix. This experiment tunes only the global scale while preserving every hidden-state direction. Calibration prompts generate candidate scales; separate validation prompts choose among them. The selected value is not fitted directly on the final latent-reasoning test.

The score penalizes deviations from the input embedding's standard deviation, RMS, and middle-98% width. It also includes a smaller one-dimensional sorted-distribution distance term. This is a stability heuristic, not a replacement for the paper's multivariate Wasserstein bound or a proof of semantic preservation.
"""
    (output_dir / "EXPLANATION.md").write_text(notes, encoding="utf-8")

    print(f"[7/7] Tuned alignment saved: {matrix_path.resolve()}")
    print(f"Candidate summary: {(output_dir / 'candidate_summary.csv').resolve()}")
    print(f"Explanation: {(output_dir / 'EXPLANATION.md').resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--alignment", default="experiments/qwen3-8b/alignment-001/alignment_matrix.pt")
    parser.add_argument("--output", default="experiments/qwen3-8b/alignment-tuning-001")
    args = parser.parse_args()
    tune_alignment(args.model, args.backend, Path(args.alignment), Path(args.output))


if __name__ == "__main__":
    main()
