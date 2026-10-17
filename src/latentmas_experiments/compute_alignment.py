"""Compute a model-specific ridge alignment matrix and save its diagnostics.

The paper formula estimates beta with a forward pass. The official-repository
formula omits beta because its runtime normalizes each latent vector separately.
The CUDA path uses Blackwell-friendly BF16 model weights while solving the
ridge system in FP32 for numerical stability.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from latentmas_experiments.artifacts import write_csv
from latentmas_experiments.inspect_model import select_device


def calibration_beta(model, tokenizer, prompt: str, device: torch.device) -> float:
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    hidden_norm = outputs.hidden_states[-1][0, -1].float().norm().item()
    input_weights = model.get_input_embeddings().weight.detach()
    mean_input_norm = input_weights.float().norm(dim=1).mean().item()
    return hidden_norm / mean_input_norm


def accumulate_normal_equation(
    output_weights: torch.Tensor,
    input_weights: torch.Tensor,
    chunk_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden_size = output_weights.shape[1]
    gram = torch.zeros((hidden_size, hidden_size), dtype=torch.float32, device=device)
    cross = torch.zeros_like(gram)
    vocabulary_size = output_weights.shape[0]
    chunk_count = (vocabulary_size + chunk_size - 1) // chunk_size

    for chunk_index, start in enumerate(range(0, vocabulary_size, chunk_size), start=1):
        stop = min(start + chunk_size, vocabulary_size)
        output_chunk = output_weights[start:stop].to(device=device, dtype=torch.float32)
        input_chunk = input_weights[start:stop].to(device=device, dtype=torch.float32)
        gram.add_(output_chunk.T @ output_chunk)
        cross.add_(output_chunk.T @ input_chunk)
        if chunk_index == 1 or chunk_index % 10 == 0 or chunk_index == chunk_count:
            print(f"    Vocabulary chunks: {chunk_index}/{chunk_count}")

    return gram.cpu(), cross.cpu()


def alignment_residuals(
    output_weights: torch.Tensor,
    input_weights: torch.Tensor,
    alignment: torch.Tensor,
    beta: float,
    chunk_size: int,
    device: torch.device,
) -> tuple[float, float]:
    aligned_squared = 0.0
    identity_squared = 0.0
    alignment_device = alignment.to(device)
    vocabulary_size = output_weights.shape[0]

    for start in range(0, vocabulary_size, chunk_size):
        stop = min(start + chunk_size, vocabulary_size)
        output_chunk = output_weights[start:stop].to(device=device, dtype=torch.float32)
        input_chunk = input_weights[start:stop].to(device=device, dtype=torch.float32)
        aligned_squared += (beta * (output_chunk @ alignment_device) - input_chunk).square().sum().item()
        identity_squared += (beta * output_chunk - input_chunk).square().sum().item()

    return aligned_squared**0.5, identity_squared**0.5


def compute_alignment(
    model_id: str,
    prompt: str,
    backend: str,
    formula: str,
    model_dtype: str,
    ridge_lambda: float,
    chunk_size: int,
    output_dir: Path,
) -> None:
    if ridge_lambda <= 0:
        raise ValueError("--ridge-lambda must be greater than zero")
    if chunk_size <= 0:
        raise ValueError("--chunk-size must be greater than zero")

    print(f"[1/7] Selecting backend: {backend}")
    device = select_device(backend)
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[model_dtype]

    print(f"[2/7] Loading local model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()

    if formula == "paper":
        print("[3/7] Estimating beta from the calibration prompt")
        beta = calibration_beta(model, tokenizer, prompt, device)
        print(f"    beta={beta:.8f}")
    else:
        print("[3/7] Using the official-repository formula without explicit beta")
        beta = 1.0

    input_weights = model.get_input_embeddings().weight.detach()
    output_weights = model.get_output_embeddings().weight.detach()
    if input_weights.shape != output_weights.shape:
        raise ValueError(
            f"Input/output embedding shapes differ: {tuple(input_weights.shape)} vs {tuple(output_weights.shape)}"
        )

    print("[4/7] Accumulating W_out^T W_out and W_out^T W_in")
    gram, cross = accumulate_normal_equation(
        output_weights,
        input_weights,
        chunk_size,
        device,
    )

    print("[5/7] Solving the ridge system on CPU")
    identity = torch.eye(gram.shape[0], dtype=gram.dtype)
    regularized_gram = gram + ridge_lambda * identity
    alignment = torch.linalg.solve(regularized_gram, cross) / beta

    print("[6/7] Measuring alignment residuals")
    aligned_residual, identity_residual = alignment_residuals(
        output_weights,
        input_weights,
        alignment,
        beta,
        chunk_size,
        device,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = output_dir / "alignment_matrix.pt"
    summary_path = output_dir / "alignment_summary.csv"
    torch.save(
        {
            "alignment_matrix": alignment,
            "beta": beta,
            "formula": formula,
            "model_dtype": model_dtype,
            "ridge_lambda": ridge_lambda,
            "model_id": model_id,
            "prompt": prompt,
        },
        matrix_path,
    )
    write_csv(summary_path, [{
        "model": model_id,
        "backend": backend,
        "hidden_size": alignment.shape[0],
        "vocabulary_size": input_weights.shape[0],
        "tied_word_embeddings": bool(model.config.tie_word_embeddings),
        "beta": beta,
        "formula": formula,
        "model_dtype": model_dtype,
        "ridge_lambda": ridge_lambda,
        "aligned_frobenius_residual": aligned_residual,
        "identity_frobenius_residual": identity_residual,
        "relative_residual": aligned_residual / identity_residual if identity_residual > 0 else float("inf"),
        "alignment_mean": alignment.mean().item(),
        "alignment_std": alignment.std(unbiased=False).item(),
        "alignment_frobenius_norm": alignment.norm().item(),
    }])

    print(f"[7/7] Alignment matrix saved: {matrix_path.resolve()}")
    print(f"Diagnostics saved: {summary_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--prompt", default="What is 17 multiplied by 23?")
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--formula", choices=("paper", "official"), default="paper")
    parser.add_argument("--model-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--ridge-lambda", type=float, default=1e-4)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--output", default="experiments/qwen3-8b/alignment-001")
    args = parser.parse_args()
    compute_alignment(
        model_id=args.model,
        prompt=args.prompt,
        backend=args.backend,
        formula=args.formula,
        model_dtype=args.model_dtype,
        ridge_lambda=args.ridge_lambda,
        chunk_size=args.chunk_size,
        output_dir=Path(args.output),
    )


if __name__ == "__main__":
    main()
