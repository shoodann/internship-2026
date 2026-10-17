"""Capture one CUDA forward pass and save hidden-state, KV-cache, and logit measurements as CSV files."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from latentmas_experiments.artifacts import write_csv
from latentmas_experiments.inspect_model import select_device


def stats(tensor: torch.Tensor) -> dict[str, float]:
    values = tensor.detach().float().cpu()
    return {
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "variance": values.var(unbiased=False).item(),
        "min": values.min().item(),
        "max": values.max().item(),
        "abs_mean": values.abs().mean().item(),
        "l2_norm": values.norm().item(),
    }


def tensor_rows(tensor: torch.Tensor, token_ids: list[int], token_texts: list[str]) -> list[dict]:
    values = tensor.detach().float().cpu().numpy()[0]
    rows = []
    for index, vector in enumerate(values):
        row = {
            "token_index": index,
            "token_id": token_ids[index],
            "token_text": token_texts[index],
        }
        row.update({f"dim_{i:04d}": float(value) for i, value in enumerate(vector)})
        rows.append(row)
    return rows


def architecture_rows(config) -> list[dict]:
    return [
        {"component": "Token embedding", "count": 1, "dimension": f"{config.vocab_size} x {config.hidden_size}"},
        {"component": "Decoder layer", "count": config.num_hidden_layers, "dimension": str(config.hidden_size)},
        {"component": "Query attention heads", "count": config.num_attention_heads, "dimension": str(config.head_dim)},
        {"component": "Key/value heads", "count": config.num_key_value_heads, "dimension": str(config.head_dim)},
        {"component": "MLP intermediate", "count": config.num_hidden_layers, "dimension": str(config.intermediate_size)},
        {"component": "Final RMSNorm", "count": 1, "dimension": str(config.hidden_size)},
        {"component": "LM head", "count": 1, "dimension": f"{config.hidden_size} x {config.vocab_size}"},
    ]


def distribution_rows(input_embeddings: torch.Tensor, output_hidden: torch.Tensor, bins: int = 80) -> list[dict]:
    input_values = input_embeddings.detach().float().cpu().numpy().ravel()
    output_values = output_hidden.detach().float().cpu().numpy().ravel()
    low = float(min(input_values.min(), output_values.min()))
    high = float(max(input_values.max(), output_values.max()))
    edges = np.linspace(low, high, bins + 1)
    input_counts, _ = np.histogram(input_values, bins=edges)
    output_counts, _ = np.histogram(output_values, bins=edges)
    rows = []
    for index in range(bins):
        rows.append({
            "bin_left": float(edges[index]),
            "bin_right": float(edges[index + 1]),
            "bin_center": float((edges[index] + edges[index + 1]) / 2),
            "input_embedding_count": int(input_counts[index]),
            "output_hidden_count": int(output_counts[index]),
        })
    return rows


def run(model_id: str, prompt: str, backend: str, output_dir: Path) -> None:
    print(f"[1/5] Selecting backend: {backend}")
    device = select_device(backend)
    dtype = torch.bfloat16 if backend == "cuda" else torch.float32
    print(f"[2/5] Loading local model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()

    print("[3/5] Preparing prompt and running forward pass")
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    token_ids = inputs["input_ids"][0].tolist()
    token_texts = [tokenizer.decode([token_id]) for token_id in token_ids]
    inputs = inputs.to(device)

    with torch.no_grad():
        input_embeddings = model.get_input_embeddings()(inputs["input_ids"])
        outputs = model(
            **inputs,
            output_hidden_states=True,
            use_cache=True,
            return_dict=True,
        )

    print("[4/5] Computing statistics and writing CSV files")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "metadata.csv", [{
        "model": model_id,
        "backend": backend,
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "prompt": prompt,
        "sequence_length": len(token_ids),
        "hidden_size": model.config.hidden_size,
        "layers": model.config.num_hidden_layers,
        "attention_heads": model.config.num_attention_heads,
        "kv_heads": model.config.num_key_value_heads,
        "vocab_size": model.config.vocab_size,
    }])
    write_csv(output_dir / "architecture.csv", architecture_rows(model.config))
    write_csv(output_dir / "input_embeddings.csv", tensor_rows(input_embeddings, token_ids, token_texts))
    write_csv(output_dir / "last_hidden_states.csv", tensor_rows(outputs.hidden_states[-1], token_ids, token_texts))

    layer_rows = []
    for index, hidden_state in enumerate(outputs.hidden_states):
        layer_rows.append({"layer": index, "kind": "embedding" if index == 0 else "decoder", **stats(hidden_state)})
    write_csv(output_dir / "hidden_state_statistics.csv", layer_rows)

    token_rows = []
    for name, tensor in (("input_embedding", input_embeddings), ("last_hidden_state", outputs.hidden_states[-1])):
        for index in range(tensor.shape[1]):
            token_rows.append({
                "representation": name,
                "token_index": index,
                "token_id": token_ids[index],
                "token_text": token_texts[index],
                **stats(tensor[:, index, :]),
            })
    write_csv(output_dir / "token_statistics.csv", token_rows)

    distribution_summary = [
        {"representation": "input_embedding", **stats(input_embeddings)},
        {"representation": "last_hidden_state", **stats(outputs.hidden_states[-1])},
    ]
    write_csv(output_dir / "distribution_summary.csv", distribution_summary)
    histogram_rows = distribution_rows(input_embeddings, outputs.hidden_states[-1])
    write_csv(output_dir / "distribution_histogram.csv", histogram_rows)

    cache_rows = []
    sample_rows = []
    for layer_index, layer in enumerate(outputs.past_key_values.layers):
        for kind, tensor in (("key", layer.keys), ("value", layer.values)):
            cache_rows.append({
                "layer": layer_index,
                "kind": kind,
                "batch": tensor.shape[0],
                "kv_heads": tensor.shape[1],
                "sequence_length": tensor.shape[2],
                "head_dim": tensor.shape[3],
                **stats(tensor),
            })
            vector = tensor[0, 0, -1, :16].detach().float().cpu().tolist()
            for dimension, value in enumerate(vector):
                sample_rows.append({
                    "layer": layer_index,
                    "kind": kind,
                    "kv_head": 0,
                    "token_index": tensor.shape[2] - 1,
                    "head_dimension": dimension,
                    "value": value,
                })
    write_csv(output_dir / "kv_cache_statistics.csv", cache_rows)
    write_csv(output_dir / "kv_cache_sample.csv", sample_rows)

    top_values, top_indices = torch.topk(outputs.logits[0, -1].float().cpu(), 20)
    logit_rows = []
    for rank, (value, token_id) in enumerate(zip(top_values.tolist(), top_indices.tolist()), start=1):
        logit_rows.append({"rank": rank, "token_id": token_id, "token_text": tokenizer.decode([token_id]), "logit": value})
    write_csv(output_dir / "next_token_top20.csv", logit_rows)
    print(f"[5/5] Results saved: {output_dir.resolve()}")
    print(f"Files in output directory: {len(list(output_dir.iterdir()))}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--prompt", default="What is 17 multiplied by 23?")
    parser.add_argument("--output", default="experiments/qwen3-8b/forward-pass-001")
    args = parser.parse_args()
    run(args.model, args.prompt, args.backend, Path(args.output))


if __name__ == "__main__":
    main()
