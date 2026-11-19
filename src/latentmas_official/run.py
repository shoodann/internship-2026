"""Run the pinned official LatentMAS methods on deterministic benchmark subsets. Results are appended after every item so interrupted experiments can resume without losing completed generations."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from . import UPSTREAM_COMMIT
from .benchmarks import BENCHMARKS, REVISIONS, BenchmarkItem, load_benchmark, score_prediction
from .upstream import load_official_modules


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--method", choices=("baseline", "text_mas", "latent_mas"), required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--latent-steps", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--prompt", choices=("sequential", "hierarchical"), default="sequential")
    parser.add_argument("--latent-space-realign", action="store_true")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=Path("external/LatentMAS"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--manual-scoring", action="store_true")
    parser.add_argument("--capture-diagnostics", action="store_true")
    parser.add_argument("--selection-samples", type=int, default=None)
    parser.add_argument("--direct-latent-final", action="store_true")
    return parser.parse_args()


def _official_args(args: argparse.Namespace, prompt_family: str) -> SimpleNamespace:
    task = "arc_challenge" if prompt_family == "multiple_choice" else "gsm8k"
    return SimpleNamespace(
        method=args.method,
        model_name=args.model,
        task=task,
        prompt=args.prompt,
        device=args.device,
        device2=args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        generate_bs=1,
        text_mas_context_length=-1,
        think=args.think,
        latent_space_realign=args.latent_space_realign,
        use_vllm=False,
        enable_prefix_caching=False,
        use_second_HF_model=False,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9,
    )


def _build_method(args: argparse.Namespace, item: BenchmarkItem, modules):
    models, baseline, text_mas, latent_mas, _ = modules
    official_args = _official_args(args, item.prompt_family)
    model = models.ModelWrapper(args.model, args.device, use_vllm=False, args=official_args)
    if args.direct_latent_final:
        if args.method != "latent_mas" or args.prompt != "sequential" or args.think:
            raise ValueError("Direct latent final requires sequential latent_mas and --think disabled")
        from .final_answer import install_direct_final

        install_direct_final(model)
    common = dict(temperature=args.temperature, top_p=args.top_p, generate_bs=1, args=official_args)
    if args.method == "baseline":
        return model, baseline.BaselineMethod(model, max_new_tokens=args.max_new_tokens, **common)
    if args.method == "text_mas":
        return model, text_mas.TextMASMethod(model, max_new_tokens_each=args.max_new_tokens, **common)
    return model, latent_mas.LatentMASMethod(
        model,
        latent_steps=args.latent_steps,
        judger_max_new_tokens=args.max_new_tokens,
        **common,
    )


def _read_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                completed.add(str(json.loads(line)["item_id"]))
    return completed


def _write_summary(jsonl_path: Path, csv_path: Path) -> None:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line]
    fields = (
        "item_id", "benchmark", "group", "method", "latent_steps", "correct",
        "prediction", "gold", "elapsed_sec", "output_tokens", "peak_gpu_mb",
        "prompt_tokens", "final_answer_tokens",
        "evaluation_status", "open_think", "question_to_first_final_token_sec",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)


def run(args: argparse.Namespace) -> None:
    if args.benchmark == "math500" and not args.manual_scoring:
        from .scoring import preflight

        preflight()
    sample_count = min(args.samples, 5) if args.smoke else args.samples
    print(f"[1/5] Loading {sample_count} deterministic {args.benchmark} samples")
    items = load_benchmark(args.benchmark, args.selection_samples or sample_count, args.seed)[:sample_count]
    prompt_families = {item.prompt_family for item in items}
    if len(prompt_families) != 1:
        raise RuntimeError("A run must use one official prompt family")
    print(f"[2/5] Loading pinned official LatentMAS from {args.upstream}")
    modules = load_official_modules(args.upstream.resolve())
    modules[-1].set_seed(args.seed)
    model, method = _build_method(args, items[0], modules)
    diagnostics = None
    if args.capture_diagnostics:
        from .diagnostics import Diagnostics

        diagnostics = Diagnostics(model, args.output / "activations")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "upstream_commit": UPSTREAM_COMMIT,
        "dataset_revision": REVISIONS[args.benchmark],
        "benchmark": args.benchmark,
        "method": args.method,
        "model": args.model,
        "samples": sample_count,
        "seed": args.seed,
        "latent_steps": args.latent_steps if args.method == "latent_mas" else None,
        "latent_space_realign": args.latent_space_realign,
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "manual_scoring": args.manual_scoring,
        "capture_diagnostics": args.capture_diagnostics,
        "think": args.think,
        "selection_samples": args.selection_samples,
        "item_ids": [item.item_id for item in items],
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "measurement_version": 1,
        "direct_latent_final": args.direct_latent_final,
    }
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError("Existing output has different settings; use a new output directory")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    jsonl_path = args.output / "results.jsonl"
    completed = _read_completed(jsonl_path)
    print(f"[3/5] Resume state: {len(completed)} completed, {len(items) - len(completed)} remaining")
    print(f"[4/5] Running official {args.method} on {args.device}")
    with jsonl_path.open("a", encoding="utf-8") as handle:
        for index, item in enumerate(items, start=1):
            if item.item_id in completed:
                continue
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            if diagnostics:
                diagnostics.reset()
            official_result = method.run_batch([item.official_item()])[0]
            elapsed = time.perf_counter() - started
            raw = str(official_result.get("raw_prediction", ""))
            scoring_error = None
            try:
                correct, prediction = (None, "") if args.manual_scoring else score_prediction(item, raw)
            except Exception as exc:
                correct, prediction = None, ""
                scoring_error = f"{type(exc).__name__}: {exc}"
                print(f"    Scoring error; raw answer preserved: {scoring_error}", flush=True)
            output_tokens = sum(
                len(model.tokenizer.encode(str(agent.get("output", "")), add_special_tokens=False))
                for agent in official_result.get("agents", [])
            )
            prompt_tokens = sum(
                len(agent.get("input_ids", "").split()) if isinstance(agent.get("input_ids"), str) else len(agent.get("input_ids", [])) for agent in official_result.get("agents", [])
            )
            final_answer_tokens = len(model.tokenizer.encode(raw, add_special_tokens=False))
            peak_gpu_mb = (
                torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
            )
            record = {
                "item_id": item.item_id,
                "benchmark": item.benchmark,
                "group": item.group,
                "method": args.method,
                "model": args.model,
                "latent_steps": args.latent_steps if args.method == "latent_mas" else None,
                "latent_space_realign": args.latent_space_realign,
                "correct": correct,
                "scoring_error": scoring_error,
                "evaluation_status": "pending_manual" if args.manual_scoring else ("scoring_error" if scoring_error else "automatic"),
                "activation_file": diagnostics.save(index) if diagnostics else None,
                "generation_calls": diagnostics.generations if diagnostics else [],
                "question_to_first_final_token_sec": diagnostics.generations[-1]["question_to_first_token_sec"] if diagnostics and diagnostics.generations else None,
                "open_think": "<think>" in raw and "</think>" not in raw,
                "prediction": prediction,
                "gold": item.gold,
                "question": item.question,
                "solution": item.solution,
                "raw_prediction": raw,
                "elapsed_sec": round(elapsed, 4),
                "output_tokens": output_tokens,
                "prompt_tokens": prompt_tokens,
                "final_answer_tokens": final_answer_tokens,
                "peak_gpu_mb": round(peak_gpu_mb, 2),
                "agents": official_result.get("agents", []),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"    {index}/{len(items)} {item.item_id}: correct={correct}, {elapsed:.1f}s")
    _write_summary(jsonl_path, args.output / "summary.csv")
    if diagnostics and args.method == "latent_mas":
        from .plot_alignment import plot

        plot(args.output / "activations")
    print(f"[5/5] Results saved to {args.output.resolve()}")


def main() -> None:
    run(_arguments())


if __name__ == "__main__":
    main()

