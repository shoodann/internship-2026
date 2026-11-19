"""Run direct, text, and repository-style latent reasoning controls.

The latent path applies a model-specific alignment matrix, normalizes every
latent vector to the embedding norm, appends it through KV cache, and lets a
separate judger decode the final answer. CSV files preserve all diagnostics.
"""

import argparse
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from latentmas_experiments.artifacts import write_csv
from latentmas_experiments.inspect_model import select_device
from latentmas_experiments.latent_diagnostics import cosine_similarity, logit_diagnostics
from latentmas_experiments.reasoning_tasks import TASKS


DIRECT_PROMPT = "Solve internally. Return only FINAL: followed by the numeric answer, for example FINAL: 123."
EXPERT_PROMPT = (
    "Analyze the mathematical problem as an expert. Identify the quantities, constraints, "
    "and operations needed. Your latent state will be passed to a final judger."
)
JUDGER_PROMPT = (
    "Act as the final judger. Use the question and the preceding latent expert information. "
    "Return only FINAL: followed by the numeric answer, for example FINAL: 123."
)
TEXT_PROMPT = (
    "Solve step by step using as much visible reasoning as needed. Reconsider or verify if useful. "
    "End with FINAL: followed by the numeric answer."
)


def chat_inputs(tokenizer, question: str, system_prompt: str, device: torch.device) -> dict[str, torch.Tensor]:
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(device)


def past_length(cache) -> int:
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    return int(cache[0][0].shape[-2])


def has_final(tokenizer, ids: list[int]) -> bool:
    text = tokenizer.decode(ids, skip_special_tokens=True)
    return re.search(r"\bfinal\s*:\s*[-+]?\d+(?:\.\d+)?(?:/\d+)?", text, re.IGNORECASE) is not None


def greedy_decode(model, tokenizer, inputs, limit: int, label: str, cache=None) -> list[int]:
    ids = inputs["input_ids"]
    mask = inputs["attention_mask"]
    cache_position = None
    if cache is not None:
        prefix = past_length(cache)
        mask = torch.cat([torch.ones((mask.shape[0], prefix), dtype=mask.dtype, device=mask.device), mask], dim=1)
        cache_position = torch.arange(prefix, prefix + ids.shape[-1], device=ids.device)
    generated = []
    with torch.no_grad():
        outputs = model(
            input_ids=ids,
            attention_mask=mask,
            past_key_values=cache,
            cache_position=cache_position,
            use_cache=True,
            return_dict=True,
        )
        cache = outputs.past_key_values
        next_id = outputs.logits[:, -1].argmax(dim=-1)
        for _ in range(limit):
            token_id = next_id.item()
            generated.append(token_id)
            if len(generated) % 16 == 0:
                print(f"        {label}: {len(generated)}/{limit} tokens")
            if token_id == tokenizer.eos_token_id or has_final(tokenizer, generated):
                break
            mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=mask.device)], dim=1)
            outputs = model(
                input_ids=next_id[:, None],
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = outputs.past_key_values
            next_id = outputs.logits[:, -1].argmax(dim=-1)
    return generated


def load_alignment(path: Path, model, device: torch.device):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    matrix = artifact["alignment_matrix"].float()
    hidden_size = model.get_input_embeddings().weight.shape[1]
    if tuple(matrix.shape) != (hidden_size, hidden_size):
        raise ValueError(
            f"Alignment shape {tuple(matrix.shape)} does not match hidden size {hidden_size}. "
            "Use a matrix computed from this exact model."
        )
    artifact_model = artifact.get("model_id")
    if artifact_model and artifact_model != model.config._name_or_path:
        raise ValueError(f"Alignment belongs to {artifact_model}, loaded model is {model.config._name_or_path}")
    target_norm = model.get_input_embeddings().weight.detach().float().norm(dim=1).mean().to(device)
    return artifact, matrix.to(device), target_norm


def align_hidden(hidden: torch.Tensor, matrix: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
    aligned = hidden.float() @ matrix
    return aligned * (target_norm / aligned.norm(dim=-1, keepdim=True).clamp_min(1e-6))


def build_latent_cache(model, tokenizer, task_id, expert_inputs, matrix, target_norm, steps):
    rows, token_rows = [], []
    previous = None
    with torch.no_grad():
        outputs = model(
            **expert_inputs,
            output_hidden_states=True,
            use_cache=True,
            return_dict=True,
        )
        cache = outputs.past_key_values
        hidden = outputs.hidden_states[-1][:, -1, :]
        for step in range(1, steps + 1):
            hidden_cpu = hidden.float().cpu()
            aligned = align_hidden(hidden, matrix, target_norm)
            aligned_cpu = aligned.cpu()
            summary, tokens = logit_diagnostics(outputs.logits[:, -1], tokenizer, task_id, step)
            rows.append({
                "latent_step": step,
                "cache_tokens_before_append": past_length(cache),
                "hidden_std": hidden_cpu.std(unbiased=False).item(),
                "hidden_l2_norm": hidden_cpu.norm().item(),
                "aligned_std": aligned_cpu.std(unbiased=False).item(),
                "aligned_l2_norm": aligned_cpu.norm().item(),
                "target_l2_norm": target_norm.item(),
                "hidden_cosine_to_previous": cosine_similarity(hidden_cpu, previous),
                **summary,
            })
            token_rows.extend(tokens)
            previous = hidden_cpu
            latent = aligned.to(model.get_input_embeddings().weight.dtype).unsqueeze(1)
            mask = torch.ones((latent.shape[0], past_length(cache) + 1), dtype=torch.long, device=latent.device)
            outputs = model(
                inputs_embeds=latent,
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            cache = outputs.past_key_values
            hidden = outputs.hidden_states[-1][:, -1, :]
            print(
                f"        latent: {step}/{steps}, cache={past_length(cache)}, "
                f"top={summary['top_token_text']!r}, entropy={summary['logit_entropy']:.3f}"
            )
    return cache, rows, token_rows


def normalize(text: str) -> str:
    return re.sub(r"[\s,$%]", "", text.lower())


def is_correct(text: str, expected: str) -> bool:
    final = re.search(r"final(?:\s+answer)?\s*:(.*)$", text, re.IGNORECASE | re.DOTALL)
    if final is None:
        return False
    return re.search(rf"(?<![\d.]){re.escape(normalize(expected))}(?![\d.])", normalize(final.group(1))) is not None


def contains_answer(text: str, expected: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(normalize(expected))}(?![\d.])", normalize(text)) is not None


def run(args) -> None:
    print(f"[1/7] Loading local model: {args.model}")
    device = select_device(args.backend)
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.model_dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()

    print(f"[2/7] Loading model-specific alignment: {args.alignment.resolve()}")
    artifact, matrix, target_norm = load_alignment(args.alignment, model, device)
    print(f"        matrix={tuple(matrix.shape)}, target norm={target_norm.item():.6f}")

    task_map = {task["id"]: task for task in TASKS}
    missing = [task_id for task_id in args.task_ids if task_id not in task_map]
    if missing:
        raise ValueError(f"Unknown task ids: {', '.join(missing)}")
    tasks = [task_map[task_id] for task_id in args.task_ids]
    generations, steps, top_tokens = [], [], []

    print(f"[3/7] Running {len(tasks)} tasks in three controlled conditions")
    for index, task in enumerate(tasks, start=1):
        print(f"    Task {index}/{len(tasks)}: {task['id']}")
        started = time.perf_counter()
        direct_ids = greedy_decode(
            model, tokenizer, chat_inputs(tokenizer, task["prompt"], DIRECT_PROMPT, device),
            args.max_answer_tokens, "direct",
        )
        direct_seconds = time.perf_counter() - started
        direct_text = tokenizer.decode(direct_ids, skip_special_tokens=True).strip()
        print(f"        direct result: {direct_text}")

        started = time.perf_counter()
        expert_inputs = chat_inputs(tokenizer, task["prompt"], EXPERT_PROMPT, device)
        cache, latent_rows, token_rows = build_latent_cache(
            model, tokenizer, task["id"], expert_inputs, matrix, target_norm, args.latent_steps,
        )
        judger_inputs = chat_inputs(tokenizer, task["prompt"], JUDGER_PROMPT, device)
        latent_ids = greedy_decode(
            model, tokenizer, judger_inputs, args.max_answer_tokens, "latent judger", cache,
        )
        latent_seconds = time.perf_counter() - started
        latent_text = tokenizer.decode(latent_ids, skip_special_tokens=True).strip()
        print(f"        latent judger result: {latent_text}")

        started = time.perf_counter()
        text_ids = greedy_decode(
            model, tokenizer, chat_inputs(tokenizer, task["prompt"], TEXT_PROMPT, device),
            args.max_text_reasoning_tokens, "text reasoning",
        )
        text_seconds = time.perf_counter() - started
        text_text = tokenizer.decode(text_ids, skip_special_tokens=True).strip()
        print(f"        text result: {text_text}")

        for condition, text, ids, seconds in (
            ("direct", direct_text, direct_ids, direct_seconds),
            (f"latent_{args.latent_steps}_steps_judger", latent_text, latent_ids, latent_seconds),
            ("text_reasoning", text_text, text_ids, text_seconds),
        ):
            generations.append({
                "task_id": task["id"],
                "condition": condition,
                "expected_answer": task["answer"],
                "correct": is_correct(text, task["answer"]),
                "answer_present_anywhere": contains_answer(text, task["answer"]),
                "format_compliant": "final:" in text.lower(),
                "generated_tokens": len(ids),
                "elapsed_seconds": seconds,
                "text": text,
            })
        steps.extend({"task_id": task["id"], **row} for row in latent_rows)
        top_tokens.extend(token_rows)

    print("[4/7] Computing accuracy")
    conditions = list(dict.fromkeys(row["condition"] for row in generations))
    summary = []
    for condition in conditions:
        rows = [row for row in generations if row["condition"] == condition]
        correct = sum(bool(row["correct"]) for row in rows)
        summary.append({"condition": condition, "correct": correct, "total": len(rows), "accuracy": correct / len(rows)})

    print("[5/7] Writing CSV artifacts")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "generation_details.csv", generations)
    write_csv(args.output / "accuracy_summary.csv", summary)
    write_csv(args.output / "latent_step_statistics.csv", steps)
    write_csv(args.output / "latent_top_tokens.csv", top_tokens)
    write_csv(args.output / "run_metadata.csv", [{
        "model": args.model,
        "backend": args.backend,
        "model_dtype": args.model_dtype,
        "method": "model_alignment_per_step_norm_incremental_kv_judger",
        "alignment": str(args.alignment.resolve()),
        "alignment_beta": artifact.get("beta", ""),
        "target_embedding_norm": target_norm.item(),
        "latent_steps": args.latent_steps,
        "task_ids": ",".join(args.task_ids),
        "max_answer_tokens": args.max_answer_tokens,
        "max_text_reasoning_tokens": args.max_text_reasoning_tokens,
        "thinking_enabled": False,
        "expert_system_prompt": EXPERT_PROMPT,
        "judger_system_prompt": JUDGER_PROMPT,
    }])

    print("[6/7] Releasing model references")
    del model
    print(f"[7/7] Results saved: {args.output.resolve()}")
    for row in summary:
        print(f"    {row['condition']}: {row['correct']}/{row['total']} correct")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--model-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--alignment", type=Path, default=Path("experiments/qwen3-8b/alignment-001/alignment_matrix.pt"))
    parser.add_argument("--latent-steps", type=int, default=10)
    parser.add_argument("--max-answer-tokens", type=int, default=48)
    parser.add_argument("--max-text-reasoning-tokens", type=int, default=512)
    parser.add_argument("--task-ids", nargs="+", default=["workshop-001"])
    parser.add_argument("--output", type=Path, default=Path("experiments/qwen3-8b/latent-reasoning-001"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
