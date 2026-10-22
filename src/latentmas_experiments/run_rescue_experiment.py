"""Run a timed CUDA experiment close to the official LatentMAS flow.

The runner compares direct and visible-text controls with a three-expert latent
KV-cache chain. It checkpoints raw answers, token accounting, wall-clock timing,
and latent diagnostics so interrupted and negative runs remain inspectable.
"""

import argparse
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(errors="replace")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from latentmas_experiments.artifacts import write_csv
from latentmas_experiments.inspect_model import select_device
from latentmas_experiments.latent_diagnostics import cosine_similarity, logit_diagnostics
from latentmas_experiments.reasoning_tasks import HARD_TASK_IDS, TASKS
from latentmas_experiments.run_latent_reasoning import align_hidden, load_alignment, past_length


EXPERTS = [
    ("analyst", "Analyze the quantities and derive the equation needed to solve the problem."),
    ("verifier", "Independently verify the mathematical setup and detect likely mistakes."),
    ("critic", "Critique the preceding latent work and preserve only the correct solution information."),
]
DIRECT_PROMPT = "Answer the question directly and concisely. Do not provide a detailed derivation unless necessary."
TEXT_PROMPT = "Solve the mathematical question visibly and verify the calculation."
JUDGER_PROMPT = "Use the preceding experts' latent information and answer the mathematical question as well as you can."
DEFAULT_STEP_SWEEP = [0, 1, 5, 10]


def render_inputs(tokenizer, question: str, system_prompt: str, device, suffix: str = ""):
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    ) + suffix
    return tokenizer(text, add_special_tokens=False, return_tensors="pt").to(device)


def prepare_cached_forward(inputs, cache):
    mask = inputs["attention_mask"]
    cache_position = None
    if cache is not None:
        prefix = past_length(cache)
        prefix_mask = torch.ones((mask.shape[0], prefix), dtype=mask.dtype, device=mask.device)
        mask = torch.cat([prefix_mask, mask], dim=1)
        cache_position = torch.arange(prefix, prefix + inputs["input_ids"].shape[-1], device=mask.device)
    return mask, cache_position


def sample_token(logits: torch.Tensor, temperature: float, top_p: float, generator: torch.Generator) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    values = logits.detach().float().cpu() / temperature
    probabilities = torch.softmax(values, dim=-1)
    sorted_probabilities, sorted_indices = torch.sort(probabilities, descending=True)
    cumulative = torch.cumsum(sorted_probabilities, dim=-1)
    remove = cumulative - sorted_probabilities >= top_p
    sorted_probabilities[remove] = 0
    sorted_probabilities /= sorted_probabilities.sum()
    sampled_rank = torch.multinomial(sorted_probabilities, 1, generator=generator).item()
    return int(sorted_indices[sampled_rank].item())


def sample_decode(model, tokenizer, inputs, cache, limit, seed, temperature, top_p, label):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    mask, cache_position = prepare_cached_forward(inputs, cache)
    generated = []
    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=mask,
            past_key_values=cache,
            cache_position=cache_position,
            use_cache=True,
            return_dict=True,
        )
        cache = outputs.past_key_values
        for _ in range(limit):
            token_id = sample_token(outputs.logits[0, -1], temperature, top_p, generator)
            generated.append(token_id)
            if len(generated) % 32 == 0:
                print(f"        {label}: {len(generated)}/{limit} tokens")
            if token_id == tokenizer.eos_token_id:
                break
            next_id = torch.tensor([[token_id]], dtype=torch.long, device=mask.device)
            mask = torch.cat([mask, torch.ones((1, 1), dtype=mask.dtype, device=mask.device)], dim=1)
            outputs = model(
                input_ids=next_id,
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = outputs.past_key_values
    return generated


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def start_timer(device):
    synchronize(device)
    return time.perf_counter()


def stop_timer(started, device):
    synchronize(device)
    return time.perf_counter() - started


def expert_round(model, tokenizer, task_id, question, role, instruction, incoming_cache, matrix, target_norm, latent_steps):
    inputs = render_inputs(tokenizer, question, instruction, matrix.device)
    mask, cache_position = prepare_cached_forward(inputs, incoming_cache)
    rows, token_rows = [], []
    previous = None
    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=mask,
            past_key_values=incoming_cache,
            cache_position=cache_position,
            output_hidden_states=True,
            use_cache=True,
            return_dict=True,
        )
        cache = outputs.past_key_values
        hidden = outputs.hidden_states[-1][:, -1, :]
        for step in range(1, latent_steps + 1):
            hidden_cpu = hidden.float().cpu()
            aligned = align_hidden(hidden, matrix, target_norm)
            aligned_cpu = aligned.cpu()
            summary, tokens = logit_diagnostics(outputs.logits[:, -1], tokenizer, task_id, step)
            rows.append({
                "expert": role,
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
            token_rows.extend({"expert": role, **row} for row in tokens)
            previous = hidden_cpu
            latent = aligned.to(model.get_input_embeddings().weight.dtype).unsqueeze(1)
            latent_mask = torch.ones((1, past_length(cache) + 1), dtype=torch.long, device=latent.device)
            outputs = model(
                inputs_embeds=latent,
                attention_mask=latent_mask,
                past_key_values=cache,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            cache = outputs.past_key_values
            hidden = outputs.hidden_states[-1][:, -1, :]
    print(f"        {role}: {latent_steps} latent steps, cache={past_length(cache)}")
    return cache, rows, token_rows, int(inputs["input_ids"].numel())


def normalize(text: str) -> str:
    return re.sub(r"[\s,$%]", "", text.lower())


def answer_mentioned(text: str, expected: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(normalize(expected))}(?![\d.])", normalize(text)) is not None


def result_row(task, condition, seed, ids, text, seconds, prompt_tokens, latent_tokens=0):
    generated_tokens = len(ids)
    accounted_tokens = prompt_tokens + latent_tokens + generated_tokens
    return {
        "task_id": task["id"],
        "condition": condition,
        "seed": seed,
        "expected_answer": task["answer"],
        "answer_mentioned": answer_mentioned(text, task["answer"]),
        "manual_assessment": "",
        "prompt_tokens": prompt_tokens,
        "latent_tokens": latent_tokens,
        "generated_tokens": generated_tokens,
        "accounted_tokens": accounted_tokens,
        "elapsed_seconds": seconds,
        "output_tokens_per_second": generated_tokens / seconds if seconds else 0.0,
        "accounted_tokens_per_second": accounted_tokens / seconds if seconds else 0.0,
        "text": text,
    }


def checkpoint(output: Path, generations, diagnostics, top_tokens):
    output.mkdir(parents=True, exist_ok=True)
    if generations:
        write_csv(output / "generation_details.partial.csv", generations)
    if diagnostics:
        write_csv(output / "latent_step_statistics.partial.csv", diagnostics)
    if top_tokens:
        write_csv(output / "latent_top_tokens.partial.csv", top_tokens)


def run(args):
    if any(step < 0 for step in args.step_sweep):
        raise ValueError("Latent step counts must be zero or positive.")
    experiment_started_at = datetime.now(timezone.utc)
    experiment_started = time.perf_counter()
    print(f"[1/8] Loading model: {args.model}")
    device = select_device(args.backend)
    model_load_started = start_timer(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if args.backend == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()
    model_load_seconds = stop_timer(model_load_started, device)
    print(f"    Model loaded in {model_load_seconds:.2f} seconds")

    print(f"[2/8] Loading official alignment: {args.alignment.resolve()}")
    alignment_load_started = start_timer(device)
    artifact, matrix, target_norm = load_alignment(args.alignment, model, device)
    alignment_load_seconds = stop_timer(alignment_load_started, device)
    print(f"    Alignment loaded in {alignment_load_seconds:.2f} seconds")
    task_map = {task["id"]: task for task in TASKS}
    tasks = [task_map[task_id] for task_id in args.task_ids]
    generations, diagnostics, top_tokens = [], [], []
    phase_seconds = {"direct": 0.0, "text": 0.0, "latent": 0.0}

    print("[3/8] Running direct controls")
    if "direct" in args.phases:
        for task in tasks:
            print(f"    task={task['id']}")
            for seed in args.seeds:
                started = start_timer(device)
                inputs = render_inputs(tokenizer, task["prompt"], DIRECT_PROMPT, device)
                ids = sample_decode(model, tokenizer, inputs, None, args.max_answer_tokens, seed, args.temperature, args.top_p, f"direct {task['id']} seed {seed}")
                text = tokenizer.decode(ids, skip_special_tokens=True).strip()
                elapsed = stop_timer(started, device)
                phase_seconds["direct"] += elapsed
                generations.append(result_row(task, "direct", seed, ids, text, elapsed, int(inputs["input_ids"].numel())))
                checkpoint(args.output, generations, diagnostics, top_tokens)
                print(f"        finished in {elapsed:.2f}s, generated={len(ids)} tokens")
    else:
        print("    skipped")

    print("[4/8] Running visible text controls")
    if "text" in args.phases:
        for task in tasks:
            print(f"    task={task['id']}")
            for seed in args.seeds:
                started = start_timer(device)
                inputs = render_inputs(tokenizer, task["prompt"], TEXT_PROMPT, device)
                ids = sample_decode(model, tokenizer, inputs, None, args.max_text_tokens, seed, args.temperature, args.top_p, f"text {task['id']} seed {seed}")
                text = tokenizer.decode(ids, skip_special_tokens=True).strip()
                elapsed = stop_timer(started, device)
                phase_seconds["text"] += elapsed
                generations.append(result_row(task, "text_reasoning", seed, ids, text, elapsed, int(inputs["input_ids"].numel())))
                checkpoint(args.output, generations, diagnostics, top_tokens)
                print(f"        finished in {elapsed:.2f}s, generated={len(ids)} tokens")
    else:
        print("    skipped")

    print("[5/8] Running latent step sweep with three experts")
    for task in tasks if "latent" in args.phases else []:
        print(f"    task={task['id']}")
        for latent_steps in args.step_sweep:
            for seed in args.seeds:
                print(f"    latent_steps={latent_steps}, seed={seed}")
                started = start_timer(device)
                cache = None
                run_rows, run_tokens = [], []
                prompt_tokens = 0
                for role, instruction in EXPERTS:
                    cache, rows, tokens, expert_prompt_tokens = expert_round(
                        model, tokenizer, task["id"], task["prompt"], role, instruction,
                        cache, matrix, target_norm, latent_steps,
                    )
                    run_rows.extend(rows)
                    run_tokens.extend(tokens)
                    prompt_tokens += expert_prompt_tokens
                judger_inputs = render_inputs(tokenizer, task["prompt"], JUDGER_PROMPT, device)
                prompt_tokens += int(judger_inputs["input_ids"].numel())
                ids = sample_decode(
                    model, tokenizer, judger_inputs, cache, args.max_answer_tokens,
                    seed, args.temperature, args.top_p, f"judger {task['id']} steps {latent_steps} seed {seed}",
                )
                text = tokenizer.decode(ids, skip_special_tokens=True).strip()
                condition = f"latent_{latent_steps}_steps_3_experts"
                elapsed = stop_timer(started, device)
                latent_tokens = latent_steps * len(EXPERTS)
                phase_seconds["latent"] += elapsed
                generations.append(result_row(task, condition, seed, ids, text, elapsed, prompt_tokens, latent_tokens))
                diagnostics.extend({"condition": condition, "seed": seed, **row} for row in run_rows)
                top_tokens.extend({"condition": condition, "seed": seed, **row} for row in run_tokens)
                checkpoint(args.output, generations, diagnostics, top_tokens)
                print(f"        finished in {elapsed:.2f}s, generated={len(ids)}, latent={latent_tokens} tokens")

    print("[6/8] Computing preregistered summaries")
    conditions = list(dict.fromkeys(row["condition"] for row in generations))
    summaries = []
    for condition in conditions:
        rows = [row for row in generations if row["condition"] == condition]
        mentioned = sum(bool(row["answer_mentioned"]) for row in rows)
        elapsed = sum(row["elapsed_seconds"] for row in rows)
        generated = sum(row["generated_tokens"] for row in rows)
        accounted = sum(row["accounted_tokens"] for row in rows)
        summaries.append({
            "condition": condition,
            "answer_mentioned": mentioned,
            "total": len(rows),
            "mention_rate": mentioned / len(rows),
            "elapsed_seconds": elapsed,
            "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
            "latent_tokens": sum(row["latent_tokens"] for row in rows),
            "generated_tokens": generated,
            "accounted_tokens": accounted,
            "output_tokens_per_second": generated / elapsed if elapsed else 0.0,
            "accounted_tokens_per_second": accounted / elapsed if elapsed else 0.0,
        })

    print("[7/8] Writing artifacts")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "generation_details.csv", generations)
    write_csv(args.output / "accuracy_summary.csv", summaries)
    write_csv(args.output / "latent_step_statistics.csv", diagnostics)
    write_csv(args.output / "latent_top_tokens.csv", top_tokens)
    experiment_seconds = time.perf_counter() - experiment_started
    experiment_finished_at = datetime.now(timezone.utc)
    write_csv(args.output / "run_metadata.csv", [{
        "model": args.model,
        "backend": args.backend,
        "alignment": str(args.alignment.resolve()),
        "alignment_formula": artifact.get("formula", "unknown"),
        "task_ids": ",".join(args.task_ids),
        "experts": ",".join(role for role, _ in EXPERTS),
        "step_sweep": ",".join(map(str, args.step_sweep)),
        "seeds": ",".join(map(str, args.seeds)),
        "sampling_mode": "greedy" if args.temperature <= 0 else "top_p",
        "temperature": args.temperature,
        "top_p": args.top_p,
        "thinking_prefix": "disabled",
        "started_at_utc": experiment_started_at.isoformat(),
        "finished_at_utc": experiment_finished_at.isoformat(),
        "model_load_seconds": model_load_seconds,
        "alignment_load_seconds": alignment_load_seconds,
        "direct_seconds": phase_seconds["direct"],
        "text_seconds": phase_seconds["text"],
        "latent_seconds": phase_seconds["latent"],
        "experiment_seconds": experiment_seconds,
    }])
    print(f"[8/8] Results saved: {args.output.resolve()}")
    for row in summaries:
        print(f"    {row['condition']}: expected answer mentioned in {row['answer_mentioned']}/{row['total']} outputs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--alignment", type=Path, default=Path("experiments/qwen3-8b/alignment-official-001/alignment_matrix.pt"))
    parser.add_argument("--task-ids", nargs="+", default=HARD_TASK_IDS)
    parser.add_argument("--step-sweep", type=int, nargs="+", default=DEFAULT_STEP_SWEEP)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11], help="Sampling reproducibility seed; pass multiple values only for an explicit repeat study.")
    parser.add_argument("--phases", nargs="+", choices=("direct", "text", "latent"), default=["direct", "text", "latent"])
    parser.add_argument("--temperature", type=float, default=0.0, help="Use 0 for deterministic greedy decoding.")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-answer-tokens", type=int, default=1024)
    parser.add_argument("--max-text-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=Path("experiments/qwen3-8b/hard-suite-001"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
