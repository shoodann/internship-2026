"""Load deterministic benchmark subsets and adapt them to the official LatentMAS item format. The model-facing questions contain explicit answer formats so the official prompts can be reused without changing the latent algorithm."""

from __future__ import annotations

import ast
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

BENCHMARKS = ("math500", "bbeh", "musr", "cruxeval_o")
REVISIONS = {
    "math500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "bbeh": "08e07a803851822c04399782ece3c4a07ce419f9",
    "musr": "7c365b439a222150f317764d4f16ae6c96d7d94a",
    "cruxeval_o": "b96af0450242eb4da433032b90998f25588a5d0f",
}


@dataclass(frozen=True)
class BenchmarkItem:
    item_id: str
    benchmark: str
    group: str
    question: str
    gold: str
    solution: str
    prompt_family: str

    def official_item(self) -> dict[str, str]:
        return {"question": self.question, "gold": self.gold, "solution": self.solution}


def _sample_stratified(
    rows: list[dict[str, Any]],
    count: int,
    seed: int,
    group_key: str,
) -> list[dict[str, Any]]:
    if count >= len(rows):
        return rows
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(group_key, "unknown"))].append(row)
    rng = random.Random(seed)
    for values in grouped.values():
        rng.shuffle(values)
    selected: list[dict[str, Any]] = []
    keys = sorted(grouped)
    while len(selected) < count:
        progressed = False
        for key in keys:
            if grouped[key] and len(selected) < count:
                selected.append(grouped[key].pop())
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def _choices(values: Iterable[Any]) -> str:
    return "\n".join(f"{chr(65 + index)}. {value}" for index, value in enumerate(values))


def load_math500(count: int, seed: int) -> list[BenchmarkItem]:
    from datasets import load_dataset

    rows = list(load_dataset("HuggingFaceH4/MATH-500", split="test", revision=REVISIONS["math500"]))
    for row in rows:
        row["stratum"] = f"{row.get('subject', 'unknown')}::{row.get('level', 'unknown')}"
    sampled = _sample_stratified(rows, count, seed, "stratum")
    return [
        BenchmarkItem(
            item_id=str(row.get("unique_id", f"math500-{index}")),
            benchmark="math500",
            group=str(row["stratum"]),
            question=str(row["problem"]),
            gold=str(row["answer"]),
            solution=str(row.get("solution", row["answer"])),
            prompt_family="math",
        )
        for index, row in enumerate(sampled)
    ]


def load_bbeh(count: int, seed: int) -> list[BenchmarkItem]:
    from datasets import load_dataset

    rows = list(load_dataset("BBEH/bbeh", split="train", revision=REVISIONS["bbeh"]))
    sampled = _sample_stratified(rows, count, seed, "task")
    return [
        BenchmarkItem(
            item_id=f"bbeh-{index:04d}",
            benchmark="bbeh",
            group=str(row["task"]),
            question=(
                f"{row['input']}\n\n"
                "Put the exact final answer inside \\boxed{YOUR_FINAL_ANSWER}."
            ),
            gold=str(row["target"]),
            solution=str(row["target"]),
            prompt_family="math",
        )
        for index, row in enumerate(sampled)
    ]


def load_musr(count: int, seed: int) -> list[BenchmarkItem]:
    from datasets import load_dataset

    split_names = ("murder_mysteries", "object_placements", "team_allocation")
    quotas = {name: count // len(split_names) for name in split_names}
    for name in split_names[: count % len(split_names)]:
        quotas[name] += 1
    items: list[BenchmarkItem] = []
    for offset, split_name in enumerate(split_names):
        rows = list(load_dataset("TAUR-Lab/MuSR", split=split_name, revision=REVISIONS["musr"]))
        rng = random.Random(seed + offset)
        rng.shuffle(rows)
        for index, row in enumerate(rows[: quotas[split_name]]):
            choices = list(row["choices"])
            items.append(
                BenchmarkItem(
                    item_id=f"musr-{split_name}-{index:04d}",
                    benchmark="musr",
                    group=split_name,
                    question=f"{row['narrative']}\n\n{row['question']}\n{_choices(choices)}",
                    gold=chr(65 + int(row["answer_index"])),
                    solution=str(row["answer_choice"]),
                    prompt_family="multiple_choice",
                )
            )
    random.Random(seed).shuffle(items)
    return items


def load_cruxeval_o(count: int, seed: int) -> list[BenchmarkItem]:
    from datasets import load_dataset

    rows = list(
        load_dataset("cruxeval-org/cruxeval", split="test", revision=REVISIONS["cruxeval_o"])
    )
    rng = random.Random(seed)
    rng.shuffle(rows)
    return [
        BenchmarkItem(
            item_id=str(row.get("id", f"cruxeval-o-{index}")),
            benchmark="cruxeval_o",
            group="output_prediction",
            question=(
                "Predict the exact Python output produced by the function call.\n\n"
                f"```python\n{row['code']}\n```\n\n"
                f"Input: {row['input']}\n"
                "Put only the output value inside \\boxed{YOUR_FINAL_ANSWER}."
            ),
            gold=str(row["output"]),
            solution=str(row["output"]),
            prompt_family="math",
        )
        for index, row in enumerate(rows[:count])
    ]


def load_benchmark(name: str, count: int, seed: int) -> list[BenchmarkItem]:
    loaders = {
        "math500": load_math500,
        "bbeh": load_bbeh,
        "musr": load_musr,
        "cruxeval_o": load_cruxeval_o,
    }
    if name not in loaders:
        raise ValueError(f"Unknown benchmark: {name}")
    return loaders[name](count, seed)


def extract_boxed(text: str) -> str:
    marker = "\\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return text.strip().splitlines()[-1] if text.strip() else ""
    index = start + len(marker)
    depth = 1
    value: list[str] = []
    while index < len(text) and depth:
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                break
        value.append(char)
        index += 1
    return "".join(value).strip()


def _normalize(value: str) -> str:
    value = extract_boxed(value).strip().lower()
    value = value.replace("$", "").replace("\\,", "").replace(",", "")
    value = re.sub(r"^(answer|final answer)\s*[:=]\s*", "", value)
    return re.sub(r"\s+", " ", value).strip(" .")


def score_prediction(item: BenchmarkItem, prediction: str) -> tuple[bool, str]:
    if item.benchmark == "cruxeval_o":
        parsed = extract_boxed(prediction).strip()
        gold = item.gold.strip()
        try:
            return ast.literal_eval(parsed) == ast.literal_eval(gold), parsed
        except (ValueError, SyntaxError):
            return parsed == gold, parsed
    parsed = _normalize(prediction)
    gold = _normalize(item.gold)
    if item.benchmark == "math500":
        try:
            from math_verify import parse, verify

            verified = bool(verify(parse(f"${item.gold}$"), parse(prediction)))
            return verified, parsed
        except (ImportError, ValueError, TypeError):
            return parsed == gold, parsed
    if item.benchmark == "musr":
        match = re.search(r"\b([a-e])\b", parsed)
        parsed = match.group(1) if match else parsed
        return parsed == gold, parsed
    return parsed == gold, parsed

