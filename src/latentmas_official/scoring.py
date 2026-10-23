"""Run mathematical grading in a bounded standalone process and diagnose it before GPU work. Internal multiprocessing timeouts are disabled; the parent enforces the deadline."""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys


def verify_math(gold: str, prediction: str, timeout: float = 30) -> bool:
    result = subprocess.run(
        [sys.executable, "-m", "latentmas_official.scoring", "--worker"],
        input=json.dumps({"gold": gold, "prediction": prediction}),
        capture_output=True, text=True, encoding="utf-8", timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(f"Math scoring worker failed: {result.stderr[-3000:]}")
    return bool(json.loads(result.stdout)["correct"])


def preflight() -> None:
    print("Checking isolated math scorer (no GPU required)", flush=True)
    if not verify_math("2", r"\boxed{2}"):
        raise RuntimeError("Math scorer rejected a known correct answer")
    if verify_math("2", r"\boxed{3}"):
        raise RuntimeError("Math scorer accepted a known wrong answer")
    print("Math scorer passed correct/incorrect controls", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if not args.worker:
        preflight()
        return
    from math_verify import parse, verify

    if "parsing_timeout" not in inspect.signature(parse).parameters:
        raise RuntimeError("Installed math-verify lacks parsing_timeout; install requirements.txt")
    if "timeout_seconds" not in inspect.signature(verify).parameters:
        raise RuntimeError("Installed math-verify lacks timeout_seconds; install requirements.txt")
    payload = json.load(sys.stdin)
    gold = parse(f"${payload['gold']}$", parsing_timeout=None)
    prediction = parse(payload["prediction"], parsing_timeout=None)
    correct = verify(gold, prediction, timeout_seconds=None)
    print(json.dumps({"correct": bool(correct)}))


if __name__ == "__main__":
    main()
