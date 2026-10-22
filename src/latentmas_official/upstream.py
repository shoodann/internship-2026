"""Load the pinned official LatentMAS modules without copying or modifying their algorithms. A tiny vLLM compatibility stub permits the official Hugging Face path to run when optional vLLM is not installed."""

from __future__ import annotations

import importlib
import importlib.util
import importlib.machinery
import subprocess
import sys
import types
from pathlib import Path

from . import UPSTREAM_COMMIT


def verify_upstream(path: Path) -> None:
    required = ("models.py", "methods/latent_mas.py", "methods/text_mas.py")
    missing = [name for name in required if not (path / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Official LatentMAS is missing at {path}. Run scripts/setup_official_latentmas.py first."
        )
    result = subprocess.run(
        ["git", "-c", f"safe.directory={path.as_posix()}", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    actual = result.stdout.strip()
    if actual != UPSTREAM_COMMIT:
        raise RuntimeError(f"Expected official LatentMAS {UPSTREAM_COMMIT}, found {actual}")


def load_official_modules(path: Path):
    verify_upstream(path)
    sys.path.insert(0, str(path))
    if importlib.util.find_spec("matplotlib") is None:
        matplotlib = types.ModuleType("matplotlib")
        pyplot = types.ModuleType("matplotlib.pyplot")
        matplotlib.__spec__ = importlib.machinery.ModuleSpec("matplotlib", loader=None)
        pyplot.__spec__ = importlib.machinery.ModuleSpec("matplotlib.pyplot", loader=None)
        matplotlib.pyplot = pyplot
        sys.modules["matplotlib"] = matplotlib
        sys.modules["matplotlib.pyplot"] = pyplot
    models = importlib.import_module("models")
    if "vllm" not in sys.modules:
        module = types.ModuleType("vllm")

        class SamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        module.SamplingParams = SamplingParams
        sys.modules["vllm"] = module
    baseline = importlib.import_module("methods.baseline")
    text_mas = importlib.import_module("methods.text_mas")
    latent_mas = importlib.import_module("methods.latent_mas")
    utils = importlib.import_module("utils")
    return models, baseline, text_mas, latent_mas, utils

