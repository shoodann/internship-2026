"""Verify the local CUDA environment and run a real white-box model forward pass.

The script reports each independent check as PASS, WARN, or FAIL and exits with
a non-zero status when the machine is not ready for the experiment pipeline.
"""

import argparse
import gc
import importlib
import importlib.metadata
import platform
import subprocess
import sys
from dataclasses import dataclass


@dataclass
class Result:
    status: str
    name: str
    detail: str


RESULTS: list[Result] = []


def report(status: str, name: str, detail: str) -> None:
    RESULTS.append(Result(status, name, detail))
    print(f"[{status:<4}] {name}: {detail}", flush=True)


def check_python() -> None:
    version = sys.version_info
    supported = (3, 11) <= version[:2] < (3, 13)
    report("PASS" if supported else "FAIL", "Python", f"{platform.python_version()} at {sys.executable}")


def check_packages() -> bool:
    packages = {
        "torch": "torch",
        "transformers": "transformers",
        "accelerate": "accelerate",
        "huggingface-hub": "huggingface_hub",
        "numpy": "numpy",
        "safetensors": "safetensors",
        "pillow": "PIL",
    }
    ready = True
    for distribution, module in packages.items():
        try:
            importlib.import_module(module)
            version = importlib.metadata.version(distribution)
            report("PASS", f"Package {distribution}", version)
        except Exception as error:
            ready = False
            report("FAIL", f"Package {distribution}", str(error))
    return ready


def version_tuple(value: str | None) -> tuple[int, ...]:
    if not value:
        return ()
    parts = []
    for item in value.split("."):
        digits = ""
        for character in item:
            if not character.isdigit():
                break
            digits += character
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def check_nvidia_smi() -> None:
    try:
        process = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        report("PASS", "NVIDIA driver", process.stdout.strip())
    except Exception as error:
        report("FAIL", "NVIDIA driver", f"nvidia-smi failed: {error}")


def check_cuda():
    import torch

    torch_supported = (2, 7) <= version_tuple(torch.__version__) < (3,)
    report("PASS" if torch_supported else "FAIL", "PyTorch CUDA baseline", torch.__version__)

    if not torch.cuda.is_available():
        report("FAIL", "CUDA", "torch.cuda.is_available() returned False")
        return None

    runtime = torch.version.cuda
    runtime_ok = version_tuple(runtime) >= (12, 8)
    report("PASS" if runtime_ok else "FAIL", "CUDA runtime", str(runtime))

    name = torch.cuda.get_device_name(0)
    report("PASS", "CUDA device", name)
    if "5090" not in name:
        report("WARN", "Target GPU", "Expected RTX 5090; continuing with the detected CUDA device")
    else:
        report("PASS", "Target GPU", "RTX 5090 detected")

    properties = torch.cuda.get_device_properties(0)
    memory_gib = properties.total_memory / 1024**3
    report("PASS" if memory_gib >= 24 else "WARN", "VRAM", f"{memory_gib:.1f} GiB")

    bf16 = torch.cuda.is_bf16_supported()
    report("PASS" if bf16 else "FAIL", "BF16", str(bf16))
    return torch.device("cuda:0") if runtime_ok and bf16 else None


def check_model(model_id: str, device) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[....] Model smoke test: loading {model_id} from the local Hugging Face cache", flush=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to(device).eval()
        report("PASS", "Local model", f"{model_id} loaded as BF16")

        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Return only the number obtained by adding 17 and 25."}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(device)
        with torch.no_grad():
            outputs = model(
                **inputs,
                output_hidden_states=True,
                use_cache=True,
                return_dict=True,
            )

        hidden_count = len(outputs.hidden_states)
        cache = outputs.past_key_values
        cache_count = len(cache.layers) if hasattr(cache, "layers") else len(cache)
        logits_shape = tuple(outputs.logits.shape)
        hidden_shape = tuple(outputs.hidden_states[-1].shape)
        tensors_ok = hidden_count > 1 and cache_count > 0 and outputs.logits.is_cuda
        detail = (
            f"logits={logits_shape}, last_hidden={hidden_shape}, "
            f"hidden_tensors={hidden_count}, cache_layers={cache_count}"
        )
        report("PASS" if tensors_ok else "FAIL", "White-box forward pass", detail)
    except Exception as error:
        report(
            "FAIL",
            "Model smoke test",
            f"{type(error).__name__}: {error}. Download it with: hf download {model_id}",
        )
    finally:
        if "model" in locals():
            del model
        gc.collect()
        torch.cuda.empty_cache()


def print_summary() -> int:
    passed = sum(result.status == "PASS" for result in RESULTS)
    warned = sum(result.status == "WARN" for result in RESULTS)
    failed = sum(result.status == "FAIL" for result in RESULTS)
    print("\nSetup verification summary")
    print(f"PASS={passed} WARN={warned} FAIL={failed}")
    if failed:
        print("Environment is not ready. Share this output before running experiments.")
        return 1
    print("Environment is ready for the CUDA experiment pipeline.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--skip-model-test", action="store_true")
    args = parser.parse_args()

    print("LatentMAS CUDA setup verification\n")
    check_python()
    packages_ready = check_packages()
    check_nvidia_smi()
    device = check_cuda() if packages_ready else None
    if args.skip_model_test:
        report("WARN", "Model smoke test", "Skipped by --skip-model-test")
    elif device is None:
        report("FAIL", "Model smoke test", "Skipped because package or CUDA checks failed")
    else:
        check_model(args.model, device)
    raise SystemExit(print_summary())


if __name__ == "__main__":
    main()
