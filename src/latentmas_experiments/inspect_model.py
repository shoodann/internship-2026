"""Run a small white-box smoke test and report the tensors exposed by a causal language model."""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def select_device(backend: str) -> torch.device:
    if backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch build and check the NVIDIA driver.")
        return torch.device("cuda")
    if backend == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported backend: {backend}")


def inspect_model(model_id: str, prompt: str, backend: str) -> None:
    print(f"[1/4] Selecting backend: {backend}")
    device = select_device(backend)
    dtype = torch.bfloat16 if backend == "cuda" else torch.float32

    print(f"[2/4] Loading model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device).eval()

    print("[3/4] Preparing prompt and running one forward pass")
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=True,
            use_cache=True,
            return_dict=True,
        )

    print("[4/4] Forward pass completed")
    hidden_states = outputs.hidden_states
    cache = outputs.past_key_values
    print(f"model={model_id}")
    print(f"backend={backend} device={device}")
    print(f"dtype={next(model.parameters()).dtype}")
    print(f"logits={tuple(outputs.logits.shape)}")
    print(f"hidden_state_tensors={len(hidden_states)}")
    print(f"last_hidden_state={tuple(hidden_states[-1].shape)}")
    print(f"cache_layers={len(cache.layers)}")
    print(f"first_key={tuple(cache.layers[0].keys.shape)}")
    print(f"first_value={tuple(cache.layers[0].values.shape)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--prompt", default="What is 17 multiplied by 23?")
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    inspect_model(args.model, args.prompt, args.backend)


if __name__ == "__main__":
    main()

