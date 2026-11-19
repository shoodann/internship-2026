"""Observe official generation without changing its outputs. Save bounded input samples, every latent alignment vector, exact generated-token counts, and generation timings for later plots."""

from pathlib import Path
import time

import numpy as np
import torch
from transformers.generation.streamers import BaseStreamer


class FirstTokenTimer(BaseStreamer):
    def __init__(self):
        self.prompt_seen = False
        self.first_token_at = None

    def put(self, value):
        if not self.prompt_seen:
            self.prompt_seen = True
        elif self.first_token_at is None and value.numel():
            self.first_token_at = time.perf_counter()

    def end(self):
        pass


class Diagnostics:
    def __init__(self, wrapper, output: Path):
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.reset()
        self.reference = []
        self.reference_count = 0
        wrapper.model.get_input_embeddings().register_forward_hook(self._embedding)
        original_align = wrapper._apply_latent_realignment

        def align(hidden, model):
            result = original_align(hidden, model)
            self.raw.append(hidden.detach().float().cpu().numpy())
            self.projected.append(wrapper.pre_aligned.detach().float().cpu().numpy())
            self.aligned.append(result.detach().float().cpu().numpy())
            return result

        wrapper._apply_latent_realignment = align
        original_generate = wrapper.model.generate

        def generate(*args, **kwargs):
            inputs = kwargs.get("input_ids", args[0] if args else None)
            input_length = inputs.shape[-1] if inputs is not None else 0
            torch.cuda.synchronize()
            started = time.perf_counter()
            timer = FirstTokenTimer()
            kwargs["streamer"] = timer
            result = original_generate(*args, **kwargs)
            torch.cuda.synchronize()
            ids = result.sequences if hasattr(result, "sequences") else result
            generated = ids[0, input_length:]
            eos = wrapper.model.generation_config.eos_token_id
            eos = eos if isinstance(eos, list) else [eos]
            ended = bool(generated.numel() and int(generated[-1]) in eos)
            self.generations.append({
                "elapsed_sec": time.perf_counter() - started,
                "ttft_sec": timer.first_token_at - started if timer.first_token_at else None,
                "question_to_first_token_sec": timer.first_token_at - self.question_started if timer.first_token_at else None,
                "generated_tokens": int(generated.numel()),
                "ended_with_eos": ended,
                "hit_token_limit": not ended and generated.numel() >= kwargs.get("max_new_tokens", 0),
            })
            return result

        wrapper.model.generate = generate

    def reset(self):
        self.raw, self.projected, self.aligned, self.generations = [], [], [], []
        self.question_started = time.perf_counter()

    def _embedding(self, module, inputs, output):
        remaining = 512 - self.reference_count
        if remaining > 0:
            values = output.detach().reshape(-1, output.shape[-1])[:remaining].float().cpu().numpy()
            self.reference.append(values)
            self.reference_count += len(values)

    def save(self, index):
        if self.reference:
            np.savez_compressed(self.output / "input_reference.npz", input_embedding=np.concatenate(self.reference))
        if not self.raw:
            return None
        path = self.output / f"item-{index:04d}.npz"
        np.savez_compressed(path, raw_hidden=np.concatenate(self.raw), matrix_output=np.concatenate(self.projected), aligned=np.concatenate(self.aligned))
        return str(path.name)
