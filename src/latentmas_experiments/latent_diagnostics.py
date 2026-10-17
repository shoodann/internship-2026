"""Extract token-level and geometric diagnostics that reveal how a latent recurrent trajectory changes between steps."""

import torch
import torch.nn.functional as functional


def logit_diagnostics(logits: torch.Tensor, tokenizer, task_id: str, latent_step: int, top_k: int = 5) -> tuple[dict, list[dict]]:
    values = logits.detach().float().cpu().flatten()
    probabilities = torch.softmax(values, dim=0)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum().item()
    top_probabilities, top_indices = torch.topk(probabilities, top_k)
    summary = {
        "task_id": task_id,
        "latent_step": latent_step,
        "logit_entropy": entropy,
        "top_token_id": top_indices[0].item(),
        "top_token_text": tokenizer.decode([top_indices[0].item()]),
        "top_token_probability": top_probabilities[0].item(),
    }
    rows = [{
        "task_id": task_id,
        "latent_step": latent_step,
        "rank": rank,
        "token_id": token_id.item(),
        "token_text": tokenizer.decode([token_id.item()]),
        "probability": probability.item(),
    } for rank, (probability, token_id) in enumerate(zip(top_probabilities, top_indices), start=1)]
    return summary, rows


def cosine_similarity(left: torch.Tensor, right: torch.Tensor | None) -> float | None:
    if right is None:
        return None
    return functional.cosine_similarity(left.flatten(), right.flatten(), dim=0).item()
