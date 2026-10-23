"""Check that observation preserves generation outputs and separates prompt, first token, and stop conditions."""

from types import SimpleNamespace
import torch
from latentmas_official.diagnostics import Diagnostics, FirstTokenTimer


def test_first_token_ignores_prompt():
    timer = FirstTokenTimer()
    timer.put(torch.tensor([[1, 2]]))
    assert timer.first_token_at is None
    timer.put(torch.tensor([3]))
    first = timer.first_token_at
    timer.put(torch.tensor([4]))
    assert first is not None and timer.first_token_at == first


def test_capture_preserves_result_and_saves_vectors(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    embedding = torch.nn.Embedding(10, 3)
    result = SimpleNamespace(sequences=torch.tensor([[1, 2, 3, 9]]))

    def generate(**kwargs):
        kwargs["streamer"].put(kwargs["input_ids"])
        kwargs["streamer"].put(torch.tensor([3]))
        return result

    model = SimpleNamespace(get_input_embeddings=lambda: embedding, generate=generate, generation_config=SimpleNamespace(eos_token_id=9))
    wrapper = SimpleNamespace(model=model)

    def align(hidden, model):
        wrapper.pre_aligned = hidden * 2
        return hidden / 2

    wrapper._apply_latent_realignment = align
    observer = Diagnostics(wrapper, tmp_path)
    embedding(torch.tensor([[1, 2]]))
    hidden = torch.ones(1, 3)
    assert torch.equal(wrapper._apply_latent_realignment(hidden, model), hidden / 2)
    assert model.generate(input_ids=torch.tensor([[1, 2]]), max_new_tokens=2) is result
    call = observer.generations[0]
    assert call["generated_tokens"] == 2
    assert call["ended_with_eos"] and not call["hit_token_limit"]
    assert call["ttft_sec"] is not None
    assert observer.save(1) == "item-0001.npz"
    assert (tmp_path / "input_reference.npz").exists()
