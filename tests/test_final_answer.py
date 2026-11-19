"""Verify direct-final configuration only changes the latent final prompt."""

from types import SimpleNamespace
from latentmas_official.final_answer import install_direct_final


def test_only_final_solver_disables_thinking():
    calls = []
    def template(messages, **kwargs):
        calls.append((messages, kwargs))
        return "direct"
    wrapper = SimpleNamespace(render_chat=lambda messages, **kwargs: "original", tokenizer=SimpleNamespace(apply_chat_template=template))
    install_direct_final(wrapper)
    assert wrapper.render_chat([{"role": "user", "content": "You are a Planner Agent"}]) == "original"
    original = [{"role": "user", "content": "Target Question: code\nNow, reason step by step and output the final answer inside a box"}]
    assert wrapper.render_chat(original) == "direct"
    assert calls[0][1]["enable_thinking"] is False
    assert "reason step by step" not in calls[0][0][0]["content"]
    assert "reason step by step" in original[0]["content"]
