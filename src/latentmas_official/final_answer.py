"""Configure only the latent final solver to answer directly through Qwen's non-thinking chat template. Intermediate latent prompts remain unchanged."""

def install_direct_final(wrapper):
    original = wrapper.render_chat

    def render(messages, add_generation_prompt=True):
        is_final = any(message.get("role") == "user" and "Target Question:" in message.get("content", "") for message in messages)
        if not is_final:
            return original(messages, add_generation_prompt=add_generation_prompt)
        updated = [dict(message) for message in messages]
        for message in updated:
            if message.get("role") == "user":
                message["content"] = message["content"].replace(
                    "You must reason step-by-step to solve the provided Target Question without outputting other irrelevant information.",
                    "Use the provided latent information to answer the target question directly. Do not write reasoning, a plan, or an explanation."
                ).replace(
                    "Now, reason step by step and output the final answer inside",
                    "Output only the final answer inside"
                )
        return wrapper.tokenizer.apply_chat_template(updated, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False)

    wrapper.render_chat = render
