"""Build short role-specific instructions without revealing benchmark labels or transport details."""

ROLES = ('planner', 'critic', 'refiner', 'solver')
PROMPT_VERSION='roles-v2-structured-baseline'
LEGACY_BASELINE='Solve the supplied task accurately. Follow its output contract.'
SYSTEM = {
    'baseline': 'Solve the supplied task accurately: plan an approach, critically check it for errors, refine it, then give the final answer. Follow the output contract.',
    'planner': 'Identify dependencies and a concise solution plan. Do not give the final answer.',
    'critic': 'Check the preceding work for incorrect assumptions and operations. Give concise corrections; do not copy it.',
    'refiner': 'Use the preceding work and corrections to form a consistent, concise solution approach.',
    'solver': 'Solve the task accurately. Use preceding work only when useful; correct its mistakes.',
}
CONTRACT = {
    'cruxeval_o': 'Predict the exact Python return value for the supplied call. Do not rewrite or execute code. Preserve types, case, whitespace, escapes and sequence order. This asks for the return value, not printed stdout. End with FINAL: followed by a Python literal.',
    'zebralogic': 'Solve the logic grid puzzle. End with FINAL: followed by a JSON object with keys header and rows. Use the supplied header order and one row per house, in house-number order.',
    'gtbench': 'Solve the graph problem under the supplied graph definition. End with FINAL: followed by the boolean or integer requested by the question.',
}


def messages(item, role, context='', direct=False):
    contract=CONTRACT[item['benchmark']]
    if role not in ('baseline','solver'):
        contract=contract.split(' End with FINAL:')[0]
    system = SYSTEM[role] + '\n' + contract
    if direct:
        if role != 'solver':
            raise ValueError('Direct mode is only for the final solver')
    # Final conditions share identical messages; only the chat-template thinking switch differs.
    user = item['question']
    if context:
        user += '\n\nPreceding work (may contain errors):\n' + context
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def render(tokenizer, item, role, context='', direct=False):
    return tokenizer.apply_chat_template(messages(item, role, context, direct), tokenize=False,
                                        add_generation_prompt=True, enable_thinking=not direct)
