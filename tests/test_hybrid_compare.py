"""Distinguish valid generated-history differences from changes to role instructions or task inputs."""

import copy
import unittest

from latentmas_hybrid.compare import static_prompts


def trace(word):
    context=''
    agents=[]
    for role in ('planner','critic','refiner','solver'):
        prompt=f'SYSTEM {role}\nQUESTION'
        if context: prompt+='\n\nPreceding work (may contain errors):\n'+context
        agents.append(dict(role=role,prompt=prompt,text=word,thinking_enabled=True))
        if role!='solver': context+='\n['+role+']\n'+word
    return dict(condition='text_mas',agents=agents)


class ComparisonTests(unittest.TestCase):
    def test_different_valid_histories(self):
        self.assertEqual(static_prompts(trace('A')),static_prompts(trace('B')))

    def test_changed_system_is_visible(self):
        left=trace('A'); right=copy.deepcopy(left)
        right['agents'][2]['prompt']='CHANGED '+right['agents'][2]['prompt']
        self.assertNotEqual(static_prompts(left),static_prompts(right))

    def test_wrong_own_history_rejected(self):
        row=trace('A'); row['agents'][0]['text']='TAMPERED'
        with self.assertRaises(ValueError): static_prompts(row)

    def test_roles_rejected(self):
        row=trace('A'); row['agents'][1]['role']='solver'
        with self.assertRaises(ValueError): static_prompts(row)


if __name__=='__main__': unittest.main()
