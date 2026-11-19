"""Test frozen sampling, role contracts, prompt isolation and paired provenance without CUDA or downloads."""

import json
import tempfile
import unittest
from pathlib import Path

from latentmas_hybrid.data import digest, load, select
from latentmas_hybrid.prompts import messages, render


class FakeTokenizer:
    def apply_chat_template(self,msgs,**kwargs):
        return json.dumps(dict(messages=msgs,thinking=kwargs['enable_thinking']))


class ProtocolTests(unittest.TestCase):
    def test_baseline_internal_review(self):
        system=messages(dict(benchmark='cruxeval_o',question='QUESTION'),'baseline')[0]['content']
        for action in ('plan','critically check','refine','final answer'):
            self.assertIn(action,system)

    def test_published_frozen_suite(self):
        path=Path('data/mixed600-v1.json')
        if not path.exists(): self.skipTest('Frozen suite not downloaded')
        items,_=load(path)
        smoke,_=load(path,True)
        self.assertEqual(len(items),600)
        self.assertEqual(len(smoke),9)
        self.assertEqual(len({x['id'] for x in items+smoke}),609)
        for benchmark in ('cruxeval_o','zebralogic','gtbench'):
            self.assertEqual(sum(x['benchmark']==benchmark for x in items),200)

    def test_roles_and_no_gold(self):
        for benchmark in ('cruxeval_o','zebralogic','gtbench'):
            item=dict(benchmark=benchmark,question='QUESTION',gold='SECRET')
            for role in ('baseline','planner','critic','refiner','solver'):
                prompt=render(FakeTokenizer(),item,role)
                self.assertNotIn('SECRET',prompt)
                self.assertNotIn('latent KV',prompt)
                self.assertNotIn('Alibaba',prompt)
                self.assertEqual(messages(item,role)[0]['role'],'system')
            self.assertFalse(json.loads(render(FakeTokenizer(),item,'solver',direct=True))['thinking'])
            self.assertTrue(json.loads(render(FakeTokenizer(),item,'solver'))['thinking'])
            self.assertEqual(messages(item,'solver'),messages(item,'solver',direct=True))
            self.assertNotIn('End with FINAL:',messages(item,'planner')[0]['content'])

    def test_balanced_and_deterministic(self):
        rows=[dict(id=f'{g}{i}',group=g) for g in 'abc' for i in range(100)]
        chosen=select(rows,203,67)
        self.assertEqual(chosen,select(rows,203,67))
        self.assertEqual(len({r['id'] for r in chosen}),203)
        self.assertFalse({r['id'] for r in chosen[:3]} & {r['id'] for r in chosen[3:]})

    def test_frozen_hash(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'suite.json'
            payload=dict(smoke=[1],evaluation=[2])
            payload['sha256']=digest(payload)
            path.write_text(json.dumps(payload),encoding='utf-8')
            self.assertEqual(load(path)[0],[2])
            payload['evaluation']=[3]
            path.write_text(json.dumps(payload),encoding='utf-8')
            with self.assertRaises(ValueError): load(path)


if __name__=='__main__': unittest.main()
