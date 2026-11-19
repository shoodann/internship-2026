"""Ensure historical-smoke reuse accepts checked traces but rejects changed settings or current prompts."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from latentmas_hybrid import reuse
from latentmas_hybrid.prompts import render, SYSTEM, LEGACY_BASELINE


class Tokenizer:
    def apply_chat_template(self,messages,**kwargs):
        return json.dumps(dict(messages=messages,thinking=kwargs['enable_thinking']))


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.output=self.root/'audit'; self.output.mkdir()
        self.tokenizer=Tokenizer()
        for backend,conditioning in [('hf','kv'),('hf','replay'),('vllm','replay')]:
            root=self.root/f'{backend}-{conditioning}'; root.mkdir()
            manifest=dict(settings=dict(backend=backend,conditioning=conditioning,smoke=True,steps=20,
                max_new_tokens=4096,max_model_len=32768,gpu_fraction=.45,budget_gib=26,engine_mode='eager',
                prefill_tokens=2048,pilot_per_benchmark=0,methods=['baseline','text_mas','latent_pair']),
                suite_hash='suite',model='Qwen/Qwen3-4B',model_revision=reuse.MODEL_REVISION,
                temperature=.6,top_p=.95,top_k_disabled=True,prompt_version='roles-v1',code_hash='historical')
            (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            (root/'sessions.jsonl').write_text(json.dumps(dict(packages={'torch':'old'})),encoding='utf-8')
            row=dict(item_id='q',benchmark='cruxeval_o',question='QUESTION',gold='False',condition='baseline',
                     agents=[dict(role='baseline',prompt=render(self.tokenizer,dict(benchmark='cruxeval_o',question='QUESTION'),'baseline'),
                                  output_ids=[1],thinking_enabled=True)],elapsed_sec=1,generated_tokens=1)
            row['agents'][0]['prompt']=row['agents'][0]['prompt'].replace(SYSTEM['baseline'],LEGACY_BASELINE,1)
            (root/'results.jsonl').write_text(json.dumps(row),encoding='utf-8')
        self.patches=[patch.object(reuse,'load',return_value=([],'suite')),patch.object(reuse,'check'),
                      patch.object(reuse.importlib.metadata,'version',return_value='old')]
        for p in self.patches: p.start()

    def tearDown(self):
        for p in reversed(self.patches): p.stop()
        self.tmp.cleanup()

    def test_historical_code_hash_is_preserved(self):
        paths=reuse.audit_smokes(self.root,self.output,self.tokenizer)
        self.assertEqual(len(paths),3)
        self.assertEqual(json.loads((paths[0]/'manifest.json').read_text())['code_hash'],'historical')

    def test_changed_budget_rejected(self):
        path=self.root/'hf-kv/manifest.json'
        manifest=json.loads(path.read_text()); manifest['settings']['max_new_tokens']=32768
        path.write_text(json.dumps(manifest),encoding='utf-8')
        with self.assertRaises(ValueError): reuse.audit_smokes(self.root,self.output,self.tokenizer)

    def test_changed_prompt_rejected(self):
        path=self.root/'hf-kv/results.jsonl'
        row=json.loads(path.read_text()); row['agents'][0]['prompt']='DIFFERENT'
        path.write_text(json.dumps(row),encoding='utf-8')
        with self.assertRaises(ValueError): reuse.audit_smokes(self.root,self.output,self.tokenizer)

    def test_changed_environment_rejected(self):
        with patch.object(reuse.importlib.metadata,'version',return_value='new'):
            with self.assertRaises(ValueError): reuse.audit_smokes(self.root,self.output,self.tokenizer)


if __name__=='__main__': unittest.main()
