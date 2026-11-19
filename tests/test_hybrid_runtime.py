"""Check token accounting, embedding placement and native cache isolation using CPU mocks, not a GPU model."""

import sys
import types
import unittest
from unittest.mock import patch

import torch

from latentmas_hybrid.runtime import HF, VLLM, replay_prompt


class RuntimeTests(unittest.TestCase):
    def test_embedding_insertion(self):
        class Fake:
            def ids(self,text): return list(text.encode())
            def embed(self,ids): return torch.tensor(ids).reshape(1,-1,1)
        hf=Fake()
        prompt='SYSTEM<|im_start|>user\nQUESTION'
        prefix=torch.tensor([[[999],[998]]])
        value=replay_prompt(hf,prefix,prompt)
        n=len('SYSTEM<|im_start|>user\n')
        self.assertEqual(value.shape[1],len(prompt)+2)
        self.assertTrue(torch.equal(value[:,n:n+2],prefix))

    def test_vllm_first_token_and_length(self):
        class Engine:
            def add_request(self,*args): self.n=0
            def has_unfinished_requests(self): return self.n<2
            def step(self):
                self.n+=1
                output=types.SimpleNamespace(token_ids=[7]*self.n,text='x',finish_reason='length')
                return [types.SimpleNamespace(request_id='1',outputs=[output],finished=self.n==2,prompt_token_ids=[1])]
        provider=VLLM.__new__(VLLM)
        provider.engine=Engine(); provider.request=0
        def add_request(*args):
            provider.engine.add_request(*args)
            return '1'
        provider.llm=types.SimpleNamespace(_add_request=add_request)
        fake=types.ModuleType('vllm'); fake.SamplingParams=lambda **kw:kw
        with patch.dict(sys.modules,{'vllm':fake}): result=provider.text('prompt',42,2)
        self.assertEqual(result['generated_tokens'],2)
        self.assertTrue(result['hit_token_limit'])
        self.assertIsNotNone(result['ttft_sec'])

    def test_native_cache_isolation(self):
        class Model:
            generation_config=types.SimpleNamespace(eos_token_id=2)
            def generate(self,**kwargs):
                self.mask=kwargs['attention_mask']
                kwargs['past_key_values'][0][0].fill_(99)
                kwargs['streamer'].put(torch.tensor([1]))
                kwargs['streamer'].put(torch.tensor([2]))
                return torch.tensor([[1,2]])
        hf=HF.__new__(HF); hf.model=Model()
        hf.ids=lambda prompt:[1]
        hf.tokenizer=types.SimpleNamespace(eos_token_id=2,decode=lambda *a,**k:'done')
        cache=((torch.zeros(1,1,3,1),torch.zeros(1,1,3,1)),)
        tensor=torch.tensor; arange=torch.arange; ones=torch.ones
        def cpu(factory):
            def wrapped(*a,**kw): kw.pop('device',None); return factory(*a,**kw)
            return wrapped
        with patch('torch.cuda.synchronize'),patch('torch.cuda.manual_seed_all'),patch('torch.tensor',cpu(tensor)),patch('torch.arange',cpu(arange)),patch('torch.ones',cpu(ones)):
            result=hf.text('prompt',42,2,past=cache)
        self.assertEqual(cache[0][0].sum().item(),0)
        self.assertEqual(result['output_ids'],[2])
        self.assertEqual(hf.model.mask.tolist(),[[1,1,1,1]])

    def test_close_owned_engine_once(self):
        calls=[]
        provider=VLLM.__new__(VLLM)
        provider.closed=False
        def rpc(method,**kwargs):
            self.assertEqual(method,'latentmas_cleanup_distributed')
            self.assertIsInstance(method,str)
            calls.append('worker')
        provider.llm=types.SimpleNamespace(collective_rpc=rpc)
        provider.engine=types.SimpleNamespace(engine_core=types.SimpleNamespace(shutdown=lambda:calls.append('core')))
        module=types.ModuleType('vllm.distributed.parallel_state')
        module.cleanup_dist_env_and_memory=lambda:calls.append('parent')
        with patch.dict(sys.modules,{'vllm.distributed.parallel_state':module}):
            provider.close(); provider.close()
        self.assertEqual(calls,['worker','core','parent'])


if __name__=='__main__': unittest.main()
