"""Check natural/forced thinking transitions, exact token provenance, replay prefixes and direct-solver budgets."""

import unittest

import torch

from latentmas_hybrid.budget import FORCE_ANSWER, budgeted_text


class Tokenizer:
    def encode(self,text,**kwargs):
        return [9] if text=='</think>' else [7,9,8] if text==FORCE_ANSWER else [8] if text=='\n\n' else [1,2]
    def decode(self,ids,**kwargs): return str(ids)


class Provider:
    def __init__(self,first): self.first=first; self.calls=[]; self.tokenizer=Tokenizer()
    def embed(self,ids): return torch.tensor(ids).reshape(1,-1,1)
    def _text_once(self,prompt,seed,limit,**kwargs):
        self.calls.append(dict(seed=seed,limit=limit,**kwargs))
        ids=self.first if len(self.calls)==1 else [5,6]
        return dict(output_ids=ids,text=str(ids),generated_tokens=len(ids),seconds=.01,ttft_sec=.001,
                    input_tokens=2 if len(self.calls)==1 else 10,ended_with_eos=ids[-1]==6,
                    hit_token_limit=len(ids)>=limit and ids[-1]!=6)


class BudgetTests(unittest.TestCase):
    def test_forced_close_keeps_injected_ids_out_of_usage(self):
        p=Provider([3,3,3,3]); result=budgeted_text(p,'prompt',67,4,2)
        self.assertTrue(result['forced_thinking_close'])
        self.assertEqual(result['generated_tokens'],6)
        self.assertEqual(result['thinking_generated_tokens'],4)
        self.assertEqual(result['answer_generated_tokens'],2)
        self.assertEqual(result['continuation_injected_ids'],[7,9,8])
        self.assertEqual(p.calls[1]['token_ids'],[1,2,3,3,3,3,7,9,8])
        self.assertFalse(result['hit_token_limit'])

    def test_natural_close_uses_remaining_answer_phase(self):
        p=Provider([3,9]); result=budgeted_text(p,'prompt',67,4,2)
        self.assertFalse(result['forced_thinking_close'])
        self.assertEqual(p.calls[0]['stop_ids'],[9])
        self.assertEqual(result['continuation_injected_ids'],[8])
        self.assertEqual(p.calls[1]['limit'],2)

    def test_embedding_replay_preserves_original_prefix(self):
        p=Provider([3,9]); prefix=torch.tensor([[[100],[200]]])
        budgeted_text(p,'prompt',67,4,2,embeds=prefix)
        self.assertEqual(p.calls[1]['embeds'].flatten().tolist(),[100,200,3,9,8])
        self.assertEqual(prefix.flatten().tolist(),[100,200])

    def test_native_cache_passed_to_both_independent_phases(self):
        p=Provider([3,9]); cache=object()
        budgeted_text(p,'prompt',67,4,2,past=cache)
        self.assertTrue(all(call['past'] is cache for call in p.calls))

    def test_direct_only_uses_answer_budget(self):
        p=Provider([5,6]); result=budgeted_text(p,'prompt',67,4096,1024,thinking=False)
        self.assertEqual(len(p.calls),1)
        self.assertEqual(p.calls[0]['limit'],1024)
        self.assertEqual(result['thinking_generated_tokens'],0)

    def test_eos_before_boundary_is_not_a_completed_answer(self):
        p=Provider([6]); result=budgeted_text(p,'prompt',67,4,2)
        self.assertTrue(result['missing_thinking_close'])
        self.assertEqual(result['answer_generated_tokens'],0)
        self.assertEqual(len(p.calls),1)


if __name__=='__main__': unittest.main()
