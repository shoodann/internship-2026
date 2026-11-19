"""Separate thinking and answer generation while recording synthetic transitions and both prefill costs."""

import time

import torch

POLICY='thinking-budget-v1'
FORCE_ANSWER='\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n'


def budgeted_text(provider,prompt,seed,thinking_budget,answer_budget,thinking=True,past=None,embeds=None):
    started=time.perf_counter()
    if not thinking:
        result=provider._text_once(prompt,seed,answer_budget,past=past,embeds=embeds)
        result.update(generation_policy=POLICY,thinking_generated_tokens=0,answer_generated_tokens=result['generated_tokens'],
                      thinking_budget_exhausted=False,forced_thinking_close=False,continuation_injected_ids=[],
                      thinking_seconds=0,answer_seconds=result['seconds'],answer_stage_ttft_sec=result['ttft_sec'],
                      answer_ttft_sec=result['ttft_sec'],prefill_tokens_processed=result['input_tokens'],
                      answer_text=result['text'],thinking_text='')
        return result
    closing=provider.tokenizer.encode('</think>',add_special_tokens=False)
    if len(closing)!=1: raise ValueError('Expected a single Qwen </think> token')
    first=provider._text_once(prompt,seed,thinking_budget,past=past,embeds=embeds,stop_ids=closing)
    ids=first['output_ids']
    closed=bool(ids and ids[-1]==closing[0])
    exhausted=not closed and len(ids)>=thinking_budget
    if not closed and not exhausted:
        first.update(generation_policy=POLICY,thinking_generated_tokens=len(ids),answer_generated_tokens=0,
                     thinking_budget_exhausted=False,forced_thinking_close=False,continuation_injected_ids=[],
                     thinking_seconds=first['seconds'],answer_seconds=0,answer_stage_ttft_sec=None,answer_ttft_sec=None,
                     prefill_tokens_processed=first['input_tokens'],missing_thinking_close=True,
                     answer_text='',thinking_text=first['text'])
        return first
    injected=provider.tokenizer.encode('\n\n' if closed else FORCE_ANSWER,add_special_tokens=False)
    continuation=ids+injected
    second_seed=(seed+104729)%(2**31-1)
    if embeds is None:
        token_ids=provider.tokenizer.encode(prompt,add_special_tokens=False)+continuation
        continuation_embeds=None
    else:
        token_ids=None
        continuation_embeds=torch.cat([embeds.cpu(),provider.embed(continuation).cpu()],dim=1).contiguous()
    answer_started=time.perf_counter()
    second=provider._text_once(prompt,second_seed,answer_budget,past=past,embeds=continuation_embeds,token_ids=token_ids)
    output=ids+second['output_ids']
    return dict(second,text=provider.tokenizer.decode(ids+injected+second['output_ids'],skip_special_tokens=True),
                output_ids=output,generated_tokens=len(output),seconds=time.perf_counter()-started,
                ttft_sec=first['ttft_sec'],input_tokens=first['input_tokens'],generation_policy=POLICY,
                thinking_generated_tokens=len(ids),answer_generated_tokens=second['generated_tokens'],
                thinking_budget_exhausted=exhausted,forced_thinking_close=exhausted,
                continuation_injected_ids=injected,continuation_input_tokens=second['input_tokens'],
                prefill_tokens_processed=first['input_tokens']+second['input_tokens'],
                thinking_seconds=first['seconds'],answer_seconds=second['seconds'],
                answer_stage_ttft_sec=second['ttft_sec'],
                answer_ttft_sec=answer_started-started+second['ttft_sec'] if second['ttft_sec'] is not None else None,
                answer_seed=second_seed,answer_text=second['text'],thinking_text=first['text'])
