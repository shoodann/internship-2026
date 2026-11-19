"""Provide measured HF text/latent execution and vLLM embedding replay without modifying upstream files."""

import copy
import hashlib
import importlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .prompts import render

MODEL_REVISION = '1cfa9a7208912126459214e8b04321603b3df60c'


def memory():
    import psutil
    return dict(allocated_mib=torch.cuda.memory_allocated()/2**20,
                reserved_mib=torch.cuda.memory_reserved()/2**20,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                cpu_rss_mib=psutil.Process().memory_info().rss/2**20)


def sync():
    torch.cuda.synchronize()


class HF:
    def __init__(self, snapshot, upstream):
        from latentmas_official.upstream import verify_upstream
        verify_upstream(upstream)
        sys.path.insert(0, str(upstream))
        args = SimpleNamespace(latent_space_realign=True)
        self.wrapper = importlib.import_module('models').ModelWrapper(str(snapshot), 'cuda:0', args=args)
        self.model = self.wrapper.model
        self.tokenizer = self.wrapper.tokenizer
        self.vectors = []
        self.replay = []
        original = self.wrapper._apply_latent_realignment

        def aligned(hidden, model):
            value = original(hidden, model)
            self.vectors.append((hidden.detach().float().cpu(), self.wrapper.pre_aligned.detach().float().cpu(), value.detach().float().cpu()))
            self.replay.append(value.detach().unsqueeze(1).cpu())
            return value

        self.wrapper._apply_latent_realignment = aligned

    def ids(self, prompt):
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    @torch.inference_mode()
    def embed(self, ids):
        return self.model.get_input_embeddings()(torch.tensor([ids],device='cuda:0'))

    @torch.inference_mode()
    def prepare(self, item, steps):
        from .prompts import ROLES
        self.vectors, self.replay = [], []
        past, agents = None, []
        sync()
        started = time.perf_counter()
        for role in ROLES[:3]:
            prompt = render(self.tokenizer,item,role)
            ids = self.ids(prompt)
            self.replay.append(self.embed(ids).cpu())
            sync()
            before, tick = memory(), time.perf_counter()
            start_utc=datetime.now(timezone.utc).isoformat()
            past = self.wrapper.generate_latent_batch(torch.tensor([ids],device='cuda:0'), latent_steps=steps, past_key_values=past)
            sync()
            agents.append(dict(role=role,prompt=prompt,input_ids=ids,latent_steps=steps,
                               start_utc=start_utc,end_utc=datetime.now(timezone.utc).isoformat(),
                               seconds=time.perf_counter()-tick,memory_before=before,memory_after=memory()))
        prefix = torch.cat(self.replay,dim=1).contiguous()
        sync()
        elapsed = time.perf_counter()-started
        preparation_id = hashlib.sha256(prefix.float().numpy().tobytes()).hexdigest()
        return past,prefix,agents,elapsed,preparation_id

    @torch.inference_mode()
    def text(self,prompt,seed,limit,past=None,embeds=None):
        from transformers.generation.streamers import BaseStreamer
        class Timer(BaseStreamer):
            def __init__(self): self.first=None; self.skip=True
            def put(self,value):
                if self.skip: self.skip=False
                elif self.first is None and value.numel(): self.first=time.perf_counter()
            def end(self): pass
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        ids=self.ids(prompt)
        kwargs={}
        if embeds is not None:
            kwargs['inputs_embeds']=embeds.to('cuda:0')
            trim=0
        else:
            kwargs['input_ids']=torch.tensor([ids],device='cuda:0')
            trim=len(ids)
        if past is not None:
            kwargs['past_key_values']=copy.deepcopy(past)
            previous=past.get_seq_length() if hasattr(past,'get_seq_length') else past[0][0].shape[-2]
            kwargs['cache_position']=torch.arange(previous,previous+len(ids),device='cuda:0')
            kwargs['attention_mask']=torch.ones((1,previous+len(ids)),dtype=torch.long,device='cuda:0')
        timer=Timer()
        sync()
        tick=time.perf_counter()
        result=self.model.generate(**kwargs,max_new_tokens=limit,do_sample=True,temperature=.6,top_p=.95,top_k=0,
                                   pad_token_id=self.tokenizer.eos_token_id,streamer=timer,return_dict_in_generate=False)
        sync()
        elapsed=time.perf_counter()-tick
        output_ids=result[0,trim:].tolist()
        del result,kwargs
        eos=self.model.generation_config.eos_token_id
        eos=eos if isinstance(eos,list) else [eos]
        ended=bool(output_ids and output_ids[-1] in eos)
        return dict(text=self.tokenizer.decode(output_ids,skip_special_tokens=True),output_ids=output_ids,
                    generated_tokens=len(output_ids),seconds=elapsed,ttft_sec=timer.first-tick if timer.first else None,
                    ended_with_eos=ended,hit_token_limit=not ended and len(output_ids)>=limit,
                    input_tokens=len(ids) if embeds is None else embeds.shape[1])


class VLLM:
    def __init__(self,snapshot,max_length,fraction,engine_mode='eager',prefill_tokens=2048):
        from vllm import LLM
        self.llm=LLM(model=str(snapshot),dtype='bfloat16',max_model_len=max_length,
                     gpu_memory_utilization=fraction,max_num_seqs=1,enable_prefix_caching=False,
                     enable_prompt_embeds=True,enable_chunked_prefill=True,max_num_batched_tokens=prefill_tokens,
                     generation_config='vllm',enforce_eager=engine_mode=='eager')
        self.engine=self.llm.llm_engine
        self.request=0

    def text(self,prompt,seed,limit,past=None,embeds=None):
        from vllm import SamplingParams
        if past is not None:
            raise ValueError('vLLM cannot consume an HF KV cache')
        self.request+=1
        key=str(self.request)
        params=SamplingParams(max_tokens=limit,temperature=.6,top_p=.95,top_k=-1,seed=seed)
        payload={'prompt_embeds':embeds.squeeze(0).contiguous()} if embeds is not None else prompt
        tick=time.perf_counter()
        self.engine.add_request(key,payload,params)
        first=None
        final=None
        while self.engine.has_unfinished_requests():
            for value in self.engine.step():
                if value.request_id != key or not value.outputs:
                    continue
                if value.outputs[0].token_ids and first is None:
                    first=time.perf_counter()
                if value.finished:
                    final=value
        if final is None:
            raise RuntimeError('vLLM did not return a finished response')
        output=final.outputs[0]
        return dict(text=output.text,output_ids=list(output.token_ids),generated_tokens=len(output.token_ids),
                    seconds=time.perf_counter()-tick,ttft_sec=first-tick if first else None,
                    ended_with_eos=output.finish_reason=='stop',hit_token_limit=output.finish_reason=='length',
                    finish_reason=output.finish_reason,input_tokens=embeds.shape[1] if embeds is not None else len(final.prompt_token_ids or []))


def replay_prompt(hf,prefix,prompt):
    """Match the pinned upstream vLLM insertion policy: prefix inside the final user message."""
    marker='<|im_start|>user\n'
    if marker not in prompt:
        raise ValueError('Expected Qwen user boundary')
    left=prompt[:prompt.index(marker)+len(marker)]
    ids=hf.ids(prompt)
    n=len(hf.ids(left))
    if ids[:n] != hf.ids(left):
        raise ValueError('Tokenizer boundary is not stable for embedding insertion')
    current=hf.embed(ids).cpu()
    return torch.cat([current[:,:n],prefix,current[:,n:]],dim=1).contiguous()


def sampled_embeddings(hf,ids,seed):
    rng=np.random.default_rng(seed)
    indices=np.sort(rng.choice(len(ids),min(64,len(ids)),replace=False)) if ids else np.array([],dtype=int)
    values=hf.embed([ids[i] for i in indices]).squeeze(0).float().cpu().numpy() if ids else np.empty((0,hf.model.config.hidden_size),dtype=np.float32)
    return indices,values
