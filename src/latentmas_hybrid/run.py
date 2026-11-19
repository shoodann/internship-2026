"""Run four measured conditions with one shared latent preparation, immutable records and deterministic request seeds."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import VERSION
from .data import digest, load, pilot_items
from .prompts import render, PROMPT_VERSION
from .runtime import HF, VLLM, MODEL_REVISION, memory, replay_prompt, sampled_embeddings
from .budget import POLICY, FORCE_ANSWER
from .references import load_references


def utc():
    return datetime.now(timezone.utc).isoformat()


def request_seed(item_id,condition,role):
    return int(hashlib.sha256(f'67:{item_id}:{condition}:{role}'.encode()).hexdigest()[:8],16) % (2**31-1)


def append(path,record):
    with path.open('a',encoding='utf-8') as handle:
        handle.write(json.dumps(record,ensure_ascii=False)+'\n')
        handle.flush()


class Monitor:
    def __init__(self,path):
        self.path=path
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.loop,daemon=True)
    def loop(self):
        while not self.stop.is_set():
            try:
                output=subprocess.run(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True).stdout.strip()
                append(self.path,dict(utc=utc(),system_gpu_csv=output))
            except Exception as exc:
                append(self.path,dict(utc=utc(),error=str(exc)))
            self.stop.wait(2)
    def __enter__(self): self.thread.start(); return self
    def __exit__(self,*args): self.stop.set(); self.thread.join(timeout=6)


def save_vectors(path,values):
    started=time.perf_counter()
    np.savez_compressed(path,**values)
    return time.perf_counter()-started


def context_guard(hf,prompt,limit,max_length,prefix_length=0):
    length=len(hf.ids(prompt))+prefix_length
    if length+limit>max_length:
        raise ValueError(f'Context overflow: {length}+{limit}>{max_length}; no silent truncation')


def main():
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    parser=argparse.ArgumentParser()
    parser.add_argument('--backend',choices=('hf','vllm'),required=True)
    parser.add_argument('--conditioning',choices=('replay','kv'),default='replay')
    parser.add_argument('--suite',type=Path,default=Path('data/mixed600-v1.json'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--skip-validation',action='store_true',help='Explicitly bypass readiness/performance receipts; record the override in the manifest')
    parser.add_argument('--steps',type=int,default=30)
    parser.add_argument('--thinking-budget','--max-new-tokens',dest='max_new_tokens',type=int,default=4096,
                        help='Thinking-stage generated-token budget per text agent; legacy flag is an alias')
    parser.add_argument('--max-answer-tokens',type=int,default=1024)
    parser.add_argument('--max-model-len',type=int,default=32768)
    parser.add_argument('--gpu-fraction',type=float,default=.45)
    parser.add_argument('--budget-gib',type=float,default=26)
    parser.add_argument('--engine-mode',choices=('eager','graphs'),default='eager')
    parser.add_argument('--prefill-tokens',type=int,choices=(1024,2048,4096),default=2048)
    parser.add_argument('--pilot-per-benchmark',type=int,choices=(0,1,2,3),default=0)
    parser.add_argument('--methods',nargs='+',choices=('baseline','text_mas','latent_pair'),default=['baseline','text_mas','latent_pair'])
    args=parser.parse_args()
    if args.steps<=0 or args.max_new_tokens<=0 or args.max_answer_tokens<=0 or not 0<args.gpu_fraction<1:
        parser.error('Positive steps/token budget and GPU fraction in (0,1) required')
    if args.backend=='vllm' and args.conditioning=='kv':
        parser.error('vLLM requires replay; native HF KV is not a vLLM input')
    if args.backend=='hf' and (args.engine_mode!='eager' or args.prefill_tokens!=2048):
        parser.error('vLLM tuning flags cannot be applied to HF')
    if args.pilot_per_benchmark and not args.smoke:
        parser.error('Pilot subsets are smoke-only')
    if not args.smoke and not args.skip_validation:
        from .readiness import require_ready
        require_ready()
        if args.backend=='hf':
            from .readiness import RECEIPT
            receipt=json.loads(RECEIPT.read_text(encoding='utf-8'))
            if 'hf' not in receipt.get('validated_backends',['hf','vllm']):
                parser.error('Historical smoke reuse validates the new vLLM target only. Run ready before a new HF full run.')
        if args.backend=='vllm':
            from .tune import require_tuned
            require_tuned(args.engine_mode,args.prefill_tokens)
        if (args.steps,args.max_new_tokens,args.max_answer_tokens,args.max_model_len,args.gpu_fraction,args.budget_gib)!=(30,4096,1024,32768,.45,26):
            parser.error('Full readiness covers only: 30 steps per latent agent, 4096 thinking + 1024 answer tokens, 32768 context, .45 fraction, 26 GiB')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA with BF16 support is required; no CPU fallback')
    items,suite_hash=load(args.suite,args.smoke)
    references,reference_hash=load_references(args.suite)
    items=pilot_items(items,args.pilot_per_benchmark)
    if not args.smoke:
        _,validated_hash=load(Path('data/mixed600-v1.json'))
        if suite_hash!=validated_hash: raise RuntimeError('Full suite differs from readiness-validated suite')
    args.output.mkdir(parents=True,exist_ok=True)
    code_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    settings=vars(args).copy()
    settings={k:str(v) if isinstance(v,Path) else v for k,v in settings.items() if k!='output'}
    manifest=dict(version=VERSION,settings=settings,suite_hash=suite_hash,code_hash=code_hash,
                  validation_status='skipped_by_user' if args.skip_validation else 'smoke' if args.smoke else 'validated',
                  model='Qwen/Qwen3-4B',model_revision=MODEL_REVISION,prompt_version=PROMPT_VERSION,dtype='bfloat16',
                  representation_dtype='float32',temperature=.6,top_p=.95,top_k_disabled=True,
                  latent_transfer='native-layer-kv' if args.conditioning=='kv' else 'upstream-vllm-user-embedding-insertion',
                  prefix_caching=False,batch_size=1,scoring='pending_manual',reference_hash=reference_hash,
                  generation_policy=POLICY,thinking_budget=args.max_new_tokens,answer_budget=args.max_answer_tokens)
    mp=args.output/'manifest.json'
    if mp.exists() and json.loads(mp.read_text(encoding='utf-8'))!=manifest:
        raise RuntimeError('Settings/code differ: use a new output folder')
    mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    results=args.output/'results.jsonl'
    existing=[json.loads(x) for x in results.read_text(encoding='utf-8').splitlines()] if results.exists() else []
    done={(r['item_id'],r['condition']) for r in existing}
    if len(done)!=len(existing):
        raise RuntimeError('Duplicate result keys')
    session=uuid.uuid4().hex[:12]
    packages={name:importlib.metadata.version(name) for name in ('torch','transformers','numpy','datasets')}
    if args.backend=='vllm': packages['vllm']=importlib.metadata.version('vllm')
    append(args.output/'sessions.jsonl',dict(session=session,start_utc=utc(),platform=platform.platform(),packages=packages,
           gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,shared_gpu_memory=None,
           shared_gpu_memory_reason='Not available through nvidia-smi; no inferred value'))
    print(f'[1/4] Frozen suite: {len(items)} questions; output: {args.output.resolve()}',flush=True)
    from huggingface_hub import snapshot_download
    snapshot=Path(snapshot_download('Qwen/Qwen3-4B',revision=MODEL_REVISION))
    initialization_started=time.perf_counter()
    hf=HF(snapshot,Path('external/LatentMAS').resolve())
    alignment_path=args.output/'alignment-operator.npz'
    if not alignment_path.exists():
        matrix,target_norm=next(iter(hf.wrapper._latent_realign_matrices.values()))
        np.savez_compressed(alignment_path,matrix=matrix.float().cpu().numpy(),
                            target_norm=target_norm.float().cpu().numpy(),ridge_lambda=np.array(1e-5))
    gc.collect(); torch.cuda.empty_cache()
    if args.backend=='vllm':
        estimated=torch.cuda.memory_reserved()+args.gpu_fraction*torch.cuda.get_device_properties(0).total_memory
        if estimated>args.budget_gib*2**30:
            raise RuntimeError('HF reserved + vLLM reservation exceeds budget; lower --gpu-fraction in a new run')
    backend=hf if args.backend=='hf' else VLLM(snapshot,args.max_model_len,args.gpu_fraction,args.engine_mode,args.prefill_tokens)
    if args.backend=='vllm': backend.embed=hf.embed
    append(args.output/'sessions.jsonl',dict(session=session,phase='model_initialized',utc=utc(),initialization_seconds=time.perf_counter()-initialization_started))
    warm=dict(id='warmup',benchmark='cruxeval_o',question='def f(x): return x + 1\nCall arguments: 1')
    print('[2/4] Unscored warmup (excluded from question timings)',flush=True)
    backend.text(render(hf.tokenizer,warm,'baseline'),123,8)
    bridge_tokens=len(hf.ids(FORCE_ANSWER))
    print(f'Policy: {args.max_new_tokens} thinking + {args.max_answer_tokens} answer tokens per text agent; forced transition recorded.',flush=True)
    vector_root=args.output/'representations'
    vector_root.mkdir(exist_ok=True)
    print('[3/4] Running; completed records resume by question and condition',flush=True)
    with Monitor(args.output/f'gpu-{session}.jsonl'):
        for index,item in enumerate(items,1):
            key=hashlib.sha256(item['id'].encode()).hexdigest()[:16]
            for method in args.methods:
                conditions=['latent_mas','latent_mas_direct'] if method=='latent_pair' else [method]
                if all((item['id'],c) in done for c in conditions): continue
                gc.collect(); torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                start_utc=utc()
                try:
                    if method=='latent_pair':
                        past,prefix,prep_agents,prep_seconds,prep_id=hf.prepare(item,args.steps)
                        preparation_memory=memory()
                        previous=next((r for r in existing if r['item_id']==item['id'] and r['condition'].startswith('latent')),None)
                        if previous and previous['preparation_id']!=prep_id:
                            raise RuntimeError('Resumed latent preparation differs; keep old records and use a new run')
                        vectors={name:torch.cat([v[i] for v in hf.vectors]).numpy() for i,name in enumerate(('raw_hidden','matrix_output','aligned'))}
                        vectors['role_index']=np.repeat(np.arange(3),args.steps)
                        vectors['step_index']=np.tile(np.arange(1,args.steps+1),3)
                        vector_file=f'{key}-latent.npz'
                        io_seconds=save_vectors(vector_root/vector_file,vectors)
                        del vectors
                        for condition in conditions:
                            if (item['id'],condition) in done: continue
                            final_started=time.perf_counter()
                            final_start_utc=utc()
                            torch.cuda.reset_peak_memory_stats()
                            direct=condition=='latent_mas_direct'
                            prompt=render(hf.tokenizer,item,'solver',direct=direct)
                            budget=args.max_answer_tokens+(0 if direct else args.max_new_tokens+bridge_tokens)
                            context_guard(hf,prompt,budget,args.max_model_len,prefix.shape[1])
                            embeds=replay_prompt(hf,prefix,prompt) if args.conditioning=='replay' else None
                            call=backend.text(prompt,request_seed(item['id'],condition,'solver'),args.max_new_tokens,
                                              past=past if args.conditioning=='kv' else None,embeds=embeds,
                                              answer_limit=args.max_answer_tokens,thinking=not direct)
                            del embeds
                            record=dict(condition=condition,agents=prep_agents+[dict(role='solver',prompt=prompt,thinking_enabled=not direct,
                                        start_utc=final_start_utc,end_utc=utc(),**call)],preparation_memory=preparation_memory,
                                        preparation_id=prep_id,preparation_seconds=prep_seconds,
                                        elapsed_sec=prep_seconds+time.perf_counter()-final_started,
                                        final_stage_seconds=time.perf_counter()-final_started,representation_file=vector_file,
                                        representation_io_seconds=io_seconds,generated_tokens=call['generated_tokens'])
                            record.update(item_id=item['id'],benchmark=item['benchmark'],group=item['group'],gold=item['gold'],question=item['question'],
                                          verified_gold=references[item['id']],reference_hash=reference_hash,
                                          session=session,start_utc=start_utc,end_utc=utc(),memory=memory(),correct=None,evaluation_status='pending_manual')
                            append(results,record); done.add((item['id'],condition))
                            print(f'  {index}/{len(items)} {condition}: {record["elapsed_sec"]:.2f}s, {call["generated_tokens"]} tokens',flush=True)
                        del past,prefix
                        hf.vectors.clear(); hf.replay.clear()
                    else:
                        context=''; agents=[]; sampled={}
                        started=time.perf_counter()
                        roles=['baseline'] if method=='baseline' else ['planner','critic','refiner','solver']
                        for role in roles:
                            prompt=render(hf.tokenizer,item,role,context)
                            context_guard(hf,prompt,args.max_new_tokens+args.max_answer_tokens+bridge_tokens,args.max_model_len)
                            tick=utc()
                            call=backend.text(prompt,request_seed(item['id'],method,role),args.max_new_tokens,answer_limit=args.max_answer_tokens)
                            positions,values=sampled_embeddings(hf,call['output_ids'],request_seed(item['id'],method,role))
                            sampled[role+'_positions']=positions; sampled[role+'_input_embeddings']=values
                            agents.append(dict(role=role,prompt=prompt,thinking_enabled=True,start_utc=tick,end_utc=utc(),memory=memory(),**call))
                            if role not in ('baseline','solver'): context+=f'\n[{role}]\n'+call['text']
                        elapsed=time.perf_counter()-started
                        vf=f'{key}-{method}.npz'
                        io=save_vectors(vector_root/vf,sampled)
                        record=dict(item_id=item['id'],benchmark=item['benchmark'],group=item['group'],gold=item['gold'],question=item['question'],
                                    verified_gold=references[item['id']],reference_hash=reference_hash,
                                    condition=method,agents=agents,elapsed_sec=elapsed,generated_tokens=sum(a['generated_tokens'] for a in agents),
                                    representation_file=vf,representation_io_seconds=io,session=session,start_utc=start_utc,end_utc=utc(),
                                    memory=memory(),correct=None,evaluation_status='pending_manual')
                        append(results,record); done.add((item['id'],method))
                        print(f'  {index}/{len(items)} {method}: {elapsed:.2f}s, {record["generated_tokens"]} tokens',flush=True)
                except Exception as exc:
                    append(args.output/'failures.jsonl',dict(item_id=item['id'],method=method,session=session,utc=utc(),error=repr(exc)))
                    raise
    print(f'[4/4] Saved results: {results.resolve()}. Accuracy remains pending manual review.',flush=True)


if __name__=='__main__':
    from .runtime import close_engines
    try:
        main()
    finally:
        close_engines()
