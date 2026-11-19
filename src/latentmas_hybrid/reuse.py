"""Audit historical smoke artifacts against current prompts and settings before a fresh vLLM performance pilot."""

import importlib.metadata
import json
from pathlib import Path

from .check import check
from .compare import compare
from .data import load
from .prompts import render, SYSTEM, LEGACY_BASELINE
from .runtime import MODEL_REVISION


def audit_smokes(session,output,tokenizer):
    paths=[]
    _,suite_hash=load(Path('data/mixed600-v1.json'))
    expected=dict(smoke=True,steps=20,max_new_tokens=4096,max_model_len=32768,gpu_fraction=.45,
                  budget_gib=26,engine_mode='eager',prefill_tokens=2048,pilot_per_benchmark=0,
                  methods=['baseline','text_mas','latent_pair'])
    for backend,conditioning in [('hf','kv'),('hf','replay'),('vllm','replay')]:
        root=session/f'{backend}-{conditioning}'
        manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        if any(manifest['settings'].get(k)!=v for k,v in dict(expected,backend=backend,conditioning=conditioning).items()):
            raise ValueError(f'Historical settings differ: {root}')
        for key,value in dict(suite_hash=suite_hash,model='Qwen/Qwen3-4B',model_revision=MODEL_REVISION,
                              temperature=.6,top_p=.95,top_k_disabled=True,prompt_version='roles-v1').items():
            if manifest.get(key)!=value: raise ValueError(f'Historical {key} differs: {root}')
        sessions=[json.loads(x) for x in (root/'sessions.jsonl').read_text(encoding='utf-8').splitlines()]
        for record in sessions:
            for name,version in record.get('packages',{}).items():
                if importlib.metadata.version(name)!=version:
                    raise ValueError(f'Historical environment differs: {name}; run fresh ready')
        check(root)
        for line in (root/'results.jsonl').read_text(encoding='utf-8').splitlines():
            row=json.loads(line)
            context=''
            for agent in row['agents']:
                wanted=render(tokenizer,row,agent['role'],context,direct=row['condition']=='latent_mas_direct' and agent['role']=='solver')
                if agent['role']=='baseline' and manifest['prompt_version']=='roles-v1':
                    wanted=wanted.replace(SYSTEM['baseline'],LEGACY_BASELINE,1)
                if wanted!=agent['prompt']:
                    raise ValueError(f'Current prompt differs: {row["item_id"]}/{agent["role"]}')
                if row['condition']=='text_mas' and agent['role']!='solver':
                    context+='\n['+agent['role']+']\n'+agent['text']
        paths.append(root)
    for left,right,name in [(paths[0],paths[1],'conditioning'),(paths[1],paths[2],'backend')]:
        destination=output/f'{name}-comparison.json'
        compare(left,right,destination)
        pairs=json.loads(destination.read_text(encoding='utf-8'))
        if not all(r['static_prompts_equal'] and r['preparation_hash_equal'] is not False for r in pairs):
            raise ValueError(f'Historical {name} comparison failed')
    print('PASS historical smoke audit: old code hashes are preserved; current vLLM runtime is tested next, not assumed validated.',flush=True)
    return paths
