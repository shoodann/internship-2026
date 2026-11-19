"""Validate complete smoke/full records and shared latent provenance without pretending to grade answers."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .data import load, pilot_items
from .references import load_references


def check(root):
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    config=manifest['settings']
    references,reference_hash=load_references(Path(config['suite']))
    items,_=load(Path(config['suite']),config['smoke'])
    items=pilot_items(items,config.get('pilot_per_benchmark',0))
    rows=[json.loads(x) for x in (root/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    methods=config['methods']
    conditions=[c for m in methods for c in (['latent_mas','latent_mas_direct'] if m=='latent_pair' else [m])]
    expected={(item['id'],c) for item in items for c in conditions}
    observed={(row['item_id'],row['condition']) for row in rows}
    if len(rows)!=len(observed) or observed!=expected:
        raise ValueError(f'Missing/extra/duplicate records: {len(observed)} vs {len(expected)}')
    source={item['id']:item for item in items}
    for row in rows:
        original=source[row['item_id']]
        if any(row[k]!=original[k] for k in ('question','gold','benchmark','group')):
            raise ValueError('Question/gold differs from frozen suite')
        if 'reference_hash' in manifest:
            if (row.get('verified_gold')!=references[row['item_id']] or row.get('reference_hash')!=reference_hash or
                manifest['reference_hash']!=reference_hash): raise ValueError('Verified answer key differs')
        if not math.isfinite(row['elapsed_sec']) or row['elapsed_sec']<=0:
            raise ValueError('Invalid time')
        file=root/'representations'/row['representation_file']
        with np.load(file,allow_pickle=False) as arrays:
            if not all(np.isfinite(arrays[k]).all() for k in arrays.files):
                raise ValueError('Nonfinite representation')
        for agent in row['agents']:
            if 'output_ids' in agent:
                if (agent['generated_tokens']!=len(agent['output_ids']) or not agent['output_ids'] or
                    agent['ttft_sec'] is None or not math.isfinite(agent['ttft_sec']) or
                    not 0<=agent['ttft_sec']<=agent['seconds']):
                    raise ValueError('Missing exact token count or TTFT')
                if agent['hit_token_limit']: print(f'WARN token limit: {row["item_id"]}/{agent["role"]}')
                if manifest.get('generation_policy')=='thinking-budget-v1':
                    n=agent['thinking_generated_tokens']; m=agent['answer_generated_tokens']
                    if not (0<=n<=config['max_new_tokens'] and 0<=m<=config['max_answer_tokens'] and n+m==len(agent['output_ids'])):
                        raise ValueError('Thinking/answer accounting differs')
                    if agent['forced_thinking_close']!=agent['thinking_budget_exhausted']:
                        raise ValueError('Missing forced-transition provenance')
                    if agent['thinking_budget_exhausted']: print(f'INFO forced answer transition: {row["item_id"]}/{agent["role"]}')
        if row['condition'].startswith('latent'):
            if [a['role'] for a in row['agents']]!=['planner','critic','refiner','solver']:
                raise ValueError('Wrong latent role chain')
            with np.load(file,allow_pickle=False) as arrays:
                for name in ('raw_hidden','matrix_output','aligned'):
                    if arrays[name].shape!=(3*config['steps'],2560) or arrays[name].dtype!=np.float32:
                        raise ValueError('Missing/malformed FP32 latent trajectory')
            if row['agents'][-1]['thinking_enabled']!=(row['condition']=='latent_mas'):
                raise ValueError('Wrong final thinking policy')
            peer=next((r for r in rows if r['item_id']==row['item_id'] and r['condition']!=row['condition'] and r['condition'].startswith('latent')),None)
            if peer:
                if peer['preparation_id']!=row['preparation_id']:
                    raise ValueError('Latent preparation differs across solvers')
                fields=('role','prompt','input_ids','latent_steps')
                for left,right in zip(peer['agents'][:3],row['agents'][:3]):
                    if any(left[k]!=right[k] for k in fields):
                        raise ValueError('Latent prompt/budget differs across solvers')
    print(f'PASS: {len(items)} questions, {len(conditions)} conditions, {len(rows)} records. Answers still need grading.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    check(p.parse_args().input)
