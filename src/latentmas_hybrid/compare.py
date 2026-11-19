"""Compare smoke costs, prompts and latent preparation hashes across runs without equating text agreement with accuracy."""

import argparse
import json
from pathlib import Path


def compare(left,right,output):
    def read(root):
        return {(r['item_id'],r['condition']):r for r in map(json.loads,(root/'results.jsonl').read_text(encoding='utf-8').splitlines())}
    a,b=read(left),read(right)
    if a.keys()!=b.keys(): raise ValueError('Runs contain different question/condition keys')
    values=[]
    for key in a:
        x,y=a[key],b[key]
        if x['question']!=y['question'] or x['gold']!=y['gold']:
            raise ValueError('Source question differs')
        values.append(dict(item_id=key[0],condition=key[1],
                           prompts_equal=[v['prompt'] for v in x['agents']]==[v['prompt'] for v in y['agents']],
                           preparation_hash_equal=x.get('preparation_id')==y.get('preparation_id') if 'preparation_id' in x else None,
                           exact_output_ids_equal=x['agents'][-1]['output_ids']==y['agents'][-1]['output_ids'],
                           left_seconds=x['elapsed_sec'],right_seconds=y['elapsed_sec'],
                           left_tokens=x['generated_tokens'],right_tokens=y['generated_tokens']))
    output.write_text(json.dumps(values,indent=2),encoding='utf-8')
    print(f'Saved {len(values)} paired comparisons: {output.resolve()}')
    print('Output agreement is not accuracy; inspect gold and raw answers separately.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--left',type=Path,required=True); p.add_argument('--right',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); compare(a.left,a.right,a.output)
