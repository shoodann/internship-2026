"""Attach published answer keys by exact question identity, preserving the original frozen suite and run artifacts."""

import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

from .data import digest, load

ZEBRA_REVISION='0a473f5a0054835754ed156d5a79c6ce27178bb1'
ZEBRA_FILE_SHA256='545cd5cce9c54575c7f74769b8f1250b8bb94f5745519c83b99b8db01f95924d'
REFERENCE=Path('data/mixed600-v1-answers.json')


def unmasked(table):
    rows=table.get('rows',[])
    header=table.get('header',[])
    return bool(header and rows) and all(len(row)==len(header) and all(str(x).strip() not in ('','___','---') for x in row) for row in rows)


def build(suite,zebra_rows,source_hash):
    if source_hash!=ZEBRA_FILE_SHA256: raise ValueError('Published source file hash differs')
    evaluation,suite_hash=load(suite)
    smoke,_=load(suite,True)
    zebra={row['id']:row for row in zebra_rows}
    answers={}
    for item in evaluation+smoke:
        gold=item['gold']
        if item['benchmark']=='zebralogic':
            row=zebra[item['id'].split(':',1)[1]]
            expected=row['puzzle']+'\nRequired header order: '+json.dumps(row['solution']['header'])
            if expected!=item['question'] or row['solution']['header']!=gold['header']:
                raise ValueError(f'Published question/header mismatch: {item["id"]}')
            gold=row['solution']
            if not unmasked(gold): raise ValueError('Published reference is masked or malformed')
        answers[item['id']]=dict(question_hash=digest(item['question']),gold=gold)
    payload=dict(schema=1,suite_hash=suite_hash,zebra_source='WildEval/ZebraLogic',zebra_revision=ZEBRA_REVISION,
                 source_file='grid_mode/test-00000-of-00001.parquet',source_sha256=source_hash,
                 source_evaluator='https://huggingface.co/spaces/allenai/ZebraLogic/blob/main/eval_utils.py',answers=answers)
    payload['sha256']=digest(payload)
    return payload


def load_references(suite=Path('data/mixed600-v1.json'),reference=REFERENCE):
    payload=json.loads(reference.read_text(encoding='utf-8'))
    expected=payload.pop('sha256')
    if digest(payload)!=expected: raise ValueError('Answer-key hash mismatch')
    items,suite_hash=load(suite); smoke,_=load(suite,True)
    if (payload['suite_hash']!=suite_hash or payload['zebra_revision']!=ZEBRA_REVISION or
        payload['source_sha256']!=ZEBRA_FILE_SHA256):
        raise ValueError('Answer key targets another suite/source revision')
    answers=payload['answers']
    if set(answers)!={item['id'] for item in items+smoke}: raise ValueError('Missing/extra answer IDs')
    for item in items+smoke:
        answer=answers[item['id']]
        if answer['question_hash']!=digest(item['question']): raise ValueError('Answer/question mismatch')
        if item['benchmark']=='zebralogic':
            if not unmasked(answer['gold']) or answer['gold']['header']!=item['gold']['header']:
                raise ValueError('Masked/malformed Zebra answer')
        elif answer['gold']!=item['gold']: raise ValueError('Non-Zebra reference changed')
    return {key:value['gold'] for key,value in answers.items()},expected


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--suite',type=Path,default=Path('data/mixed600-v1.json'))
    parser.add_argument('--output',type=Path,default=REFERENCE)
    parser.add_argument('--parquet',type=Path,help='Use an already downloaded pinned source file')
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Preserve the existing answer key; use a new output path')
    import pyarrow.parquet as pq
    with tempfile.TemporaryDirectory() as temporary:
        path=args.parquet or Path(temporary)/'zebra.parquet'
        if args.parquet is None:
            url=f'https://huggingface.co/datasets/WildEval/ZebraLogic/resolve/{ZEBRA_REVISION}/grid_mode/test-00000-of-00001.parquet'
            print('Downloading published Zebra answer key; no model inference.',flush=True)
            with urllib.request.urlopen(url,timeout=60) as response: path.write_bytes(response.read())
        payload=build(args.suite,pq.read_table(path).to_pylist(),hashlib.sha256(path.read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    load_references(args.suite,args.output)
    print(f'PASS: all 609 questions matched; 203 published Zebra answers verified. Saved: {args.output.resolve()}')


if __name__=='__main__': main()
