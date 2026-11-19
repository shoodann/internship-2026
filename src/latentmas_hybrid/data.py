"""Download pinned published datasets and freeze disjoint smoke and evaluation subsets; never generate questions."""

import argparse
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

REVISIONS = {
    'cruxeval_o': 'b96af0450242eb4da433032b90998f25588a5d0f',
    'zebralogic': '2f94a445d7079f20146f5443e2606049de8543e0',
    'gtbench': '9e47ee8da1d171278ffcf0b099bbf42780fd655a',
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def select(rows, count, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row['group']].append(row)
    rng = random.Random(seed)
    for values in groups.values():
        rng.shuffle(values)
    selected = []
    while len(selected) < count and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(selected) < count:
                selected.append(groups[key].pop())
    if len(selected) != count:
        raise ValueError(f'Only {len(selected)} unique examples; requested {count}')
    rng.shuffle(selected)
    return selected


def published_rows():
    from datasets import load_dataset
    result = []
    for row in load_dataset('cruxeval-org/cruxeval', split='test', revision=REVISIONS['cruxeval_o']):
        result.append(dict(id='cruxeval_o:'+row['id'], benchmark='cruxeval_o', group='output_prediction',
                           question=f"Python function:\n```python\n{row['code']}\n```\nCall arguments: {row['input']}", gold=row['output']))
    for row in load_dataset('allenai/ZebraLogicBench', 'grid_mode', split='test', revision=REVISIONS['zebralogic']):
        result.append(dict(id='zebralogic:'+str(row['id']), benchmark='zebralogic', group=row['size'],
                           question=row['puzzle']+'\nRequired header order: '+json.dumps(row['solution']['header']), gold=row['solution']))
    url = f"https://raw.githubusercontent.com/xzx34/GTA/{REVISIONS['gtbench']}/data/list.json"
    with urllib.request.urlopen(url, timeout=60) as response:
        graph_rows = json.load(response)
    seen = set()
    for row in graph_rows:
        key = (row['task_name'], row['graph_hash'], tuple(row['vertices']))
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(id='gtbench:'+row['example_id'], benchmark='gtbench',
                           group=row['task_name']+':'+row['graph_type'], question=row['prompt'], gold=row['answer']))
    return result


def prepare(output, seed=67):
    if output.exists():
        raise FileExistsError(f'Will not overwrite frozen suite: {output}')
    rows = published_rows()
    evaluation, smoke = [], []
    for name in REVISIONS:
        chosen = select([r for r in rows if r['benchmark'] == name], 203, seed)
        smoke.extend(chosen[:3])
        evaluation.extend(chosen[3:])
    payload = dict(schema=1, seed=seed, revisions=REVISIONS, representation='gtbench adjacency list',
                   evaluation=evaluation, smoke=smoke,
                   attribution='CRUXEval authors; AllenAI ZebraLogicBench authors; GTA authors, GT Bench data CC BY 4.0. Source examples are selected, not generated.')
    payload['sha256'] = digest(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Saved 600 evaluation + 9 disjoint smoke questions: {output.resolve()}')


def load(path, smoke=False):
    payload = json.loads(path.read_text(encoding='utf-8'))
    expected = payload.pop('sha256')
    if digest(payload) != expected:
        raise ValueError('Suite hash mismatch')
    return payload['smoke' if smoke else 'evaluation'], expected


def pilot_items(items,per_benchmark=0):
    if not per_benchmark: return items
    chosen=[]
    for name in REVISIONS:
        candidates=sorted([x for x in items if x['benchmark']==name],key=lambda x:(-len(x['question']),x['id']))
        if len(candidates)<per_benchmark: raise ValueError('Insufficient smoke questions for pilot')
        chosen.extend(candidates[:per_benchmark])
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('data/mixed600-v1.json'))
    args = parser.parse_args()
    prepare(args.output)


if __name__ == '__main__':
    main()
