"""Summarize observed costs and input-space alignment geometry offline; leave accuracy to manual grading."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def analyze(root):
    rows=[json.loads(x) for x in (root/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    groups=defaultdict(list)
    for r in rows: groups[r['condition']].append(r)
    report={}
    for name,values in groups.items():
        report[name]=dict(n=len(values),accuracy=None,accuracy_status='pending_manual',
                          mean_seconds=float(np.mean([r['elapsed_sec'] for r in values])),
                          median_seconds=float(np.median([r['elapsed_sec'] for r in values])),
                          mean_tokens=float(np.mean([r['generated_tokens'] for r in values])))
        calls=[a for r in values for a in r['agents'] if 'output_ids' in a]
        if calls and all('thinking_generated_tokens' in a for a in calls):
            report[name].update(thinking_tokens=sum(a['thinking_generated_tokens'] for a in calls),
                                answer_tokens=sum(a['answer_generated_tokens'] for a in calls),
                                forced_transitions=sum(a['forced_thinking_close'] for a in calls),
                                final_answer_limits=sum(r['agents'][-1]['hit_token_limit'] for r in values),
                                total_prefill_tokens_processed=sum(a['prefill_tokens_processed'] for a in calls))
    (root/'cost-summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    clouds=defaultdict(list)
    for row in rows:
        if row['condition']=='latent_mas_direct': continue
        with np.load(root/'representations'/row['representation_file']) as data:
            for name in data.files:
                if name in ('raw_hidden','matrix_output','aligned') or name.endswith('_input_embeddings'):
                    clouds[row['condition']+'/'+name].append(data[name])
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    stats={}
    for name,parts in clouds.items():
        matrix=np.concatenate(parts)
        norms=np.linalg.norm(matrix,axis=1)
        stats[name]=dict(n=len(matrix),mean=float(matrix.mean()),std=float(matrix.std()),mean_norm=float(norms.mean()))
        values=matrix.ravel()[::max(1,matrix.size//20000)]
        axes[0].plot(np.sort(values),np.linspace(0,1,len(values)),label=name)
        axes[1].plot(np.sort(norms),np.linspace(0,1,len(norms)),label=name)
    axes[0].set(xlabel='Coordinate value',ylabel='ECDF',title='Different stages; not semantic coverage')
    axes[1].set(xlabel='Vector L2 norm',ylabel='ECDF')
    axes[1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(root/'alignment-ecdf.png',dpi=160); plt.close(fig)
    (root/'geometry-summary.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(f'Saved cost-summary.json, geometry-summary.json and alignment-ecdf.png in {root.resolve()}')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True)
    analyze(p.parse_args().input)
