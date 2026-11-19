"""Summarize the completed four-profile pilot and export reviewed validation answers without rerunning inference."""

import csv
import json
import statistics as stats
from pathlib import Path

from latentmas_hybrid.check import check
from latentmas_hybrid.references import load_references


def main():
    root=Path('experiments/performance/20261119T151317Z-16430')
    selected=json.loads(Path('experiments/readiness/performance-ready.json').read_text(encoding='utf-8'))
    if not selected['passed'] or Path(selected['session']).name!=root.name: raise ValueError('Unexpected performance session')
    references,_=load_references()
    report=dict(session=str(root),selected=dict(engine_mode=selected['engine_mode'],prefill_tokens=selected['prefill_tokens']),
                profiles=selected['ranking'],runs={})
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not (path/'results.jsonl').exists(): continue
        check(path)
        rows=[json.loads(x) for x in (path/'results.jsonl').read_text(encoding='utf-8').splitlines()]
        summary={}
        for condition in sorted({r['condition'] for r in rows}):
            values=[r for r in rows if r['condition']==condition]
            calls=[a for r in values for a in r['agents'] if 'output_ids' in a]
            summary[condition]=dict(n=len(values),mean_seconds=stats.mean(r['elapsed_sec'] for r in values),
                mean_tokens=stats.mean(r['generated_tokens'] for r in values),
                generated_tokens_per_second=sum(a['generated_tokens'] for a in calls)/sum(a['seconds'] for a in calls),
                mean_ttft=stats.mean(a['ttft_sec'] for a in calls),
                mean_answer_ttft=stats.mean(a['answer_ttft_sec'] for a in calls if a.get('answer_ttft_sec') is not None),
                forced_transitions=sum(a['forced_thinking_close'] for a in calls),
                final_answer_limits=sum(r['agents'][-1]['hit_token_limit'] for r in values))
        gpu=[]
        for trace in path.glob('gpu-*.jsonl'):
            for row in map(json.loads,trace.read_text(encoding='utf-8').splitlines()):
                for fields in csv.reader(row.get('system_gpu_csv','').splitlines()): gpu.append([float(fields[i]) for i in (2,3,5)])
        report['runs'][path.name]=dict(conditions=summary,gpu=dict(mean_utilization=stats.mean(r[0] for r in gpu),
            peak_gib=max(r[1] for r in gpu)/1024,mean_power_w=stats.mean(r[2] for r in gpu)))
        if path.name=='validate-graphs-p2048':
            reviewed=[]
            for row in rows:
                if row['verified_gold']!=references[row['item_id']]: raise ValueError('Reference mismatch')
                correct=(row['item_id'] in ['cruxeval_o:sample_406','cruxeval_o:sample_752',
                    'zebralogic:lgp-test-3x2-16','gtbench:sample-hamiltonian_circuit-dense-0005:list']
                    if row['condition']=='latent_mas_direct' else row['item_id']!='zebralogic:lgp-test-6x6-34')
                reviewed.append(dict(item_id=row['item_id'],condition=row['condition'],correct=correct,
                    verified_gold=row['verified_gold'],answer_text=row['agents'][-1]['answer_text']))
            report['validation_manual_review']=reviewed
    target=Path('experiments/performance-analysis-20261119'); target.mkdir(exist_ok=True)
    (target/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Saved profile metrics and 36 reviewed validation answers: {target.resolve()}')


if __name__=='__main__': main()
