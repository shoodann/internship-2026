"""Export fixed manual judgments for the November 19 smoke answers using the published, question-matched reference key."""

import hashlib
import json
from pathlib import Path

from latentmas_hybrid.references import load_references


def main():
    root=Path('experiments/readiness/20261119T100100Z-8040')
    answers,reference_hash=load_references()
    ids=['cruxeval_o:sample_406','cruxeval_o:sample_752','cruxeval_o:sample_531',
         'zebralogic:lgp-test-6x2-23','zebralogic:lgp-test-6x6-34','zebralogic:lgp-test-3x2-16',
         'gtbench:sample-hamiltonian_circuit-dense-0005:list','gtbench:sample-shortest_path-sparse-0008:list',
         'gtbench:sample-minimum_cycle-sparse-0006:list']
    accepted={
        'hf-kv':dict(baseline=[0,1,2,3,5,6,8],text_mas=[0,1,2,3,5,6,7,8],
                     latent_mas=[0,1,2,3,5,6,8],latent_mas_direct=[1,5,6]),
        'hf-replay':dict(baseline=[0,1,2,3,5,6,8],text_mas=[0,1,2,3,5,6,7,8],
                         latent_mas=[0,1,3,5,6,8],latent_mas_direct=[0,1,3,5,6]),
        'vllm-replay':dict(baseline=[0,1,2,5,6,8],text_mas=[0,1,2,3,5,6,7,8],
                           latent_mas=[0,1,5,6,7,8],latent_mas_direct=[0,1,3,5,6,8])}
    reviewed=[]; sources={}; summary={}
    expected_hashes={'hf-kv':'b5cc5c0591eef5755836d778a1277ee9a0103fe656c0d4795fb09a0dd76a1ec0',
                     'hf-replay':'ceae0ab4f38e8b6013a5f138549ddd7a30d7b6269a3adb11a77039f8e2890f60',
                     'vllm-replay':'a34339431c5b74a44ea856bf2275d6bca0ede7465940872a49ce4939667fd727'}
    for name,conditions in accepted.items():
        path=root/name/'results.jsonl'
        sources[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        if sources[name]!=expected_hashes[name]: raise ValueError('Reviewed raw answers changed; manual judgments cannot be reused')
        rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
        expected={(item,condition) for item in ids for condition in conditions}
        if {(r['item_id'],r['condition']) for r in rows}!=expected or len(rows)!=36:
            raise ValueError('These judgments apply only to the reviewed 36 records')
        summary[name]={condition:dict(correct=len(indices),total=9) for condition,indices in conditions.items()}
        for row in rows:
            agent=row['agents'][-1]
            correct=ids.index(row['item_id']) in conditions[row['condition']]
            status='correct' if correct else 'budget_limited_no_accepted_final' if agent['hit_token_limit'] else 'wrong_or_missing_final'
            reviewed.append(dict(run=name,item_id=row['item_id'],condition=row['condition'],correct=correct,status=status,
                                 verified_gold=answers[row['item_id']],raw_final_agent_text=agent['text']))
    payload=dict(policy='Manual final-answer content review; no gold substring matching. Zebra case/outer whitespace and equivalent table layouts normalized; all required cells must match. Incomplete finals remain in denominator.',
                 reference_hash=reference_hash,result_file_hashes=sources,summary=summary,reviewed=reviewed)
    target=Path('experiments/readiness-analysis-20261119/manual-answer-review.json')
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print(f'Saved 108 reviewed answers with published references: {target.resolve()}')


if __name__=='__main__': main()
