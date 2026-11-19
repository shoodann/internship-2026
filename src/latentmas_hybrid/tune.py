"""Benchmark engine settings on held-out smoke questions and certify the fastest valid measured profile, not universal optimality."""

import argparse
import csv
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .readiness import ROOT, artifact_hashes, file_hash, fingerprint, require_ready

SELECTED=ROOT/'experiments/readiness/performance-ready.json'
PROFILES=[('eager',2048),('graphs',2048),('eager',4096),('graphs',4096)]


def require_tuned(mode=None,prefill=None):
    require_ready()
    if not SELECTED.exists(): raise RuntimeError('Performance pilot missing. Run bash scripts/mixed_wsl.sh ready')
    data=json.loads(SELECTED.read_text(encoding='utf-8'))
    if not data.get('passed') or data['fingerprint']!=fingerprint():
        raise RuntimeError('Performance pilot is stale/failed. Run bash scripts/mixed_wsl.sh ready')
    if mode is not None and (mode,prefill)!=(data['engine_mode'],data['prefill_tokens']):
        raise RuntimeError(f'Unvalidated flags: use --engine-mode {data["engine_mode"]} --prefill-tokens {data["prefill_tokens"]}')
    for name,expected in data['artifacts'].items():
        if not (ROOT/name).is_file() or file_hash(ROOT/name)!=expected:
            raise RuntimeError('Performance artifacts changed; rerun ready')
    return data


def execute(command,log):
    print(f'  Progress: tail -f {log}',flush=True)
    with log.open('w',encoding='utf-8') as handle:
        process=subprocess.Popen(command,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        try: code=process.wait(timeout=21600)
        except BaseException:
            os.killpg(process.pid,signal.SIGTERM)
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL); process.wait()
            raise
    if code: raise RuntimeError(f'Exit {code}; see {log}\n'+log.read_text(encoding='utf-8',errors='replace')[-2000:])


def measure(path):
    from .check import check
    check(path)
    artifact_hashes([path])
    rows=[json.loads(x) for x in (path/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    if any(not r['agents'][-1]['text'].strip() for r in rows): raise ValueError('Empty final text')
    gpu=[]
    for trace in path.glob('gpu-*.jsonl'):
        for row in map(json.loads,trace.read_text(encoding='utf-8').splitlines()):
            for fields in csv.reader(row.get('system_gpu_csv','').splitlines()):
                gpu.append((float(fields[2]),float(fields[3]),float(fields[5])))
    initializations=[row['initialization_seconds'] for row in map(json.loads,(path/'sessions.jsonl').read_text(encoding='utf-8').splitlines()) if 'initialization_seconds' in row]
    return dict(mean_seconds=statistics.mean(r['elapsed_sec'] for r in rows),
                total_tokens=sum(r['generated_tokens'] for r in rows),
                gpu_mean_utilization=statistics.mean(x[0] for x in gpu),peak_resident_mib=max(x[1] for x in gpu),
                mean_power_w=statistics.mean(x[2] for x in gpu),initialization_seconds=initializations,
                final_limits=sum(r['agents'][-1]['hit_token_limit'] for r in rows),
                outputs={r['item_id']+'/'+r['condition']:r['agents'][-1]['output_ids'] for r in rows},
                preparations={r['item_id']:r['preparation_id'] for r in rows if 'preparation_id' in r})


def rank(candidates,reference_limits):
    return sorted([c for c in candidates if c.get('passed') and max(c['final_limits'])<=reference_limits],
                  key=lambda c:(c['median_seconds'],c['engine_mode']!='eager',c['prefill_tokens']))


def tune():
    require_ready()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+str(os.getpid())
    root=ROOT/'experiments/performance'/stamp
    root.mkdir(parents=True,exist_ok=False)
    if SELECTED.exists(): (root/'previous-selection.json').write_bytes(SELECTED.read_bytes())
    SELECTED.write_text(json.dumps(dict(passed=False,session=str(root))),encoding='utf-8')
    candidates=[]
    reference=None
    paths_by_profile={}
    for mode,prefill in PROFILES:
        profile=dict(engine_mode=mode,prefill_tokens=prefill,passed=False)
        measurements=[]; paths=[]
        print(f'PROFILE {mode}, prefill={prefill}; 2 repeats, same 3 held-out questions; baseline and TextMAS only',flush=True)
        try:
            for repetition in range(2):
                path=root/f'{mode}-p{prefill}-r{repetition+1}'
                execute([sys.executable,'-u','-m','latentmas_hybrid.run','--backend','vllm','--conditioning','replay',
                         '--methods','baseline','text_mas','--smoke','--pilot-per-benchmark','1','--engine-mode',mode,'--prefill-tokens',str(prefill),
                         '--output',str(path)],root/f'{mode}-p{prefill}-r{repetition+1}.log')
                measurements.append(measure(path)); paths.append(path)
            if reference is None: reference=measurements
            agreements=[]
            for i,result in enumerate(measurements):
                if result['preparations']!=reference[i]['preparations']:
                    raise ValueError('Shared latent preparation differs from reference profile')
                agreements.append(sum(ids==reference[i]['outputs'].get(key) for key,ids in result['outputs'].items())/len(result['outputs']))
            profile.update(passed=True,median_seconds=statistics.median(m['mean_seconds'] for m in measurements),
                           repeat_seconds=[m['mean_seconds'] for m in measurements],final_limits=[m['final_limits'] for m in measurements],
                           repeat_tokens=[m['total_tokens'] for m in measurements],output_id_agreement=agreements,
                           gpu_mean_utilization=[m['gpu_mean_utilization'] for m in measurements],
                           peak_resident_mib=[m['peak_resident_mib'] for m in measurements],
                           initialization_seconds=[m['initialization_seconds'] for m in measurements])
            paths_by_profile[(mode,prefill)]=paths
            if min(agreements)<1:
                print('WARN: output tokens differ from reference; inspect answers separately before interpreting speed as a quality-preserving gain.',flush=True)
            print(f'PASS {mode}/p{prefill}: {profile["median_seconds"]:.2f}s mean per condition-answer; token totals {profile["repeat_tokens"]}',flush=True)
        except Exception as exc:
            profile['error']=str(exc)
            print(f'FAIL {mode}/p{prefill}: {exc}',flush=True)
        candidates.append(profile)
        (root/'candidates.json').write_text(json.dumps(candidates,indent=2),encoding='utf-8')
        if reference is None: raise RuntimeError('Reference eager/2048 failed. Inspect logs before continuing.')
    ranked=rank(candidates,max(m['final_limits'] for m in reference))
    for candidate in ranked:
        mode,prefill=candidate['engine_mode'],candidate['prefill_tokens']
        try:
            validation=root/f'validate-{mode}-p{prefill}'
            print(f'Validating winner on all 9 held-out smoke questions: {mode}/p{prefill}',flush=True)
            execute([sys.executable,'-u','-m','latentmas_hybrid.run','--backend','vllm','--conditioning','replay','--smoke',
                     '--methods','baseline','text_mas','--engine-mode',mode,'--prefill-tokens',str(prefill),'--output',str(validation)],root/f'validate-{mode}-p{prefill}.log')
            validated=measure(validation)
            if any(validated['preparations'].get(k)!=v for k,v in reference[0]['preparations'].items()):
                raise ValueError('Nine-question validation changed the shared latent preparation')
            paths=paths_by_profile[(mode,prefill)]+[validation]
            info=dict(passed=True,fingerprint=fingerprint(),engine_mode=mode,prefill_tokens=prefill,
                      ranking=candidates,artifacts=artifact_hashes(paths),session=str(root),
                      policy='Fastest measured median over two 3-question baseline/TextMAS pilots; errors, empty finals, >26GiB telemetry and excess final-limit counts excluded; winner validated on 9 questions. Latent conditions use HF/native-KV separately. No accuracy guarantee.')
            temp=SELECTED.with_suffix('.tmp'); temp.write_text(json.dumps(info,indent=2),encoding='utf-8'); temp.replace(SELECTED)
            print(f'PERFORMANCE READY: --engine-mode {mode} --prefill-tokens {prefill}',flush=True)
            print('Next: bash scripts/mixed_wsl.sh full',flush=True)
            print('Full uses vLLM for baseline/TextMAS and a separate HF/native-KV process for both latent finals.',flush=True)
            print('Output agreement and token totals are reported; accuracy is NOT validated. Best observed setting, not universal fastest.',flush=True)
            return
        except Exception as exc:
            candidate['validation_error']=str(exc)
            (root/'candidates.json').write_text(json.dumps(candidates,indent=2),encoding='utf-8')
            print(f'FAIL winner validation: {exc}; trying the next ranked candidate',flush=True)
    raise RuntimeError(f'No validated performance profile. Full stays blocked. Inspect {root}')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--selected',action='store_true')
    args=parser.parse_args()
    if args.selected:
        info=require_tuned(); print(info['engine_mode'],info['prefill_tokens'])
    else: tune()


if __name__=='__main__': main()
