"""Audit the existing WSL environment and optionally run real GPU smokes; print a repair for every failure without installing anything."""

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from latentmas_hybrid.readiness import RECEIPT, artifact_hashes, fingerprint


def command(args,log,timeout=120):
    with log.open('w',encoding='utf-8') as handle:
        process=subprocess.Popen(args,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,text=True,start_new_session=os.name=='posix')
        try:
            code=process.wait(timeout=timeout)
        except BaseException:
            if process.poll() is None:
                if os.name=='posix': os.killpg(process.pid,signal.SIGTERM)
                else: process.terminate()
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name=='posix': os.killpg(process.pid,signal.SIGKILL)
                    else: process.kill()
                    process.wait()
            raise
    if code:
        tail=log.read_text(encoding='utf-8',errors='replace')[-5000:]
        raise RuntimeError(f'Exit {code}; log: {log}\n{tail}')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu-smoke',action='store_true',help='After preflight, exercise all three real model paths')
    parser.add_argument('--reuse-smoke',type=Path,help='Audit this previous three-path session and run only the remaining fresh performance pilot')
    args=parser.parse_args()
    if args.reuse_smoke and args.gpu_smoke:
        parser.error('Choose --gpu-smoke or --reuse-smoke, not both')
    os.chdir(ROOT)
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+str(os.getpid())
    target=ROOT/'experiments/readiness'/stamp
    try:
        target.mkdir(parents=True,exist_ok=False)
        if RECEIPT.exists():
            (target/'previous-ready.json').write_bytes(RECEIPT.read_bytes())
        RECEIPT.write_text(json.dumps(dict(passed=False,checking_session=str(target))),encoding='utf-8')
    except OSError as exc:
        print(f'FAIL output access: {exc}\n  FIX: Use a writable WSL checkout and free disk space. No GPU test was started.',flush=True)
        return 1
    checks=[]
    def check(name,action,repair):
        try:
            action()
            row=dict(name=name,status='PASS')
            print(f'PASS {name}',flush=True)
        except Exception as exc:
            row=dict(name=name,status='FAIL',error=str(exc),repair=repair)
            print(f'FAIL {name}: {exc}\n  FIX: {repair}',flush=True)
        checks.append(row)
        return row['status']=='PASS'
    def require(value,message):
        if not value: raise RuntimeError(message)
    def disk():
        require(shutil.disk_usage(ROOT).free>=8*2**30,'Less than 8 GiB free for result artifacts')
        with tempfile.TemporaryDirectory(dir=target) as path:
            p=Path(path)/'write-test'; p.write_bytes(b'probe')
            require(p.read_bytes()==b'probe','Output read/write failed')
    def package_versions():
        for name,expected in [('vllm','0.11.2'),('transformers','4.57.6')]:
            require(importlib.metadata.version(name)==expected,f'{name} must be {expected}')
    def upstream():
        from latentmas_official.upstream import verify_upstream
        path=ROOT/'external/LatentMAS'
        verify_upstream(path)
        require(not subprocess.check_output(['git','-c',f'safe.directory={path.as_posix()}','-C',str(path),'diff','HEAD','--'],text=True).strip(),'Pinned upstream has tracked changes')
    def suite():
        from latentmas_hybrid.data import load
        items,_=load(ROOT/'data/mixed600-v1.json')
        smoke,_=load(ROOT/'data/mixed600-v1.json',True)
        require(len(items)==600 and len(smoke)==9,'Expected 600 + 9 questions')
        require(len({x['id'] for x in items+smoke})==609,'Duplicate IDs or smoke/evaluation overlap')
        for name in ('cruxeval_o','zebralogic','gtbench'):
            require(sum(x['benchmark']==name for x in items)==200,f'{name} does not have 200 questions')
    def cached_model():
        from huggingface_hub import snapshot_download
        from latentmas_hybrid.runtime import MODEL_REVISION
        path=Path(snapshot_download('Qwen/Qwen3-4B',revision=MODEL_REVISION,local_files_only=True))
        index=path/'model.safetensors.index.json'
        shards=set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {'model.safetensors'}
        for name in shards:
            p=path/name
            require(p.is_file() and p.stat().st_size>1024,f'Missing model shard: {name}')
        from transformers import AutoTokenizer, AutoConfig
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        cfg=AutoConfig.from_pretrained(path,local_files_only=True)
        require(cfg.model_type=='qwen3','Unexpected model architecture')
        require(len(tok.encode('</think>',add_special_tokens=False))==1,'Expected a single thinking-boundary token')
        from latentmas_hybrid.prompts import render
        for name in ('cruxeval_o','zebralogic','gtbench'):
            item=dict(benchmark=name,question='Prompt check')
            for role in ('baseline','planner','critic','refiner','solver'):
                text=render(tok,item,role)
                require(bool(tok.encode(text)),'Empty rendered prompt')
            require(render(tok,item,'solver')!=render(tok,item,'solver',direct=True),'Thinking template switch has no effect')
        from latentmas_hybrid.data import load
        items,_=load(ROOT/'data/mixed600-v1.json')
        from latentmas_hybrid.budget import FORCE_ANSWER
        bridge=len(tok.encode(FORCE_ANSWER,add_special_tokens=False))
        generated=4096+1024+bridge
        maximum=0
        for item in items:
            lengths={role:len(tok.encode(render(tok,item,role),add_special_tokens=False)) for role in ('baseline','planner','critic','refiner','solver')}
            latent=sum(lengths[r] for r in ('planner','critic','refiner','solver'))+90+generated
            text=max(lengths.values())+3*generated+1024+generated
            maximum=max(maximum,latent,text)
        require(maximum<=32768,f'Conservative full-suite context budget {maximum} exceeds 32768; report this before changing limits')
        print(f'  Full-suite conservative context requirement: {maximum}/32768 tokens',flush=True)
    repair_env='source .venv-wsl/bin/activate; python -m pip install -r requirements-wsl.txt; python -m pip check'
    check('Safe vLLM serialization',lambda:require(os.environ.get('VLLM_ALLOW_INSECURE_SERIALIZATION','0')=='0',
          'Callable RPC workaround is no longer needed'),'unset VLLM_ALLOW_INSECURE_SERIALIZATION; repeat this command')
    check('Linux/WSL Python 3.12 and venv',lambda:require(platform.system()=='Linux' and sys.version_info[:2]==(3,12) and sys.prefix!=sys.base_prefix,'Run inside the existing WSL, using its .venv-wsl Python 3.12'),
          'Inside WSL: python3.12 -m venv .venv-wsl; source .venv-wsl/bin/activate. If Python/venv is unavailable, ask your administrator; do not reinstall WSL.')
    check('Git and Git LFS',lambda:command(['git','lfs','version'],target/'git-lfs.log'),
          'git lfs install --local. If git-lfs is missing, ask your administrator to install Git LFS in WSL.')
    check('Package versions',package_versions,repair_env)
    check('Dependency consistency',lambda:command([sys.executable,'-m','pip','check'],target/'pip-check.log'),repair_env)
    check('GPU driver and telemetry',lambda:command(['nvidia-smi','--query-gpu=uuid,name,memory.total,utilization.gpu,power.draw,temperature.gpu','--format=csv'],target/'nvidia.log'),
          'Run nvidia-smi inside WSL. If unavailable, check the Windows NVIDIA driver/WSL GPU integration with your administrator; do not install a Linux display driver inside WSL.')
    check('CUDA/BF16 allocation and kernel',lambda:command([sys.executable,'-c',
          'import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count()==1; assert torch.cuda.is_bf16_supported(); x=torch.randn(128,128,device="cuda",dtype=torch.bfloat16); y=x@x; torch.cuda.synchronize(); assert torch.isfinite(y).all(); print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))'],target/'cuda.log'),
          'Close other model/GPU jobs. Reinstall requirements-wsl.txt in the separate WSL venv if packages differ; for driver/kernel errors send cuda.log before changing system packages.')
    check('vLLM imports and embedding API',lambda:command([sys.executable,'-c',
          'from vllm import LLM,SamplingParams; from vllm.engine.arg_utils import EngineArgs; assert "enable_prompt_embeds" in EngineArgs.__dataclass_fields__; assert hasattr(LLM,"_add_request") and hasattr(LLM,"collective_rpc"); print("embedding, request and cleanup APIs available")'],target/'vllm-import.log'),repair_env)
    check('Pinned upstream code',upstream,'python scripts/setup_official_latentmas.py. If the upstream has local edits, preserve them first; do not reset them.')
    check('Frozen dataset integrity',suite,'git restore --source=origin/main -- data/mixed600-v1.json ONLY if you did not intentionally edit it; otherwise preserve it and use a fresh checkout.')
    def answers():
        from latentmas_hybrid.references import load_references
        values,_=load_references()
        require(len(values)==609,'Expected 609 verified answer keys')
    check('Published answer keys and exact question matching',answers,
          'Pull data/mixed600-v1-answers.json from main. Do not solve missing answers with a model or grade masked tables.')
    check('Output storage and write access',disk,'Free space or move the Linux checkout to a writable disk with at least 8 GiB free; model cache needs additional space.')
    check('Cached 4B model and real chat templates',cached_model,
          'hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --max-workers 4. Ensure the HF cache has room (~10+ GiB); use the same HF_HOME for checks and runs.')
    check('CPU protocol/runtime regression tests',lambda:command([sys.executable,'-m','unittest','discover','-s','tests','-p','test_hybrid*.py','-v'],target/'unit-tests.log',180),
          'git pull --ff-only origin main; rerun tests. Send unit-tests.log if they still fail; do not bypass the gate.')
    passed=all(x['status']=='PASS' for x in checks)
    if passed and (args.gpu_smoke or args.reuse_smoke):
        paths=[]
        from latentmas_hybrid.check import check as check_run
        if args.reuse_smoke:
            def reuse():
                from transformers import AutoTokenizer
                from huggingface_hub import snapshot_download
                from latentmas_hybrid.runtime import MODEL_REVISION
                from latentmas_hybrid.reuse import audit_smokes
                session=args.reuse_smoke.resolve()
                session.relative_to((ROOT/'experiments/readiness').resolve())
                snapshot=snapshot_download('Qwen/Qwen3-4B',revision=MODEL_REVISION,local_files_only=True)
                paths.extend(audit_smokes(session,target,AutoTokenizer.from_pretrained(snapshot,local_files_only=True)))
            check('Reused smoke artifact/settings/prompt audit',reuse,'Inspect the indicated old session. If settings/prompts differ or files are missing, use ready for fresh smokes.')
        for backend,conditioning in ([] if args.reuse_smoke else [('hf','kv'),('hf','replay'),('vllm','replay')]):
            output=target/f'{backend}-{conditioning}'
            log=target/f'{backend}-{conditioning}.log'
            def smoke(backend=backend,conditioning=conditioning,output=output,log=log):
                print(f'  Real GPU smoke started. Follow progress: tail -f {log}',flush=True)
                command([sys.executable,'-u','-m','latentmas_hybrid.run','--backend',backend,'--conditioning',conditioning,
                         '--smoke','--output',str(output)],log,timeout=21600)
                check_run(output)
                paths.append(output)
            ok=check(f'GPU smoke {backend}/{conditioning}',smoke,
                     f'Inspect {log}. For OOM close other GPU jobs and send the log; for embedding/kernel errors send the traceback. No full run until this passes.')
            if not ok: break
        passed=all(x['status']=='PASS' for x in checks) and len(paths)==3
        native_paths=[]
        if passed and args.reuse_smoke:
            def native_smoke():
                output=target/'hf-kv-current'
                log=target/'hf-kv-current.log'
                print(f'Current 30-step native HF KV smoke: tail -f {log}',flush=True)
                command([sys.executable,'-u','-m','latentmas_hybrid.run','--backend','hf','--conditioning','kv',
                         '--methods','latent_pair','--smoke','--output',str(output)],log,timeout=21600)
                check_run(output)
                native_paths.append(output)
            passed=check('Current native HF KV latent pair',native_smoke,'Inspect hf-kv-current.log; native KV validation is required before full.')
        if passed:
            from latentmas_hybrid.compare import compare
            def compare_smokes():
                for left,right,name in [(paths[0],paths[1],'conditioning'),(paths[1],paths[2],'backend')]:
                    output=target/f'{name}-comparison.json'
                    compare(left,right,output)
                    pairs=json.loads(output.read_text(encoding='utf-8'))
                    require(all(r['static_prompts_equal'] and r['preparation_hash_equal'] is not False for r in pairs),
                            f'{name}: prompt or shared preparation changed; inspect {output}')
            check('HF/vLLM pair comparison',compare_smokes,'Inspect the smoke manifests and dataset IDs; do not mix old run folders. A differing preparation hash needs investigation, not a bypass.')
            passed=all(x['status']=='PASS' for x in checks)
        if passed:
            def certify():
                info=dict(passed=True,created_utc=datetime.now(timezone.utc).isoformat(),fingerprint=fingerprint(),artifacts=artifact_hashes(paths+native_paths),
                          historical_smokes=str(args.reuse_smoke) if args.reuse_smoke else None,
                          validated_backends=['hf','vllm'])
                temp=RECEIPT.with_suffix('.tmp'); temp.write_text(json.dumps(info,indent=2),encoding='utf-8'); temp.replace(RECEIPT)
            passed=check('Smoke artifact and telemetry receipt',certify,'Inspect the GPU telemetry and saved artifacts in the readiness session; rerun --gpu-smoke after fixing the reported issue.')
        if passed:
            from latentmas_hybrid.tune import tune
            passed=check('Performance pilot and full profile',tune,
                         'Inspect experiments/performance session logs. Full stays blocked until a profile passes. Repeat ready after fixing the reported error.')
    (target/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(f'Check report: {target}',flush=True)
    if not passed:
        print('NOT READY. Fix the listed FAIL steps and repeat the check. Full run is blocked.')
        return 1
    if not (args.gpu_smoke or args.reuse_smoke):
        print('PREFLIGHT PASS, but NOT FULL-READY. Next: python scripts/check_wsl_ready.py --gpu-smoke')
    else:
        print('READY: environment, real GPU paths and performance profile passed. Start: bash scripts/mixed_wsl.sh full')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
