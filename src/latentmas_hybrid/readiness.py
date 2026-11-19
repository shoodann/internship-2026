"""Fingerprint the environment and validate a current GPU-smoke receipt before expensive full runs."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import csv
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RECEIPT=ROOT/'experiments/readiness/ready.json'


def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def fingerprint():
    packages={name:importlib.metadata.version(name) for name in ('torch','vllm','transformers','numpy','datasets','psutil','matplotlib','safetensors','huggingface-hub')}
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,driver_version,name,memory.total','--format=csv,noheader,nounits'],text=True).strip()
    files=list((ROOT/'src/latentmas_hybrid').glob('*.py'))+[ROOT/'requirements-wsl.txt',ROOT/'scripts/run_mixed_wsl.sh',ROOT/'scripts/check_wsl_ready.py',ROOT/'data/mixed600-v1.json',ROOT/'data/mixed600-v1-answers.json']
    code={str(p.relative_to(ROOT)):file_hash(p) for p in files}
    upstream=ROOT/'external/LatentMAS'
    pin=subprocess.check_output(['git','-c',f'safe.directory={upstream.as_posix()}','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()
    tracked=subprocess.check_output(['git','-c',f'safe.directory={upstream.as_posix()}','-C',str(upstream),'ls-files'],text=True).splitlines()
    upstream_files={name:file_hash(upstream/name) for name in tracked if (upstream/name).is_file() and name.endswith('.py')}
    environment={k:v for k,v in os.environ.items() if k.startswith(('VLLM_','PYTORCH_')) or k in ('CUDA_VISIBLE_DEVICES','NVIDIA_TF32_OVERRIDE','HF_HOME','OMP_NUM_THREADS')}
    environment.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    return dict(python=str(Path(sys.executable).resolve()),python_version=platform.python_version(),packages=packages,environment=environment,
                gpu=gpu,code=code,upstream_commit=pin,upstream_files=upstream_files)


def artifact_hashes(paths):
    values={}
    for root in paths:
        for name in ('manifest.json','results.jsonl','alignment-operator.npz'):
            path=root/name
            values[str(path.relative_to(ROOT))]=file_hash(path)
        for path in sorted((root/'representations').glob('*.npz')):
            values[str(path.relative_to(ROOT))]=file_hash(path)
        traces=list(root.glob('gpu-*.jsonl'))
        if not traces: raise ValueError(f'Missing GPU trace: {root}')
        valid=0
        for path in traces:
            for line in path.read_text(encoding='utf-8').splitlines():
                row=json.loads(line)
                if row.get('system_gpu_csv'):
                    for fields in csv.reader(row['system_gpu_csv'].splitlines()):
                        if len(fields)!=7: raise ValueError('Unexpected GPU telemetry schema')
                        utilization,used,total,power,temperature=[float(fields[i]) for i in (2,3,4,5,6)]
                        if not (0<=utilization<=100 and 0<=used<=total and power>=0 and 0<temperature<120):
                            raise ValueError('Invalid GPU telemetry values')
                        if used>26*1024:
                            raise ValueError('Smoke resident GPU memory exceeded 26 GiB; inspect telemetry and other GPU processes before full')
                        valid+=1
                if row.get('error'): raise ValueError(f'GPU monitor failed: {row["error"]}')
            values[str(path.relative_to(ROOT))]=file_hash(path)
        if not valid: raise ValueError('No usable GPU telemetry')
    return values


def require_ready():
    if not RECEIPT.exists(): raise RuntimeError('NOT READY: run python scripts/check_wsl_ready.py --gpu-smoke first')
    receipt=json.loads(RECEIPT.read_text(encoding='utf-8'))
    if not receipt.get('passed') or receipt['fingerprint']!=fingerprint():
        raise RuntimeError('NOT READY: code/environment changed; rerun python scripts/check_wsl_ready.py --gpu-smoke')
    for relative,expected in receipt['artifacts'].items():
        path=ROOT/relative
        if not path.is_file() or file_hash(path)!=expected:
            raise RuntimeError('NOT READY: validated smoke artifacts changed or missing; rerun readiness check')
