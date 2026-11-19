#!/usr/bin/env bash
# Run the frozen suite and validate all saved artifacts; never install system packages.
set -euo pipefail
cd "$(dirname "$0")/.."
stage="${1:-smoke}"
backend="${2:-vllm}"
conditioning="${3:-replay}"
case "$stage" in smoke|full) ;; *) echo 'Stage must be smoke or full'; exit 2;; esac
case "$backend" in hf|vllm) ;; *) echo 'Backend must be hf or vllm'; exit 2;; esac
extra=()
profile=()
suffix=""
if [[ "$stage" == smoke ]]; then extra+=(--smoke); fi
if [[ "$stage" == full ]]; then
    python -c "from latentmas_hybrid.readiness import require_ready; require_ready(); print('PASS: current GPU-smoke readiness receipt')"
    python -c "import json; from latentmas_hybrid.readiness import RECEIPT; r=json.loads(RECEIPT.read_text()); assert 'hf' in r.get('validated_backends',[]), 'Run ready/performance: current native HF KV validation is required'"
    if [[ "$backend" == vllm ]]; then
        selection="$(python -m latentmas_hybrid.tune --selected)"
        read -r mode prefill <<< "$selection"
        profile=(--engine-mode "$mode" --prefill-tokens "$prefill")
        suffix="-${mode}-p${prefill}"
        echo "Using validated profile: ${profile[*]}"
    fi
fi
if [[ "$stage" == full && "$backend" == vllm ]]; then
    text_output="experiments/mixed600-v1-vllm-text-full${suffix}-s30-think4096-answer1024"
    latent_output="experiments/mixed600-v1-hf-kv-latent-full-s30-think4096-answer1024"
    python -m latentmas_hybrid.run --backend vllm --conditioning replay --methods baseline text_mas --output "$text_output" "${profile[@]}"
    python -m latentmas_hybrid.check --input "$text_output"
    python -m latentmas_hybrid.run --backend hf --conditioning kv --methods latent_pair --output "$latent_output"
    python -m latentmas_hybrid.check --input "$latent_output"
    echo "Completed: vLLM text $text_output; native HF KV $latent_output"
    exit 0
fi
output="experiments/mixed600-v1-${backend}-${conditioning}-${stage}${suffix}-s30-think4096-answer1024"
python -m latentmas_hybrid.run --backend "$backend" --conditioning "$conditioning" --output "$output" "${extra[@]}" "${profile[@]}"
python -m latentmas_hybrid.check --input "$output"
echo "Completed and checked: $output"
