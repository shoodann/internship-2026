#!/usr/bin/env bash
# Run the frozen suite and validate all saved artifacts; never install system packages.
set -euo pipefail
cd "$(dirname "$0")/.."
stage="${1:-smoke}"
backend="${2:-vllm}"
conditioning="${3:-replay}"
override=()
case "${4:-}" in
    '') ;;
    --skip-validation) override=(--skip-validation) ;;
    *) echo 'Unknown flag; supported: --skip-validation'; exit 2 ;;
esac
if (( $# > 4 )); then echo 'Unexpected extra arguments'; exit 2; fi
case "$stage" in smoke|full) ;; *) echo 'Stage must be smoke or full'; exit 2;; esac
case "$backend" in hf|vllm) ;; *) echo 'Backend must be hf or vllm'; exit 2;; esac
extra=()
profile=()
suffix=""
if [[ "$stage" == smoke ]]; then extra+=(--smoke); fi
if [[ "$stage" == full && ${#override[@]} -eq 0 ]]; then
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
if [[ "$stage" == full && ${#override[@]} -gt 0 ]]; then
    echo 'Validation explicitly skipped. Using graphs/prefill2048 for text; HF/native-KV for latent. Override is recorded.'
    if [[ "$backend" == vllm ]]; then profile=(--engine-mode graphs --prefill-tokens 2048); fi
    suffix="-graphs-p2048-unvalidated"
fi
if [[ "$stage" == full && "$backend" == vllm ]]; then
    text_output="experiments/mixed600-v1-vllm-text-full${suffix}-s30-think4096-answer1024"
    latent_suffix=""
    if (( ${#override[@]} > 0 )); then latent_suffix="-unvalidated"; fi
    latent_output="experiments/mixed600-v1-hf-kv-latent-full-s30-think4096-answer1024${latent_suffix}"
    python -m latentmas_hybrid.run --backend vllm --conditioning replay --methods baseline text_mas --output "$text_output" "${profile[@]}" "${override[@]}"
    python -m latentmas_hybrid.check --input "$text_output"
    python -m latentmas_hybrid.run --backend hf --conditioning kv --methods latent_pair --output "$latent_output" "${override[@]}"
    python -m latentmas_hybrid.check --input "$latent_output"
    echo "Completed: vLLM text $text_output; native HF KV $latent_output"
    exit 0
fi
output="experiments/mixed600-v1-${backend}-${conditioning}-${stage}${suffix}-s30-think4096-answer1024"
python -m latentmas_hybrid.run --backend "$backend" --conditioning "$conditioning" --output "$output" "${extra[@]}" "${profile[@]}" "${override[@]}"
python -m latentmas_hybrid.check --input "$output"
echo "Completed and checked: $output"
