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
    if [[ "$backend" == vllm ]]; then
        selection="$(python -m latentmas_hybrid.tune --selected)"
        read -r mode prefill <<< "$selection"
        profile=(--engine-mode "$mode" --prefill-tokens "$prefill")
        suffix="-${mode}-p${prefill}"
        echo "Using validated profile: ${profile[*]}"
    fi
fi
output="experiments/mixed600-v1-${backend}-${conditioning}-${stage}${suffix}-s30-think4096-answer1024"
python -m latentmas_hybrid.run --backend "$backend" --conditioning "$conditioning" --output "$output" "${extra[@]}" "${profile[@]}"
python -m latentmas_hybrid.check --input "$output"
echo "Completed and checked: $output"
