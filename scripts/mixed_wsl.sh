#!/usr/bin/env bash
# Check the existing environment, certify GPU smokes, or launch the gated full run.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv-wsl/bin/python ]]; then
    export PATH="$PWD/.venv-wsl/bin:$PATH"
    python_bin="$PWD/.venv-wsl/bin/python"
elif command -v python3.12 >/dev/null 2>&1; then
    python_bin="$(command -v python3.12)"
elif command -v python3 >/dev/null 2>&1; then
    python_bin="$(command -v python3)"
else
    echo 'FAIL: Python missing in WSL. Ask your administrator for Python 3.12 + venv; do not reinstall WSL.'
    exit 1
fi
case "${1:-check}" in
    check) "$python_bin" scripts/check_wsl_ready.py ;;
    ready) "$python_bin" scripts/check_wsl_ready.py --gpu-smoke ;;
    performance)
        if [[ -z "${2:-}" ]]; then
            echo 'Usage: bash scripts/mixed_wsl.sh performance experiments/readiness/PREVIOUS_SESSION'
            exit 2
        fi
        "$python_bin" scripts/check_wsl_ready.py --reuse-smoke "$2"
        ;;
    full) bash scripts/run_mixed_wsl.sh full vllm replay "${@:2}" ;;
    *) echo 'Usage: bash scripts/mixed_wsl.sh check|ready|performance PREVIOUS_SESSION|full'; exit 2 ;;
esac
