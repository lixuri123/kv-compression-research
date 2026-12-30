#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
exec 8>results/frequency/calibration.lock
flock -n 8 || exit 1
exec >>logs/frequency-calibration.log 2>&1
trap 'echo "$(date -Is) exit $?"' EXIT
for model in Meta-Llama-3.1-8B-Instruct Qwen3-8B; do
    nice -n 18 taskset -c 26,27,54,55 "$PYTHON" -u src/frequency_calibration.py "$model"
done
